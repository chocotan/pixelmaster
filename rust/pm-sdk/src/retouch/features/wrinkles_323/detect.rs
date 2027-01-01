//! Detect once per selected face and materialize only the requested slider's mask.
use super::{
    alignment::Alignment,
    cache::{load_template, FaceKey, FaceRun, Prediction},
    partition::build_pou_zone_masks_q16,
    FaceWrinkle323, Points194, Wrinkle323Zone, Wrinkles323Stage,
};
use crate::retouch::features::Context;
use crate::CancellationToken;
use anyhow::{ensure, Context as _, Result};
use pm_ai::body_parser::FineSemantic;
use pm_ai::wrinkles_323::{self, WRINKLES_323_PIXELS, WRINKLES_323_PLANES};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

const EXCLUSIONS: &[Sem] = &[
    Sem::Hair,
    Sem::Eyes,
    Sem::Brows,
    Sem::Lips,
    Sem::Teeth,
    Sem::OralCavity,
    Sem::Clothes,
    Sem::Background,
];

/// Compute model support and the separate high-resolution output gate in a
/// single pass. The gate includes glasses that the model input does not.
fn skin_support(
    ctx: &Context,
    slot: usize,
    face: &Alignment,
    full: (u32, u32),
) -> (Vec<u8>, Vec<f32>) {
    let [l, t, _, _] = face.rect;
    let (rw, rh) = face.size();
    let sem_sx = ctx.canvas.0 as f64 / full.0 as f64;
    let sem_sy = ctx.canvas.1 as f64 / full.1 as f64;

    let mut skin_roi_u8 = vec![0u8; rw * rh];
    let mut skin_gate = vec![0.0_f32; rw * rh];
    skin_roi_u8
        .par_chunks_exact_mut(rw)
        .zip(skin_gate.par_chunks_exact_mut(rw))
        .enumerate()
        .for_each(|(y, (su_row, sg_row))| {
            let cy = (t as f64 + y as f64 + 0.5) * sem_sy - 0.5;
            for x in 0..rw {
                let cx = (l as f64 + x as f64 + 0.5) * sem_sx - 0.5;
                let pt = ctx.semantic_point(cx, cy);
                let face_skin = pt.mask(slot, Sem::FaceSkin.as_usize());
                su_row[x] = (face_skin * 255.0).round().clamp(0.0, 255.0) as u8;

                let block = pt
                    .max_mask(slot, EXCLUSIONS)
                    .max(pt.fine_mask(slot, FineSemantic::EyeGlasses));
                let allow = if face_skin > block && face_skin > 0.15 {
                    ((face_skin - 0.15) / 0.30).clamp(0.0, 1.0) * (1.0 - block).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                sg_row[x] = allow;
            }
        });

    (skin_roi_u8, skin_gate)
}

fn infer(
    dir: &Path,
    small_1024: &[u8],
    supp_1024: &[u8],
    points: &Points194,
    scale: f32,
) -> Result<Prediction> {
    let out = {
        let scale_norm = 2.0_f32 / 255.0_f32;
        let mut t126 = vec![0.0_f32; 4 * WRINKLES_323_PIXELS];
        for i in 0..WRINKLES_323_PIXELS {
            t126[i] = (f32::from(small_1024[i * 3]) - 127.5) * scale_norm;
            t126[WRINKLES_323_PIXELS + i] = (f32::from(small_1024[i * 3 + 1]) - 127.5) * scale_norm;
            t126[2 * WRINKLES_323_PIXELS + i] =
                (f32::from(small_1024[i * 3 + 2]) - 127.5) * scale_norm;
            t126[3 * WRINKLES_323_PIXELS + i] = (f32::from(supp_1024[i]) - 127.5) * scale_norm;
        }

        wrinkles_323::infer_in(dir, &t126)?
    };
    ensure!(
        out.gate.len() == WRINKLES_323_PIXELS
            && out.planes.len() == WRINKLES_323_PLANES * WRINKLES_323_PIXELS
            && out.color.len() == 3 * WRINKLES_323_PIXELS,
        "WrinklesMain323 output size mismatch"
    );
    let mut residual = vec![0.0_f32; 3 * WRINKLES_323_PIXELS];
    for i in 0..WRINKLES_323_PIXELS {
        residual[i * 3] = out.color[i] - f32::from(small_1024[i * 3]);
        residual[i * 3 + 1] = out.color[WRINKLES_323_PIXELS + i] - f32::from(small_1024[i * 3 + 1]);
        residual[i * 3 + 2] =
            out.color[2 * WRINKLES_323_PIXELS + i] - f32::from(small_1024[i * 3 + 2]);
    }

    let zone_masks_q16 = build_pou_zone_masks_q16(points, &out.gate, &out.planes, scale);
    Ok(Prediction {
        zone_masks_q16,
        residual,
    })
}

impl Wrinkles323Stage {
    #[allow(dead_code)]
    pub(in crate::retouch) fn detect<F>(
        zone: Wrinkle323Zone,
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        Self::detect_with_sig(zone, dir, ctx, full, None, fetch, cancel)
    }

    pub(in crate::retouch) fn detect_with_sig<F>(
        zone: Wrinkle323Zone,
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        input_sig: Option<u64>,
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        cancel.check()?;
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "WrinklesMain323 requires nonempty native and semantic canvases"
        );
        let tpl = load_template(dir)?;
        let model_path = wrinkles_323::model_path(dir).context("wrinkles_main_323.onnx missing")?;
        let model_stamp = pm_cache::FileStamp::from_path(&model_path)?.digest();

        let img_long = full.0.max(full.1) as f32;
        // Quarter turns preserve winding. One reflected axis reverses it,
        // even for a tilted or asymmetric face. Read the canvas, not the pose.
        let [[x, y], [u, v], [p, q]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| ctx.geometry.output_to_source_boundary(uv));
        let mirrored = (u - x) * (q - y) < (p - x) * (v - y);

        let mut faces = Vec::new();
        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, zone.to_stage_id());
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() == 194) else {
                continue;
            };
            let Some(slot) = ctx
                .slot_faces
                .iter()
                .take(ctx.slot_count())
                .position(|&idx| idx >= 0 && idx as usize == fi)
            else {
                continue;
            };

            let Some(face) = Alignment::fit(ctx, lm194, &tpl, full, mirrored) else {
                continue;
            };
            let (rw, rh) = face.size();
            let key = FaceKey::new(model_stamp, full, &face);
            let run = key.request(input_sig, slot, || {
                let roi_src = fetch(face.rect)?;
                ensure!(
                    roi_src.len() == rw * rh * 3,
                    "WrinklesMain323 ROI RGB mismatch"
                );
                let (support, skin_gate) = skin_support(ctx, slot, &face, full);
                let (rgb, mask) = face.model_inputs(&roi_src, &support);
                let prediction = key.prediction(&rgb, &mask, || {
                    cancel.check()?;
                    let scale = img_long / rw.max(rh).max(1) as f32;
                    infer(dir, &rgb, &mask, &face.points, scale)
                })?;
                Ok(FaceRun {
                    prediction,
                    roi_src: Arc::new(roi_src),
                    skin_gate,
                    eye_512: face.eye_mask(),
                })
            })?;

            let project = |index: usize| {
                face.project_delta(
                    &run.prediction.residual,
                    &run.prediction.zone_masks_q16[index],
                    &run.eye_512,
                    &run.skin_gate,
                )
            };
            let (primary, right) = zone.mask_indices();
            faces.push(FaceWrinkle323 {
                rect: face.rect,
                role_scale,
                roi_src: Arc::clone(&run.roi_src),
                delta_q16: project(primary),
                delta_right_q16: right.map(project),
                out_roi: run.roi_src.as_ref().clone(),
            });
        }

        Ok(Self {
            zone,
            faces,
            full: [full.0, full.1],
            applied_key: None,
        })
    }
}
