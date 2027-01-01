//! Bind a selected face to one shared prediction and its native protection.
use super::{
    alignment::Alignment,
    cache::{load_template, FaceKey, FaceRun, Prediction},
    material::{InputFace, InputKey, WrinkleMaterial},
    overlap::SoftMasks,
    selectors::Selectors,
    Points194, Wrinkle323Zone,
};
use crate::retouch::features::Context;
use crate::retouch::{request::StageRequest, Cache, StageData};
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

    let selectors = Selectors::new(points, &out.gate, &out.planes, scale);
    let masks = SoftMasks::build(&selectors)?;
    Ok(Prediction { masks, residual })
}

impl WrinkleMaterial {
    pub(in crate::retouch) fn detect<F>(
        zone: Wrinkle323Zone,
        dir: &Path,
        cache: &Cache,
        request: &StageRequest<'_>,
        input_sig: u64,
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        cancel.check()?;
        let ctx = cache
            .features
            .as_ref()
            .context("missing wrinkle geometry")?;
        let full = request.full;
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "WrinklesMain323 requires nonempty native and semantic canvases"
        );
        let tpl = load_template(dir)?;
        let model_path = wrinkles_323::model_path(dir).context("wrinkles_main_323.onnx missing")?;
        let model_stamp = pm_cache::FileStamp::from_path(&model_path)?.digest();
        let group_key = InputKey {
            signature: input_sig,
            model: model_stamp,
            full: [full.0, full.1],
        };
        // A group can outlive the four-entry global face LRU, especially on
        // multi-person edits. Every zone reads the identical ordered prefix.
        for stage in cache.stages.iter().flatten() {
            if let StageData::Wrinkles323(previous) = &stage.data {
                if let Some(material) = previous.rebind(zone, group_key) {
                    return Ok(material);
                }
            }
        }

        let img_long = full.0.max(full.1) as f32;
        // Quarter turns preserve winding. One reflected axis reverses it,
        // even for a tilted or asymmetric face. Read the canvas, not the pose.
        let [[x, y], [u, v], [p, q]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| ctx.geometry.output_to_source_boundary(uv));
        let mirrored = (u - x) * (q - y) < (p - x) * (v - y);

        let mut inputs = Vec::new();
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

            inputs.push(InputFace {
                alignment: face,
                run,
                role_scale,
            });
        }

        Ok(Self::new(zone, group_key, inputs))
    }
}
