//! Native three-role Jawline material. Auxiliary preclean/child graphs are unavailable.
use super::{resize::resize_u8, *};
use anyhow::ensure;
use geometry::{crop, resize_f32, Geometry, Points, N};
use pm_ai::jawline::{infer_in, infer_with_input, Heads};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use sha2::{Digest, Sha256};

mod geometry;

const TEMPLATE_SHA: &str = "47dac2f50869a85a6ecea8431af81a3fe616bd4b32249f699b3a089d828ec2cc";

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn template(dir: &Path) -> Result<Points> {
    let raw = fs::read(dir.join("retouch/jawline_enhance.template.bin"))?;
    ensure!(
        raw.len() == 194 * 8 && digest(&raw) == TEMPLATE_SHA,
        "Jawline requires the pinned 1536 LM194 template"
    );
    let mut points = [[0.; 2]; 194];
    for (v, bytes) in points.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        points.iter().flatten().all(|v| v.is_finite()),
        "Jawline nonfinite template"
    );
    Ok(points)
}

fn protection(
    ctx: &Context,
    slot: usize,
    geo: &Geometry,
    full: (u32, u32),
    cancel: &CancellationToken,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    let [l, t, r, b] = geo.rect;
    let (w, h) = ((r - l) as usize, (b - t) as usize);
    let mut mask = vec![0.; w * h];
    let scale_x = ctx.canvas.0 as f64 / full.0 as f64;
    let scale_y = ctx.canvas.1 as f64 / full.1 as f64;
    mask.par_chunks_exact_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            if y & 63 == 0 {
                cancel.check()?;
            }
            let cy = (t as f64 + y as f64 + 0.5) * scale_y - 0.5;
            for (x, value) in row.iter_mut().enumerate() {
                if !geo.allowed(x, y) {
                    continue;
                }
                let cx = (l as f64 + x as f64 + 0.5) * scale_x - 0.5;
                let point = ctx.semantic_point(cx, cy);
                let face = point.mask(slot, Sem::FaceSkin.as_usize());
                let neck = point.mask(slot, Sem::NeckSkin.as_usize());
                ensure!(
                    [face, neck]
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                    "Jawline invalid skin support"
                );
                let mut skin = (face + neck).min(1.);
                if skin == 0. {
                    continue;
                }
                let mut veto = false;
                for owner in 0..ctx.slot_count() {
                    // The face parser can classify an occluding hand as skin.
                    // Follow the body parser's neck visibility rule for all
                    // owners, including a second person touching this face.
                    let arm: f32 = [
                        FineSemantic::LeftHand,
                        FineSemantic::RightHand,
                        FineSemantic::LeftLowArm,
                        FineSemantic::RightLowArm,
                    ]
                    .into_iter()
                    .map(|part| point.fine_mask(owner, part))
                    .sum();
                    skin = skin.min((1. - 2. * arm).max(0.));
                    for semantic in [Sem::Hair, Sem::Clothes, Sem::Background] {
                        let p = point.mask(owner, semantic.as_usize());
                        ensure!(
                            p.is_finite() && (0.0..=1.0).contains(&p),
                            "Jawline invalid protection mask"
                        );
                        veto |= p >= 0.5;
                    }
                }
                if !veto {
                    *value = skin;
                }
            }
            Ok(())
        })?;
    Ok(mask)
}

fn residual(
    mut heads: Heads,
    src: &[u8],
    w: usize,
    h: usize,
    fade: Option<f32>,
) -> Result<Vec<f32>> {
    ensure!(
        src.len() == w * h * 3
            && heads.rgb.len() == src.len()
            && heads.mask.len() == w * h
            && heads.rgb.iter().all(|v| v.is_finite())
            && heads
                .mask
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "Jawline invalid RGB/mask heads"
    );
    for (i, (out, input)) in heads
        .rgb
        .chunks_exact_mut(3)
        .zip(src.chunks_exact(3))
        .enumerate()
    {
        let ramp = fade.map_or(1., |k| (((i / w) as f32 - k) / 30.).clamp(0., 1.));
        let alpha = heads.mask[i] * ramp;
        for c in 0..3 {
            out[c] = (out[c] - input[c] as f32) * alpha;
        }
    }
    ensure!(
        heads.rgb.iter().all(|v| v.is_finite()),
        "Jawline nonfinite model residual"
    );
    Ok(heads.rgb)
}

fn front_canvas(delta: &[f32]) -> Vec<f32> {
    let resized = resize_f32::<3>(delta, 768, 512, N, 1024);
    let mut out = vec![0.; N * N * 3];
    out[512 * N * 3..].copy_from_slice(&resized);
    out
}

fn side_canvas(delta: &[f32]) -> Vec<f32> {
    let mut half = vec![0.; 768 * 768 * 3];
    for (src, dst) in delta
        .chunks_exact(512 * 3)
        .zip(half.chunks_exact_mut(768 * 3))
    {
        dst[256 * 3..].copy_from_slice(src);
    }
    resize_f32::<3>(&half, 768, 768, N, N)
}

fn stages(
    dir: &Path,
    geo: &Geometry,
    canonical: &[u8],
    cancel: &CancellationToken,
) -> Result<Vec<Vec<f32>>> {
    cancel.check()?;
    if !geo.profile {
        let src = resize_u8::<3>(&crop(canonical, N, [0, 512, N, 1024]), N, 1024, 768, 512);
        let out = infer_in(dir, 0, &src)?;
        cancel.check()?;
        return Ok(vec![front_canvas(&residual(out, &src, 768, 512, None)?)]);
    }
    let half = resize_u8::<3>(canonical, N, N, 768, 768);
    let src = crop(&half, 768, [256, 0, 512, 768]);
    let raw = infer_with_input(dir, 1, |w, h| {
        if (w, h) == (512, 768) {
            std::borrow::Cow::Borrowed(&src)
        } else {
            std::borrow::Cow::Owned(resize_u8::<3>(&src, 512, 768, w, h))
        }
    })?;
    cancel.check()?;
    // Only the legacy graph needs its raw heads restored to S0 before subtraction.
    let out = if raw.mask.len() == 256 * 256 {
        Heads {
            rgb: resize_f32::<3>(&raw.rgb, 256, 256, 512, 768),
            mask: resize_f32::<1>(&raw.mask, 256, 256, 512, 768),
        }
    } else {
        raw
    };
    let first = residual(out, &src, 512, 768, None)?;
    let next: Vec<u8> = src
        .iter()
        .zip(&first)
        .map(|(&s, &d)| (s as f32 + d).round_ties_even() as u8)
        .collect();
    cancel.check()?;
    let out = infer_in(dir, 2, &next)?;
    cancel.check()?;
    let second = residual(out, &next, 512, 768, Some(geo.k))?;
    Ok(vec![side_canvas(&first), side_canvas(&second)])
}

struct Face {
    geo: Geometry,
    role_scale: f32,
    src: Vec<u8>,
    mask: Vec<f32>,
    stages: Vec<Vec<f32>>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct Jawline {
    faces: Vec<Face>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl Jawline {
    pub(in crate::retouch) fn detect(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
        cancel: &CancellationToken,
    ) -> Result<Self> {
        cancel.check()?;
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "Jawline requires nonempty native and semantic canvases"
        );
        ensure!(
            ctx.analysis.bank().is_some(),
            "Jawline requires person semantic analysis"
        );
        let target = template(dir)?;
        // The LM194 indices are in source order. A reflected canvas reverses
        // their winding independently of the profile model's yaw flip.
        let [[x, y], [u, v], [p, q]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| ctx.geometry.output_to_source_boundary(uv));
        let mirrored = (u - x) * (q - y) < (p - x) * (v - y);
        let mut faces = Vec::new();
        for (id, face) in ctx.analysis.context.faces.iter().enumerate() {
            if !ctx.face_selected(id as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(id as i32, StageId::JawlineEnhance);
            if role_scale <= 1e-4 {
                continue;
            }
            cancel.check()?;
            let mut points = Points::try_from(face.landmarks_194.as_deref().unwrap_or_default())
                .with_context(|| format!("Jawline face {id} requires LM194"))?;
            ensure!(
                points.iter().flatten().all(|v| v.is_finite()),
                "Jawline invalid landmarks for face {id}"
            );
            if !ctx.geometry.is_identity() {
                for p in &mut points {
                    let (u, v) = ctx.geometry.source_to_output_norm(p[0] + 0.5, p[1] + 0.5)?;
                    *p = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
                }
            }
            ensure!(
                points.iter().flatten().all(|v| v.is_finite()),
                "Jawline invalid output landmarks for face {id}"
            );
            let Some(geo) = Geometry::new(&points, &target, full, mirrored)? else {
                pm_ai::portrait_trace::event(
                    "jawline_empty_roi",
                    || serde_json::json!({"face":id,"reason":"roi_smaller_than_10"}),
                );
                continue;
            };
            let slot = ctx.slot_faces[..ctx.slot_count()]
                .iter()
                .position(|&idx| idx == id as i32)
                .with_context(|| format!("Jawline face {id} has no semantic owner"))?;
            let mask = protection(ctx, slot, &geo, full, cancel)?;
            pm_ai::portrait_trace::event("jawline_face", || {
                let support: Vec<u8> = mask.iter().map(|&m| if m > 0. { 255 } else { 0 }).collect();
                let mut rle: Vec<[usize; 2]> = Vec::new();
                for &value in &support {
                    if let Some(last) = rle.last_mut().filter(|last| last[1] == value as usize) {
                        last[0] += 1;
                    } else {
                        rle.push([1, value as usize]);
                    }
                }
                let [l, t, r, b] = geo.rect;
                serde_json::json!({
                    "face":id,"slot":slot,"roi":geo.rect,"canvas_wh":[full.0,full.1],
                    "full_extent":[full.0,full.1],"fit":geo.matrix(),"fit_local":geo.local_matrix(),"yaw_ratio":geo.yaw,
                    "profile":geo.profile,"flip":geo.flip,"canvas_mirrored":mirrored,"k":geo.k,
                    "roles":if geo.profile {vec![1,2]} else {vec![0]},
                    "role_ids":if geo.profile {vec!["jawline_side","jawline_side_hd"]} else {vec!["jawline_front"]},
                    "preclean":false,"child":false,"subset":"three_role_no_age_routing",
                    "template_sha256":TEMPLATE_SHA,"support_shape":[r-l,b-t],
                    "support_encoding":"row_major_length_value_u8","support_rle":rle,
                    "support_sha256":digest(&support)
                })
            });
            if !mask.iter().any(|&m| m > 0.) {
                continue;
            }
            let src = fetch(geo.rect)?;
            let canonical = geo.canonical(&src)?;
            let stages = stages(dir, &geo, &canonical, cancel)?;
            faces.push(Face {
                geo,
                role_scale,
                src,
                mask,
                stages,
                delta: Vec::new(),
            });
        }
        Ok(Self {
            faces,
            full,
            applied: None,
        })
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + 4 * f.mask.len()
                    + 2 * f.delta.len()
                    + 4 * f.stages.iter().map(Vec::len).sum::<usize>()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!((0.0..=100.).contains(&degree), "Jawline invalid degree");
        cancel.check()?;
        if self.applied == Some(degree) {
            return Ok(());
        }
        self.applied = None;
        let strength = degree / 100.;
        for face in &mut self.faces {
            cancel.check()?;
            face.delta.clear();
            face.delta.resize(face.src.len(), 0);
            let f_strength = strength * face.role_scale;
            if f_strength <= 0. {
                continue;
            }
            for stage in &face.stages {
                cancel.check()?;
                let native = face.geo.project(stage, f_strength)?;
                for (y, row) in face
                    .delta
                    .chunks_exact_mut((face.geo.rect[2] - face.geo.rect[0]) as usize * 3)
                    .enumerate()
                {
                    cancel.check()?;
                    let start = y * row.len();
                    for (i, change) in row.iter_mut().enumerate() {
                        let p = start + i;
                        let m = face.mask[p / 3];
                        if m == 0. {
                            continue;
                        }
                        let src = face.src[p] as i16;
                        let before = src + *change;
                        let after = (before as f32 + native[p] * m).trunc().clamp(0., 255.) as i16;
                        *change = after - src;
                    }
                }
            }
        }
        self.applied = Some(degree);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native Jawline material");
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.geo.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native Jawline material");
        super::project_native_rgb_f32(
            self.full,
            self.faces.iter().map(|f| (f.geo.rect, f.delta.as_slice())),
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}
