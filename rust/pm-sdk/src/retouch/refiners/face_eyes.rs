use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{luma, smoothstep};

/// Refiner for `StageId::Yjfg` (glasses glare removal):
/// Preserves bright/chromatic lens glare suppression across lenses while protecting
/// dark iris/pupil cores against abnormal over-darkening.
pub(super) struct GlassesGlareRefiner;

impl DeltaRefiner for GlassesGlareRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        if edge == 0 {
            return None;
        }
        let [l, t, r, b] = ctx.rect;
        let rw = r.saturating_sub(l).max(1) as f64;
        let rh = b.saturating_sub(t).max(1) as f64;
        let inv_e = 1.0 / edge as f64;
        let ox = (l + ctx.context.origin[0]) as f64;
        let oy = (t + ctx.context.origin[1]) as f64;
        let slot = ctx.roi.slot;
        let eye_centers = ctx.context.eye_centers_in_output(slot);

        for y in 0..edge {
            let gy = oy + (y as f64 + 0.5) * rh * inv_e - 0.5;
            let row = y * edge;
            for x in 0..edge {
                let p = (row + x) * 3;
                let (dr, dg, db) = (delta_512[p], delta_512[p + 1], delta_512[p + 2]);
                if dr == 0.0 && dg == 0.0 && db == 0.0 {
                    continue;
                }
                let d_lum = luma(dr, dg, db);
                if d_lum >= 0.0 {
                    continue;
                }
                let gx = ox + (x as f64 + 0.5) * rw * inv_e - 0.5;
                let iris = ctx.context.mask(gx, gy, slot, 16);
                let in_pupil_landmark = eye_centers.iter().any(|&[ex, ey, er]| {
                    let dx = gx - ex;
                    let dy = gy - ey;
                    let core_r = er * 0.62;
                    dx * dx + dy * dy <= core_r * core_r
                });
                if iris <= 0.10 && !in_pupil_landmark {
                    continue;
                }
                let (sr, sg, sb) = (ctx.input_px[p], ctx.input_px[p + 1], ctx.input_px[p + 2]);
                let in_lum = luma(sr, sg, sb);
                // Hard luminance floor inside dark iris/pupil core takes strict priority over
                // chromatic glare heuristics so dark green/blue/grey irises (e.g. luma < 0.22)
                // can never be darkened regardless of hue.
                if in_lum < 0.22 {
                    delta_512[p] = 0.0;
                    delta_512[p + 1] = 0.0;
                    delta_512[p + 2] = 0.0;
                    continue;
                }
                let green_tint = (sg - 0.5 * (sr + sb)).max(0.0);
                let blue_tint = (sb - sr).max(0.0);
                let chroma_glare = if in_lum >= 0.28 {
                    smoothstep(0.04, 0.10, green_tint.max(blue_tint * 0.80))
                } else {
                    0.0
                };
                let glare_like = smoothstep(0.28, 0.46, in_lum).max(chroma_glare);
                let core_weight = if in_pupil_landmark {
                    1.0f32
                } else {
                    smoothstep(0.10, 0.45, iris)
                };
                let luma_release = smoothstep(0.22, 0.34, in_lum);
                let protect = core_weight * (1.0 - glare_like) * (1.0 - luma_release);
                let keep = (1.0 - protect).clamp(0.0, 1.0);
                delta_512[p] *= keep;
                delta_512[p + 1] *= keep;
                delta_512[p + 2] *= keep;
            }
        }
        None
    }
}

/// Target-resolution dark-pupil safety gate for `StageId::Yjfg`: ensures upsampling and
/// cached-delta restoration can never re-introduce negative darkening on dark iris/pupil pixels.
pub(in crate::retouch) fn apply_yjfg_target_pupil_gate(
    context: &crate::retouch::features::Context,
    roi: crate::retouch::features::Roi,
    clip_rect: [u32; 4],
    base_rgba: &[u8],
    base_w: u32,
    delta_clip: &mut [f32],
) {
    let [cl, ct, cr, cb] = clip_rect;
    let cw = cr.saturating_sub(cl) as usize;
    let ch = cb.saturating_sub(ct) as usize;
    if cw == 0 || ch == 0 || delta_clip.len() < cw * ch * 3 {
        return;
    }
    let bw = base_w as usize;
    let slot = roi.slot;
    let eye_centers = context.eye_centers_in_output(slot);
    let ox = (cl + context.origin[0]) as f64;
    let oy = (ct + context.origin[1]) as f64;
    const INV_255: f32 = 1.0 / 255.0;
    for dy in 0..ch {
        let gy = oy + dy as f64;
        let by = (ct as usize + dy) * bw;
        let row = dy * cw * 3;
        for dx in 0..cw {
            let p = row + dx * 3;
            let (dr, dg, db) = (delta_clip[p], delta_clip[p + 1], delta_clip[p + 2]);
            if dr == 0.0 && dg == 0.0 && db == 0.0 {
                continue;
            }
            if luma(dr, dg, db) >= 0.0 {
                continue;
            }
            let bx = cl as usize + dx;
            let b_off = (by + bx) * 4;
            if b_off + 2 >= base_rgba.len() {
                continue;
            }
            let in_lum = luma(
                base_rgba[b_off] as f32 * INV_255,
                base_rgba[b_off + 1] as f32 * INV_255,
                base_rgba[b_off + 2] as f32 * INV_255,
            );
            if in_lum >= 0.22 {
                continue;
            }
            let gx = ox + dx as f64;
            let iris = context.mask(gx, gy, slot, 16);
            let in_pupil_landmark = eye_centers.iter().any(|&[ex, ey, er]| {
                let ddx = gx - ex;
                let ddy = gy - ey;
                let core_r = er * 0.62;
                ddx * ddx + ddy * ddy <= core_r * core_r
            });
            if iris > 0.10 || in_pupil_landmark {
                delta_clip[p] = 0.0;
                delta_clip[p + 1] = 0.0;
                delta_clip[p + 2] = 0.0;
            }
        }
    }
}

/// Refiner for `StageId::EyelidGen` (AI double-eyelid generator):
/// Guarantees positive face-skin support and hard-zero leakage onto sclera (`EyeWhite=15`),
/// iris/pupil (`Iris=16`), and eyebrows (`Brows=6`), with dark-lash skin luminance gating.
pub(super) struct EyelidCreaseRefiner;

impl DeltaRefiner for EyelidCreaseRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        if edge == 0 {
            return None;
        }
        let [l, t, r, b] = ctx.rect;
        let rw = r.saturating_sub(l).max(1) as f64;
        let rh = b.saturating_sub(t).max(1) as f64;
        let inv_e = 1.0 / edge as f64;
        let ox = (l + ctx.context.origin[0]) as f64;
        let oy = (t + ctx.context.origin[1]) as f64;
        let slot = ctx.roi.slot;

        for y in 0..edge {
            let gy = oy + (y as f64 + 0.5) * rh * inv_e - 0.5;
            let row = y * edge;
            for x in 0..edge {
                let p = (row + x) * 3;
                if delta_512[p] == 0.0 && delta_512[p + 1] == 0.0 && delta_512[p + 2] == 0.0 {
                    continue;
                }
                let gx = ox + (x as f64 + 0.5) * rw * inv_e - 0.5;
                let face_skin = ctx.context.mask(gx, gy, slot, 3);
                let sclera = ctx.context.mask(gx, gy, slot, 15);
                let iris = ctx.context.mask(gx, gy, slot, 16);
                let brow = ctx.context.mask(gx, gy, slot, 6);
                if sclera > 0.18 || iris > 0.12 || brow > 0.45 || face_skin < 0.15 {
                    delta_512[p] = 0.0;
                    delta_512[p + 1] = 0.0;
                    delta_512[p + 2] = 0.0;
                    continue;
                }
                let skin_pos = smoothstep(0.15, 0.50, face_skin);
                let eye_excl = smoothstep(0.04, 0.18, sclera.max(iris));
                let brow_excl = smoothstep(0.18, 0.45, brow);
                let sem_keep = skin_pos * (1.0 - eye_excl) * (1.0 - brow_excl);
                if sem_keep <= 1e-4 {
                    delta_512[p] = 0.0;
                    delta_512[p + 1] = 0.0;
                    delta_512[p + 2] = 0.0;
                    continue;
                }
                let in_lum = luma(ctx.input_px[p], ctx.input_px[p + 1], ctx.input_px[p + 2]);
                let skin_gate = ((in_lum - 0.15) / 0.22).clamp(0.0, 1.0);
                let keep = sem_keep * skin_gate;
                delta_512[p] *= keep;
                delta_512[p + 1] *= keep;
                delta_512[p + 2] *= keep;
            }
        }
        None
    }
}
