use crate::retouch::features::Context;
use pm_ai::analyzer::PhotoAnalysis;
use rayon::prelude::*;

/// Build a proxy-resolution `[0..0.95]` makeup protection field covering:
/// 1. 3px-dilated semantic eyeliner, mascara, eyebrows, eyes, lips, and lip-liner (`6..=10, 14..=16`).
/// 2. Upper-eyelid eyeshadow halos directly above both eyes.
/// 3. Cheekbone blush ovals directly below outer eyes.
pub(crate) fn build_makeup_protect_proxy(analysis: &PhotoAnalysis, active_face: f32) -> Vec<f32> {
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let mut out = vec![0.0f32; pw * ph];
    let Some(bank) = analysis.local_tone_bank.as_deref() else {
        return out;
    };
    let selected_slot = if active_face >= 0.0 {
        analysis
            .slot_faces
            .iter()
            .position(|face| *face == active_face as i32)
    } else {
        None
    };

    let mut hard = vec![0.0f32; pw * ph];
    for i in 0..pw * ph {
        let base = i * 68;
        let mut p = 0u8;
        for slot in 0..4 {
            if active_face >= 0.0 && selected_slot != Some(slot) {
                continue;
            }
            let sbase = base + slot * 17;
            for semantic in [6, 7, 8, 9, 10, 14, 15, 16] {
                p = p.max(bank[sbase + semantic]);
            }
        }
        hard[i] = p as f32 / 255.0;
    }
    let rad = 3isize;
    for y in 0..ph {
        for x in 0..pw {
            let mut m = 0.0f32;
            let y0 = (y as isize - rad).max(0) as usize;
            let y1 = (y as isize + rad).min(ph as isize - 1) as usize;
            let x0 = (x as isize - rad).max(0) as usize;
            let x1 = (x as isize + rad).min(pw as isize - 1) as usize;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    m = m.max(hard[ny * pw + nx]);
                }
            }
            out[y * pw + x] = (m * 0.95).clamp(0.0, 0.95);
        }
    }

    let sx = pw as f32 / (analysis.source_width.max(1) as f32);
    let sy = ph as f32 / (analysis.source_height.max(1) as f32);
    for (fid, face) in analysis.context.faces.iter().enumerate() {
        if active_face >= 0.0 && fid as i32 != active_face as i32 {
            continue;
        }
        let Some(regions) = face.regions else {
            continue;
        };
        let mut add_ellipse = |cx: f32, cy: f32, rx: f32, ry: f32, peak: f32, falloff: f32| {
            if rx <= 1.0 || ry <= 1.0 {
                return;
            }
            let x0 = ((cx - rx * 1.8).floor() as isize).max(0) as usize;
            let x1 = ((cx + rx * 1.8).ceil() as isize).min(pw as isize - 1) as usize;
            let y0 = ((cy - ry * 1.8).floor() as isize).max(0) as usize;
            let y1 = ((cy + ry * 1.8).ceil() as isize).min(ph as isize - 1) as usize;
            for py in y0..=y1 {
                let dy = (py as f32 + 0.5 - cy) / ry;
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5 - cx) / rx;
                    let d2 = dx * dx + dy * dy;
                    if d2 < 3.2 {
                        let w = peak * (-d2 * falloff).exp();
                        let dst = &mut out[py * pw + px];
                        if w > *dst {
                            *dst = w;
                        }
                    }
                }
            }
        };

        let el = regions.eye_l;
        let er = regions.eye_r;
        for [ex, ey, er_src] in [el, er] {
            if er_src > 0.0 {
                let cx = ex * sx;
                let cy = (ey - 0.58 * er_src) * sy;
                add_ellipse(cx, cy, er_src * 1.55 * sx, er_src * 0.95 * sy, 0.94, 1.15);
            }
        }
        if el[2] > 0.0 && er[2] > 0.0 {
            let inter_eye = ((er[0] - el[0]).hypot(er[1] - el[1])).max(1.0);
            let r_cheek = inter_eye * 0.44;
            let lx = (el[0] - 0.20 * inter_eye) * sx;
            let ly = (el[1] + 0.56 * inter_eye) * sy;
            let rx_c = (er[0] + 0.20 * inter_eye) * sx;
            let ry_c = (er[1] + 0.56 * inter_eye) * sy;
            add_ellipse(lx, ly, r_cheek * sx, r_cheek * 0.88 * sy, 0.90, 1.15);
            add_ellipse(rx_c, ry_c, r_cheek * sx, r_cheek * 0.88 * sy, 0.90, 1.15);
        }
    }
    out
}

/// Restore original makeup pixels on a single scanline `y` (shared by both in-memory L2
/// composition and >20MP row-streaming composition).
#[inline]
pub(crate) fn apply_global_makeup_restore_row(
    row_rgb: &mut [f32],
    row_base_rgba: &[u8],
    y: usize,
    width: usize,
    context: &Context,
) {
    let ox = context.origin[0] as f64;
    let py = context.origin[1] as f64 + y as f64;
    for x in 0..width {
        let mp = context.makeup_protection(ox + x as f64, py);
        if mp <= 1e-4 {
            continue;
        }
        let w = mp.clamp(0.0, 0.95);
        let inv = 1.0 - w;
        let p = x * 3;
        let b = x * 4;
        row_rgb[p] = row_rgb[p] * inv + (row_base_rgba[b] as f32 / 255.0) * w;
        row_rgb[p + 1] = row_rgb[p + 1] * inv + (row_base_rgba[b + 1] as f32 / 255.0) * w;
        row_rgb[p + 2] = row_rgb[p + 2] * inv + (row_base_rgba[b + 2] as f32 / 255.0) * w;
    }
}

/// Global facial makeup-protection restore pass executed after the `DOM_FACE_SKIN` chain
/// completes (double-anchor snapshot/restore): smoothly blends original eyeshadow, blush,
/// eyeliner, brows, and lipstick pixels back over smoothed/deoiled/unified skin.
pub(crate) fn apply_global_makeup_restore(
    rgb: &mut [f32],
    base_rgba: &[u8],
    width: usize,
    height: usize,
    context: &Context,
) {
    if !context.is_makeup_protect_enabled() {
        return;
    }
    rgb.par_chunks_exact_mut(width * 3)
        .zip(base_rgba.par_chunks_exact(width * 4))
        .enumerate()
        .for_each(|(y, (row_rgb, row_base))| {
            apply_global_makeup_restore_row(row_rgb, row_base, y, width, context);
        });
    let _ = height;
}
