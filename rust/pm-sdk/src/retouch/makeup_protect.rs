use crate::retouch::features::Context;
use pm_ai::analyzer::PhotoAnalysis;
use rayon::prelude::*;

/// Build a proxy-resolution `[0..1.0]` makeup protection field covering:
/// 1. 3px-dilated semantic eyeliner, mascara, eyebrows, eyes, lips, and lip-liner (`6..=10, 14..=16`).
/// 2. Upper-eyelid eyeshadow halos directly above both eyes.
/// 3. Cheekbone blush ovals directly below outer eyes.
pub(crate) fn build_makeup_protect_proxy(analysis: &PhotoAnalysis, active_face: f32) -> Vec<f32> {
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let mut out = vec![0.0f32; pw * ph];
    let Some(bank) = analysis.bank() else {
        return out;
    };
    let faces = analysis.slot_faces();
    let mut hard = vec![0.0f32; pw * ph];
    for slot in 0..bank.slots() {
        if active_face >= 0.0 && faces[slot] != active_face as i32 {
            continue;
        }
        for i in crate::masks::slot_pixels(bank, pw, slot) {
            let pixel = bank.slot(i, slot);
            let p = pm_render_contract::semantics::FACE_PROTECTION.into_iter()
                .map(|sem| pixel[sem.as_usize()]).max().unwrap_or(0);
            hard[i] = hard[i].max(p as f32 / 255.0);
        }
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
            out[y * pw + x] = m.clamp(0.0, 1.0);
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
        let mut add_ellipse = |cx: f32,
                               cy: f32,
                               rx: f32,
                               ry: f32,
                               peak: f32,
                               falloff: f32,
                               max_y_fade: Option<(f32, f32)>| {
            if rx <= 1.0 || ry <= 1.0 {
                return;
            }
            let x0 = ((cx - rx * 1.8).floor() as isize).max(0) as usize;
            let x1 = ((cx + rx * 1.8).ceil() as isize).min(pw as isize - 1) as usize;
            let y0 = ((cy - ry * 1.8).floor() as isize).max(0) as usize;
            let y1_raw = (cy + ry * 1.8).ceil() as isize;
            let y1 = match max_y_fade {
                Some((limit_y, _)) => y1_raw.min(limit_y.ceil() as isize),
                None => y1_raw,
            }
            .clamp(0, ph as isize - 1) as usize;
            for py in y0..=y1 {
                let y_center = py as f32 + 0.5;
                let above = if let Some((limit_y, fade_span)) = max_y_fade {
                    if y_center >= limit_y {
                        continue;
                    }
                    ((limit_y - y_center) / fade_span).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let dy = (y_center - cy) / ry;
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5 - cx) / rx;
                    let d2 = dx * dx + dy * dy;
                    if d2 < 3.2 {
                        let w = peak * (-d2 * falloff).exp() * above;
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
                // Clamp the upper-eyelid eyeshadow halo above the eye midline so it never spills
                // downward into the under-eye dark-circle / eyebag zone (`Hyq` / `Qyd`).
                let cx = ex * sx;
                let cy = (ey - 0.58 * er_src) * sy;
                add_ellipse(
                    cx,
                    cy,
                    er_src * 1.55 * sx,
                    er_src * 0.95 * sy,
                    0.94,
                    1.15,
                    Some((ey * sy, (er_src * 0.18 * sy).max(1.0))),
                );
            }
        }
        if el[2] > 0.0 && er[2] > 0.0 {
            let dx_e = er[0] - el[0];
            let dy_e = er[1] - el[1];
            let inter_eye = dx_e.hypot(dy_e).max(1.0);
            let ex = [dx_e / inter_eye, dy_e / inter_eye];
            let mut ey = [-ex[1], ex[0]];
            if regions.mouth[2] > 0.0 && regions.mouth[3] > 0.0 {
                let mid = [0.5 * (el[0] + er[0]), 0.5 * (el[1] + er[1])];
                // `FaceRegions::mouth` is `[cx, cy, rx, ry]` (center + half-extents).
                let mouth = [regions.mouth[0], regions.mouth[1]];
                if (mouth[0] - mid[0]) * ey[0] + (mouth[1] - mid[1]) * ey[1] < 0.0 {
                    ey = [-ey[0], -ey[1]];
                }
            } else if ey[1] < 0.0 {
                ey = [-ey[0], -ey[1]];
            }
            // Center blush ovals on the outer cheekbone below the dark-circle zone (d_rel >= 0.74)
            // so makeup_protect guards cheek blush without suppressing under-eye dark-circle removal.
            let rx_c = inter_eye * 0.36;
            let ry_c = inter_eye * 0.28;
            let lx = (el[0] - 0.30 * inter_eye * ex[0] + 0.68 * inter_eye * ey[0]) * sx;
            let ly = (el[1] - 0.30 * inter_eye * ex[1] + 0.68 * inter_eye * ey[1]) * sy;
            let rx_p = (er[0] + 0.30 * inter_eye * ex[0] + 0.68 * inter_eye * ey[0]) * sx;
            let ry_p = (er[1] + 0.30 * inter_eye * ex[1] + 0.68 * inter_eye * ey[1]) * sy;
            add_ellipse(lx, ly, rx_c * sx, ry_c * sy, 0.90, 1.50, None);
            add_ellipse(rx_p, ry_p, rx_c * sx, ry_c * sy, 0.90, 1.50, None);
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
        let w = mp.clamp(0.0, 1.0);
        let inv = 1.0 - w;
        let p = x * 3;
        let b = x * 4;
        row_rgb[p] = row_rgb[p] * inv + (row_base_rgba[b] as f32 / 255.0) * w;
        row_rgb[p + 1] = row_rgb[p + 1] * inv + (row_base_rgba[b + 1] as f32 / 255.0) * w;
        row_rgb[p + 2] = row_rgb[p + 2] * inv + (row_base_rgba[b + 2] as f32 / 255.0) * w;
    }
}

/// Global facial makeup-protection restore pass executed once after the makeup-protected facial
/// stage window (`..= MAKEUP_PROTECT_ANCHOR`) completes: linearly blends original makeup pixels
/// back over blemishes, wrinkles, deoil, and facial skin smoothing without double attenuation.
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
