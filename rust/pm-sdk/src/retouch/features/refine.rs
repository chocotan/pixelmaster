use super::*;

pub(super) fn build_makeup_protect_proxy(analysis: &PhotoAnalysis, active_face: f32) -> Vec<f32> {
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

    // 1. Collect base brows/eyes/lips/liner mask on proxy grid, then dilate by 3px
    //    so eyeliner, mascara, eyebrow pencil, and lip-liner edges stay untouched.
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

    // 2. Upper-eyelid eyeshadow & cheekbone blush ellipses from 106-landmark FaceRegions.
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
        // Upper eyelid eyeshadow halos directly above left & right eyes.
        for [ex, ey, er_src] in [el, er] {
            if er_src > 0.0 {
                let cx = ex * sx;
                let cy = (ey - 0.55 * er_src) * sy;
                add_ellipse(cx, cy, er_src * 1.45 * sx, er_src * 0.85 * sy, 0.88, 1.4);
            }
        }
        // Cheekbone blush ovals below outer eyes.
        if el[2] > 0.0 && er[2] > 0.0 {
            let inter_eye = ((er[0] - el[0]).hypot(er[1] - el[1])).max(1.0);
            let r_cheek = inter_eye * 0.36;
            let lx = (el[0] - 0.22 * inter_eye) * sx;
            let ly = (el[1] + 0.58 * inter_eye) * sy;
            let rx_c = (er[0] + 0.22 * inter_eye) * sx;
            let ry_c = (er[1] + 0.58 * inter_eye) * sy;
            add_ellipse(lx, ly, r_cheek * sx, r_cheek * 0.85 * sy, 0.72, 1.6);
            add_ellipse(rx_c, ry_c, r_cheek * sx, r_cheek * 0.85 * sy, 0.72, 1.6);
        }
    }
    out
}

pub(super) fn dilate_blur_2d(src: &[f32], edge: usize, dilate_r: usize, blur_r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; edge * edge];
    let mut dst = src.to_vec();
    if dilate_r > 0 {
        for y in 0..edge {
            let row = y * edge;
            for x in 0..edge {
                let x0 = x.saturating_sub(dilate_r);
                let x1 = (x + dilate_r).min(edge - 1);
                let mut mx = 0.0f32;
                for nx in x0..=x1 {
                    mx = mx.max(dst[row + nx]);
                }
                tmp[row + x] = mx;
            }
        }
        for y in 0..edge {
            let y0 = y.saturating_sub(dilate_r);
            let y1 = (y + dilate_r).min(edge - 1);
            for x in 0..edge {
                let mut mx = 0.0f32;
                for ny in y0..=y1 {
                    mx = mx.max(tmp[ny * edge + x]);
                }
                dst[y * edge + x] = mx;
            }
        }
    }
    if blur_r > 0 {
        for y in 0..edge {
            let row = y * edge;
            for x in 0..edge {
                let x0 = x.saturating_sub(blur_r);
                let x1 = (x + blur_r).min(edge - 1);
                let mut sum = 0.0f32;
                for nx in x0..=x1 {
                    sum += dst[row + nx];
                }
                tmp[row + x] = sum / (x1 - x0 + 1) as f32;
            }
        }
        for y in 0..edge {
            let y0 = y.saturating_sub(blur_r);
            let y1 = (y + blur_r).min(edge - 1);
            let denom = (y1 - y0 + 1) as f32;
            for x in 0..edge {
                let mut sum = 0.0f32;
                for ny in y0..=y1 {
                    sum += tmp[ny * edge + x];
                }
                let v = (sum / denom).clamp(0.0, 1.0);
                dst[y * edge + x] = if v < (1.0 / 255.0) { 0.0 } else { v };
            }
        }
    }
    dst
}

pub(super) fn bilinear(x: f64, y: f64, w: usize, h: usize, sample: impl Fn(usize, usize) -> f32) -> f32 {
    let (x, y) = (x.clamp(0.0, (w - 1) as f64), y.clamp(0.0, (h - 1) as f64));
    let (ix, iy) = (x.floor() as usize, y.floor() as usize);
    let (tx, ty) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
    let top = sample(ix, iy) * (1.0 - tx) + sample((ix + 1).min(w - 1), iy) * tx;
    let bottom = sample(ix, (iy + 1).min(h - 1)) * (1.0 - tx)
        + sample((ix + 1).min(w - 1), (iy + 1).min(h - 1)) * tx;
    top * (1.0 - ty) + bottom * ty
}
// Fast bilinear resize of ROI directly from materialized `skin_base_rgb` (or streaming fallback for huge >20MP exports).
pub(super) fn resized_source_cached(
    cache: &mut Cache,
    strengths: &[f32; COUNT],
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<SourceRgb>> {
    if let Some(cached) = cache.roi_inputs.get(&(rect, edge)) {
        return Ok(cached.clone());
    }
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let mut pixels = vec![0.0f32; edge * edge * 3];

    if let Some((_, full_rgb)) = &cache.skin_base_rgb {
        let full_w = cache.base.width as usize;
        // Precompute x interpolation indices/weights once
        let mut x_idx0 = Vec::with_capacity(edge);
        let mut x_idx1 = Vec::with_capacity(edge);
        let mut x_t = Vec::with_capacity(edge);
        let rw_f = rw as f64;
        let edge_f = edge as f64;
        let max_x = rw - 1;
        for x in 0..edge {
            let fx = ((x as f64 + 0.5) * rw_f / edge_f - 0.5).clamp(0.0, max_x as f64);
            let ix0 = fx.floor() as usize;
            let ix1 = (ix0 + 1).min(max_x);
            x_idx0.push((l as usize + ix0) * 3);
            x_idx1.push((l as usize + ix1) * 3);
            x_t.push((fx - ix0 as f64) as f32);
        }
        let rh_f = rh as f64;
        let max_y = rh - 1;
        pixels
            .par_chunks_exact_mut(edge * 3)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let fy = ((y as f64 + 0.5) * rh_f / edge_f - 0.5).clamp(0.0, max_y as f64);
                let iy0 = fy.floor() as usize;
                let iy1 = (iy0 + 1).min(max_y);
                let ty = (fy - iy0 as f64) as f32;
                let ity = 1.0 - ty;
                let row0 = (t as usize + iy0) * full_w * 3;
                let row1 = (t as usize + iy1) * full_w * 3;
                for x in 0..edge {
                    let tx = x_t[x];
                    let itx = 1.0 - tx;
                    let p00 = row0 + x_idx0[x];
                    let p10 = row0 + x_idx1[x];
                    let p01 = row1 + x_idx0[x];
                    let p11 = row1 + x_idx1[x];
                    let d = x * 3;
                    for c in 0..3 {
                        let top = full_rgb[p00 + c] * itx + full_rgb[p10 + c] * tx;
                        let bot = full_rgb[p01 + c] * itx + full_rgb[p11 + c] * tx;
                        dst_row[d + c] = top * ity + bot * ty;
                    }
                }
            });
    } else {
        // Streaming fallback for giant exports (> DELTA_MEMORY_BYTES)
        let mut out_idx = 0usize;
        for y in 0..edge {
            let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5).clamp(0.0, (rh - 1) as f64);
            let iy = fy.floor() as u32;
            let rows = stage_input(
                &cache.base,
                &mut cache.stages[..3],
                &mut cache.skin_masks,
                &strengths[..3],
                [l, t + iy, r, (t + iy + 2).min(b)],
            )?;
            let row_height = rows.height();
            for x in 0..edge {
                let fx = (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                for c in 0..3 {
                    pixels[out_idx] = bilinear(fx, fy - iy as f64, rw, row_height, |px, py| {
                        rows.pixels()[(py * rw + px) * 3 + c]
                    });
                    out_idx += 1;
                }
            }
        }
    }
    let arc = Arc::new(SourceRgb::new(edge, edge, pixels)?);
    cache.roi_inputs.insert((rect, edge), arc.clone());
    Ok(arc)
}

pub(super) fn stage_gain(stage: usize) -> f32 {
    match stage {
        3 => 1.10,  // flw (去法令纹, 5-stage 2-pass v4)
        8 => 1.45,  // body_blemish (身体去瑕疵)
        9 => 1.55,  // body_blemish_deep (身体去瑕疵深度)
        10 => 1.15, // quzhi (去痣 v2)
        11 => 1.25, // ttw (去抬头纹)
        12 => 1.25, // yzw (去眼皱纹)
        13 => 0.85, // hyq (去黑眼圈, 5-stage 3-pass v3 + gentle cheek-tone neutralization)
        14 => 1.15, // qyd (去眼袋 v2 + lower tear-trough structural lift)
        17 => 1.55, // mow (去木偶纹)
        22 => 1.20, // sxb (去双下巴 v3, paired with tight submental ROI)
        38 => 0.85, // qyg (面部去油光 v3, calibrated + upper-eyelid soft protection)
        _ => 1.0,
    }
}

/// Project a face's 106 landmarks into the `edge x edge` ROI pixel coordinate frame.
pub(super) fn face_landmarks_in_roi(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<Vec<[f32; 2]>> {
    let face_id = context.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
    let fid = usize::try_from(face_id).ok()?;
    let face = context.analysis.context.faces.get(fid)?;
    if face.landmarks.len() != 106 {
        return None;
    }
    let [l, t, r, b] = rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let edge_f = edge as f64;
    let ox = (l + context.origin[0]) as f64;
    let oy = (t + context.origin[1]) as f64;
    let mut pts = Vec::with_capacity(106);
    for &[sx, sy] in &face.landmarks {
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let out_uv = context.crop.source_to_output([sx as f64, sy as f64]);
        let gx = out_uv[0] * context.canvas.0 as f64;
        let gy = out_uv[1] * context.canvas.1 as f64;
        let rx = ((gx - ox) * edge_f / rw) as f32;
        let ry = ((gy - oy) * edge_f / rh) as f32;
        pts.push([rx, ry]);
    }
    Some(pts)
}

fn fill_smooth_ellipse(
    grid: &mut [f32],
    edge: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    peak: f32,
) {
    if rx <= 0.5 || ry <= 0.5 {
        return;
    }
    let pad = 1.25f32;
    let x0 = ((cx - rx * pad).floor() as isize).max(0) as usize;
    let x1 = ((cx + rx * pad).ceil() as isize).min(edge as isize - 1) as usize;
    let y0 = ((cy - ry * pad).floor() as isize).max(0) as usize;
    let y1 = ((cy + ry * pad).ceil() as isize).min(edge as isize - 1) as usize;
    for y in y0..=y1 {
        let dy = (y as f32 + 0.5 - cy) / ry;
        let row = y * edge;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5 - cx) / rx;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 1.22 {
                let w = if d <= 0.85 {
                    peak
                } else {
                    let t = ((1.22 - d) / 0.37).clamp(0.0, 1.0);
                    peak * t * t * (3.0 - 2.0 * t)
                };
                if w > grid[row + x] {
                    grid[row + x] = w;
                }
            }
        }
    }
}

/// Rasterize strict landmark-based exclusion zones for `quzhi` (nostrils, septum, radix,
/// eyes + lashes, eyebrows, and mouth/lips) so dark anatomical features are never erased.
pub(super) fn rasterize_strict_mole_landmark_protection(lm: &[[f32; 2]], edge: usize) -> Vec<f32> {
    let mut prot = vec![0.0f32; edge * edge];
    if lm.len() != 106 {
        return prot;
    }
    let nose_w = (lm[83][0] - lm[77][0]).hypot(lm[83][1] - lm[77][1]).max(10.0);
    // Left nostril (`78,79`), right nostril (`84,85`), septum (`80`), and radix (`72`).
    let nl = [(lm[78][0] + lm[79][0]) * 0.5, (lm[78][1] + lm[79][1]) * 0.5];
    let nr = [(lm[84][0] + lm[85][0]) * 0.5, (lm[84][1] + lm[85][1]) * 0.5];
    let ns = lm[80];
    let n_rx = (nose_w * 0.30).max(5.0);
    let n_ry = (nose_w * 0.22).max(4.0);
    fill_smooth_ellipse(&mut prot, edge, nl[0], nl[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, nr[0], nr[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, ns[0], ns[1], n_rx * 0.85, n_ry * 0.85, 1.0);
    fill_smooth_ellipse(&mut prot, edge, lm[72][0], lm[72][1], (nose_w * 0.22).max(4.0), (nose_w * 0.22).max(4.0), 1.0);

    // Eyes + eyelashes, eyebrows, and mouth/lips bounding ellipses with generous margin.
    let groups: [(&[usize], f32, f32); 5] = [
        (&[33, 34, 35, 36, 37, 38, 39, 40, 41, 42], 1.32, 1.55), // left eye + lashes
        (&[87, 88, 89, 90, 91, 92, 93, 94, 95, 96], 1.32, 1.55), // right eye + lashes
        (&[43, 44, 45, 46, 47, 48, 49, 50, 51], 1.24, 1.55),     // left brow
        (&[97, 98, 99, 100, 101, 102, 103, 104, 105], 1.24, 1.55), // right brow
        (&[52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71], 1.18, 1.28), // mouth
    ];
    for (idxs, sx, sy) in groups {
        let (mut x0, mut x1, mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &i in idxs {
            x0 = x0.min(lm[i][0]);
            x1 = x1.max(lm[i][0]);
            y0 = y0.min(lm[i][1]);
            y1 = y1.max(lm[i][1]);
        }
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let rx = (0.5 * (x1 - x0) * sx).max(6.0);
        let ry = (0.5 * (y1 - y0) * sy).max(5.0);
        fill_smooth_ellipse(&mut prot, edge, cx, cy, rx, ry, 1.0);
    }
    prot
}

pub(super) struct UnderEyeZones {
    wocan: Vec<f32>,
    eyebag: Vec<f32>,
    dark_circle: Vec<f32>,
    cheek_ref: Vec<f32>,
}

/// Build anatomically separated under-eye masks in ROI `edge x edge` coordinates:
/// - `wocan`: pretarsal roll directly beneath the lower lash line (`0.03..0.25 * eye_w`)
/// - `eyebag`: structural eye-bag / tear-trough fold below the 卧蚕 (`0.22..0.64 * eye_w`)
/// - `dark_circle`: infraorbital vascular/pigment discoloration crescent (`0.05..0.58 * eye_w`)
/// - `cheek_ref`: clean adjacent upper-cheek skin reference (`0.68..0.98 * eye_w`)
pub(super) fn build_under_eye_zones_512(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<UnderEyeZones> {
    let lm = face_landmarks_in_roi(context, roi, rect, edge)?;
    let n = edge * edge;
    let mut wocan = vec![0.0f32; n];
    let mut eyebag = vec![0.0f32; n];
    let mut dark_circle = vec![0.0f32; n];
    let mut cheek_ref = vec![0.0f32; n];

    // Left eye: outer=35, lower_mid=33, inner=39, upper_mid=40
    // Right eye: inner=89, lower_mid=87, outer=93, upper_mid=94
    let eyes = [
        (lm[35], lm[33], lm[39], lm[40], true),
        (lm[89], lm[87], lm[93], lm[94], false),
    ];
    for (p_a, p_low, p_b, p_up, is_left) in eyes {
        let (p_left, p_right) = if p_a[0] <= p_b[0] { (p_a, p_b) } else { (p_b, p_a) };
        let vx = p_right[0] - p_left[0];
        let vy = p_right[1] - p_left[1];
        let eye_w = vx.hypot(vy);
        if !eye_w.is_finite() || eye_w < 8.0 {
            continue;
        }
        let ex = [vx / eye_w, vy / eye_w];
        // Downward perpendicular in image coordinates (+y is down)
        let mut ey = [-ex[1], ex[0]];
        if (p_low[0] - p_up[0]) * ey[0] + (p_low[1] - p_up[1]) * ey[1] < 0.0 {
            ey = [-ey[0], -ey[1]];
        }
        let c_mid = [(p_left[0] + p_right[0]) * 0.5, (p_left[1] + p_right[1]) * 0.5];
        let half_w = eye_w * 0.5;
        let low_sag = ((p_low[0] - c_mid[0]) * ey[0] + (p_low[1] - c_mid[1]) * ey[1]).max(0.0);

        let pad = eye_w * 1.25;
        let x0 = ((c_mid[0] - pad).floor() as isize).max(0) as usize;
        let x1 = ((c_mid[0] + pad).ceil() as isize).min(edge as isize - 1) as usize;
        let y0 = ((c_mid[1] - eye_w * 0.3).floor() as isize).max(0) as usize;
        let y1 = ((c_mid[1] + eye_w * 1.35).ceil() as isize).min(edge as isize - 1) as usize;

        for y in y0..=y1 {
            let row = y * edge;
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - c_mid[0];
                let dy = y as f32 + 0.5 - c_mid[1];
                let u = (dx * ex[0] + dy * ex[1]) / half_w; // [-1, +1] across eye
                if u.abs() > 1.20 {
                    continue;
                }
                let v = dx * ey[0] + dy * ey[1];
                // Lower eyelid curved bowl: sag at u=0, 0 at corners |u|=1
                let y_lid = low_sag * (1.0 - (u * u).min(1.0));
                let d_rel = (v - y_lid) / eye_w;
                if d_rel <= 0.0 || d_rel > 1.05 {
                    continue;
                }
                // Inner tear-trough bias: inner corner is u>0 for left eye, u<0 for right eye
                let inner_side = if is_left { u } else { -u };
                let u_env = |limit: f32| -> f32 {
                    let t = (1.0 - (u / limit).powi(2)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                // 1. Pretarsal `卧蚕` crescent directly below lower lash line
                if u.abs() < 0.94 && d_rel < 0.30 {
                    let g = (-((d_rel - 0.13) / 0.085).powi(2)).exp();
                    let w = (g * u_env(0.94)).clamp(0.0, 1.0);
                    if w > wocan[row + x] {
                        wocan[row + x] = w;
                    }
                }
                // 2. Structural eye-bag / tear-trough bulge BELOW 卧蚕
                if u.abs() < 1.12 && d_rel > 0.16 && d_rel < 0.72 {
                    let center_d = 0.39 - 0.04 * inner_side.clamp(-1.0, 1.0);
                    let g = (-((d_rel - center_d) / 0.145).powi(2)).exp();
                    let inner_boost = (1.0 + 0.15 * inner_side.clamp(-0.5, 1.0)).clamp(0.85, 1.15);
                    let w = (g * u_env(1.12) * inner_boost).clamp(0.0, 1.0);
                    if w > eyebag[row + x] {
                        eyebag[row + x] = w;
                    }
                }
                // 3. Vascular / pigment dark-circle crescent (strongest inner + infraorbital)
                if u.abs() < 1.08 && d_rel > 0.03 && d_rel < 0.64 {
                    let center_d = 0.28 - 0.05 * inner_side.clamp(-1.0, 1.0);
                    let g = (-((d_rel - center_d) / 0.17).powi(2)).exp();
                    let inner_boost = (1.0 + 0.20 * inner_side.clamp(-0.5, 1.0)).clamp(0.85, 1.2);
                    let w = (g * u_env(1.08) * inner_boost).clamp(0.0, 1.0);
                    if w > dark_circle[row + x] {
                        dark_circle[row + x] = w;
                    }
                }
                // 4. Clean upper-cheek skin reference band directly below tear trough
                if u.abs() < 0.85 && d_rel > 0.66 && d_rel < 0.98 {
                    let w = u_env(0.85);
                    if w > cheek_ref[row + x] {
                        cheek_ref[row + x] = w;
                    }
                }
            }
        }
    }
    Some(UnderEyeZones {
        wocan,
        eyebag,
        dark_circle,
        cheek_ref,
    })
}

fn box_blur_rgb_2d(rgb: &[f32], edge: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; edge * edge * 3];
    let mut dst = vec![0.0f32; edge * edge * 3];
    for y in 0..edge {
        let row = y * edge;
        for c in 0..3 {
            let mut sum = 0.0f32;
            let init_end = r.min(edge - 1);
            for x in 0..=init_end {
                sum += rgb[(row + x) * 3 + c];
            }
            for x in 0..edge {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(edge - 1);
                if x > 0 {
                    if x + r < edge {
                        sum += rgb[(row + x + r) * 3 + c];
                    }
                    if x > r {
                        sum -= rgb[(row + x - r - 1) * 3 + c];
                    }
                }
                tmp[(row + x) * 3 + c] = sum / (x1 - x0 + 1) as f32;
            }
        }
    }
    for x in 0..edge {
        for c in 0..3 {
            let mut sum = 0.0f32;
            let init_end = r.min(edge - 1);
            for y in 0..=init_end {
                sum += tmp[(y * edge + x) * 3 + c];
            }
            for y in 0..edge {
                let y0 = y.saturating_sub(r);
                let y1 = (y + r).min(edge - 1);
                if y > 0 {
                    if y + r < edge {
                        sum += tmp[((y + r) * edge + x) * 3 + c];
                    }
                    if y > r {
                        sum -= tmp[((y - r - 1) * edge + x) * 3 + c];
                    }
                }
                dst[(y * edge + x) * 3 + c] = sum / (y1 - y0 + 1) as f32;
            }
        }
    }
    dst
}

/// Apply calibrated stage gain plus anatomical safety-belt refinement:
/// - `qyg` (38): soft upper-eyelid darkening protection between eye and brow so bright eyelids stay clean.
/// - `hyq` (13) / `qyd` (14): smooth above-brow safety belt (prevents any residual forehead/hairline spill)
///   + gentle cheek-matched vascular neutralization (`hyq`) / tear-trough lift (`qyd`) + `wocan` protection.
pub(super) fn refine_stage_delta_512(
    stage: usize,
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    input_px: &[f32],
    mask_px: &[f32],
    delta_512: &mut [f32],
) -> Option<Vec<f32>> {
    let gain = stage_gain(stage);
    if (gain - 1.0).abs() > 1e-4 {
        for (d, &s) in delta_512.iter_mut().zip(input_px.iter()) {
            let scaled = *d * gain;
            *d = (s + scaled).clamp(0.0, 1.0) - s;
        }
    }

    // Soft upper-eyelid darkening protection for `qyg` (stage 38: facial shine removal)
    // so naturally bright/matte eyelids directly below eyebrows are never darkened.
    if stage == 38 {
        if let Some(lm) = face_landmarks_in_roi(context, roi, rect, edge) {
            let mut lid_prot = vec![0.0f32; edge * edge];
            let pairs: [(&[usize], &[usize]); 2] = [
                (&[35, 36, 37, 38, 39, 40, 41, 42], &[43, 44, 45, 46, 47, 48, 49, 50, 51]),
                (&[89, 90, 91, 92, 93, 94, 95, 96], &[97, 98, 99, 100, 101, 102, 103, 104, 105]),
            ];
            for (eye_idx, brow_idx) in pairs {
                let (mut ex0, mut ex1, mut ey_top) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY);
                for &i in eye_idx {
                    ex0 = ex0.min(lm[i][0]);
                    ex1 = ex1.max(lm[i][0]);
                    ey_top = ey_top.min(lm[i][1]);
                }
                let mut by_bot = f32::NEG_INFINITY;
                for &i in brow_idx {
                    by_bot = by_bot.max(lm[i][1]);
                }
                let eye_w = (ex1 - ex0).max(8.0);
                let cx = 0.5 * (ex0 + ex1);
                let cy = 0.5 * (ey_top + by_bot.min(ey_top));
                let rx = eye_w * 0.68;
                let ry = ((ey_top - by_bot).abs() * 0.65).max(eye_w * 0.24);
                fill_smooth_ellipse(&mut lid_prot, edge, cx, cy, rx, ry, 0.78);
            }
            for i in 0..edge * edge {
                let w = lid_prot[i];
                if w <= 1e-4 {
                    continue;
                }
                let p = i * 3;
                let dy = 0.299 * delta_512[p] + 0.587 * delta_512[p + 1] + 0.114 * delta_512[p + 2];
                if dy < 0.0 {
                    let keep = 1.0 - w;
                    delta_512[p] *= keep;
                    delta_512[p + 1] *= keep;
                    delta_512[p + 2] *= keep;
                }
            }
        }
        return None;
    }

    if !matches!(stage, 13 | 14 | 15) {
        return None;
    }

    // Smooth above-brow anatomical safety belt for under-eye models (`hyq` / `qyd` / `qwc`):
    // smoothly tapers any residual neural delta above the eyebrow arch down to 0.0 so forehead
    // and hairline shadows are 100% untouched.
    if let Some(lm) = face_landmarks_in_roi(context, roi, rect, edge) {
        let brow_y = [43, 44, 45, 46, 47, 48, 49, 50, 51, 97, 98, 99, 100, 101, 102, 103, 104, 105]
            .iter()
            .map(|&i| lm[i][1])
            .fold(f32::NEG_INFINITY, f32::max);
        let eye_y = 0.5 * (lm[33][1] + lm[87][1]);
        let band = (eye_y - brow_y).abs().max(12.0);
        let y_zero = brow_y;
        let y_full = brow_y + band * 0.65;
        if y_full > y_zero + 1.0 {
            for y in 0..edge {
                let yf = y as f32 + 0.5;
                if yf >= y_full {
                    break;
                }
                let keep = if yf <= y_zero {
                    0.0
                } else {
                    let t = ((yf - y_zero) / (y_full - y_zero)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                let row = y * edge * 3;
                for x in 0..edge * 3 {
                    delta_512[row + x] *= keep;
                }
            }
        }
    }

    let zones = build_under_eye_zones_512(context, roi, rect, edge)?;

    if stage == 13 || stage == 14 {
        // Compute current post-ONNX RGB and its low-frequency base so skin pores stay sharp.
        let mut cur_rgb = vec![0.0f32; edge * edge * 3];
        for i in 0..cur_rgb.len() {
            cur_rgb[i] = (input_px[i] + delta_512[i]).clamp(0.0, 1.0);
        }
        let low_rgb = box_blur_rgb_2d(&cur_rgb, edge, 7);

        // Measure clean upper-cheek reference skin RGB from `cheek_ref` pixels.
        let (mut sum_r, mut sum_g, mut sum_b, mut sum_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..edge * edge {
            let w = zones.cheek_ref[i] * mask_px[i];
            if w > 0.25 {
                let wf = w as f64;
                sum_r += low_rgb[i * 3] as f64 * wf;
                sum_g += low_rgb[i * 3 + 1] as f64 * wf;
                sum_b += low_rgb[i * 3 + 2] as f64 * wf;
                sum_w += wf;
            }
        }
        if sum_w > 20.0 {
            let ref_r = (sum_r / sum_w) as f32;
            let ref_g = (sum_g / sum_w) as f32;
            let ref_b = (sum_b / sum_w) as f32;
            let ref_y = (0.299 * ref_r + 0.587 * ref_g + 0.114 * ref_b).max(0.08);
            let ref_rn = ref_r / ref_y;
            let ref_gn = ref_g / ref_y;
            let ref_bn = ref_b / ref_y;

            if stage == 13 {
                // `去黑眼圈` (darkCircle / hyq): gentle cheek-matched vascular neutralization
                // complementing the 5-stage 3-pass neural model.
                for i in 0..edge * edge {
                    let w = zones.dark_circle[i] * mask_px[i];
                    if w <= 1e-4 {
                        continue;
                    }
                    let lr = low_rgb[i * 3];
                    let lg = low_rgb[i * 3 + 1];
                    let lb = low_rgb[i * 3 + 2];
                    let ly = (0.299 * lr + 0.587 * lg + 0.114 * lb).max(0.05);
                    let target_y = ly + (ref_y - ly).clamp(0.0, 0.20) * 0.20;
                    let tr = (target_y * ref_rn).clamp(0.0, 1.0);
                    let tg = (target_y * ref_gn).clamp(0.0, 1.0);
                    let tb = (target_y * ref_bn).clamp(0.0, 1.0);
                    let blend = (w * 0.38).clamp(0.0, 0.45);
                    let add_r = (tr - lr) * blend;
                    let add_g = (tg - lg) * blend;
                    let add_b = (tb - lb) * blend;
                    let p = i * 3;
                    delta_512[p] = (input_px[p] + delta_512[p] + add_r).clamp(0.0, 1.0) - input_px[p];
                    delta_512[p + 1] =
                        (input_px[p + 1] + delta_512[p + 1] + add_g).clamp(0.0, 1.0) - input_px[p + 1];
                    delta_512[p + 2] =
                        (input_px[p + 2] + delta_512[p + 2] + add_b).clamp(0.0, 1.0) - input_px[p + 2];
                }
            } else {
                // `去眼袋` (qyd): structural tear-trough shadow lift & bulge flattening strictly
                // in the lower eye-bag zone (below the pretarsal 卧蚕) while preserving skin texture.
                let wide_rgb = box_blur_rgb_2d(&cur_rgb, edge, 15);
                for i in 0..edge * edge {
                    let w = zones.eyebag[i] * mask_px[i];
                    if w <= 1e-4 {
                        continue;
                    }
                    let lr = low_rgb[i * 3];
                    let lg = low_rgb[i * 3 + 1];
                    let lb = low_rgb[i * 3 + 2];
                    let ly = (0.299 * lr + 0.587 * lg + 0.114 * lb).max(0.05);
                    let wr = wide_rgb[i * 3];
                    let wg = wide_rgb[i * 3 + 1];
                    let wb = wide_rgb[i * 3 + 2];
                    let flat_w = (w * 0.35).clamp(0.0, 0.45);
                    let shadow_lift = (ref_y - ly).clamp(0.0, 0.20) * 0.30 * w;
                    let add_r = (wr - lr) * flat_w + shadow_lift * ref_rn;
                    let add_g = (wg - lg) * flat_w + shadow_lift * ref_gn;
                    let add_b = (wb - lb) * flat_w + shadow_lift * ref_bn;
                    let p = i * 3;
                    delta_512[p] = (input_px[p] + delta_512[p] + add_r).clamp(0.0, 1.0) - input_px[p];
                    delta_512[p + 1] =
                        (input_px[p + 1] + delta_512[p + 1] + add_g).clamp(0.0, 1.0) - input_px[p + 1];
                    delta_512[p + 2] =
                        (input_px[p + 2] + delta_512[p + 2] + add_b).clamp(0.0, 1.0) - input_px[p + 2];
                }
            }
        }
    }

    // Return `wocan_512` protection mask (full weight for `qyd`/`qwc`, gentle 0.55 for `hyq`).
    let w_scale = if stage == 13 { 0.55f32 } else { 1.0f32 };
    if (w_scale - 1.0).abs() > 1e-4 {
        Some(zones.wocan.into_iter().map(|v| v * w_scale).collect())
    } else {
        Some(zones.wocan)
    }
}

pub(super) fn roi_mask_cached(
    cache: &mut Cache,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<CachedRoiMask>> {
    let key = RoiMaskKey {
        rect,
        edge,
        slot: roi.slot,
        semantic: roi.semantic,
        iris: roi.iris,
        mode: roi.mode,
    };
    if let Some(cached) = cache.roi_masks.get(&key) {
        return Ok(cached.clone());
    }
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let origin = context.origin;
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;

    let need_prot_dilation = matches!(roi.mode, MaskMode::StrictMole)
        || (roi.mode == MaskMode::Standard && (roi.semantic == 3 || roi.semantic == 2));
    let mut mask = Vec::with_capacity(edge * edge);
    let mut raw_skin = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut raw_prot = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut preserved = if roi.iris {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut face_skin_roi = if roi.mode == MaskMode::HairHalo {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    for y in 0..edge {
        let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
        for x in 0..edge {
            let px = (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
            if need_prot_dilation {
                let s = context.mask(px, py, roi.slot, roi.semantic);
                let mp = if context.makeup_protect {
                    context.makeup_protection(px, py)
                } else {
                    0.0
                };
                raw_skin.push((s * (1.0 - mp)).clamp(0.0, 1.0));
                raw_prot.push(context.protection(px, py, roi.slot));
            } else {
                mask.push(context.allowed(px, py, roi));
            }
            if roi.mode == MaskMode::HairHalo {
                face_skin_roi.push(context.mask(px, py, roi.slot, 3));
            }
            if roi.iris {
                preserved.push(context.mask(px, py, roi.slot, 16));
            }
        }
    }
    let mask_grid = match roi.mode {
        MaskMode::StrictMole => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 9, 4);
            let lm_prot = face_landmarks_in_roi(context, roi, rect, edge)
                .map(|lm| rasterize_strict_mole_landmark_protection(&lm, edge));
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p_seg = (prot_dil[i] * 2.0).clamp(0.0, 1.0);
                let p_lm = lm_prot.as_ref().map_or(0.0, |v| v[i]);
                let p = p_seg.max(p_lm);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::Standard if need_prot_dilation => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 3, 2);
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p = (prot_dil[i] * 1.35).clamp(0.0, 1.0);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::TeethDilated => dilate_blur_2d(&mask, edge, 5, 4),
        MaskMode::HairDilated(rad) => dilate_blur_2d(&mask, edge, rad, 4),
        MaskMode::HairHalo => {
            let mut halo = dilate_blur_2d(&mask, edge, 12, 5);
            for (m, &fs) in halo.iter_mut().zip(face_skin_roi.iter()) {
                let v = (*m * (1.0 - (fs * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
                *m = if v < (1.0 / 255.0) { 0.0 } else { v };
            }
            halo
        }
        MaskMode::Standard | MaskMode::IncludeLips => mask,
    };
    let any_nonzero = mask_grid.iter().any(|&m| m > 0.0);
    let use_grid_gate = need_prot_dilation
        || matches!(
            roi.mode,
            MaskMode::TeethDilated | MaskMode::HairDilated(_) | MaskMode::HairHalo
        );
    let mut gate_roi = vec![0u8; rw * rh];
    if any_nonzero {
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        for ly in 0..rh {
            let fy = (ly as f64 + 0.5) * edge_f / rh_f - 0.5;
            let gy = (t + ly as u32 + origin[1]) as f64;
            let row = ly * rw;
            for lx in 0..rw {
                let allowed = if use_grid_gate {
                    let fx = (lx as f64 + 0.5) * edge_f / rw_f - 0.5;
                    bilinear(fx, fy, edge, edge, |px, py| mask_grid[py * edge + px]) > 0.0
                } else {
                    let gx = (l + lx as u32 + origin[0]) as f64;
                    context.allowed(gx, gy, roi) > 0.0
                };
                if allowed {
                    gate_roi[row + lx] = 1;
                }
            }
        }
    }
    let mask_512 = SourceMask::new(edge, edge, mask_grid)?;
    let preserved_512 = if roi.iris {
        Some(SourceMask::new(edge, edge, preserved)?)
    } else {
        None
    };
    let arc = Arc::new(CachedRoiMask {
        mask_512,
        preserved_512,
        any_nonzero,
        gate_roi,
    });
    cache.roi_masks.insert(key, arc.clone());
    Ok(arc)
}

