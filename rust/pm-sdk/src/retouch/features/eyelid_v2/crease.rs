//! Map the six styles to a crease, its support mask and luminance-dependent gain.
use super::sampling::sat8_round_even;
use super::{AppliedKey, EyelidStyle, GENERATOR_PIXELS, GENERATOR_SIZE};

#[inline]
pub(super) fn piecewise_slider(val: f64, v0: f64, v50: f64, v100: f64) -> f64 {
    let v = val.clamp(0.0, 100.0);
    if v <= 50.0 {
        v0 + (v50 - v0) * (v / 50.0)
    } else {
        v50 + (v100 - v50) * ((v - 50.0) / 50.0)
    }
}

pub(super) struct StyleNorm {
    pub(super) style: EyelidStyle,
    w: f64,
    l: f64,
    h_lat: f64,
    h_med: f64,
    l_lat: f64,
    l_med: f64,
}

pub(super) fn normalize_style(key: AppliedKey) -> StyleNorm {
    let mut w = piecewise_slider(f64::from(key.width), -10.0, 0.0, 20.0);
    let mut l = piecewise_slider(f64::from(key.length), -15.0, 0.0, 15.0);
    let mut h_lat = piecewise_slider(f64::from(key.lateral_height), -20.0, 0.0, 30.0);
    let mut h_med = piecewise_slider(f64::from(key.medial_height), -20.0, 0.0, 30.0);
    let mut l_lat = piecewise_slider(f64::from(key.lateral_length), -15.0, 0.0, 15.0);
    let mut l_med = piecewise_slider(f64::from(key.medial_length), -15.0, 0.0, 15.0);
    match key.style {
        EyelidStyle::Open => {
            h_lat -= w.max(0.0) / 2.5;
        }
        EyelidStyle::Flat => {
            w -= 2.0;
            h_med -= 4.5;
            l_lat -= 6.5;
            l_med += 4.0;
        }
        EyelidStyle::Parallel => {
            w += 6.0;
            h_lat -= 4.0;
        }
        EyelidStyle::Eu => {
            w += 5.0;
            l -= 2.0;
            h_med -= 3.0;
        }
        EyelidStyle::Moon | EyelidStyle::Single => {}
    }
    StyleNorm {
        style: key.style,
        w,
        l,
        h_lat,
        h_med,
        l_lat,
        l_med,
    }
}

#[inline]
fn style_base_lift(style: EyelidStyle, u_ml: f64) -> f64 {
    let u = u_ml.clamp(0.0, 1.0);
    let arch = (std::f64::consts::PI * u).sin();
    match style {
        EyelidStyle::Open => 0.010 + 0.145 * u.powf(0.65) + 0.032 * arch,
        // Flat and Parallel share the same template. The medial taper and
        // lateral shortening for Flat are already applied by normalize_style.
        EyelidStyle::Flat | EyelidStyle::Parallel => 0.132 + 0.018 * u + 0.018 * arch,
        EyelidStyle::Eu => 0.150 + 0.022 * u + 0.045 * arch,
        EyelidStyle::Moon => 0.035 + 0.135 * arch.max(0.0).powf(1.10),
        EyelidStyle::Single => 0.0,
    }
}

/// Least-squares polynomial fit `sum_{k=0..=deg} c[k] * x^k` via partial-pivoting Gaussian solve.
fn polyfit(xs: &[f64], ys: &[f64], deg: usize) -> Vec<f64> {
    let m = (deg + 1).min(xs.len().max(1));
    let mut ata = vec![0.0_f64; m * m];
    let mut aty = vec![0.0_f64; m];
    let mut xp = vec![1.0_f64; m];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        xp[0] = 1.0;
        for k in 1..m {
            xp[k] = xp[k - 1] * x;
        }
        for r in 0..m {
            aty[r] += xp[r] * y;
            for c in 0..m {
                ata[r * m + c] += xp[r] * xp[c];
            }
        }
    }
    // Small Tikhonov regularization guards against nearly collinear points.
    for i in 0..m {
        ata[i * m + i] += 1e-12;
    }
    for col in 0..m {
        let mut pivot = col;
        let mut best = ata[col * m + col].abs();
        for r in (col + 1)..m {
            let v = ata[r * m + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if pivot != col {
            for c in col..m {
                ata.swap(col * m + c, pivot * m + c);
            }
            aty.swap(col, pivot);
        }
        let diag = ata[col * m + col];
        if diag.abs() < 1e-15 {
            continue;
        }
        for r in (col + 1)..m {
            let f = ata[r * m + col] / diag;
            ata[r * m + col] = 0.0;
            for c in (col + 1)..m {
                ata[r * m + c] -= f * ata[col * m + c];
            }
            aty[r] -= f * aty[col];
        }
    }
    let mut coeffs = vec![0.0_f64; m];
    for r in (0..m).rev() {
        let mut s = aty[r];
        for c in (r + 1)..m {
            s -= ata[r * m + c] * coeffs[c];
        }
        let diag = ata[r * m + r];
        coeffs[r] = if diag.abs() > 1e-15 { s / diag } else { 0.0 };
    }
    coeffs
}

#[inline]
fn polyval(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn fit_poly4_and_sample(
    xs: &[f64],
    ys: &[f64],
    x_start: f64,
    x_end: f64,
    n_samples: usize,
) -> (Vec<f64>, Vec<f64>) {
    let x_min = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let x_max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let xm = 0.5 * (x_min + x_max);
    let scale = (0.5 * (x_max - x_min)).max(1.0);
    let xn: Vec<f64> = xs.iter().map(|&x| (x - xm) / scale).collect();
    let deg = 4.min(xs.len().saturating_sub(1).max(1));
    let coeffs = polyfit(&xn, ys, deg);
    let lo = x_start.clamp(0.0, 255.0);
    let hi = x_end.clamp(0.0, 255.0);
    let mut ox = Vec::with_capacity(n_samples);
    let mut oy = Vec::with_capacity(n_samples);
    let denom = (n_samples.saturating_sub(1)).max(1) as f64;
    for i in 0..n_samples {
        let x = lo + (hi - lo) * (i as f64 / denom);
        let y = polyval(&coeffs, (x - xm) / scale);
        ox.push(x);
        oy.push(y);
    }
    (ox, oy)
}

fn interp_1d(x: f64, xp: &[f64], yp: &[f64]) -> f64 {
    let n = xp.len();
    if n == 0 {
        return 0.0;
    }
    if x <= xp[0] {
        return yp[0];
    }
    if x >= xp[n - 1] {
        return yp[n - 1];
    }
    for i in 0..(n - 1) {
        if x <= xp[i + 1] {
            let denom = (xp[i + 1] - xp[i]).max(1e-9);
            let t = (x - xp[i]) / denom;
            return yp[i] + (yp[i + 1] - yp[i]) * t;
        }
    }
    yp[n - 1]
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_crease_curve_256(
    upper_pts_256: &[[f32; 2]; 5],
    lower_brow_256: &[[f32; 2]; 5],
    is_left: bool,
    style: EyelidStyle,
    l: f64,
    w: f64,
    h_lat: f64,
    h_med: f64,
    l_lat: f64,
    l_med: f64,
    n_samples: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut up: Vec<[f64; 2]> = upper_pts_256
        .iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1])])
        .collect();
    up.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut br: Vec<[f64; 2]> = lower_brow_256
        .iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1])])
        .collect();
    br.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let br_x: Vec<f64> = br.iter().map(|p| p[0]).collect();
    let br_y: Vec<f64> = br.iter().map(|p| p[1]).collect();
    let up_x: Vec<f64> = up.iter().map(|p| p[0]).collect();
    let up_y: Vec<f64> = up.iter().map(|p| p[1]).collect();

    let x_min = up[0][0];
    let x_max = up[up.len() - 1][0];
    let span = (x_max - x_min).max(8.0);
    let up_u: Vec<f64> = up_x.iter().map(|&x| (x - x_min) / span).collect();
    let lid_poly = polyfit(&up_u, &up_y, 3.min(up.len().saturating_sub(1)));

    let mut s_x = Vec::with_capacity(33);
    let mut base_y = Vec::with_capacity(33);
    for i in 0..33 {
        let su = i as f64 / 32.0;
        let u_ml = if is_left { 1.0 - su } else { su };
        let lid_y = polyval(&lid_poly, su);
        s_x.push(x_min + su * span);
        base_y.push(lid_y - style_base_lift(style, u_ml) * span);
    }

    let (pts_x, mut pts_y) = fit_poly4_and_sample(&s_x, &base_y, x_min, x_max, 256);

    // Medial/lateral quadratic height adjustments matching `guide.py::_adjust_medial_lateral_heights`.
    let px_min = pts_x.iter().copied().fold(f64::INFINITY, f64::min);
    let px_max = pts_x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if px_max - px_min >= 2.0 {
        let x_mid = 0.5 * (px_min + px_max);
        let x_q1 = 0.5 * (px_min + x_mid);
        let x_q3 = 0.5 * (x_mid + px_max);
        let half_span = (x_mid - px_min).max(1e-4);
        let h_left = if is_left { h_lat } else { h_med };
        let h_right = if is_left { h_med } else { h_lat };
        for i in 0..pts_x.len() {
            let x = pts_x[i];
            let wl = if style == EyelidStyle::Open && !is_left {
                if x <= x_q1 {
                    (x - px_min) / (x_q1 - px_min).max(1e-4)
                } else if x <= x_q3 {
                    1.0 - (x - x_q1) / (x_q3 - x_q1).max(1e-4)
                } else {
                    0.0
                }
            } else if x < x_mid {
                (x_mid - x) / half_span
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let wr = if style == EyelidStyle::Open && is_left {
                if x >= x_q3 {
                    1.0 - (x - x_q3) / (px_max - x_q3).max(1e-4)
                } else if x > x_q1 {
                    (x - x_q1) / (x_q3 - x_q1).max(1e-4)
                } else {
                    0.0
                }
            } else if x > x_mid {
                (x - x_mid) / half_span
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            pts_y[i] -= wl * wl * h_left + wr * wr * h_right;
        }
    }

    // Width is a vertical shift in the already normalized 256 eye tile.
    for i in 0..pts_x.len() {
        let x = pts_x[i];
        if style == EyelidStyle::Open {
            let u = (x - x_min) / span;
            let u_ml = (if is_left { 1.0 - u } else { u }).clamp(0.0, 1.0);
            pts_y[i] -= u_ml.sqrt() * w;
        } else {
            pts_y[i] -= w;
        }
        let brow_y = interp_1d(x, &br_x, &br_y);
        let lid_y = polyval(&lid_poly, ((x - x_min) / span).clamp(0.0, 1.0));
        let y_floor = lid_y - 2.0;
        let y_ceil = (brow_y + (0.08 * span).max(6.0)).min(y_floor);
        pts_y[i] = pts_y[i].clamp(y_ceil, y_floor);
    }

    let px_per_unit = span / 150.0;
    let ext_lat = (l + l_lat) * px_per_unit;
    let ext_med = if style == EyelidStyle::Open {
        0.0
    } else {
        (l + l_med) * px_per_unit
    };
    let (raw_start, raw_end) = if is_left {
        (x_min - ext_lat, x_max + ext_med)
    } else {
        (x_min - ext_med, x_max + ext_lat)
    };
    let mut x_start = raw_start.min(x_min + 0.18 * span).max(4.0);
    let mut x_end = raw_end.max(x_max - 0.18 * span).min(251.0);
    if x_end - x_start < 12.0 {
        x_start = x_min.max(4.0);
        x_end = x_max.min(251.0);
    }

    let (cx, mut cy) = fit_poly4_and_sample(&pts_x, &pts_y, x_start, x_end, n_samples);
    for i in 0..cx.len() {
        let x = cx[i];
        let brow_y = interp_1d(x, &br_x, &br_y);
        let lid_y = interp_1d(x, &up_x, &up_y);
        let y_floor = lid_y
            + if style == EyelidStyle::Open {
                2.0
            } else {
                -1.0
            };
        let y_ceil = (brow_y + (0.06 * span).max(5.0)).min(y_floor);
        cy[i] = cy[i].clamp(y_ceil, y_floor);
    }
    (cx, cy)
}

fn draw_line_8conn(mask: &mut [u8], size: usize, mut x0: i32, mut y0: i32, x1: i32, y1: i32) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && y0 >= 0 && (x0 as usize) < size && (y0 as usize) < size {
            mask[y0 as usize * size + x0 as usize] = 255;
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn rasterize_curve_mask(cx: &[f64], cy: &[f64], size: usize) -> Vec<u8> {
    let mut canvas = vec![0u8; size * size];
    if cx.is_empty() {
        return canvas;
    }
    let max_i = (size - 1) as i32;
    let mut prev_x = (cx[0].trunc() as i32).clamp(0, max_i);
    let mut prev_y = (cy[0].trunc() as i32).clamp(0, max_i);
    canvas[prev_y as usize * size + prev_x as usize] = 255;
    for i in 1..cx.len() {
        let nx = (cx[i].trunc() as i32).clamp(0, max_i);
        let ny = (cy[i].trunc() as i32).clamp(0, max_i);
        draw_line_8conn(&mut canvas, size, prev_x, prev_y, nx, ny);
        prev_x = nx;
        prev_y = ny;
    }
    canvas
}

fn dilate_box_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let trow = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            let mut m = 0u8;
            for &v in &srow[lo..=hi] {
                if v > m {
                    m = v;
                }
            }
            trow[x] = m;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let lo = y.saturating_sub(radius);
        let hi = (y + radius).min(h - 1);
        let orow = &mut out[y * w..(y + 1) * w];
        for py in lo..=hi {
            let trow = &tmp[py * w..(py + 1) * w];
            for x in 0..w {
                if trow[x] > orow[x] {
                    orow[x] = trow[x];
                }
            }
        }
    }
    out
}

/// Exact OpenCV `cv2.GaussianBlur(src, (21, 21), 0)` (`sigma = 0.3*((21-1)*0.5 - 1) + 0.8 = 3.5`).
fn gaussian_blur_21_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    const R: usize = 10;
    const SIGMA: f64 = 3.5;
    let mut kernel = [0.0_f32; 2 * R + 1];
    let mut sum = 0.0_f64;
    for i in 0..kernel.len() {
        let d = i as f64 - R as f64;
        let v = (-0.5 * (d / SIGMA) * (d / SIGMA)).exp();
        kernel[i] = v as f32;
        sum += v;
    }
    for k in &mut kernel {
        *k = (*k as f64 / sum) as f32;
    }
    // Reflect-101 border matching OpenCV default BORDER_DEFAULT.
    let reflect = |idx: isize, n: usize| -> usize {
        let mut i = idx;
        let max = n as isize - 1;
        if max <= 0 {
            return 0;
        }
        while i < 0 || i > max {
            if i < 0 {
                i = -i;
            }
            if i > max {
                i = 2 * max - i;
            }
        }
        i as usize
    };
    let mut tmp = vec![0.0_f32; w * h];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let trow = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let px = reflect(x as isize + ki as isize - R as isize, w);
                acc += f32::from(srow[px]) * kw;
            }
            trow[x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let orow = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let py = reflect(y as isize + ki as isize - R as isize, h);
                acc += tmp[py * w + x] * kw;
            }
            orow[x] = sat8_round_even(acc);
        }
    }
    out
}

fn build_support_mask_from_wide(wide_line: &[u8], size: usize) -> Vec<u8> {
    let mut min_x = size;
    let mut max_x = 0usize;
    let mut col_min_y = vec![size; size];
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            if wide_line[row + x] != 0 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                if y < col_min_y[x] {
                    col_min_y[x] = y;
                }
            }
        }
    }
    if min_x > max_x {
        return vec![0u8; size * size];
    }
    let y_left = col_min_y[min_x];
    let y_right = col_min_y[max_x];
    for v in &mut col_min_y[..min_x] {
        *v = y_left;
    }
    for v in &mut col_min_y[(max_x + 1)..] {
        *v = y_right;
    }
    for x in (min_x + 1)..max_x {
        if col_min_y[x] >= size {
            col_min_y[x] = col_min_y[x - 1];
        }
    }
    let mut filled = vec![0u8; size * size];
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            if y >= col_min_y[x] {
                filled[row + x] = 255;
            }
        }
    }
    let dilated = dilate_box_u8(&filled, size, size, 3);
    gaussian_blur_21_u8(&dilated, size, size)
}

pub(super) fn build_crease_guide(
    upper_pts_256: &[[f32; 2]; 5],
    lower_brow_256: &[[f32; 2]; 5],
    is_left: bool,
    cfg: &StyleNorm,
) -> (Vec<u8>, Vec<u8>) {
    if cfg.style == EyelidStyle::Single {
        return (vec![0u8; GENERATOR_PIXELS], vec![0u8; GENERATOR_PIXELS]);
    }
    let (cx, cy) = compute_crease_curve_256(
        upper_pts_256,
        lower_brow_256,
        is_left,
        cfg.style,
        cfg.l,
        cfg.w,
        cfg.h_lat,
        cfg.h_med,
        cfg.l_lat,
        cfg.l_med,
        1000,
    );
    let (wx, wy) = compute_crease_curve_256(
        upper_pts_256,
        lower_brow_256,
        is_left,
        cfg.style,
        15.0,
        cfg.w,
        cfg.h_lat,
        cfg.h_med,
        15.0,
        15.0,
        1000,
    );
    let line = rasterize_curve_mask(&cx, &cy, GENERATOR_SIZE);
    let guide = dilate_box_u8(&line, GENERATOR_SIZE, GENERATOR_SIZE, 1);
    let wide = rasterize_curve_mask(&wx, &wy, GENERATOR_SIZE);
    let support = build_support_mask_from_wide(&wide, GENERATOR_SIZE);
    (guide, support)
}

#[inline]
fn rgb_to_gray_u8(r: u8, g: u8, b: u8) -> u8 {
    sat8_round_even(0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b))
}

pub(super) fn measure_top_half_luma(rgb_u8: &[u8], guide_u8: &[u8]) -> f64 {
    let mut vals: Vec<u8> = Vec::with_capacity(1024);
    for (p, &g) in guide_u8.iter().enumerate() {
        if g == 0 {
            continue;
        }
        let base = p * 3;
        let gray = rgb_to_gray_u8(rgb_u8[base], rgb_u8[base + 1], rgb_u8[base + 2]);
        if gray > 0 {
            vals.push(gray);
        }
    }
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable();
    let half = &vals[vals.len() / 2..];
    let sum: u64 = half.iter().map(|&v| u64::from(v)).sum();
    sum as f64 / half.len() as f64
}

pub(super) fn compute_guide_scale(v_luma: f64, d: f64) -> f64 {
    let t = (v_luma - 70.0) / 130.0;
    let g_lo = 0.05 + 0.05 * t;
    let g_hi = 0.20 + 0.30 * t;
    let d_clamped = d.clamp(0.2, 0.5);
    (g_lo + (g_hi - g_lo) * d_clamped).clamp(0.02, 1.0)
}

pub(super) fn compute_luminance_adaptive_gain(
    dg_hwc: &[f32],
    guide_u8: &[u8],
    v_luma: f64,
    d: f64,
) -> f32 {
    let mut neg_u8 = vec![0u8; dg_hwc.len()];
    for (dst, &v) in neg_u8.iter_mut().zip(dg_hwc.iter()) {
        *dst = sat8_round_even(-255.0 * v);
    }
    let j = measure_top_half_luma(&neg_u8, guide_u8);
    let gain = if d > 0.5 {
        if j > 1e-4 {
            let r = (v_luma * 0.5) / j;
            if r.is_finite() {
                1.0 + ((d - 0.5) / 0.5) * (r - 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        }
        .clamp(0.0, 4.0)
    } else {
        (d / 0.2).min(1.0)
    };
    gain as f32
}
