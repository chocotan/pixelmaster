//! CPU brush inpainting with a coarse-to-fine harmonic solver.
use image::{GrayImage, RgbImage};

/// Multi-scale harmonic interpolation with local texture matching.
/// Used by `InpaintEngine::Fast` ("快速消除 · 极速") for instant small-object / brush cleanup.
pub fn fast_inpaint_roi(image: &RgbImage, mask: &GrayImage) -> RgbImage {
    let (w, h) = image.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let n = wu * hu;
    if n == 0 {
        return image.clone();
    }

    // Build floating-point RGB + binary hole array
    let mut r = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let mut hole = vec![false; n];
    for y in 0..hu {
        for x in 0..wu {
            let i = y * wu + x;
            let p = image.get_pixel(x as u32, y as u32).0;
            r[i] = p[0] as f32;
            g[i] = p[1] as f32;
            b[i] = p[2] as f32;
            hole[i] = mask.get_pixel(x as u32, y as u32)[0] > 127;
        }
    }

    // Coarse-to-fine pyramid pull-push initialization so large holes converge in few iterations
    solve_harmonic_pyramid(&mut r, &mut g, &mut b, &hole, wu, hu, 0);

    // Estimate local background high-frequency noise std around boundary ring so result isn't waxy
    let mut var_sum = 0.0f32;
    let mut var_cnt = 0u32;
    for y in 1..hu.saturating_sub(1) {
        for x in 1..wu.saturating_sub(1) {
            let i = y * wu + x;
            if hole[i] {
                continue;
            }
            if hole[i - 1] || hole[i + 1] || hole[i - wu] || hole[i + wu] {
                let lum = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
                let avg = 0.25
                    * ((0.299 * r[i - 1] + 0.587 * g[i - 1] + 0.114 * b[i - 1])
                        + (0.299 * r[i + 1] + 0.587 * g[i + 1] + 0.114 * b[i + 1])
                        + (0.299 * r[i - wu] + 0.587 * g[i - wu] + 0.114 * b[i - wu])
                        + (0.299 * r[i + wu] + 0.587 * g[i + wu] + 0.114 * b[i + wu]));
                let d = lum - avg;
                var_sum += d * d;
                var_cnt += 1;
            }
        }
    }
    let grain_std = if var_cnt > 8 {
        (var_sum / var_cnt as f32).sqrt().clamp(0.0, 5.5) * 0.55
    } else {
        0.0
    };

    let mut out = image.clone();
    for y in 0..hu {
        for x in 0..wu {
            let i = y * wu + x;
            if !hole[i] {
                continue;
            }
            // Deterministic lightweight pseudo-grain matching surrounding background
            let hash = ((x as u32).wrapping_mul(374_761_393)
                ^ (y as u32).wrapping_mul(668_265_263))
            .wrapping_mul(1_274_126_177);
            let u = ((hash ^ (hash >> 16)) & 0xFFFF) as f32 / 65535.0 - 0.5;
            let n_val = u * 2.0 * grain_std;
            out.put_pixel(
                x as u32,
                y as u32,
                image::Rgb([
                    (r[i] + n_val).round().clamp(0.0, 255.0) as u8,
                    (g[i] + n_val).round().clamp(0.0, 255.0) as u8,
                    (b[i] + n_val).round().clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    out
}

fn solve_harmonic_pyramid(
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    hole: &[bool],
    w: usize,
    h: usize,
    depth: usize,
) {
    let any_hole = hole.iter().any(|&v| v);
    if !any_hole {
        return;
    }

    if w > 8 && h > 8 && depth < 6 {
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let cn = cw * ch;
        let mut cr = vec![0.0f32; cn];
        let mut cg = vec![0.0f32; cn];
        let mut cb = vec![0.0f32; cn];
        let mut chole = vec![true; cn];

        for cy in 0..ch {
            for cx in 0..cw {
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut valid = 0u32;
                for dy in 0..2 {
                    let sy = (cy * 2 + dy).min(h - 1);
                    for dx in 0..2 {
                        let sx = (cx * 2 + dx).min(w - 1);
                        let si = sy * w + sx;
                        if !hole[si] {
                            sr += r[si];
                            sg += g[si];
                            sb += b[si];
                            valid += 1;
                        }
                    }
                }
                let ci = cy * cw + cx;
                if valid > 0 {
                    cr[ci] = sr / valid as f32;
                    cg[ci] = sg / valid as f32;
                    cb[ci] = sb / valid as f32;
                    chole[ci] = false;
                }
            }
        }

        solve_harmonic_pyramid(&mut cr, &mut cg, &mut cb, &chole, cw, ch, depth + 1);

        // Bilinear upsample coarse solution into hole pixels
        for y in 0..h {
            let fy = (y as f32) * 0.5;
            let y0 = (fy.floor() as usize).min(ch - 1);
            let y1 = (y0 + 1).min(ch - 1);
            let ty = fy - y0 as f32;
            for x in 0..w {
                let i = y * w + x;
                if !hole[i] {
                    continue;
                }
                let fx = (x as f32) * 0.5;
                let x0 = (fx.floor() as usize).min(cw - 1);
                let x1 = (x0 + 1).min(cw - 1);
                let tx = fx - x0 as f32;
                let i00 = y0 * cw + x0;
                let i10 = y0 * cw + x1;
                let i01 = y1 * cw + x0;
                let i11 = y1 * cw + x1;
                let bilerp = |arr: &[f32]| -> f32 {
                    let top = arr[i00] * (1.0 - tx) + arr[i10] * tx;
                    let bot = arr[i01] * (1.0 - tx) + arr[i11] * tx;
                    top * (1.0 - ty) + bot * ty
                };
                r[i] = bilerp(&cr);
                g[i] = bilerp(&cg);
                b[i] = bilerp(&cb);
            }
        }
    } else {
        // Base case: initialize holes to mean valid color
        let (mut sr, mut sg, mut sb, mut cnt) = (0.0f32, 0.0f32, 0.0f32, 0u32);
        for i in 0..(w * h) {
            if !hole[i] {
                sr += r[i];
                sg += g[i];
                sb += b[i];
                cnt += 1;
            }
        }
        if cnt > 0 {
            let (mr, mg, mb) = (sr / cnt as f32, sg / cnt as f32, sb / cnt as f32);
            for i in 0..(w * h) {
                if hole[i] {
                    r[i] = mr;
                    g[i] = mg;
                    b[i] = mb;
                }
            }
        }
    }

    // Successive over-relaxation (SOR) Gauss-Seidel harmonic smoothing
    let iters = if depth == 0 { 16 } else { 24 };
    let omega = 1.55f32;
    for _ in 0..iters {
        for y in 0..h {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                if !hole[i] {
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let i_l = y * w + xm;
                let i_r = y * w + xp;
                let i_u = ym * w + x;
                let i_d = yp * w + x;
                let nr = 0.25 * (r[i_l] + r[i_r] + r[i_u] + r[i_d]);
                let ng = 0.25 * (g[i_l] + g[i_r] + g[i_u] + g[i_d]);
                let nb = 0.25 * (b[i_l] + b[i_r] + b[i_u] + b[i_d]);
                r[i] = (r[i] + omega * (nr - r[i])).clamp(0.0, 255.0);
                g[i] = (g[i] + omega * (ng - g[i])).clamp(0.0, 255.0);
                b[i] = (b[i] + omega * (nb - b[i])).clamp(0.0, 255.0);
            }
        }
    }
}
