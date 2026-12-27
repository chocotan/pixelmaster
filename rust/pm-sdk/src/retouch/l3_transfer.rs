//! Linear-light L3 color transfer over cached L2 retouch frames + neutral-gray micro-texture restore.
use super::*;

static SRGB_TO_LIN: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let v = i as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    })
});

const LIN_LUT_LEN: usize = 4096;

static LIN_TO_SRGB: std::sync::LazyLock<[u8; LIN_LUT_LEN + 1]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let v = (i as f32 / LIN_LUT_LEN as f32).clamp(0.0, 1.0);
        let s = if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    })
});

#[inline]
fn lin_to_srgb_u8(v: f32) -> u8 {
    let idx = (v.clamp(0.0, 1.0) * LIN_LUT_LEN as f32 + 0.5) as usize;
    LIN_TO_SRGB[idx.min(LIN_LUT_LEN)]
}

#[cfg(test)]
pub(super) fn transfer_l3_after_l2(
    base_l1: &Frame,
    l2_rgba: &[u8],
    l2_offset: [u32; 2],
    live_l3: Frame,
) -> Result<Frame> {
    transfer_l3_after_l2_slices(
        &base_l1.rgba,
        base_l1.width,
        base_l1.height,
        l2_rgba,
        l2_offset,
        live_l3,
        false,
    )
}

pub(super) fn transfer_l3_after_l2_slices(
    base_rgba: &[u8],
    base_w_u32: u32,
    base_h_u32: u32,
    l2_rgba: &[u8],
    l2_offset: [u32; 2],
    mut live_l3: Frame,
    fast_interactive: bool,
) -> Result<Frame> {
    let out_w = live_l3.width as usize;
    let out_h = live_l3.height as usize;
    let base_w = base_w_u32 as usize;
    let ox = l2_offset[0] as usize;
    let oy = l2_offset[1] as usize;
    anyhow::ensure!(
        ox + out_w <= base_w && oy + out_h <= base_h_u32 as usize,
        "L3 region exceeds cached L1/L2 extent"
    );
    anyhow::ensure!(
        base_rgba.len() == l2_rgba.len() && live_l3.rgba.len() == out_w * out_h * 4,
        "L1/L2/L3 buffer size mismatch"
    );
    const EPS: f32 = 0.004;
    const RING_OFFSETS: [(isize, isize); 16] = [
        (-8, 0), (8, 0), (0, -8), (0, 8),
        (-6, -6), (6, -6), (-6, 6), (6, 6),
        (-16, 0), (16, 0), (0, -16), (0, 16),
        (-11, -11), (11, -11), (-11, 11), (11, 11),
    ];
    let srgb_to_lin = &*SRGB_TO_LIN;
    let base_stride = base_w * 4;
    let out_stride = out_w * 4;
    let use_clean_nb = !fast_interactive && out_w >= 8 && out_h >= 8;
    let l3_src = if use_clean_nb {
        live_l3.rgba.clone()
    } else {
        Vec::new()
    };
    live_l3
        .rgba
        .par_chunks_exact_mut(out_stride)
        .enumerate()
        .for_each(|(row, g3_row)| {
            let b_start = (oy + row) * base_stride + ox * 4;
            let b1_row = &base_rgba[b_start..b_start + out_stride];
            let r2_row = &l2_rgba[b_start..b_start + out_stride];
            for px in 0..out_w {
                let i = px * 4;
                let (r1, g1, b1) = (b1_row[i], b1_row[i + 1], b1_row[i + 2]);
                let (r2, g2, b2) = (r2_row[i], r2_row[i + 1], r2_row[i + 2]);
                if r2 == r1 && g2 == g1 && b2 == b1 {
                    continue;
                }
                let (r3, g3, b3) = (g3_row[i], g3_row[i + 1], g3_row[i + 2]);
                if r3 == r1 && g3 == g1 && b3 == b1 {
                    g3_row[i] = r2;
                    g3_row[i + 1] = g2;
                    g3_row[i + 2] = b2;
                    continue;
                }
                let l1r = srgb_to_lin[r1 as usize];
                let l1g = srgb_to_lin[g1 as usize];
                let l1b = srgb_to_lin[b1 as usize];
                let l2r = srgb_to_lin[r2 as usize];
                let l2g = srgb_to_lin[g2 as usize];
                let l2b = srgb_to_lin[b2 as usize];
                let l3r = srgb_to_lin[r3 as usize];
                let l3g = srgb_to_lin[g3 as usize];
                let l3b = srgb_to_lin[b3 as usize];

                let mut mr = ((l3r + EPS) / (l1r + EPS)).min(16.0);
                let mut mg = ((l3g + EPS) / (l1g + EPS)).min(16.0);
                let mut mb = ((l3b + EPS) / (l1b + EPS)).min(16.0);

                if use_clean_nb {
                    let l2_diff = ((r2 as i32 - r1 as i32).abs())
                        .max((g2 as i32 - g1 as i32).abs())
                        .max((b2 as i32 - b1 as i32).abs()) as f32
                        * (1.0 / 255.0);
                    if l2_diff > 0.025 {
                        let mut w_sum = 0.0f32;
                        let mut sum_mr = 0.0f32;
                        let mut sum_mg = 0.0f32;
                        let mut sum_mb = 0.0f32;
                        let max_x = out_w as isize - 1;
                        let max_y = out_h as isize - 1;
                        for &(dx, dy) in &RING_OFFSETS {
                            let nx = (px as isize + dx).clamp(0, max_x) as usize;
                            let ny = (row as isize + dy).clamp(0, max_y) as usize;
                            let nb_b = (oy + ny) * base_stride + (ox + nx) * 4;
                            let nb_l3 = ny * out_stride + nx * 4;
                            let (nr1, ng1, nb1) =
                                (base_rgba[nb_b], base_rgba[nb_b + 1], base_rgba[nb_b + 2]);
                            let (nr2, ng2, nb2) =
                                (l2_rgba[nb_b], l2_rgba[nb_b + 1], l2_rgba[nb_b + 2]);
                            let nb_change = ((nr2 as i32 - nr1 as i32).abs())
                                .max((ng2 as i32 - ng1 as i32).abs())
                                .max((nb2 as i32 - nb1 as i32).abs())
                                as f32
                                * (1.0 / 255.0);
                            let nb_col_dist = ((nr2 as i32 - r2 as i32).abs()
                                + (ng2 as i32 - g2 as i32).abs()
                                + (nb2 as i32 - b2 as i32).abs())
                                as f32
                                * (1.0 / (3.0 * 255.0));
                            let w = (-nb_change * 32.0 - nb_col_dist * 12.0).exp();
                            if w > 1e-3 {
                                let nl1r = srgb_to_lin[nr1 as usize];
                                let nl1g = srgb_to_lin[ng1 as usize];
                                let nl1b = srgb_to_lin[nb1 as usize];
                                let nl3r = srgb_to_lin[l3_src[nb_l3] as usize];
                                let nl3g = srgb_to_lin[l3_src[nb_l3 + 1] as usize];
                                let nl3b = srgb_to_lin[l3_src[nb_l3 + 2] as usize];
                                sum_mr += w * ((nl3r + EPS) / (nl1r + EPS)).min(16.0);
                                sum_mg += w * ((nl3g + EPS) / (nl1g + EPS)).min(16.0);
                                sum_mb += w * ((nl3b + EPS) / (nl1b + EPS)).min(16.0);
                                w_sum += w;
                            }
                        }
                        if w_sum > 0.15 {
                            let inv_w = 1.0 / w_sum;
                            let t = ((l2_diff - 0.025) / 0.060).clamp(0.0, 1.0);
                            let smooth = t * t * (3.0 - 2.0 * t);
                            let conf = ((w_sum - 0.15) / 1.35).clamp(0.0, 1.0);
                            let blend = smooth * conf;
                            mr += (sum_mr * inv_w - mr) * blend;
                            mg += (sum_mg * inv_w - mg) * blend;
                            mb += (sum_mb * inv_w - mb) * blend;
                        }
                    }
                }

                let mut or = (l2r + EPS) * mr - EPS;
                let mut og = (l2g + EPS) * mg - EPS;
                let mut ob = (l2b + EPS) * mb - EPS;

                let c1 = l1r.max(l1g).max(l1b) - l1r.min(l1g).min(l1b);
                let c3 = l3r.max(l3g).max(l3b) - l3r.min(l3g).min(l3b);
                if c1 > 0.004 && c3 < c1 * 0.25 {
                    let sat_ratio = (c3 / (c1 * 0.25)).clamp(0.0, 1.0);
                    let y_out = 0.2126 * or + 0.7152 * og + 0.0722 * ob;
                    or = y_out + (or - y_out) * sat_ratio;
                    og = y_out + (og - y_out) * sat_ratio;
                    ob = y_out + (ob - y_out) * sat_ratio;
                }

                g3_row[i] = lin_to_srgb_u8(or);
                g3_row[i + 1] = lin_to_srgb_u8(og);
                g3_row[i + 2] = lin_to_srgb_u8(ob);
            }
        });
    Ok(live_l3)
}

pub(super) fn crop_rgba_slice(rgba: &[u8], full_w: u32, rect: [u32; 4]) -> Vec<u8> {
    let [rx, ry, rw, rh] = rect;
    let row_bytes = rw as usize * 4;
    let full_stride = full_w as usize * 4;
    let mut out = vec![0; row_bytes * rh as usize];
    for row in 0..rh as usize {
        let from = (ry as usize + row) * full_stride + rx as usize * 4;
        let to = row * row_bytes;
        out[to..to + row_bytes].copy_from_slice(&rgba[from..from + row_bytes]);
    }
    out
}

/// Restore or soften fine skin micro-texture (`keep_texture` in `[0, 1]`, neutral at `0.5`)
/// when AI NeutralGray smoothing (`stage == 2`) is active, strictly gated by the face skin mask.
#[cfg(test)]
pub(crate) fn apply_neutral_gray_keep_texture(
    rgb: &mut [f32],
    base_rgba: &[u8],
    face_mask: Option<&[f32]>,
    width: usize,
    height: usize,
    ng_strength: f32,
    keep_texture: f32,
) {
    apply_neutral_gray_keep_texture_with_source(
        rgb,
        base_rgba,
        None,
        face_mask,
        width,
        height,
        ng_strength,
        keep_texture,
    );
}

#[cfg(test)]
pub(super) fn apply_neutral_gray_keep_texture_with_source(
    rgb: &mut [f32],
    base_rgba: &[u8],
    pre_ng_rgb: Option<&[f32]>,
    face_mask: Option<&[f32]>,
    width: usize,
    height: usize,
    ng_strength: f32,
    keep_texture: f32,
) {
    let ng_deg = (ng_strength / 100.0).clamp(0.0, 1.0);
    let delta_kt = keep_texture.clamp(0.0, 1.0) - 0.5;
    if ng_deg <= 1e-4 || delta_kt.abs() <= 1e-3 || width < 3 || height < 3 {
        return;
    }
    let n = width * height;
    if rgb.len() != n * 3 || base_rgba.len() != n * 4 {
        return;
    }
    if let Some(m) = face_mask {
        if m.len() != n {
            return;
        }
    }
    let inv = 1.0f32 / 255.0;
    let src_buf: Vec<f32> = if delta_kt > 0.0 {
        if let Some(pre) = pre_ng_rgb.filter(|s| s.len() == n * 3) {
            pre.to_vec()
        } else {
            let mut v = vec![0.0f32; n * 3];
            for (dst, px) in v.chunks_exact_mut(3).zip(base_rgba.chunks_exact(4)) {
                dst[0] = px[0] as f32 * inv;
                dst[1] = px[1] as f32 * inv;
                dst[2] = px[2] as f32 * inv;
            }
            v
        }
    } else {
        rgb.to_vec()
    };
    let mut tmp = vec![0.0f32; n * 3];
    let mut low = vec![0.0f32; n * 3];
    let r = ((width.max(height) as f32 / 2048.0).max(1.0) * 2.0).round() as usize;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(width - 1);
            let inv_cnt = 1.0 / (x1 - x0 + 1) as f32;
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for nx in x0..=x1 {
                let p = (row + nx) * 3;
                sr += src_buf[p];
                sg += src_buf[p + 1];
                sb += src_buf[p + 2];
            }
            let d = (row + x) * 3;
            tmp[d] = sr * inv_cnt;
            tmp[d + 1] = sg * inv_cnt;
            tmp[d + 2] = sb * inv_cnt;
        }
    }
    for y in 0..height {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(height - 1);
        let inv_cnt = 1.0 / (y1 - y0 + 1) as f32;
        for x in 0..width {
            let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
            for ny in y0..=y1 {
                let p = (ny * width + x) * 3;
                sr += tmp[p];
                sg += tmp[p + 1];
                sb += tmp[p + 2];
            }
            let d = (y * width + x) * 3;
            low[d] = sr * inv_cnt;
            low[d + 1] = sg * inv_cnt;
            low[d + 2] = sb * inv_cnt;
        }
    }
    let gain = if delta_kt > 0.0 {
        (delta_kt * 2.0) * 0.72 * ng_deg
    } else {
        (-delta_kt * 2.0) * 0.35 * ng_deg
    };
    for i in 0..n {
        let m = face_mask.map_or(1.0, |ms| ms[i]);
        if m <= 1e-4 {
            continue;
        }
        let w = (gain * m).clamp(0.0, 0.85);
        let p = i * 3;
        if delta_kt > 0.0 {
            for c in 0..3 {
                let hf = (src_buf[p + c] - low[p + c]).clamp(-0.12, 0.12);
                rgb[p + c] = (rgb[p + c] + hf * w).clamp(0.0, 1.0);
            }
        } else {
            for c in 0..3 {
                rgb[p + c] = (rgb[p + c] + (low[p + c] - rgb[p + c]) * w).clamp(0.0, 1.0);
            }
        }
    }
}
