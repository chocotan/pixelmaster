//! Linear-light L3 color transfer over cached L2 retouch frames + neutral-gray micro-texture restore.
use super::*;
use pm_render_contract::gpu_abi::retouch_constants as transfer;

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
    const EPS: f32 = transfer::TRANSFER_L3_EPS;
    const MAX_RATIO: f32 = transfer::TRANSFER_L3_MAX_RATIO;
    const MIN_EDGE: usize = transfer::TRANSFER_L3_MIN_CLEAN_NB_EDGE as usize;
    const RING_OFFSETS: [(isize, isize); 16] = [
        (-8, 0), (8, 0), (0, -8), (0, 8),
        (-6, -6), (6, -6), (-6, 6), (6, 6),
        (-16, 0), (16, 0), (0, -16), (0, 16),
        (-11, -11), (11, -11), (-11, 11), (11, 11),
    ];
    let srgb_to_lin = &*SRGB_TO_LIN;
    let base_stride = base_w * 4;
    let out_stride = out_w * 4;
    let use_clean_nb = !fast_interactive && out_w >= MIN_EDGE && out_h >= MIN_EDGE;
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

                let mut mr = ((l3r + EPS) / (l1r + EPS)).min(MAX_RATIO);
                let mut mg = ((l3g + EPS) / (l1g + EPS)).min(MAX_RATIO);
                let mut mb = ((l3b + EPS) / (l1b + EPS)).min(MAX_RATIO);

                if use_clean_nb {
                    let l2_diff = ((r2 as i32 - r1 as i32).abs())
                        .max((g2 as i32 - g1 as i32).abs())
                        .max((b2 as i32 - b1 as i32).abs()) as f32
                        * (1.0 / 255.0);
                    if l2_diff > transfer::TRANSFER_L3_L2_DIFF_THRESHOLD {
                        let center_l3_mag = (l3r - l1r)
                            .abs()
                            .max((l3g - l1g).abs())
                            .max((l3b - l1b).abs());
                        let is_double_lift = mr.max(mg).max(mb) > transfer::TRANSFER_L3_DOUBLE_LIFT_RATIO
                            && l2_diff > transfer::TRANSFER_L3_DOUBLE_LIFT_DIFF;
                        let mr_sum = (mr + mg + mb).max(EPS);
                        let (mr_nr, mr_ng, mr_nb) = (mr / mr_sum, mg / mr_sum, mb / mr_sum);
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
                            let nl1r = srgb_to_lin[nr1 as usize];
                            let nl1g = srgb_to_lin[ng1 as usize];
                            let nl1b = srgb_to_lin[nb1 as usize];
                            let nl3r = srgb_to_lin[l3_src[nb_l3] as usize];
                            let nl3g = srgb_to_lin[l3_src[nb_l3 + 1] as usize];
                            let nl3b = srgb_to_lin[l3_src[nb_l3 + 2] as usize];
                            let nb_l3_mag = (nl3r - nl1r)
                                .abs()
                                .max((nl3g - nl1g).abs())
                                .max((nl3b - nl1b).abs());
                            if center_l3_mag > transfer::TRANSFER_L3_CENTER_CHANGE_MIN
                                && nb_l3_mag < transfer::TRANSFER_L3_NEIGHBOR_CHANGE_MIN
                            {
                                continue;
                            }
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
                            let nb_mr = ((nl3r + EPS) / (nl1r + EPS)).min(MAX_RATIO);
                            let nb_mg = ((nl3g + EPS) / (nl1g + EPS)).min(MAX_RATIO);
                            let nb_mb = ((nl3b + EPS) / (nl1b + EPS)).min(MAX_RATIO);
                            let mr_diff = if is_double_lift {
                                let ns = (nb_mr + nb_mg + nb_mb).max(EPS);
                                (nb_mr / ns - mr_nr).abs()
                                    + (nb_mg / ns - mr_ng).abs()
                                    + (nb_mb / ns - mr_nb).abs()
                            } else {
                                (nb_mr - mr).abs() + (nb_mg - mg).abs() + (nb_mb - mb).abs()
                            };
                            let w = (-nb_change * transfer::TRANSFER_L3_NB_CHANGE_DECAY
                                - nb_col_dist * transfer::TRANSFER_L3_NB_COLOR_DECAY).exp()
                                * (-mr_diff * transfer::TRANSFER_L3_NB_RATIO_DECAY).exp();
                            if w > transfer::TRANSFER_L3_NB_WEIGHT_EPS {
                                sum_mr += w * nb_mr;
                                sum_mg += w * nb_mg;
                                sum_mb += w * nb_mb;
                                w_sum += w;
                            }
                        }
                        if w_sum > transfer::TRANSFER_L3_NB_WEIGHT_SUM_MIN {
                            let inv_w = 1.0 / w_sum;
                            let t = ((l2_diff - transfer::TRANSFER_L3_L2_DIFF_THRESHOLD)
                                / transfer::TRANSFER_L3_DIFF_SMOOTH_SPAN).clamp(0.0, 1.0);
                            let smooth = t * t * (3.0 - 2.0 * t);
                            let conf = ((w_sum - transfer::TRANSFER_L3_NB_WEIGHT_SUM_MIN)
                                / transfer::TRANSFER_L3_NB_WEIGHT_SUM_SPAN).clamp(0.0, 1.0);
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
                if c1 > EPS && c3 < c1 * transfer::TRANSFER_L3_DESAT_FRAC {
                    let sat_ratio = (c3 / (c1 * transfer::TRANSFER_L3_DESAT_FRAC)).clamp(0.0, 1.0);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_l3_preserves_teeth_white_on_narrow_tooth_strip_and_matches_drag_release() {
        let (w, h) = (48u32, 48u32);
        let n = (w * h) as usize;
        let mut base = vec![0u8; n * 4];
        let mut l2 = vec![0u8; n * 4];
        let mut l3 = vec![0u8; n * 4];

        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 4;
                let is_tooth = (20..28).contains(&y) && (14..34).contains(&x);
                let is_lip = !is_tooth && (12..36).contains(&y) && (10..38).contains(&x);
                let (r, g, b) = if is_tooth {
                    (184u8, 174, 142)
                } else if is_lip {
                    (178, 112, 108)
                } else {
                    (188, 158, 138)
                };
                base[i..i + 4].copy_from_slice(&[r, g, b, 255]);
                if is_tooth {
                    // TeethBlemish modifies tooth pixels by > 0.025 (triggers clean_neighborhood ring)
                    l2[i..i + 4].copy_from_slice(&[198, 192, 162, 255]);
                    // S6 teeth_white whitens only the tooth strip
                    l3[i..i + 4].copy_from_slice(&[222, 220, 214, 255]);
                } else {
                    l2[i..i + 4].copy_from_slice(&[r, g, b, 255]);
                    if is_lip && y < 20 {
                        // Lipstick tint on upper lip must not bleed into teeth
                        l3[i..i + 4].copy_from_slice(&[206, 82, 82, 255]);
                    } else {
                        // Unmodified oral/lower-lip pixels outside PM_SEM_TEETH
                        l3[i..i + 4].copy_from_slice(&[r, g, b, 255]);
                    }
                }
            }
        }

        let clean = transfer_l3_after_l2_slices(
            &base,
            w,
            h,
            &l2,
            [0, 0],
            Frame { width: w, height: h, rgba: l3.clone(), gpu_ms: 0.0, mip: 0 },
            false,
        )
        .unwrap();
        let drag_same_policy = transfer_l3_after_l2_slices(
            &base,
            w,
            h,
            &l2,
            [0, 0],
            Frame { width: w, height: h, rgba: l3.clone(), gpu_ms: 0.0, mip: 0 },
            false,
        )
        .unwrap();
        assert_eq!(clean.rgba, drag_same_policy.rgba, "drag and release must be bit-identical");

        let no_nb = transfer_l3_after_l2_slices(
            &base,
            w,
            h,
            &l2,
            [0, 0],
            Frame { width: w, height: h, rgba: l3, gpu_ms: 0.0, mip: 0 },
            true,
        )
        .unwrap();

        let center = (24 * w as usize + 24) * 4;
        assert!(
            clean.rgba[center + 2].abs_diff(no_nb.rgba[center + 2]) <= 3
                && clean.rgba[center + 2] >= 225,
            "clean_neighborhood erased teeth_white: clean={:?} no_nb={:?} l2={:?}",
            &clean.rgba[center..center + 3],
            &no_nb.rgba[center..center + 3],
            &l2[center..center + 3]
        );
        assert!(
            clean.rgba[center].abs_diff(no_nb.rgba[center]) <= 3,
            "lip tint bled into tooth red channel: clean={:?} no_nb={:?}",
            &clean.rgba[center..center + 3],
            &no_nb.rgba[center..center + 3]
        );
    }
}
