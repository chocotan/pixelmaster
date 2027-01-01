use super::*;
use pm_render_contract::gpu_abi::retouch_constants as blend;

/// The deployed sub-heads may exceed the main mask, so retain the full-strength
/// union. Calibrate confidence before applying either slider. With texture
/// retention off, the acne slider owns everything outside the spot component.
/// Keep in sync with MODE_BLEMISH_MULTIHEAD in retouch_composite.wgsl.
#[inline]
pub(in crate::retouch) fn blemish_coverage(masks: &[f32], acne: f32, spot: f32) -> f32 {
    let calibrated = |m: f32| {
        let m = m.clamp(0.0, 1.0);
        let t = ((m - blend::BLEMISH_CONFIDENCE_START) / blend::BLEMISH_CONFIDENCE_WIDTH)
            .clamp(0.0, 1.0);
        m * (t * t * (3.0 - 2.0 * t))
    };
    let total = calibrated(masks[0].max(masks[1]).max(masks[2]));
    let freckles = calibrated(masks[2]);
    (total - freckles) * acne + freckles * spot
}

/// Blend a single row (`ly` within `patch`, spanning `lx_start..lx_end`) of a sparse delta patch
/// into `rgb_row`, where `lx = lx_start` maps to `rgb_row[dst_x0 * 3..]`.
#[inline]
fn apply_sparse_patch_row(
    rgb_row: &mut [f32],
    dst_x0: usize,
    stage_idx: usize,
    patch: &SparseDeltaPatch,
    ly: usize,
    pw: usize,
    lx_start: usize,
    lx_end: usize,
    deg: f32,
    wk: f32,
    sub: SparseSubParams,
) {
    let src_row = ly * pw * 3;
    let m_row = ly * pw;
    if stage_idx == StageId::FaceBlemish.index() {
        if let Some(mm) = patch.multihead_masks.as_deref() {
            let a_val = sub.blemish_acne.clamp(0.0, 1.0);
            let f_val = sub.blemish_spot.clamp(0.0, 1.0);
            let smask = patch.body_mask.as_deref();
            for lx in lx_start..lx_end {
                let mask_val = smask.map_or(1.0, |m| m[m_row + lx]);
                let mask_gate = dsp::smoothstep(blend::BLEMISH_MASK_START, blend::BLEMISH_MASK_END, mask_val);
                if mask_gate <= 0.0 {
                    continue;
                }
                let s = src_row + lx * 3;
                let eff_p = blemish_coverage(&mm[s..s + 3], a_val, f_val) * mask_gate;
                let alpha = (deg * eff_p).clamp(0.0, 1.0);
                if alpha > 1e-4 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + patch.delta[s] * alpha).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + patch.delta[s + 1] * alpha).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + patch.delta[s + 2] * alpha).clamp(0.0, 1.0);
                }
            }
            return;
        }
    }
    if stage_idx == StageId::DoubleChin.index() {
        // The RGB endpoint includes learned shading. The shadow control adds only the contour pass.
        if deg <= 0.0 {
            return;
        }
        let rem = sub.sxb_master * sub.sxb_cd;
        let yy = sub.sxb_master * sub.sxb_yy;
        let jmask = if yy > 0.0 {
            patch.wocan_mask.as_deref()
        } else {
            None
        };
        let smask = patch.body_mask.as_deref();
        for lx in lx_start..lx_end {
            let gate = smask.map_or(1.0, |sm| sm[m_row + lx].clamp(0.0, 1.0));
            if gate <= 1e-4 {
                continue;
            }
            let d = (dst_x0 + (lx - lx_start)) * 3;
            let s = src_row + lx * 3;
            let mut rr = rgb_row[d];
            let mut gg = rgb_row[d + 1];
            let mut bb = rgb_row[d + 2];
            let mut touched = false;
            if rem > 0.0 {
                let dr = patch.delta[s];
                let dg = patch.delta[s + 1];
                let db = patch.delta[s + 2];
                if dr != 0.0 || dg != 0.0 || db != 0.0 {
                    let rg = rem * gate;
                    rr = (rr + dr * rg).clamp(0.0, 1.0);
                    gg = (gg + dg * rg).clamp(0.0, 1.0);
                    bb = (bb + db * rg).clamp(0.0, 1.0);
                    touched = true;
                }
            }
            if let Some(jm) = jmask {
                let sw = (yy * jm[m_row + lx] * gate).clamp(0.0, 1.0);
                if sw > 1e-4 {
                    let lum = 0.299 * rr + 0.587 * gg + 0.114 * bb;
                    let ht = ((lum - blend::SXB_SHADOW_LUMA_START) / blend::SXB_SHADOW_LUMA_WIDTH)
                        .clamp(0.0, 1.0);
                    let head = ht * ht * (3.0 - 2.0 * ht);
                    let eff = sw * head;
                    let [red, green, blue] = blend::SXB_SHADOW_ABSORPTION;
                    rr = (rr * (1.0 - eff * red)).clamp(0.0, 1.0);
                    gg = (gg * (1.0 - eff * green)).clamp(0.0, 1.0);
                    bb = (bb * (1.0 - eff * blue)).clamp(0.0, 1.0);
                    touched = true;
                }
            }
            if touched {
                rgb_row[d] = rr;
                rgb_row[d + 1] = gg;
                rgb_row[d + 2] = bb;
            }
        }
    } else if (stage_idx == StageId::NasolabialFolds.index()
        && patch.body_mask.is_none()
        && (sub.flw_left > 0.0 || sub.flw_right > 0.0))
        || (stage_idx == StageId::EyelidTape.index()
            && patch.body_mask.is_none()
            && (sub.sypt_left > 0.0 || sub.sypt_right > 0.0))
    {
        let (left_deg, right_deg) = if stage_idx == StageId::NasolabialFolds.index() {
            (sub.flw_left, sub.flw_right)
        } else {
            (sub.sypt_left, sub.sypt_right)
        };
        let smask = patch.wocan_mask.as_deref();
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let eff = if let Some(sm) = smask {
                    let sr = sm[m_row + lx].clamp(0.0, 1.0);
                    (left_deg * (1.0 - sr) + right_deg * sr).clamp(0.0, 1.0)
                } else {
                    deg
                };
                if eff > 1e-4 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + dr * eff).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + dg * eff).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + db * eff).clamp(0.0, 1.0);
                }
            }
        }
    } else if stage_idx == StageId::BeardShadow.index() || stage_idx == StageId::BeardStubble.index() {
        let hp = sub.huxu_protect.clamp(0.0, 1.0);
        let bcore = if hp > blend::QHQ_PROTECT_MIN {
            patch.wocan_mask.as_deref()
        } else {
            None
        };
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let eff = if let Some(bc) = bcore {
                    deg * (1.0 - blend::QHQ_PROTECT_STRENGTH * hp * bc[m_row + lx]).clamp(0.0, 1.0)
                } else {
                    deg
                };
                if eff > 1e-4 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + dr * eff).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + dg * eff).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + db * eff).clamp(0.0, 1.0);
                }
            }
        }
    } else if let Some(bmask) = &patch.body_mask {
        for lx in lx_start..lx_end {
            let m = bmask[m_row + lx];
            let ratio = if stage_idx == StageId::BodyNeutralGray.index() {
                crate::retouch::neutral_gray::degree_ratio(m, deg)
            } else {
                (m / blend::MASK_ALPHA_NORM).clamp(0.0, 1.0) * deg
            };
            if ratio > 1e-4 {
                let d = (dst_x0 + (lx - lx_start)) * 3;
                let s = src_row + lx * 3;
                rgb_row[d] = (rgb_row[d] + patch.delta[s] * ratio).clamp(0.0, 1.0);
                rgb_row[d + 1] = (rgb_row[d + 1] + patch.delta[s + 1] * ratio).clamp(0.0, 1.0);
                rgb_row[d + 2] = (rgb_row[d + 2] + patch.delta[s + 2] * ratio).clamp(0.0, 1.0);
            }
        }
    } else if let Some(wmask) = patch.wocan_mask.as_deref().filter(|_| wk > 0.0) {
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let eff = deg * (1.0 - wk * wmask[m_row + lx]).clamp(0.0, 1.0);
                if eff > 0.0 {
                    let d = (dst_x0 + (lx - lx_start)) * 3;
                    rgb_row[d] = (rgb_row[d] + dr * eff).clamp(0.0, 1.0);
                    rgb_row[d + 1] = (rgb_row[d + 1] + dg * eff).clamp(0.0, 1.0);
                    rgb_row[d + 2] = (rgb_row[d + 2] + db * eff).clamp(0.0, 1.0);
                }
            }
        }
    } else {
        for lx in lx_start..lx_end {
            let s = src_row + lx * 3;
            let dr = patch.delta[s];
            let dg = patch.delta[s + 1];
            let db = patch.delta[s + 2];
            if dr != 0.0 || dg != 0.0 || db != 0.0 {
                let d = (dst_x0 + (lx - lx_start)) * 3;
                rgb_row[d] = (rgb_row[d] + dr * deg).clamp(0.0, 1.0);
                rgb_row[d + 1] = (rgb_row[d + 1] + dg * deg).clamp(0.0, 1.0);
                rgb_row[d + 2] = (rgb_row[d + 2] + db * deg).clamp(0.0, 1.0);
            }
        }
    }
}

pub(in crate::retouch) fn apply_sparse_patches(
    rgb: &mut [f32],
    width: usize,
    stage_idx: usize,
    patches: &[SparseDeltaPatch],
    degree: f32,
    sub: SparseSubParams,
) {
    let deg = registry::square_roi_degree(stage_idx, degree) / 100.0;
    let wk = sub.wocan_keep.clamp(0.0, 1.0);
    let row_stride = width * 3;
    for patch in patches {
        let [l, t, r, b] = patch.rect;
        let pw = (r - l) as usize;
        let ph = (b - t) as usize;
        if pw == 0 || ph == 0 {
            continue;
        }
        let l_off = l as usize;
        if ph >= 32 && pw * ph >= 16_384 {
            let y0 = t as usize * row_stride;
            let y1 = b as usize * row_stride;
            rgb[y0..y1]
                .par_chunks_exact_mut(row_stride)
                .enumerate()
                .for_each(|(ly, dst_row)| {
                    apply_sparse_patch_row(
                        dst_row, l_off, stage_idx, patch, ly, pw, 0, pw, deg, wk, sub,
                    );
                });
        } else {
            for ly in 0..ph {
                let row_start = (t as usize + ly) * row_stride;
                let dst_row = &mut rgb[row_start..row_start + row_stride];
                apply_sparse_patch_row(
                    dst_row, l_off, stage_idx, patch, ly, pw, 0, pw, deg, wk, sub,
                );
            }
        }
    }
}

pub(in crate::retouch) fn apply_sparse_patches_row(
    rgb_row: &mut [f32],
    row_y: u32,
    x_offset: u32,
    row_w: usize,
    stage_idx: usize,
    patches: &[SparseDeltaPatch],
    degree: f32,
    sub: SparseSubParams,
) {
    let deg = registry::square_roi_degree(stage_idx, degree) / 100.0;
    let wk = sub.wocan_keep.clamp(0.0, 1.0);
    let x_end = x_offset + row_w as u32;
    for patch in patches {
        let [l, t, r, b] = patch.rect;
        if row_y < t || row_y >= b || r <= x_offset || l >= x_end {
            continue;
        }
        let ly = (row_y - t) as usize;
        let pw = (r - l) as usize;
        let cx0 = l.max(x_offset);
        let cx1 = r.min(x_end);
        let lx_start = (cx0 - l) as usize;
        let lx_end = (cx1 - l) as usize;
        let dst_x0 = (cx0 - x_offset) as usize;
        apply_sparse_patch_row(
            rgb_row, dst_x0, stage_idx, patch, ly, pw, lx_start, lx_end, deg, wk, sub,
        );
    }
}
