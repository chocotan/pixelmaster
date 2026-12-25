use super::*;

#[inline]
pub(super) fn patch_feather_weight(
    full_lx: usize,
    full_ly: usize,
    full_rw: usize,
    full_rh: usize,
) -> f32 {
    let bw = (full_rw as f32 * 0.12).max(2.0);
    let bh = (full_rh as f32 * 0.12).max(2.0);
    let dx = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
    let dy = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
    let tx = (dx / bw).clamp(0.0, 1.0);
    let ty = (dy / bh).clamp(0.0, 1.0);
    (tx * tx * (3.0 - 2.0 * tx)) * (ty * ty * (3.0 - 2.0 * ty))
}

/// Seamless `Σ(w * delta) / Σw` partition-of-unity normalization for multi-tile `StageId::HairFlyaway`.
/// Each worker uses one union-width scratch row; ROI summation order stays unchanged.
pub(super) fn normalize_qsf_patches(patches: &mut [SparseDeltaPatch], weights: &[Vec<f32>]) {
    if patches.is_empty() || patches.len() != weights.len() {
        return;
    }
    let mut ux0 = u32::MAX;
    let mut uy0 = u32::MAX;
    let mut ux1 = 0u32;
    let mut uy1 = 0u32;
    for p in patches.iter() {
        let [l, t, r, b] = p.rect;
        if r > l && b > t {
            ux0 = ux0.min(l);
            uy0 = uy0.min(t);
            ux1 = ux1.max(r);
            uy1 = uy1.max(b);
        }
    }
    let uw = ux1.saturating_sub(ux0) as usize;
    if uw == 0 || uy1 <= uy0 {
        return;
    }
    struct Rows<'a> {
        top: u32,
        bottom: u32,
        left: usize,
        width: usize,
        weights: &'a [f32],
        delta: &'a mut [f32],
    }
    const BAND_ROWS: u32 = 32;
    let mut bands: Vec<Vec<Rows<'_>>> = (0..(uy1 - uy0).div_ceil(BAND_ROWS))
        .map(|_| Vec::new())
        .collect();
    for (patch, weights) in patches.iter_mut().zip(weights) {
        let [l, t, r, b] = patch.rect;
        if r <= l || b <= t {
            continue;
        }
        let width = (r - l) as usize;
        let mut delta = patch.delta.as_mut_slice();
        let mut weights = weights.as_slice();
        let mut top = t;
        while top < b {
            let band = ((top - uy0) / BAND_ROWS) as usize;
            let bottom = b.min(top.saturating_add(BAND_ROWS - (top - uy0) % BAND_ROWS));
            let len = (bottom - top) as usize * width;
            let (rows, tail) = delta.split_at_mut(len * 3);
            let (w_rows, w_tail) = weights.split_at(len);
            bands[band].push(Rows {
                top,
                bottom,
                left: (l - ux0) as usize,
                width,
                weights: w_rows,
                delta: rows,
            });
            delta = tail;
            weights = w_tail;
            top = bottom;
        }
    }
    bands
        .into_par_iter()
        .enumerate()
        .for_each(|(band, mut patches)| {
            let mut w_sum = vec![0.0f32; uw];
            let top = uy0 + band as u32 * BAND_ROWS;
            for gy in top..uy1.min(top.saturating_add(BAND_ROWS)) {
                w_sum.fill(0.0);
                for patch in &patches {
                    if gy < patch.top || gy >= patch.bottom {
                        continue;
                    }
                    let row = (gy - patch.top) as usize * patch.width;
                    let sums = &mut w_sum[patch.left..][..patch.width];
                    for (sum, weight) in sums.iter_mut().zip(&patch.weights[row..][..patch.width]) {
                        *sum += weight;
                    }
                }
                for patch in &mut patches {
                    if gy < patch.top || gy >= patch.bottom {
                        continue;
                    }
                    let row = (gy - patch.top) as usize * patch.width;
                    let weights = &patch.weights[row..][..patch.width];
                    let delta = &mut patch.delta[row * 3..][..patch.width * 3];
                    let sums = &w_sum[patch.left..][..patch.width];
                    for ((rgb, &weight), &total) in delta.chunks_exact_mut(3).zip(weights).zip(sums)
                    {
                        if weight > 0.0 && total > 1e-6 {
                            let inv = 1.0 / total;
                            rgb[0] *= inv;
                            rgb[1] *= inv;
                            rgb[2] *= inv;
                        }
                    }
                }
            }
        });
}

/// Prevent double-addition in overlap zones when a single stage splits an anatomical region
/// into multiple overlapping ROIs (e.g. long limbs in `body_blemish_rois`, clasped `hands`,
/// or adjacent `upper_bodies` armpits). Divides overlapping pixels by `total_weight.max(1.0)`
/// so summed patches form a smooth partition of unity (`<= 1.0`).
pub(super) fn normalize_overlapping_patches(
    patches: &mut [SparseDeltaPatch],
    meta: &[PatchOverlapMeta],
    do_feather: bool,
) {
    let n = patches.len();
    if n <= 1 || meta.len() != n {
        return;
    }
    let mut has_overlap = false;
    let mut ux0 = u32::MAX;
    let mut uy0 = u32::MAX;
    let mut ux1 = 0u32;
    let mut uy1 = 0u32;
    for i in 0..n {
        let a = patches[i].rect;
        for j in (i + 1)..n {
            let b = patches[j].rect;
            let ix0 = a[0].max(b[0]);
            let iy0 = a[1].max(b[1]);
            let ix1 = a[2].min(b[2]);
            let iy1 = a[3].min(b[3]);
            if ix1 > ix0 && iy1 > iy0 {
                has_overlap = true;
                ux0 = ux0.min(ix0);
                uy0 = uy0.min(iy0);
                ux1 = ux1.max(ix1);
                uy1 = uy1.max(iy1);
            }
        }
    }
    if !has_overlap {
        return;
    }
    let uw = (ux1 - ux0) as usize;
    let uh = (uy1 - uy0) as usize;
    if uw == 0 || uh == 0 || uw.saturating_mul(uh) > 16_000_000 {
        return;
    }
    let mut w_sum = vec![0.0f32; uw * uh];
    w_sum
        .par_chunks_exact_mut(uw)
        .enumerate()
        .for_each(|(row, sums)| {
            let gy = uy0 + row as u32;
            for (patch, m) in patches.iter().zip(meta.iter()) {
                let [l, t, r, b] = m.rect;
                let ix0 = l.max(ux0);
                let ix1 = r.min(ux1);
                if gy < t || gy >= b || ix1 <= ix0 {
                    continue;
                }
                let pw = (r - l) as usize;
                let ly = (gy - t) as usize;
                let d_row = ly * pw * 3;
                for gx in ix0..ix1 {
                    let lx = (gx - l) as usize;
                    let s = d_row + lx * 3;
                    if patch.delta[s] == 0.0
                        && patch.delta[s + 1] == 0.0
                        && patch.delta[s + 2] == 0.0
                    {
                        continue;
                    }
                    let w = if do_feather {
                        patch_feather_weight(m.off_x + lx, m.off_y + ly, m.full_rw, m.full_rh)
                    } else {
                        1.0
                    };
                    sums[(gx - ux0) as usize] += w;
                }
            }
        });
    patches
        .par_iter_mut()
        .zip(meta.par_iter())
        .for_each(|(patch, m)| {
            let [l, t, r, b] = m.rect;
            let ix0 = l.max(ux0);
            let iy0 = t.max(uy0);
            let ix1 = r.min(ux1);
            let iy1 = b.min(uy1);
            if ix1 <= ix0 || iy1 <= iy0 {
                return;
            }
            let pw = (r - l) as usize;
            patch
                .delta
                .par_chunks_exact_mut(pw * 3)
                .enumerate()
                .for_each(|(ly, delta)| {
                    let gy = t + ly as u32;
                    if gy < iy0 || gy >= iy1 {
                        return;
                    }
                    let u_row = (gy - uy0) as usize * uw;
                    for gx in ix0..ix1 {
                        let total = w_sum[u_row + (gx - ux0) as usize];
                        if total > 1.0001 {
                            let inv = 1.0 / total;
                            let s = (gx - l) as usize * 3;
                            delta[s] *= inv;
                            delta[s + 1] *= inv;
                            delta[s + 2] *= inv;
                        }
                    }
                });
        });
}

#[cfg(test)]
mod tests;
