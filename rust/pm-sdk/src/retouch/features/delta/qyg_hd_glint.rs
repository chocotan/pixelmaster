//! Asymmetric HD `+HF` micro-glint attenuation for `StageId::FaceDeoil` (de-oil).
//!
//! Mirrors the Reference optical principle when native ROI pixels exceed the
//! 512px model grid (`rw.max(rh) > edge`): computes signed HD high-frequency residual
//! `hf[c] = src_hd[c] - bilinear_up(area_down_edge(src_hd))[c]` and, strictly inside
//! active oil-darkening regions (`delta_y < -2/255`), gently attenuates ONLY positive
//! bright micro-glints (`hf[c] > 0.0`) while leaving 100% of dark skin pores (`hf[c] <= 0.0`),
//! matte skin, zero-mask pixels, and ROI boundaries completely untouched.

use rayon::prelude::*;

use crate::retouch::dsp;

/// Minimum oil-darkening luminance drop (`2/255`) before HD micro-glint attenuation engages.
pub(in crate::retouch) const QYG_GLINT_ACT_LO: f32 = 2.0 / 255.0;
/// Full oil-darkening luminance drop (`18/255`) where HD micro-glint attenuation reaches max weight.
pub(in crate::retouch) const QYG_GLINT_ACT_HI: f32 = 18.0 / 255.0;
/// Maximum positive `+HF` micro-glint attenuation factor (exact linear scale with `degree`).
pub(in crate::retouch) const QYG_GLINT_ATTENUATION: f32 = 0.45;

#[derive(Clone, Copy)]
pub(super) enum HdSourceCanvas<'a> {
    RgbF32 { rgb: &'a [f32], canvas_w: usize },
    RgbaU8 { rgba: &'a [u8], canvas_w: usize },
}

impl HdSourceCanvas<'_> {
    #[inline]
    fn sample_rgb(self, x: usize, y: usize) -> [f32; 3] {
        match self {
            Self::RgbF32 { rgb, canvas_w } => {
                let i = (y * canvas_w + x) * 3;
                [rgb[i], rgb[i + 1], rgb[i + 2]]
            }
            Self::RgbaU8 { rgba, canvas_w } => {
                let inv = 1.0f32 / 255.0;
                let i = (y * canvas_w + x) * 4;
                [
                    rgba[i] as f32 * inv,
                    rgba[i + 1] as f32 * inv,
                    rgba[i + 2] as f32 * inv,
                ]
            }
        }
    }
}

enum AxisMap {
    Area {
        spans: Vec<(usize, usize, f32, f32, f32)>,
    },
    Bilinear {
        taps: Vec<(usize, usize, f32)>,
    },
}

fn build_axis_map(full_len: usize, edge: usize, g0: usize, g1: usize) -> AxisMap {
    let scale = full_len as f64 / edge as f64;
    let count = g1 - g0 + 1;
    let max_i = full_len.saturating_sub(1);
    if scale > 1.0 {
        let inv = (1.0 / scale) as f32;
        let mut spans = Vec::with_capacity(count);
        for g in g0..=g1 {
            let x0 = g as f64 * scale;
            let x1 = (g + 1) as f64 * scale;
            let ix0 = (x0.floor() as usize).min(max_i);
            let ix1 = ((x1 - 1e-9).floor().max(0.0) as usize).min(max_i);
            let wf = (((ix0 + 1) as f64).min(x1) - x0) as f32;
            let wl = if ix1 > ix0 { (x1 - ix1 as f64) as f32 } else { 0.0 };
            spans.push((ix0, ix1, wf, wl, inv));
        }
        AxisMap::Area { spans }
    } else {
        let mut taps = Vec::with_capacity(count);
        for g in g0..=g1 {
            let fx = ((g as f64 + 0.5) * scale - 0.5).clamp(0.0, max_i as f64);
            let ix0 = fx.floor() as usize;
            let ix1 = (ix0 + 1).min(max_i);
            taps.push((ix0, ix1, (fx - ix0 as f64) as f32));
        }
        AxisMap::Bilinear { taps }
    }
}

/// Separable area/bilinear downsample of the clipped HD ROI into the covered `[gx0..=gx1, gy0..=gy1]`
/// sub-grid of the `edge x edge` low-frequency reference. Exact inverse of pixel-center bilinear
/// upsampling on constant skin and linear illumination gradients, with zero subpixel aliasing.
#[allow(clippy::too_many_arguments)]
fn build_low_freq_subgrid(
    src: HdSourceCanvas<'_>,
    clip_rect: [u32; 4],
    off_x: usize,
    off_y: usize,
    full_rw: usize,
    full_rh: usize,
    edge: usize,
    gx0: usize,
    gx1: usize,
    gy0: usize,
    gy1: usize,
) -> Vec<f32> {
    let [cl, ct, cr, cb] = clip_rect;
    let cw = (cr - cl) as usize;
    let ch = (cb - ct) as usize;
    let gw = gx1 - gx0 + 1;
    let gh = gy1 - gy0 + 1;
    let src_x0 = cl as usize;
    let src_y0 = ct as usize;

    let x_map = build_axis_map(full_rw, edge, gx0, gx1);
    let mut tmp = vec![0.0f32; ch * gw * 3];
    tmp.par_chunks_exact_mut(gw * 3)
        .enumerate()
        .for_each(|(dy, trow)| {
            let sy = src_y0 + dy;
            match &x_map {
                AxisMap::Area { spans } => {
                    for (lx, &(ix0, ix1, wf, wl, inv)) in spans.iter().enumerate() {
                        let c0 = ix0.saturating_sub(off_x).min(cw - 1);
                        let p0 = src.sample_rgb(src_x0 + c0, sy);
                        let mut acc = [p0[0] * wf, p0[1] * wf, p0[2] * wf];
                        if ix1 > ix0 {
                            for ix in (ix0 + 1)..ix1 {
                                let ci = ix.saturating_sub(off_x).min(cw - 1);
                                let pi = src.sample_rgb(src_x0 + ci, sy);
                                acc[0] += pi[0];
                                acc[1] += pi[1];
                                acc[2] += pi[2];
                            }
                            let c1 = ix1.saturating_sub(off_x).min(cw - 1);
                            let p1 = src.sample_rgb(src_x0 + c1, sy);
                            acc[0] += p1[0] * wl;
                            acc[1] += p1[1] * wl;
                            acc[2] += p1[2] * wl;
                        }
                        let d = lx * 3;
                        trow[d] = acc[0] * inv;
                        trow[d + 1] = acc[1] * inv;
                        trow[d + 2] = acc[2] * inv;
                    }
                }
                AxisMap::Bilinear { taps } => {
                    for (lx, &(ix0, ix1, tx)) in taps.iter().enumerate() {
                        let itx = 1.0 - tx;
                        let p0 = src.sample_rgb(src_x0 + ix0.saturating_sub(off_x).min(cw - 1), sy);
                        let p1 = src.sample_rgb(src_x0 + ix1.saturating_sub(off_x).min(cw - 1), sy);
                        let d = lx * 3;
                        for c in 0..3 {
                            trow[d + c] = p0[c] * itx + p1[c] * tx;
                        }
                    }
                }
            }
        });

    let y_map = build_axis_map(full_rh, edge, gy0, gy1);
    let mut low = vec![0.0f32; gh * gw * 3];
    let row_f = gw * 3;
    low.par_chunks_exact_mut(row_f)
        .enumerate()
        .for_each(|(ly, lrow)| match &y_map {
            AxisMap::Area { spans } => {
                let (iy0, iy1, wf, wl, inv) = spans[ly];
                let r0 = iy0.saturating_sub(off_y).min(ch - 1) * row_f;
                for i in 0..row_f {
                    let mut v = tmp[r0 + i] * wf;
                    if iy1 > iy0 {
                        for iy in (iy0 + 1)..iy1 {
                            let ri = iy.saturating_sub(off_y).min(ch - 1) * row_f;
                            v += tmp[ri + i];
                        }
                        let r1 = iy1.saturating_sub(off_y).min(ch - 1) * row_f;
                        v += tmp[r1 + i] * wl;
                    }
                    lrow[i] = v * inv;
                }
            }
            AxisMap::Bilinear { taps } => {
                let (iy0, iy1, ty) = taps[ly];
                let ity = 1.0 - ty;
                let r0 = iy0.saturating_sub(off_y).min(ch - 1) * row_f;
                let r1 = iy1.saturating_sub(off_y).min(ch - 1) * row_f;
                for i in 0..row_f {
                    lrow[i] = tmp[r0 + i] * ity + tmp[r1 + i] * ty;
                }
            }
        });
    low
}

/// Apply asymmetric HD `+HF` micro-glint attenuation in-place into an upsampled `StageId::FaceDeoil`
/// `delta_patch` (`cw * ch * 3`, already mask/gate/feather-weighted at full `degree = 1.0`).
/// Because `glint_suppress = -0.45 * act * hf[c].max(0.0) * degree` scales linearly with `degree`,
/// baking the unit-degree term here covers CPU/export, GPU sparse preview, and downstream cascades
/// uniformly with exact zero-change when `degree == 0`, `delta_y >= -2/255`, or `mask == 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_qyg_hd_glint_to_patch(
    delta_patch: &mut [f32],
    src: HdSourceCanvas<'_>,
    clip_rect: [u32; 4],
    off_x: usize,
    off_y: usize,
    full_rw: usize,
    full_rh: usize,
    edge: usize,
    x0s: &[usize],
    x1s: &[usize],
    xts: &[f32],
) {
    let [cl, ct, cr, cb] = clip_rect;
    let cw = cr.saturating_sub(cl) as usize;
    let ch = cb.saturating_sub(ct) as usize;
    if cw == 0
        || ch == 0
        || edge == 0
        || full_rw.max(full_rh) <= edge
        || delta_patch.len() != cw * ch * 3
        || x0s.len() != cw
        || x1s.len() != cw
        || xts.len() != cw
    {
        return;
    }
    let has_active_darkening = delta_patch
        .chunks_exact(3)
        .any(|d| dsp::luma(d[0], d[1], d[2]) < -QYG_GLINT_ACT_LO);
    if !has_active_darkening {
        return;
    }

    let max_e = edge - 1;
    let edge_f = edge as f64;
    let full_rh_f = full_rh as f64;
    let gx0 = x0s[0];
    let gx1 = x1s[cw - 1];
    let fy_first = ((off_y as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
    let fy_last =
        (((off_y + ch - 1) as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
    let gy0 = fy_first.floor() as usize;
    let gy1 = (fy_last.floor() as usize + 1).min(max_e);
    let gw = gx1 - gx0 + 1;

    let low = build_low_freq_subgrid(
        src, clip_rect, off_x, off_y, full_rw, full_rh, edge, gx0, gx1, gy0, gy1,
    );

    let src_x0 = cl as usize;
    let src_y0 = ct as usize;
    delta_patch
        .par_chunks_exact_mut(cw * 3)
        .enumerate()
        .for_each(|(dy, d_row)| {
            let full_ly = off_y + dy;
            let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
            let iy0 = fy.floor() as usize;
            let iy1 = (iy0 + 1).min(max_e);
            let ty = (fy - iy0 as f64) as f32;
            let ity = 1.0 - ty;
            let lrow0 = (iy0 - gy0) * gw;
            let lrow1 = (iy1 - gy0) * gw;
            let sy = src_y0 + dy;
            for dx in 0..cw {
                let p = dx * 3;
                let delta_y = dsp::luma(d_row[p], d_row[p + 1], d_row[p + 2]);
                if delta_y >= -QYG_GLINT_ACT_LO {
                    continue;
                }
                let act = dsp::smoothstep(QYG_GLINT_ACT_LO, QYG_GLINT_ACT_HI, -delta_y);
                let gain = QYG_GLINT_ATTENUATION * act;
                let lx0 = x0s[dx] - gx0;
                let lx1 = x1s[dx] - gx0;
                let tx = xts[dx];
                let itx = 1.0 - tx;
                let i00 = (lrow0 + lx0) * 3;
                let i10 = (lrow0 + lx1) * 3;
                let i01 = (lrow1 + lx0) * 3;
                let i11 = (lrow1 + lx1) * 3;
                let src_rgb = src.sample_rgb(src_x0 + dx, sy);
                for c in 0..3 {
                    let top = low[i00 + c] * itx + low[i10 + c] * tx;
                    let bot = low[i01 + c] * itx + low[i11 + c] * tx;
                    let low_up = top * ity + bot * ty;
                    let hf = src_rgb[c] - low_up;
                    if hf > 0.0 {
                        d_row[p + c] -= gain * hf;
                    }
                }
            }
        });
}

const QUZHI_CORE_ACT_LO: f32 = 4.0 / 255.0;
const QUZHI_CORE_ACT_HI: f32 = 16.0 / 255.0;
const QUZHI_CORE_CANCEL: f32 = 0.80;

const QUZHI_ACTIVE_MASK_LO: f32 = 3.0 / 255.0;

/// Sample surrounding clean skin along 8 rays outward from `(cx, cy)`, skipping active mole pixels
/// (`active != 0`) so medium/large moles (radius >= 4 px) always reference true exterior skin
/// rather than dark interior mole pixels. Returns `None` if fewer than 3 rays reach clean skin.
#[inline]
fn ring_skin_ref_outside_active(
    img: &[f32],
    active: &[u8],
    gw: usize,
    gh: usize,
    cx: usize,
    cy: usize,
    c: usize,
) -> Option<f32> {
    const DIRS: [(isize, isize, isize); 8] = [
        (-1, 0, 4),
        (1, 0, 4),
        (0, -1, 4),
        (0, 1, 4),
        (-1, -1, 3),
        (1, -1, 3),
        (-1, 1, 3),
        (1, 1, 3),
    ];
    const MAX_STEPS: isize = 28;
    let mut vals = [0.0f32; 8];
    let mut count = 0usize;
    let gw_i = gw as isize;
    let gh_i = gh as isize;
    for &(dx, dy, r_min) in &DIRS {
        for step in r_min..=MAX_STEPS {
            let sx = cx as isize + dx * step;
            let sy = cy as isize + dy * step;
            if sx < 0 || sy < 0 || sx >= gw_i || sy >= gh_i {
                break;
            }
            let idx = sy as usize * gw + sx as usize;
            if active[idx] == 0 {
                // Step 1 px past the mole rim when stepping outward from an active region.
                let px = (sx + dx).clamp(0, gw_i - 1) as usize;
                let py = (sy + dy).clamp(0, gh_i - 1) as usize;
                let pidx = py * gw + px;
                let use_idx = if active[pidx] == 0 { pidx } else { idx };
                vals[count] = img[use_idx * 3 + c];
                count += 1;
                break;
            }
        }
    }
    if count < 3 {
        return None;
    }
    let slice = &mut vals[..count];
    slice.sort_by(|a, b| a.total_cmp(b));
    // Trimmed mean resists adjacent lashes, brows, or speculars while staying centered on true skin.
    let trim = if count >= 6 { 2 } else { 1 };
    let mid = &slice[trim..count - trim];
    Some(mid.iter().sum::<f32>() / mid.len() as f32)
}

/// Cap canonical `StageId::FaceMole` positive brightening (`src + delta`) to at most
/// `ring_skin_ref + 3/255` on the canonical ROI grid (`edge x edge`), eliminating bright
/// white-dot overshoots uniformly across GPU512 preview, zoom, and full-res export without
/// hollowing out medium or large mole centers.
pub(super) fn cap_quzhi_canonical_overshoot(src: &[f32], delta: &mut [f32], edge: usize) {
    if edge < 8 || src.len() != edge * edge * 3 || delta.len() != src.len() {
        return;
    }
    let mut active = vec![0u8; edge * edge];
    let mut any_active = false;
    for (a, d) in active.iter_mut().zip(delta.chunks_exact(3)) {
        let dy = dsp::luma(d[0], d[1], d[2]);
        if dy > QUZHI_ACTIVE_MASK_LO {
            *a = 1;
            if dy > QUZHI_CORE_ACT_LO {
                any_active = true;
            }
        }
    }
    if !any_active {
        return;
    }
    delta
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, d_row)| {
            let s_row = &src[y * edge * 3..(y + 1) * edge * 3];
            for x in 0..edge {
                let p = x * 3;
                let delta_y = dsp::luma(d_row[p], d_row[p + 1], d_row[p + 2]);
                if delta_y <= QUZHI_CORE_ACT_LO {
                    continue;
                }
                let act = dsp::smoothstep(QUZHI_CORE_ACT_LO, QUZHI_CORE_ACT_HI, delta_y);
                for c in 0..3 {
                    if d_row[p + c] <= 0.0 {
                        continue;
                    }
                    let Some(ring_c) =
                        ring_skin_ref_outside_active(src, &active, edge, edge, x, y, c)
                    else {
                        continue;
                    };
                    let ceiling = ring_c + (3.0 / 255.0);
                    let s = s_row[p + c];
                    if s + d_row[p + c] > ceiling {
                        let capped = (ceiling - s).max(0.0);
                        d_row[p + c] = d_row[p + c] * (1.0 - act) + capped * act;
                    }
                }
            }
        });
}

/// Cancel downsampled `-HF` dark-core mole residue (`+0.80 * act * deficit`)
/// in-place on high-resolution `StageId::FaceMole` ROI patches (`full_rw.max(full_rh) > edge`),
/// strictly capped by the local surrounding skin ring so mole centers never overshoot into bright dots.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_quzhi_hd_dark_core_to_patch(
    delta_patch: &mut [f32],
    src: HdSourceCanvas<'_>,
    clip_rect: [u32; 4],
    off_x: usize,
    off_y: usize,
    full_rw: usize,
    full_rh: usize,
    edge: usize,
    x0s: &[usize],
    x1s: &[usize],
    xts: &[f32],
) {
    let [cl, ct, cr, cb] = clip_rect;
    let cw = cr.saturating_sub(cl) as usize;
    let ch = cb.saturating_sub(ct) as usize;
    if cw == 0
        || ch == 0
        || edge == 0
        || full_rw.max(full_rh) <= edge
        || delta_patch.len() != cw * ch * 3
        || x0s.len() != cw
        || x1s.len() != cw
        || xts.len() != cw
    {
        return;
    }
    let has_active_brightening = delta_patch
        .chunks_exact(3)
        .any(|d| dsp::luma(d[0], d[1], d[2]) > QUZHI_CORE_ACT_LO);
    if !has_active_brightening {
        return;
    }

    let max_e = edge - 1;
    let edge_f = edge as f64;
    let full_rh_f = full_rh as f64;
    let gx0 = x0s[0];
    let gx1 = x1s[cw - 1];
    let fy_first = ((off_y as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
    let fy_last =
        (((off_y + ch - 1) as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
    let gy0 = fy_first.floor() as usize;
    let gy1 = (fy_last.floor() as usize + 1).min(max_e);
    let gw = gx1 - gx0 + 1;
    let gh = gy1 - gy0 + 1;

    let low = build_low_freq_subgrid(
        src, clip_rect, off_x, off_y, full_rw, full_rh, edge, gx0, gx1, gy0, gy1,
    );
    let mut low_active = vec![0u8; gw * gh];
    for dy in 0..ch {
        let full_ly = off_y + dy;
        let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
        let lcy = (fy.floor() as usize) - gy0;
        let d_row = &delta_patch[dy * cw * 3..(dy + 1) * cw * 3];
        for dx in 0..cw {
            let p = dx * 3;
            if dsp::luma(d_row[p], d_row[p + 1], d_row[p + 2]) > QUZHI_ACTIVE_MASK_LO {
                low_active[lcy * gw + (x0s[dx] - gx0)] = 1;
            }
        }
    }

    let src_x0 = cl as usize;
    let src_y0 = ct as usize;
    delta_patch
        .par_chunks_exact_mut(cw * 3)
        .enumerate()
        .for_each(|(dy, d_row)| {
            let full_ly = off_y + dy;
            let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
            let iy0 = fy.floor() as usize;
            let iy1 = (iy0 + 1).min(max_e);
            let ty = (fy - iy0 as f64) as f32;
            let ity = 1.0 - ty;
            let lrow0 = (iy0 - gy0) * gw;
            let lrow1 = (iy1 - gy0) * gw;
            let sy = src_y0 + dy;
            for dx in 0..cw {
                let p = dx * 3;
                let delta_y = dsp::luma(d_row[p], d_row[p + 1], d_row[p + 2]);
                if delta_y <= QUZHI_CORE_ACT_LO {
                    continue;
                }
                let act = dsp::smoothstep(QUZHI_CORE_ACT_LO, QUZHI_CORE_ACT_HI, delta_y);
                let gain = QUZHI_CORE_CANCEL * act;
                let lx0 = x0s[dx] - gx0;
                let lx1 = x1s[dx] - gx0;
                let tx = xts[dx];
                let itx = 1.0 - tx;
                let i00 = (lrow0 + lx0) * 3;
                let i10 = (lrow0 + lx1) * 3;
                let i01 = (lrow1 + lx0) * 3;
                let i11 = (lrow1 + lx1) * 3;
                let src_rgb = src.sample_rgb(src_x0 + dx, sy);
                let lcy = iy0 - gy0;
                for c in 0..3 {
                    let top = low[i00 + c] * itx + low[i10 + c] * tx;
                    let bot = low[i01 + c] * itx + low[i11 + c] * tx;
                    let low_up = top * ity + bot * ty;
                    let Some(ring_c) =
                        ring_skin_ref_outside_active(&low, &low_active, gw, gh, lx0, lcy, c)
                    else {
                        continue;
                    };
                    let lifted = src_rgb[c] + d_row[p + c];
                    let neg_hf = (low_up - src_rgb[c]).max(0.0);
                    if neg_hf > 0.0 {
                        let deficit = (ring_c - lifted).max(0.0).min(neg_hf);
                        if deficit > 0.0 {
                            d_row[p + c] += gain * deficit;
                        }
                    }
                    // Prevent bright white-dot overshoot above the surrounding clean skin ring.
                    let ceiling = ring_c + (3.0 / 255.0);
                    if d_row[p + c] > 0.0 && src_rgb[c] + d_row[p + c] > ceiling {
                        let capped = (ceiling - src_rgb[c]).max(0.0);
                        d_row[p + c] = d_row[p + c] * (1.0 - act) + capped * act;
                    }
                }
            }
        });
}
