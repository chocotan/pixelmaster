//! Compact elliptical quartic push/pull local warp (`Local_WarpTranslate`) + Mask 15 dual `dst/src`
//! facial protection for `slim_neck` (both positive slimming `(0, 100]` and negative thickening `[-100, 0)`).
//!
//! Implements the reference neck local-warp cell with `Local_WarpTranslate.frag`
//! (shader `0x47`), `Mask 15`, `USE_MASK_SRC_PROTECT`, and `USE_EG_PRESERV`, upgraded
//! with neck-axis-oriented elliptical coordinates so tilted necks stay tightly hugged without
//! dragging adjacent background lines.

use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use pm_cache::SmallLru;

use super::dense::warp_analysis_identity;
use super::neck_anchors::{
    estimate_all_selected_necks, forward_anchors_with, resolve_valid_lm194, NeckAnchors,
};
use crate::anatomy::lm194;
use crate::analyzer::PhotoAnalysis;

const MASK15_REF_SIZE: f32 = 1000.0;
const MASK15_CACHE_CAPACITY: usize = 6;
const NECK_ECCENTRICITY: f32 = 0.5;

/// Cropped `1000×1000`-equivalent soft face protection mask covering all valid faces in the frame.
struct FaceMask15 {
    sw: f32,
    sh: f32,
    /// Origin `(x0, y0)` of the cropped ROI inside the canonical `1000×1000` grid.
    roi_x0: usize,
    roi_y0: usize,
    roi_w: usize,
    roi_h: usize,
    data: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Mask15CacheKey {
    analysis_id: [u64; 2],
    sw: u32,
    sh: u32,
    positive: bool,
    roi_face_w_bits: u32,
}

impl FaceMask15 {
    fn build_cached(
        analysis: &PhotoAnalysis,
        roi_face_w: f32,
        positive: bool,
    ) -> Arc<Self> {
        let key = Mask15CacheKey {
            analysis_id: warp_analysis_identity(analysis),
            sw: analysis.source_width,
            sh: analysis.source_height,
            positive,
            roi_face_w_bits: roi_face_w.round().max(1.0) as u32,
        };
        static CACHE: OnceLock<Mutex<SmallLru<Mask15CacheKey, Arc<FaceMask15>>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(MASK15_CACHE_CAPACITY)));
        SmallLru::get_or_insert_with(cache, key, || {
            let sw = analysis.source_width as f32;
            let sh = analysis.source_height as f32;
            let polys: Vec<Vec<[f32; 2]>> = analysis
                .context
                .faces
                .iter()
                .filter_map(|f| resolve_valid_lm194(f, sw, sh))
                .map(|lm| lm[lm194::OUTER_CONTOUR].to_vec())
                .collect();
            Arc::new(Self::from_polygons(&polys, sw, sh, roi_face_w, positive))
        })
    }

    fn from_polygons(
        polys: &[Vec<[f32; 2]>],
        sw: f32,
        sh: f32,
        roi_face_w: f32,
        positive: bool,
    ) -> Self {
        if polys.is_empty() || sw <= 1.0 || sh <= 1.0 {
            return Self {
                sw: sw.max(1.0),
                sh: sh.max(1.0),
                roi_x0: 0,
                roi_y0: 0,
                roi_w: 1,
                roi_h: 1,
                data: vec![0.0],
            };
        }

        let sx = MASK15_REF_SIZE / sw;
        let sy = MASK15_REF_SIZE / sh;
        let face_ratio = (roi_face_w / sw).clamp(0.02, 1.0);
        // Positive: dilation (+12.0*face_ratio + 2.2px to absorb 1-cell 768-grid bilinear bleed)
        // + 2x smooth Gaussian (sigma >= 12.0*face_ratio, matching the reference's smooth transition
        // width so even 50-deg extreme profile necks remain strictly diffeomorphic `det(J) > 0`
        // while pinning the jawline edge <= 3px and 2%-inset <= 0.1px).
        // Negative: exact Reference `NegInterval = 60.0` dilation + 2x blur prevents coarse-neck push
        // from ever encroaching onto the lower jaw.
        let (dilate_r, sigma) = if positive {
            (12.0 * face_ratio + 2.2, (12.0 * face_ratio).max(2.0))
        } else {
            (60.0 * face_ratio, (30.0 * face_ratio).max(2.0))
        };
        let pad = (dilate_r.ceil() + (sigma * 5.0).ceil() + 4.0) as isize;

        let max_g = MASK15_REF_SIZE as isize - 1;
        let mut min_x = max_g;
        let mut min_y = max_g;
        let mut max_x = 0isize;
        let mut max_y = 0isize;
        let mut scaled_polys: Vec<Vec<[f32; 2]>> = Vec::with_capacity(polys.len());
        for poly in polys {
            let mut sp = Vec::with_capacity(poly.len());
            for &p in poly {
                let gx = p[0] * sx;
                let gy = p[1] * sy;
                min_x = min_x.min(gx.floor() as isize);
                min_y = min_y.min(gy.floor() as isize);
                max_x = max_x.max(gx.ceil() as isize);
                max_y = max_y.max(gy.ceil() as isize);
                sp.push([gx, gy]);
            }
            scaled_polys.push(sp);
        }

        let roi_x0 = (min_x - pad).clamp(0, max_g) as usize;
        let roi_y0 = (min_y - pad).clamp(0, max_g) as usize;
        let roi_x1 = (max_x + pad).clamp(0, max_g) as usize;
        let roi_y1 = (max_y + pad).clamp(0, max_g) as usize;
        let roi_w = roi_x1 - roi_x0 + 1;
        let roi_h = roi_y1 - roi_y0 + 1;

        let mut buf = vec![0.0f32; roi_w * roi_h];
        for poly in &scaled_polys {
            rasterize_polygon_into(&mut buf, roi_w, roi_h, roi_x0 as f32, roi_y0 as f32, poly);
        }

        // Exact O(W*H) Euclidean circular morphological dilation via Felzenszwalb-Huttenlocher EDT.
        if dilate_r > 0.25 {
            let dist_sq = edt2d_sq_from_foreground(&buf, roi_w, roi_h);
            let r_sq = dilate_r * dilate_r;
            for (dst, &d2) in buf.iter_mut().zip(&dist_sq) {
                if d2 <= r_sq {
                    *dst = 1.0;
                }
            }
        }

        // 2x separable Gaussian blur matching `EffectNeckLocalWarpCell::MaskGaussBlur`.
        gaussian_blur_f32(&mut buf, roi_w, roi_h, sigma);
        gaussian_blur_f32(&mut buf, roi_w, roi_h, sigma);
        for v in &mut buf {
            *v = v.clamp(0.0, 1.0);
        }

        Self {
            sw,
            sh,
            roi_x0,
            roi_y0,
            roi_w,
            roi_h,
            data: buf,
        }
    }

    /// Bilinearly sample Mask 15 at 0-based source pixel center `(sx, sy)`.
    #[inline]
    fn sample_source(&self, sx: f32, sy: f32) -> f32 {
        let gx = ((sx + 0.5) * (MASK15_REF_SIZE / self.sw) - 0.5).clamp(0.0, MASK15_REF_SIZE - 1.0);
        let gy = ((sy + 0.5) * (MASK15_REF_SIZE / self.sh) - 0.5).clamp(0.0, MASK15_REF_SIZE - 1.0);
        let lx = gx - self.roi_x0 as f32;
        let ly = gy - self.roi_y0 as f32;
        if lx < -1.0 || ly < -1.0 || lx > self.roi_w as f32 || ly > self.roi_h as f32 {
            return 0.0;
        }
        let cx = lx.clamp(0.0, (self.roi_w - 1) as f32);
        let cy = ly.clamp(0.0, (self.roi_h - 1) as f32);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(self.roi_w - 1);
        let y1 = (y0 + 1).min(self.roi_h - 1);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;
        let r0 = y0 * self.roi_w;
        let r1 = y1 * self.roi_w;
        let top = self.data[r0 + x0] + (self.data[r0 + x1] - self.data[r0 + x0]) * tx;
        let bot = self.data[r1 + x0] + (self.data[r1 + x1] - self.data[r1 + x0]) * tx;
        top + (bot - top) * ty
    }
}

/// Scanline even-odd polygon fill in ROI-local coordinates.
fn rasterize_polygon_into(
    buf: &mut [f32],
    w: usize,
    h: usize,
    x0_off: f32,
    y0_off: f32,
    poly: &[[f32; 2]],
) {
    let n = poly.len();
    if n < 3 {
        return;
    }
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &p in poly {
        let ly = p[1] - y0_off;
        min_y = min_y.min(ly);
        max_y = max_y.max(ly);
    }
    let y_start = (min_y.floor() as isize).clamp(0, h as isize - 1) as usize;
    let y_end = (max_y.ceil() as isize).clamp(0, h as isize - 1) as usize;
    let mut xs = Vec::with_capacity(16);
    for y in y_start..=y_end {
        let py = y as f32 + 0.5 + y0_off;
        xs.clear();
        let mut j = n - 1;
        for i in 0..n {
            let yi = poly[i][1];
            let yj = poly[j][1];
            if (yi > py) != (yj > py) {
                let x = poly[i][0] + (py - yi) * (poly[j][0] - poly[i][0]) / (yj - yi);
                xs.push(x - x0_off);
            }
            j = i;
        }
        xs.sort_by(f32::total_cmp);
        let row = &mut buf[y * w..(y + 1) * w];
        for pair in xs.chunks_exact(2) {
            let xa = (pair[0].floor() as isize).clamp(0, w as isize) as usize;
            let xb = (pair[1].ceil() as isize).clamp(0, w as isize) as usize;
            for dst in &mut row[xa..xb] {
                *dst = 1.0;
            }
        }
    }
}

/// Felzenszwalb-Huttenlocher 1D squared Euclidean distance transform in O(n).
fn edt1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        if fq >= 1e18 {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut kk = 0usize;
    for (q, dst) in out.iter_mut().enumerate() {
        let qf = q as f32;
        while z[kk + 1] < qf {
            kk += 1;
        }
        let vk = v[kk];
        let d = qf - vk as f32;
        *dst = d * d + f[vk];
    }
}

/// Exact 2D squared Euclidean distance to the nearest foreground (`>= 0.5`) pixel.
fn edt2d_sq_from_foreground(mask: &[f32], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e20;
    let n = w * h;
    let mut tmp = vec![INF; n];
    let mut out = vec![INF; n];
    let dim = w.max(h);
    let mut f = vec![INF; dim];
    let mut d = vec![INF; dim];
    let mut v = vec![0usize; dim];
    let mut z = vec![0.0f32; dim + 1];

    // Columns
    for x in 0..w {
        let mut any = false;
        for y in 0..h {
            if mask[y * w + x] >= 0.5 {
                f[y] = 0.0;
                any = true;
            } else {
                f[y] = INF;
            }
        }
        if !any {
            continue;
        }
        edt1d_sq(&f[..h], &mut d[..h], &mut v[..h], &mut z[..=h]);
        for y in 0..h {
            tmp[y * w + x] = d[y];
        }
    }
    // Rows
    for y in 0..h {
        let row = &tmp[y * w..(y + 1) * w];
        if !row.iter().any(|&val| val < 1e18) {
            continue;
        }
        edt1d_sq(row, &mut d[..w], &mut v[..w], &mut z[..=w]);
        out[y * w..(y + 1) * w].copy_from_slice(&d[..w]);
    }
    out
}

/// Exact separable 1D Gaussian blur with replicate border padding.
fn gaussian_blur_f32(buf: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma < 0.15 || w < 2 || h < 2 {
        return;
    }
    let radius = ((sigma * 3.0).ceil() as usize).clamp(1, 96);
    let mut kernel = vec![0.0f32; 2 * radius + 1];
    let inv2s2 = 0.5 / (sigma * sigma);
    let mut sum = 0.0f32;
    for (i, k) in kernel.iter_mut().enumerate() {
        let d = i as f32 - radius as f32;
        let val = (-d * d * inv2s2).exp();
        *k = val;
        sum += val;
    }
    let inv_sum = 1.0 / sum;
    for k in &mut kernel {
        *k *= inv_sum;
    }

    let mut tmp = vec![0.0f32; w * h];
    let r_i = radius as isize;
    let w_max = w as isize - 1;
    let h_max = h as isize - 1;

    for y in 0..h {
        let src_row = &buf[y * w..(y + 1) * w];
        let dst_row = &mut tmp[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let xi = x as isize;
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (xi + ki as isize - r_i).clamp(0, w_max) as usize;
                acc += src_row[sx] * kw;
            }
            *dst = acc;
        }
    }
    for y in 0..h {
        let yi = y as isize;
        let dst_row = &mut buf[y * w..(y + 1) * w];
        dst_row.fill(0.0);
        for (ki, &kw) in kernel.iter().enumerate() {
            let sy = (yi + ki as isize - r_i).clamp(0, h_max) as usize;
            let src_row = &tmp[sy * w..(sy + 1) * w];
            for (dst, &sv) in dst_row.iter_mut().zip(src_row) {
                *dst += sv * kw;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct NeckWarpNode {
    ori: [f32; 2],
    node_d: [f32; 2],
    node_d_local: [f32; 2],
    strength: f32,
    max_dist_sq: f32,
    ecc: f32,
}

#[derive(Clone, Debug)]
struct PersonNeckWarp {
    u_lat: [f32; 2],
    u_neck: [f32; 2],
    nodes: Vec<NeckWarpNode>,
    bbox: [f32; 4],
    max_disp_bound: f32,
}

impl PersonNeckWarp {
    fn from_anchors(a: &NeckAnchors, raw_slim_neck: f32) -> Option<Self> {
        if raw_slim_neck.abs() <= 1e-4 {
            return None;
        }
        let mut nodes = Vec::with_capacity(4);
        let push_node = |nodes: &mut Vec<NeckWarpNode>,
                         anchor: [f32; 2],
                         axis_c: [f32; 2],
                         offset_pct: f32,
                         strength: f32| {
            let ori = [
                anchor[0] + offset_pct * (anchor[0] - axis_c[0]),
                anchor[1] + offset_pct * (anchor[1] - axis_c[1]),
            ];
            let node_d = [anchor[0] - ori[0], anchor[1] - ori[1]];
            let d_len = node_d[0].hypot(node_d[1]);
            if !d_len.is_finite() || d_len < 0.25 {
                return;
            }
            let r = 5.0 * d_len;
            let node_d_local = [
                node_d[0] * a.u_lat[0] + node_d[1] * a.u_lat[1],
                (node_d[0] * a.u_neck[0] + node_d[1] * a.u_neck[1]) * NECK_ECCENTRICITY,
            ];
            nodes.push(NeckWarpNode {
                ori,
                node_d,
                node_d_local,
                strength,
                max_dist_sq: r * r,
                ecc: NECK_ECCENTRICITY,
            });
        };

        if raw_slim_neck > 0.0 {
            // Positive slimming (`FaceSurgery-V2.json` Cell 1):
            // `degree = 0.9 * (val / 100)`, `Strength = 2.0 * degree` (1.8 at +100),
            // `OffsetPercent = 0.16`, `RadioScale = 1.0`, `Eccentricity = 0.5`.
            let degree = 0.9 * (raw_slim_neck / 100.0).clamp(0.0, 1.0);
            let strength = 2.0 * degree;
            if a.left_valid {
                push_node(&mut nodes, a.m_l, a.center, 0.16, strength);
            }
            if a.right_valid {
                push_node(&mut nodes, a.m_r, a.center, 0.16, strength);
            }
        } else {
            // Negative thickening (`FaceSurgery-V2.json` Cell 2, calibrated for stacked overlap
            // so total expansion sits cleanly in 12%-15% half_neck_w with min det(J) > 0.65).
            let degree = -0.37 * (-raw_slim_neck / 100.0).clamp(0.0, 1.0);
            let c0 = [
                a.neck_top_c[0] + 0.3 * (a.neck_bot_c[0] - a.neck_top_c[0]),
                a.neck_top_c[1] + 0.3 * (a.neck_bot_c[1] - a.neck_top_c[1]),
            ];
            let c1 = a.neck_bot_c;
            if a.left_valid {
                let a0_l = [
                    a.kp0[0] + 0.3 * (a.kp1[0] - a.kp0[0]),
                    a.kp0[1] + 0.3 * (a.kp1[1] - a.kp0[1]),
                ];
                push_node(&mut nodes, a0_l, c0, 0.1703, 1.4387 * degree);
                push_node(&mut nodes, a.kp1, c1, 0.16, 1.5419 * degree);
            }
            if a.right_valid {
                let a0_r = [
                    a.kp21[0] + 0.3 * (a.kp20[0] - a.kp21[0]),
                    a.kp21[1] + 0.3 * (a.kp20[1] - a.kp21[1]),
                ];
                push_node(&mut nodes, a0_r, c0, 0.1703, 1.4387 * degree);
                push_node(&mut nodes, a.kp20, c1, 0.16, 1.5419 * degree);
            }
        }
        if nodes.is_empty() {
            return None;
        }

        // Exact conservative axis-aligned bounding box of all rotated ellipses.
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        let mut max_disp_bound = 0.0f32;
        for nd in &nodes {
            let rx = nd.max_dist_sq.sqrt();
            let ry = rx / nd.ecc;
            let ex = (rx * a.u_lat[0]).hypot(ry * a.u_neck[0]);
            let ey = (rx * a.u_lat[1]).hypot(ry * a.u_neck[1]);
            x0 = x0.min(nd.ori[0] - ex);
            y0 = y0.min(nd.ori[1] - ey);
            x1 = x1.max(nd.ori[0] + ex);
            y1 = y1.max(nd.ori[1] + ey);
            max_disp_bound += nd.node_d[0].hypot(nd.node_d[1]) * nd.strength.abs();
        }
        // Pad slightly so sequential node evaluation inside the person never misses a shifted uv.
        let pad = max_disp_bound + 2.0;
        Some(Self {
            u_lat: a.u_lat,
            u_neck: a.u_neck,
            nodes,
            bbox: [x0 - pad, y0 - pad, x1 + pad, y1 + pad],
            max_disp_bound,
        })
    }

    #[inline]
    fn apply_inverse(&self, uv: &mut [f32; 2]) {
        if uv[0] < self.bbox[0]
            || uv[0] > self.bbox[2]
            || uv[1] < self.bbox[1]
            || uv[1] > self.bbox[3]
        {
            return;
        }
        let ul = self.u_lat;
        let un = self.u_neck;
        for nd in &self.nodes {
            let rx = uv[0] - nd.ori[0];
            let ry = uv[1] - nd.ori[1];
            let dxy_x = rx * ul[0] + ry * ul[1];
            let dxy_y = (rx * un[0] + ry * un[1]) * nd.ecc;
            let radio_sq = dxy_x * dxy_x + dxy_y * dxy_y;
            if radio_sq < nd.max_dist_sq {
                let mx = dxy_x - nd.node_d_local[0];
                let my = dxy_y - nd.node_d_local[1];
                let msq = mx * mx + my * my;
                let edge_dist = nd.max_dist_sq - radio_sq;
                let ratio = edge_dist / (msq + edge_dist + 1e-12);
                let factor = ratio * ratio;
                uv[0] -= factor * nd.node_d[0] * nd.strength;
                uv[1] -= factor * nd.node_d[1] * nd.strength;
            }
        }
    }
}

pub(crate) struct NeckLocalWarpOutcome {
    pub warp: Option<PreparedNeckLocalWarp>,
    pub applied: bool,
    pub available: bool,
    pub reason: String,
}

/// Prepared `slim_neck` analytic local warp stage inside `PreparedBodyProgram`.
pub(crate) struct PreparedNeckLocalWarp {
    sw: f32,
    sh: f32,
    persons: Vec<PersonNeckWarp>,
    union_bbox: [f32; 4],
    max_disp_bound: f32,
    mask15: Arc<FaceMask15>,
}

impl PreparedNeckLocalWarp {
    /// Prepare `slim_neck` stage, optionally forwarding anchors & face polygons through upstream
    /// AI body warps (`stage1`/`stage2`/`locals`) when active.
    pub(crate) fn prepare(
        analysis: &PhotoAnalysis,
        raw_slim_neck: f32,
        active_face: Option<usize>,
        has_upstream_warp: bool,
        mut forward_center: impl FnMut([f32; 2]) -> Result<Option<[f32; 2]>>,
    ) -> Result<NeckLocalWarpOutcome> {
        if !raw_slim_neck.is_finite() {
            return Ok(NeckLocalWarpOutcome {
                warp: None,
                applied: false,
                available: false,
                reason: "non-finite local parameter".into(),
            });
        }

        let (raw_anchors, available, base_reason) =
            estimate_all_selected_necks(analysis, active_face);
        if raw_slim_neck.abs() <= 1e-4 {
            return Ok(NeckLocalWarpOutcome {
                warp: None,
                applied: false,
                available,
                reason: base_reason.into(),
            });
        }
        if raw_anchors.is_empty() {
            return Ok(NeckLocalWarpOutcome {
                warp: None,
                applied: false,
                available: false,
                reason: base_reason.into(),
            });
        }

        let mut forwarded_anchors = Vec::with_capacity(raw_anchors.len());
        let mut forward_failed = 0usize;
        for anchor in &raw_anchors {
            if has_upstream_warp {
                match forward_anchors_with(anchor, &mut forward_center)? {
                    Some(fwd) => forwarded_anchors.push(fwd),
                    None => forward_failed += 1,
                }
            } else {
                forwarded_anchors.push(anchor.clone());
            }
        }
        if forwarded_anchors.is_empty() {
            return Ok(NeckLocalWarpOutcome {
                warp: None,
                applied: false,
                available: false,
                reason: "AI forward inverse did not converge reliably for neck anchors".into(),
            });
        }

        let mut persons = Vec::with_capacity(forwarded_anchors.len());
        let mut ux0 = f32::INFINITY;
        let mut uy0 = f32::INFINITY;
        let mut ux1 = f32::NEG_INFINITY;
        let mut uy1 = f32::NEG_INFINITY;
        let mut max_disp_bound = 0.0f32;
        let mut max_face_w = 0.0f32;

        for anc in &forwarded_anchors {
            max_face_w = max_face_w.max(anc.face_width);
            if let Some(pw) = PersonNeckWarp::from_anchors(anc, raw_slim_neck) {
                ux0 = ux0.min(pw.bbox[0]);
                uy0 = uy0.min(pw.bbox[1]);
                ux1 = ux1.max(pw.bbox[2]);
                uy1 = uy1.max(pw.bbox[3]);
                max_disp_bound = max_disp_bound.max(pw.max_disp_bound);
                persons.push(pw);
            }
        }
        if persons.is_empty() {
            return Ok(NeckLocalWarpOutcome {
                warp: None,
                applied: false,
                available: false,
                reason: "neck anchors degenerated after forwarding".into(),
            });
        }

        let positive = raw_slim_neck > 0.0;
        let sw = analysis.source_width as f32;
        let sh = analysis.source_height as f32;
        let mask15 = if !has_upstream_warp {
            FaceMask15::build_cached(analysis, max_face_w.max(1.0), positive)
        } else {
            let mut polys = Vec::with_capacity(analysis.context.faces.len());
            for face in &analysis.context.faces {
                if let Some(lm) = resolve_valid_lm194(face, sw, sh) {
                    let mut poly = Vec::with_capacity(lm194::OUTER_CONTOUR.len());
                    let mut ok = true;
                    for &pt in &lm[lm194::OUTER_CONTOUR] {
                        if let Some(q) = forward_center(pt)? {
                            poly.push(q);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        polys.push(poly);
                    }
                }
            }
            Arc::new(FaceMask15::from_polygons(
                &polys,
                sw,
                sh,
                max_face_w.max(1.0),
                positive,
            ))
        };

        let reason = if forward_failed > 0 {
            format!("applied to some owners; {base_reason}")
        } else {
            base_reason.to_owned()
        };

        Ok(NeckLocalWarpOutcome {
            warp: Some(Self {
                sw,
                sh,
                persons,
                union_bbox: [ux0, uy0, ux1, uy1],
                max_disp_bound,
                mask15,
            }),
            applied: true,
            available: true,
            reason,
        })
    }

    /// Evaluate inverse mapping `dst_center -> src_center` in 0-based source pixel centers.
    #[inline]
    pub(crate) fn inverse_pixel_center(&self, pt: [f32; 2]) -> [f32; 2] {
        if pt[0] < self.union_bbox[0]
            || pt[0] > self.union_bbox[2]
            || pt[1] < self.union_bbox[1]
            || pt[1] > self.union_bbox[3]
        {
            return pt;
        }
        let mut uv = pt;
        for person in &self.persons {
            person.apply_inverse(&mut uv);
        }
        if (uv[0] - pt[0]).abs() < 1e-6 && (uv[1] - pt[1]).abs() < 1e-6 {
            return pt;
        }

        // Reference `USE_MASK` (`dst`) + `USE_MASK_SRC_PROTECT` (`src`) dual protection.
        let mask_dst = self.mask15.sample_source(pt[0], pt[1]);
        uv[0] = uv[0] * (1.0 - mask_dst) + pt[0] * mask_dst;
        uv[1] = uv[1] * (1.0 - mask_dst) + pt[1] * mask_dst;

        let mask_src = self.mask15.sample_source(uv[0], uv[1]);
        uv[0] = uv[0] * (1.0 - mask_src) + pt[0] * mask_src;
        uv[1] = uv[1] * (1.0 - mask_src) + pt[1] * mask_src;

        // Reference `USE_EG_PRESERV` (`GetSmoothFactor`).
        let tc_x = (pt[0] + 0.5) / self.sw;
        let tc_y = (pt[1] + 0.5) / self.sh;
        let eg_x = 2.49 - (4.98 * (tc_x - 0.5)).abs();
        let eg_y = 2.49 - (4.98 * (tc_y - 0.5)).abs();
        let eg = eg_x.min(eg_y).clamp(0.0, 1.0);
        [pt[0] + (uv[0] - pt[0]) * eg, pt[1] + (uv[1] - pt[1]) * eg]
    }

    /// Forward mapping `src_center -> dst_center` via damped fixed-point/Newton inversion
    /// (used only when downstream `long_legs`/`body_height` forwards pose/face landmarks).
    pub(crate) fn forward_pixel_center(&self, source: [f32; 2]) -> Option<[f32; 2]> {
        let pad = self.max_disp_bound + 2.0;
        if source[0] < self.union_bbox[0] - pad
            || source[0] > self.union_bbox[2] + pad
            || source[1] < self.union_bbox[1] - pad
            || source[1] > self.union_bbox[3] + pad
        {
            return Some(source);
        }
        let mut p = source;
        for _ in 0..24 {
            let inv = self.inverse_pixel_center(p);
            let rx = inv[0] - source[0];
            let ry = inv[1] - source[1];
            let err = rx.abs().max(ry.abs());
            if err <= 0.005 {
                return Some(p);
            }
            let h = 0.25_f32;
            let ix = self.inverse_pixel_center([p[0] + h, p[1]]);
            let lx = self.inverse_pixel_center([p[0] - h, p[1]]);
            let iy = self.inverse_pixel_center([p[0], p[1] + h]);
            let ly = self.inverse_pixel_center([p[0], p[1] - h]);
            let a = (ix[0] - lx[0]) / (2.0 * h);
            let c = (ix[1] - lx[1]) / (2.0 * h);
            let b = (iy[0] - ly[0]) / (2.0 * h);
            let d = (iy[1] - ly[1]) / (2.0 * h);
            let det = a * d - b * c;
            if !det.is_finite() || det <= 1e-5 {
                p[0] -= 0.5 * rx;
                p[1] -= 0.5 * ry;
                continue;
            }
            let step_x = (d * rx - b * ry) / det;
            let step_y = (a * ry - c * rx) / det;
            let mut gain = 1.0_f32;
            let mut accepted = false;
            for _ in 0..8 {
                let cand = [p[0] - step_x * gain, p[1] - step_y * gain];
                if cand[0].is_finite() && cand[1].is_finite() {
                    let ci = self.inverse_pixel_center(cand);
                    let cerr = (ci[0] - source[0]).abs().max((ci[1] - source[1]).abs());
                    if cerr < err {
                        p = cand;
                        accepted = true;
                        break;
                    }
                }
                gain *= 0.5;
            }
            if !accepted {
                return Some(p);
            }
        }
        Some(p)
    }
}
