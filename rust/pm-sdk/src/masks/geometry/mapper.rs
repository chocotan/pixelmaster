//! Output-to-source coordinate mapper and per-scanline row mapper.

use super::disp_stats::{cached_field_disp_stats, merge_row_pair_extrema, CachedFieldDispStats};
use crate::masks::constants::{
    BLOCK_BOUND_PAD_PX, BLOCK_BOUND_SOURCE_PAD_PX, BLOCK_TIGHTEN_ITERS, BLOCK_TIGHTEN_TEXEL_PAD,
    BOUND_TIGHTEN_TOL, CACHED_WARP_FIELD_EDGE, DISP_BLOCK, FRAME_EDGE_SAMPLES, IDENTITY_EPS,
    LENS_PARAM_DIVISOR, LENS_PERSPECTIVE_GAIN, NEWTON_BACKTRACK_DECAY, NEWTON_BACKTRACK_MAX,
    NEWTON_FD_INV_SQ, NEWTON_FD_STEP_PX, NEWTON_MAX_ITERS, NEWTON_RESIDUAL_TOL_PX,
    OUTPUT_UV_CONTAINS_EPS, ROI_EDGE_SAMPLES_MAX, ROI_EDGE_SAMPLES_MIN, ROI_FIELD_SAMPLE_DENSITY,
    SINGULAR_DET_EPS,
};
use crate::masks::warp::build_dense_warp_cached;
use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;
use std::sync::Arc;

/// Maps settled output normalized `(u, v)` coordinates back into uncropped,
/// unwarped source normalized `(u_src, v_src)` coordinates for aligned mask overlays.
pub(crate) struct OutputToSourceMapper {
    pub(super) crop: pm_engine::crop::CropFrame,
    pub(super) field: Arc<pm_ai::warp::DenseWarpBuild>,
    disp_stats: Arc<CachedFieldDispStats>,
    pub(super) lens: [f32; 3],
    pub(super) optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    sw: f32,
    sh: f32,
    crop_identity: bool,
    lens_identity: bool,
    optical_identity: bool,
    pub(super) dense_identity: bool,
    pub(super) geometry_identity: bool,
    max_disp_norm: [f32; 2],
}

impl OutputToSourceMapper {
    pub(crate) fn new(analysis: &PhotoAnalysis, params: &AdjustParams) -> Result<Self> {
        Self::with_max_edge(analysis, params, CACHED_WARP_FIELD_EDGE)
    }

    pub(crate) fn for_source(
        analysis: Option<&PhotoAnalysis>,
        params: &AdjustParams,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        if let Some(analysis) = analysis {
            anyhow::ensure!(
                (analysis.source_width, analysis.source_height) == (width, height),
                "mask analysis and source dimensions differ"
            );
            return Self::new(analysis, params);
        }
        // Pure hand-painted masks still pass through crop and lens geometry.
        let field = pm_ai::warp::DenseWarpBuild {
            field: pm_ai::warp::DenseWarpField::identity(width, height),
            body_support: Default::default(),
        };
        Self::with_field(params, width, height, Arc::new(field))
    }

    pub(super) fn with_max_edge(
        analysis: &PhotoAnalysis,
        params: &AdjustParams,
        max_edge: u32,
    ) -> Result<Self> {
        Self::with_field(
            params,
            analysis.source_width,
            analysis.source_height,
            build_dense_warp_cached(analysis, params, max_edge)?,
        )
    }

    fn with_field(
        params: &AdjustParams,
        width: u32,
        height: u32,
        field: Arc<pm_ai::warp::DenseWarpBuild>,
    ) -> Result<Self> {
        let crop = params
            .crop
            .frame(pm_engine::crop::SourceSize { width, height })
            .map_err(anyhow::Error::msg)?;
        let (kv_src, kh_src) = pm_render_contract::geometry::orient_keystone_from_affine(
            params.keystone_v,
            params.keystone_h,
            crop.affine.map(|v| v as f32),
            [width as f32, height as f32],
        );
        let lens = [params.distortion, kv_src, kh_src];
        anyhow::ensure!(
            lens.iter().all(|v| v.is_finite()),
            "non-finite lens geometry parameter"
        );
        let sw = width as f32;
        let sh = height as f32;
        let [a, b, c, d, e, f] = crop.affine;
        let crop_eps = f64::from(IDENTITY_EPS);
        let crop_identity = (a - sw as f64).abs() < crop_eps
            && b.abs() < crop_eps
            && c.abs() < crop_eps
            && d.abs() < crop_eps
            && (e - sh as f64).abs() < crop_eps
            && f.abs() < crop_eps;
        // Cache field identity & 16x16 block displacement extrema per immutable Arc<DenseWarpBuild>.
        let disp_stats = cached_field_disp_stats(&field);
        let dense_identity = disp_stats.is_identity;
        let max_disp_px = disp_stats.max_disp_px;
        let lens_identity = lens_coefficients_from(lens)
            .iter()
            .all(|v| v.abs() <= IDENTITY_EPS);
        let geometry_identity = dense_identity && lens_identity;
        Ok(Self {
            crop,
            field,
            disp_stats,
            lens,
            optical: None,
            sw,
            sh,
            crop_identity,
            lens_identity,
            optical_identity: true,
            dense_identity,
            geometry_identity,
            max_disp_norm: [
                (max_disp_px[0] + BLOCK_BOUND_SOURCE_PAD_PX) / sw.max(1.0),
                (max_disp_px[1] + BLOCK_BOUND_SOURCE_PAD_PX) / sh.max(1.0),
            ],
        })
    }

    pub(crate) fn with_optical(
        mut self,
        optical: Option<Arc<pm_render_contract::OpticalCorrectionLut>>,
    ) -> Self {
        let optical = optical.filter(|lut| lut.has_geometry_warp());
        self.optical_identity = optical.is_none();
        self.optical = optical;
        self.geometry_identity = self.dense_identity && self.lens_identity && self.optical_identity;
        self
    }

    #[inline]
    fn lens_coefficients(&self) -> [f32; 3] {
        lens_coefficients_from(self.lens)
    }

    #[inline]
    pub(crate) fn is_identity(&self) -> bool {
        self.crop_identity && self.geometry_identity
    }

    #[inline]
    pub(super) fn is_dense_only(&self) -> bool {
        self.crop_identity && self.lens_identity && self.optical_identity
    }

    #[inline]
    pub(super) fn source_size(&self) -> (f32, f32) {
        (self.sw, self.sh)
    }

    pub(super) fn body_support(&self) -> pm_ai::warp::BodySupportReport {
        self.field.body_support.clone()
    }

    pub(super) fn same_transform_as(&self, other: &Self) -> bool {
        let same_optical = match (&self.optical, &other.optical) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.content_hash() == b.content_hash(),
            _ => false,
        };
        (self.is_identity() && other.is_identity())
            || (self.crop.affine == other.crop.affine
                && self.lens == other.lens
                && same_optical
                && self.field.field.width == other.field.field.width
                && self.field.field.height == other.field.field.height
                && self.field.field.xy == other.field.field.xy)
    }

    #[inline]
    pub(super) fn block_max_disp(&self, u0: f32, v0: f32, u1: f32, v1: f32) -> f32 {
        self.disp_stats.max_disp_in_norm_rect(
            self.field.field.width as usize,
            self.field.field.height as usize,
            u0,
            v0,
            u1,
            v1,
        )
    }

    #[inline]
    pub(crate) fn output_fit(&self, max_w: u32, max_h: u32) -> (u32, u32) {
        self.crop
            .fit(max_w.max(1), max_h.max(1))
            .unwrap_or((max_w.max(1), max_h.max(1)))
    }

    /// S1 order: crop boundary -> lens -> optical LUT -> pixel-center dense backmap -> source boundary.
    pub(super) fn map_boundary(&self, p: [f32; 2]) -> [f32; 2] {
        let p = pm_render_contract::geometry::lens_backmap(
            p,
            [self.sw, self.sh],
            self.lens_coefficients(),
        );
        let p = match self.optical.as_deref() {
            Some(lut) => pm_render_contract::optical_backmap(p, lut),
            None => p,
        };
        let (x, y) = eval_dense_inverse_warp(&self.field.field, p[0], p[1]);
        [x, y]
    }

    pub(crate) fn output_to_source_boundary(&self, uv: [f64; 2]) -> [f64; 2] {
        let p = self.crop.output_to_source(uv);
        if self.geometry_identity {
            return p;
        }
        self.map_boundary(p.map(|v| v as f32)).map(f64::from)
    }

    /// Invert the dense field, then the monotone optical LUT, then lens backmap, then crop.
    pub(super) fn source_preimages(&self, sx: f32, sy: f32) -> Result<Vec<[f64; 2]>> {
        anyhow::ensure!(
            sx.is_finite() && sy.is_finite(),
            "non-finite source geometry point"
        );
        let p = if self.dense_identity {
            [sx, sy]
        } else {
            invert_dense_warp(&self.field.field, [sx, sy])?
        };
        let p = p.map(f64::from);
        let p = match self.optical.as_deref() {
            Some(lut) => pm_render_contract::optical_inverse_backmap(p, lut),
            None => p,
        };
        let p = pm_render_contract::geometry::lens_inverse_backmap(
            p,
            [self.sw, self.sh],
            self.lens_coefficients(),
        );
        Ok(vec![self.crop.source_to_output(p)])
    }

    fn output_contains(uv: [f64; 2]) -> bool {
        uv.iter()
            .all(|v| (-OUTPUT_UV_CONTAINS_EPS..=1.0 + OUTPUT_UV_CONTAINS_EPS).contains(v))
    }

    /// Point consumers require one visible branch; ROI consumers use all branches instead.
    pub(crate) fn source_to_output_norm(&self, sx: f32, sy: f32) -> Result<(f32, f32)> {
        let preimages = self.source_preimages(sx, sy)?;
        let visible: Vec<_> = preimages
            .iter()
            .copied()
            .filter(|uv| Self::output_contains(*uv))
            .collect();
        anyhow::ensure!(
            visible.len() <= 1,
            "source geometry point has multiple visible preimages; landmark/shape feature is not applicable"
        );
        let uv = visible
            .first()
            .or_else(|| (preimages.len() == 1).then(|| &preimages[0]))
            .ok_or_else(|| anyhow::anyhow!("source geometry point has no unique inverse"))?;
        let p = self.crop.output_to_source(*uv).map(|v| v as f32);
        let h = NEWTON_FD_STEP_PX;
        let rx = self.map_boundary([p[0] + h, p[1]]);
        let lx = self.map_boundary([p[0] - h, p[1]]);
        let ry = self.map_boundary([p[0], p[1] + h]);
        let ly = self.map_boundary([p[0], p[1] - h]);
        let det = ((rx[0] - lx[0]) * (ry[1] - ly[1]) - (ry[0] - ly[0]) * (rx[1] - lx[1]))
            * NEWTON_FD_INV_SQ;
        anyhow::ensure!(
            det.is_finite() && det.abs() > SINGULAR_DET_EPS,
            "source geometry point has a singular inverse; landmark/shape feature is not applicable"
        );
        Ok((uv[0] as f32, uv[1] as f32))
    }

    pub(crate) fn source_is_visible(&self, p: [f32; 2]) -> bool {
        self.source_preimages(p[0], p[1])
            .map_or(true, |points| points.into_iter().any(Self::output_contains))
    }

    /// Nonlinear ROI extrema need boundary samples, not just four crop-transformed corners.
    /// None means no intersection with the visible image; inversion failures remain errors.
    pub(crate) fn project_source_rect(&self, rect: [f64; 4]) -> Result<Option<[f64; 4]>> {
        let [l, t, r, b] = rect;
        if self.geometry_identity {
            let mut bounds = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            for p in [[l, t], [r, t], [l, b], [r, b]] {
                for uv in self.source_preimages(p[0] as f32, p[1] as f32)? {
                    bounds[0] = bounds[0].min(uv[0]);
                    bounds[1] = bounds[1].min(uv[1]);
                    bounds[2] = bounds[2].max(uv[0]);
                    bounds[3] = bounds[3].max(uv[1]);
                }
            }
            return Ok(bounds.iter().all(|v| v.is_finite()).then_some(bounds));
        }
        let nx = (((r - l).abs() * self.field.field.width as f64 / self.sw as f64
            * ROI_FIELD_SAMPLE_DENSITY)
            .ceil() as usize)
            .clamp(ROI_EDGE_SAMPLES_MIN, ROI_EDGE_SAMPLES_MAX);
        let ny = (((b - t).abs() * self.field.field.height as f64 / self.sh as f64
            * ROI_FIELD_SAMPLE_DENSITY)
            .ceil() as usize)
            .clamp(ROI_EDGE_SAMPLES_MIN, ROI_EDGE_SAMPLES_MAX);
        let mut bounds = [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        for (count, horizontal) in [(nx, true), (ny, false)] {
            for i in 0..=count {
                let s = i as f64 / count as f64;
                let points = if horizontal {
                    [[l + (r - l) * s, t], [l + (r - l) * s, b]]
                } else {
                    [[l, t + (b - t) * s], [r, t + (b - t) * s]]
                };
                for p in points {
                    for uv in self.source_preimages(p[0] as f32, p[1] as f32)? {
                        if !Self::output_contains(uv) {
                            continue;
                        }
                        bounds[0] = bounds[0].min(uv[0]);
                        bounds[1] = bounds[1].min(uv[1]);
                        bounds[2] = bounds[2].max(uv[0]);
                        bounds[3] = bounds[3].max(uv[1]);
                    }
                }
            }
        }
        // A source ROI can cross/enclose the visible image without any visible source corner.
        for side in 0..4 {
            for i in 0..=FRAME_EDGE_SAMPLES {
                let s = i as f64 / FRAME_EDGE_SAMPLES as f64;
                let uv = match side {
                    0 => [s, 0.0],
                    1 => [1.0, s],
                    2 => [1.0 - s, 1.0],
                    _ => [0.0, 1.0 - s],
                };
                let p = self.output_to_source_boundary(uv);
                if p[0] >= l && p[0] <= r && p[1] >= t && p[1] <= b {
                    bounds[0] = bounds[0].min(uv[0]);
                    bounds[1] = bounds[1].min(uv[1]);
                    bounds[2] = bounds[2].max(uv[0]);
                    bounds[3] = bounds[3].max(uv[1]);
                }
            }
        }
        Ok(bounds.iter().all(|v| v.is_finite()).then_some(bounds))
    }

    /// Fast O(1) conservative normalized output bounding box for a source normalized rect
    /// `[u0, v0, u1, v1]`. When only dense warps are active (identity crop & lens), expands by
    /// the exact cached global max displacement `|dx|, |dy|` in O(1) without Newton solves.
    pub(crate) fn fast_project_source_rect_norm(
        &self,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
    ) -> Result<Option<[f32; 4]>> {
        if self.is_identity() {
            return Ok(Some([u0, v0, u1, v1]));
        }
        if self.is_dense_only() {
            let mut l = (u0 - self.max_disp_norm[0]).clamp(0.0, 1.0);
            let mut t = (v0 - self.max_disp_norm[1]).clamp(0.0, 1.0);
            let mut r = (u1 + self.max_disp_norm[0]).clamp(0.0, 1.0);
            let mut b = (v1 + self.max_disp_norm[1]).clamp(0.0, 1.0);
            if l >= r || t >= b {
                return Ok(None);
            }
            // Tighten the conservative output bounds using the precomputed 16x16 block displacement
            // extrema (<= 1536 blocks total -> ~0.001ms per query, strictly conservative & bit-exact).
            let f = &self.field.field;
            if !self.dense_identity && f.width > 1 && f.height > 1 {
                let fw = f.width as usize;
                let fh = f.height as usize;
                let inv_sw = 1.0 / self.sw.max(1.0);
                let inv_sh = 1.0 / self.sh.max(1.0);
                let pad_u = BLOCK_BOUND_PAD_PX / fw as f32 + inv_sw;
                let pad_v = BLOCK_BOUND_PAD_PX / fh as f32 + inv_sh;
                for _ in 0..BLOCK_TIGHTEN_ITERS {
                    let Some(extrema) = self.disp_stats.extrema_in_norm_rect(
                        fw,
                        fh,
                        [l, t, r, b],
                        BLOCK_TIGHTEN_TEXEL_PAD,
                    ) else {
                        break;
                    };
                    let nl = (u0 - extrema.max_dx * inv_sw - pad_u).clamp(l, 1.0);
                    let nr = (u1 - extrema.min_dx * inv_sw + pad_u).clamp(0.0, r);
                    let nt = (v0 - extrema.max_dy * inv_sh - pad_v).clamp(t, 1.0);
                    let nb = (v1 - extrema.min_dy * inv_sh + pad_v).clamp(0.0, b);
                    if nl >= nr || nt >= nb {
                        return Ok(None);
                    }
                    let converged = (nl - l).abs() < BOUND_TIGHTEN_TOL
                        && (r - nr).abs() < BOUND_TIGHTEN_TOL
                        && (nt - t).abs() < BOUND_TIGHTEN_TOL
                        && (b - nb).abs() < BOUND_TIGHTEN_TOL;
                    l = nl;
                    r = nr;
                    t = nt;
                    b = nb;
                    if converged {
                        break;
                    }
                }
            }
            return Ok((l < r && t < b).then_some([l, t, r, b]));
        }
        if self.geometry_identity {
            let rect = [
                (u0.clamp(0.0, 1.0) * self.sw) as f64,
                (v0.clamp(0.0, 1.0) * self.sh) as f64,
                (u1.clamp(0.0, 1.0) * self.sw) as f64,
                (v1.clamp(0.0, 1.0) * self.sh) as f64,
            ];
            return Ok(self
                .project_source_rect(rect)?
                .map(|[l, t, r, b]| [l as f32, t as f32, r as f32, b as f32]));
        }
        // Nonlinear lens/keystone + crop/warp combinations have no proven finite-sample
        // conservative bounding box for arbitrary narrow interior masks: fall back to full
        // frame scan so overlays never clip visible hair/skin/lip bands.
        Ok(Some([0.0, 0.0, 1.0, 1.0]))
    }

    #[inline]
    pub(crate) fn map_output_norm(&self, u_out: f32, v_out: f32) -> (f32, f32) {
        if self.is_identity() {
            return (u_out, v_out);
        }
        if self.is_dense_only() {
            let (x, y) =
                eval_dense_inverse_warp(&self.field.field, u_out * self.sw, v_out * self.sh);
            return (x / self.sw, y / self.sh);
        }
        let p = self.output_to_source_boundary([u_out as f64, v_out as f64]);
        (p[0] as f32 / self.sw, p[1] as f32 / self.sh)
    }

    /// Only final-view consumers undo manual liquify; frame overlays precede it.
    #[inline]
    pub(crate) fn map_display_norm(
        &self,
        u: f32,
        v: f32,
        liquify: Option<&crate::liquify::LiquifyState>,
    ) -> Option<(f32, f32)> {
        let valid = |x, y| (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y);
        if !valid(u, v) {
            return None;
        }
        let (u, v) = liquify.map_or((u, v), |field| field.map_output_norm(u, v));
        let (su, sv) = self.map_output_norm(u, v);
        valid(su, sv).then_some((su, sv))
    }

    /// Precompute per-row vertical dense-warp indices once per output scanline `v_out`.
    /// Bit-identical to calling `map_display_norm(u, v_out, None)` on every pixel.
    #[inline]
    pub(crate) fn row_mapper(&self, v_out: f32) -> OutputRowMapper<'_> {
        if !(0.0..=1.0).contains(&v_out) {
            return OutputRowMapper::OutOfBounds;
        }
        if self.is_identity() {
            return OutputRowMapper::Identity { v: v_out };
        }
        if self.is_dense_only() {
            let f = &self.field.field;
            if f.width <= 1 && f.height <= 1 {
                return OutputRowMapper::Identity { v: v_out };
            }
            let sy = v_out * self.sh;
            let fy = ((sy - 0.5) + 0.5) * f.height as f32 / f.source_height.max(1) as f32 - 0.5;
            let fy = fy.clamp(0.0, (f.height - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(f.height as usize - 1);
            let ty = fy - y0 as f32;
            let w = f.width as usize;
            let stride = w * 2;
            let (disp_row0, disp_row1) = self.disp_stats.row_pair_slices(y0, y1);
            return OutputRowMapper::Dense {
                row0: &f.xy[y0 * stride..(y0 + 1) * stride],
                row1: &f.xy[y1 * stride..(y1 + 1) * stride],
                disp_row0,
                disp_row1,
                fw: w,
                fw_f: f.width as f32,
                fw_max: (f.width - 1) as f32,
                src_w_safe: f.source_width.max(1) as f32,
                sw: self.sw,
                sh: self.sh,
                sy,
                ty,
            };
        }
        OutputRowMapper::General {
            mapper: self,
            v: v_out,
        }
    }
}

pub(crate) enum OutputRowMapper<'a> {
    OutOfBounds,
    Identity {
        v: f32,
    },
    Dense {
        row0: &'a [f32],
        row1: &'a [f32],
        disp_row0: &'a [[f32; 4]],
        disp_row1: &'a [[f32; 4]],
        fw: usize,
        fw_f: f32,
        fw_max: f32,
        src_w_safe: f32,
        sw: f32,
        sh: f32,
        sy: f32,
        ty: f32,
    },
    General {
        mapper: &'a OutputToSourceMapper,
        v: f32,
    },
}

impl<'a> OutputRowMapper<'a> {
    /// Return conservative source UV bounds `[u_min, v_min, u_max, v_max]` and whether every pixel
    /// in `[u_lo, u_hi]` has identically zero displacement (`dx == 0 && dy == 0`, so `su = (u*sw)/sw`
    /// and `sv = sy/sh`). Returns `None` if the span cannot be bounded cheaply (e.g. `General`), or
    /// `Some(None)` if the entire span is out of bounds.
    #[inline]
    pub(crate) fn span_source_bounds(&self, u_lo: f32, u_hi: f32) -> Option<Option<([f32; 4], bool)>> {
        match *self {
            Self::OutOfBounds => Some(None),
            Self::Identity { v } => {
                let lo = u_lo.max(0.0);
                let hi = u_hi.min(1.0);
                if lo > hi {
                    Some(None)
                } else {
                    Some(Some(([lo, v, hi, v], true)))
                }
            }
            Self::Dense {
                disp_row0,
                disp_row1,
                fw,
                fw_f,
                fw_max,
                src_w_safe,
                sw,
                sh,
                sy,
                ..
            } => {
                if disp_row0.is_empty() || disp_row1.is_empty() {
                    return None;
                }
                let lo = u_lo.max(0.0);
                let hi = u_hi.min(1.0);
                if lo > hi {
                    return Some(None);
                }
                let sx_lo = lo * sw;
                let sx_hi = hi * sw;
                let fx0 = (((sx_lo - 0.5) + 0.5) * fw_f / src_w_safe - 0.5).clamp(0.0, fw_max);
                let fx1 = (((sx_hi - 0.5) + 0.5) * fw_f / src_w_safe - 0.5).clamp(0.0, fw_max);
                let gx0 = fx0.floor() as usize;
                let gx1 = (fx1.floor() as usize + 1).min(fw - 1);
                let bx0 = (gx0 / DISP_BLOCK).min(disp_row0.len() - 1);
                let bx1 = (gx1 / DISP_BLOCK).min(disp_row0.len() - 1);
                let extrema = merge_row_pair_extrema(disp_row0, disp_row1, bx0, bx1)?;
                let zero_disp = extrema.is_exact_zero();
                let u_min = ((sx_lo + extrema.min_dx) / sw).clamp(0.0, 1.0);
                let u_max = ((sx_hi + extrema.max_dx) / sw).clamp(0.0, 1.0);
                let v_min = ((sy + extrema.min_dy) / sh).clamp(0.0, 1.0);
                let v_max = ((sy + extrema.max_dy) / sh).clamp(0.0, 1.0);
                if (sx_hi + extrema.max_dx) / sw < 0.0
                    || (sx_lo + extrema.min_dx) / sw > 1.0
                    || (sy + extrema.max_dy) / sh < 0.0
                    || (sy + extrema.min_dy) / sh > 1.0
                {
                    return Some(None);
                }
                Some(Some(([u_min, v_min, u_max, v_max], zero_disp)))
            }
            Self::General { .. } => None,
        }
    }

    /// Exact `sv = (sy + 0.0) / sh` for a zero-displacement `Identity` or `Dense` span.
    #[inline]
    pub(crate) fn zero_disp_v(&self) -> Option<f32> {
        match *self {
            Self::Identity { v } => Some(v),
            Self::Dense { sy, sh, .. } => {
                let sv = sy / sh;
                (0.0..=1.0).contains(&sv).then_some(sv)
            }
            _ => None,
        }
    }

    /// Exact `su = (u * sw + 0.0) / sw` for a zero-displacement `Identity` or `Dense` pixel.
    #[inline]
    pub(crate) fn zero_disp_u(&self, u: f32) -> Option<f32> {
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        match *self {
            Self::Identity { .. } => Some(u),
            Self::Dense { sw, .. } => {
                let su = (u * sw) / sw;
                (0.0..=1.0).contains(&su).then_some(su)
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn map_u(&self, u: f32) -> Option<(f32, f32)> {
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        match *self {
            Self::OutOfBounds => None,
            Self::Identity { v } => Some((u, v)),
            Self::Dense {
                row0,
                row1,
                fw,
                fw_f,
                fw_max,
                src_w_safe,
                sw,
                sh,
                sy,
                ty,
                ..
            } => {
                let sx = u * sw;
                let fx = (((sx - 0.5) + 0.5) * fw_f / src_w_safe - 0.5).clamp(0.0, fw_max);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(fw - 1);
                let tx = fx - x0 as f32;
                let i0 = x0 * 2;
                let i1 = x1 * 2;
                let dx_top = row0[i0] + (row0[i1] - row0[i0]) * tx;
                let dx_bot = row1[i0] + (row1[i1] - row1[i0]) * tx;
                let dy_top = row0[i0 + 1] + (row0[i1 + 1] - row0[i0 + 1]) * tx;
                let dy_bot = row1[i0 + 1] + (row1[i1 + 1] - row1[i0 + 1]) * tx;
                let dx = dx_top + (dx_bot - dx_top) * ty;
                let dy = dy_top + (dy_bot - dy_top) * ty;
                let dx = if dx.is_finite() { dx } else { 0.0 };
                let dy = if dy.is_finite() { dy } else { 0.0 };
                let su = (sx + dx) / sw;
                let sv = (sy + dy) / sh;
                ((0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv)).then_some((su, sv))
            }
            Self::General { mapper, v } => mapper.map_display_norm(u, v, None),
        }
    }
}

#[inline]
fn lens_coefficients_from(lens: [f32; 3]) -> [f32; 3] {
    [
        (lens[0] / LENS_PARAM_DIVISOR).clamp(-1.0, 1.0),
        (lens[1] / LENS_PARAM_DIVISOR).clamp(-1.0, 1.0) * LENS_PERSPECTIVE_GAIN,
        (lens[2] / LENS_PARAM_DIVISOR).clamp(-1.0, 1.0) * LENS_PERSPECTIVE_GAIN,
    ]
}

#[inline]
fn eval_dense_inverse_warp(field: &pm_ai::warp::DenseWarpField, sx: f32, sy: f32) -> (f32, f32) {
    if field.width <= 1 && field.height <= 1 {
        return (sx, sy);
    }
    // Crop/lens coordinates are pixel boundaries; dense fields use pixel-center indices.
    let (dx, dy) = field.sample_at_source(sx - 0.5, sy - 0.5);
    (sx + dx, sy + dy)
}

fn invert_dense_warp(field: &pm_ai::warp::DenseWarpField, source: [f32; 2]) -> Result<[f32; 2]> {
    let residual = |p: [f32; 2]| {
        let q = eval_dense_inverse_warp(field, p[0], p[1]);
        [q.0 - source[0], q.1 - source[1]]
    };
    let norm = |r: [f32; 2]| r[0].abs().max(r[1].abs());
    let mut p = source;
    let mut converged = false;
    for _ in 0..NEWTON_MAX_ITERS {
        let r = residual(p);
        if norm(r) <= NEWTON_RESIDUAL_TOL_PX {
            converged = true;
            break;
        }
        let h = NEWTON_FD_STEP_PX;
        let rx = residual([p[0] + h, p[1]]);
        let lx = residual([p[0] - h, p[1]]);
        let ry = residual([p[0], p[1] + h]);
        let ly = residual([p[0], p[1] - h]);
        let (a, c) = ((rx[0] - lx[0]) / (2.0 * h), (rx[1] - lx[1]) / (2.0 * h));
        let (b, d) = ((ry[0] - ly[0]) / (2.0 * h), (ry[1] - ly[1]) / (2.0 * h));
        let det = a * d - b * c;
        anyhow::ensure!(
            det.is_finite() && det > SINGULAR_DET_EPS,
            "source dense geometry has no reliable inverse (folded/singular backmap)"
        );
        let step = [(d * r[0] - b * r[1]) / det, (a * r[1] - c * r[0]) / det];
        let mut gain = 1.0;
        let mut next = None;
        for _ in 0..NEWTON_BACKTRACK_MAX {
            let q = [p[0] - step[0] * gain, p[1] - step[1] * gain];
            if q.iter().all(|v| v.is_finite()) && norm(residual(q)) < norm(r) {
                next = Some(q);
                break;
            }
            gain *= NEWTON_BACKTRACK_DECAY;
        }
        p = next.ok_or_else(|| {
            anyhow::anyhow!("source dense geometry inverse did not converge")
        })?;
    }
    anyhow::ensure!(
        converged || norm(residual(p)) <= NEWTON_RESIDUAL_TOL_PX,
        "source dense geometry inverse did not converge"
    );
    Ok(p)
}
