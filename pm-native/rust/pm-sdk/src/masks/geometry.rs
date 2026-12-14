use super::warp::build_dense_warp_cached;
use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;

/// Maps settled output normalized `(u, v)` coordinates back into uncropped,
/// unwarped source normalized `(u_src, v_src)` coordinates for aligned mask overlays.
pub(crate) struct OutputToSourceMapper {
    crop: pm_engine::crop::CropFrame,
    field: std::sync::Arc<pm_ai::warp::DenseWarpBuild>,
    lens: [f32; 3],
    sw: f32,
    sh: f32,
    dense_identity: bool,
    geometry_identity: bool,
    identity: bool,
}

impl OutputToSourceMapper {
    pub(crate) fn new(analysis: &PhotoAnalysis, params: &AdjustParams) -> Result<Self> {
        Self::with_max_edge(analysis, params, 768)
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
        Self::with_field(params, width, height, std::sync::Arc::new(field))
    }

    fn with_max_edge(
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
        field: std::sync::Arc<pm_ai::warp::DenseWarpBuild>,
    ) -> Result<Self> {
        let crop = params
            .crop
            .frame(pm_engine::crop::SourceSize { width, height })
            .map_err(anyhow::Error::msg)?;
        let lens = [params.distortion, params.keystone_v, params.keystone_h];
        anyhow::ensure!(
            lens.iter().all(|v| v.is_finite()),
            "non-finite lens geometry parameter"
        );
        let sw = width as f32;
        let sh = height as f32;
        let [a, b, c, d, e, f] = crop.affine;
        let crop_identity = (a - sw as f64).abs() < 1e-4
            && b.abs() < 1e-4
            && c.abs() < 1e-4
            && d.abs() < 1e-4
            && (e - sh as f64).abs() < 1e-4
            && f.abs() < 1e-4;
        // The shared field is immutable; scanning it per mask sample makes preparation quadratic.
        let dense_identity = field.field.is_identity();
        let mut mapper = Self {
            crop,
            field,
            lens,
            sw,
            sh,
            dense_identity,
            geometry_identity: false,
            identity: false,
        };
        mapper.geometry_identity =
            dense_identity && mapper.lens_coefficients().iter().all(|v| v.abs() <= 1e-4);
        mapper.identity = crop_identity && mapper.geometry_identity;
        Ok(mapper)
    }

    fn lens_coefficients(&self) -> [f32; 3] {
        [
            (self.lens[0] / 100.0).clamp(-1.0, 1.0),
            (self.lens[1] / 100.0).clamp(-1.0, 1.0) * 0.35,
            (self.lens[2] / 100.0).clamp(-1.0, 1.0) * 0.35,
        ]
    }

    #[inline]
    pub(crate) fn is_identity(&self) -> bool {
        self.identity
    }

    #[inline]
    pub(crate) fn output_fit(&self, max_w: u32, max_h: u32) -> (u32, u32) {
        self.crop
            .fit(max_w.max(1), max_h.max(1))
            .unwrap_or((max_w.max(1), max_h.max(1)))
    }

    /// S1 order: crop boundary -> lens -> pixel-center dense backmap -> source boundary.
    fn map_boundary(&self, p: [f32; 2]) -> [f32; 2] {
        let p = pm_render_contract::geometry::lens_backmap(
            p,
            [self.sw, self.sh],
            self.lens_coefficients(),
        );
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

    /// Invert the dense field, then the monotone lens backmap, then crop.
    fn source_preimages(&self, sx: f32, sy: f32) -> Result<Vec<[f64; 2]>> {
        anyhow::ensure!(
            sx.is_finite() && sy.is_finite(),
            "non-finite source geometry point"
        );
        let source = [sx, sy];
        let mut p = source;
        if !self.dense_identity {
            let residual = |p: [f32; 2]| {
                let q = eval_dense_inverse_warp(&self.field.field, p[0], p[1]);
                [q.0 - source[0], q.1 - source[1]]
            };
            let norm = |r: [f32; 2]| r[0].abs().max(r[1].abs());
            let mut converged = false;
            for _ in 0..32 {
                let r = residual(p);
                if norm(r) <= 0.01 {
                    converged = true;
                    break;
                }
                let h = 0.25;
                let rx = residual([p[0] + h, p[1]]);
                let lx = residual([p[0] - h, p[1]]);
                let ry = residual([p[0], p[1] + h]);
                let ly = residual([p[0], p[1] - h]);
                let (a, c) = ((rx[0] - lx[0]) / (2.0 * h), (rx[1] - lx[1]) / (2.0 * h));
                let (b, d) = ((ry[0] - ly[0]) / (2.0 * h), (ry[1] - ly[1]) / (2.0 * h));
                let det = a * d - b * c;
                anyhow::ensure!(
                    det.is_finite() && det > 1e-6,
                    "source dense geometry has no reliable inverse (folded/singular backmap)"
                );
                let step = [(d * r[0] - b * r[1]) / det, (a * r[1] - c * r[0]) / det];
                let mut gain = 1.0;
                let mut next = None;
                for _ in 0..12 {
                    let q = [p[0] - step[0] * gain, p[1] - step[1] * gain];
                    if q.iter().all(|v| v.is_finite()) && norm(residual(q)) < norm(r) {
                        next = Some(q);
                        break;
                    }
                    gain *= 0.5;
                }
                p = next.ok_or_else(|| {
                    anyhow::anyhow!("source dense geometry inverse did not converge")
                })?;
            }
            anyhow::ensure!(
                converged || norm(residual(p)) <= 0.01,
                "source dense geometry inverse did not converge"
            );
        }
        let p = pm_render_contract::geometry::lens_inverse_backmap(
            p.map(f64::from),
            [self.sw, self.sh],
            self.lens_coefficients(),
        );
        Ok(vec![self.crop.source_to_output(p)])
    }

    fn output_contains(uv: [f64; 2]) -> bool {
        uv.iter().all(|v| (-1e-6..=1.0 + 1e-6).contains(v))
    }

    /// Point consumers require one visible branch; ROI consumers use all branches instead.
    pub(crate) fn source_to_output_norm(&self, sx: f32, sy: f32) -> Result<(f32, f32)> {
        let preimages = self.source_preimages(sx, sy)?;
        let visible: Vec<_> = preimages
            .iter()
            .copied()
            .filter(|uv| Self::output_contains(*uv))
            .collect();
        anyhow::ensure!(visible.len() <= 1, "source geometry point has multiple visible preimages; landmark/shape feature is not applicable");
        let uv = visible
            .first()
            .or_else(|| (preimages.len() == 1).then(|| &preimages[0]))
            .ok_or_else(|| anyhow::anyhow!("source geometry point has no unique inverse"))?;
        let p = self.crop.output_to_source(*uv).map(|v| v as f32);
        let rx = self.map_boundary([p[0] + 0.25, p[1]]);
        let lx = self.map_boundary([p[0] - 0.25, p[1]]);
        let ry = self.map_boundary([p[0], p[1] + 0.25]);
        let ly = self.map_boundary([p[0], p[1] - 0.25]);
        let det = ((rx[0] - lx[0]) * (ry[1] - ly[1]) - (ry[0] - ly[0]) * (rx[1] - lx[1])) * 4.0;
        anyhow::ensure!(det.is_finite() && det.abs() > 1e-6, "source geometry point has a singular inverse; landmark/shape feature is not applicable");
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
        let nx = (((r - l).abs() * self.field.field.width as f64 / self.sw as f64 * 0.5).ceil()
            as usize)
            .clamp(12, 48);
        let ny = (((b - t).abs() * self.field.field.height as f64 / self.sh as f64 * 0.5).ceil()
            as usize)
            .clamp(12, 48);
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
                        if !self.geometry_identity && !Self::output_contains(uv) {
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
        if !self.geometry_identity {
            // A source ROI can cross/enclose the visible image without any visible source corner.
            for side in 0..4 {
                for i in 0..=48 {
                    let s = i as f64 / 48.0;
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
        }
        Ok(bounds.iter().all(|v| v.is_finite()).then_some(bounds))
    }

    #[inline]
    pub(crate) fn map_output_norm(&self, u_out: f32, v_out: f32) -> (f32, f32) {
        if self.identity {
            return (u_out, v_out);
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
        if !valid(u, v) { return None; }
        let (u, v) = liquify.map_or((u, v), |field| field.map_output_norm(u, v));
        let (su, sv) = self.map_output_norm(u, v);
        valid(su, sv).then_some((su, sv))
    }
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

/// Compute a compact `grid_w x grid_h` relative UV displacement field (`[du, dv]` pairs)
/// that warps an already-rendered `base_params` preview texture directly into `live_params`
/// in WebGL2 at 120 FPS without re-running ONNX or transferring full RGBA frames.
pub(crate) fn compute_relative_warp_grid(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<Vec<f32>> {
    Ok(
        compute_relative_warp_grid_with_support(
            analysis,
            base_params,
            live_params,
            grid_w,
            grid_h,
        )?
        .0,
    )
}

/// Return support from the same checked, drag-resolution live build as the grid.
pub(crate) fn compute_relative_warp_grid_with_support(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<(Vec<f32>, pm_ai::warp::BodySupportReport)> {
    use rayon::prelude::*;
    let gw = grid_w.clamp(16, 256) as usize;
    let gh = grid_h.clamp(16, 256) as usize;
    // Interactive WebGL2 drag grid only needs 256px resolution (~9x faster than 768px) and
    // caches `base_field` so repeated slider drag ticks skip rebuilding base completely!
    let drag_edge = (gw.max(gh) as u32).clamp(192, 256);
    let base = OutputToSourceMapper::with_max_edge(analysis, base_params, drag_edge)?;
    let live = OutputToSourceMapper::with_max_edge(analysis, live_params, drag_edge)?;
    let mut out = vec![0.0f32; gw * gh * 2];
    if (base.is_identity() && live.is_identity())
        || (base.crop.affine == live.crop.affine
            && base.lens == live.lens
            && base.field.field.width == live.field.field.width
            && base.field.field.height == live.field.field.height
            && base.field.field.xy == live.field.field.xy)
    {
        return Ok((out, live.field.body_support.clone()));
    }
    out.par_chunks_exact_mut(gw * 2)
        .enumerate()
        .try_for_each(|(gy_i, row)| -> Result<()> {
            let v = (gy_i as f64 + 0.5) / gh as f64;
            for gx_i in 0..gw {
                let u = (gx_i as f64 + 0.5) / gw as f64;
                let source = live.output_to_source_boundary([u, v]);
                anyhow::ensure!(base.source_is_visible(source.map(|v| v as f32)),
                    "relative preview requires source pixels outside the base geometry; exact render required");
                let (bu, bv) = base.source_to_output_norm(source[0] as f32, source[1] as f32)
                    .map_err(|error| anyhow::anyhow!("relative preview cannot select a unique base pixel; exact render required: {error}"))?;
                row[gx_i * 2] = bu - u as f32;
                row[gx_i * 2 + 1] = bv - v as f32;
            }
            Ok(())
        })?;
    Ok((out, live.field.body_support.clone()))
}

#[cfg(test)]
mod tests;
