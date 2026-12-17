//! Unified dense displacement field composer (`DenseWarpField`).
//!
//! Composes all facial and body reshaping into one single backward pixel-space
//! displacement field (`src = dst + warp`) shared identically by:
//!   1. Halide L1 preview & export (sampled once with Catmull-Rom bicubic),
//!   2. Real-time WebGL2 drag preview (`compute_relative_warp_grid`), and
//!   3. L2 AI retouch mask alignment (inverse-warped semantic masks).
//!
//! Faces are sampled in backward order: neural flows, small-face mesh, cranial
//! arch, UV mesh, contour, symmetry, then organ tables. Only this face field
//! gets border fade, displacement cap and Jacobian relaxation. Body composition
//! samples the face field at the body program's inverse pixel center.

mod contour;
mod cranial;
mod execute;
mod filters;
mod jacobian;
mod organ;
mod semantic;
mod small_face;
mod symmetry;

use super::body_shaping_program::{BodySupportReport, PreparedBodyProgram};
use crate::analyzer::PhotoAnalysis;
use crate::warp::LiquifyParams;
use anyhow::{ensure, Result};
use execute::build_face_only_dense;
pub(super) use semantic::SemanticWarpGuard;

const MAX_FIELD_EDGE: u32 = 768;

fn trace_prepare(started: &mut Option<std::time::Instant>, phase: &str) {
    if let Some(start) = started {
        eprintln!("[pm-ai] warp_prepare_cpu phase={phase} ms={:.6}", start.elapsed().as_secs_f64() * 1000.0);
        *start = std::time::Instant::now();
    }
}

/// Dense backward pixel-space displacement field (`src_x = dst_x + dx`, `src_y = dst_y + dy`).
#[derive(Debug, Clone)]
pub struct DenseWarpField {
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    /// Interleaved `(dx, dy)` in full source pixels, length `width * height * 2`.
    pub xy: Vec<f32>,
}

impl DenseWarpField {
    pub fn identity(source_width: u32, source_height: u32) -> Self {
        Self {
            width: 1,
            height: 1,
            source_width: source_width.max(1),
            source_height: source_height.max(1),
            xy: vec![0.0, 0.0],
        }
    }

    pub fn is_identity(&self) -> bool {
        (self.width <= 1 && self.height <= 1) || self.xy.iter().all(|v| v.abs() < 1e-4)
    }

    /// Bilinearly sample backward displacement `(dx, dy)` at full source pixel `(sx, sy)`.
    #[inline]
    pub fn sample_at_source(&self, sx: f32, sy: f32) -> (f32, f32) {
        if self.width <= 1 && self.height <= 1 {
            return (0.0, 0.0);
        }
        let fx = (sx + 0.5) * self.width as f32 / self.source_width.max(1) as f32 - 0.5;
        let fy = (sy + 0.5) * self.height as f32 / self.source_height.max(1) as f32 - 0.5;
        let fx = fx.clamp(0.0, (self.width - 1) as f32);
        let fy = fy.clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width as usize - 1);
        let y1 = (y0 + 1).min(self.height as usize - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as usize;
        let i00 = (y0 * w + x0) * 2;
        let i10 = (y0 * w + x1) * 2;
        let i01 = (y1 * w + x0) * 2;
        let i11 = (y1 * w + x1) * 2;
        let dx_top = self.xy[i00] + (self.xy[i10] - self.xy[i00]) * tx;
        let dx_bot = self.xy[i01] + (self.xy[i11] - self.xy[i01]) * tx;
        let dy_top = self.xy[i00 + 1] + (self.xy[i10 + 1] - self.xy[i00 + 1]) * tx;
        let dy_bot = self.xy[i01 + 1] + (self.xy[i11 + 1] - self.xy[i01 + 1]) * tx;
        let dx = dx_top + (dx_bot - dx_top) * ty;
        let dy = dy_top + (dy_bot - dy_top) * ty;
        (
            if dx.is_finite() { dx } else { 0.0 },
            if dy.is_finite() { dy } else { 0.0 },
        )
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Build the unified dense backward displacement field for one photo and parameter state
/// at full production quality (`max_edge = 768`).
pub fn build_dense_warp_field(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
) -> Result<DenseWarpField> {
    build_dense_warp_field_with_max_edge(analysis, liquify, active_face, MAX_FIELD_EDGE)
}

#[derive(Debug, Clone)]
pub struct DenseWarpBuild {
    pub field: DenseWarpField,
    pub body_support: BodySupportReport,
}

pub fn build_dense_warp_field_with_max_edge(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Result<DenseWarpField> {
    Ok(build_dense_warp_with_report(analysis, liquify, active_face, max_edge)?.field)
}

/// One shared builder for render, export, retouch and live-grid consumers.
pub fn build_dense_warp_with_report(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Result<DenseWarpBuild> {
    let mut trace = std::env::var_os("PM_WARP_PREPARE_TRACE").map(|_| std::time::Instant::now());
    ensure!(liquify.as_sig_vec().iter().all(|v| v.is_finite()), "non-finite reshape parameter");
    // Body uses one canonical sampling lattice across live/settled/export.
    let max_edge = if liquify.body_active() { MAX_FIELD_EDGE } else { max_edge };
    let face = build_face_only_dense(analysis, liquify, active_face, max_edge);
    trace_prepare(&mut trace, "dense.face_total");
    let body = PreparedBodyProgram::prepare(analysis, liquify, active_face)?;
    trace_prepare(&mut trace, "dense.body_prepare");
    if body.is_identity() {
        return Ok(DenseWarpBuild { field: face, body_support: body.report });
    }
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    let cap = max_edge.clamp(64, MAX_FIELD_EDGE);
    let scale = (cap as f32 / sw.max(sh) as f32).min(1.0);
    let (width, height) = (((sw as f32*scale).round() as u32).max(2),
        ((sh as f32*scale).round() as u32).max(2));
    let mut xy = vec![0.0; width as usize * height as usize * 2];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8));
    let rows_per_chunk = (height as usize).div_ceil(threads);
    let face_is_id = face.width <= 1 && face.height <= 1;
    std::thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::new();
        for (chunk_index, chunk) in xy.chunks_mut(rows_per_chunk * width as usize * 2).enumerate() {
            let body = &body;
            let face = &face;
            workers.push(scope.spawn(move || -> Result<()> {
                for (local_y, row) in chunk.chunks_mut(width as usize * 2).enumerate() {
                    let y = chunk_index * rows_per_chunk + local_y;
                    let py = (y as f32 + 0.5) * sh as f32 / height as f32 - 0.5;
                    for (x, delta) in row.chunks_exact_mut(2).enumerate() {
                        let px = (x as f32 + 0.5) * sw as f32 / width as f32 - 0.5;
                        let point = [px, py];
                        let source = body.inverse_pixel_center(point)?;
                        let (fx, fy) = if face_is_id { (0.0, 0.0) } else { face.sample_at_source(source[0], source[1]) };
                        let value = [source[0] - px + fx, source[1] - py + fy];
                        ensure!(value.iter().all(|v| v.is_finite()), "non-finite composed dense backmap");
                        delta.copy_from_slice(&value);
                    }
                }
                Ok(())
            }));
        }
        for worker in workers {
            worker.join().expect("body dense worker panicked")?;
        }
        Ok(())
    })?;
    trace_prepare(&mut trace, "dense.body_compose");
    Ok(DenseWarpBuild { field: DenseWarpField { width, height, source_width: sw, source_height: sh, xy },
        body_support: body.report })
}

/// Face field lattice preserving the source aspect ratio, capped by `max_edge`.
fn face_field_dims(sw: u32, sh: u32, max_edge: u32) -> (u32, u32) {
    let cap = max_edge.clamp(64, MAX_FIELD_EDGE);
    let max_src = sw.max(sh);
    if max_src <= cap {
        return (sw.max(2), sh.max(2));
    }
    let scale = cap as f32 / max_src as f32;
    (((sw as f32 * scale).round() as u32).max(2), ((sh as f32 * scale).round() as u32).max(2))
}

/// Populate the analysis-keyed semantic protection cache that the first face reshape request would
/// otherwise build on the foreground. Same key and builder as `build_face_only_dense`; no result is
/// returned because the cache is the product.
pub fn prewarm_semantic_guard(analysis: &PhotoAnalysis, active_face: Option<usize>, max_edge: u32) {
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    if sw == 0 || sh == 0 {
        return;
    }
    let (field_w, field_h) = face_field_dims(sw, sh, max_edge);
    let _ = SemanticWarpGuard::from_analysis_cached(analysis, field_w as usize, field_h as usize, active_face);
}

#[cfg(test)]
mod prepare_reference;
#[cfg(test)]
mod prepare_tests;
#[cfg(test)]
mod tests;
