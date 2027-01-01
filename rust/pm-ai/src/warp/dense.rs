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

mod body_field;
mod body_protect;
mod brow;
mod cache;
mod contour;
mod cranial;
pub(super) mod cranial_mesh_common;
mod forehead;
mod crown_mesh;
mod crown_topology;
mod execute;
mod filters;
mod hair_volume_mesh;
mod identity;
mod jacobian;
mod organ;
mod semantic;
mod small_face;
mod surgery;
pub use surgery::prepare_face_surgery;
mod symmetry;

use super::body_shaping_program::BodySupportReport;
use crate::analyzer::PhotoAnalysis;
use crate::warp::LiquifyParams;
use anyhow::{ensure, Result};
use cache::{build_body_grid_cached, build_face_only_dense_cached};
#[cfg(test)]
use execute::build_face_only_dense;
pub(super) use body_field::{build_stage_lattice, BodyFieldContext, BodyStage};
pub use identity::register_analysis_warp_identity;
pub(crate) use identity::warp_analysis_identity;
pub(super) use organ::eval_mode_b_tables;
pub(super) use semantic::{EyeSymSemanticStats, SemanticWarpGuard};

const MAX_FIELD_EDGE: u32 = 768;

fn trace_prepare(started: &mut Option<std::time::Instant>, phase: &str) {
    if let Some(start) = started {
        eprintln!(
            "[pm-ai] warp_prepare_cpu phase={phase} ms={:.6}",
            start.elapsed().as_secs_f64() * 1000.0
        );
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
/// at full production quality (native HeadNarrow uses floor(source / 4)).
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

/// Role-aware dense warp builder: scales facial reshape controls per detected person role
/// (`Female = 1.0x`, `Male = 0.25x`, `Child = 0.0x`, `Elder = 0.15x`) and honors role group
/// filter tabs when `policy.is_active()`. Delegates directly to `build_dense_warp_with_report`
/// with zero overhead when inactive.
pub fn build_dense_warp_with_role_policy(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    policy: &crate::person_role::RoleBeautyPolicy,
    max_edge: u32,
) -> Result<DenseWarpBuild> {
    if !policy.is_active() || analysis.context.faces.is_empty() {
        return build_dense_warp_with_report(analysis, liquify, active_face, max_edge);
    }
    let roles = crate::person_role::roles_for_analysis(analysis);
    let active_i32 = active_face.map(|i| i as i32);
    let face_scales: Vec<(usize, f32)> = (0..analysis.context.faces.len())
        .filter_map(|fi| {
            let s = policy.face_scale(
                fi,
                active_i32,
                roles.get(fi).copied(),
                crate::person_role::RoleBeautyCategory::Reshape,
            );
            (s > 1e-4).then_some((fi, s))
        })
        .collect();

    // Fast path: every face is unselected/zero-scale (e.g., child-only photo with smart protection).
    if face_scales.is_empty() {
        let zero_face = liquify.scale_face_controls(0.0);
        return build_dense_warp_with_report(analysis, &zero_face, active_face, max_edge);
    }
    // Fast path: all detected faces share scale ~1.0 (e.g., female-only photo).
    if face_scales.len() == analysis.context.faces.len()
        && face_scales.iter().all(|&(_, s)| (s - 1.0).abs() < 1e-4)
    {
        return build_dense_warp_with_report(analysis, liquify, active_face, max_edge);
    }

    // Compose per-face scaled dense fields independently, then layer body grid if active.
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    let max_edge = if liquify.body_active() { MAX_FIELD_EDGE } else { max_edge };
    let (fw, fh) = face_field_dims(sw, sh, max_edge);
    let mut combined_xy = vec![0.0f32; fw as usize * fh as usize * 2];
    let mut any_face_disp = false;
    for (fi, scale) in &face_scales {
        let scaled = liquify.scale_face_controls(*scale);
        let (field, _) = execute::build_face_only_dense_with_bounds(analysis, &scaled, Some(*fi), max_edge);
        if field.is_identity() {
            continue;
        }
        any_face_disp = true;
        if field.width == fw && field.height == fh {
            for (dst, &src) in combined_xy.iter_mut().zip(&field.xy) {
                *dst += src;
            }
        } else {
            for y in 0..fh {
                let sy = (y as f32 + 0.5) * sh as f32 / fh as f32 - 0.5;
                for x in 0..fw {
                    let sx = (x as f32 + 0.5) * sw as f32 / fw as f32 - 0.5;
                    let (dx, dy) = field.sample_at_source(sx, sy);
                    let idx = (y as usize * fw as usize + x as usize) * 2;
                    combined_xy[idx] += dx;
                    combined_xy[idx + 1] += dy;
                }
            }
        }
    }
    let face_field = if any_face_disp {
        DenseWarpField {
            width: fw,
            height: fh,
            source_width: sw,
            source_height: sh,
            xy: combined_xy,
        }
    } else {
        DenseWarpField::identity(sw, sh)
    };
    let analysis_id = warp_analysis_identity(analysis);
    let body_grid = build_body_grid_cached(analysis, analysis_id, liquify, active_face, max_edge)?;
    if body_grid.is_identity {
        return Ok(DenseWarpBuild {
            field: face_field,
            body_support: body_grid.report.clone(),
        });
    }
    let (width, height) = (body_grid.width, body_grid.height);
    let mut xy = vec![0.0f32; width as usize * height as usize * 2];
    let body_sources = body_grid.sources.as_slice();
    let face_is_id = face_field.is_identity();
    for y in 0..height as usize {
        let py = (y as f32 + 0.5) * sh as f32 / height as f32 - 0.5;
        for x in 0..width as usize {
            let px = (x as f32 + 0.5) * sw as f32 / width as f32 - 0.5;
            let source = body_sources[y * width as usize + x];
            let (fx, fy) = if face_is_id {
                (0.0, 0.0)
            } else {
                face_field.sample_at_source(source[0], source[1])
            };
            let idx = (y * width as usize + x) * 2;
            xy[idx] = source[0] - px + fx;
            xy[idx + 1] = source[1] - py + fy;
        }
    }
    Ok(DenseWarpBuild {
        field: DenseWarpField {
            width,
            height,
            source_width: sw,
            source_height: sh,
            xy,
        },
        body_support: body_grid.report.clone(),
    })
}

/// One shared builder for render, export, retouch and live-grid consumers.
pub fn build_dense_warp_with_report(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Result<DenseWarpBuild> {
    let mut trace = std::env::var_os("PM_WARP_PREPARE_TRACE").map(|_| std::time::Instant::now());
    liquify.validate_reshape_sides()?;
    ensure!(
        liquify.as_sig_vec().iter().all(|v| v.is_finite()),
        "non-finite reshape parameter"
    );
    if let Some((plan, report)) = prepare_face_surgery(analysis, liquify, active_face)? {
        return surgery::replay(plan, report);
    }
    // Body uses one canonical sampling lattice across live/settled/export.
    let max_edge = if liquify.body_active() { MAX_FIELD_EDGE } else { max_edge };
    let analysis_id = warp_analysis_identity(analysis);
    let body_grid = build_body_grid_cached(analysis, analysis_id, liquify, active_face, max_edge)?;
    trace_prepare(&mut trace, "dense.body_prepare");
    if body_grid.is_identity {
        // Pure-face / identity-body drag: build directly into the owned return value without
        // cloning an extra cached `Vec<f32>` (`pm-sdk/src/masks/warp.rs` caches `DenseWarpBuild`).
        let (field, _) =
            execute::build_face_only_dense_with_bounds(analysis, liquify, active_face, max_edge);
        trace_prepare(&mut trace, "dense.face_total");
        return Ok(DenseWarpBuild {
            field,
            body_support: body_grid.report.clone(),
        });
    }
    let face_entry =
        build_face_only_dense_cached(analysis, analysis_id, liquify, active_face, max_edge);
    let (face, face_bounds) = (&face_entry.0, face_entry.1);
    trace_prepare(&mut trace, "dense.face_total");
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    let (width, height) = (body_grid.width, body_grid.height);
    let mut xy = vec![0.0f32; width as usize * height as usize * 2];
    let rows_per_chunk = 16usize;
    let face_is_id = (face.width <= 1 && face.height <= 1) || face_bounds[0] > face_bounds[2];
    let sw_max = sw.saturating_sub(1) as f32;
    let sh_max = sh.saturating_sub(1) as f32;
    let body_sources = body_grid.sources.as_slice();
    use rayon::prelude::*;
    xy.par_chunks_mut(rows_per_chunk * width as usize * 2)
        .enumerate()
        .try_for_each(|(chunk_index, chunk)| -> Result<()> {
            for (local_y, row) in chunk.chunks_mut(width as usize * 2).enumerate() {
                let y = chunk_index * rows_per_chunk + local_y;
                let py = (y as f32 + 0.5) * sh as f32 / height as f32 - 0.5;
                let src_row = &body_sources[y * width as usize..(y + 1) * width as usize];
                for (x, (delta, &source)) in row.chunks_exact_mut(2).zip(src_row).enumerate() {
                    let px = (x as f32 + 0.5) * sw as f32 / width as f32 - 0.5;
                    // Match `sample_at_source` edge clamping before comparing against non-zero support bounds.
                    let clamped_x = source[0].clamp(0.0, sw_max);
                    let clamped_y = source[1].clamp(0.0, sh_max);
                    let (fx, fy) = if face_is_id
                        || clamped_x < face_bounds[0]
                        || clamped_x > face_bounds[2]
                        || clamped_y < face_bounds[1]
                        || clamped_y > face_bounds[3]
                    {
                        (0.0, 0.0)
                    } else {
                        face.sample_at_source(source[0], source[1])
                    };
                    let value = [source[0] - px + fx, source[1] - py + fy];
                    ensure!(
                        value.iter().all(|v| v.is_finite()),
                        "non-finite composed dense backmap"
                    );
                    delta.copy_from_slice(&value);
                }
            }
            Ok(())
        })?;
    trace_prepare(&mut trace, "dense.body_compose");
    Ok(DenseWarpBuild {
        field: DenseWarpField { width, height, source_width: sw, source_height: sh, xy },
        body_support: body_grid.report.clone(),
    })
}

/// Face field lattice preserving the source aspect ratio, capped by `max_edge`.
fn face_field_dims(sw: u32, sh: u32, max_edge: u32) -> (u32, u32) {
    let cap = max_edge.clamp(64, MAX_FIELD_EDGE);
    let max_src = sw.max(sh);
    if max_src <= cap {
        return (sw.max(2), sh.max(2));
    }
    let scale = cap as f32 / max_src as f32;
    (
        ((sw as f32 * scale).round() as u32).max(2),
        ((sh as f32 * scale).round() as u32).max(2),
    )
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
    let _ = SemanticWarpGuard::from_analysis_cached(
        analysis,
        field_w as usize,
        field_h as usize,
        active_face,
    );
}

#[cfg(test)]
mod prepare_reference;
#[cfg(test)]
mod prepare_tests;
#[cfg(test)]
mod tests;
