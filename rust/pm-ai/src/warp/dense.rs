//! Dense backward mapping for preview, export and retouch mask projection.
//! The field stores offsets in full-source pixels (`src = dst + warp`).
//! Interactive grids derive relative coordinates from the base and live maps.
//!
//! The face solver evaluates each layer at the previous layer's mapped
//! coordinates. Body composition then samples the face field at the body
//! program's inverse pixel center, preserving the half-pixel convention.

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
pub use surgery::{prepare_face_surgery, replay_face_surgery};
mod symmetry;

use super::body_shaping_program::BodySupportReport;
use crate::analyzer::PhotoAnalysis;
use crate::geometry::smoothstep;
use crate::warp::LiquifyParams;
use anyhow::{ensure, Result};
use cache::{build_body_grid_cached, build_face_only_dense_cached, BodyBackmap};
pub use cache::body_subject_regions;
#[cfg(test)]
use execute::build_face_only_dense;
pub(super) use body_field::{build_stage_lattice, BodyFieldContext, BodyStage};
pub use identity::register_analysis_warp_identity;
pub(crate) use identity::warp_analysis_identity;
pub(super) use organ::eval_mode_b_tables;
pub(super) use semantic::{EyeSymSemanticStats, SemanticWarpGuard};
pub(super) use execute::{FaceProtection, LiftLimits};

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
    WarpSelection::resolve(analysis, active_face, policy).build(liquify, max_edge)
}

/// Resolve sidecar predictions once for cache identity and execution. The
/// prediction store may be populated later, independently of the photo ID.
pub struct WarpSelection<'a> {
    analysis: &'a PhotoAnalysis,
    active: Option<usize>,
    scales: Option<Vec<(usize, f32)>>,
}

impl<'a> WarpSelection<'a> {
    pub fn resolve(
        analysis: &'a PhotoAnalysis,
        active: Option<usize>,
        policy: &crate::person_role::RoleBeautyPolicy,
    ) -> Self {
        Self { analysis, active, scales: selected_face_scales(analysis, active, policy) }
    }

    pub fn role_scales(&self) -> Option<&[(usize, f32)]> {
        self.scales.as_deref()
    }

    pub fn prepare_face_surgery(
        &self,
        params: &LiquifyParams,
    ) -> Result<Option<(pm_render_contract::geometry::FaceSurgeryPlan, BodySupportReport)>> {
        surgery::prepare_selected(self.analysis, params, self.active, self.role_scales())
    }

    pub fn build(&self, params: &LiquifyParams, max_edge: u32) -> Result<DenseWarpBuild> {
        build_selected_warp(self.analysis, params, self.active, self.role_scales(), max_edge)
    }
}

/// Eligibility for writing a mesh or claiming a moving jaw ribbon. Faces
/// outside this set can still contribute occlusion and overlap evidence.
fn face_participates(
    index: usize,
    selected: Option<usize>,
    scales: Option<&[(usize, f32)]>,
) -> bool {
    selected.is_none_or(|id| id == index)
        && scales.is_none_or(|entries| {
            entries
                .iter()
                .any(|&(id, scale)| id == index && scale.is_finite() && scale > 1e-4)
        })
}

/// None preserves the unfiltered pipeline. An empty selection explicitly
/// excludes every face, without suppressing independent body edits.
fn selected_face_scales(
    analysis: &PhotoAnalysis,
    active_face: Option<usize>,
    policy: &crate::person_role::RoleBeautyPolicy,
) -> Option<Vec<(usize, f32)>> {
    if !policy.is_active() || analysis.context.faces.is_empty() {
        return None;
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

    if face_scales.len() == analysis.context.faces.len()
        && face_scales.iter().all(|&(_, s)| (s - 1.0).abs() < 1e-4)
    {
        return None;
    }
    Some(face_scales)
}

fn build_selected_warp(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    scales: Option<&[(usize, f32)]>,
    max_edge: u32,
) -> Result<DenseWarpBuild> {
    let Some(face_scales) = scales else {
        return build_dense_warp_with_report(analysis, liquify, active_face, max_edge);
    };
    if liquify.face_small != 0.0 {
        if let Some((plan, report)) = surgery::prepare_selected(analysis, liquify, active_face, scales)? {
            return replay_face_surgery(&plan, report);
        }
    }

    // Reuse each person's field while a body slider moves. For a face-only
    // adjustment the caller already caches the final output, so keep it owned.
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    let max_edge = if liquify.body_active() { MAX_FIELD_EDGE } else { max_edge };
    let analysis_id = warp_analysis_identity(analysis);
    let body_grid = build_body_grid_cached(analysis, analysis_id, liquify, active_face, max_edge)?;
    let mut combined: Option<DenseWarpField> = None;
    for &(fi, scale) in face_scales {
        let scaled = liquify.scale_face_controls(scale);
        let cached;
        let owned;
        let field = if body_grid.backmap.is_some() {
            cached = build_face_only_dense_cached(analysis, analysis_id, &scaled, Some(fi), max_edge);
            &cached.0
        } else {
            owned = execute::build_face_only_dense_with_bounds(analysis, &scaled, Some(fi), max_edge);
            &owned.0
        };
        if field.is_identity() {
            continue;
        }
        // All non-identity face layers come from the same lattice. Accumulating
        // in selection order retains both the f32 sum and positive-zero seed.
        let sum = combined.get_or_insert_with(|| DenseWarpField {
            width: field.width,
            height: field.height,
            source_width: sw,
            source_height: sh,
            xy: vec![0.0; field.xy.len()],
        });
        ensure!(
            (sum.width, sum.height) == (field.width, field.height),
            "inconsistent face warp lattice"
        );
        for (dst, &src) in sum.xy.iter_mut().zip(&field.xy) {
            *dst += src;
        }
    }
    let mut face_field = combined.unwrap_or_else(|| DenseWarpField::identity(sw, sh));
    if !face_field.is_identity() && face_scales.len() < analysis.context.faces.len() {
        surgery::protect_excluded_faces(analysis, active_face, face_scales, &mut face_field);
    }
    let field = if let Some(body) = &body_grid.backmap {
        // Per-role fields may overlap or cancel. Use the existing identity
        // tolerance after summing and sample the entire non-identity result.
        let bounds = (!face_field.is_identity()).then_some([0.0, 0.0, sw as f32, sh as f32]);
        body.compose(&face_field, bounds)?
    } else {
        face_field
    };
    Ok(DenseWarpBuild {
        field,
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
        return replay_face_surgery(&plan, report);
    }
    // Body uses one canonical sampling lattice across live/settled/export.
    let max_edge = if liquify.body_active() { MAX_FIELD_EDGE } else { max_edge };
    let analysis_id = warp_analysis_identity(analysis);
    let body_grid = build_body_grid_cached(analysis, analysis_id, liquify, active_face, max_edge)?;
    trace_prepare(&mut trace, "dense.body_prepare");
    let Some(body) = &body_grid.backmap else {
        // Pure-face / identity-body drag: build directly into the owned return value without
        // cloning an extra cached `Vec<f32>` (`pm-sdk/src/masks/warp.rs` caches `DenseWarpBuild`).
        let (field, _) =
            execute::build_face_only_dense_with_bounds(analysis, liquify, active_face, max_edge);
        trace_prepare(&mut trace, "dense.face_total");
        return Ok(DenseWarpBuild {
            field,
            body_support: body_grid.report.clone(),
        });
    };
    let face_entry =
        build_face_only_dense_cached(analysis, analysis_id, liquify, active_face, max_edge);
    let (face, bounds) = (&face_entry.0, face_entry.1);
    trace_prepare(&mut trace, "dense.face_total");
    let support = ((face.width > 1 || face.height > 1) && bounds[0] <= bounds[2]).then_some(bounds);
    let field = body.compose(face, support)?;
    trace_prepare(&mut trace, "dense.body_compose");
    Ok(DenseWarpBuild {
        field,
        body_support: body_grid.report.clone(),
    })
}

impl BodyBackmap {
    /// Sample the face displacement at the body program's *inverse* coordinate.
    /// The face support test clamps to the source edge, never the body lookup itself.
    fn compose(&self, face: &DenseWarpField, support: Option<[f32; 4]>) -> Result<DenseWarpField> {
        use rayon::prelude::*;
        let (sw, sh) = (face.source_width, face.source_height);
        let (w, h) = (self.x_centers.len(), self.y_centers.len());
        let mut xy = vec![0.0f32; w * h * 2];
        let sw_max = sw.saturating_sub(1) as f32;
        let sh_max = sh.saturating_sub(1) as f32;
        xy.par_chunks_exact_mut(w * 2)
            .zip(self.sources.par_chunks_exact(w))
            .zip(&self.y_centers)
            .with_min_len(16)
            .try_for_each(|((row, sources), &py)| -> Result<()> {
                for ((delta, &[sx, sy]), &px) in row.chunks_exact_mut(2).zip(sources).zip(&self.x_centers) {
                    let (fx, fy) = match support {
                        Some([x0, y0, x1, y1]) if (x0..=x1).contains(&sx.clamp(0.0, sw_max))
                            && (y0..=y1).contains(&sy.clamp(0.0, sh_max)) => face.sample_at_source(sx, sy),
                        _ => (0.0, 0.0),
                    };
                    let value = [sx - px + fx, sy - py + fy];
                    ensure!(
                        value.iter().all(|v| v.is_finite()),
                        "non-finite composed dense backmap"
                    );
                    delta.copy_from_slice(&value);
                }
                Ok(())
            })?;
        Ok(DenseWarpField {
            width: w as u32,
            height: h as u32,
            source_width: sw,
            source_height: sh,
            xy,
        })
    }
}

/// Map lattice indices to source pixel centers. Keep the multiply before
/// division to match the face solver and avoid subpixel drift at odd sizes.
#[inline]
fn source_pixel_center(index: usize, source_len: u32, field_len: u32) -> f32 {
    (index as f32 + 0.5) * source_len as f32 / field_len as f32 - 0.5
}

/// Common face and body lattice preserving the source aspect ratio, capped by `max_edge`.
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
