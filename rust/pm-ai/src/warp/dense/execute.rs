//! Face-only composition, shared by the ordinary and staged warp paths.
//! Accumulate in source pixels and project to the field for semantic lookups.
use super::brow::BrowField;
use super::contour::{CanonicalContourField, SlimRoute};
use super::cranial::CranialArchField;
use super::crown_mesh::CrownMeshField;
use super::forehead::ForeheadField;
use super::hair_volume_mesh::HairVolumeMeshField;
use super::small_face::SmallFaceField;
use super::symmetry::TpsSymmetryField;
use super::{face_field_dims, trace_prepare, DenseWarpField, SemanticWarpGuard};
use crate::analyzer::PhotoAnalysis;
use crate::warp::face::mouth::MouthField;
use crate::warp::face::nose::NoseField;
use crate::warp::face::smile::SmileField;
use crate::warp::uv_mesh::{face_slim_strengths, UvMeshField};
use crate::warp::{face, AnalyticWarp, FaceFrame, LiquifyParams};
use crate::Face;

mod bounds;
mod chin_width;
mod compose;
mod constraints;
mod fluency;
mod lift_limits;
mod lift_solver;
mod ordered;
mod prepare;
use chin_width::ChinWidth;
use constraints::FacePins;
use fluency::Fluency;
pub(in crate::warp) use lift_limits::LiftLimits;
pub(super) use ordered::forward_for_surgery;

const EMPTY_BOUNDS: [f32; 4] = [1.0, 1.0, 0.0, 0.0];

/// One immutable view shared by UV rasterization and the final grid solver.
/// An absent limit means no protected edge was found or no lift was requested.
#[derive(Clone, Copy)]
pub(in crate::warp) struct FaceProtection<'a> {
    pub(in crate::warp) semantic: &'a SemanticWarpGuard,
    pub(in crate::warp) lift: Option<&'a LiftLimits>,
}

impl<'a> FaceProtection<'a> {
    fn prepare(
        guard: Option<&'a SemanticWarpGuard>,
        analysis: &PhotoAnalysis,
        active_face: Option<usize>,
        params: &LiquifyParams,
    ) -> Option<Self> {
        let lifting = face_slim_strengths(params) != (0.0, 0.0);
        let Some(semantic) = guard else {
            if lifting && std::env::var_os("PM_WARP_PREPARE_TRACE").is_some() {
                eprintln!("[pm-ai] face_lift protection=unavailable route=landmarks");
            }
            return None;
        };
        let lift = if lifting {
            LiftLimits::for_guard(semantic, analysis, active_face)
        } else {
            None
        };
        Some(Self { semantic, lift })
    }
}

#[derive(Clone, Copy)]
struct FaceGrid {
    source: [u32; 2],
    size: [usize; 2],
    scale: [f32; 2],
}

impl FaceGrid {
    fn new(sw: u32, sh: u32, max_edge: u32) -> Self {
        let (field_w, field_h) = face_field_dims(sw, sh, max_edge);
        let [fw, fh] = [field_w as usize, field_h as usize];
        Self {
            source: [sw, sh],
            size: [fw, fh],
            scale: [fw as f32 / sw as f32, fh as f32 / sh as f32],
        }
    }

    fn source_px(self) -> [f32; 2] {
        self.source.map(|v| v as f32)
    }
}

struct PreparedFace {
    small_face: Option<SmallFaceField>,
    cranial: Option<CranialArchField>,
    hair_volume: Option<HairVolumeMeshField>,
    crown: Option<CrownMeshField>,
    uv_mesh: Option<UvMeshField>,
    contour: Option<CanonicalContourField>,
    chin_width: Option<ChinWidth>,
    forehead: Option<ForeheadField>,
    prefix: ordered::FacePrefix,
    organs: OrganFields,
}

struct OrganFields {
    negative_m: Option<ordered::LocalWarp>,
    eye_refine: Option<face::EyeField>,
    liquid_warp: AnalyticWarp,
    brow_mesh: Option<BrowField>,
    mouth_mesh: Option<MouthField>,
    nose_mesh: Option<NoseField>,
    eye_mesh: Option<face::EyeField>,
    organ_warp: AnalyticWarp,
    organ_bounds: [f32; 4],
}

// Existing Face algorithm and its border/cap/Jacobian policy remain face-only.
#[cfg(test)]
pub(super) fn build_face_only_dense(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> DenseWarpField {
    build_face_only_dense_with_bounds(analysis, liquify, active_face, max_edge).0
}

pub(super) fn build_face_only_dense_with_bounds(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> (DenseWarpField, [f32; 4]) {
    let sw = analysis.source_width;
    let sh = analysis.source_height;
    if sw == 0 || sh == 0 || !(liquify.contour_active() || liquify.organ_active()) {
        return (DenseWarpField::identity(sw, sh), EMPTY_BOUNDS);
    }

    let grid = FaceGrid::new(sw, sh, max_edge);
    let [fw, fh] = grid.size;
    let mut trace = std::env::var_os("PM_WARP_PREPARE_TRACE").map(|_| std::time::Instant::now());
    let guard = SemanticWarpGuard::for_liquify(analysis, fw, fh, active_face, liquify);
    let guard = guard.as_deref();
    let protection = FaceProtection::prepare(guard, analysis, active_face, liquify);
    let lift = protection.and_then(|view| view.lift).map(|limits| {
        lift_solver::LiftSolver::prepare(analysis, liquify, active_face, limits, max_edge)
    });
    trace_prepare(&mut trace, "face.semantic_guard");

    let fluency = Fluency::new(
        analysis,
        active_face,
        liquify.face_fluency,
        guard,
        grid.scale,
    );
    let faces = prepare::faces(analysis, active_face, liquify, grid, protection, &fluency);
    trace_prepare(&mut trace, "face.fields");

    let Some(bbox) = bounds::active_grid(grid, &faces, &fluency) else {
        return (DenseWarpField::identity(sw, sh), EMPTY_BOUNDS);
    };
    let pins = FacePins::select(liquify, &faces, grid, guard);
    let mut xy = compose::rasterize(
        grid,
        bbox,
        &faces,
        &pins,
        guard,
        fluency.active().then_some(&fluency),
    );
    trace_prepare(&mut trace, "face.compose");

    pins.relax(&mut xy, grid, bbox, lift.as_ref());
    trace_prepare(&mut trace, "face.jacobian");
    let active_src_bounds = bounds::source_support(grid, &xy);
    (
        DenseWarpField {
            width: fw as u32,
            height: fh as u32,
            source_width: sw,
            source_height: sh,
            xy,
        },
        active_src_bounds,
    )
}
