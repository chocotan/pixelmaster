mod body_furu;
mod body_skin;
pub(crate) mod face_double_chin;
pub(crate) mod face_eyes;
pub(crate) mod face_skin_guard;
mod face_undereye;
mod face_wrinkles;
mod hair;

use pm_render_contract::semantics::LocalToneSemantic;
use rayon::prelude::*;

use crate::retouch::dsp::blur::{box_blur_gray_2d, morph_extrema_2d};
use crate::retouch::dsp::smoothstep;
use crate::retouch::features::{Context, Roi};
use crate::retouch::registry::StageId;

/// Immutable context supplied to a domain-specific [`DeltaRefiner`].
pub(crate) struct RefineCtx<'a> {
    pub stage: StageId,
    pub context: &'a Context,
    pub roi: Roi,
    pub rect: [u32; 4],
    pub edge: usize,
    pub input_px: &'a [f32],
    pub mask_px: &'a [f32],
}

/// Strategy interface for domain-specific post-inference delta refinement in ROI space.
pub(crate) trait DeltaRefiner: Sync {
    /// Refine `delta_512` in-place; optionally return an auxiliary per-pixel ROI mask
    /// (e.g. pretarsal `wocan` protection for under-eye stages, or mandible shadow for `Sxb`).
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>>;
}

struct NoopRefiner;

impl DeltaRefiner for NoopRefiner {
    fn refine(&self, _ctx: &RefineCtx<'_>, _delta_512: &mut [f32]) -> Option<Vec<f32>> {
        None
    }
}

/// Eroded solid hair-core guard for person-surface stray-hair removal (`StageId::HairStrand`).
///
/// Morphological erosion of `LocalToneSemantic::Hair` (radius `edge / 128`, clamped to `2..=4`)
/// eliminates isolated 1-7px stray strands crossing skin or clothing (keeping them at 100%
/// strength) while preserving solid bangs and main hair volume (`>= 9px` thick) so solid hair
/// cores never blur or lose strand crispness.
struct HairStrandRefiner;

impl DeltaRefiner for HairStrandRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        if edge < 32 || !delta_512.iter().any(|&v| v.abs() > 1e-4) {
            return None;
        }
        let [l, t, r, b] = ctx.rect;
        let rw = r.saturating_sub(l) as f64;
        let rh = b.saturating_sub(t) as f64;
        if rw <= 0.0 || rh <= 0.0 {
            return None;
        }
        let ox = (l + ctx.context.origin[0]) as f64;
        let oy = (t + ctx.context.origin[1]) as f64;
        let edge_f = edge as f64;
        let slot = ctx.roi.slot;
        let hair_sem = LocalToneSemantic::Hair.as_usize();

        let mut hair = vec![0.0f32; edge * edge];
        hair.par_chunks_exact_mut(edge)
            .enumerate()
            .for_each(|(y, row)| {
                let py = oy + (y as f64 + 0.5) * rh / edge_f - 0.5;
                for (x, dst) in row.iter_mut().enumerate() {
                    let px = ox + (x as f64 + 0.5) * rw / edge_f - 0.5;
                    *dst = ctx.context.mask(px, py, slot, hair_sem);
                }
            });

        let erode_r = (edge / 128).clamp(2, 4);
        let core_eroded = morph_extrema_2d(&hair, edge, erode_r, false);
        let core_soft = box_blur_gray_2d(&core_eroded, edge, 2);

        for (i, &c) in core_soft.iter().enumerate() {
            let keep = 1.0 - smoothstep(0.25, 0.75, c);
            if keep < 0.999 {
                let p = i * 3;
                delta_512[p] *= keep;
                delta_512[p + 1] *= keep;
                delta_512[p + 2] *= keep;
            }
        }
        None
    }
}

static NOOP: NoopRefiner = NoopRefiner;
static HAIR_STRAND: HairStrandRefiner = HairStrandRefiner;
static BODY_FURU: body_furu::FuruRefiner = body_furu::FuruRefiner;
static BODY_NG: body_skin::BodyNeutralGrayRefiner = body_skin::BodyNeutralGrayRefiner;
static FACE_NASOLABIAL: face_wrinkles::NasolabialZoneRefiner = face_wrinkles::NasolabialZoneRefiner;
static FACE_BEARD: face_wrinkles::BeardBelowNoseRefiner = face_wrinkles::BeardBelowNoseRefiner;
static FACE_PERIORBITAL: face_wrinkles::PeriorbitalZoneRefiner = face_wrinkles::PeriorbitalZoneRefiner;
static FACE_FOREHEAD: face_wrinkles::ForeheadBeltRefiner = face_wrinkles::ForeheadBeltRefiner;
static FACE_GLABELLA: face_wrinkles::GlabellaBeltRefiner = face_wrinkles::GlabellaBeltRefiner;
static FACE_MARIONETTE: face_wrinkles::MarionetteZoneRefiner = face_wrinkles::MarionetteZoneRefiner;
static FACE_NOSE_BRIDGE: face_wrinkles::NoseBridgeZoneRefiner = face_wrinkles::NoseBridgeZoneRefiner;
static FACE_CHEEK: face_wrinkles::CheekZoneRefiner = face_wrinkles::CheekZoneRefiner;
static FACE_PERIORAL: face_wrinkles::PerioralZoneRefiner = face_wrinkles::PerioralZoneRefiner;
static FACE_LIP: face_wrinkles::LipWrinkleRefiner = face_wrinkles::LipWrinkleRefiner;
static FACE_EYELID_TAPE: face_wrinkles::EyelidTapeSideRefiner = face_wrinkles::EyelidTapeSideRefiner;
static FACE_DOUBLE_CHIN: face_double_chin::DoubleChinRefiner = face_double_chin::DoubleChinRefiner;
static FACE_SKIN_PAINT_GUARD: face_skin_guard::FaceSkinPaintGuardRefiner =
    face_skin_guard::FaceSkinPaintGuardRefiner;
static DEOIL_SPECULAR_GUARD: face_skin_guard::DeoilSpecularGuardRefiner =
    face_skin_guard::DeoilSpecularGuardRefiner;
static FACE_UNDER_EYE: face_undereye::UnderEyeRefiner = face_undereye::UnderEyeRefiner;
static FACE_GLASSES_GLARE: face_eyes::GlassesGlareRefiner = face_eyes::GlassesGlareRefiner;
static FACE_EYELID_CREASE: face_eyes::EyelidCreaseRefiner = face_eyes::EyelidCreaseRefiner;
static HAIR_GRAY: hair::HairGrayRefiner = hair::HairGrayRefiner;

/// Compile-time static strategy lookup for each [`StageId`] (zero heap allocation).
pub(crate) fn refiner_for(stage: StageId) -> &'static dyn DeltaRefiner {
    match stage {
        StageId::FaceSkinUnify | StageId::Plump => &FACE_SKIN_PAINT_GUARD,
        StageId::FaceDeoil => &DEOIL_SPECULAR_GUARD,
        StageId::ArmpitFold => &BODY_FURU,
        StageId::HairGray => &HAIR_GRAY,
        StageId::HairStrand => &HAIR_STRAND,
        StageId::BodyNeutralGray => &BODY_NG,
        StageId::NasolabialFolds => &FACE_NASOLABIAL,
        StageId::BeardShadow | StageId::BeardStubble => &FACE_BEARD,
        StageId::CrowFeet => &FACE_PERIORBITAL,
        StageId::ForeheadWrinkles => &FACE_FOREHEAD,
        StageId::FrownWrinkles => &FACE_GLABELLA,
        StageId::MarionetteLines => &FACE_MARIONETTE,
        StageId::NasalWrinkles => &FACE_NOSE_BRIDGE,
        StageId::CheekWrinkles => &FACE_CHEEK,
        StageId::PerioralWrinkles => &FACE_PERIORAL,
        StageId::LipWrinkles => &FACE_LIP,
        StageId::DoubleChin => &FACE_DOUBLE_CHIN,
        StageId::EyelidTape => &FACE_EYELID_TAPE,
        StageId::EyeDarkCircles | StageId::EyeBag | StageId::EyeAegyosalRemove => &FACE_UNDER_EYE,
        StageId::GlassesGlare => &FACE_GLASSES_GLARE,
        StageId::EyelidEnhance => &FACE_EYELID_CREASE,
        _ => &NOOP,
    }
}

/// Apply calibrated stage gain followed by the stage's domain [`DeltaRefiner`].
pub(crate) fn refine_stage_delta(
    stage: StageId,
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    input_px: &[f32],
    mask_px: &[f32],
    delta_512: &mut [f32],
) -> Option<Vec<f32>> {
    let gain = stage.gain();
    if (gain - 1.0).abs() > 1e-4 {
        for (d, &s) in delta_512.iter_mut().zip(input_px.iter()) {
            let scaled = *d * gain;
            *d = (s + scaled).clamp(0.0, 1.0) - s;
        }
    }
    let ctx = RefineCtx {
        stage,
        context,
        roi,
        rect,
        edge,
        input_px,
        mask_px,
    };
    refiner_for(stage).refine(&ctx, delta_512)
}
