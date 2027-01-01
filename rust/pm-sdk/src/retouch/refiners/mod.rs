mod body_furu;
mod body_skin;
pub(crate) mod face_double_chin;
pub(crate) mod face_eyes;
pub(crate) mod face_skin_guard;
mod face_undereye;
mod face_wrinkles;
mod hair;

use crate::retouch::features::{Context, Roi, Wrinkle323Zone};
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

/// Both flyaway controls share a region split and apply protection once.
struct HairStrandRefiner;

impl DeltaRefiner for HairStrandRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let [l, t, r, b] = ctx.rect;
        if ctx.edge > 0 && r > l && b > t {
            ctx.context
                .split_flyaway_delta(ctx.roi, ctx.rect, ctx.edge, ctx.input_px, delta_512);
        }
        None
    }
}

impl RefineCtx<'_> {
    /// Only generic RGB endpoints enter this dispatch. Dedicated models have
    /// their own postprocessing and must never apply these guards twice.
    fn refine(&self, delta: &mut [f32]) -> Option<Vec<f32>> {
        use StageId as S;
        match self.stage {
            S::FaceSkinUnify | S::Plump => {
                face_skin_guard::FaceSkinPaintGuardRefiner.refine(self, delta)
            }
            S::FaceDeoil => face_skin_guard::DeoilSpecularGuardRefiner.refine(self, delta),
            S::ArmpitFold => body_furu::FuruRefiner.refine(self, delta),
            S::HairGray => hair::HairGrayRefiner.refine(self, delta),
            S::HairFlyaway | S::HairStrand => HairStrandRefiner.refine(self, delta),
            S::BodyNeutralGray => body_skin::BodyNeutralGrayRefiner.refine(self, delta),
            S::BeardShadow | S::BeardStubble => {
                face_wrinkles::BeardBelowNoseRefiner.refine(self, delta)
            }
            S::LipWrinkles => face_wrinkles::LipWrinkleRefiner.refine(self, delta),
            S::DoubleChin => face_double_chin::DoubleChinRefiner.refine(self, delta),
            S::EyelidTape => face_wrinkles::EyelidTapeSideRefiner.refine(self, delta),
            S::EyeDarkCircles | S::EyeBag | S::EyeAegyosalRemove => {
                face_undereye::UnderEyeRefiner.refine(self, delta)
            }
            S::GlassesGlare => face_eyes::GlassesGlareRefiner.refine(self, delta),
            S::EyelidEnhance => face_eyes::EyelidCreaseRefiner.refine(self, delta),
            // Share the zone-to-stage mapping with the dedicated producer.
            // Other stages retain just the calibrated gain.
            id => face_wrinkles::WrinkleRefiner(Wrinkle323Zone::from_stage_id(id)?)
                .refine(self, delta),
        }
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
    ctx.refine(delta_512)
}
