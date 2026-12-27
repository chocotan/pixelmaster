//! Per-person role beauty routing strategy for `pm-sdk::retouch`.
//!
//! Maps every registered [`StageId`] to its semantic [`RoleBeautyCategory`] and evaluates
//! per-face multiplicative scaling (`0.0..=1.0`) combining:
//! - Automatic `person_role.onnx` classification (`Female / Male / Child / Elder`)
//! - Optional manual per-face overrides (`AdjustParams::face_role_overrides`)
//! - Active role group filter tab (`AdjustParams::active_role_filter`: All / Female / Male / Child / Elder)
//! - Global smart role protection switch (`AdjustParams::role_beauty_enabled`)

use pm_ai::person_role::{PersonRolePrediction, RoleBeautyCategory, RoleBeautyPolicy};
use pm_engine::AdjustParams;

use super::registry::StageId;

/// Build a [`RoleBeautyPolicy`] from the current photo's [`AdjustParams`].
#[inline]
pub(crate) fn policy_from_params(p: &AdjustParams) -> RoleBeautyPolicy {
    RoleBeautyPolicy::new(
        p.role_beauty_enabled > 0.5,
        p.active_role_filter,
        p.face_role_overrides,
    )
}

/// Fast deterministic 64-bit digest of the role-routing settings for render/retouch cache keys.
#[inline]
pub(crate) fn role_policy_key(p: &AdjustParams) -> u64 {
    let enabled = u64::from(p.role_beauty_enabled > 0.5);
    let filter = u64::from(p.active_role_filter);
    if enabled == 0 && filter == 0 {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |b: u64| {
        h ^= b;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(enabled);
    mix(filter);
    for &ov in &p.face_role_overrides {
        mix(u64::from(ov));
    }
    h
}

/// Declarative mapping from every retouch [`StageId`] to its [`RoleBeautyCategory`].
#[inline]
pub(crate) const fn stage_category(stage_id: StageId) -> RoleBeautyCategory {
    match stage_id {
        StageId::FaceTexturedSmooth
        | StageId::FaceNeutralGrayFlat
        | StageId::FaceNeutralGrayStereo
        | StageId::FaceSkinUnify
        | StageId::BodyNeutralGray
        | StageId::BodySkinUnify
        | StageId::HandNeutral => RoleBeautyCategory::SkinSmooth,

        StageId::FaceBlemish
        | StageId::FaceMole
        | StageId::BodyBlemish
        | StageId::BodyBlemishDeep
        | StageId::StretchMarks
        | StageId::HandVeins
        | StageId::FootVeins
        | StageId::TattooRemove => RoleBeautyCategory::Blemish,

        StageId::NasolabialFolds
        | StageId::ForeheadWrinkles
        | StageId::CrowFeet
        | StageId::LipWrinkles
        | StageId::MarionetteLines
        | StageId::FrownWrinkles
        | StageId::NeckWrinkles
        | StageId::DoubleChin
        | StageId::DoubleChinShadow
        | StageId::NasalWrinkles
        | StageId::CheekWrinkles
        | StageId::PerioralWrinkles => RoleBeautyCategory::Wrinkles,

        StageId::EyeRedness
        | StageId::EyeDarkCircles
        | StageId::EyeBag
        | StageId::EyeAegyosalRemove
        | StageId::EyeWhiten
        | StageId::EyelidTape => RoleBeautyCategory::EyeCare,

        StageId::FaceDeoil => RoleBeautyCategory::Deoil,

        StageId::JawlineEnhance
        | StageId::ArmpitFold
        | StageId::ClavicleEnhance => RoleBeautyCategory::Reshape,

        StageId::FaceFeatureLighting
        | StageId::FaceContourLighting
        | StageId::Plump
        | StageId::EyelidEnhance
        | StageId::MakeupRemoval => RoleBeautyCategory::Makeup,

        StageId::BeardShadow
        | StageId::BeardStubble
        | StageId::TeethBlemish
        | StageId::TeethEdge
        | StageId::TeethRepair
        | StageId::HairFlyaway
        | StageId::HairSmooth
        | StageId::HairGloss
        | StageId::HairGray
        | StageId::HairPart
        | StageId::HairStrand
        | StageId::HairColPos
        | StageId::HairColNeg
        | StageId::ClothesWrinkle
        | StageId::GlassesGlare => RoleBeautyCategory::HairAndClothes,
    }
}

/// Evaluate per-face strength multiplier (`0.0..=1.0`) for `(face_id, stage_id)`.
#[inline]
pub(crate) fn face_stage_scale(
    policy: &RoleBeautyPolicy,
    face_roles: &[PersonRolePrediction],
    active_face: Option<i32>,
    face_id: i32,
    stage_id: StageId,
) -> f32 {
    if !policy.is_active() {
        return if active_face.is_some_and(|sel| sel != face_id) {
            0.0
        } else {
            1.0
        };
    }
    let Ok(idx) = usize::try_from(face_id) else {
        // Non-face body/garment slot without an associated face id
        return if active_face.is_some() || !matches!(policy.filter, pm_ai::person_role::RoleTargetFilter::All) {
            0.0
        } else {
            1.0
        };
    };
    let predicted = face_roles.get(idx).copied();
    policy.face_scale(idx, active_face, predicted, stage_category(stage_id))
}

/// Whether `face_id` is selected under `(active_face, policy.filter)`.
#[inline]
pub(crate) fn face_selected(
    policy: &RoleBeautyPolicy,
    face_roles: &[PersonRolePrediction],
    active_face: Option<i32>,
    face_id: i32,
) -> bool {
    if active_face.is_some_and(|sel| sel != face_id) {
        return false;
    }
    if matches!(policy.filter, pm_ai::person_role::RoleTargetFilter::All) {
        return true;
    }
    let Ok(idx) = usize::try_from(face_id) else {
        return false;
    };
    let predicted = face_roles.get(idx).copied();
    policy.face_selected(idx, active_face, predicted)
}
