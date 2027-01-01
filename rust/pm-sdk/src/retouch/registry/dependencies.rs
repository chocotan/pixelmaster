//! Ordered pixel dependencies. Registration order is independent of execution order.
use super::{DomainMask, RetouchPreset, StageId, StageSpec, COUNT, STAGE_SPECS};
use StageId as S;

impl StageSpec {
    /// The shadow adapter reads the jawline slider in addition to its pixels.
    /// Keep that dependency explicit even if either stage's domains change.
    pub(in crate::retouch) const fn strength_input(&self) -> Option<StageId> {
        match self.id {
            S::DoubleChinShadow => Some(S::JawlineEnhance),
            _ => None,
        }
    }

    /// The caller already restricts candidates to earlier execution ranks.
    pub fn depends_on(&self, earlier: StageId) -> bool {
        self.strength_input() == Some(earlier)
            || (earlier.domains().intersects(self.domains)
                && !is_decoupled_same_domain_pair(earlier.index(), self.id.index()))
    }

    pub fn earlier_dependencies(self) -> impl Iterator<Item = StageId> {
        EXEC_ORDER_IDS
            .into_iter()
            .take(stage_exec_pos(self.id.index()))
            .filter(move |&id| self.depends_on(id))
    }
}

/// Ascending reference order keys for registered stages only. Shared keys retain SDK
/// tie-breaks; execution rank is independent of the persisted StageId discriminants.
pub(crate) const EXEC_ORDER_IDS: [StageId; COUNT] = [
    // Full picture: clothes 20001100, RepairBreast 20002000, double chin 20003000
    // with jaw child, then hair 20003500..20005100.
    S::ClothesWrinkle,
    S::ArmpitFold,
    S::DoubleChin,
    S::JawlineEnhance,
    S::DoubleChinShadow,
    S::HairColPos,
    S::HairColNeg,
    S::HairGray,
    S::HairFlyaway,
    S::HairStrand,
    S::HairSmooth,
    S::HairGloss,
    // BodyFace: unify once, seam, neck, stretch, acne direct, tattoo (32104300).
    S::FaceSkinUnify,
    S::BodySkinUnify,
    S::HairPart,
    S::NeckWrinkles,
    S::StretchMarks,
    S::FaceBlemish,
    S::FaceMole,
    S::TattooRemove,
    // Body: hand 32110900/32111000 precedes body blemish 32112000,
    // then body gray 32113200 and foot 32113300.
    S::HandVeins,
    S::HandNeutral,
    S::BodyBlemish,
    S::BodyBlemishDeep,
    S::BodyNeutralGray,
    S::FootVeins,
    // FaceGroup (32120000..32129000): wrinkles, under-eye, tape, lips, beard, lids.
    S::CrowFeet,
    S::ForeheadWrinkles,
    S::FrownWrinkles,
    S::NasalWrinkles,
    S::CheekWrinkles,
    S::PerioralWrinkles,
    S::NasolabialFolds,
    S::MarionetteLines,
    S::EyeDarkCircles,
    S::EyeBag,
    S::EyeAegyosalRemove,
    S::EyelidTape,
    S::BeardStubble,
    S::BeardShadow,
    // Texture 32124100, DB 32124200, plump 32124400, deoil 32125000.
    // The face-group restore is separate from acne and runs after deoil.
    S::FaceTexturedSmooth,
    S::FaceNeutralGrayFlat,
    S::FaceNeutralGrayStereo,
    S::FaceFeatureLighting,
    S::FaceContourLighting,
    S::Plump,
    S::FaceDeoil,
    // Eye & lip targeted stages + MakeupRemoval run after makeup_protect restore so they are never wiped out.
    S::EyelidEnhance,
    S::EyeRedness,
    S::EyeWhiten,
    S::LipWrinkles,
    S::MakeupRemoval,
    // Teeth 33001100..33001210, glasses glare 60000400, clavicle 60003000.
    S::TeethRepair,
    S::TeethBlemish,
    S::TeethEdge,
    S::GlassesGlare,
    S::ClavicleEnhance,
];

/// Convenience index view of `EXEC_ORDER_IDS`.
pub(crate) const EXEC_ORDER: [usize; COUNT] = {
    let mut out = [0usize; COUNT];
    let mut i = 0;
    while i < COUNT {
        out[i] = EXEC_ORDER_IDS[i].index();
        i += 1;
    }
    out
};

/// Compile-time O(1) inverse of `EXEC_ORDER`: maps `stage_idx` -> 0-based execution rank.
pub(crate) const EXEC_ORDER_RANK: [usize; COUNT] = {
    let mut rank = [COUNT; COUNT];
    let mut pos = 0;
    while pos < COUNT {
        let stage = EXEC_ORDER[pos];
        assert!(
            stage < COUNT,
            "EXEC_ORDER contains out-of-range stage index"
        );
        assert!(
            rank[stage] == COUNT,
            "EXEC_ORDER contains duplicate stage index"
        );
        rank[stage] = pos;
        pos += 1;
    }
    rank
};

const _: () = {
    assert!(
        STAGE_SPECS.len() == COUNT,
        "STAGE_SPECS length must match COUNT"
    );
    assert!(
        StageId::ALL.len() == COUNT,
        "StageId::ALL length must match COUNT"
    );
    assert!(
        EXEC_ORDER_IDS.len() == COUNT,
        "EXEC_ORDER_IDS length must match COUNT"
    );
    let mut i = 0;
    while i < COUNT {
        assert!(
            StageId::ALL[i].index() == i,
            "StageId discriminants must be densely numbered 0..COUNT"
        );
        assert!(
            STAGE_SPECS[i].id.index() == i,
            "STAGE_SPECS must be densely ordered by StageId discriminant"
        );
        let rank = EXEC_ORDER_RANK[i];
        assert!(
            rank < COUNT,
            "every registered stage must appear in EXEC_ORDER_IDS"
        );
        assert!(
            EXEC_ORDER[rank] == i,
            "EXEC_ORDER_RANK must be the exact inverse of EXEC_ORDER"
        );
        i += 1;
    }
};

/// Return the 0-based execution rank of `stage` in `EXEC_ORDER_IDS` in O(1) time.
#[inline]
pub(crate) const fn stage_exec_pos(stage: usize) -> usize {
    if stage < COUNT {
        EXEC_ORDER_RANK[stage]
    } else {
        COUNT
    }
}

/// Last FaceGroup skin-smoothing/deoil member before eye, lip, and makeup-removal stages.
pub(crate) const MAKEUP_PROTECT_ANCHOR: StageId = StageId::FaceDeoil;

/// Only acne and FaceGroup skin edits trigger their respective restore. Eye-only
/// edits must not activate the synthetic eyelid proxy before real makeup segmentation.
#[inline]
pub(crate) fn is_makeup_protected_stage(stage: usize) -> bool {
    let rank = stage_exec_pos(stage);
    (stage_exec_pos(S::FaceBlemish.index())..=stage_exec_pos(S::FaceMole.index())).contains(&rank)
        || ((stage_exec_pos(S::CrowFeet.index())..=stage_exec_pos(MAKEUP_PROTECT_ANCHOR.index()))
            .contains(&rank)
            && stage_domains(stage).intersects(DomainMask::FACE_SKIN))
}

#[inline]
pub(crate) fn stage_domains(stage: usize) -> DomainMask {
    StageId::from_index(stage)
        .map(StageId::domains)
        .unwrap_or(DomainMask::NONE)
}

#[inline]
pub(crate) const fn is_wrinkle_v2_stage(stage: usize) -> bool {
    stage < COUNT && matches!(STAGE_SPECS[stage].preset, RetouchPreset::FaceWrinkles)
}

/// These pairs predict independent increments from the same pixels. If a
/// third upstream stage is enabled, both still stop at the same prefix.
#[inline]
pub(in crate::retouch) const fn input_anchor(stage: usize) -> usize {
    match StageId::from_index(stage) {
        Some(S::EyeWhiten) => S::EyeRedness.index(),
        Some(S::HairStrand) => S::HairFlyaway.index(),
        _ => stage,
    }
}

/// Same-domain stages with disjoint masks or independent outputs from a shared input.
#[inline]
const fn is_decoupled_same_domain_pair(earlier: usize, later: usize) -> bool {
    (is_wrinkle_v2_stage(earlier) && is_wrinkle_v2_stage(later))
        || (earlier != later && earlier == input_anchor(later))
}

/// Consolidate active `EXEC_ORDER` stages into sequential waves whose members are mutually
/// `DomainMask`-disjoint and have no unresolved earlier dependency in `EXEC_ORDER`.
/// Disjoint stages within each wave touch disjoint pixel domains and are safe for parallel or
/// batched dispatch while preserving exact anatomical order on every shared domain.
#[cfg(test)]
pub(crate) fn consolidate_disjoint_domain_batches(active: &[bool; COUNT]) -> Vec<Vec<usize>> {
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut remaining: Vec<usize> = EXEC_ORDER.iter().copied().filter(|&s| active[s]).collect();

    while !remaining.is_empty() {
        let mut blocked_domains = DomainMask::NONE;
        let mut wave = Vec::new();
        let mut next_remaining = Vec::new();

        for &stage in &remaining {
            let dom = stage_domains(stage);
            if dom != DomainMask::NONE && !dom.intersects(blocked_domains) {
                wave.push(stage);
            } else {
                next_remaining.push(stage);
            }
            blocked_domains = blocked_domains.union(dom);
        }

        if wave.is_empty() {
            // Fallback single-step safety for DomainMask::NONE stages.
            wave.push(next_remaining.remove(0));
        }
        batches.push(wave);
        remaining = next_remaining;
    }

    batches
}

/// True when any earlier stage in `EXEC_ORDER` shares a semantic domain with `stage` and is active.
pub(crate) fn has_active_earlier_dep(stage: usize, strengths: &[f32]) -> bool {
    StageId::from_index(stage).is_some_and(|id| {
        id.spec()
            .earlier_dependencies()
            .any(|earlier| strengths.get(earlier.index()).is_some_and(|&s| s != 0.0))
    })
}

/// Invalidation applies to the material and its coverage at the same time.
pub(in crate::retouch) fn affected_stages(stage: StageId) -> impl Iterator<Item = usize> {
    std::iter::once(stage.index()).chain(
        EXEC_ORDER_IDS
            .into_iter()
            .skip(stage_exec_pos(stage.index()) + 1)
            .filter(move |id| id.spec().depends_on(stage))
            .map(StageId::index),
    )
}

// RunningInput applies every active prior stage once a consumer needs ordered RGB.
// A disjoint ROI without its own earlier dependency still reads the base image.
pub(in crate::retouch) fn uses_blemish_input(stage: usize, strengths: &[f32]) -> bool {
    let blemish = StageId::FaceBlemish.index();
    let active = |i| strengths.get(i).is_some_and(|&s| s != 0.0);
    active(blemish)
        && stage_exec_pos(stage) > stage_exec_pos(blemish)
        && needs_ordered_input(stage, strengths)
}

// A body-only consumer sees the face reference indirectly through the
// body tone pass. With that pass off, the two domains stay independent.
pub(in crate::retouch) fn uses_body_unify_input(stage: usize, strengths: &[f32]) -> bool {
    let body = StageId::BodySkinUnify.index();
    strengths.get(body).is_some_and(|&s| s > 0.0)
        && stage_exec_pos(stage) > stage_exec_pos(body)
        && stage_domains(stage).intersects(DomainMask::BODY_SKIN)
}

pub(in crate::retouch) fn needs_ordered_input(stage: usize, strengths: &[f32]) -> bool {
    has_active_earlier_dep(stage, strengths)
}

/// Model identity follows all active producers, including indirect references.
/// Ordinary changes of strength still use the narrower direct stage graph.
fn active_inputs(id: StageId, strengths: &[f32; COUNT]) -> impl Iterator<Item = StageId> + '_ {
    let reads_blemish = uses_blemish_input(id.index(), strengths);
    EXEC_ORDER_IDS
        .into_iter()
        .take(stage_exec_pos(id.index()))
        .filter(move |&dep| {
            strengths[dep.index()] != 0.0
                && (id.spec().depends_on(dep) || (reads_blemish && dep == S::FaceBlemish))
        })
}

/// Reverse the execution order so each required stage expands its own inputs
/// exactly once. This includes the face reference consumed through body tone.
pub(in crate::retouch) fn model_producers(
    output: StageId,
    strengths: &[f32; COUNT],
) -> impl Iterator<Item = StageId> {
    let mut needed = [false; COUNT];
    needed[output.index()] = true;
    let end = stage_exec_pos(output.index());
    for &id in EXEC_ORDER_IDS[..=end].iter().rev() {
        if needed[id.index()] {
            for dep in active_inputs(id, strengths) {
                needed[dep.index()] = true;
            }
        }
    }
    EXEC_ORDER_IDS
        .into_iter()
        .take(end)
        .filter(move |id| needed[id.index()])
}

/// A model replacement also invalidates older entries from other recipes.
/// All possible consumers matter here, including currently disabled stages.
pub(in crate::retouch) fn model_consumers(changed: StageId) -> [bool; COUNT] {
    let mut dirty = [false; COUNT];
    dirty[changed.index()] = true;
    for &id in &EXEC_ORDER_IDS[stage_exec_pos(changed.index()) + 1..] {
        dirty[id.index()] = active_inputs(id, &[1.0; COUNT]).any(|dep| dirty[dep.index()]);
    }
    dirty
}
