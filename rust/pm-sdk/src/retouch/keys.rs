//! Upstream dependency signatures, stage quality markers, and cache key builders.

use super::params::SparseSubParams;
use super::registry::{self, is_tiled_stage, stage_domains, StageId, COUNT, EXEC_ORDER};
use super::{View, HALO};

fn coarse_upstream_bucket(v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else if v <= 30.0 {
        20.0
    } else if v <= 60.0 {
        50.0
    } else if v <= 88.0 {
        75.0
    } else {
        100.0
    }
}

pub(in crate::retouch) fn future_tiled_halo(exec_pos: usize, strengths: &[f32]) -> u32 {
    HALO * EXEC_ORDER[exec_pos + 1..]
        .iter()
        .filter(|&&i| is_tiled_stage(i) && strengths.get(i).is_some_and(|&s| s != 0.0))
        .count() as u32
}

/// Unified upstream dependency signature for ANY stage (Tiled or ROI) derived purely from
/// `EXEC_ORDER` and `DomainMask` intersection.
#[cfg(test)]
pub(super) fn feature_upstream_for_view(
    strengths: &[f32],
    wocan_keep: f32,
    stage: usize,
    view: View,
) -> Vec<f32> {
    feature_upstream_for_view_mode(strengths, wocan_keep, stage, view, false)
}

#[cfg(test)]
pub(crate) fn feature_upstream_for_view_mode(
    strengths: &[f32],
    wocan_keep: f32,
    stage: usize,
    view: View,
    exact_settled: bool,
) -> Vec<f32> {
    let sub = SparseSubParams {
        wocan_keep,
        ..SparseSubParams::default()
    };
    feature_upstream_for_view_mode_sub(strengths, sub, stage, view, exact_settled)
}

// RunningInput applies every active prior stage once a consumer needs ordered RGB.
// A disjoint ROI without its own earlier dependency still reads the base image.
pub(super) fn uses_blemish_input(stage: usize, strengths: &[f32]) -> bool {
    let blemish = StageId::FaceBlemish.index();
    let active = |i| strengths.get(i).is_some_and(|&s| s != 0.0);
    active(blemish)
        && registry::stage_exec_pos(stage) > registry::stage_exec_pos(blemish)
        && StageId::from_index(stage).is_some_and(|id| {
            id.is_tiled() || id.spec().earlier_dependencies().any(|dep| active(dep.index()))
        })
}

// A body-only consumer sees the face reference indirectly through the
// body tone pass. With that pass off, the two domains stay independent.
pub(super) fn uses_body_unify_input(stage: usize, strengths: &[f32]) -> bool {
    let body = StageId::BodySkinUnify.index();
    strengths.get(body).is_some_and(|&s| s > 0.0)
        && registry::stage_exec_pos(stage) > registry::stage_exec_pos(body)
        && stage_domains(stage).intersects(registry::DomainMask::BODY_SKIN)
}

pub(in crate::retouch) fn feature_upstream_for_view_mode_sub(
    strengths: &[f32],
    sub: SparseSubParams,
    stage: usize,
    view: View,
    exact_settled: bool,
) -> Vec<f32> {
    let exact = matches!(view, View::Full) || exact_settled;
    let quant = |v: f32| -> f32 {
        let c = v.clamp(0.0, 1.0);
        if exact { c } else { (c * 10.0).round() / 10.0 }
    };
    let dom = stage_domains(stage);
    let mut up = Vec::new();
    for &earlier in &EXEC_ORDER {
        if earlier == stage {
            break;
        }
        if registry::is_decoupled_same_domain_pair(earlier, stage) {
            continue;
        }
        if earlier >= strengths.len() {
            continue;
        }
        let via_body = earlier == StageId::FaceSkinUnify.index() && uses_body_unify_input(stage, strengths);
        if !stage_domains(earlier).intersects(dom) && !via_body {
            if earlier != StageId::FaceBlemish.index() || !uses_blemish_input(stage, strengths) {
                continue;
            }
            up.extend(feature_upstream_for_view_mode_sub(strengths, sub, earlier, view, exact_settled));
        }
        let s = strengths[earlier];
        let val = if exact { s } else { coarse_upstream_bucket(s) };
        up.push(val);
        // Only Qyd consumes the Wocan child parameter.
        if earlier == StageId::EyeBag.index() {
            let wk = if s > 0.0 { quant(sub.wocan_keep) } else { 0.0 };
            up.push(wk);
        }
        // Include stage-specific `SparseSubParams` that modify the upstream running pixels
        // consumed by downstream stages (blemish sub-heads/texture, double-chin sub-controls,
        // left/right wrinkle splits, beard protection, top/bottom clothes splits).
        if s > 0.0 {
            match StageId::from_index(earlier) {
                Some(StageId::FaceBlemish) => {
                    up.push(quant(sub.blemish_acne));
                    up.push(quant(sub.blemish_spot));
                }
                Some(StageId::DoubleChin) => {
                    up.push(quant(sub.sxb_master));
                    up.push(quant(sub.sxb_cd));
                    if strengths
                        .get(StageId::DoubleChinShadow.index())
                        .copied()
                        .unwrap_or(0.0)
                        == 0.0
                    {
                        up.push(quant(sub.sxb_yy));
                    }
                }
                Some(StageId::NasolabialFolds) => {
                    up.push(quant(sub.flw_left));
                    up.push(quant(sub.flw_right));
                }
                Some(StageId::EyelidTape) => {
                    up.push(quant(sub.sypt_left));
                    up.push(quant(sub.sypt_right));
                }
                Some(StageId::BeardShadow | StageId::BeardStubble) => {
                    up.push(quant(sub.huxu_protect));
                }
                Some(StageId::ClothesWrinkle) => {
                    up.push(quant(sub.clothes_coarse_top));
                    up.push(quant(sub.clothes_coarse_bottom));
                    up.push(quant(sub.clothes_detail_top));
                    up.push(quant(sub.clothes_detail_bottom));
                }
                Some(StageId::FaceNeutralGrayStereo) => {
                    up.push(quant(sub.stereo_wg));
                    up.push(quant(sub.stereo_lk));
                }
                Some(StageId::EyelidEnhance) => {
                    up.push(sub.eyelid_style.round().clamp(0.0, 100.0));
                    up.push(quant(sub.eyelid_width / 100.0));
                    up.push(quant(sub.eyelid_length / 100.0));
                    up.push(quant(sub.eyelid_medial_height / 100.0));
                    up.push(quant(sub.eyelid_lateral_height / 100.0));
                    up.push(quant(sub.eyelid_medial_length / 100.0));
                    up.push(quant(sub.eyelid_lateral_length / 100.0));
                }
                _ => {}
            }
        }
    }
    // A later tiled pass expands this endpoint's computed support. A cache hit
    // from a single-pass edit may otherwise supply a narrower input to the cascade.
    if is_tiled_stage(stage) {
        up.push(future_tiled_halo(registry::stage_exec_pos(stage), strengths) as f32);
    }
    up
}

#[cfg(test)]
pub(super) fn stage_upstream(strengths: &[f32], stage: usize) -> &[f32] {
    if stage < 3 {
        &strengths[..stage.min(strengths.len())]
    } else {
        &strengths[..3.min(strengths.len())]
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub(crate) struct TiledBlockKey {
    pub(crate) geom_key: String,
    pub(crate) stage: usize,
    pub(crate) upstream: Vec<u32>,
    pub(crate) gx: u32,
    pub(crate) gy: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RamTiledStageKey {
    pub(crate) geom_key: String,
    pub(crate) slot: usize,
    pub(crate) stage: usize,
    pub(crate) upstream: Vec<u32>,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// Approximate endpoints must never be promoted to settled/exact materials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub(super) enum StageQuality {
    Exact,
    InteractiveApprox,
}

impl StageQuality {
    pub(super) fn for_request(interactive: bool) -> Self {
        if interactive { Self::InteractiveApprox } else { Self::Exact }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub(super) struct FeatureDeltaKey {
    pub(super) geom_key: String,
    pub(super) upstream: Vec<u32>,
    pub(super) stage: usize,
    pub(super) quality: StageQuality,
}

pub(super) fn dependency_bits(upstream: &[f32]) -> Vec<u32> {
    upstream.iter().map(|v| v.to_bits()).collect()
}

#[cfg(test)]
pub(super) fn feature_delta_key(
    geom_key: &str,
    strengths: &[f32; COUNT],
    wocan_keep: f32,
    stage: usize,
    quality: StageQuality,
) -> FeatureDeltaKey {
    let sub = SparseSubParams {
        wocan_keep,
        ..SparseSubParams::default()
    };
    feature_delta_key_sub(geom_key, strengths, sub, stage, quality)
}

pub(super) fn feature_delta_key_sub(
    geom_key: &str,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    stage: usize,
    quality: StageQuality,
) -> FeatureDeltaKey {
    let up = feature_upstream_for_view_mode_sub(strengths, sub, stage, View::Preview, true);
    FeatureDeltaKey {
        geom_key: geom_key.to_string(),
        upstream: dependency_bits(&up),
        stage,
        quality,
    }
}

pub(super) fn compose_sub_key(sub: SparseSubParams) -> [u32; 24] {
    let mut key = sub.cache_key();
    key[0] = sub.wocan_keep.clamp(0.0, 1.0).to_bits();
    key
}

pub(crate) fn proven_noop_scope_digest(
    valid_rect: pm_render_contract::ViewportRect,
    halo: u32,
    expected_up: &[f32],
    geom_key: &str,
    stage: usize,
) -> u64 {
    let up_bits: Vec<u32> = expected_up
        .iter()
        .map(|v| if *v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() })
        .collect();
    crate::structured_hash::structured_hash(&(
        valid_rect.x,
        valid_rect.y,
        valid_rect.width,
        valid_rect.height,
        halo,
        geom_key,
        stage,
        up_bits,
    ))
    .unwrap_or(0)
}
