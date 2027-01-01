//! Upstream dependency signatures, stage quality markers, and cache key builders.

use super::params::SparseSubParams;
use super::registry::{
    uses_blemish_input, uses_body_unify_input, StageId, COUNT,
    EXEC_ORDER_IDS,
};
use super::View;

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

/// Upstream signature for stages sharing an input domain in execution order.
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
    let Some(id) = StageId::from_index(stage) else { return Vec::new() };
    let mut up = Vec::new();
    for other in EXEC_ORDER_IDS {
        let earlier = other.index();
        if earlier == stage {
            break;
        }
        if earlier >= strengths.len() {
            continue;
        }
        let via_body = earlier == StageId::FaceSkinUnify.index() && uses_body_unify_input(stage, strengths);
        if !id.spec().depends_on(other) && !via_body {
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
        // left/right wrinkle splits, top/bottom clothes splits).
        if s > 0.0 {
            match StageId::from_index(earlier) {
                Some(StageId::FaceBlemish) => {
                    up.push(quant(sub.blemish_acne));
                    up.push(quant(sub.blemish_spot));
                }
                // This changes pixels consumed by later hair stages, not
                // the cached inputs or outputs of the two Smooth networks.
                Some(StageId::HairSmooth) => up.push(sub.hair_replacement),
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
                    up.push(sub.eyelid_style_key() as f32);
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

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub(crate) struct TiledBlockKey {
    pub(crate) geom_key: String,
    pub(crate) stage: usize,
    pub(crate) upstream: Vec<u32>,
    pub(crate) gx: u32,
    pub(crate) gy: u32,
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

/// Cache precision for normalized texture retention, shared by CPU, GPU and drag replay.
pub(super) fn keep_texture_key(unit_strength: f32) -> u32 {
    (unit_strength.clamp(0.0, 1.0) * 1000.0).round() as u32
}

pub(super) fn compose_sub_key(sub: SparseSubParams) -> super::CompositionKey {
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
