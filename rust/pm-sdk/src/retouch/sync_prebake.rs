//! Semantic-rule derivation for `SyncPrebake` (`FastPaletteOnly` vs `FullPortraitRetouch`)
//! and safe `View::Region` `DomainMask` dependency closure (`STAGE_SPECS` + `EXEC_ORDER`).
//!
//! Never duplicates a manual slider whitelist; all stage/domain knowledge is derived
//! directly from `registry::{STAGE_SPECS, EXEC_ORDER, stage_domains, COUNT}`.

use super::params::released_degrees;
use super::registry::{stage_domains, DomainMask, COUNT, EXEC_ORDER};
use crate::{AdjustParams, Recipe};
use pm_cache::sha256_bytes;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SyncPlanKind {
    FastPaletteOnly,
    FullPortraitRetouch,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncExecutionPlan {
    pub kind: SyncPlanKind,
    pub needs_analysis: bool,
    pub active_stage_count: usize,
    pub has_shape_warp: bool,
    pub has_person_or_local_mask: bool,
    pub has_ai_denoise: bool,
    pub heavy_gpu_concurrency: usize,
}

/// Derive sync prebake classification purely from `EXEC_ORDER` + `STAGE_SPECS` + `DomainMask`.
pub fn derive_sync_execution_plan(
    recipe: &Recipe,
    has_custom_masks: bool,
    has_manual_tools: bool,
    retouch_dir: Option<&Path>,
) -> SyncExecutionPlan {
    let p: &AdjustParams = &recipe.params;
    let strengths = released_degrees(p, retouch_dir);
    let active_stage_count = EXEC_ORDER
        .iter()
        .filter(|&&idx| strengths[idx] != 0.0 && stage_domains(idx) != DomainMask::NONE)
        .count();
    let has_shape_warp = crate::masks::liquify_params_from_adjust(p).any_active()
        || p.long_legs != 0.0
        || p.body_height != 0.0;
    let has_person_or_local_mask =
        has_custom_masks || p.lt_mask > 0.0 || !recipe.local_curves.is_empty();
    let has_ai_denoise = p.ai_denoise_amount > 0.0;
    let has_native_portrait = crate::session::portrait_uses_analysis(p);
    let needs_analysis = active_stage_count > 0
        || has_shape_warp
        || has_person_or_local_mask
        || has_manual_tools
        || has_native_portrait;

    let kind = if needs_analysis || has_ai_denoise {
        SyncPlanKind::FullPortraitRetouch
    } else {
        SyncPlanKind::FastPaletteOnly
    };
    let heavy_gpu_concurrency = if kind == SyncPlanKind::FullPortraitRetouch {
        1
    } else {
        0
    };

    SyncExecutionPlan {
        kind,
        needs_analysis,
        active_stage_count,
        has_shape_warp,
        has_person_or_local_mask,
        has_ai_denoise,
        heavy_gpu_concurrency,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ClosureCompleteness {
    Complete,
    Partial,
}

#[derive(Clone, Debug)]
pub(crate) struct RegionStageClosure {
    pub stages_to_run: [bool; COUNT],
    pub completeness: ClosureCompleteness,
}

/// Compute the minimal safe upstream prerequisite closure for `missing_stages` over `DomainMask`
/// along `EXEC_ORDER`. Explicitly tags whether full `EXEC_ORDER` domain closure or a strict ROI
/// subset (`Partial`) is produced so partial completions never falsely mark whole-frame readiness.
pub(crate) fn compute_region_stage_closure(
    missing_stages: &[usize],
    strengths: &[f32; COUNT],
    roi_domain_filter: Option<DomainMask>,
) -> RegionStageClosure {
    let mut stages_to_run = [false; COUNT];
    let mut needed_dom = DomainMask::NONE;
    let mut is_missing = [false; COUNT];
    for &m in missing_stages {
        if m < COUNT {
            is_missing[m] = true;
        }
    }
    for &s in EXEC_ORDER.iter().rev() {
        let s_dom = stage_domains(s);
        let overlaps_roi = roi_domain_filter.is_none_or(|mask| s_dom.intersects(mask));
        if is_missing[s]
            || (strengths[s] != 0.0 && overlaps_roi && s_dom.intersects(needed_dom))
        {
            stages_to_run[s] = true;
            needed_dom = needed_dom.union(s_dom);
        }
    }
    let completeness = match roi_domain_filter {
        Some(_) => {
            let skipped_active = EXEC_ORDER.iter().any(|&s| {
                strengths[s] != 0.0
                    && !stages_to_run[s]
                    && roi_domain_filter.is_some_and(|m| !stage_domains(s).intersects(m))
            });
            if skipped_active {
                ClosureCompleteness::Partial
            } else {
                ClosureCompleteness::Complete
            }
        }
        None => ClosureCompleteness::Complete,
    };

    RegionStageClosure {
        stages_to_run,
        completeness,
    }
}

/// Epoch token protecting background `SyncPrebake` outputs from overwriting newer user edits,
/// re-syncs, undos, resets, or deleted targets.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncEpochGuard {
    pub project_epoch: u64,
    pub target_epoch: u64,
    pub final_recipe_digest: [u8; 32],
}

impl SyncEpochGuard {
    pub fn recipe_digest(recipe: &Recipe) -> anyhow::Result<[u8; 32]> {
        // Independent render and restore requests deserialize separate, randomly ordered maps.
        let Recipe {
            version,
            params,
            makeup_face_overrides,
            curves,
            local_curves,
            dcp_profile_path,
            lens_profile_override,
        } = recipe;
        let local: std::collections::BTreeMap<_, _> = local_curves.iter().collect();
        let bytes = serde_json::to_vec(&(
            version,
            params,
            makeup_face_overrides,
            curves,
            local,
            dcp_profile_path,
            lens_profile_override,
        ))?;
        Ok(sha256_bytes(&bytes))
    }

    pub fn is_current(&self, active_project_epoch: u64, active_target_epoch: u64, active_recipe: &Recipe) -> bool {
        if self.project_epoch != active_project_epoch || self.target_epoch != active_target_epoch {
            return false;
        }
        Self::recipe_digest(active_recipe).is_ok_and(|d| d == self.final_recipe_digest)
    }
}

#[allow(dead_code)]
fn _stage_id_link_check() -> usize {
    COUNT
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retouch::StageId;

    #[test]
    fn sync_plan_derives_fast_palette_vs_full_portrait_from_registry() {
        let mut recipe = Recipe::default();
        recipe.params.exposure = 0.65;
        recipe.params.contrast = 15.0;
        let palette = derive_sync_execution_plan(&recipe, false, false, None);
        assert_eq!(palette.kind, SyncPlanKind::FastPaletteOnly);
        assert!(!palette.needs_analysis);
        assert_eq!(palette.heavy_gpu_concurrency, 0);

        // Enabling any AI retouch stage switches automatically without custom whitelist.
        let mut skin = recipe.clone();
        skin.params.retouch_neutral_gray = 50.0;
        let portrait = derive_sync_execution_plan(&skin, false, false, None);
        assert_eq!(portrait.kind, SyncPlanKind::FullPortraitRetouch);
        assert!(portrait.needs_analysis);
        assert_eq!(portrait.active_stage_count, 1);
        assert_eq!(portrait.heavy_gpu_concurrency, 1);

        // Custom masks, AI denoise, or manual tools also require FullPortraitRetouch.
        let custom = derive_sync_execution_plan(&recipe, true, false, None);
        assert_eq!(custom.kind, SyncPlanKind::FullPortraitRetouch);
        let mut denoise = recipe.clone();
        denoise.params.ai_denoise_amount = 40.0;
        assert_eq!(
            derive_sync_execution_plan(&denoise, false, false, None).kind,
            SyncPlanKind::FullPortraitRetouch
        );
    }

    #[test]
    fn region_stage_closure_prunes_unrelated_domains_and_marks_partial_vs_complete() {
        let mut strengths = [0.0f32; COUNT];
        strengths[StageId::FaceBlemishLegacy.index()] = 100.0; // FACE_SKIN
        strengths[StageId::FaceNeutralGray.index()] = 60.0; // FACE_SKIN
        strengths[StageId::HairSmooth.index()] = 80.0; // HAIR

        // Missing NeutralGray within FACE_SKIN filter -> pulls Blemish upstream, excludes HairSmooth -> Partial!
        let closure = compute_region_stage_closure(
            &[StageId::FaceNeutralGray.index()],
            &strengths,
            Some(DomainMask::FACE_SKIN),
        );
        assert!(closure.stages_to_run[StageId::FaceBlemishLegacy.index()]);
        assert!(closure.stages_to_run[StageId::FaceNeutralGray.index()]);
        assert!(!closure.stages_to_run[StageId::HairSmooth.index()]);
        assert_eq!(closure.completeness, ClosureCompleteness::Partial);

        // Unfiltered closure with single missing stage but active Hair -> still marks Complete for missing domain closure
        let full = compute_region_stage_closure(&[StageId::FaceNeutralGray.index()], &strengths, None);
        assert_eq!(full.completeness, ClosureCompleteness::Complete);
    }
}
