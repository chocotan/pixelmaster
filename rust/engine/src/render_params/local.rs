//! Local control activation across the complete adjustment bank.
use super::{AdjustParams, LOCAL_ADJUSTMENT_RECORDS};

pub(crate) fn local_scalar_values(params: &AdjustParams) -> [f32; 12] {
    [
        params.lt_exposure,
        params.lt_contrast,
        params.lt_brightness,
        params.lt_highlights,
        params.lt_shadows,
        params.lt_whites,
        params.lt_blacks,
        params.lt_texture,
        params.lt_clarity,
        params.lt_dehaze,
        params.lt_vibrance,
        params.lt_saturation,
    ]
}

/// The legacy scalar selector addresses only the AI masks. Keep the original
/// rounding rule, then check both bounds before narrowing either index.
pub(crate) fn active_scalar_address(params: &AdjustParams, values: &[f32; 12]) -> Option<(u8, u8)> {
    let mask = params.lt_mask.round();
    let semantic = params.lt_semantic.round();
    if !(1.0..=crate::LOCAL_ADJUSTMENT_MASKS as f32).contains(&mask)
        || !(0.0..crate::LOCAL_ADJUSTMENT_SEMANTICS as f32).contains(&semantic)
    {
        return None;
    }
    let (mask, semantic) = (mask as u8, semantic as u8);
    let slot = pm_render_contract::local_adjustment_record(mask, semantic)?;
    // Only a dense tone row overrides the scalar controls. HSL and curves
    // may still share this address with a scalar tone record.
    let base = slot * crate::LOCAL_ADJUSTMENT_VALUES;
    (params.lt_adjustment_bank[base..base + crate::LOCAL_ADJUSTMENT_VALUES]
        .iter()
        .all(|v| v.abs() <= f32::EPSILON)
        && values.iter().any(|v| v.abs() > f32::EPSILON))
    .then_some((mask, semantic))
}

pub(crate) fn record_active(params: &AdjustParams, slot: usize) -> bool {
    let base = slot * crate::LOCAL_ADJUSTMENT_VALUES;
    let hsl = slot * crate::PM_LOCAL_ADJUSTMENT_HSL_VALUES;
    params.lt_adjustment_bank[base..base + crate::LOCAL_ADJUSTMENT_VALUES]
        .iter()
        .any(|value| value.abs() > f32::EPSILON)
        || params.lt_hsl_bank[hsl..hsl + crate::PM_LOCAL_ADJUSTMENT_HSL_VALUES]
            .iter()
            .any(|value| value.abs() > f32::EPSILON)
        || params.lt_curve_active[slot] != 0
}

impl AdjustParams {
    /// Whether local edits read the semantic mask bank. Custom slots carry their
    /// own geometry and declare any semantic dependencies through their document.
    pub fn uses_ai_local_adjustments(
        &self,
        curves: &std::collections::HashMap<u8, crate::project::CurveBank>,
        grading: &crate::local_pro_grading::LocalProGradingBank,
    ) -> bool {
        use pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS as AI;
        (0..AI).any(|slot| record_active(self, slot))
            || active_scalar_address(self, &local_scalar_values(self)).is_some()
            || curves.keys().any(|&id| usize::from(id) < AI)
            || grading
                .iter()
                .any(|(&id, entry)| usize::from(id) < AI && !entry.is_neutral())
    }
}

pub(super) fn local_record_count(params: &AdjustParams) -> usize {
    let dense = (0..LOCAL_ADJUSTMENT_RECORDS)
        .filter(|&slot| record_active(params, slot))
        .count();
    dense + usize::from(active_scalar_address(params, &local_scalar_values(params)).is_some())
}
