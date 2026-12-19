//! Pure-Rust portrait semantic overlays (<1.5ms/frame across Preview, Region, and Full Export):
//!   - #76b Hair Color Selection (13 curated shades masked strictly by `LocalToneSemantic::Hair`)
//!   - #68d Eye Catchlight Overlay (12 procedural studio catchlights Screen-blended inside `LocalToneSemantic::Iris`)
//!   - #37c Skin Tone Eyedropper Target Color & 64×64 ROI `>0.3` skin-mask color sampler
//!   - #42a Cosmetic Makeup Suite (Theme + Lipstick + Cheek Blush + Contact Lenses)

mod hair_skin;
mod makeup;
mod palettes;
mod semantic_cache;

use crate::masks::{semantic_bank, OutputToSourceMapper};
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;
use semantic_cache::{cached_semantic_bounds_for_analysis, FrameViewport, SlotSelection};

pub use hair_skin::sample_skin_color_64_roi;
pub(crate) use semantic_cache::register_analysis_handle;

#[cfg(test)]
use palettes::eval_catchlight_pattern;
#[cfg(test)]
use pm_ai::body_parser::{LocalToneSemantic, LOCAL_TONE_SEMANTICS};
#[cfg(test)]
use pm_render_contract::semantics::BANK_STRIDE;

#[inline]
pub fn has_active_overlays(params: &AdjustParams) -> bool {
    (params.hair_color_preset.round() >= 1.0 && params.hair_color_amount > 0.1)
        || (params.eyelight_preset.round() >= 1.0
            && params.eyelight_amount > 0.1
            && (params.eyelight_left > 0.1 || params.eyelight_right > 0.1))
        || params.skin_picker_amount > 0.1
        || (params.makeup_lip_color.round() >= 1.0 && params.makeup_lip_amount > 0.1)
        || (params.makeup_blush_color.round() >= 1.0 && params.makeup_blush_amount > 0.1)
        || (params.makeup_contact_preset.round() >= 1.0 && params.makeup_contact_amount > 0.1)
        || (params.makeup_theme.round() >= 1.0 && params.makeup_theme_amount > 0.1)
}

/// Apply `#76b` 13-color hair tint, `#68d` 12-pattern Screen catchlight, `#37c` skin-picker tone match,
/// and `#42a` cosmetic makeup in-place on an RGBA8 frame (`frame_w × frame_h`) covering source/output
/// rect `[origin_x, origin_y, region_w, region_h]` within full output dimensions `(full_w, full_h)`.
pub fn apply_frame_overlays(
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    origin_x: u32,
    origin_y: u32,
    region_w: u32,
    region_h: u32,
    full_w: u32,
    full_h: u32,
    analysis: Option<&PhotoAnalysis>,
    params: &AdjustParams,
) -> anyhow::Result<()> {
    apply_frame_overlays_with_optical(
        rgba, frame_w, frame_h, origin_x, origin_y, region_w, region_h, full_w, full_h, analysis,
        params, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_frame_overlays_with_optical(
    rgba: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    origin_x: u32,
    origin_y: u32,
    region_w: u32,
    region_h: u32,
    full_w: u32,
    full_h: u32,
    analysis: Option<&PhotoAnalysis>,
    params: &AdjustParams,
    optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
) -> anyhow::Result<()> {
    if !has_active_overlays(params) {
        return Ok(());
    }
    let Some(analysis) = analysis else {
        return Ok(());
    };
    let Some(bank) = semantic_bank(analysis) else {
        return Ok(());
    };
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 || rgba.len() < fw * fh * 4 {
        return Ok(());
    }
    let selection = if params.active_face >= 0.0 {
        let face_id = params.active_face.round() as i32;
        match analysis.slot_faces().iter().position(|&face| face == face_id) {
            Some(slot) => SlotSelection::Selected(slot),
            None => SlotSelection::Unmapped,
        }
    } else {
        SlotSelection::All
    };
    if selection == SlotSelection::Unmapped {
        return Ok(());
    }

    let mapper = OutputToSourceMapper::new(analysis, params)?.with_optical(optical);
    let viewport = FrameViewport::new(
        frame_w, frame_h, origin_x, origin_y, region_w, region_h, full_w, full_h, analysis, mapper,
    );
    let table = cached_semantic_bounds_for_analysis(analysis, bank, viewport.pw, viewport.ph);

    hair_skin::apply_hair_and_skin_overlays(rgba, bank, &table, &viewport, selection, params);
    makeup::apply_eye_catchlight_overlay(
        rgba, bank, analysis, &table, &viewport, selection, params,
    );
    makeup::apply_cosmetic_makeup_overlays(
        rgba, bank, analysis, &table, &viewport, selection, params,
    );
    Ok(())
}

#[cfg(test)]
fn record_layer_coverage(
    samples: &mut Option<Vec<(usize, f32, f32)>>,
    sample: (usize, f32, f32),
) {
    if let Some(records) = samples {
        if records.len() == 65_536 {
            *samples = None;
        } else {
            records.push(sample);
        }
    }
}

#[cfg(test)]
mod performance_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod theme_tests;
