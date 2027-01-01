//! Pure-Rust portrait semantic overlays for Preview, Region, and Full Export:
//!   - #76b Hair Color Selection (13 curated shades masked strictly by `LocalToneSemantic::Hair`)
//!   - #37c Skin Tone Eyedropper Target Color & 64×64 ROI `>0.3` skin-mask color sampler
//!   - #42a Cosmetic Makeup Suite (Theme + Lipstick + Cheek Blush + Contact Lenses)

mod hair_bg;
pub use hair_bg::{align_bg_to_hp, BgModify, ModifyPlane};
pub(crate) use hair_bg::HairState;
mod hair_color;
mod hair_color_catalog;
mod hair_color_mask;
mod hair_skin;
pub(crate) mod lens_blur;
mod makeup;
pub(crate) use makeup::{face_layers, resolve_makeup};
mod palettes;
pub(crate) mod relight;
mod semantic_cache;

use crate::masks::{semantic_bank, OutputToSourceMapper};
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;
use semantic_cache::{cached_semantic_bounds_for_analysis, FrameViewport, SlotSelection};

pub use hair_skin::{legacy_hair_color_key, sample_skin_color_64_roi};
pub(crate) use semantic_cache::register_analysis_handle;

#[cfg(test)]
use palettes::eval_catchlight_pattern;
#[cfg(test)]
use pm_ai::body_parser::{LocalToneSemantic, LOCAL_TONE_SEMANTICS};
#[cfg(test)]
use pm_render_contract::semantics::BANK_STRIDE;

#[inline]
pub(crate) fn valid_hair_color(params: &AdjustParams) -> bool {
    let id = params.hair_color_preset;
    matches!(params.hair_color_catalog, 1..=3)
        && (0.0..=palettes::HAIR_PRESET_MAX as f32).contains(&id)
        && id.fract() == 0.0
        && (0.0..=100.0).contains(&params.hair_color_amount)
}

fn active_hair_color(params: &AdjustParams) -> bool {
    params.hair_color_preset > 0.0 && params.hair_color_amount > 0.0 && valid_hair_color(params)
}

#[inline]
pub fn has_active_overlays(params: &AdjustParams) -> bool {
    active_hair_color(params)
        || params.skin_picker_amount > 0.1
        || params.lens_blur_amount > 0.1
        || resolve_makeup(params).map_or(true, |m| m.is_active())
}

/// Apply `#76b` 13-color hair tint, `#37c` skin-picker tone match,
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
        params, None, None,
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
    context: Option<(&crate::Session, &crate::Recipe)>,
) -> anyhow::Result<()> {
    apply_frame_overlays_with_optical_mode(
        rgba, frame_w, frame_h, origin_x, origin_y, region_w, region_h, full_w, full_h, analysis,
        params, optical, context, false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_frame_overlays_with_optical_mode(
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
    context: Option<(&crate::Session, &crate::Recipe)>,
    allow_async_depth: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(valid_hair_color(params), "invalid hair color catalog, key or amount");
    let makeup = resolve_makeup(params)?;
    let hair_session = context.map(|(session, _)| session);
    let per_face = match context {
        Some((session, recipe)) if !recipe.makeup_face_overrides.is_empty() => {
            Some(face_layers(session, recipe)?)
        }
        _ => None,
    };
    if !active_hair_color(params)
        && params.skin_picker_amount <= 0.1
        && params.lens_blur_amount <= 0.1
        && !makeup.is_active()
        && per_face.is_none()
    {
        return Ok(());
    }
    let hair_blur_only = !active_hair_color(params)
        && params.skin_picker_amount <= 0.1
        && !makeup.is_active()
        && per_face.is_none();
    let Some(analysis) = analysis.filter(|_| !hair_blur_only) else {
        if params.lens_blur_amount > 0.1 {
            let (sw, sh) = match hair_session {
                Some(session) => session.doc.source_dimensions()?,
                None => analysis.map_or((full_w, full_h), |a| (a.source_width, a.source_height)),
            };
            let mapper = OutputToSourceMapper::for_source(analysis, params, sw, sh)?
                .with_optical(optical);
            lens_blur::apply_lens_blur_overlay(
                rgba,
                frame_w,
                frame_h,
                origin_x,
                origin_y,
                region_w,
                region_h,
                full_w,
                full_h,
                analysis,
                params,
                &mapper,
                hair_session,
                allow_async_depth,
            );
        }
        return Ok(());
    };
    if active_hair_color(params) && !analysis.context.faces.is_empty() {
        if let Some(session) = hair_session.filter(|s| s.doc.hair.enabled()) {
            session.doc.hair.background(session.gingiva_snapshot()?.install())?;
        }
    }
    let Some(bank) = semantic_bank(analysis) else {
        return Ok(());
    };
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 || rgba.len() < fw * fh * 4 {
        return Ok(());
    }
    use pm_render_contract::semantics::ActiveFace;
    let selection = match ActiveFace::try_from(params.active_face).map_err(anyhow::Error::msg)? {
        ActiveFace::All => SlotSelection::All,
        ActiveFace::Index(id) => analysis.slot_faces().iter()
            .take(bank.slots())
            .position(|&face| face == id as i32)
            .map_or(SlotSelection::Unmapped, SlotSelection::Selected),
    };
    if selection == SlotSelection::Unmapped {
        return Ok(());
    }

    let mapper = OutputToSourceMapper::new(analysis, params)?.with_optical(optical);
    let viewport = FrameViewport::new(
        frame_w, frame_h, origin_x, origin_y, region_w, region_h, full_w, full_h, analysis, mapper,
    );
    let table = cached_semantic_bounds_for_analysis(analysis, bank, viewport.pw, viewport.ph);

    if active_hair_color(params) {
        hair_skin::apply_hair_color(
            rgba, bank, analysis, &table, &viewport, selection, params, hair_session,
        )?;
    }
    hair_skin::apply_skin_overlay(rgba, bank, &table, &viewport, selection, params);
    if let Some(layers) = per_face {
        for (slot, layer) in layers {
            layer.apply(rgba, bank, analysis, &table, &viewport, SlotSelection::Selected(slot));
        }
    } else {
        makeup.apply(rgba, bank, analysis, &table, &viewport, selection);
    }
    if params.lens_blur_amount > 0.1 {
        lens_blur::apply_lens_blur_overlay(
            rgba,
            frame_w,
            frame_h,
            origin_x,
            origin_y,
            region_w,
            region_h,
            full_w,
            full_h,
            Some(analysis),
            params,
            &viewport.mapper,
            hair_session,
            allow_async_depth,
        );
    }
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
