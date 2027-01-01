//! Portrait sections follow the Electron editor schema from top to bottom.
mod availability;
mod face_reshape;
mod filter;
mod panel;
mod presets;
pub(crate) mod relight;
mod schema;
mod status;
mod widgets;

pub use availability::sanitize_active_face;
pub use panel::Panel;
use pm_engine::AdjustParams;
use schema::{all_controls, Control};

#[derive(Clone, Copy)]
pub struct Effect {
    pub key: &'static str,
    pub label: &'static str,
    pub fallback_gpu: bool,
}

fn all_dependencies(c: &'static Control) -> impl Iterator<Item = Effect> {
    c.models
        .iter()
        .chain(c.neg_models.iter())
        .map(move |key| Effect {
            key,
            label: c.label,
            fallback_gpu: c.fallback_gpu,
        })
}

fn active_dependencies<'a>(
    c: &'static Control,
    params: &'a AdjustParams,
) -> impl Iterator<Item = Effect> + 'a {
    // The parent requests model assets using effective gains. A passive child
    // can have a nonzero default even when the parent is switched off.
    let val = if c.modifier_only {
        0.
    } else {
        c.linked_active(params).map_or_else(|| (c.value)(params), |active| f32::from(active))
    };
    let pos = if val > 0. { c.models } else { &[] };
    let neg = if val < 0. { c.neg_models } else { &[] };
    pos.iter()
        .chain(neg.iter())
        .filter(move |key| match **key {
            "beard_shadow" => params.beard_degrees()[0] > 0.,
            "beard_stubble" => params.beard_degrees()[1] > 0.,
            "hair_flyaway" => params.hair_remove_degrees()[0] > 0.,
            "hair_strand" => params.hair_remove_degrees()[1] > 0.,
            _ => true,
        })
        .map(move |key| Effect {
            key,
            label: c.label,
            fallback_gpu: c.fallback_gpu,
        })
}

pub fn effects() -> impl Iterator<Item = Effect> {
    all_controls().flat_map(all_dependencies)
}

pub fn active_models(params: &AdjustParams) -> impl Iterator<Item = Effect> + '_ {
    all_controls().flat_map(move |c| active_dependencies(c, params))
}

/// True when at least one non-relight portrait beauty control (AI retouch, GPU S6 beauty,
/// facial/body liquify, or semantic overlay) is active and requires portrait retouch stages.
pub fn requires_portrait_retouch(params: &AdjustParams) -> bool {
    all_controls().any(|c| c.is_effectively_active(params))
}

/// True when at least one actually-effective portrait control (AI retouch, GPU S6 beauty,
/// facial/body liquify, semantic overlay, or 3D relighting) is active and requires portrait analysis.
/// Ignores orphan sub-parameters (e.g. `makeup_protect`, `face_hl_high`, `eye_bright_white`)
/// whose master control is zero so they never trigger unnecessary analysis or block export.
pub fn requires_analysis(params: &AdjustParams) -> bool {
    requires_portrait_retouch(params) || params.is_relight_active()
}

pub fn is_active(params: &AdjustParams) -> bool {
    requires_analysis(params)
}
