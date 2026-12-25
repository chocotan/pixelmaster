use super::{semantic_bank, OutputToSourceMapper};
use crate::liquify::LiquifyState;
use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::AdjustParams;
use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::semantics::{
    Bank, LocalMaskTarget, LocalToneSemantic, SEMANTICS_PER_SLOT,
};
use rayon::prelude::*;

#[inline]
pub(crate) fn sample_channel(
    bank: &[u8], pw: usize, ph: usize, u: f32, v: f32, stride: usize, channel: usize,
) -> f32 {
    sample_with(pw, ph, u, v, |i| bank[i * stride + channel])
}

#[inline]
fn sample_with(pw: usize, ph: usize, u: f32, v: f32, read: impl Fn(usize) -> u8) -> f32 {
    let fx = (u * pw as f32 - 0.5).clamp(0.0, (pw - 1) as f32);
    let fy = (v * ph as f32 - 0.5).clamp(0.0, (ph - 1) as f32);
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(pw - 1), (y0 + 1).min(ph - 1));
    let b00 = read(y0 * pw + x0);
    let b10 = read(y0 * pw + x1);
    let b01 = read(y1 * pw + x0);
    let b11 = read(y1 * pw + x1);
    if (b00 | b10 | b01 | b11) == 0 {
        return 0.0;
    }
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    bilinear_mix_f32(
        b00 as f32 / 255.0,
        b10 as f32 / 255.0,
        b01 as f32 / 255.0,
        b11 as f32 / 255.0,
        tx,
        ty,
    )
}

#[inline]
pub(crate) fn sample_bank_bilinear(
    bank: Bank<'_>, pw: usize, ph: usize, u: f32, v: f32, sem: usize, selected_slot: Option<usize>,
) -> f32 {
    // S7 takes the maximum of interpolated channels, not of their four corners.
    let sample = |slot| sample_with(pw, ph, u, v, |i| bank.byte(i, slot * SEMANTICS_PER_SLOT + sem));
    match selected_slot {
        Some(slot) => sample(slot),
        None => (0..bank.slots()).map(sample).fold(0.0, f32::max),
    }
}

fn selection(mask: u8, channel: u8) -> Option<(Option<usize>, usize)> {
    let target = if mask >= 2 {
        LocalMaskTarget::PersonSlot(mask - 2)
    } else {
        LocalMaskTarget::from_overlay_id(mask)?
    };
    let sem = target.validate_overlay_semantic(channel)?;
    if sem == LocalToneSemantic::Background {
        return Some((Some(0), sem.as_usize()));
    }
    let slot = match target {
        LocalMaskTarget::AllPeople => None,
        LocalMaskTarget::Background => Some(0),
        LocalMaskTarget::PersonSlot(slot) => Some(slot as usize),
        LocalMaskTarget::Custom(_) => return None,
    };
    Some((slot, sem.as_usize()))
}

/// Build visual ruby overlay RGBA for inspecting a local mask channel or semantic slot.
pub(crate) fn build_local_overlay_rgba(
    analysis: &PhotoAnalysis,
    mask: u8,
    semantic: u8,
) -> Option<(u32, u32, Vec<u8>)> {
    let bank = semantic_bank(analysis)?;
    let (slot, channel) = selection(mask, semantic)?;
    Some(local_overlay(analysis, bank, slot, channel))
}

fn local_overlay(
    analysis: &PhotoAnalysis, bank: Bank<'_>, slot: Option<usize>, channel: usize,
) -> (u32, u32, Vec<u8>) {
    let (w, h) = (analysis.proxy_width as usize, analysis.proxy_height as usize);
    let mut rgba = Vec::with_capacity(w * h * 4);
    let union = slot.is_none().then(|| super::union_mask(bank, w, h, &[LocalToneSemantic::ALL[channel]]));
    for i in 0..w * h {
        let coverage = match &union {
            Some(mask) => mask[i],
            None => bank.byte(i, slot.unwrap() * SEMANTICS_PER_SLOT + channel),
        };
        let alpha = ((coverage as u16 * 140 + 127) / 255) as u8;
        rgba.extend_from_slice(&[255, 64, 96, alpha]);
    }
    (analysis.proxy_width, analysis.proxy_height, rgba)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_local_overlay_rgba_with_liquify(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    mask: u8,
    semantic: u8,
    liquify: Option<&LiquifyState>,
) -> Result<Option<(u32, u32, Vec<u8>)>> {
    build_local_overlay_rgba_with_liquify_and_optical(analysis, params, mask, semantic, liquify, None)
}

pub(crate) fn build_local_overlay_rgba_with_liquify_and_optical(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    mask: u8,
    semantic: u8,
    liquify: Option<&LiquifyState>,
    optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
) -> Result<Option<(u32, u32, Vec<u8>)>> {
    let Some(bank) = semantic_bank(analysis) else {
        return Ok(None);
    };
    let Some((slot, channel)) = selection(mask, semantic) else {
        return Ok(None);
    };
    let mapper = OutputToSourceMapper::new(analysis, params)?.with_optical(optical);
    if mapper.is_identity() && !liquify.is_some_and(LiquifyState::is_active) {
        return Ok(Some(local_overlay(analysis, bank, slot, channel)));
    }
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let edge = analysis.proxy_width.max(analysis.proxy_height);
    Ok(Some(project_overlay(&mapper, liquify, edge, [255, 64, 96], |u, v| {
        sample_bank_bilinear(bank, pw, ph, u, v, channel, slot)
    })))
}

pub(crate) fn project_overlay(
    mapper: &OutputToSourceMapper,
    liquify: Option<&LiquifyState>,
    max_edge: u32,
    [r, g, b]: [u8; 3],
    coverage: impl Fn(f32, f32) -> f32 + Sync,
) -> (u32, u32, Vec<u8>) {
    let (out_w, out_h) = mapper.output_fit(max_edge, max_edge);
    let ow = out_w as usize;
    let oh = out_h as usize;
    let mut rgba = vec![0u8; ow * oh * 4];
    rgba.par_chunks_exact_mut(ow * 4).enumerate().for_each(|(y, row)| {
        let v = (y as f32 + 0.5) / oh as f32;
        for (x, pixel) in row.chunks_exact_mut(4).enumerate() {
            let u = (x as f32 + 0.5) / ow as f32;
            let cov = mapper.map_display_norm(u, v, liquify)
                .map_or(0.0, |(su, sv)| coverage(su, sv));
            pixel.copy_from_slice(&[r, g, b, (cov.clamp(0.0, 1.0) * 140.0).round() as u8]);
        }
    });
    (out_w, out_h, rgba)
}
