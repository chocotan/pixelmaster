pub(crate) mod constants;
mod geometry;
mod hlf;
mod overlay;
mod warp;

pub(crate) use hlf::build_face_hlf_data;

pub(crate) use geometry::{
    compute_relative_warp_grid_cached_768_with_optical, compute_relative_warp_grid_with_support,
    compute_relative_warp_grid_with_support_and_optical, warp_rgba8_by_relative_grid,
    OutputToSourceMapper,
};
pub(crate) use overlay::{
    build_local_overlay_rgba, build_local_overlay_rgba_with_liquify_and_optical, project_overlay,
    sample_bank_bilinear, sample_channel,
};
#[cfg(test)]
pub(crate) use warp::{body_support_for_params, build_dense_warp_for_params};
pub(crate) use warp::{
    effective_leg_k_for_analysis, ensure_dense_warp_cached_report, liquify_params_from_adjust,
    strip_halide_vertical_stretch_if_pose, upload_geometry_anchors,
};

use pm_ai::analyzer::PhotoAnalysis;
use pm_render_contract::gpu_abi::color_constants::{BT709_FIXED_SHIFT, BT709_FIXED_WEIGHTS};
pub(crate) use pm_render_contract::semantics::BANK_STRIDE;
use pm_render_contract::semantics::{
    face_selection_coverage, FaceMaskChannel, LocalToneSemantic, FACE_FREEZE, FACE_MASK_CHANNELS,
    FACE_PROTECTION, PERSON_SLOTS, SEMANTICS_PER_SLOT,
};

pub(crate) fn build_local_overlay_rgba_for_params(
    analysis: &PhotoAnalysis,
    params: &pm_engine::AdjustParams,
    mask: u8,
    semantic: u8,
) -> anyhow::Result<Option<(u32, u32, Vec<u8>)>> {
    overlay::build_local_overlay_rgba_with_liquify(analysis, params, mask, semantic, None)
}

pub(crate) fn semantic_bank(analysis: &PhotoAnalysis) -> Option<&[u8]> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let pixels = (analysis.proxy_width as usize).checked_mul(analysis.proxy_height as usize)?;
    (pixels > 0 && bank.len() == pixels.checked_mul(BANK_STRIDE)?).then_some(bank)
}

fn under_eye_alpha(x: f32, y: f32, eye: [f32; 3], horizontal: [f32; 2]) -> u8 {
    if eye[2] <= 0.0 {
        return 0;
    }
    let dx = ((x - eye[0]) * horizontal[0] + (y - eye[1]) * horizontal[1]) / (eye[2] * 1.6);
    let dy = (-(x - eye[0]) * horizontal[1] + (y - eye[1]) * horizontal[0] - eye[2] * 0.9)
        / (eye[2] * 0.75);
    ((1.0 - ((dx * dx + dy * dy).sqrt() - 0.7) / 0.3).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Build RGBA8 portrait mask bank (`[skin, protection, body, under_eye_pouch]`).
pub(crate) fn build_portrait_mask_rgba(
    analysis: &PhotoAnalysis,
    active_face: f32,
) -> Option<(u32, u32, Vec<u8>)> {
    if active_face < 0.0 {
        if let Some(rgba) = analysis.face_mask_rgba.as_ref() {
            if rgba.len()
                == (analysis.proxy_width as usize)
                    * (analysis.proxy_height as usize)
                    * FACE_MASK_CHANNELS
            {
                return Some((analysis.proxy_width, analysis.proxy_height, rgba.clone()));
            }
        }
    }
    let bank = semantic_bank(analysis)?;
    let width = analysis.proxy_width as usize;
    let height = analysis.proxy_height as usize;
    let selected_slot = if active_face >= 0.0 {
        analysis
            .slot_faces
            .iter()
            .position(|face| *face == active_face as i32)
    } else {
        None
    };
    let eyes: Vec<_> = analysis
        .context
        .faces
        .iter()
        .enumerate()
        .filter(|(index, _)| active_face < 0.0 || *index == active_face as usize)
        .filter_map(|(_, face)| face.regions)
        .flat_map(|regions| {
            let dx = regions.eye_r[0] - regions.eye_l[0];
            let dy = regions.eye_r[1] - regions.eye_l[1];
            let length = dx.hypot(dy).max(1e-6);
            [
                (regions.eye_l, [dx / length, dy / length]),
                (regions.eye_r, [dx / length, dy / length]),
            ]
        })
        .collect();
    let mut rgba = vec![0u8; width * height * FACE_MASK_CHANNELS];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * BANK_STRIDE;
            let mut coverage = 0u8;
            let mut body = 0u8;
            let mut protection = 0u8;
            for slot in 0..PERSON_SLOTS {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                let slot_base = base + slot * SEMANTICS_PER_SLOT;
                coverage = coverage.max(face_selection_coverage(
                    bank[slot_base + LocalToneSemantic::FaceSkin.as_usize()],
                    bank[slot_base + LocalToneSemantic::NeckSkin.as_usize()],
                ));
                body = body.max(bank[slot_base + LocalToneSemantic::BodySkin.as_usize()]);
                for sem in FACE_PROTECTION {
                    protection = protection.max(bank[slot_base + sem.as_usize()]);
                }
            }
            let out = (y * width + x) * FACE_MASK_CHANNELS;
            let under_eye = if coverage == 0 {
                0
            } else {
                let sx = (x as f32 + 0.5) * analysis.source_width as f32 / width as f32 - 0.5;
                let sy = (y as f32 + 0.5) * analysis.source_height as f32 / height as f32 - 0.5;
                eyes.iter()
                    .map(|(eye, horizontal)| under_eye_alpha(sx, sy, *eye, *horizontal))
                    .max()
                    .unwrap_or(0)
            };
            rgba[out..out + FACE_MASK_CHANNELS]
                .copy_from_slice(&[coverage, protection, body, under_eye]);
        }
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

/// Build single-channel `0..255` alpha mask covering all detected faces (skin + facial features)
/// for one-click AI Face Freeze inside manual Liquify.
pub(crate) fn build_face_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    if let Some(bank) = semantic_bank(analysis) {
        let mut mask = vec![0u8; w * h];
        for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
            let mut v = 0u8;
            for slot in 0..PERSON_SLOTS {
                let base = slot * SEMANTICS_PER_SLOT;
                for sem in FACE_FREEZE {
                    v = v.max(pixel[base + sem.as_usize()]);
                }
            }
            mask[i] = v;
        }
        if mask.iter().any(|&v| v > 8) {
            return Some((analysis.proxy_width, analysis.proxy_height, mask));
        }
    }
    if let Some(rgba) = analysis.face_mask_rgba.as_deref() {
        if rgba.len() == w * h * FACE_MASK_CHANNELS {
            let mask: Vec<u8> = rgba
                .chunks_exact(FACE_MASK_CHANNELS)
                .map(|p| {
                    p[FaceMaskChannel::FaceSkinAndNeck.as_usize()]
                        .max(p[FaceMaskChannel::Protection.as_usize()])
                })
                .collect();
            if mask.iter().any(|&v| v > 8) {
                return Some((analysis.proxy_width, analysis.proxy_height, mask));
            }
        }
    }
    None
}

/// Build single-channel `0..255` alpha mask covering the background channel in `local_tone_bank`
/// for one-click AI Background Freeze inside manual Liquify.
pub(crate) fn build_background_freeze_mask(
    analysis: &PhotoAnalysis,
) -> Option<(u32, u32, Vec<u8>)> {
    let bank = semantic_bank(analysis)?;
    let mask: Vec<u8> = bank
        .chunks_exact(BANK_STRIDE)
        .map(|p| p[LocalToneSemantic::Background.as_usize()])
        .collect();
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

/// Build single-channel `0..255` alpha mask covering facial organs (brows, eyes, lips, teeth)
/// so users can freely sculpt cheeks/jawline without accidentally warping eyes or mouth.
pub(crate) fn build_organs_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = semantic_bank(analysis)?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    let mut mask = vec![0u8; w * h];
    for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
        let mut v = 0u8;
        for slot in 0..PERSON_SLOTS {
            let base = slot * SEMANTICS_PER_SLOT;
            for sem in FACE_PROTECTION {
                v = v.max(pixel[base + sem.as_usize()]);
            }
        }
        mask[i] = v;
    }
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

/// Build single-channel `0..255` alpha mask covering the whole person silhouette (`WholePerson`).
pub(crate) fn build_person_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = semantic_bank(analysis)?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    let mut mask = vec![0u8; w * h];
    for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
        let mut v = 0u8;
        for slot in 0..PERSON_SLOTS {
            v = v.max(pixel[LocalToneSemantic::channel_index(
                slot,
                LocalToneSemantic::WholePerson,
            )]);
        }
        mask[i] = v;
    }
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

pub(crate) fn histogram_rgba_bins(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut r = vec![0u32; 256];
    let mut g = vec![0u32; 256];
    let mut b = vec![0u32; 256];
    let mut luma = vec![0u32; 256];
    let step = if width.max(height) > 1024 { 4 } else { 2 };
    let w = width as usize;
    let h = height as usize;
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let offset = (y * w + x) * 4;
            if let Some(px) = rgba.get(offset..offset + 3) {
                r[px[0] as usize] += 1;
                g[px[1] as usize] += 1;
                b[px[2] as usize] += 1;
                let lum = ((px[0] as u32 * BT709_FIXED_WEIGHTS[0]
                    + px[1] as u32 * BT709_FIXED_WEIGHTS[1]
                    + px[2] as u32 * BT709_FIXED_WEIGHTS[2])
                    >> BT709_FIXED_SHIFT)
                    .min(255) as usize;
                luma[lum] += 1;
            }
        }
    }
    (r, g, b, luma)
}
