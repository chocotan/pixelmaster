pub(crate) mod constants;
mod body_hlf;
mod geometry;
mod eye_highlight;
mod hlf;
mod overlay;
mod warp;

pub(crate) use eye_highlight::build_eye_highlight_bank;
pub(crate) use body_hlf::build_hlf_atlas;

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

const BODY_FACE_EXCLUSION_WEIGHT: f32 = 1.2;
const BODY_HAIR_SUPPRESSION: f32 = 0.85;
/// Separable 3x3 Gaussian weights for sigma = 1.0 (`exp(-0.5)` and `1.0`, normalized).
const FEATHER_3X3_SIDE: f32 = 0.274_068_62;
const FEATHER_3X3_CENTER: f32 = 0.451_862_76;

#[inline]
fn refine_body_mask_pixel(body: u8, face_exclusion: u8, hair: u8) -> u8 {
    let excluded = (f32::from(body) - BODY_FACE_EXCLUSION_WEIGHT * f32::from(face_exclusion))
        .clamp(0.0, 255.0);
    let hair_keep = 1.0 - BODY_HAIR_SUPPRESSION * (f32::from(hair) * (1.0 / 255.0));
    (excluded * hair_keep).round().clamp(0.0, 255.0) as u8
}

/// Apply edge-clamped separable 3x3 (sigma = 1.0) Gaussian feathering to the `BodySkin`
/// channel of an RGBA8 portrait mask so chin/jawline and hairline transitions stay smooth.
fn feather_body_channel_3x3(rgba: &mut [u8], width: usize, height: usize) {
    if width <= 1 && height <= 1 {
        return;
    }
    let ch = FaceMaskChannel::BodySkin.as_usize();
    let mut horiz = vec![0.0f32; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(width - 1);
            let left = f32::from(rgba[(row + xl) * FACE_MASK_CHANNELS + ch]);
            let center = f32::from(rgba[(row + x) * FACE_MASK_CHANNELS + ch]);
            let right = f32::from(rgba[(row + xr) * FACE_MASK_CHANNELS + ch]);
            horiz[row + x] = FEATHER_3X3_SIDE * (left + right) + FEATHER_3X3_CENTER * center;
        }
    }
    for y in 0..height {
        let yt = y.saturating_sub(1) * width;
        let yc = y * width;
        let yb = (y + 1).min(height - 1) * width;
        for x in 0..width {
            let blurred = FEATHER_3X3_SIDE * (horiz[yt + x] + horiz[yb + x])
                + FEATHER_3X3_CENTER * horiz[yc + x];
            rgba[(yc + x) * FACE_MASK_CHANNELS + ch] = blurred.round().clamp(0.0, 255.0) as u8;
        }
    }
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
    // Single-face selection (`active_face >= 0`) must match the raw semantic slot bytes
    // verbatim for `resolve_selected_slot_mask`; apply body exclusion and 3x3 feathering
    // on the all-people mask (`active_face < 0`).
    let refine_body = active_face < 0.0;
    let mut any_body = false;
    let mut rgba = vec![0u8; width * height * FACE_MASK_CHANNELS];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * BANK_STRIDE;
            let mut coverage = 0u8;
            let mut face_skin = 0u8;
            let mut body = 0u8;
            let mut hair = 0u8;
            let mut protection = 0u8;
            for slot in 0..PERSON_SLOTS {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                let slot_base = base + slot * SEMANTICS_PER_SLOT;
                let slot_face = bank[slot_base + LocalToneSemantic::FaceSkin.as_usize()];
                let slot_neck = bank[slot_base + LocalToneSemantic::NeckSkin.as_usize()];
                coverage = coverage.max(face_selection_coverage(slot_face, slot_neck));
                face_skin = face_skin.max(slot_face);
                body = body.max(bank[slot_base + LocalToneSemantic::BodySkin.as_usize()]);
                if refine_body {
                    body = body.max(slot_neck);
                    hair = hair.max(bank[slot_base + LocalToneSemantic::Hair.as_usize()]);
                }
                for sem in FACE_PROTECTION {
                    protection = protection.max(bank[slot_base + sem.as_usize()]);
                }
            }
            if refine_body {
                body = refine_body_mask_pixel(body, face_skin.max(protection), hair);
                any_body |= body != 0;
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
    if refine_body && any_body {
        feather_body_channel_3x3(&mut rgba, width, height);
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
