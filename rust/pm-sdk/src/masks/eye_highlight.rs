//! Per-eye catchlight (眼神光) masks for `eye_bright`.
//!
//! For every analysed eye the source is cropped to the lm106 eye box, converted to gray, resized
//! to a fixed `200x200` ROI and reconstructed by grayscale dilation from a `255` border
//! (Vincent hybrid algorithm). Pixels that stay `>= 8` above their reconstruction
//! (`MASK_THRESHOLD`) are peaks enclosed by a darker ring, i.e. catchlights; the binary mask is
//! feathered with a radius-3 triangular StackBlur. The result is independent of
//! image resolution, so preview and tiled export share one catchlight geometry.

use std::collections::VecDeque;

use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::DecodedImage;
use pm_render_contract::eye_highlight::{
    EyeHighlightBank, EYE_HIGHLIGHT_CHANNELS, EYE_HIGHLIGHT_MASK_BYTES, EYE_HIGHLIGHT_MAX_EYES,
    EYE_HIGHLIGHT_ROI,
};
use pm_render_contract::semantics::LocalToneSemantic;
use pm_render_contract::SourceEncoding;

/// lm106 eye contours (outer/inner corners plus eyelids), matching the reference eye ROI.
const LEFT_EYE_CONTOUR: [usize; 8] = [35, 41, 40, 42, 39, 37, 33, 36];
const RIGHT_EYE_CONTOUR: [usize; 8] = [89, 95, 94, 96, 93, 91, 87, 90];
/// ROI margins around the contour box.
const MARGIN_X: f32 = 0.25;
const MARGIN_Y: f32 = 0.65;
const MASK_THRESHOLD: i32 = 8;
const BLUR_RADIUS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
struct EyeBox {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

/// Returns `None` when no analysed eye has usable landmarks.
pub(crate) fn build_eye_highlight_bank(
    analysis: &PhotoAnalysis,
    decoded: &DecodedImage,
) -> Option<EyeHighlightBank> {
    let (width, height) = (decoded.width as usize, decoded.height as usize);
    if width < 4
        || height < 4
        || decoded.pixels_f16.len() != width * height * 8
        || analysis.source_width != decoded.width
        || analysis.source_height != decoded.height
    {
        return None;
    }
    let mut rects = Vec::new();
    let mut masks = Vec::new();
    'slots: for (slot, &face_index) in analysis.slot_faces.iter().enumerate() {
        let Some(face) = usize::try_from(face_index).ok().and_then(|i| analysis.context.faces.get(i))
        else {
            continue;
        };
        if face.landmarks.len() != 106 {
            continue;
        }
        for (side, contour) in [&LEFT_EYE_CONTOUR, &RIGHT_EYE_CONTOUR].into_iter().enumerate() {
            if rects.len() == EYE_HIGHLIGHT_MAX_EYES {
                break 'slots;
            }
            let Some(eye) = eye_box(&face.landmarks, contour, width, height) else {
                continue;
            };
            let gray = gray_roi(decoded, eye);
            let catchlight = catchlight_mask(&gray, eye.x1 - eye.x0, eye.y1 - eye.y0);
            let packed = pack_eye_roi_rgba(
                &catchlight,
                eye,
                &face.landmarks,
                side,
                slot,
                analysis,
                width,
                height,
            );
            masks.extend(packed);
            rects.push([
                eye.x0 as f32 / width as f32,
                eye.y0 as f32 / height as f32,
                eye.x1 as f32 / width as f32,
                eye.y1 as f32 / height as f32,
            ]);
        }
    }
    if rects.is_empty() {
        return None;
    }
    debug_assert_eq!(masks.len(), rects.len() * EYE_HIGHLIGHT_MASK_BYTES);
    EyeHighlightBank::new(rects, masks).ok()
}

fn eye_box(landmarks: &[[f32; 2]], contour: &[usize; 8], width: usize, height: usize) -> Option<EyeBox> {
    let points = contour.iter().map(|&i| landmarks[i]);
    if !points.clone().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return None;
    }
    let fold = |pick: fn(f32, f32) -> f32, init: f32, axis: usize| {
        points.clone().map(|p| p[axis]).fold(init, pick)
    };
    let (x_min, x_max) = (fold(f32::min, f32::INFINITY, 0), fold(f32::max, f32::NEG_INFINITY, 0));
    let (y_min, y_max) = (fold(f32::min, f32::INFINITY, 1), fold(f32::max, f32::NEG_INFINITY, 1));
    let (box_w, box_h) = ((x_max - x_min).max(6.0), (y_max - y_min).max(4.0));
    let clamp_start = |v: f32, limit: usize| (v.floor().max(0.0) as usize).min(limit - 2);
    let x0 = clamp_start(x_min - box_w * MARGIN_X, width);
    let y0 = clamp_start(y_min - box_h * MARGIN_Y, height);
    let x1 = ((x_max + box_w * MARGIN_X).ceil().max(0.0) as usize).clamp(x0 + 2, width);
    let y1 = ((y_max + box_h * MARGIN_Y).ceil().max(0.0) as usize).clamp(y0 + 2, height);
    (x1 - x0 >= 4 && y1 - y0 >= 4).then_some(EyeBox { x0, y0, x1, y1 })
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (exponent, fraction) = ((bits >> 10) & 0x1f, f32::from(bits & 0x03ff));
    match exponent {
        0 => sign * fraction * 2f32.powi(-24),
        0x1f if fraction == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        e => sign * (1.0 + fraction / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

fn linear_to_display(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// Display-referred 8-bit luma (`0.299/0.587/0.114`, OpenCV `COLOR_RGB2GRAY`) of the eye crop.
fn gray_roi(decoded: &DecodedImage, eye: EyeBox) -> Vec<u8> {
    let width = decoded.width as usize;
    let channel = |offset: usize| {
        let bits = u16::from_le_bytes([decoded.pixels_f16[offset], decoded.pixels_f16[offset + 1]]);
        let value = f16_to_f32(bits);
        let display = match decoded.encoding {
            SourceEncoding::LinearSrgb => linear_to_display(value),
            SourceEncoding::GammaSrgb => value.clamp(0.0, 1.0),
        };
        u32::from((display * 255.0).round() as u8)
    };
    let mut out = Vec::with_capacity((eye.x1 - eye.x0) * (eye.y1 - eye.y0));
    for y in eye.y0..eye.y1 {
        for x in eye.x0..eye.x1 {
            let base = (y * width + x) * 8;
            let luma = channel(base) * 4899 + channel(base + 2) * 9617 + channel(base + 4) * 1868;
            out.push(((luma + 8192) >> 14) as u8);
        }
    }
    out
}

/// OpenCV-compatible `INTER_LINEAR` resize to the square ROI (no antialiasing, edge clamp).
fn resize_to_roi(gray: &[u8], width: usize, height: usize) -> Vec<u8> {
    let n = EYE_HIGHLIGHT_ROI;
    let axis = |dst: usize, src: usize| {
        let pos = ((dst as f32 + 0.5) * src as f32 / n as f32 - 0.5).max(0.0);
        let i0 = (pos.floor() as usize).min(src - 1);
        (i0, (i0 + 1).min(src - 1), pos - i0 as f32)
    };
    let xs: Vec<_> = (0..n).map(|x| axis(x, width)).collect();
    let mut out = Vec::with_capacity(n * n);
    for y in 0..n {
        let (y0, y1, fy) = axis(y, height);
        for &(x0, x1, fx) in &xs {
            let at = |yy: usize, xx: usize| f32::from(gray[yy * width + xx]);
            let top = at(y0, x0) + (at(y0, x1) - at(y0, x0)) * fx;
            let bottom = at(y1, x0) + (at(y1, x1) - at(y1, x0)) * fx;
            out.push((top + (bottom - top) * fy).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// Grayscale reconstruction by dilation (Vincent hybrid raster / anti-raster / FIFO, 8-neighbour).
/// `marker <= mask` everywhere; the one-pixel frame is never modified.
fn reconstruct_by_dilation(marker: &mut [u8], mask: &[u8], side: usize) {
    let at = |y: usize, x: usize| y * side + x;
    for y in 1..side - 1 {
        for x in 1..side - 1 {
            let i = at(y, x);
            let v = marker[i]
                .max(marker[i - side - 1])
                .max(marker[i - side])
                .max(marker[i - side + 1])
                .max(marker[i - 1]);
            marker[i] = v.min(mask[i]);
        }
    }
    let mut queue = VecDeque::new();
    for y in (1..side - 1).rev() {
        for x in (1..side - 1).rev() {
            let i = at(y, x);
            let v = marker[i]
                .max(marker[i + 1])
                .max(marker[i + side - 1])
                .max(marker[i + side])
                .max(marker[i + side + 1]);
            let value = v.min(mask[i]);
            marker[i] = value;
            let pending = |j: usize| marker[j] < value && marker[j] < mask[j];
            if pending(i + 1) || pending(i + side - 1) || pending(i + side) || pending(i + side + 1) {
                queue.push_back(i);
            }
        }
    }
    while let Some(i) = queue.pop_front() {
        let value = marker[i];
        let (y, x) = (i / side, i % side);
        for dy in 0..3 {
            for dx in 0..3 {
                let (ny, nx) = (y + dy - 1, x + dx - 1);
                if (dy, dx) == (1, 1) || ny == 0 || nx == 0 || ny >= side - 1 || nx >= side - 1 {
                    continue;
                }
                let j = at(ny, nx);
                if marker[j] < value && marker[j] < mask[j] {
                    marker[j] = mask[j].min(value);
                    queue.push_back(j);
                }
            }
        }
    }
}

/// Triangular `(1..r+1..1)/(r+1)^2` blur with replicated borders (1-channel StackBlur).
fn stack_blur(plane: &[u8], side: usize) -> Vec<u8> {
    let kernel: Vec<u32> = (1..=BLUR_RADIUS as u32 + 1).chain((1..=BLUR_RADIUS as u32).rev()).collect();
    let divisor = (BLUR_RADIUS as u32 + 1).pow(2);
    let tap = |index: usize, delta: usize| (index + delta).saturating_sub(BLUR_RADIUS).min(side - 1);
    let mut horizontal = vec![0u32; side * side];
    for y in 0..side {
        for x in 0..side {
            horizontal[y * side + x] = kernel
                .iter()
                .enumerate()
                .map(|(k, w)| w * u32::from(plane[y * side + tap(x, k)]))
                .sum();
        }
    }
    let mut out = vec![0u8; side * side];
    for y in 0..side {
        for x in 0..side {
            let sum: u32 = kernel
                .iter()
                .enumerate()
                .map(|(k, w)| w * horizontal[tap(y, k) * side + x])
                .sum();
            out[y * side + x] = ((sum + divisor * divisor / 2) / (divisor * divisor)).min(255) as u8;
        }
    }
    out
}

/// One `200x200` feathered catchlight plane from an eye-crop gray image.
fn catchlight_mask(gray: &[u8], width: usize, height: usize) -> Vec<u8> {
    let roi = resize_to_roi(gray, width, height);
    let side = EYE_HIGHLIGHT_ROI + 2;
    let mut mask = vec![255u8; side * side];
    let mut marker = vec![255u8; side * side];
    for y in 0..EYE_HIGHLIGHT_ROI {
        for x in 0..EYE_HIGHLIGHT_ROI {
            mask[(y + 1) * side + x + 1] = roi[y * EYE_HIGHLIGHT_ROI + x];
            marker[(y + 1) * side + x + 1] = 0;
        }
    }
    reconstruct_by_dilation(&mut marker, &mask, side);
    let binary: Vec<u8> = (0..EYE_HIGHLIGHT_ROI * EYE_HIGHLIGHT_ROI)
        .map(|i| {
            let (y, x) = (i / EYE_HIGHLIGHT_ROI, i % EYE_HIGHLIGHT_ROI);
            let diff = i32::from(roi[i]) - i32::from(marker[(y + 1) * side + x + 1]);
            if diff >= MASK_THRESHOLD { 255 } else { 0 }
        })
        .collect();
    stack_blur(&binary, EYE_HIGHLIGHT_ROI)
}

fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Estimate iris center and radius in full-source pixels from the semantic bank (falling back to
/// the pupil landmark when iris coverage is sparse).
fn iris_disc_params(
    eye: EyeBox,
    landmarks: &[[f32; 2]],
    side: usize,
    slot: usize,
    eye_len: f32,
    analysis: &PhotoAnalysis,
    width: usize,
    height: usize,
) -> (f32, f32, f32) {
    let pupil_lm = landmarks[if side == 0 { 38 } else { 88 }];
    let fallback = (pupil_lm[0], pupil_lm[1], eye_len * 0.23);
    let Some(bank) = analysis.local_tone_bank.as_deref() else {
        return fallback;
    };
    let (pw, ph) = (analysis.proxy_width as usize, analysis.proxy_height as usize);
    let stride = LocalToneSemantic::BANK_STRIDE;
    if pw == 0 || ph == 0 || bank.len() != pw * ph * stride || slot >= LocalToneSemantic::PERSON_SLOTS {
        return fallback;
    }
    let ch = slot * LocalToneSemantic::SEMANTICS_PER_SLOT + LocalToneSemantic::Iris as usize;
    let sx = width as f32 / pw as f32;
    let sy = height as f32 / ph as f32;
    let px0 = ((eye.x0 as f32 / sx).floor().max(0.0) as usize).min(pw - 1);
    let py0 = ((eye.y0 as f32 / sy).floor().max(0.0) as usize).min(ph - 1);
    let px1 = ((eye.x1 as f32 / sx).ceil().max(0.0) as usize).clamp(px0 + 1, pw);
    let py1 = ((eye.y1 as f32 / sy).ceil().max(0.0) as usize).clamp(py0 + 1, ph);

    let (mut sum_x, mut sum_y, mut count) = (0.0f64, 0.0f64, 0usize);
    let (mut min_x, mut max_x) = (usize::MAX, 0usize);
    let (mut min_y, mut max_y) = (usize::MAX, 0usize);
    for py in py0..py1 {
        let row = py * pw;
        for px in px0..px1 {
            if bank[(row + px) * stride + ch] > 115 {
                sum_x += px as f64;
                sum_y += py as f64;
                count += 1;
                min_x = min_x.min(px);
                max_x = max_x.max(px);
                min_y = min_y.min(py);
                max_y = max_y.max(py);
            }
        }
    }
    if count < 4 {
        return fallback;
    }
    let pcx = (sum_x as f32 / count as f32 + 0.5) * sx;
    let pcy = (sum_y as f32 / count as f32 + 0.5) * sy;
    let rad_x = 0.5 * ((max_x - min_x + 1) as f32 * sx);
    let rad_y = 0.5 * ((max_y - min_y + 1) as f32 * sy);
    let iris_rad = rad_x.min(rad_y * 1.15).max(eye_len * 0.20);
    (pcx, pcy, iris_rad)
}

/// Pack `200x200` `RGBA8` per-eye masks:
/// `R` = catchlight, `G` = soft almond aperture feather, `B` = radial iris disc, `A` = aperture gate.
#[allow(clippy::too_many_arguments)]
fn pack_eye_roi_rgba(
    catchlight: &[u8],
    eye: EyeBox,
    landmarks: &[[f32; 2]],
    side: usize,
    slot: usize,
    analysis: &PhotoAnalysis,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let p_outer = landmarks[if side == 0 { 35 } else { 93 }];
    let p_inner = landmarks[if side == 0 { 39 } else { 89 }];
    let p_top = landmarks[if side == 0 { 40 } else { 94 }];
    let p_bot = landmarks[if side == 0 { 33 } else { 87 }];
    let eye_center = [0.5 * (p_outer[0] + p_inner[0]), 0.5 * (p_outer[1] + p_inner[1])];
    let axis_x = if side == 0 {
        [p_inner[0] - p_outer[0], p_inner[1] - p_outer[1]]
    } else {
        [p_outer[0] - p_inner[0], p_outer[1] - p_inner[1]]
    };
    let eye_len = axis_x[0].hypot(axis_x[1]).max(4.0);
    let ux = [axis_x[0] / eye_len, axis_x[1] / eye_len];
    let mut uy = [-ux[1], ux[0]];
    if (p_bot[0] - p_top[0]) * uy[0] + (p_bot[1] - p_top[1]) * uy[1] < 0.0 {
        uy = [-uy[0], -uy[1]];
    }
    let lid_span = ((p_bot[0] - p_top[0]) * uy[0] + (p_bot[1] - p_top[1]) * uy[1]).abs();
    let half_w = (eye_len * 1.08) * 0.5;
    let half_h = (lid_span * 1.15).max(eye_len * 0.28) * 0.5;
    let mid_y = [0.5 * (p_top[0] + p_bot[0]), 0.5 * (p_top[1] + p_bot[1])];
    let shift = (mid_y[0] - eye_center[0]) * uy[0] + (mid_y[1] - eye_center[1]) * uy[1];
    let c_eye = [eye_center[0] + uy[0] * shift, eye_center[1] + uy[1] * shift];

    let (pcx, pcy, iris_rad) =
        iris_disc_params(eye, landmarks, side, slot, eye_len, analysis, width, height);
    let inv_iris = 1.0 / iris_rad.max(1.0);

    let n = EYE_HIGHLIGHT_ROI;
    let step_x = (eye.x1 - eye.x0) as f32 / n as f32;
    let step_y = (eye.y1 - eye.y0) as f32 / n as f32;
    let mut out = Vec::with_capacity(n * n * EYE_HIGHLIGHT_CHANNELS);
    for gy in 0..n {
        let fy = eye.y0 as f32 + (gy as f32 + 0.5) * step_y;
        for gx in 0..n {
            let fx = eye.x0 as f32 + (gx as f32 + 0.5) * step_x;
            let dx = fx - c_eye[0];
            let dy = fy - c_eye[1];
            let u = (dx * ux[0] + dy * ux[1]) / half_w;
            let v = (dx * uy[0] + dy * uy[1]) / half_h;
            let v_lim = (1.0 - 0.36 * (u * u).min(1.0)).clamp(0.22, 1.0);
            let r_alm = (u.abs().powf(3.2) + (v.abs() / v_lim).powf(3.2)).powf(1.0 / 3.2);
            let h_g = 1.0 - smoothstep01((r_alm - 0.58) / (1.00 - 0.58));
            let h_r = 1.0 - smoothstep01((r_alm - 0.72) / (1.11 - 0.72));

            let dist = (fx - pcx).hypot(fy - pcy) * inv_iris;
            let n_r = if dist <= 0.55 {
                1.0
            } else if dist >= 1.42 {
                0.0
            } else {
                let s = 1.0 / (1.0 + ((dist - 1.0) * 7.2).exp());
                ((s - 0.046) / (1.0 - 0.046)).clamp(0.0, 1.0)
            };

            out.push(catchlight[gy * n + gx]);
            out.push((h_g * 255.0).round() as u8);
            out.push((n_r * 255.0).round() as u8);
            out.push((h_r * 255.0).round() as u8);
        }
    }
    out
}
