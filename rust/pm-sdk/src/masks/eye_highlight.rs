//! Per-eye catchlight (眼神光) masks for `eye_bright`.
//!
//! For every analysed eye the source is cropped to the native `lm194` eye box (falling back
//! to 106-point compatibility landmarks only on synthetic fixtures), converted to gray, resized
//! to a fixed `200x200` ROI and reconstructed by grayscale dilation from a `255` border
//! (Vincent hybrid algorithm). Pixels that stay `>= 8` above their reconstruction
//! (`MASK_THRESHOLD`) are peaks enclosed by a darker ring, i.e. catchlights; the binary mask is
//! feathered with a radius-3 triangular StackBlur. The result is independent of
//! image resolution, so preview and tiled export share one catchlight geometry.

use std::collections::VecDeque;

use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::anatomy::{lm106, lm194};
use pm_ai::Face;
use pm_engine::DecodedImage;
use pm_render_contract::eye_highlight::{
    EyeHighlightBank, SilkwormEyeCurve, EYE_HIGHLIGHT_CHANNELS, EYE_HIGHLIGHT_MASK_BYTES,
    EYE_HIGHLIGHT_MAX_EYES, EYE_HIGHLIGHT_ROI,
};
use pm_render_contract::semantics::LocalToneSemantic;
use pm_render_contract::SourceEncoding;

/// Legacy 106-point fallback eye contours (only used when synthetic test fixtures omit `landmarks_194`).
const LM106_LEFT_EYE_CONTOUR: [usize; 8] = [35, 41, 40, 42, 39, 37, 33, 36];
const LM106_RIGHT_EYE_CONTOUR: [usize; 8] = [89, 95, 94, 96, 93, 91, 87, 90];
/// Margins for the legacy 106-point compatibility crop.
const MARGIN_X: f32 = 0.25;
const MARGIN_Y: f32 = 0.65;
const MASK_THRESHOLD: i32 = 8;
const BLUR_RADIUS: usize = 3;

#[derive(Clone, Copy, Debug)]
struct EyeAnchors {
    contour: [[f32; 2]; 8],
    /// Lower-eyelid contour `[outer, lower_outer, bottom, lower_inner, inner]`.
    lower_lid: [[f32; 2]; 5],
    outer: [f32; 2],
    inner: [f32; 2],
    top: [f32; 2],
    bot: [f32; 2],
    pupil: [f32; 2],
}

fn eye_anchors_for_face(face: &Face) -> Option<[EyeAnchors; 2]> {
    if let Some(lm) = face
        .landmarks_194
        .as_deref()
        .filter(|p| p.len() >= lm194::BASE_142)
    {
        let left = EyeAnchors {
            contour: std::array::from_fn(|i| lm[lm194::LEFT_EYE.start + i]),
            lower_lid: [lm[18], lm[25], lm[24], lm[23], lm[22]],
            outer: lm[lm194::LEFT_EYE_OUTER],
            inner: lm[lm194::LEFT_EYE_INNER],
            top: lm[lm194::LEFT_EYE_TOP],
            bot: lm[lm194::LEFT_EYE_BOTTOM],
            pupil: lm[lm194::LEFT_PUPIL],
        };
        let right = EyeAnchors {
            contour: std::array::from_fn(|i| lm[lm194::RIGHT_EYE.start + i]),
            lower_lid: [lm[36], lm[43], lm[42], lm[41], lm[40]],
            outer: lm[lm194::RIGHT_EYE_OUTER],
            inner: lm[lm194::RIGHT_EYE_INNER],
            top: lm[lm194::RIGHT_EYE_TOP],
            bot: lm[lm194::RIGHT_EYE_BOTTOM],
            pupil: lm[lm194::RIGHT_PUPIL],
        };
        return Some([left, right]);
    }
    if face.landmarks.len() == lm106::COUNT {
        let lm = &face.landmarks;
        let left = EyeAnchors {
            contour: LM106_LEFT_EYE_CONTOUR.map(|i| lm[i]),
            lower_lid: [lm[35], lm[36], lm[33], lm[37], lm[39]],
            outer: lm[lm106::LEFT_EYE_OUTER],
            inner: lm[lm106::LEFT_EYE_INNER],
            top: lm[lm106::LEFT_EYE_TOP],
            bot: lm[lm106::LEFT_EYE_BOTTOM],
            pupil: lm[lm106::LEFT_EYE_PUPIL],
        };
        let right = EyeAnchors {
            contour: LM106_RIGHT_EYE_CONTOUR.map(|i| lm[i]),
            lower_lid: [lm[93], lm[91], lm[87], lm[90], lm[89]],
            outer: lm[lm106::RIGHT_EYE_OUTER],
            inner: lm[lm106::RIGHT_EYE_INNER],
            top: lm[lm106::RIGHT_EYE_TOP],
            bot: lm[lm106::RIGHT_EYE_BOTTOM],
            pupil: lm[lm106::RIGHT_EYE_PUPIL],
        };
        return Some([left, right]);
    }
    None
}

/// Fit an anatomical least-squares quadratic lower-lash curve `v_lash(u) = a0 + a1*u + a2*u^2`
/// across `[outer, lower_outer, bottom, lower_inner, inner]` with `eye_height` clamped to
/// `[0.22, 0.48] * eye_width` so pretarsal `silkworm` stays tight and anatomically proportioned.
fn fit_silkworm_curve(
    anchors: &EyeAnchors,
    src_w: usize,
    src_h: usize,
    owner: u8,
) -> Option<SilkwormEyeCurve> {
    if src_w == 0 || src_h == 0 {
        return None;
    }
    if !anchors
        .lower_lid
        .iter()
        .chain([&anchors.top, &anchors.bot])
        .all(|p| p[0].is_finite() && p[1].is_finite())
    {
        return None;
    }
    let p_outer = anchors.lower_lid[0];
    let p_inner = anchors.lower_lid[4];
    let dx = p_inner[0] - p_outer[0];
    let dy = p_inner[1] - p_outer[1];
    let eye_width = dx.hypot(dy);
    if eye_width < 4.0 {
        return None;
    }
    let ux = [dx / eye_width, dy / eye_width];
    let mut uy = [-ux[1], ux[0]];
    if (anchors.bot[0] - anchors.top[0]) * uy[0] + (anchors.bot[1] - anchors.top[1]) * uy[1] < 0.0 {
        uy = [-uy[0], -uy[1]];
    }
    let raw_eye_height = (anchors.bot[0] - anchors.top[0]).hypot(anchors.bot[1] - anchors.top[1]);
    let eye_height = raw_eye_height.clamp(0.22 * eye_width, 0.48 * eye_width);
    let aspect = eye_height / eye_width;
    let cx = 0.5 * (p_outer[0] + p_inner[0]) + 0.5;
    let cy = 0.5 * (p_outer[1] + p_inner[1]) + 0.5;

    // Project 5 lower-eyelid points into local `(u, v)` and solve 3x3 normal equations.
    let mut s = [0.0f64; 5]; // sum u^0 .. u^4
    let mut b = [0.0f64; 3]; // sum v * u^0 .. u^2
    let mut v_bot = 0.0f64;
    for (idx, p) in anchors.lower_lid.iter().enumerate() {
        let rx = f64::from(p[0] + 0.5 - cx);
        let ry = f64::from(p[1] + 0.5 - cy);
        let u = (rx * f64::from(ux[0]) + ry * f64::from(ux[1])) / f64::from(eye_width);
        let v = (rx * f64::from(uy[0]) + ry * f64::from(uy[1])) / f64::from(eye_height);
        if idx == 2 {
            v_bot = v;
        }
        let u2 = u * u;
        s[0] += 1.0;
        s[1] += u;
        s[2] += u2;
        s[3] += u2 * u;
        s[4] += u2 * u2;
        b[0] += v;
        b[1] += v * u;
        b[2] += v * u2;
    }
    let det3 = |m: [[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let a = [
        [s[0], s[1], s[2]],
        [s[1], s[2], s[3]],
        [s[2], s[3], s[4]],
    ];
    let det = det3(a);
    let quad = if det.abs() > 1e-10 {
        let a0 = det3([[b[0], a[0][1], a[0][2]], [b[1], a[1][1], a[1][2]], [b[2], a[2][1], a[2][2]]]) / det;
        let a1 = det3([[a[0][0], b[0], a[0][2]], [a[1][0], b[1], a[1][2]], [a[2][0], b[2], a[2][2]]]) / det;
        let a2 = det3([[a[0][0], a[0][1], b[0]], [a[1][0], a[1][1], b[1]], [a[2][0], a[2][1], b[2]]]) / det;
        [a0 as f32, a1 as f32, a2 as f32]
    } else {
        [v_bot as f32, 0.0, 0.0]
    };

    let curve = SilkwormEyeCurve {
        center_uv: [cx / src_w as f32, cy / src_h as f32],
        ux_uv: [ux[0] * src_w as f32 / eye_width, ux[1] * src_h as f32 / eye_width],
        uy_uv: [uy[0] * src_w as f32 / eye_height, uy[1] * src_h as f32 / eye_height],
        quad,
        aspect,
        owner,
    };
    curve.is_valid().then_some(curve)
}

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
    let mut owners = Vec::new();
    let mut silkworm_curves = Vec::new();
    'slots: for (slot, face_index) in analysis.slot_faces().into_iter().enumerate() {
        let Some(face) = usize::try_from(face_index).ok().and_then(|i| analysis.context.faces.get(i))
        else {
            continue;
        };
        let Some(eyes) = eye_anchors_for_face(face) else {
            continue;
        };
        for (side, anchors) in eyes.into_iter().enumerate() {
            if rects.len() == EYE_HIGHLIGHT_MAX_EYES {
                break 'slots;
            }
            if let Some(curve) = fit_silkworm_curve(&anchors, width, height, slot as u8) {
                silkworm_curves.push(curve);
            }
            let Some(eye) = highlight_box(face, &anchors, side, width, height) else {
                continue;
            };
            let gray = gray_roi(decoded, eye);
            let catchlight = catchlight_mask(&gray, eye.x1 - eye.x0, eye.y1 - eye.y0);
            let packed = pack_eye_roi_rgba(
                &catchlight,
                &gray,
                eye,
                &anchors,
                side,
                slot,
                analysis,
                width,
                height,
            );
            masks.extend(packed);
            owners.push(slot as u8);
            rects.push([
                eye.x0 as f32 / width as f32,
                eye.y0 as f32 / height as f32,
                eye.x1 as f32 / width as f32,
                eye.y1 as f32 / height as f32,
            ]);
        }
    }
    if rects.is_empty() && silkworm_curves.is_empty() {
        return None;
    }
    debug_assert_eq!(masks.len(), rects.len() * EYE_HIGHLIGHT_MASK_BYTES);
    EyeHighlightBank::with_owners(rects, owners, masks)
        .and_then(|b| b.with_silkworm_curves(silkworm_curves))
        .ok()
}

/// Reconstruction is seeded from the crop boundary. Include the lower brow,
/// bridge and cheek supports so a bright pixel at the lash line can be enclosed.
fn highlight_box(
    face: &Face,
    anchors: &EyeAnchors,
    side: usize,
    width: usize,
    height: usize,
) -> Option<EyeBox> {
    let Some(lm) = face.landmarks_194.as_deref().filter(|p| p.len() >= lm194::BASE_142) else {
        return compatibility_eye_box(&anchors.contour, width, height);
    };
    let (brow, temple, nose) = if side == 0 {
        (&lm[lm194::LEFT_BROW], [109, 110, 111, 112], lm[60])
    } else {
        (&lm[lm194::RIGHT_BROW], [141, 140, 139, 138], lm[67])
    };
    let mid = |a: [f32; 2], b: [f32; 2]| [0, 1].map(|i| (a[i] + b[i]) * 0.5);
    let a = mid(brow[4], brow[5]);
    let center = mid(mid(brow[3], brow[6]), a);
    let brow_tip = [0, 1].map(|i| a[i] + 0.5 * (a[i] - center[i]));
    // Shift the temple supports one knot towards the cheek on foreshortened faces.
    let distance = |i: usize| {
        let x = lm[i][0] - anchors.outer[0];
        let y = lm[i][1] - anchors.outer[1];
        (x * x + y * y).sqrt()
    };
    let norm = distance(temple[1]);
    let shift = usize::from(norm > 0. && distance(temple[0]) / norm >= 1.5);
    let lateral = mid(anchors.outer, lm[temple[shift]]);
    let cheek = lm[temple[shift + 2]];
    // The five internal points lie on this chord. Its first point and the
    // nasal endpoint bound the remainder.
    let first = [0, 1].map(|i| cheek[i] + (nose[i] - cheek[i]) / 6.);
    let supports = [brow[0], brow_tip, lm[lm194::NOSE_BRIDGE_TOP], nose, lateral, first];
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for point in supports.iter().chain(&brow[5..]).chain(&anchors.contour) {
        for i in 0..2 {
            if !point[i].is_finite() {
                return None;
            }
            lo[i] = lo[i].min(point[i]);
            hi[i] = hi[i].max(point[i]);
        }
    }
    let pixel = |v: f32, limit: usize| (v.round() as usize).min(limit - 1);
    let (x0, x1) = (pixel(lo[0], width), pixel(hi[0], width));
    let (y0, y1) = (pixel(lo[1], height), pixel(hi[1], height));
    (x1 - x0 > 5 && y1 - y0 > 5).then_some(EyeBox { x0, y0, x1, y1 })
}

fn compatibility_eye_box(contour: &[[f32; 2]; 8], width: usize, height: usize) -> Option<EyeBox> {
    if !contour.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return None;
    }
    let fold = |pick: fn(f32, f32) -> f32, init: f32, axis: usize| {
        contour.iter().map(|p| p[axis]).fold(init, pick)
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
            let luma = channel(base) * 9798 + channel(base + 2) * 19235 + channel(base + 4) * 3735;
            out.push(((luma + 16384) >> 15) as u8);
        }
    }
    out
}

/// OpenCV-compatible `INTER_LINEAR` resize to the square ROI (no antialiasing, edge clamp).
fn resize_to_roi(gray: &[u8], width: usize, height: usize) -> Vec<u8> {
    let n = EYE_HIGHLIGHT_ROI;
    // A one-byte difference can connect a peak to the border or cross MASK_THRESHOLD.
    // Use the same 11-bit weights and vertical truncation as the RGB8 detector resize.
    let axis = |dst: usize, src: usize| {
        let pos = (((dst as f64 + 0.5) * src as f64 / n as f64 - 0.5) as f32)
            .clamp(0.0, (src - 1) as f32);
        let i0 = pos as usize;
        let weight = (pos.fract() * 2048.0).round_ties_even() as u32;
        (i0, (i0 + 1).min(src - 1), weight)
    };
    let xs: Vec<_> = (0..n).map(|x| axis(x, width)).collect();
    let mut out = Vec::with_capacity(n * n);
    for y in 0..n {
        let (y0, y1, fy) = axis(y, height);
        for &(x0, x1, fx) in &xs {
            let row = |yy: usize| {
                let a = u32::from(gray[yy * width + x0]);
                let b = u32::from(gray[yy * width + x1]);
                (a * (2048 - fx) + b * fx) >> 4
            };
            let top = (row(y0) * (2048 - fy)) >> 16;
            let bottom = (row(y1) * fy) >> 16;
            out.push(((top + bottom + 2) >> 2) as u8);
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

/// Triangular blur with replicated borders. Each pass stores a truncated byte,
/// so rounding a two-dimensional sum at the end biases the catchlight edge.
fn stack_blur(plane: &[u8], side: usize) -> Vec<u8> {
    let kernel: Vec<u32> = (1..=BLUR_RADIUS as u32 + 1).chain((1..=BLUR_RADIUS as u32).rev()).collect();
    let divisor = (BLUR_RADIUS as u32 + 1).pow(2);
    let tap = |index: usize, delta: usize| (index + delta).saturating_sub(BLUR_RADIUS).min(side - 1);
    let mut horizontal = vec![0u8; side * side];
    for y in 0..side {
        for x in 0..side {
            let sum: u32 = kernel
                .iter()
                .enumerate()
                .map(|(k, w)| w * u32::from(plane[y * side + tap(x, k)]))
                .sum();
            horizontal[y * side + x] = (sum / divisor) as u8;
        }
    }
    let mut out = vec![0u8; side * side];
    for y in 0..side {
        for x in 0..side {
            let sum: u32 = kernel
                .iter()
                .enumerate()
                .map(|(k, w)| w * u32::from(horizontal[tap(y, k) * side + x]))
                .sum();
            out[y * side + x] = (sum / divisor) as u8;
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
    pupil_lm: [f32; 2],
    slot: usize,
    eye_len: f32,
    analysis: &PhotoAnalysis,
    width: usize,
    height: usize,
) -> (f32, f32, f32) {
    // Landmark coordinates index pixel centers; the ROI grid measures from the pixel edge.
    let fallback = (pupil_lm[0] + 0.5, pupil_lm[1] + 0.5, eye_len * 0.23);
    let Some(bank) = super::semantic_bank(analysis) else {
        return fallback;
    };
    let (pw, ph) = (analysis.proxy_width as usize, analysis.proxy_height as usize);
    if slot >= bank.slots() {
        return fallback;
    }
    let sx = width as f32 / pw as f32;
    let sy = height as f32 / ph as f32;
    // Fit at source pixel centers. Rounding a small iris to the proxy grid can shift
    // the limbal edge by several output pixels.
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut count = 0usize;
    let mut bounds = [eye.x1, eye.y1, eye.x0, eye.y0];
    let axis = |p: usize, scale: f32, len: usize| {
        let v = ((p as f32 + 0.5) / scale - 0.5).clamp(0.0, (len - 1) as f32);
        (v as usize, (v as usize + 1).min(len - 1), v.fract())
    };
    let xs: Vec<_> = (eye.x0..eye.x1).map(|x| axis(x, sx, pw)).collect();
    let iris = |x, y| f32::from(bank.slot(y * pw + x, slot)[LocalToneSemantic::Iris.as_usize()]);
    for py in eye.y0..eye.y1 {
        let (y0, y1, ty) = axis(py, sy, ph);
        for (px, &(x0, x1, tx)) in (eye.x0..eye.x1).zip(&xs) {
            let row = |y| iris(x0, y) * (1.0 - tx) + iris(x1, y) * tx;
            if row(y0) * (1.0 - ty) + row(y1) * ty > 0.45 * 255.0 {
                sum_x += px as f64;
                sum_y += py as f64;
                count += 1;
                bounds[0] = bounds[0].min(px);
                bounds[1] = bounds[1].min(py);
                bounds[2] = bounds[2].max(px);
                bounds[3] = bounds[3].max(py);
            }
        }
    }
    if count < 12 {
        return fallback;
    }
    let pcx = sum_x as f32 / count as f32 + 0.5;
    let pcy = sum_y as f32 / count as f32 + 0.5;
    let rad_x = 0.5 * (bounds[2] - bounds[0] + 1) as f32;
    let rad_y = 0.5 * (bounds[3] - bounds[1] + 1) as f32;
    let iris_rad = rad_x.min(rad_y * 1.15).max(eye_len * 0.20);
    (pcx, pcy, iris_rad)
}

/// Pack `200x200` `RGBA8` per-eye masks:
/// `R` = catchlight, `G` = soft almond aperture feather, `B` = radial iris disc, `A` = aperture gate.
#[allow(clippy::too_many_arguments)]
fn pack_eye_roi_rgba(
    catchlight: &[u8],
    gray: &[u8],
    eye: EyeBox,
    anchors: &EyeAnchors,
    side: usize,
    slot: usize,
    analysis: &PhotoAnalysis,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let p_outer = anchors.outer;
    let p_inner = anchors.inner;
    let p_top = anchors.top;
    let p_bot = anchors.bot;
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
    let c_eye = [eye_center[0] + uy[0] * shift + 0.5, eye_center[1] + uy[1] * shift + 0.5];

    let (pcx, pcy, iris_rad) =
        iris_disc_params(eye, anchors.pupil, slot, eye_len, analysis, width, height);
    let proxy_scale = analysis.proxy_width.max(1) as f32 / width as f32;
    let small = 1.0 - smoothstep01((eye_len * proxy_scale - 12.0) / 16.0);
    // Preserve bright reflections; only compensate for proxy expansion on darker irises.
    let peak = f32::from(gray.iter().copied().max().unwrap_or(0));
    let inset = 0.33 * small * (1.0 - smoothstep01((peak - 220.0) / 35.0));
    let inv_iris = 1.0 / (iris_rad - inset / proxy_scale).max(1.0);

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
            // The inner corner sits lower: the half-weight contour reaches ~0.67
            // on the upper nasal diagonal versus ~0.82 on the temporal side.
            let nasal = (if side == 0 { u } else { -u }).max(0.0);
            // On a short lid the upper contour otherwise drops almost a full proxy row.
            let upper = smoothstep01(-v) * small;
            let r_alm = u.hypot((v - 0.30 * nasal) * (1.0 - 0.15 * upper));
            let h_g = 1.0 - smoothstep01((r_alm - 0.60) / 0.44);
            let h_r = 1.0 - smoothstep01((r_alm - 0.72) / (1.11 - 0.72));

            let dist = (fx - pcx).hypot(fy - pcy) * inv_iris;
            // Quintic feather: ~90/50/10% at 0.8/1.0/1.2 radii. The shader's
            // catchlight cutoff at 0.5 must coincide with the fitted iris radius.
            let t = ((1.4 - dist) / 0.8).clamp(0.0, 1.0);
            let n_r = t * t * t * (t * (6.0 * t - 15.0) + 10.0);

            out.push(catchlight[gy * n + gx]);
            out.push((h_g * 255.0).round() as u8);
            out.push((n_r * 255.0).round() as u8);
            out.push((h_r * 255.0).round() as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_silkworm_curve_clamps_eye_height_and_tracks_lower_eyelid() {
        let anchors = EyeAnchors {
            contour: [[0.0; 2]; 8],
            lower_lid: [
                [40.0, 50.0], // outer
                [50.0, 55.0], // lower_outer
                [60.0, 57.0], // bottom
                [70.0, 55.0], // lower_inner
                [80.0, 50.0], // inner
            ],
            outer: [40.0, 50.0],
            inner: [80.0, 50.0],
            top: [60.0, 43.0],
            bot: [60.0, 57.0], // eye_width=40, raw eye_height=14 => aspect=0.35 in [0.22, 0.48]
            pupil: [60.0, 50.0],
        };
        let c = fit_silkworm_curve(&anchors, 200, 200, 0).unwrap();
        assert!((c.aspect - 0.35).abs() < 1e-4);
        // Evaluate at bottom center (60.5, 57.5) => u=0, v_lash should match v closely.
        let du = 60.5 / 200.0 - c.center_uv[0];
        let dv = 57.5 / 200.0 - c.center_uv[1];
        let u = du * c.ux_uv[0] + dv * c.ux_uv[1];
        let v = du * c.uy_uv[0] + dv * c.uy_uv[1];
        let v_lash = c.quad[0] + u * (c.quad[1] + c.quad[2] * u);
        assert!(u.abs() < 1e-4 && (v - v_lash).abs() < 0.08, "u={u} v={v} v_lash={v_lash}");

        // Narrow squinted eye must clamp aspect >= 0.22; overly tall eye must clamp <= 0.48.
        let mut narrow = anchors;
        narrow.top = [60.0, 49.0];
        narrow.bot = [60.0, 51.0];
        let c_narrow = fit_silkworm_curve(&narrow, 200, 200, 0).unwrap();
        assert!((c_narrow.aspect - 0.22).abs() < 1e-4);

        let mut tall = anchors;
        tall.top = [60.0, 30.0];
        tall.bot = [60.0, 70.0];
        let c_tall = fit_silkworm_curve(&tall, 200, 200, 0).unwrap();
        assert!((c_tall.aspect - 0.48).abs() < 1e-4);
    }
}
