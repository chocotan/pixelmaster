//! Per-face High/Low Frequency (HLF) mask, ROI, and `state+0x318` detail-permission builder.
//!
//! Intersects the parser's face skin with each owner's contour, fine occlusion
//! masks and native 194-point landmarks to produce the following data.
//! - Per-face `FaceHlfRegion` (`1.125x` ROI, full-res ROI long side, single-face area %)
//! - Proxy-sized RGBA8 `hlf_face_mask`:
//!   - `R`: pure face skin mask eroded (`5x5`) and feathered (`7x7 BORDER_REFLECT_101`) in 384x384 canonical face space
//!   - `G`: `state+0x318` nose/brow/eye detail-permission (`255 - tri_blur_7(nose@128 | eyes@77)`)
//!   - `B`: 1-based owning face ID (`1..=PERSON_SLOTS`, `0` = none) for overlapping-ROI isolation
//!   - `A`: reserved (`0`)

use pm_ai::{analyzer::PhotoAnalysis, anatomy::lm194};
use pm_render_contract::semantics::{
    Bank, FaceHlfRegion, FineSemantic, HlfRegionKind, LocalToneSemantic, FACE_MASK_CHANNELS, FACE_PROTECTION,
    PERSON_SLOTS,
};

const CANONICAL_MASK_SIZE: usize = 384;
const STATE318_SIZE: usize = 512;
const STATE318_TRI_RADIUS: usize = 7;

/// Reference 13-point nose + inner-brow T-zone polygon in 194-landmark topology.
const NOSE_BROW_POLY_IDX: [usize; 13] = [5, 59, 62, 63, 64, 65, 58, 72, 71, 70, 69, 66, 14];
/// Reference radial expansion scales around each 8-point eye center (`18..26`, `36..44`).
const EYE_RADIAL_SCALES: [f32; 8] = [1.5, 2.5, 2.5, 2.5, 2.0, 2.0, 2.0, 2.0];

/// Build proxy-sized RGBA8 HLF face mask and per-face `FaceHlfRegion` metadata.
///
/// Returns `None` only when the analysis lacks a semantic mask bank (allowing legacy fallback).
/// When the bank exists but no face is selected/present, returns an empty `Vec<FaceHlfRegion>`
/// with a 1x1 zero mask so non-face photos perform zero HLF modification.
pub(crate) fn build_face_hlf_data(
    analysis: &PhotoAnalysis,
    bank: Bank<'_>,
    active_face: f32,
    decoded: Option<&pm_engine::DecodedImage>,
    makeup_protect: bool,
) -> Option<(u32, u32, Vec<u8>, Vec<FaceHlfRegion>)> {
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let sw = analysis.source_width as f32;
    let sh = analysis.source_height as f32;
    if pw == 0 || ph == 0 || sw <= 0.0 || sh <= 0.0 {
        return None;
    }

    let selected_slots: Vec<_> = analysis.slot_faces().into_iter()
        .take(bank.slots())
        .enumerate()
        .filter(|&(_, fi)| (fi as usize) < analysis.context.faces.len()
            && (active_face < 0.0 || fi == active_face as i32))
        .map(|(slot, fi)| (slot, fi as usize))
        .collect();

    if selected_slots.is_empty() {
        return Some((1, 1, vec![0, 255, 0, 0], Vec::new()));
    }

    let mut rgba = vec![0u8; pw * ph * FACE_MASK_CHANNELS];
    for pixel in rgba.chunks_exact_mut(FACE_MASK_CHANNELS) {
        pixel[1] = 255;
    }
    let mut regions = Vec::with_capacity(selected_slots.len().min(PERSON_SLOTS));
    let min_active_pixels = 32usize.min((pw * ph / 64).max(1));
    let clothes_all = super::union_mask(bank, pw, ph, &[LocalToneSemantic::Clothes]);
    let body_all = super::union_mask(bank, pw, ph, &[LocalToneSemantic::BodySkin]);
    let fine_masks: Vec<_> = analysis.fine_masks.iter().flatten().collect();
    let mp_proxy = makeup_protect
        .then(|| crate::retouch::makeup_protect::makeup_field(analysis, active_face, decoded));

    for (slot, face_idx) in selected_slots {
        if regions.len() >= PERSON_SLOTS {
            break;
        }
        let face = &analysis.context.faces[face_idx];
        let bx1 = source_to_proxy(face.bbox[0], analysis.source_width, analysis.proxy_width);
        let by1 = source_to_proxy(face.bbox[1], analysis.source_height, analysis.proxy_height);
        let bx2 = source_to_proxy(face.bbox[2], analysis.source_width, analysis.proxy_width);
        let by2 = source_to_proxy(face.bbox[3], analysis.source_height, analysis.proxy_height);
        let crop_side = (((bx2 - bx1).max(by2 - by1) * 1.6).round() as usize)
            .max(8)
            .min(pw)
            .min(ph);
        let fcx = 0.5 * (bx1 + bx2);
        let fcy = 0.5 * (by1 + by2);
        let crop_x0 = (fcx - crop_side as f32 * 0.5)
            .round()
            .clamp(0.0, (pw - crop_side) as f32) as usize;
        let crop_y0 = (fcy - crop_side as f32 * 0.5)
            .round()
            .clamp(0.0, (ph - crop_side) as f32) as usize;

        // The semantic bank includes both ears in FaceSkin. Recover the facial
        // outline and organ exclusions locally, before the canonical erosion.
        let [left, top, right, bottom] = bank.rect(slot);
        if left >= right || top >= bottom {
            continue;
        }
        let mut raw_crop = vec![0.0f32; crop_side * crop_side];
        let geometry = face_skin_support(
            analysis, face.landmarks_194.as_deref(), [crop_x0, crop_y0], crop_side, [bx2 - bx1, by2 - by1],
        );
        let mut any_raw = false;
        for py in crop_y0.max(top)..bottom.min(crop_y0 + crop_side) {
            let ly = py - crop_y0;
            for px in crop_x0.max(left)..right.min(crop_x0 + crop_side) {
                let lx = px - crop_x0;
                let idx = py * pw + px;
                let pixel = bank.slot(idx, slot);
                let face_skin = pixel[LocalToneSemantic::FaceSkin.as_usize()];
                // A portrait printed on the background can have both a valid
                // landmark contour and a skin parse. Require foreground support.
                if face_skin == 0
                    || geometry[ly * crop_side + lx] == 0
                    || bank.background(idx) >= 128
                    || analysis.hat_mask.as_ref().and_then(|m| m.get(idx)).is_some_and(|&v| v >= 128)
                {
                    continue;
                }
                let hair = pixel[LocalToneSemantic::Hair.as_usize()];
                let clothes = clothes_all[idx];
                let body_occl = body_all[idx];
                let mut prot = 0u8;
                for &sem in &FACE_PROTECTION {
                    prot = prot.max(pixel[sem.as_usize()]);
                }
                // An occluding hand can belong to someone other than the selected face.
                for fine in &fine_masks {
                    for part in [FineSemantic::LeftHand, FineSemantic::RightHand, FineSemantic::EyeGlasses] {
                        prot = prot.max(fine.sample(px as u32, py as u32, part));
                    }
                }
                let hand_cut = if body_occl > 48 { body_occl } else { 0 };
                let occ = prot.max(hair).max(clothes).max(hand_cut);
                let pure = (face_skin as f32 * (1.0 / 255.0))
                    * (1.0 - occ as f32 * (1.0 / 255.0));
                if pure > 0.0 {
                    raw_crop[ly * crop_side + lx] = pure.clamp(0.0, 1.0);
                    any_raw = true;
                }
            }
        }
        if !any_raw {
            continue;
        }

        // Canonical 384x384 erode(5x5 RECT) -> blur(7x7, BORDER_REFLECT_101).
        let canonical = resize_f32_to_u8(&raw_crop, crop_side, crop_side, CANONICAL_MASK_SIZE, CANONICAL_MASK_SIZE);
        let eroded = erode_rect_5x5(&canonical, CANONICAL_MASK_SIZE, CANONICAL_MASK_SIZE);
        let feathered = box_blur_reflect101(&eroded, CANONICAL_MASK_SIZE, CANONICAL_MASK_SIZE, 3);
        let mut pure_crop = resize_u8(&feathered, CANONICAL_MASK_SIZE, CANONICAL_MASK_SIZE, crop_side, crop_side);
        // The 7x7 blur extends beyond the 5x5 erosion. Do not let interpolation
        // re-open a protected pixel, including small eyes in group photographs.
        for (m, support) in pure_crop.iter_mut().zip(raw_crop) {
            *m = (*m).min((support * 255.).round() as u8);
        }
        let unguarded = mp_proxy.as_ref().map(|_| pure_crop.clone());
        if let Some(rgb_crop) = decoded.and_then(|d| {
            super::sample_decoded_srgb_f32_crop(d, pw, ph, crop_x0, crop_y0, crop_side, crop_side)
        }) {
            crate::retouch::refiners::face_skin_guard::attenuate_rgb_f32_mask_u8_for_paint(
                &rgb_crop,
                crop_side,
                crop_side,
                &mut pure_crop,
            );
        }
        if let (Some(mp), Some(raw)) = (mp_proxy.as_deref(), unguarded) {
            for ly in 0..crop_side {
                let py = crop_y0 + ly;
                for lx in 0..crop_side {
                    let px = crop_x0 + lx;
                    let w = mp[py * pw + px].clamp(0.0, 1.0);
                    if w > 1e-4 {
                        let slot_i = ly * crop_side + lx;
                        pure_crop[slot_i] = pure_crop[slot_i]
                            .min((f32::from(raw[slot_i]) * (1.0 - w)).round() as u8);
                    }
                }
            }
        }

        let (mut mx0, mut my0, mut mx1, mut my1, mut active_count) = (pw, ph, 0usize, 0usize, 0usize);
        for ly in 0..crop_side {
            let py = crop_y0 + ly;
            for lx in 0..crop_side {
                if pure_crop[ly * crop_side + lx] > 0 {
                    let px = crop_x0 + lx;
                    mx0 = mx0.min(px);
                    my0 = my0.min(py);
                    mx1 = mx1.max(px + 1);
                    my1 = my1.max(py + 1);
                    // Preserve the original minimum of clearly active samples.
                    active_count += usize::from(pure_crop[ly * crop_side + lx] > 10);
                }
            }
        }
        if active_count < min_active_pixels || mx1 <= mx0 || my1 <= my0 {
            continue;
        }

        // Expand the nonzero mask extent by 25 pixels in mask space, then
        // scale about its centre. Clip both ends independently at image edges.
        let bounds = |lo: usize, hi: usize, limit: usize| {
            let lo = lo.saturating_sub(25);
            let hi = (hi + 25).min(limit);
            let mid = (lo + hi) / 2;
            let span = (hi - lo) * 9 / 8;
            (mid.saturating_sub(span / 2), (mid + span.div_ceil(2)).min(limit))
        };
        let (rx0, rx1) = bounds(mx0, mx1, pw);
        let (ry0, ry1) = bounds(my0, my1, ph);

        let roi_norm = [
            rx0 as f32 / pw as f32,
            ry0 as f32 / ph as f32,
            rx1 as f32 / pw as f32,
            ry1 as f32 / ph as f32,
        ];
        let full_rw = ((roi_norm[2] - roi_norm[0]) * sw).round().max(1.0) as u32;
        let full_rh = ((roi_norm[3] - roi_norm[1]) * sh).round().max(1.0) as u32;
        let full_roi_side = full_rw.max(full_rh);
        let fw = (face.bbox[2] - face.bbox[0]).max(0.0);
        let fh = (face.bbox[3] - face.bbox[1]).max(0.0);
        let face_area_pct = (fw * fh * 100.0 / (sw * sh).max(1.0)).clamp(0.0, 100.0);
        let region = FaceHlfRegion {
            roi_norm,
            full_roi_side,
            face_area_pct,
            kind: HlfRegionKind::Face,
        };
        if !region.is_valid() {
            continue;
        }

        let srx = roi_norm[0] * sw;
        let sry = roi_norm[1] * sh;
        let srw = ((roi_norm[2] - roi_norm[0]) * sw).max(1.0);
        let srh = ((roi_norm[3] - roi_norm[1]) * sh).max(1.0);
        let perm_512 = face
            .landmarks_194
            .as_deref()
            .and_then(|lm| build_state318_512(lm, srx, sry, srw, srh));

        regions.push(region);
        let face_id = regions.len() as u8;

        let roi_w_f = (rx1 - rx0) as f32;
        let roi_h_f = (ry1 - ry0) as f32;
        let write_x0 = crop_x0.max(rx0);
        let write_y0 = crop_y0.max(ry0);
        let write_x1 = (crop_x0 + crop_side).min(rx1);
        let write_y1 = (crop_y0 + crop_side).min(ry1);
        for py in write_y0..write_y1 {
            let ly = py - crop_y0;
            let pv = ((py - ry0) as f32 + 0.5) * (STATE318_SIZE as f32 / roi_h_f) - 0.5;
            for px in write_x0..write_x1 {
                let lx = px - crop_x0;
                let pure_v = pure_crop[ly * crop_side + lx];
                if pure_v == 0 {
                    continue;
                }
                let out = (py * pw + px) * FACE_MASK_CHANNELS;
                if pure_v > rgba[out] {
                    let perm_v = match perm_512.as_deref() {
                        Some(p512) => {
                            let pu = ((px - rx0) as f32 + 0.5) * (STATE318_SIZE as f32 / roi_w_f) - 0.5;
                            sample_u8_bilinear(p512, STATE318_SIZE, STATE318_SIZE, pu, pv)
                        }
                        None => 255,
                    };
                    rgba[out] = pure_v;
                    rgba[out + 1] = perm_v;
                    rgba[out + 2] = face_id;
                    rgba[out + 3] = 0;
                }
            }
        }
    }

    if regions.is_empty() {
        return Some((1, 1, vec![0, 255, 0, 0], Vec::new()));
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba, regions))
}

#[inline]
fn source_to_proxy(value: f32, source: u32, proxy: u32) -> f32 {
    if source <= 1 || proxy <= 1 {
        0.0
    } else {
        value * (proxy - 1) as f32 / (source - 1) as f32
    }
}

/// The shared FaceSkin class includes ears and nostril openings. Apply the
/// geometric exclusions only when a full set of finite landmarks is available.
fn face_skin_support(
    analysis: &PhotoAnalysis,
    landmarks: Option<&[[f32; 2]]>,
    [crop_x0, crop_y0]: [usize; 2],
    crop_side: usize,
    [cw, ch]: [f32; 2],
) -> Vec<u8> {
    let mut geometry = vec![255; crop_side * crop_side];
    if let Some(lm) = landmarks
        .filter(|lm| lm.len() >= lm194::TOTAL && lm.iter().flatten().all(|v| v.is_finite()))
    {
        let local: Vec<_> = lm
            .iter()
            .map(|&[x, y]| {
                [
                    source_to_proxy(x, analysis.source_width, analysis.proxy_width)
                        - crop_x0 as f32,
                    source_to_proxy(y, analysis.source_height, analysis.proxy_height)
                        - crop_y0 as f32,
                ]
            })
            .collect();
        geometry.fill(0);
        fill_polygon_u8(
            &mut geometry,
            crop_side,
            crop_side,
            &local[lm194::OUTER_CONTOUR],
            255,
        );
        for hole in [lm194::LEFT_EYE, lm194::RIGHT_EYE, lm194::MOUTH_OUTER] {
            fill_polygon_u8(&mut geometry, crop_side, crop_side, &local[hole], 0);
        }
        // Eyebrow hairs extend beyond the sparse nine-point outline. Cover
        // the fringe by the diameter of the canonical feather support.
        let fringe = crop_side as f32 * 6. / CANONICAL_MASK_SIZE as f32;
        let [dx, dy] =
            std::array::from_fn(|i| local[lm194::RIGHT_PUPIL][i] - local[lm194::LEFT_PUPIL][i]);
        let unit = fringe / dx.hypot(dy).max(1.);
        for brow in [lm194::LEFT_BROW, lm194::RIGHT_BROW] {
            let envelope: Vec<_> = local[brow]
                .iter()
                .enumerate()
                .map(|(i, &[x, y])| {
                    let sign = if (1..=4).contains(&i) { -1. } else { 1. };
                    [x - sign * dy * unit, y + sign * dx * unit]
                })
                .collect();
            fill_polygon_u8(&mut geometry, crop_side, crop_side, &envelope, 0);
        }
        // The primary parser folds the nostril openings into Nose.
        // Keep the septum and tip under state318 rather than masking the
        // whole band between the two openings.
        for (wing, center) in [
            (
                lm194::NOSE_LEFT_NOSTRIL_OUTER,
                lm194::NOSE_LEFT_NOSTRIL_CENTER,
            ),
            (
                lm194::NOSE_RIGHT_NOSTRIL_OUTER,
                lm194::NOSE_RIGHT_NOSTRIL_CENTER,
            ),
        ] {
            let [x, y] = local[center];
            let [a, b] = local[wing];
            let mut hole = [[0.; 2]; 16];
            for (i, point) in hole.iter_mut().enumerate() {
                let angle = (i as f32 / 16.) * std::f32::consts::TAU;
                let (v, u) = angle.sin_cos();
                // Use the same 3% x 1.8% nostril core as the pore material.
                *point = [
                    0.5 * (x + a) + u * cw * 0.03,
                    0.5 * (y + b) + v * ch * 0.018,
                ];
            }
            fill_polygon_u8(&mut geometry, crop_side, crop_side, &hole, 0);
        }
    }
    geometry
}

/// Rasterize Reference nose/brow/eye detail-permission map on a `512x512` ROI canvas.
fn build_state318_512(
    lm: &[[f32; 2]],
    rx: f32,
    ry: f32,
    rw: f32,
    rh: f32,
) -> Option<Vec<u8>> {
    if lm.len() < 73 {
        return None;
    }
    let sx = STATE318_SIZE as f32 / rw.max(1.0);
    let sy = STATE318_SIZE as f32 / rh.max(1.0);
    let to_canvas = |p: [f32; 2]| -> Option<[f32; 2]> {
        (p[0].is_finite() && p[1].is_finite()).then_some([(p[0] - rx) * sx, (p[1] - ry) * sy])
    };

    let mut canvas = vec![0u8; STATE318_SIZE * STATE318_SIZE];

    // 1) 13-point nose + inner-brow T-zone polygon filled at 128 (~127.5 = 50% low-freq protection).
    let mut nose_poly = Vec::with_capacity(NOSE_BROW_POLY_IDX.len());
    for &idx in &NOSE_BROW_POLY_IDX {
        nose_poly.push(to_canvas(lm[idx])?);
    }
    fill_polygon_u8(&mut canvas, STATE318_SIZE, STATE318_SIZE, &nose_poly, 128);

    // 2) Left eye (18..26) & right eye (36..44) radially expanded around eye center filled at 77 (~76.5 = 30%).
    for start in [18usize, 36usize] {
        let mut ctr = [0.0f32; 2];
        for k in 0..8 {
            let p = lm[start + k];
            if !p[0].is_finite() || !p[1].is_finite() {
                return None;
            }
            ctr[0] += p[0] * 0.125;
            ctr[1] += p[1] * 0.125;
        }
        let mut eye_poly = Vec::with_capacity(8);
        for k in 0..8 {
            let p = lm[start + k];
            let s = EYE_RADIAL_SCALES[k];
            let exp = [ctr[0] + (p[0] - ctr[0]) * s, ctr[1] + (p[1] - ctr[1]) * s];
            eye_poly.push(to_canvas(exp)?);
        }
        fill_polygon_u8(&mut canvas, STATE318_SIZE, STATE318_SIZE, &eye_poly, 77);
    }

    let blurred = triangular_blur_2d_u8(&canvas, STATE318_SIZE, STATE318_SIZE, STATE318_TRI_RADIUS);
    Some(blurred.into_iter().map(|v| 255u8 - v).collect())
}

/// Even-odd scanline polygon rasterizer (handles concave nose/brow polygon cleanly).
pub(crate) fn fill_polygon_u8(buf: &mut [u8], w: usize, h: usize, poly: &[[f32; 2]], value: u8) {
    let n = poly.len();
    if n < 3 || w == 0 || h == 0 {
        return;
    }
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in poly {
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let y_start = min_y.floor().clamp(0.0, h as f32) as usize;
    let y_end = max_y.ceil().clamp(0.0, h as f32) as usize;
    let mut xs = Vec::with_capacity(n);
    for y in y_start..y_end {
        let yf = y as f32 + 0.5;
        xs.clear();
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            if (a[1] <= yf && b[1] > yf) || (b[1] <= yf && a[1] > yf) {
                let t = (yf - a[1]) / (b[1] - a[1]);
                xs.push(a[0] + t * (b[0] - a[0]));
            }
        }
        xs.sort_unstable_by(f32::total_cmp);
        let row = &mut buf[y * w..(y + 1) * w];
        for pair in xs.chunks_exact(2) {
            let x0 = (pair[0] - 0.5).ceil().max(0.0) as isize;
            let x1 = (pair[1] - 0.5).floor().min((w - 1) as f32) as isize;
            if x1 >= x0 {
                for x in (x0 as usize)..=(x1 as usize) {
                    row[x] = value;
                }
            }
        }
    }
}

/// Exact integer separable 2D triangular blur (`denom = (r + 1)^2`, edge clamp).
fn triangular_blur_2d_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = radius as isize;
    let denom = ((radius + 1) * (radius + 1)) as u32;
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let xi = x as isize;
            let mut sum = 0u32;
            for k in -r..=r {
                let qx = (xi + k).clamp(0, (w - 1) as isize) as usize;
                let wt = (r + 1 - k.abs()) as u32;
                sum += wt * u32::from(row[qx]);
            }
            out[x] = (sum / denom) as u8;
        }
    }
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let yi = y as isize;
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            let mut sum = 0u32;
            for k in -r..=r {
                let qy = (yi + k).clamp(0, (h - 1) as isize) as usize;
                let wt = (r + 1 - k.abs()) as u32;
                sum += wt * u32::from(tmp[qy * w + x]);
            }
            out[x] = (sum / denom) as u8;
        }
    }
    dst
}

/// Separable 5x5 rectangular morphological erosion matching OpenCV `cv::erode(MORPH_RECT, 5x5)`.
pub(crate) fn erode_rect_5x5(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let xi = x as isize;
            let mut m = 255u8;
            for dx in -2..=2isize {
                let qx = (xi + dx).clamp(0, (w - 1) as isize) as usize;
                m = m.min(row[qx]);
            }
            out[x] = m;
        }
    }
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let yi = y as isize;
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            let mut m = 255u8;
            for dy in -2..=2isize {
                let qy = (yi + dy).clamp(0, (h - 1) as isize) as usize;
                m = m.min(tmp[qy * w + x]);
            }
            out[x] = m;
        }
    }
    dst
}

#[inline]
fn reflect101(mut idx: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    loop {
        if idx < 0 {
            idx = -idx;
        } else if idx >= len {
            idx = 2 * len - 2 - idx;
        } else {
            return idx as usize;
        }
    }
}

/// Normalized square box filter with `BORDER_REFLECT_101`.
pub(crate) fn box_blur_reflect101(src: &[u8], w: usize, h: usize, radius: isize) -> Vec<u8> {
    let area = (2 * radius + 1).pow(2) as u32;
    let mut tmp = vec![0u32; w * h];
    let wi = w as isize;
    let hi = h as isize;
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let xi = x as isize;
            let mut sum = 0u32;
            for dx in -radius..=radius {
                sum += u32::from(row[reflect101(xi + dx, wi)]);
            }
            out[x] = sum;
        }
    }
    let mut dst = vec![0u8; w * h];
    for y in 0..h {
        let yi = y as isize;
        let out = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            let mut sum = 0u32;
            for dy in -radius..=radius {
                sum += tmp[reflect101(yi + dy, hi) * w + x];
            }
            out[x] = ((sum + area / 2) / area).min(255) as u8;
        }
    }
    dst
}

fn resize_f32_to_u8(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    let max_x = (sw - 1) as isize;
    let max_y = (sh - 1) as isize;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy_scale - 0.5;
        let y0 = fy.floor() as isize;
        let ty = fy - y0 as f32;
        let ry0 = y0.clamp(0, max_y) as usize;
        let ry1 = (y0 + 1).clamp(0, max_y) as usize;
        let row0 = &src[ry0 * sw..(ry0 + 1) * sw];
        let row1 = &src[ry1 * sw..(ry1 + 1) * sw];
        let out = &mut dst[y * dw..(y + 1) * dw];
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sx_scale - 0.5;
            let x0 = fx.floor() as isize;
            let tx = fx - x0 as f32;
            let rx0 = x0.clamp(0, max_x) as usize;
            let rx1 = (x0 + 1).clamp(0, max_x) as usize;
            let top = row0[rx0] + (row0[rx1] - row0[rx0]) * tx;
            let bot = row1[rx0] + (row1[rx1] - row1[rx0]) * tx;
            let val = top + (bot - top) * ty;
            out[x] = (val * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    dst
}

fn resize_u8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy_scale - 0.5;
        let out = &mut dst[y * dw..(y + 1) * dw];
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sx_scale - 0.5;
            out[x] = sample_u8_bilinear(src, sw, sh, fx, fy);
        }
    }
    dst
}

#[inline]
fn sample_u8_bilinear(src: &[u8], w: usize, h: usize, fx: f32, fy: f32) -> u8 {
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;
    let x0 = fx.floor() as isize;
    let y0 = fy.floor() as isize;
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let rx0 = x0.clamp(0, max_x) as usize;
    let rx1 = (x0 + 1).clamp(0, max_x) as usize;
    let ry0 = y0.clamp(0, max_y) as usize;
    let ry1 = (y0 + 1).clamp(0, max_y) as usize;
    let a = src[ry0 * w + rx0] as f32;
    let b = src[ry0 * w + rx1] as f32;
    let c = src[ry1 * w + rx0] as f32;
    let d = src[ry1 * w + rx1] as f32;
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8
}
