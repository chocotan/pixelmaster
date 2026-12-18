//! Interactive brush/invert/preview mask editing, passerby mask composition,
//! and semantic subject-protection mask derivation & dilation.

use anyhow::Result;
use image::GrayImage;
use pm_ai::{
    analyzer::PhotoAnalysis,
    body_parser::{
        LocalToneSemantic, LOCAL_TONE_CHANNELS, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS,
    },
    inpaint::dilate_disk_mask,
    passerby::combine_passerby_masks,
};

use super::crop::{paint_polyline_mask, resize_mask_nearest};
use super::{AiRemoveRuntime, MaskTarget, SubjectProtectMode};

pub(super) const MASK_BINARY_THRESHOLD: u8 = 127;
pub(super) const MASK_ON: u8 = 255;
pub(super) const MASK_OFF: u8 = 0;

const SUBJECT_SEMANTIC_THRESHOLD: u8 = 110;
const SUBJECT_RELATED_DILATE_FRAC: f32 = 0.016;
const SUBJECT_RELATED_DILATE_MIN: f32 = 6.0;
const SUBJECT_RELATED_DILATE_MAX: f32 = 28.0;
const OUTER_EDGE_DILATE_FRAC: f32 = 0.004;
const OUTER_EDGE_DILATE_MIN: f32 = 3.0;
const OUTER_EDGE_DILATE_MAX: f32 = 8.0;

pub(super) fn mask_has_active_pixels(mask: &GrayImage) -> bool {
    mask.pixels().any(|p| p[0] > MASK_BINARY_THRESHOLD)
}

fn apply_binary_mask_override(dst: &mut GrayImage, src: &GrayImage, val: u8) {
    let (w, h) = dst.dimensions();
    let aligned: std::borrow::Cow<'_, GrayImage> = if src.dimensions() == (w, h) {
        std::borrow::Cow::Borrowed(src)
    } else {
        std::borrow::Cow::Owned(resize_mask_nearest(src, w, h))
    };
    for y in 0..h {
        for x in 0..w {
            if aligned.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                dst.put_pixel(x, y, image::Luma([val]));
            }
        }
    }
}

fn ensure_aligned_mask(slot: &mut Option<GrayImage>, width: u32, height: u32) -> &mut GrayImage {
    let mask = slot.get_or_insert_with(|| GrayImage::new(width, height));
    if mask.dimensions() != (width, height) {
        *mask = resize_mask_nearest(mask, width, height);
    }
    mask
}

impl AiRemoveRuntime {
    /// Paint add/subtract circular brush strokes onto either the Smart Erase mask or Passerby custom mask.
    pub fn brush_mask_stroke(
        &mut self,
        target: MaskTarget,
        width: u32,
        height: u32,
        points: &[[f32; 2]],
        radius_norm: f32,
        add: bool,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        if points.is_empty() || width == 0 || height == 0 {
            return self.preview_mask(
                target,
                width,
                height,
                selected_passerby_ids,
                dilate_px,
                protect_mask,
            );
        }
        match target {
            MaskTarget::Object => {
                let mask = self
                    .last_object_mask
                    .get_or_insert_with(|| GrayImage::new(width, height));
                if mask.dimensions() != (width, height) {
                    *mask = resize_mask_nearest(mask, width, height);
                }
                let val = if add { MASK_ON } else { MASK_OFF };
                paint_polyline_mask(mask, points, radius_norm, val);
                let has_mask = mask_has_active_pixels(mask);
                if !has_mask {
                    self.last_object_mask = None;
                    self.object_mask_from_sam2 = false;
                }
                let overlay =
                    self.render_object_wysiwyg_overlay(width, height, dilate_px, protect_mask)?;
                Ok(serde_json::json!({ "overlayDataUrl": overlay, "hasMask": has_mask }))
            }
            MaskTarget::Passerby => {
                let add_mask = ensure_aligned_mask(&mut self.passerby_custom_add, width, height);
                let sub_mask = ensure_aligned_mask(&mut self.passerby_custom_sub, width, height);
                if add {
                    paint_polyline_mask(add_mask, points, radius_norm, MASK_ON);
                    paint_polyline_mask(sub_mask, points, radius_norm, MASK_OFF);
                } else {
                    paint_polyline_mask(sub_mask, points, radius_norm, MASK_ON);
                    paint_polyline_mask(add_mask, points, radius_norm, MASK_OFF);
                }
                let overlay = self.render_passerby_overlay_with_edits(
                    width,
                    height,
                    selected_passerby_ids,
                    dilate_px,
                )?;
                let has_mask = self.has_any_passerby_mask(selected_passerby_ids);
                Ok(serde_json::json!({ "overlayDataUrl": overlay, "hasMask": has_mask }))
            }
        }
    }

    /// Invert the active editable mask for either Smart Erase or Passerby mode.
    pub fn invert_mask(
        &mut self,
        target: MaskTarget,
        width: u32,
        height: u32,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        match target {
            MaskTarget::Object => {
                if let Some(mask) = &mut self.last_object_mask {
                    for p in mask.pixels_mut() {
                        p[0] = if p[0] > MASK_BINARY_THRESHOLD { MASK_OFF } else { MASK_ON };
                    }
                    self.object_mask_from_sam2 = false;
                }
            }
            MaskTarget::Passerby => {
                let current = self.compose_passerby_raw_mask(width, height, selected_passerby_ids);
                let mut inv_add = GrayImage::new(width, height);
                let mut inv_sub = GrayImage::new(width, height);
                for y in 0..height {
                    for x in 0..width {
                        if current.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                            inv_sub.put_pixel(x, y, image::Luma([MASK_ON]));
                        } else {
                            inv_add.put_pixel(x, y, image::Luma([MASK_ON]));
                        }
                    }
                }
                self.passerby_custom_add = Some(inv_add);
                self.passerby_custom_sub = Some(inv_sub);
            }
        }
        self.preview_mask(
            target,
            width,
            height,
            selected_passerby_ids,
            dilate_px,
            protect_mask,
        )
    }

    /// Re-render the WYSIWYG overlay (e.g., when changing dilation or subject-protection toggles).
    pub fn preview_mask(
        &self,
        target: MaskTarget,
        width: u32,
        height: u32,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<serde_json::Value> {
        match target {
            MaskTarget::Object => {
                let has_mask = self
                    .last_object_mask
                    .as_ref()
                    .map(mask_has_active_pixels)
                    .unwrap_or(false);
                let overlay =
                    self.render_object_wysiwyg_overlay(width, height, dilate_px, protect_mask)?;
                Ok(serde_json::json!({ "overlayDataUrl": overlay, "hasMask": has_mask }))
            }
            MaskTarget::Passerby => {
                let overlay = self.render_passerby_overlay_with_edits(
                    width,
                    height,
                    selected_passerby_ids,
                    dilate_px,
                )?;
                let has_mask = self.has_any_passerby_mask(selected_passerby_ids);
                Ok(serde_json::json!({ "overlayDataUrl": overlay, "hasMask": has_mask }))
            }
        }
    }

    pub(super) fn has_any_passerby_mask(&self, selected_ids: &[usize]) -> bool {
        let has_selected = self
            .last_passersby
            .iter()
            .any(|(p, _)| selected_ids.contains(&p.id));
        let has_custom = self
            .passerby_custom_add
            .as_ref()
            .map(mask_has_active_pixels)
            .unwrap_or(false);
        has_selected || has_custom
    }

    pub(crate) fn compose_passerby_raw_mask(
        &self,
        w: u32,
        h: u32,
        selected_ids: &[usize],
    ) -> GrayImage {
        let mut to_erase: Vec<(GrayImage, [f32; 4])> = Vec::new();
        let mut protected: Vec<GrayImage> = Vec::new();
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                to_erase.push((mask.clone(), person.bbox_norm));
            } else {
                protected.push(mask.clone());
            }
        }
        let mut combined = if to_erase.is_empty() {
            GrayImage::new(w, h)
        } else {
            combine_passerby_masks(w, h, &to_erase, &protected)
        };
        if let Some(add) = &self.passerby_custom_add {
            apply_binary_mask_override(&mut combined, add, MASK_ON);
        }
        if let Some(sub) = &self.passerby_custom_sub {
            apply_binary_mask_override(&mut combined, sub, MASK_OFF);
        }
        combined
    }

    pub(super) fn brush_mask_stroke_raw(
        &mut self,
        target: MaskTarget,
        width: u32,
        height: u32,
        points: &[[f32; 2]],
        radius_norm: f32,
        add: bool,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> (Option<image::RgbaImage>, bool) {
        if !points.is_empty() && width > 0 && height > 0 {
            match target {
                MaskTarget::Object => {
                    let mask = self
                        .last_object_mask
                        .get_or_insert_with(|| GrayImage::new(width, height));
                    if mask.dimensions() != (width, height) {
                        *mask = resize_mask_nearest(mask, width, height);
                    }
                    let val = if add { MASK_ON } else { MASK_OFF };
                    paint_polyline_mask(mask, points, radius_norm, val);
                    if !mask_has_active_pixels(mask) {
                        self.last_object_mask = None;
                        self.object_mask_from_sam2 = false;
                    }
                }
                MaskTarget::Passerby => {
                    let add_mask = ensure_aligned_mask(&mut self.passerby_custom_add, width, height);
                    let sub_mask = ensure_aligned_mask(&mut self.passerby_custom_sub, width, height);
                    if add {
                        paint_polyline_mask(add_mask, points, radius_norm, MASK_ON);
                        paint_polyline_mask(sub_mask, points, radius_norm, MASK_OFF);
                    } else {
                        paint_polyline_mask(sub_mask, points, radius_norm, MASK_ON);
                        paint_polyline_mask(add_mask, points, radius_norm, MASK_OFF);
                    }
                }
            }
        }
        self.preview_mask_raw(target, width, height, selected_passerby_ids, dilate_px, protect_mask)
    }

    pub(super) fn invert_mask_raw(
        &mut self,
        target: MaskTarget,
        width: u32,
        height: u32,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> (Option<image::RgbaImage>, bool) {
        match target {
            MaskTarget::Object => {
                if let Some(mask) = &mut self.last_object_mask {
                    for p in mask.pixels_mut() {
                        p[0] = if p[0] > MASK_BINARY_THRESHOLD { MASK_OFF } else { MASK_ON };
                    }
                    self.object_mask_from_sam2 = false;
                }
            }
            MaskTarget::Passerby => {
                let current = self.compose_passerby_raw_mask(width, height, selected_passerby_ids);
                let mut inv_add = GrayImage::new(width, height);
                let mut inv_sub = GrayImage::new(width, height);
                for y in 0..height {
                    for x in 0..width {
                        if current.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                            inv_sub.put_pixel(x, y, image::Luma([MASK_ON]));
                        } else {
                            inv_add.put_pixel(x, y, image::Luma([MASK_ON]));
                        }
                    }
                }
                self.passerby_custom_add = Some(inv_add);
                self.passerby_custom_sub = Some(inv_sub);
            }
        }
        self.preview_mask_raw(target, width, height, selected_passerby_ids, dilate_px, protect_mask)
    }

    pub(super) fn preview_mask_raw(
        &self,
        target: MaskTarget,
        width: u32,
        height: u32,
        selected_passerby_ids: &[usize],
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> (Option<image::RgbaImage>, bool) {
        match target {
            MaskTarget::Object => {
                let has_mask = self
                    .last_object_mask
                    .as_ref()
                    .map(mask_has_active_pixels)
                    .unwrap_or(false);
                let overlay =
                    self.render_object_wysiwyg_rgba(width, height, dilate_px, protect_mask);
                (overlay, has_mask)
            }
            MaskTarget::Passerby => {
                let overlay = self.render_passerby_overlay_rgba(
                    width,
                    height,
                    selected_passerby_ids,
                    dilate_px,
                );
                let has_mask = self.has_any_passerby_mask(selected_passerby_ids);
                (overlay, has_mask)
            }
        }
    }

    pub(super) fn build_passerby_protect_mask(
        &self,
        w: u32,
        h: u32,
        selected_ids: &[usize],
        semantic_subject_mask: Option<&GrayImage>,
    ) -> Option<GrayImage> {
        let mut combined_protect = GrayImage::new(w, h);
        let mut has_protect = false;
        let aligned_add = self
            .passerby_custom_add
            .as_ref()
            .map(|a| resize_mask_nearest(a, w, h));
        let mut protected_boxes: Vec<[f32; 4]> = Vec::new();
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                continue;
            }
            protected_boxes.push(person.bbox_norm);
            let aligned = resize_mask_nearest(mask, w, h);
            for y in 0..h {
                for x in 0..w {
                    if aligned.get_pixel(x, y)[0] <= MASK_BINARY_THRESHOLD {
                        continue;
                    }
                    // Allow explicit user brush additions to override hero protection where painted
                    let explicitly_added = aligned_add
                        .as_ref()
                        .is_some_and(|a| a.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD);
                    if !explicitly_added {
                        combined_protect.put_pixel(x, y, image::Luma([MASK_ON]));
                        has_protect = true;
                    }
                }
            }
        }
        // Fuse fine hair/shoulder semantic boundaries from `local_tone_bank` strictly inside
        // protected hero bounding boxes (expanded slightly for flyaway hair), never protecting
        // selected passersby or explicitly brushed erase zones.
        if let Some(sem) = semantic_subject_mask {
            if !protected_boxes.is_empty() {
                let aligned_sem = resize_mask_nearest(sem, w, h);
                for b in protected_boxes {
                    let pad_x = ((b[2] - b[0]) * 0.08).clamp(0.01, 0.05);
                    let pad_y = ((b[3] - b[1]) * 0.08).clamp(0.01, 0.05);
                    let x0 = (((b[0] - pad_x).clamp(0.0, 1.0)) * w as f32).floor() as u32;
                    let y0 = (((b[1] - pad_y).clamp(0.0, 1.0)) * h as f32).floor() as u32;
                    let x1 = (((b[2] + pad_x).clamp(0.0, 1.0)) * w as f32).ceil().min(w as f32) as u32;
                    let y1 = (((b[3] + pad_y).clamp(0.0, 1.0)) * h as f32).ceil().min(h as f32) as u32;
                    for y in y0..y1 {
                        for x in x0..x1 {
                            if aligned_sem.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD
                                && !aligned_add
                                    .as_ref()
                                    .is_some_and(|a| a.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD)
                            {
                                combined_protect.put_pixel(x, y, image::Luma([MASK_ON]));
                                has_protect = true;
                            }
                        }
                    }
                }
            }
        }
        has_protect.then_some(combined_protect)
    }
}

/// Derive a subject protection mask from cached body-parsing semantics in
/// `PhotoAnalysis::local_tone_bank`, projected into the current cropped/transformed output space.
#[allow(dead_code)]
pub(crate) fn build_subject_protect_mask(
    analysis: Option<&PhotoAnalysis>,
    params: Option<&pm_engine::AdjustParams>,
    w: u32,
    h: u32,
    mode: SubjectProtectMode,
    outer_edge_optimize: bool,
) -> Option<GrayImage> {
    build_subject_protect_mask_with_optical(analysis, params, None, w, h, mode, outer_edge_optimize)
}

pub(crate) fn build_subject_protect_mask_with_optical(
    analysis: Option<&PhotoAnalysis>,
    params: Option<&pm_engine::AdjustParams>,
    optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
    w: u32,
    h: u32,
    mode: SubjectProtectMode,
    outer_edge_optimize: bool,
) -> Option<GrayImage> {
    if mode == SubjectProtectMode::None {
        return None;
    }
    let analysis = analysis?;
    let bank = analysis.local_tone_bank.as_ref()?;
    let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
    if pw == 0 || ph == 0 || bank.len() < (pw * ph) as usize * LOCAL_TONE_CHANNELS {
        return None;
    }

    let mut small = GrayImage::new(pw, ph);
    let mut any = false;
    let whole_ch = LocalToneSemantic::WholePerson as usize;
    let clothes_ch = LocalToneSemantic::Clothes as usize;

    for y in 0..ph {
        for x in 0..pw {
            let base = (y as usize * pw as usize + x as usize) * LOCAL_TONE_CHANNELS;
            let mut max_v = 0u8;
            for slot in 0..LOCAL_TONE_PERSON_SLOTS {
                let s_off = base + slot * LOCAL_TONE_SEMANTICS;
                max_v = max_v.max(bank[s_off + whole_ch]);
                if mode == SubjectProtectMode::SubjectRelated {
                    max_v = max_v.max(bank[s_off + clothes_ch]);
                }
            }
            if max_v > SUBJECT_SEMANTIC_THRESHOLD {
                small.put_pixel(x, y, image::Luma([MASK_ON]));
                any = true;
            }
        }
    }
    if !any {
        return None;
    }

    let mut mask = if let Some(mapper) = params.and_then(|p| {
        crate::masks::OutputToSourceMapper::new(analysis, p)
            .ok()
            .map(|m| m.with_optical(optical))
    }) {
        let mut projected = GrayImage::new(w, h);
        let mut any_proj = false;
        let (pw_f, ph_f) = (pw as f32, ph as f32);
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let (su, sv) = mapper.map_output_norm(u, v);
                if !(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv) {
                    continue;
                }
                let sx = ((su * pw_f).floor() as u32).min(pw - 1);
                let sy = ((sv * ph_f).floor() as u32).min(ph - 1);
                if small.get_pixel(sx, sy)[0] > MASK_BINARY_THRESHOLD {
                    projected.put_pixel(x, y, image::Luma([MASK_ON]));
                    any_proj = true;
                }
            }
        }
        if !any_proj {
            return None;
        }
        projected
    } else {
        resize_mask_nearest(&small, w, h)
    };

    if mode == SubjectProtectMode::SubjectRelated {
        // Expand silhouette gently to protect held/adjacent props connected to the main subject
        let related_r = ((w.min(h) as f32) * SUBJECT_RELATED_DILATE_FRAC)
            .round()
            .clamp(SUBJECT_RELATED_DILATE_MIN, SUBJECT_RELATED_DILATE_MAX) as u32;
        mask = dilate_disk_mask(&mask, related_r);
    } else if outer_edge_optimize {
        // Guard hair & shoulder edges against erase dilation bleed
        let edge_r = ((w.min(h) as f32) * OUTER_EDGE_DILATE_FRAC)
            .round()
            .clamp(OUTER_EDGE_DILATE_MIN, OUTER_EDGE_DILATE_MAX) as u32;
        mask = dilate_disk_mask(&mask, edge_r);
    }
    Some(mask)
}

/// Supplement pose/face detections with missed distant or back-facing people discovered from
/// disconnected `WholePerson` semantic components in `local_tone_bank` (model-agnostic).
pub(crate) fn supplement_detections_from_semantic_mask(
    detections: &mut Vec<pm_ai::passerby::PersonDetection>,
    semantic_mask: &GrayImage,
    max_total: usize,
) {
    if detections.len() >= max_total {
        return;
    }
    let (w, h) = semantic_mask.dimensions();
    if w < 16 || h < 16 {
        return;
    }
    let scale = (256.0 / w.max(h) as f32).min(1.0);
    let gw = ((w as f32 * scale).round() as usize).max(1);
    let gh = ((h as f32 * scale).round() as usize).max(1);
    let small = resize_mask_nearest(semantic_mask, gw as u32, gh as u32);
    let mut visited = vec![false; gw * gh];
    let mut queue = std::collections::VecDeque::new();
    let total_px = (gw * gh) as f32;
    for sy in 0..gh {
        for sx in 0..gw {
            let si = sy * gw + sx;
            if visited[si] || small.get_pixel(sx as u32, sy as u32)[0] <= MASK_BINARY_THRESHOLD {
                continue;
            }
            visited[si] = true;
            queue.push_back((sx, sy));
            let (mut x0, mut y0, mut x1, mut y1) = (sx, sy, sx, sy);
            let mut area = 0usize;
            while let Some((cx, cy)) = queue.pop_front() {
                area += 1;
                x0 = x0.min(cx);
                y0 = y0.min(cy);
                x1 = x1.max(cx);
                y1 = y1.max(cy);
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < gw && (ny as usize) < gh {
                        let ni = ny as usize * gw + nx as usize;
                        if !visited[ni]
                            && small.get_pixel(nx as u32, ny as u32)[0] > MASK_BINARY_THRESHOLD
                        {
                            visited[ni] = true;
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
            let frac = area as f32 / total_px;
            if !(0.0012..=0.45).contains(&frac) {
                continue;
            }
            let cand = [
                x0 as f32 / gw as f32,
                y0 as f32 / gh as f32,
                (x1 + 1) as f32 / gw as f32,
                (y1 + 1) as f32 / gh as f32,
            ];
            let overlaps_existing = detections.iter().any(|d| box_iou(d.bbox_norm, cand) >= 0.15);
            if !overlaps_existing && detections.len() < max_total {
                detections.push(pm_ai::passerby::PersonDetection {
                    bbox_norm: cand,
                    confidence: 0.50,
                    has_face: false,
                });
            }
        }
    }
}

fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (area_a + area_b - inter).max(1e-6)
}
