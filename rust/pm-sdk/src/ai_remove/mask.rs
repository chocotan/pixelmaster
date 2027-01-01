//! Interactive brush/invert/preview mask editing, passerby mask composition,
//! and semantic subject-protection mask derivation & dilation.

use anyhow::Result;
use image::{GrayImage, RgbImage};
use pm_ai::{
    analyzer::PhotoAnalysis,
    body_parser::LocalToneSemantic,
    depth::DepthMap,
    inpaint::dilate_disk_mask,
    passerby::{
        box_sharpness, combine_passerby_masks_with_bokeh, PersonDetection, ScoredPerson,
    },
};

use super::crop::{paint_polyline_mask, resize_mask_bilinear, resize_mask_nearest};
use super::{AiRemoveRuntime, MaskTarget, SubjectProtectMode};

pub(super) const MASK_BINARY_THRESHOLD: u8 = 127;
pub(super) const MASK_ON: u8 = 255;
pub(super) const MASK_OFF: u8 = 0;

const SUBJECT_SEMANTIC_THRESHOLD: u8 = 110;
const SUBJECT_SOFT_LO: f32 = 30.0;
const SUBJECT_SOFT_HI: f32 = 190.0;

pub(super) fn mask_has_active_pixels(mask: &GrayImage) -> bool {
    mask.pixels().any(|p| p[0] > MASK_BINARY_THRESHOLD)
}

pub(super) fn apply_binary_mask_override(dst: &mut GrayImage, src: &GrayImage, val: u8) {
    let (w, h) = dst.dimensions();
    let aligned: std::borrow::Cow<'_, GrayImage> = if src.dimensions() == (w, h) {
        std::borrow::Cow::Borrowed(src)
    } else {
        std::borrow::Cow::Owned(resize_mask_bilinear(src, w, h))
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
        *mask = resize_mask_bilinear(mask, width, height);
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
                    *mask = resize_mask_bilinear(mask, width, height);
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
                        p[0] = if p[0] > MASK_BINARY_THRESHOLD {
                            MASK_OFF
                        } else {
                            MASK_ON
                        };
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
        if !(has_selected || has_custom) {
            return false;
        }
        if self
            .passerby_custom_sub
            .as_ref()
            .is_some_and(mask_has_active_pixels)
        {
            let dims = self
                .passerby_custom_sub
                .as_ref()
                .map(|m| m.dimensions())
                .or_else(|| self.passerby_custom_add.as_ref().map(|m| m.dimensions()))
                .or_else(|| self.last_passersby.first().map(|(_, m)| m.dimensions()));
            if let Some((w, h)) = dims {
                let composed = self.compose_passerby_raw_mask(w, h, selected_ids);
                return mask_has_active_pixels(&composed);
            }
        }
        true
    }

    pub(crate) fn compose_passerby_raw_mask(
        &self,
        w: u32,
        h: u32,
        selected_ids: &[usize],
    ) -> GrayImage {
        let mut to_erase: Vec<(GrayImage, [f32; 4], f32)> = Vec::new();
        let mut protected: Vec<GrayImage> = Vec::new();
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                to_erase.push((mask.clone(), person.bbox_norm, person.sharpness_score));
            } else {
                protected.push(mask.clone());
            }
        }
        let mut combined = if to_erase.is_empty() {
            GrayImage::new(w, h)
        } else {
            combine_passerby_masks_with_bokeh(w, h, &to_erase, &protected)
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
                    let add_mask =
                        ensure_aligned_mask(&mut self.passerby_custom_add, width, height);
                    let sub_mask =
                        ensure_aligned_mask(&mut self.passerby_custom_sub, width, height);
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
        self.preview_mask_raw(
            target,
            width,
            height,
            selected_passerby_ids,
            dilate_px,
            protect_mask,
        )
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
                        p[0] = if p[0] > MASK_BINARY_THRESHOLD {
                            MASK_OFF
                        } else {
                            MASK_ON
                        };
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
        self.preview_mask_raw(
            target,
            width,
            height,
            selected_passerby_ids,
            dilate_px,
            protect_mask,
        )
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
        erase: &GrayImage,
    ) -> Option<GrayImage> {
        let mut combined_protect = GrayImage::new(w, h);
        let mut has_protect = false;
        let aligned_add = self
            .passerby_custom_add
            .as_ref()
            .map(|a| resize_mask_bilinear(a, w, h));
        let mut protected_boxes: Vec<[f32; 4]> = Vec::new();
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                continue;
            }
            protected_boxes.push(person.bbox_norm);
            let aligned = resize_mask_bilinear(mask, w, h);
            for y in 0..h {
                for x in 0..w {
                    let val = aligned.get_pixel(x, y)[0];
                    if val == 0 {
                        continue;
                    }
                    // Allow explicit user brush additions to override hero protection where painted
                    let explicitly_added = aligned_add
                        .as_ref()
                        .is_some_and(|a| a.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD);
                    if !explicitly_added {
                        let cur = combined_protect.get_pixel(x, y)[0];
                        if val > cur {
                            combined_protect.put_pixel(x, y, image::Luma([val]));
                        }
                        if val > MASK_BINARY_THRESHOLD {
                            has_protect = true;
                        }
                    }
                }
            }
        }
        // Only supplement from coarse semantic_subject_mask well outside the touching erase zone
        // so coarse 192x256 overshoots never lock touching passerby rims outside LaMa.
        if let Some(sem) = semantic_subject_mask {
            if !protected_boxes.is_empty() {
                let aligned_sem = resize_mask_bilinear(sem, w, h);
                let erase_guard = dilate_disk_mask(erase, 16);
                for b in protected_boxes {
                    let [x0, y0, x1, y1] = padded_subject_rect(b, w, h);
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let val = aligned_sem.get_pixel(x, y)[0];
                            if val > MASK_BINARY_THRESHOLD
                                && erase_guard.get_pixel(x, y)[0] <= MASK_BINARY_THRESHOLD
                            {
                                let cur = combined_protect.get_pixel(x, y)[0];
                                if val > cur {
                                    combined_protect.put_pixel(x, y, image::Luma([val]));
                                }
                                has_protect = true;
                            }
                        }
                    }
                }
            }
        }
        // Merge explicit user-painted "protect subject" brush strokes so dilation cannot bleed back over them.
        if let Some(sub) = &self.passerby_custom_sub {
            let aligned_sub = resize_mask_bilinear(sub, w, h);
            for y in 0..h {
                for x in 0..w {
                    if aligned_sub.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                        combined_protect.put_pixel(x, y, image::Luma([MASK_ON]));
                        has_protect = true;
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
    project_subject_mask(
        analysis,
        params,
        optical,
        w,
        h,
        mode,
        outer_edge_optimize,
        false,
    )
}

pub(crate) fn project_subject_mask(
    analysis: Option<&PhotoAnalysis>,
    params: Option<&pm_engine::AdjustParams>,
    optical: Option<std::sync::Arc<pm_render_contract::OpticalCorrectionLut>>,
    w: u32,
    h: u32,
    mode: SubjectProtectMode,
    // Edge optimization controls the later inpaint seam, never the area under protection.
    _outer_edge_optimize: bool,
    mark_primary: bool,
) -> Option<GrayImage> {
    if mode == SubjectProtectMode::None {
        return None;
    }
    let analysis = analysis?;
    let bank = analysis.bank()?;
    let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
    let channels = [LocalToneSemantic::WholePerson, LocalToneSemantic::Clothes];
    let count = if mode == SubjectProtectMode::SubjectRelated { 2 } else { 1 };
    let mut coverage = crate::masks::union_mask(bank, pw as usize, ph as usize, &channels[..count]);
    let mut any = false;
    if mark_primary {
        // Keep discrete 128 (secondary) / 255 (primary) slot encoding for semantic supplementation.
        for (i, v) in coverage.iter_mut().enumerate() {
            *v = if *v <= SUBJECT_SEMANTIC_THRESHOLD {
                0
            } else {
                any = true;
                if bank.slot(i, 0)[LocalToneSemantic::WholePerson as usize] <= SUBJECT_SEMANTIC_THRESHOLD {
                    128
                } else {
                    MASK_ON
                }
            };
        }
    } else {
        // Preserve continuous soft probability around SUBJECT_SEMANTIC_THRESHOLD (110 -> 127)
        // for bilinear upsampling + RGB Guided Filter alignment (zero blind outward dilation!).
        for v in coverage.iter_mut() {
            let vf = f32::from(*v);
            let mapped = (((vf - SUBJECT_SOFT_LO) / (SUBJECT_SOFT_HI - SUBJECT_SOFT_LO))
                .clamp(0.0, 1.0)
                * 255.0)
                .round() as u8;
            *v = mapped;
            if mapped > MASK_BINARY_THRESHOLD {
                any = true;
            }
        }
    }
    let small = GrayImage::from_raw(pw, ph, coverage)?;
    if !any {
        return None;
    }

    let mask = if let Some(mapper) = params.and_then(|p| {
        crate::masks::OutputToSourceMapper::new(analysis, p)
            .ok()
            .map(|m| m.with_optical(optical))
    }) {
        let mut projected = GrayImage::new(w, h);
        let mut any_proj = false;
        let (pw_f, ph_f) = (pw as f32, ph as f32);
        let max_sx = (pw.saturating_sub(1)) as f32;
        let max_sy = (ph.saturating_sub(1)) as f32;
        let raw = small.as_raw();
        let pw_u = pw as usize;
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let (su, sv) = mapper.map_output_norm(u, v);
                if !(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv) {
                    continue;
                }
                let val = if mark_primary {
                    let sx = ((su * pw_f).floor() as u32).min(pw - 1);
                    let sy = ((sv * ph_f).floor() as u32).min(ph - 1);
                    small.get_pixel(sx, sy)[0]
                } else {
                    let fx = (su * pw_f - 0.5).clamp(0.0, max_sx);
                    let fy = (sv * ph_f - 0.5).clamp(0.0, max_sy);
                    let x0 = fx.floor() as usize;
                    let y0 = fy.floor() as usize;
                    let x1 = (x0 + 1).min(pw_u - 1);
                    let y1 = (y0 + 1).min(ph as usize - 1);
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let v00 = f32::from(raw[y0 * pw_u + x0]);
                    let v10 = f32::from(raw[y0 * pw_u + x1]);
                    let v01 = f32::from(raw[y1 * pw_u + x0]);
                    let v11 = f32::from(raw[y1 * pw_u + x1]);
                    let top = v00 + (v10 - v00) * tx;
                    let bot = v01 + (v11 - v01) * tx;
                    (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8
                };
                if val > 0 {
                    projected.put_pixel(x, y, image::Luma([val]));
                    if val > MASK_BINARY_THRESHOLD {
                        any_proj = true;
                    }
                }
            }
        }
        if !any_proj {
            return None;
        }
        projected
    } else if mark_primary {
        resize_mask_nearest(&small, w, h)
    } else {
        resize_mask_bilinear(&small, w, h)
    };

    // Never blindly dilate coarse protection masks outward: soft RGB Guided Filter + Seam Shield
    // align hero_alpha tightly to real hair/clothing edges while letting LaMa erase touching rims.
    Some(mask)
}

fn padded_subject_rect([l, t, r, b]: [f32; 4], w: u32, h: u32) -> [u32; 4] {
    let dx = ((r - l) * 0.08).clamp(0.01, 0.05);
    let dy = ((b - t) * 0.08).clamp(0.01, 0.05);
    [
        ((l - dx).max(0.0) * w as f32).floor() as u32,
        ((t - dy).max(0.0) * h as f32).floor() as u32,
        ((r + dx).min(1.0) * w as f32).ceil() as u32,
        ((b + dy).min(1.0) * h as f32).ceil() as u32,
    ]
}

/// Add near, calibrated foreground missed by SAM, excluding same-plane neighbors.
pub(super) fn fuse_subject_semantics(
    mask: &mut GrayImage,
    semantic: &GrayImage,
    subject: &ScoredPerson,
    depth: Option<&DepthMap>,
    people: &[ScoredPerson],
    primary: bool,
) {
    let (w, h) = mask.dimensions();
    if semantic.width() == 0 || semantic.height() == 0 {
        return;
    }
    let [x0, y0, x1, y1] = padded_subject_rect(subject.bbox_norm, w, h);
    let near = depth.map_or(0.0, |map| map.median_in_box(subject.bbox_norm));
    let passerby_boxes: Vec<([f32; 4], f32)> = people
        .iter()
        .filter(|p| p.is_passerby)
        .map(|p| (p.bbox_norm, p.depth_score))
        .collect();
    // Rescue missed primary silhouette parts (e.g. thin sleeves/ears) via bilinear upsampling
    // without blind outward dilation, staying strictly depth-gated near any touching passerby.
    if primary {
        let mut primary_src = semantic.clone();
        for px in primary_src.as_mut() {
            *px = if *px == MASK_ON { MASK_ON } else { MASK_OFF };
        }
        let slot = resize_mask_bilinear(&primary_src, w, h);
        for y in y0..y1 {
            let v = (y as f32 + 0.5) / h as f32;
            for x in x0..x1 {
                let fg_px = slot.get_pixel(x, y)[0];
                if fg_px <= MASK_BINARY_THRESHOLD {
                    continue;
                }
                let u = (x as f32 + 0.5) / w as f32;
                let in_passerby = passerby_boxes.iter().find(|([l, t, r, b], _)| {
                    u >= *l && u <= *r && v >= *t && v <= *b
                });
                if let Some(&(_, p_depth)) = in_passerby {
                    let blocked = match depth {
                        None => true,
                        Some(map) => {
                            let mw = map.width as usize;
                            let mh = map.height as usize;
                            let dx = ((u * map.width as f32) as usize).min(mw.saturating_sub(1));
                            let dy = ((v * map.height as f32) as usize).min(mh.saturating_sub(1));
                            p_depth >= 0.80 * subject.depth_score
                                || map.values[dy * mw + dx] < 0.72 * near
                        }
                    };
                    if blocked {
                        continue;
                    }
                }
                let cur = mask.get_pixel(x, y)[0];
                if fg_px > cur {
                    mask.put_pixel(x, y, image::Luma([fg_px]));
                }
            }
        }
    }
    // Never merge coarse BodyParser pixels overlapping ANY passerby box (or secondary slot 128
    // into the primary hero) — prevents rectangular bbox chunks of adjacent passersby from
    // being stamped into the hero mask.
    let pad_u = 12.0 / w.max(1) as f32;
    let pad_v = 12.0 / h.max(1) as f32;
    for y in y0..y1 {
        let v = (y as f32 + 0.5) / h as f32;
        let sy = ((v * semantic.height() as f32) as u32).min(semantic.height().saturating_sub(1));
        for x in x0..x1 {
            if mask.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                continue;
            }
            let u = (x as f32 + 0.5) / w as f32;
            let sx = ((u * semantic.width() as f32) as u32).min(semantic.width().saturating_sub(1));
            let sem_v = semantic.get_pixel(sx, sy)[0];
            if sem_v <= MASK_BINARY_THRESHOLD || (primary && sem_v != MASK_ON) {
                continue;
            }
            if passerby_boxes.iter().any(|([l, t, r, b], _)| {
                u >= *l - pad_u && u <= *r + pad_u && v >= *t - pad_v && v <= *b + pad_v
            }) {
                continue;
            }
            if let Some(map) = depth {
                let mw = map.width as usize;
                let mh = map.height as usize;
                let dx = ((u * map.width as f32) as usize).min(mw.saturating_sub(1));
                let dy = ((v * map.height as f32) as usize).min(mh.saturating_sub(1));
                if map.values[dy * mw + dx] < 0.78 * near {
                    continue;
                }
            }
            mask.put_pixel(x, y, image::Luma([MASK_ON]));
        }
    }
}

pub(super) fn covers_face([l, t, r, b]: [f32; 4], [x, y, u, v]: [f32; 4]) -> bool {
    (l..=r).contains(&((x + u) * 0.5)) && (t..=b).contains(&((y + v) * 0.5))
}

fn box_area([l, t, r, b]: [f32; 4]) -> f32 {
    (r - l).max(0.0) * (b - t).max(0.0)
}

/// Occlusion can put the skirt's depth in a distant person's torso crop. Require
/// the same unique face, head alignment and matching head depth before using a consensus.
fn consolidate_head_queries(
    detections: &mut Vec<PersonDetection>,
    faces: &[([f32; 4], f32)],
    depth: &DepthMap,
) {
    for &(face, _) in faces {
        let height = face[3] - face[1];
        let mut group: Vec<_> = detections
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let b = p.bbox_norm;
                (covers_face(b, face)
                    && faces.iter().filter(|f| covers_face(b, f.0)).count() == 1
                    && (b[1] - face[1]).abs() < height
                    && b[2] - b[0] < 4.0 * (face[2] - face[0]))
                    .then_some(i)
            })
            .collect();
        if group.len() < 3 {
            continue;
        }
        group.sort_by(|&a, &b| {
            box_area(detections[a].bbox_norm).total_cmp(&box_area(detections[b].bbox_norm))
        });
        // Ordinary same-depth queries keep the strongest detection, including partial people.
        let front = depth.median_in_box(detections[group[0]].bbox_norm);
        let back = depth.median_in_box(detections[*group.last().unwrap()].bbox_norm);
        if (front - back).abs() < 0.18 {
            continue;
        }
        let winner = group[group.len() / 2];
        let mid = detections[winner].bbox_norm;
        let head_depth =
            |[l, t, r, b]: [f32; 4]| depth.median_in_box([l, t, r, b.min(face[3] + height)]);
        let near = head_depth(mid);
        group.retain(|&i| {
            let b = detections[i].bbox_norm;
            i != winner
                && box_containment(b, mid).max(box_containment(mid, b)) >= 0.82
                && (head_depth(b) - near).abs() < 0.18
                && ((b[0] + b[2]) - (mid[0] + mid[2])).abs() < 0.4 * (mid[2] - mid[0])
        });
        if group.len() >= 2 {
            group.sort_unstable();
            for &index in group.iter().rev() {
                detections.remove(index);
            }
        }
    }
}

/// Resolve duplicate queries before they can become negative prompts on their owner.
pub(super) fn remove_nested_detections(
    detections: &mut Vec<PersonDetection>,
    faces: &[([f32; 4], f32)],
    depth: Option<&DepthMap>,
    rgb: Option<&RgbImage>,
) {
    if let Some(map) = depth {
        consolidate_head_queries(detections, faces, map);
    }
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    // A weaker full-body query can identify limb fragments outside the winning torso.
    let mut evidence = Vec::with_capacity(detections.len());
    detections.retain(|candidate| {
        let bbox = candidate.bbox_norm;
        let near = depth.map(|map| map.median_in_box(bbox));
        evidence.push((bbox, near));
        for &(other, other_depth) in &evidence[..evidence.len() - 1] {
            let (inner, outer) = if box_area(bbox) <= box_area(other) {
                (bbox, other)
            } else {
                (other, bbox)
            };
            if box_containment(inner, outer) < 0.82 {
                continue;
            }
            let ratio = box_area(inner) / box_area(outer);
            if let (Some(a), Some(b)) = (other_depth, near) {
                if (a - b).abs() >= 0.18 {
                    continue;
                }
            } else if ratio < 0.18 && box_iou(inner, outer) < 0.48 {
                continue;
            }
            let mut links = faces.iter().filter(|f| covers_face(inner, f.0));
            let shared_face = links.next().is_some_and(|f| covers_face(outer, f.0))
                && faces.iter().filter(|f| covers_face(outer, f.0)).count() == 1;
            // Two confident, offset queries can describe different people behind one another.
            let offset = ((inner[0] + inner[2]) - (outer[0] + outer[2])).abs() * 0.5;
            if candidate.confidence >= 0.5
                && (ratio < 0.48 || (!shared_face && offset > 0.15 * (outer[2] - outer[0])))
            {
                continue;
            }
            // Exempt out-of-focus background passersby (conf 0.20..0.49) nested inside wide hero boxes
            // when hero limbs contaminate median depth, verified by strong sharpness contrast.
            if !shared_face && bbox == inner && ratio < 0.48 && candidate.confidence >= 0.20 {
                if let Some(img) = rgb {
                    let sharp_in = box_sharpness(img, inner);
                    let sharp_out = box_sharpness(img, outer);
                    if sharp_out > 1e-4 && sharp_in < 0.50 * sharp_out {
                        continue;
                    }
                }
            }
            if shared_face && bbox == outer && offset > 0.25 * (outer[2] - outer[0]) {
                continue;
            }
            if !shared_face {
                if faces.iter().any(|f| covers_face(inner, f.0)) {
                    continue;
                }
                if bbox == outer && (ratio < 0.35 || faces.iter().any(|f| covers_face(outer, f.0)))
                {
                    continue;
                }
                if let (Some(a), Some(b)) = (other_depth, near) {
                    if ratio < 0.18 && a.min(b) < 0.55 * a.max(b) && b < a {
                        continue;
                    }
                }
            }
            return false;
        }
        true
    });
}

/// Apply the same connected-component ownership and split-sleeve rules as analysis.
pub(crate) fn supplement_detections_from_semantic_mask(
    detections: &mut Vec<PersonDetection>,
    semantic_mask: &GrayImage,
    faces: &[([f32; 4], f32)],
    max_total: usize,
) {
    use pm_ai::{
        body_parser::foreground,
        person_detector::{DetectionSource, PersonBox},
    };
    let (w, h) = semantic_mask.dimensions();
    if w < 16 || h < 16 {
        return;
    }
    let scale = (512.0 / w.max(h) as f32).min(1.0);
    let small = resize_mask_nearest(
        semantic_mask,
        (w as f32 * scale).round().max(1.0) as u32,
        (h as f32 * scale).round().max(1.0) as u32,
    );
    // Low-confidence horizontal foreground strips (tables, screens) without Person support.
    detections.retain(|p| {
        let [l, t, r, b] = p.bbox_norm;
        if p.has_face || p.confidence >= 0.3 || (r - l) * (w as f32) < 2.5 * (b - t) * h as f32 {
            return true;
        }
        let hits = (0..12)
            .filter(|i| {
                let x = ((l + (r - l) * (*i as f32 + 0.5) / 12.0) * small.width() as f32) as u32;
                let y = ((t + b) * 0.5 * small.height() as f32) as u32;
                small.get_pixel(x.min(small.width() - 1), y.min(small.height() - 1))[0]
                    > MASK_BINARY_THRESHOLD
            })
            .count();
        hits >= 3
    });
    let bodies: Vec<_> = detections
        .iter()
        .map(|d| PersonBox {
            bbox: d.bbox_norm,
            score: d.confidence,
            source: DetectionSource::Detector,
        })
        .collect();
    let face_boxes: Vec<_> = faces.iter().map(|f| f.0).collect();
    if small.as_raw().contains(&128) {
        let mut primary = small.clone();
        for px in primary.as_mut() {
            if *px != MASK_ON {
                *px = 0;
            }
        }
        for region in foreground::regions(&primary, 1.0, 1.0) {
            let owners = region.owners(&bodies);
            if let Some(garment) = region.garment_bbox(&bodies, &owners, &face_boxes) {
                detections[owners[0]].bbox_norm = garment;
            }
        }
    }
    for region in foreground::regions(&small, 1.0, 1.0) {
        let owners = region.owners(&bodies);
        if let Some(&i) = owners.first() {
            if let Some(garment) = region.garment_bbox(&bodies, &owners, &face_boxes) {
                detections[i].bbox_norm = garment;
            }
        } else if region.fraction <= 0.45
            && detections.len() < max_total
            && detections.iter().all(|d| {
                box_iou(d.bbox_norm, region.bbox) < 0.15
                    && box_containment(region.bbox, d.bbox_norm) < 0.82
            })
        {
            detections.push(PersonDetection {
                bbox_norm: region.bbox,
                confidence: 0.50,
                has_face: false,
            });
        }
    }
}

fn box_containment(inner: [f32; 4], outer: [f32; 4]) -> f32 {
    let ix0 = inner[0].max(outer[0]);
    let iy0 = inner[1].max(outer[1]);
    let ix1 = inner[2].min(outer[2]);
    let iy1 = inner[3].min(outer[3]);
    let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    let inner_area = box_area(inner);
    if inner_area <= 1e-6 {
        0.0
    } else {
        inter / inner_area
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
    inter / (box_area(a) + box_area(b) - inter).max(1e-6)
}
