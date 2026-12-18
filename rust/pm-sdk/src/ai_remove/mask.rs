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
    for y in 0..h.min(src.height()) {
        for x in 0..w.min(src.width()) {
            if src.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                dst.put_pixel(x, y, image::Luma([val]));
            }
        }
    }
}

fn ensure_blank_mask(slot: &mut Option<GrayImage>, width: u32, height: u32) -> &mut GrayImage {
    let mask = slot.get_or_insert_with(|| GrayImage::new(width, height));
    if mask.dimensions() != (width, height) {
        *mask = GrayImage::new(width, height);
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
                let add_mask = ensure_blank_mask(&mut self.passerby_custom_add, width, height);
                let sub_mask = ensure_blank_mask(&mut self.passerby_custom_sub, width, height);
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

    pub(super) fn build_passerby_protect_mask(
        &self,
        w: u32,
        h: u32,
        selected_ids: &[usize],
    ) -> Option<GrayImage> {
        let mut combined_protect = GrayImage::new(w, h);
        let mut has_protect = false;
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                continue;
            }
            for y in 0..h.min(mask.height()) {
                for x in 0..w.min(mask.width()) {
                    if mask.get_pixel(x, y)[0] <= MASK_BINARY_THRESHOLD {
                        continue;
                    }
                    // Allow explicit user brush additions to override hero protection where painted
                    let explicitly_added = self
                        .passerby_custom_add
                        .as_ref()
                        .is_some_and(|a| {
                            x < a.width()
                                && y < a.height()
                                && a.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD
                        });
                    if !explicitly_added {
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
