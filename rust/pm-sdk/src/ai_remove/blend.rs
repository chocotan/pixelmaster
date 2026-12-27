//! WYSIWYG overlay compositing, dilation halo rendering, and PNG data-URL encoding
//! for AI Object & Passerby Removal.

use std::io::Cursor;

use anyhow::{Context, Result};
use image::{GrayImage, ImageFormat, RgbaImage};
use pm_ai::{
    inpaint::{dilate_disk_mask, normalize_dilate_px},
    passerby::{combine_passerby_masks_with_bokeh, ScoredPerson},
};

use super::crop::{overlay_scaled_dimensions, resize_mask_bilinear};
use super::mask::{mask_has_active_pixels, MASK_BINARY_THRESHOLD, MASK_OFF, MASK_ON};
use super::AiRemoveRuntime;

const PROTECT_ONLY_FILL_RGBA: [u8; 4] = [46, 204, 113, 30];
const PROTECT_ONLY_BORDER_RGBA: [u8; 4] = [64, 232, 138, 185];
const OBJECT_PROTECT_FILL_RGBA: [u8; 4] = [46, 204, 113, 28];
const OBJECT_PROTECT_BORDER_RGBA: [u8; 4] = [64, 232, 138, 195];
const OBJECT_CORE_FILL_RGBA: [u8; 4] = [238, 43, 91, 135];
const DILATE_FILL_RGBA: [u8; 4] = [238, 43, 91, 60];
const DILATE_BORDER_RGBA: [u8; 4] = [255, 130, 165, 235];
const PASSERBY_PROTECT_FILL_RGBA: [u8; 4] = [46, 204, 113, 35];
const PASSERBY_PROTECT_BORDER_RGBA: [u8; 4] = [64, 232, 138, 210];
const PASSERBY_CORE_FILL_RGBA: [u8; 4] = [238, 43, 91, 135];
const PASSERBY_CORE_BORDER_RGBA: [u8; 4] = [255, 105, 145, 240];

impl AiRemoveRuntime {
    pub(super) fn render_object_wysiwyg_rgba(
        &self,
        w: u32,
        h: u32,
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Option<RgbaImage> {
        let Some(core) = self.last_object_mask.as_ref() else {
            if let Some(pm) = protect_mask {
                if mask_has_active_pixels(pm) {
                    return Some(mask_to_overlay_rgba(
                        pm,
                        PROTECT_ONLY_FILL_RGBA,
                        PROTECT_ONLY_BORDER_RGBA,
                    ));
                }
            }
            return None;
        };
        if !mask_has_active_pixels(core) {
            return None;
        }

        let (ow, oh, scale) = overlay_scaled_dimensions(w, h);
        let small_core = resize_mask_bilinear(core, ow, oh);
        let eff_dil_full = normalize_dilate_px(dilate_px, w, h, self.object_mask_from_sam2);
        let small_dil_r = ((eff_dil_full as f32) * scale).round() as u32;
        let small_dil = if small_dil_r > 0 {
            dilate_disk_mask(&small_core, small_dil_r)
        } else {
            small_core.clone()
        };
        let small_prot = protect_mask.map(|pm| resize_mask_bilinear(pm, ow, oh));

        let mut rgba = RgbaImage::new(ow, oh);
        for y in 0..oh {
            for x in 0..ow {
                if let Some(pm) = small_prot.as_ref() {
                    if pm.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                        let p_edge = is_mask_border(pm, x, y, ow, oh);
                        rgba.put_pixel(
                            x,
                            y,
                            image::Rgba(if p_edge {
                                OBJECT_PROTECT_BORDER_RGBA
                            } else {
                                OBJECT_PROTECT_FILL_RGBA
                            }),
                        );
                        continue;
                    }
                }
                let in_core = small_core.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD;
                let in_dil = small_dil.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD;
                if in_core {
                    rgba.put_pixel(x, y, image::Rgba(OBJECT_CORE_FILL_RGBA));
                } else if in_dil {
                    let is_outer_edge = is_mask_border(&small_dil, x, y, ow, oh);
                    rgba.put_pixel(
                        x,
                        y,
                        image::Rgba(if is_outer_edge {
                            DILATE_BORDER_RGBA
                        } else {
                            DILATE_FILL_RGBA
                        }),
                    );
                }
            }
        }
        Some(rgba)
    }

    pub(super) fn render_object_wysiwyg_overlay(
        &self,
        w: u32,
        h: u32,
        dilate_px: u32,
        protect_mask: Option<&GrayImage>,
    ) -> Result<Option<String>> {
        self.render_object_wysiwyg_rgba(w, h, dilate_px, protect_mask)
            .map(|rgba| encode_rgba_png_data_url(&rgba))
            .transpose()
    }

    /// Re-render passerby highlight overlay as raw RGBA (zero Base64/PNG overhead for native UI).
    pub(super) fn render_passerby_overlay_rgba(
        &self,
        width: u32,
        height: u32,
        selected_ids: &[usize],
        dilate_px: u32,
    ) -> Option<RgbaImage> {
        let has_add = self
            .passerby_custom_add
            .as_ref()
            .map(mask_has_active_pixels)
            .unwrap_or(false);
        let has_sub = self
            .passerby_custom_sub
            .as_ref()
            .map(mask_has_active_pixels)
            .unwrap_or(false);
        if self.last_passersby.is_empty() && !has_add && !has_sub {
            return None;
        }
        Some(passersby_overlay_rgba(
            width,
            height,
            &self.last_passersby,
            Some(selected_ids),
            self.passerby_custom_add.as_ref(),
            self.passerby_custom_sub.as_ref(),
            dilate_px,
        ))
    }

    /// Re-render passerby highlight overlay (detected candidates + manual brush edits + WYSIWYG dilation).
    pub fn render_passerby_overlay_with_edits(
        &self,
        width: u32,
        height: u32,
        selected_ids: &[usize],
        dilate_px: u32,
    ) -> Result<Option<String>> {
        self.render_passerby_overlay_rgba(width, height, selected_ids, dilate_px)
            .map(|rgba| encode_rgba_png_data_url(&rgba))
            .transpose()
    }
}

/// Apply optional active manual Liquify warp to an overlay image so it aligns pixel-for-pixel
/// with the liquified display canvas.
pub(crate) fn overlay_rgba_to_frame(
    rgba: RgbaImage,
    liquify: Option<&crate::liquify::LiquifyState>,
) -> crate::OverlayFrame {
    let (width, height) = rgba.dimensions();
    let raw = rgba.into_raw();
    let pixels = match liquify.filter(|l| l.is_active()) {
        Some(l) => l.warp_rgba_full(&raw, width, height, false),
        None => raw,
    };
    crate::OverlayFrame {
        width,
        height,
        rgba: pixels,
    }
}

#[inline]
fn is_mask_border(img: &GrayImage, x: u32, y: u32, w: u32, h: u32) -> bool {
    x == 0
        || y == 0
        || x + 1 == w
        || y + 1 == h
        || img.get_pixel(x - 1, y)[0] <= MASK_BINARY_THRESHOLD
        || img.get_pixel(x + 1, y)[0] <= MASK_BINARY_THRESHOLD
        || img.get_pixel(x, y - 1)[0] <= MASK_BINARY_THRESHOLD
        || img.get_pixel(x, y + 1)[0] <= MASK_BINARY_THRESHOLD
}

fn mask_to_overlay_rgba(mask: &GrayImage, fill: [u8; 4], border: [u8; 4]) -> RgbaImage {
    let (mw, mh) = mask.dimensions();
    let (ow, oh, _) = overlay_scaled_dimensions(mw, mh);
    let small = resize_mask_bilinear(mask, ow, oh);
    let mut rgba = RgbaImage::new(ow, oh);
    for y in 0..oh {
        for x in 0..ow {
            if small.get_pixel(x, y)[0] <= MASK_BINARY_THRESHOLD {
                continue;
            }
            let is_edge = is_mask_border(&small, x, y, ow, oh);
            rgba.put_pixel(x, y, image::Rgba(if is_edge { border } else { fill }));
        }
    }
    rgba
}

pub(super) fn passersby_overlay_rgba(
    w: u32,
    h: u32,
    items: &[(ScoredPerson, GrayImage)],
    override_selected: Option<&[usize]>,
    custom_add: Option<&GrayImage>,
    custom_sub: Option<&GrayImage>,
    dilate_px: u32,
) -> RgbaImage {
    let (ow, oh, scale) = overlay_scaled_dimensions(w, h);
    let mut rgba = RgbaImage::new(ow, oh);

    let mut to_erase: Vec<(GrayImage, [f32; 4], f32)> = Vec::new();
    let mut protected: Vec<GrayImage> = Vec::new();
    let mut small_protected = GrayImage::new(ow, oh);

    for (person, mask) in items {
        let is_erase = override_selected
            .map(|ids| ids.contains(&person.id))
            .unwrap_or(person.is_passerby);
        let small = resize_mask_bilinear(mask, ow, oh);
        if is_erase {
            to_erase.push((small, person.bbox_norm, person.sharpness_score));
        } else {
            for y in 0..oh {
                for x in 0..ow {
                    if small.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                        small_protected.put_pixel(x, y, image::Luma([MASK_ON]));
                    }
                }
            }
            protected.push(small);
        }
    }

    let mut core_erase = if to_erase.is_empty() {
        GrayImage::new(ow, oh)
    } else {
        combine_passerby_masks_with_bokeh(ow, oh, &to_erase, &protected)
    };

    if let Some(add) = custom_add {
        let small_add = resize_mask_bilinear(add, ow, oh);
        for y in 0..oh {
            for x in 0..ow {
                if small_add.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                    core_erase.put_pixel(x, y, image::Luma([MASK_ON]));
                    small_protected.put_pixel(x, y, image::Luma([MASK_OFF]));
                }
            }
        }
    }
    if let Some(sub) = custom_sub {
        let small_sub = resize_mask_bilinear(sub, ow, oh);
        for y in 0..oh {
            for x in 0..ow {
                if small_sub.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                    core_erase.put_pixel(x, y, image::Luma([MASK_OFF]));
                    small_protected.put_pixel(x, y, image::Luma([MASK_ON]));
                }
            }
        }
    }

    let eff_dil_full = normalize_dilate_px(dilate_px, w, h, !to_erase.is_empty());
    let small_dil_r = ((eff_dil_full as f32) * scale).round() as u32;
    let dil_erase = if small_dil_r > 0 && mask_has_active_pixels(&core_erase) {
        dilate_disk_mask(&core_erase, small_dil_r)
    } else {
        core_erase.clone()
    };

    for y in 0..oh {
        for x in 0..ow {
            if small_protected.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                let edge = is_mask_border(&small_protected, x, y, ow, oh);
                rgba.put_pixel(
                    x,
                    y,
                    image::Rgba(if edge {
                        PASSERBY_PROTECT_BORDER_RGBA
                    } else {
                        PASSERBY_PROTECT_FILL_RGBA
                    }),
                );
                continue;
            }
            if core_erase.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                let edge = is_mask_border(&core_erase, x, y, ow, oh);
                rgba.put_pixel(
                    x,
                    y,
                    image::Rgba(if edge {
                        PASSERBY_CORE_BORDER_RGBA
                    } else {
                        PASSERBY_CORE_FILL_RGBA
                    }),
                );
            } else if dil_erase.get_pixel(x, y)[0] > MASK_BINARY_THRESHOLD {
                let edge = is_mask_border(&dil_erase, x, y, ow, oh);
                rgba.put_pixel(
                    x,
                    y,
                    image::Rgba(if edge {
                        DILATE_BORDER_RGBA
                    } else {
                        DILATE_FILL_RGBA
                    }),
                );
            }
        }
    }

    rgba
}

pub(super) fn passersby_overlay_data_url(
    w: u32,
    h: u32,
    items: &[(ScoredPerson, GrayImage)],
    override_selected: Option<&[usize]>,
    custom_add: Option<&GrayImage>,
    custom_sub: Option<&GrayImage>,
    dilate_px: u32,
) -> Result<String> {
    let rgba = passersby_overlay_rgba(
        w,
        h,
        items,
        override_selected,
        custom_add,
        custom_sub,
        dilate_px,
    );
    encode_rgba_png_data_url(&rgba)
}

fn encode_rgba_png_data_url(rgba: &RgbaImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(rgba.clone())
        .write_to(&mut buf, ImageFormat::Png)
        .context("encode overlay PNG")?;
    Ok(format!("data:image/png;base64,{}", base64_encode(buf.get_ref())))
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}
