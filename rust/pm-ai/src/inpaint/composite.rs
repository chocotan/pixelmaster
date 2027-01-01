//! Feathering, component isolation and ordered writeback into the base raster.
use super::{dilate_disk_mask, regions::Region, AdaptivePatch};
use crate::geometry::edt_sq_2d;
use image::{GrayImage, RgbImage, RgbaImage};

/// Adaptive requests express explicit feather widths in 1024px-normalized
/// units. The low-level composer accepts widths in working pixels.
pub(super) fn resolve_feather_px(
    roi_w: u32,
    roi_h: u32,
    img_w: u32,
    img_h: u32,
    explicit: Option<u32>,
) -> u32 {
    let scaled = explicit.map(|f| {
        let scale = img_w.min(img_h).max(1) as f32 / 1024.0;
        ((f as f32) * scale).round() as u32
    });
    resolve_feather_px_local(roi_w, roi_h, scaled)
}

fn resolve_feather_px_local(w: u32, h: u32, explicit: Option<u32>) -> u32 {
    if let Some(f) = explicit {
        return f.clamp(1, 48);
    }
    let shortest = w.min(h).max(1) as f32;
    (shortest * 0.015).round().clamp(4.0, 16.0) as u32
}

/// Outward-only cosine-feathered patch compositing:
/// - Inside `core_mask` (`dist == 0`): `alpha = 255` (100% predicted background — zero object edge bleed).
/// - Outward feather ring (`0 < dist <= feather_r`, excluding `protect_mask`): smooth cosine `255 -> 0`.
/// - 2px alpha=0 halo outside the feather ring stores predicted RGB so bilinear zoom/export never
///   pulls raw object colors from zero-alpha neighbors.
pub fn compose_patch_outward(
    original: &RgbImage,
    prediction: &RgbImage,
    core_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    feather_px: Option<u32>,
) -> RgbaImage {
    assert_eq!(original.dimensions(), prediction.dimensions());
    assert_eq!(original.dimensions(), core_mask.dimensions());
    let (w, h) = original.dimensions();
    let feather_r = resolve_feather_px_local(w, h, feather_px) as f32;
    let dist_sq = edt_sq_2d(core_mask);
    let max_d = feather_r + 2.0;
    let max_d2 = max_d * max_d;
    let wu = w as usize;

    let mut output = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let source = original.get_pixel(x, y).0;
            if let Some(pm) = protect_mask {
                if pm.get_pixel(x, y)[0] > 127 {
                    output.put_pixel(x, y, image::Rgba([source[0], source[1], source[2], 0]));
                    continue;
                }
            }
            let d2 = dist_sq[y as usize * wu + x as usize];
            if d2 == 0.0 {
                let pred = prediction.get_pixel(x, y).0;
                output.put_pixel(x, y, image::Rgba([pred[0], pred[1], pred[2], 255]));
            } else if d2 <= max_d2 {
                let d = d2.sqrt();
                let pred = prediction.get_pixel(x, y).0;
                if d <= feather_r {
                    let t = (d / feather_r).clamp(0.0, 1.0);
                    let w_cos = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                    let alpha = (w_cos * 255.0).round().clamp(0.0, 255.0) as u8;
                    output.put_pixel(x, y, image::Rgba([pred[0], pred[1], pred[2], alpha]));
                } else {
                    // 2px zero-alpha halo with predicted RGB to prevent straight-alpha color bleed
                    output.put_pixel(x, y, image::Rgba([pred[0], pred[1], pred[2], 0]));
                }
            } else {
                output.put_pixel(x, y, image::Rgba([source[0], source[1], source[2], 0]));
            }
        }
    }
    output
}

/// Legacy inward-only feather helper retained for backward-compatible callers/tests.
pub fn compose_patch(original: &RgbImage, prediction: &RgbImage, mask: &GrayImage) -> RgbaImage {
    assert_eq!(original.dimensions(), prediction.dimensions());
    assert_eq!(original.dimensions(), mask.dimensions());
    let shortest = original.width().min(original.height()).max(1);
    let feather = ((shortest as f32 / 128.0) * 4.0).round().clamp(3.0, 8.0);
    let blurred = image::imageops::blur(mask, feather / 2.2);
    let mut output = RgbaImage::new(original.width(), original.height());
    for y in 0..original.height() {
        for x in 0..original.width() {
            let source = original.get_pixel(x, y).0;
            if mask.get_pixel(x, y)[0] == 0 {
                output.put_pixel(x, y, image::Rgba([source[0], source[1], source[2], 0]));
                continue;
            }
            let alpha = blurred.get_pixel(x, y)[0].max(1);
            let predicted = prediction.get_pixel(x, y).0;
            output.put_pixel(
                x,
                y,
                image::Rgba([predicted[0], predicted[1], predicted[2], alpha]),
            );
        }
    }
    output
}

/// Only the tight patch is returned. Subsequent components see the updated
/// base raster even when the model ran on a higher-resolution source.
pub(super) fn commit_component(
    working_rgb: &mut RgbImage,
    region: Region,
    mut patch_rgba: RgbaImage,
    comp_only_mask: &GrayImage,
    feather_r: u32,
    hd_active: bool,
) -> AdaptivePatch {
    let (fw, fh) = working_rgb.dimensions();
    let (work_rw, work_rh) = comp_only_mask.dimensions();
    let Region {
        component: [bx0, by0, bx1, by1],
        x: rx0,
        y: ry0,
        width: rw,
        height: rh,
    } = region;
    // Isolate this component's outward footprint so overlapping component bounding boxes
    // never duplicate or bleed another component's alpha into this patch.
    let own_footprint = dilate_disk_mask(comp_only_mask, feather_r + 2);
    for y in 0..work_rh {
        for x in 0..work_rw {
            if own_footprint.get_pixel(x, y)[0] <= 127 {
                patch_rgba.get_pixel_mut(x, y).0[3] = 0;
            }
        }
    }

    // Compute tight footprint in working ROI space and base image space
    let sx = work_rw as f32 / rw as f32;
    let sy = work_rh as f32 / rh as f32;
    let pad_base = ((feather_r as f32 / sx.min(sy)).ceil() as u32) + 2;
    let b_px0 = bx0.saturating_sub(pad_base).max(rx0) - rx0;
    let b_py0 = by0.saturating_sub(pad_base).max(ry0) - ry0;
    let b_px1 = (bx1.saturating_add(pad_base)).min(rx0 + rw) - rx0;
    let b_py1 = (by1.saturating_add(pad_base)).min(ry0 + rh) - ry0;
    let b_tw = (b_px1 - b_px0).max(1);
    let b_th = (b_py1 - b_py0).max(1);

    let w_px0 = ((b_px0 as f32 * sx).floor() as u32).min(work_rw.saturating_sub(1));
    let w_py0 = ((b_py0 as f32 * sy).floor() as u32).min(work_rh.saturating_sub(1));
    let w_px1 = ((b_px1 as f32 * sx).ceil() as u32).clamp(w_px0 + 1, work_rw);
    let w_py1 = ((b_py1 as f32 * sy).ceil() as u32).clamp(w_py0 + 1, work_rh);
    let w_tw = (w_px1 - w_px0).max(1);
    let w_th = (w_py1 - w_py0).max(1);

    // Blend into `working_rgb` so subsequent overlapping ROIs see already-erased background
    let base_blend_rgba: std::borrow::Cow<'_, RgbaImage> = if hd_active {
        std::borrow::Cow::Owned(image::imageops::resize(
            &patch_rgba,
            rw,
            rh,
            image::imageops::FilterType::Triangle,
        ))
    } else {
        std::borrow::Cow::Borrowed(&patch_rgba)
    };
    for y in b_py0..(b_py0 + b_th) {
        for x in b_px0..(b_px0 + b_tw) {
            let p = base_blend_rgba.get_pixel(x, y).0;
            if p[3] == 0 {
                continue;
            }
            let a = p[3] as f32 / 255.0;
            let dst = working_rgb.get_pixel(rx0 + x, ry0 + y).0;
            let blended = [
                (dst[0] as f32 * (1.0 - a) + p[0] as f32 * a)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (dst[1] as f32 * (1.0 - a) + p[1] as f32 * a)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (dst[2] as f32 * (1.0 - a) + p[2] as f32 * a)
                    .round()
                    .clamp(0.0, 255.0) as u8,
            ];
            *working_rgb.get_pixel_mut(rx0 + x, ry0 + y) = image::Rgb(blended);
        }
    }

    let tight = image::imageops::crop_imm(&patch_rgba, w_px0, w_py0, w_tw, w_th).to_image();
    let norm_x0 = (rx0 as f32 + w_px0 as f32 / sx) / fw as f32;
    let norm_y0 = (ry0 as f32 + w_py0 as f32 / sy) / fh as f32;
    let norm_x1 = (rx0 as f32 + (w_px0 + w_tw) as f32 / sx) / fw as f32;
    let norm_y1 = (ry0 as f32 + (w_py0 + w_th) as f32 / sy) / fh as f32;
    AdaptivePatch {
        rect_norm: [
            norm_x0.clamp(0.0, 1.0),
            norm_y0.clamp(0.0, 1.0),
            norm_x1.clamp(0.0, 1.0),
            norm_y1.clamp(0.0, 1.0),
        ],
        rgba: tight,
    }
}
