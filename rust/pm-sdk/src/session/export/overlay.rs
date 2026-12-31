//! Post-render export overlays: gallery borders, text watermarks, and RGBA logo watermarks.

use crate::{ExportDeliveryOptions, WatermarkPosition};
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use anyhow::{Context, Result};
use std::path::Path;
use std::sync::OnceLock;

static SYSTEM_FONT_BYTES: OnceLock<Option<Vec<u8>>> = OnceLock::new();

fn load_system_font_bytes() -> Option<&'static [u8]> {
    SYSTEM_FONT_BYTES
        .get_or_init(|| {
            if let Some(p) = std::env::var_os("PM_CJK_FONT").filter(|v| !v.is_empty()) {
                if let Ok(bytes) = std::fs::read(p) {
                    if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                        return Some(bytes);
                    }
                }
            }
            #[cfg(target_os = "linux")]
            if let Ok(out) = std::process::Command::new("fc-match")
                .args(["-f", "%{file}", ":lang=zh-cn"])
                .output()
            {
                let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !path.is_empty() {
                    if let Ok(bytes) = std::fs::read(path) {
                        if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                            return Some(bytes);
                        }
                    }
                }
            }
            for candidate in [
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "C:\\Windows\\Fonts\\msyh.ttc",
                "C:\\Windows\\Fonts\\segoeui.ttf",
                "/System/Library/Fonts/PingFang.ttc",
                "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
            ] {
                if let Ok(bytes) = std::fs::read(candidate) {
                    if FontRef::try_from_slice_and_index(&bytes, 0).is_ok() {
                        return Some(bytes);
                    }
                }
            }
            None
        })
        .as_deref()
}

pub(super) fn apply_border_and_watermark(
    frame: &mut pm_engine::Frame,
    delivery: &ExportDeliveryOptions,
) -> Result<()> {
    if !delivery.has_frame_overlay() {
        return Ok(());
    }
    if delivery.border_width_pct > 0.01 {
        apply_border(
            frame,
            delivery.border_width_pct.clamp(0.0, 20.0),
            delivery.border_color_rgb,
        );
    }
    let opacity = delivery.watermark_opacity.clamp(0.05, 1.0);
    if let Some(img_path) = delivery.watermark_image_path.as_deref() {
        apply_image_watermark(frame, img_path, opacity, delivery.watermark_position)?;
    }
    if let Some(text) = delivery
        .watermark_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        apply_text_watermark(frame, text, opacity, delivery.watermark_position);
    }
    Ok(())
}

fn apply_border(frame: &mut pm_engine::Frame, pct: f32, rgb: [u8; 3]) {
    let min_edge = frame.width.min(frame.height);
    let pad = (f64::from(min_edge) * (f64::from(pct) * 0.01)).round() as u32;
    if pad == 0 {
        return;
    }
    let new_w = frame.width.saturating_add(pad * 2);
    let new_h = frame.height.saturating_add(pad * 2);
    let mut out = vec![0u8; (new_w as usize) * (new_h as usize) * 4];
    for px in out.chunks_exact_mut(4) {
        px[0] = rgb[0];
        px[1] = rgb[1];
        px[2] = rgb[2];
        px[3] = 255;
    }
    let src_row_bytes = (frame.width as usize) * 4;
    let dst_stride = (new_w as usize) * 4;
    let pad_bytes = (pad as usize) * 4;
    for y in 0..frame.height as usize {
        let src_off = y * src_row_bytes;
        let dst_off = (y + pad as usize) * dst_stride + pad_bytes;
        out[dst_off..dst_off + src_row_bytes]
            .copy_from_slice(&frame.rgba[src_off..src_off + src_row_bytes]);
    }
    frame.width = new_w;
    frame.height = new_h;
    frame.rgba = out;
}

fn anchor_origin(
    frame_w: u32,
    frame_h: u32,
    item_w: u32,
    item_h: u32,
    pos: WatermarkPosition,
) -> (i32, i32) {
    let fw = frame_w as i32;
    let fh = frame_h as i32;
    let iw = item_w as i32;
    let ih = item_h as i32;
    let margin = ((fw.min(fh) as f32) * 0.03).round().clamp(10.0, 96.0) as i32;
    let x = match pos {
        WatermarkPosition::TopLeft | WatermarkPosition::MiddleLeft | WatermarkPosition::BottomLeft => {
            margin
        }
        WatermarkPosition::TopCenter
        | WatermarkPosition::Center
        | WatermarkPosition::BottomCenter => (fw - iw) / 2,
        WatermarkPosition::TopRight
        | WatermarkPosition::MiddleRight
        | WatermarkPosition::BottomRight => fw - iw - margin,
    };
    let y = match pos {
        WatermarkPosition::TopLeft | WatermarkPosition::TopCenter | WatermarkPosition::TopRight => {
            margin
        }
        WatermarkPosition::MiddleLeft
        | WatermarkPosition::Center
        | WatermarkPosition::MiddleRight => (fh - ih) / 2,
        WatermarkPosition::BottomLeft
        | WatermarkPosition::BottomCenter
        | WatermarkPosition::BottomRight => fh - ih - margin,
    };
    (x.max(0), y.max(0))
}

#[inline]
fn blend_pixel(dst: &mut [u8], sr: u8, sg: u8, sb: u8, sa: f32) {
    let a = sa.clamp(0.0, 1.0);
    if a <= 1e-4 {
        return;
    }
    let inv = 1.0 - a;
    dst[0] = (dst[0] as f32 * inv + sr as f32 * a).round().clamp(0.0, 255.0) as u8;
    dst[1] = (dst[1] as f32 * inv + sg as f32 * a).round().clamp(0.0, 255.0) as u8;
    dst[2] = (dst[2] as f32 * inv + sb as f32 * a).round().clamp(0.0, 255.0) as u8;
}

fn apply_image_watermark(
    frame: &mut pm_engine::Frame,
    path: &Path,
    opacity: f32,
    pos: WatermarkPosition,
) -> Result<()> {
    let logo = image::open(path)
        .with_context(|| format!("open watermark image {}", path.display()))?
        .into_rgba8();
    if logo.width() == 0 || logo.height() == 0 || frame.width < 16 || frame.height < 16 {
        return Ok(());
    }
    let max_logo_edge = ((frame.width.min(frame.height) as f32) * 0.18).round().max(16.0) as u32;
    let src_max = logo.width().max(logo.height());
    let scaled = if src_max > max_logo_edge {
        let scale = max_logo_edge as f32 / src_max as f32;
        let tw = ((logo.width() as f32) * scale).round().max(1.0) as u32;
        let th = ((logo.height() as f32) * scale).round().max(1.0) as u32;
        image::imageops::resize(&logo, tw, th, image::imageops::FilterType::Lanczos3)
    } else {
        logo
    };
    let (ox, oy) = anchor_origin(frame.width, frame.height, scaled.width(), scaled.height(), pos);
    let fw = frame.width as usize;
    let fh = frame.height as usize;
    for ly in 0..scaled.height() {
        let dy = oy + ly as i32;
        if dy < 0 || dy as usize >= fh {
            continue;
        }
        for lx in 0..scaled.width() {
            let dx = ox + lx as i32;
            if dx < 0 || dx as usize >= fw {
                continue;
            }
            let p = scaled.get_pixel(lx, ly);
            let a = (p[3] as f32 / 255.0) * opacity;
            if a > 1e-4 {
                let off = (dy as usize * fw + dx as usize) * 4;
                blend_pixel(&mut frame.rgba[off..off + 4], p[0], p[1], p[2], a);
            }
        }
    }
    Ok(())
}

fn apply_text_watermark(
    frame: &mut pm_engine::Frame,
    text: &str,
    opacity: f32,
    pos: WatermarkPosition,
) {
    let px_height = ((frame.width.min(frame.height) as f32) * 0.032).clamp(14.0, 128.0);
    if let Some(font_bytes) = load_system_font_bytes() {
        if let Ok(font) = FontRef::try_from_slice_and_index(font_bytes, 0) {
            let scale = PxScale::from(px_height);
            let scaled = font.as_scaled(scale);
            let mut glyphs = Vec::new();
            let mut caret_x = 0.0f32;
            let mut prev = None;
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for ch in text.chars() {
                let gid = scaled.glyph_id(ch);
                if let Some(p) = prev {
                    caret_x += scaled.kern(p, gid);
                }
                let glyph = gid.with_scale_and_position(scale, ab_glyph::point(caret_x, scaled.ascent()));
                if let Some(outlined) = font.outline_glyph(glyph) {
                    let b = outlined.px_bounds();
                    min_x = min_x.min(b.min.x);
                    min_y = min_y.min(b.min.y);
                    max_x = max_x.max(b.max.x);
                    max_y = max_y.max(b.max.y);
                    glyphs.push(outlined);
                }
                caret_x += scaled.h_advance(gid);
                prev = Some(gid);
            }
            if !glyphs.is_empty() && max_x > min_x && max_y > min_y {
                let tw = (max_x - min_x).ceil() as u32;
                let th = (max_y - min_y).ceil() as u32;
                let (ox, oy) = anchor_origin(frame.width, frame.height, tw, th, pos);
                let fw = frame.width as i32;
                let fh = frame.height as i32;
                let shift_x = ox - min_x.floor() as i32;
                let shift_y = oy - min_y.floor() as i32;
                for outlined in &glyphs {
                    let bounds = outlined.px_bounds();
                    let bx = bounds.min.x as i32;
                    let by = bounds.min.y as i32;
                    outlined.draw(|gx, gy, cov| {
                        let px = bx + gx as i32 + shift_x;
                        let py = by + gy as i32 + shift_y;
                        let a = cov * opacity;
                        if a <= 1e-4 {
                            return;
                        }
                        if px + 1 >= 0 && px + 1 < fw && py + 1 >= 0 && py + 1 < fh {
                            let soff = ((py + 1) as usize * fw as usize + (px + 1) as usize) * 4;
                            blend_pixel(&mut frame.rgba[soff..soff + 4], 12, 12, 14, a * 0.55);
                        }
                        if px >= 0 && px < fw && py >= 0 && py < fh {
                            let off = (py as usize * fw as usize + px as usize) * 4;
                            blend_pixel(&mut frame.rgba[off..off + 4], 255, 255, 255, a);
                        }
                    });
                }
                return;
            }
        }
    }
    // Minimal deterministic bitmap fallback when zero system fonts are present (e.g., slim CI containers).
    let block_scale = (px_height / 7.0).round().clamp(2.0, 12.0) as i32;
    let char_count = text.chars().count().min(32) as i32;
    let bw = (char_count * 6 * block_scale).max(block_scale) as u32;
    let bh = (7 * block_scale) as u32;
    let (ox, oy) = anchor_origin(frame.width, frame.height, bw, bh, pos);
    let fw = frame.width as i32;
    let fh = frame.height as i32;
    for py in oy..(oy + bh as i32).min(fh) {
        for px in ox..(ox + bw as i32).min(fw) {
            let off = (py as usize * fw as usize + px as usize) * 4;
            blend_pixel(&mut frame.rgba[off..off + 4], 255, 255, 255, opacity * 0.8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn border_and_watermarks_modify_export_frame() {
        let mut frame = pm_engine::Frame {
            width: 200,
            height: 150,
            rgba: vec![32u8; 200 * 150 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        for px in frame.rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let temp_logo = tempfile::Builder::new().suffix(".png").tempfile().unwrap();
        let mut logo = image::RgbaImage::new(24, 24);
        for px in logo.pixels_mut() {
            *px = image::Rgba([240, 60, 40, 255]);
        }
        logo.save(temp_logo.path()).unwrap();

        let delivery = ExportDeliveryOptions {
            border_width_pct: 5.0,
            border_color_rgb: [250, 250, 250],
            watermark_text: Some("PixelMaster Test".into()),
            watermark_image_path: Some(temp_logo.path().to_path_buf()),
            watermark_opacity: 0.85,
            watermark_position: WatermarkPosition::BottomRight,
            ..Default::default()
        };
        apply_border_and_watermark(&mut frame, &delivery).unwrap();
        // min(200,150)*5% = 7.5 -> pad = 8px on each side
        assert_eq!(frame.width, 216);
        assert_eq!(frame.height, 166);
        // Corner pixel belongs to border
        assert_eq!(&frame.rgba[0..3], &[250, 250, 250]);
        // Interior contains modified pixels from watermarks (differing from [32,32,32])
        let mut modified_interior = 0usize;
        for y in 8..158 {
            for x in 8..208 {
                let off = (y * frame.width as usize + x) * 4;
                if frame.rgba[off] != 32 || frame.rgba[off + 1] != 32 || frame.rgba[off + 2] != 32 {
                    modified_interior += 1;
                }
            }
        }
        assert!(modified_interior > 50, "expected watermark pixels modified");
    }
}
