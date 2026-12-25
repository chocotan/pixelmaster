//! Reproducible source-space retouch probe. No adjustments or display transforms.
use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use std::path::PathBuf;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let path = PathBuf::from(args.first().context("photo path")?);
    let out = PathBuf::from(args.get(1).context("output directory")?);
    std::fs::create_dir_all(&out)?;
    let models = PathBuf::from(std::env::var("PM_MODELS")?);
    let key =
        pm_ai::analysis_cache::AnalysisCacheKey::for_photo(&path, &models).context("cache key")?;
    let analysis = pm_ai::analysis_cache::read(&key).context("cached face metadata required")?;
    let decoded = pm_engine::decode_file(&path)?;
    let (sw, sh) = (decoded.width, decoded.height);
    let (pw, ph) = (analysis.proxy_width, analysis.proxy_height);
    let channel = |x: u32, y: u32, c: usize| {
        let i = (y as usize * sw as usize + x as usize) * 8 + c * 2;
        let mut v = half::f16::from_le_bytes([decoded.pixels_f16[i], decoded.pixels_f16[i + 1]])
            .to_f32()
            .clamp(0., 1.);
        if decoded.is_linear() {
            v = pm_engine::linear_to_srgb(v);
        }
        v
    };
    let mut proxy = RgbImage::new(pw, ph);
    for y in 0..ph {
        for x in 0..pw {
            let sx = x as f32 * (sw - 1) as f32 / (pw - 1).max(1) as f32;
            let sy = y as f32 * (sh - 1) as f32 / (ph - 1).max(1) as f32;
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;
            proxy.put_pixel(
                x,
                y,
                Rgb(std::array::from_fn(|c| {
                    let top = channel(x0, y0, c) * (1. - tx) + channel(x1, y0, c) * tx;
                    let bot = channel(x0, y1, c) * (1. - tx) + channel(x1, y1, c) * tx;
                    ((top * (1. - ty) + bot * ty) * 255.).round() as u8
                })),
            );
        }
    }
    proxy.save(out.join("proxy.png"))?;
    let face = &analysis.context.faces[0];
    let bbox = [
        face.bbox[0] * (pw - 1) as f32 / (sw - 1) as f32,
        face.bbox[1] * (ph - 1) as f32 / (sh - 1) as f32,
        face.bbox[2] * (pw - 1) as f32 / (sw - 1) as f32,
        face.bbox[3] * (ph - 1) as f32 / (sh - 1) as f32,
    ];
    let mut retoucher = pm_ai::retouch::SkinRetoucher::new(
        &models.join("skin_retouch_detection.onnx").to_string_lossy(),
        &models
            .join("skin_retouch_inpainting.onnx")
            .to_string_lossy(),
        &models.join("skin_retouch_abpn.onnx").to_string_lossy(),
    )?;
    let (rect, pred) = retoucher.infer(&proxy, &bbox)?;
    pred.save(out.join("rust_prediction.png"))?;
    let roi = image::imageops::crop_imm(&proxy, rect[0], rect[1], rect[2], rect[3]).to_image();
    roi.save(out.join("input_roi.png"))?;
    let sr = analysis.retouch_patches[0].source_rect;
    let source_roi = RgbImage::from_fn(sr[2], sr[3], |x, y| {
        Rgb(std::array::from_fn(|c| {
            (channel(sr[0] + x, sr[1] + y, c) * 255.).round() as u8
        }))
    });
    source_roi.save(out.join("source_roi.png"))?;
    std::fs::write(
        out.join("metadata.json"),
        serde_json::to_vec_pretty(
            &serde_json::json!({"proxy_rect":rect,"source_rect":sr,"face_bbox":face.bbox,"proxy_face_bbox":bbox,"source_size":[sw,sh],"proxy_size":[pw,ph]}),
        )?,
    )?;
    println!("retouch probe saved to {}", out.display());
    Ok(())
}
