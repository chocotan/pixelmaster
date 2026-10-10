//! Deterministic cosmetic pixel checks using generated texture and semantic masks.
use anyhow::{ensure, Context, Result};
use pm_engine::{decode_file, AdjustParams, Frame, ProductHalideEngine};
use std::path::PathBuf;

fn save(frame: &Frame, path: PathBuf) -> Result<()> {
    image::save_buffer(path, &frame.rgba, frame.width, frame.height, image::ExtendedColorType::Rgba8)?;
    Ok(())
}

fn main() -> Result<()> {
    let worker = std::env::args().nth(1).context("portraitcheck <worker> <output>")?;
    let out = PathBuf::from(std::env::args().nth(2).context("missing output directory")?);
    std::fs::create_dir_all(&out)?;
    let (width, height) = (512u32, 384u32);
    let source = image::RgbImage::from_fn(width, height, |x, y| {
        let checker = if (x / 6 + y / 6) % 2 == 0 { 0.07 } else { -0.07 };
        let level = 0.25 + 0.45 * x as f32 / width as f32;
        image::Rgb([level + 0.12 + checker, level + checker * 0.4, level - 0.08 - checker * 0.2]
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8))
    });
    let source_path = out.join("generated-skin-texture.png");
    source.save(&source_path)?;
    let engine = ProductHalideEngine::spawn(worker)?;
    engine.load_source(&decode_file(&source_path)?)?;
    let mut results = Vec::new();
    for field in ["keepTexture", "deoil", "skinTexture", "skinWhiten", "skinRuddy", "faceBright",
                  "faceSkinUniform", "bodySkinUniform", "darkCircle", "teethWhite", "eyeBright", "eyeRed"] {
        let mut mask = vec![0; (width * height * 4) as usize];
        let mut bank = vec![0; (width * height * 68) as usize];
        let eye_control = matches!(field, "teethWhite" | "eyeBright" | "eyeRed");
        for y in height/4..height*3/4 {
            for x in width/4..width*3/4 {
                let i = (y * width + x) as usize;
                mask[i*4..i*4+4].copy_from_slice(&[255, if eye_control {255} else {0}, 255, 255]);
                for semantic in [7, 9, 15] { bank[i*68+semantic] = 255; }
                if (width/2-16..width/2+16).contains(&x) { bank[i*68+16] = 255; }
            }
        }
        engine.set_face_mask_rgba(width, height, &mask)?;
        engine.set_local_mask_bank(width, height, 68, &bank)?;
        let mut base = AdjustParams::default();
        if field == "keepTexture" { base.skin_smooth = 60.0; }
        let baseline = engine.render_rgba(width, height, &base)?;
        let mut value = serde_json::to_value(base)?;
        value[field] = serde_json::json!(if field == "keepTexture" { 0.0 } else { 80.0 });
        let adjusted: AdjustParams = serde_json::from_value(value)?;
        let changed = engine.render_rgba(width, height, &adjusted)?;
        let restored = engine.render_rgba(width, height, &base)?;
        let (mut target_sum, mut target_count, mut outside_max, mut iris_max) = (0u64, 0u64, 0u8, 0u8);
        let mut signed = [0i64; 3];
        for y in 0..height {
            for x in 0..width {
                let i = ((y*width+x)*4) as usize;
                for c in 0..3 {
                    let difference = baseline.rgba[i+c].abs_diff(changed.rgba[i+c]);
                    if x > width/4+16 && x < width*3/4-16 && y > height/4+16 && y < height*3/4-16 {
                        target_sum += u64::from(difference);
                        target_count += 1;
                        signed[c] += i64::from(changed.rgba[i+c]) - i64::from(baseline.rgba[i+c]);
                    }
                    if x < width/4-16 || x > width*3/4+16 || y < height/4-16 || y > height*3/4+16 {
                        outside_max = outside_max.max(difference);
                    }
                    if field == "eyeRed" && (width/2-8..width/2+8).contains(&x) && (height/4+16..height*3/4-16).contains(&y) {
                        iris_max = iris_max.max(difference);
                    }
                }
            }
        }
        let target_mae = target_sum as f64 / target_count as f64;
        save(&baseline, out.join(format!("{field}-baseline.png")))?;
        save(&changed, out.join(format!("{field}-adjusted.png")))?;
        let direction_ok = match field {
            "deoil" => signed.iter().sum::<i64>() < 0,
            "skinWhiten" | "faceBright" | "darkCircle" | "teethWhite" | "eyeBright" => signed.iter().sum::<i64>() > 0,
            "skinRuddy" => signed[0] > signed[1] && signed[0] > signed[2],
            "eyeRed" => signed[0] < 0 && signed[1] >= 0 && signed[2] >= 0,
            _ => true,
        };
        let passed = target_mae > 0.01 && outside_max <= 1 && iris_max <= 1 && direction_ok && baseline.rgba == restored.rgba;
        results.push(serde_json::json!({"field":field,"target_mae":target_mae,"outside_max":outside_max,
            "iris_max":iris_max,"direction_ok":direction_ok,"signed_channel_delta":signed,"reset_exact":baseline.rgba == restored.rgba,"passed":passed}));
        println!("{} {field}: target MAE={target_mae:.5}, outside max={outside_max}, iris max={iris_max}", if passed {"PASS"} else {"FAIL"});
    }
    std::fs::write(out.join("results.json"), serde_json::to_vec_pretty(&results)?)?;
    ensure!(results.iter().all(|row| row["passed"] == true), "cosmetic pixel contracts failed");
    Ok(())
}
