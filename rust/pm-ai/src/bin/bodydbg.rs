use anyhow::Result;
use std::io::{BufRead, Write};

// One JSON [image_path, boxes_xyxy] per line. V5 returns raw argmax with
// letterbox geometry. Clean30 returns owner-gated labels and a source-edge transform.
fn crop_stream(model: &str) -> Result<()> {
    let mut parser = pm_ai::body_parser::BodyParser::new_cpu(model)?;
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let (path, boxes): (String, Vec<[f32; 4]>) = serde_json::from_str(&line?)?;
        let img = image::open(path)?.to_rgb8();
        for bbox in boxes {
            let classes = if parser.is_clean() {
                let crop = parser.parse_clean_crop(&img, bbox)?;
                serde_json::to_writer(&mut out, &serde_json::json!({"schema":"clean30", "rect":crop.rect, "origin":crop.origin, "step":crop.step}))?;
                crop.owned_classes()
            } else {
                let crop = parser.parse_crop(&img, bbox)?;
                let geom = crop.geometry;
                serde_json::to_writer(&mut out, &(crop.rect, geom.resized_hw, geom.pad_ltrb))?;
                crop.classes
            };
            out.write_all(b"\n")?;
            out.write_all(&classes)?;
            out.flush()?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: bodydbg <model.onnx> <image|--crop-stream>");
    if args[2] == "--crop-stream" {
        return crop_stream(&args[1]);
    }
    let img = image::open(&args[2])?.to_rgb8();
    let mut parser = pm_ai::body_parser::BodyParser::new(&args[1])?;
    let (classes, skin): (_, &[u8]) = if parser.is_clean() {
        let bbox = [0., 0., img.width() as f32, img.height() as f32];
        (parser.parse_clean_crop(&img, bbox)?.owned_classes(), &[10, 13, 14, 15, 16, 17, 23])
    } else {
        (parser.parse_frame(&img)?.classes, &[3, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 20, 21, 22])
    };
    let all_skin: Vec<_> = classes.iter().map(|c| u8::from(skin.contains(c)) * 255).collect();
    let output = std::env::var_os("PM_AI_DEBUG_OUTPUT_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("PM_BUILD_ROOT")
                .map(|root| std::path::PathBuf::from(root).join("debug/ai"))
        })
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| std::path::PathBuf::from("."))
                .join("build/debug/ai")
        })
        .join("pm_body_mask.png");
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(
        &output,
        &all_skin,
        384,
        512,
        image::ExtendedColorType::L8,
    )?;
    Ok(())
}
