//! Debug: decode a photo, run SCRFD on a downscaled mip, print faces,
//! draw boxes under `build/debug/ai` (or `PM_AI_DEBUG_OUTPUT_DIR`).
//! Usage: cargo run -p pm-ai --release --bin aidbg -- <scrfd.onnx> <image> [<pm_landmark_142.onnx> <pm_landmark_ext52.onnx>]

use anyhow::Result;
use std::path::PathBuf;

fn debug_output_dir() -> Result<PathBuf> {
    let directory = std::env::var_os("PM_AI_DEBUG_OUTPUT_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("PM_BUILD_ROOT").map(|root| PathBuf::from(root).join("debug/ai"))
        })
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("build/debug/ai")
        });
    std::fs::create_dir_all(&directory)?;
    Ok(directory)
}

fn main() -> Result<()> {
    let output_dir = debug_output_dir()?;
    let model = std::env::args().nth(1).expect("model path");
    let image = std::env::args().nth(2).expect("image path");
    let lmk142_model = std::env::args().nth(3);
    let lmk52_model = std::env::args().nth(4);

    let d = pm_engine::decode_file(std::path::Path::new(&image))?;
    // analysis input: downscale to <=1280 long edge
    let scale = (d.width.max(d.height) + 1279) / 1280;
    let (aw, ah) = (d.width / scale, d.height / scale);
    let full = pm_ai::f16_to_rgb8(d.width, d.height, &d.pixels_f16);
    let small = image::imageops::resize(&full, aw, ah, image::imageops::FilterType::Triangle);

    let t0 = std::time::Instant::now();
    let mut det = pm_ai::scrfd::Scrfd::new(&model)?;
    let mut faces = det.detect(&small)?;
    if let (Some(lm142), Some(lm52)) = (&lmk142_model, &lmk52_model) {
        let mut lmk = pm_ai::landmark::Landmark194::new(lm142, lm52)?;
        for f in faces.iter_mut() {
            if let Ok(out) = lmk.infer(&small, &f.bbox) {
                f.landmarks = pm_ai::anatomy::project_lm194_to_lm106(&out.landmarks_194);
                f.landmarks_194 = Some(out.landmarks_194);
            }
        }
        println!(
            "landmarks_194: {} pts/face",
            faces
                .first()
                .and_then(|f| f.landmarks_194.as_ref())
                .map(|v| v.len())
                .unwrap_or(0)
        );
        if let Some(f) = faces.first() {
            let j = serde_json::to_string(&f.landmarks_194).unwrap();
            let landmarks_path = output_dir.join("landmarks_194.json");
            std::fs::write(&landmarks_path, j).unwrap();
            println!(
                "landmarks json: {} (img {}x{})",
                landmarks_path.display(),
                aw,
                ah
            );
        }
    }
    let ms = t0.elapsed().as_millis();
    println!(
        "{} face(s) in {}ms (analysis {}x{}, src {}x{}):",
        faces.len(),
        ms,
        aw,
        ah,
        d.width,
        d.height
    );
    for (i, f) in faces.iter().enumerate() {
        let s = scale as f32;
        println!(
            "  #{i} score={:.2} bbox=[{:.0},{:.0},{:.0},{:.0}] (src px)",
            f.score,
            f.bbox[0] * s,
            f.bbox[1] * s,
            f.bbox[2] * s,
            f.bbox[3] * s
        );
    }

    // draw boxes on a 1024 preview
    let pw = 1024u32;
    let ph = (1024 * d.height / d.width).min(4096);
    let mut vis = image::imageops::resize(&full, pw, ph, image::imageops::FilterType::Triangle);
    let vs = pw as f32 / aw as f32;
    for f in &faces {
        let [x1, y1, x2, y2] = f.bbox.map(|v| (v * vs) as i32);
        for x in x1..x2 {
            for (xx, yy) in [(x, y1), (x, y2 - 1)] {
                if xx >= 0 && yy >= 0 && (xx as u32) < pw && (yy as u32) < ph {
                    vis.put_pixel(xx as u32, yy as u32, image::Rgb([255, 64, 64]));
                }
            }
        }
        for y in y1..y2 {
            for (xx, yy) in [(x1, y), (x2 - 1, y)] {
                if xx >= 0 && yy >= 0 && (xx as u32) < pw && (yy as u32) < ph {
                    vis.put_pixel(xx as u32, yy as u32, image::Rgb([255, 64, 64]));
                }
            }
        }
        for lp in f.landmarks_194.as_deref().unwrap_or(&f.landmarks) {
            let (kx, ky) = ((lp[0] * vs) as i32, (lp[1] * vs) as i32);
            if kx >= 0 && ky >= 0 && (kx as u32) < pw && (ky as u32) < ph {
                vis.put_pixel(kx as u32, ky as u32, image::Rgb([80, 140, 255]));
            }
        }
        for kp in f.kps {
            let (kx, ky) = ((kp[0] * vs) as i32, (kp[1] * vs) as i32);
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (xx, yy) = (kx + dx, ky + dy);
                    if xx >= 0 && yy >= 0 && (xx as u32) < pw && (yy as u32) < ph {
                        vis.put_pixel(xx as u32, yy as u32, image::Rgb([64, 255, 96]));
                    }
                }
            }
        }
    }
    let annotated_path = output_dir.join("ai_debug.png");
    vis.save(&annotated_path)?;
    println!("annotated: {}", annotated_path.display());
    Ok(())
}
