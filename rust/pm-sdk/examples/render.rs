//! cargo run --release -p pm-sdk --example render -- SDK_CONFIG INPUT RECIPE OUTPUT.jpg
//! Repeat RECIPE OUTPUT pairs to render successive edits in the same session.
//! Optional env: `PM_RENDER_PREVIEW_EDGE=1200` renders a preview via `session.render_preview`
//! instead of full-resolution `session.export`.
//! `PM_SXB_CANDIDATE` selects an isolated SXB research manifest with local-retouch.
use anyhow::{Context, Result};
use pm_sdk::{ExportOptions, PreviewOptions, Recipe, SdkConfig, Session};
use std::path::PathBuf;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() >= 4 && args.len() % 2 == 0, "Usage: render SDK_CONFIG INPUT RECIPE OUTPUT.jpg [RECIPE OUTPUT ...]");
    let mut session = Session::new(SdkConfig::from_file(&args[0])?)?;
    session.open(&args[1])?;
    if session.config().models_dir.is_some() {
        session.analyze(false)?;
    }
    if let Some(path) = std::env::var_os("PM_SXB_CANDIDATE") {
        #[cfg(feature = "local-retouch")]
        session.select_sxb_candidate_for_preview_and_export(PathBuf::from(path))?;
        #[cfg(not(feature = "local-retouch"))]
        anyhow::bail!("SXB candidate {:?} requires --features local-retouch", path);
    }
    for pair in args[2..].chunks_exact(2) {
        render(&mut session, Recipe::from_file(&pair[0])?, PathBuf::from(&pair[1]))?;
    }
    session.close();
    Ok(())
}

fn render(session: &mut Session, recipe: Recipe, path: PathBuf) -> Result<()> {
    if let Ok(raw_edge) = std::env::var("PM_RENDER_PREVIEW_EDGE") {
        let edge: u32 = raw_edge
            .trim()
            .parse()
            .context("PM_RENDER_PREVIEW_EDGE must be a positive integer")?;
        anyhow::ensure!(edge > 0, "PM_RENDER_PREVIEW_EDGE must be > 0");
        let frame = session.render_preview(
            &recipe,
            PreviewOptions {
                max_width: edge,
                max_height: edge,
                neutral_compare: false,
            },
        )?;
        let img = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
            .context("preview frame extent mismatch")?;
        if path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg")) {
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(&path)?;
        } else {
            img.save(&path)?;
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "mode": "preview",
                "outPath": path.display().to_string(),
                "width": frame.width,
                "height": frame.height,
                "gpuMs": frame.gpu_ms,
                "totalNativeMs": frame.timings.total_native_ms,
            }))?
        );
    } else {
        let format = path
            .extension()
            .and_then(|s| s.to_str())
            .context("output extension required")?
            .to_string();
        let result = session.export(&recipe, ExportOptions { path, format, quality: 95 })?;
        println!("{}", serde_json::to_string_pretty(&result)?);
    }
    Ok(())
}
