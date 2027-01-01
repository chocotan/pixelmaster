//! cargo run --release -p pm-sdk --example render -- SDK_CONFIG INPUT RECIPE OUTPUT.jpg
//! With local-retouch, repeat `--model-override KEY=PATH` for jawline_side, teeth_blemish,
//! teeth_edge, glasses_glare or glasses_gate.
//! Repeat RECIPE OUTPUT pairs to render successive edits in the same session.
//! Optional env: `PM_RENDER_PREVIEW_EDGE=1200` renders a preview via `session.render_preview`
//! instead of full-resolution `session.export`.
//! Use `--region X,Y,W,H` for an unscaled viewport in oriented output pixels.
//! `PM_SXB_CANDIDATE` selects an isolated SXB research manifest with local-retouch.
use anyhow::{Context, Result};
use pm_sdk::{ExportOptions, PreviewOptions, Recipe, SdkConfig, Session};
use std::path::PathBuf;
fn main() -> Result<()> {
    let mut args = Vec::new();
    let mut region: Option<[u32; 4]> = None;
    let mut argv = std::env::args().skip(1);
    while let Some(arg) = argv.next() {
        if arg == "--region" {
            anyhow::ensure!(
                region.is_none() && std::env::var_os("PM_RENDER_PREVIEW_EDGE").is_none(),
                "select one native region or one preview size"
            );
            let value = argv.next().context("missing --region X,Y,W,H")?;
            let values = value
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<u32>, _>>()?;
            let rect: [u32; 4] = values
                .try_into()
                .ok()
                .context("expected --region X,Y,W,H")?;
            anyhow::ensure!(
                rect[2] > 0 && rect[3] > 0,
                "region dimensions must be positive"
            );
            region = Some(rect);
            continue;
        }
        if arg != "--model-override" {
            args.push(arg);
            continue;
        }
        #[cfg(feature = "local-retouch")]
        {
            let value = argv.next().context("missing --model-override value")?;
            let (key, path) = value
                .split_once('=')
                .filter(|(_, path)| !path.is_empty())
                .context("expected --model-override KEY=PATH")?;
            let path = std::path::Path::new(path);
            match key {
                "jawline_side" => pm_ai::jawline::select_side_candidate(path)?,
                "teeth_blemish" | "teeth_edge" => {
                    pm_ai::retouch_endpoint::teeth::select_candidate(key, path)?
                }
                "glasses_glare" | "glasses_gate" => {
                    pm_ai::retouch_endpoint::glasses::select_candidate(key, path)?
                }
                _ => anyhow::bail!("unsupported --model-override key: {key}"),
            }
        }
        #[cfg(not(feature = "local-retouch"))]
        anyhow::bail!("--model-override requires --features local-retouch");
    }
    anyhow::ensure!(
        args.len() >= 4 && args.len() % 2 == 0,
        "Usage: render [--region X,Y,W,H] SDK_CONFIG INPUT RECIPE OUTPUT.jpg [RECIPE OUTPUT ...]"
    );
    let cfg = SdkConfig::from_file(&args[0])?;
    let warm_ui = std::env::var("PM_RENDER_WARM_UI_SESSION").as_deref() == Ok("1");
    let open_for_export = std::env::var("PM_RENDER_OPEN_FOR_EXPORT").as_deref() == Ok("1");
    let mut ui_session = if warm_ui {
        let mut ui = Session::new(cfg.clone())?;
        ui.open(&args[1])?;
        if ui.config().models_dir.is_some() {
            ui.analyze(false)?;
        }
        let mut warm_recipe = Recipe::default();
        warm_recipe.params.exposure = 0.25;
        warm_recipe.params.contrast = 15.0;
        if let Err(err) = ui.render_preview(
            &warm_recipe,
            PreviewOptions {
                max_width: 1920,
                max_height: 1920,
                neutral_compare: false,
            },
        ) {
            eprintln!(
                "[render-example] warm UI preview skipped under tight interactive VRAM (keeping open UI source/mask caches): {err:#}"
            );
        }
        let snap = ui.gpu_budget_snapshot();
        eprintln!(
            "[render-example] warm UI session resident wgpu_working={} wgpu_idle={} free={:?}",
            snap.wgpu_working_set_bytes, snap.wgpu_idle_pool_bytes, snap.physical_free_bytes
        );
        Some(ui)
    } else {
        None
    };
    let mut session = if let Some(ui) = ui_session.as_ref() {
        let shared = ui.background_cache_handle();
        Session::with_shared_cache(cfg, &shared)?
    } else {
        Session::new(cfg)?
    };
    let _export_vram = if open_for_export {
        Some(session.enter_export_vram_scope())
    } else {
        None
    };
    if open_for_export {
        session.open_for_export(&args[1])?;
    } else {
        session.open(&args[1])?;
    }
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
        render(
            &mut session,
            Recipe::from_file(&pair[0])?,
            PathBuf::from(&pair[1]),
            region,
        )?;
    }
    if let Some(mut ui) = ui_session.take() {
        let after = ui.gpu_budget_snapshot();
        eprintln!(
            "[render-example] post-export snapshot wgpu_working={} wgpu_idle={} pending={} free={:?}",
            after.wgpu_working_set_bytes, after.wgpu_idle_pool_bytes, after.pending_physical_bytes, after.physical_free_bytes
        );
        ui.close();
    }
    session.close();
    Ok(())
}

fn render(
    session: &mut Session,
    recipe: Recipe,
    path: PathBuf,
    region: Option<[u32; 4]>,
) -> Result<()> {
    if let Some([x, y, w, h]) = region {
        let f = session.render_region(&recipe, x, y, w, h, false)?;
        anyhow::ensure!(
            [f.origin_x, f.origin_y, f.pixel_width, f.pixel_height] == [x, y, w, h],
            "native region was clipped or rescaled"
        );
        image::RgbaImage::from_raw(w, h, f.rgba)
            .context("region extent mismatch")?
            .save(&path)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "mode":"region", "outPath":path, "x":x, "y":y, "width":w, "height":h,
                "fullWidth":f.full_width, "fullHeight":f.full_height, "gpuMs":f.gpu_ms,
                "totalNativeMs":f.timings.total_native_ms,
            }))?
        );
    } else if let Ok(raw_edge) = std::env::var("PM_RENDER_PREVIEW_EDGE") {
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
        if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        {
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
        let include_metadata =
            std::env::var("PM_EXPORT_INCLUDE_METADATA").map_or(true, |v| v.trim() != "0");
        let strip_gps = std::env::var("PM_EXPORT_STRIP_GPS").is_ok_and(|v| v.trim() == "1");
        let overwrite = std::env::var("PM_EXPORT_OVERWRITE").map_or(true, |v| v.trim() != "0");
        let result = session.export(
            &recipe,
            ExportOptions {
                path,
                format,
                quality: 95,
                include_metadata,
                strip_gps,
                overwrite,
            },
        )?;
        println!("{}", serde_json::to_string_pretty(&result)?);
    }
    Ok(())
}
