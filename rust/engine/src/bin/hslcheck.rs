//! A/B render harness for visual checks without tonecheck's release
//! provenance. Renders a RAW at preview size with neutral params and with an
//! HSL preset, writing both as PNGs.
//!
//! Usage:
//!   PM_HALIDE_WORKER=... cargo run -p pm-engine --release --bin hslcheck -- <RAW> <OUT_DIR>

use anyhow::{Context, Result};
use pm_engine::{decode_file, AdjustParams, ProductHalideEngine};

fn save_png(frame: &pm_engine::Frame, path: &std::path::Path) -> Result<()> {
    image::save_buffer(
        path,
        &frame.rgba,
        frame.width,
        frame.height,
        image::ExtendedColorType::Rgba8,
    )
    .with_context(|| format!("write {}", path.display()))
}

fn main() -> Result<()> {
    let raw = std::env::args()
        .nth(1)
        .context("usage: hslcheck <RAW> <OUT_DIR>")?;
    let out_dir = std::env::args().nth(2).context("missing OUT_DIR")?;
    let worker = std::env::var("PM_HALIDE_WORKER").context("PM_HALIDE_WORKER required")?;

    let engine = ProductHalideEngine::spawn(worker)?;
    let decoded = decode_file(std::path::Path::new(&raw))?;
    engine.load_source(&decoded)?;
    let (sw, sh) = engine.source_size().context("no source size")?;
    let out_w = 960u32;
    let out_h = (out_w as u64 * sh as u64 / sw as u64) as u32;

    std::fs::create_dir_all(&out_dir)?;
    let out = std::path::Path::new(&out_dir);

    let neutral = engine.render_rgba(out_w, out_h, &AdjustParams::default())?;
    save_png(&neutral, &out.join("neutral.png"))?;

    let mut maxed = AdjustParams::default();
    maxed.hsl[1] = [0.0, 0.0, 100.0]; // orange lightness, full travel
    let lightness = engine.render_rgba(out_w, out_h, &maxed)?;
    save_png(&lightness, &out.join("orange-lightness-100.png"))?;

    println!(
        "wrote {} and {} ({out_w}x{out_h})",
        "neutral.png", "orange-lightness-100.png"
    );
    Ok(())
}
