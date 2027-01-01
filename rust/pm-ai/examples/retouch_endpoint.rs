//! Inspect an RGB retouch endpoint on a JPEG/PNG crop using CPU inference.
//!
//! ```text
//! cargo run --offline -p pm-ai --example retouch_endpoint -- \
//!   --preset face_skin_unify --model models/retouch/face_skin_unify.onnx \
//!   --input face.png --output preview.png --degree 50 \
//!   --ort-library /path/to/libonnxruntime.so
//! ```
//!
//! Optional --slider-dir DIR saves 0/25/50/75/100 from one prepared endpoint.
//! This example omits the SDK's region selection, masks and feature protection.

use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pm_ai::retouch_endpoint::{RetouchEndpointModel, RetouchPaths, RetouchPreset, SourceRgb};
use pm_ai::session;

// Three input planes alone do not guarantee compatibility. Other presets
// require a dedicated multi-head decoder or an additional mask.
const RGB_ENDPOINTS: [RetouchPreset; 3] = [
    RetouchPreset::FaceSkinUnify,
    RetouchPreset::EyeRedness,
    RetouchPreset::EyeWhiten,
];

fn save_rgb(path: &Path, image: &SourceRgb) -> Result<()> {
    let width = u32::try_from(image.width())?;
    let height = u32::try_from(image.height())?;
    let pixels = image.pixels().iter().map(|&v| (v*255.0).round().clamp(0.0,255.0) as u8).collect();
    let buffer = image::RgbImage::from_raw(width, height, pixels).context("invalid output extent")?;
    buffer.save(path).with_context(|| format!("save {}", path.display()))
}

fn main() -> Result<()> {
    let choices = RGB_ENDPOINTS.map(RetouchPreset::key).join("|");
    let mut flags = HashMap::<String, String>::new();
    let mut args = std::env::args().skip(1);
    while let Some(key) = args.next() {
        if key == "--help" || key == "-h" {
            println!(
                "retouch_endpoint --preset {choices} --model MODEL.onnx --input CROP.png \
                 --output OUT.png [--degree 0..100] [--ort-library libonnxruntime.so] \
                 [--slider-dir DIR]\n\
                 CPU inference on an unmasked JPEG/PNG crop. Use the matching model for each preset.\n\
                 --report and --reference-manifest are accepted as metadata only."
            );
            return Ok(());
        }
        ensure!(["--preset","--model","--input","--output","--degree","--reference-manifest","--report","--ort-library","--slider-dir"].contains(&key.as_str()), "unknown flag {key}");
        let value = args.next().with_context(|| format!("missing value for {key}"))?;
        ensure!(flags.insert(key.clone(), value).is_none(), "duplicate flag {key}");
    }
    let required = |key: &str| flags.get(key).with_context(|| format!("required {key}; see --help"));
    let key = required("--preset")?;
    let preset = RGB_ENDPOINTS
        .into_iter()
        .find(|preset| preset.key() == key)
        .with_context(|| format!("unsupported unmasked RGB preset '{key}', expected {choices}"))?;
    let degree: f32 = flags.get("--degree").map(String::as_str).unwrap_or("100").parse()?;
    ensure!(degree.is_finite() && (0.0..=100.0).contains(&degree), "degree must be finite in [0,100]");
    let input_path = PathBuf::from(required("--input")?);
    let output_path = PathBuf::from(required("--output")?);
    ensure!(!output_path.exists(), "output exists; refusing overwrite");
    let ext = input_path.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
    ensure!(["jpg","jpeg","png"].contains(&ext.as_str()), "research CLI supports JPEG/PNG only; RAW is not qualified");
    let input = image::open(&input_path)?.to_rgb8();
    let source = SourceRgb::new(input.width() as usize, input.height() as usize,
                               input.as_raw().iter().map(|&v| v as f32 / 255.0).collect())?;
    let mut paths = RetouchPaths::from_model(required("--model")?);
    paths.reference_manifest = flags.get("--reference-manifest").map(PathBuf::from);
    if let Some(report) = flags.get("--report") { paths.report = report.into(); }
    // Configuring a library records a path; it does not load ORT. Degree0 still never loads ORT.
    if let Some(path) = flags.get("--ort-library") { session::configure_ort_library(Path::new(path))?; }
    let mut model = RetouchEndpointModel::new_research(preset, paths)?;
    eprintln!("[retouch] explicit research-only CPU entry id={} preset={} degree={}; not product/RAW/commercial qualification",
              model.identity().id, preset.key(), degree);
    let started = Instant::now();
    if let Some(dir) = flags.get("--slider-dir") {
        let dir = PathBuf::from(dir);
        ensure!(!dir.exists(), "slider directory exists; refusing overwrite");
        std::fs::create_dir_all(&dir)?;
        let prepared = model.prepare(&source)?;
        save_rgb(&output_path, &prepared.at(degree)?)?;
        for d in [0.0,25.0,50.0,75.0,100.0] {
            save_rgb(&dir.join(format!("degree-{d:03.0}.png")), &prepared.at(d)?)?;
        }
        eprintln!("[retouch] one prepared endpoint reused for five slider outputs");
    } else {
        save_rgb(&output_path, &model.process(&source, degree)?)?;
    }
    eprintln!("[retouch] {}x{} elapsed_ms={:.3} session_loaded={} output={}",
              source.width(), source.height(), started.elapsed().as_secs_f64()*1000.0,
              model.session_loaded(), output_path.display());
    Ok(())
}
