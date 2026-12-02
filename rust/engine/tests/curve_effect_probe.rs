//! Probe: does set_curve_points actually change rendered pixels?

use pm_engine::{AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding};
use std::path::PathBuf;

fn worker_path() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PM_HALIDE_WORKER") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    ProductHalideEngine::resolve_worker_path().ok()
}

fn synthetic_source(width: u32, height: u32) -> DecodedImage {
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let t = (x + y) as f32 / (width + height) as f32;
            for v in [0.10 + 0.50 * t, 0.20 + 0.30 * t, 0.30 + 0.20 * t, 1.0] {
                pixels.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16: pixels,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: ExifInfo::default(),
    }
}

#[test]
fn curve_points_change_rendered_pixels() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping: worker not found");
        return;
    };
    let engine = ProductHalideEngine::spawn(&worker).expect("spawn engine");
    engine
        .load_source(&synthetic_source(64, 48))
        .expect("load source");
    let params = AdjustParams::default();
    let before = engine.render_rgba(64, 48, &params).expect("render before");
    engine
        .set_curve_points(0, &[(0.0, 0.0), (0.5, 0.05), (1.0, 1.0)])
        .expect("set curve");
    let mut curved = params.clone();
    curved.apply_curve = 1.0;
    let after = engine.render_rgba(64, 48, &curved).expect("render after");
    let changed = before
        .rgba
        .iter()
        .zip(&after.rgba)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!("changed bytes: {changed}");
    assert!(
        changed > 100,
        "curve adjustment must change rendered pixels"
    );
}
