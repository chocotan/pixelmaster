//! Process-level product cutover smoke for U7.
//!
//! Requires a feature-built Halide worker. Prefer:
//! `PM_HALIDE_WORKER=src-tauri/target/release/pm-halide-worker`
//! or the adjacent debug worker used by feature-on crates.

use pm_engine::{
    AdjustParams, DecodedImage, ExifInfo, ProductHalideEngine, SourceEncoding,
    PRODUCT_EXPORT_TILE_EDGE,
};
use pm_render_contract::{MAX_PREVIEW_PIXELS, MAX_SOURCE_PIXELS};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

fn test_temp_root() -> PathBuf {
    let root = std::env::var_os("PM_BUILD_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&root).expect("create product-smoke temp root");
    root
}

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
            let r = half::f16::from_f32(0.10 + 0.50 * t).to_bits().to_le_bytes();
            let g = half::f16::from_f32(0.20 + 0.30 * t).to_bits().to_le_bytes();
            let b = half::f16::from_f32(0.30 + 0.20 * t).to_bits().to_le_bytes();
            let a = half::f16::from_f32(1.0).to_bits().to_le_bytes();
            pixels.extend_from_slice(&r);
            pixels.extend_from_slice(&g);
            pixels.extend_from_slice(&b);
            pixels.extend_from_slice(&a);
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
fn product_halide_loads_sidecars_and_renders_adjusted_preview() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping product halide smoke: worker binary not found");
        return;
    };

    let engine = ProductHalideEngine::spawn(&worker).expect("spawn product halide engine");
    let source = synthetic_source(64, 48);
    engine
        .load_source(&source)
        .expect("product source load must succeed");
    assert_eq!(engine.source_size(), Some((64, 48)));

    engine
        .set_curve_points(0, &[(0.0, 0.0), (0.5, 0.45), (1.0, 1.0)])
        .expect("curve sidecar");
    engine
        .set_face_mask_rgba(64, 48, &vec![255, 0, 0, 0].repeat((64 * 48) as usize))
        .expect("face mask sidecar");
    engine
        .set_local_mask(64, 48, &vec![255u8; (64 * 48) as usize])
        .expect("local mask sidecar");
    // One face with a mild horizontal shift on the first few anchors.
    let mut face = [[0.0f32; 4]; 64];
    for i in 0..8 {
        let x = i as f32 / 64.0;
        face[i] = [x, 0.5, x + 0.01, 0.5];
    }
    engine
        .set_geometry_anchors(&[face])
        .expect("geometry sidecar");

    let mut params = AdjustParams::default();
    params.exposure = 0.35;
    params.contrast = 20.0;
    params.skin_smooth = 40.0;
    params.grain_amount = 15.0;
    params.vignette = -25.0;

    let frame = engine
        .render_rgba(64, 48, &params)
        .expect("product adjusted preview must succeed");
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    assert_eq!(frame.rgba.len(), 64 * 48 * 4);
    assert!(
        frame.rgba.iter().any(|byte| *byte != 0),
        "product preview must produce non-zero pixels"
    );

    // Full-source export path should also succeed and preserve extent.
    let export = engine
        .export_rgba(&params)
        .expect("product export-sized render must succeed");
    assert_eq!(export.rgba.len(), frame.rgba.len());
    assert_eq!(export.width, 64);
    assert_eq!(export.height, 48);

    // Product-owned ROI readback no longer requires the legacy wgpu engine.
    let roi = engine
        .read_source_roi_rgb8(8, 6, 4, 3)
        .expect("product ROI readback must succeed");
    assert_eq!(roi.dimensions(), (4, 3));
    assert!(roi
        .pixels()
        .any(|pixel| pixel[0] > 0 || pixel[1] > 0 || pixel[2] > 0));
    assert!(engine.mip_count() >= 1);
    engine
        .set_curve(pm_engine::CurvePreset::SCurve)
        .expect("product curve preset");
    let points = engine.get_curve_points(0);
    assert!(points.len() >= 2);
}

#[test]
fn product_restart_uses_the_sealed_worker_after_path_replacement() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping sealed product worker smoke: worker binary not found");
        return;
    };
    let root = test_temp_root().join(format!(
        "pixelmaster-product-worker-pin-{}-{}",
        std::process::id(),
        TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&root).unwrap();
    let candidate = root.join("pm-halide-worker");
    std::fs::copy(&worker, &candidate).unwrap();
    std::fs::set_permissions(
        &candidate,
        std::fs::metadata(&worker).unwrap().permissions(),
    )
    .unwrap();

    let engine = ProductHalideEngine::spawn(&candidate).expect("spawn sealed product worker");
    let source = synthetic_source(16, 12);
    engine
        .load_source(&source)
        .expect("load pinned-worker source");
    let first_pid = engine.worker_pid().expect("pinned worker PID");

    let replacement = root.join("replacement");
    std::fs::write(&replacement, b"not the attested worker\n").unwrap();
    std::fs::rename(&replacement, &candidate).unwrap();
    unsafe {
        libc::kill(first_pid as libc::pid_t, libc::SIGKILL);
    }

    let frame = engine
        .render_rgba(16, 12, &AdjustParams::default())
        .expect("sealed worker restart must ignore the replaced pathname");
    assert_eq!(frame.rgba.len(), 16 * 12 * 4);
    assert_ne!(engine.worker_pid().unwrap(), first_pid);
    drop(engine);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn product_halide_handles_cpu_vector_tail_widths() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping product halide tail smoke: worker binary not found");
        return;
    };
    for width in [2, 7, 63, 65] {
        let engine = ProductHalideEngine::spawn(&worker).expect("spawn product halide engine");
        let source = synthetic_source(width, 5);
        engine.load_source(&source).expect("tail source load");
        let mut params = AdjustParams::default();
        params.exposure = 0.15;
        params.contrast = 12.0;
        let preview = engine
            .render_rgba(width, 5, &params)
            .expect("tail preview render");
        let export = engine.export_rgba(&params).expect("tail export render");
        assert_eq!(preview.rgba.len(), (width * 5 * 4) as usize);
        assert_eq!(export.rgba.len(), preview.rgba.len());
        assert!(preview.rgba.iter().any(|byte| *byte != 0));
        assert!(export.rgba.iter().any(|byte| *byte != 0));
    }
}

#[test]
fn product_halide_tiled_export_matches_whole_and_plans_100mp() {
    let Some(worker) = worker_path() else {
        eprintln!("skipping product halide tiled export smoke: worker binary not found");
        return;
    };

    let engine = ProductHalideEngine::spawn(&worker).expect("spawn product halide engine");
    // Use a canvas that requires a multi-tile grid under a forced small edge.
    let source = synthetic_source(96, 64);
    engine
        .load_source(&source)
        .expect("product source load must succeed");

    let mut params = AdjustParams::default();
    params.exposure = 0.20;
    params.contrast = 15.0;
    params.grain_amount = 25.0;
    params.grain_size = 1.5;
    params.vignette = -40.0;
    params.vignette_mid = 40.0;

    let whole = engine
        .export_rgba_with_tile_edge(&params, 96)
        .expect("single-tile full-source export must succeed");
    assert_eq!((whole.width, whole.height), (96, 64));
    assert_eq!(whole.rgba.len(), 96 * 64 * 4);

    let tiled = engine
        .export_rgba_with_tile_edge(&params, 32)
        .expect("multi-tile full-source export must succeed");
    assert_eq!((tiled.width, tiled.height), (96, 64));
    assert_eq!(
        tiled.rgba, whole.rgba,
        "multi-tile product export must be byte-identical to a single full-canvas tile"
    );
    assert!(
        tiled.rgba.iter().any(|byte| *byte != 0),
        "tiled export must produce non-zero pixels"
    );

    // Public plan path on a compact multi-tile canvas.
    let plan = engine.export_tile_plan(32).expect("export tile plan");
    assert_eq!(plan.canvas_width, 96);
    assert_eq!(plan.canvas_height, 64);
    assert_eq!(plan.tile_width, 32);
    assert_eq!(plan.tile_height, 32);
    assert_eq!((plan.tiles_x, plan.tiles_y, plan.tile_count), (3, 2, 6));
    assert!(plan.max_tile_pixels <= MAX_PREVIEW_PIXELS);
    assert!(plan.max_tile_rgba_bytes <= MAX_PREVIEW_PIXELS * 4);

    // Static 100MP grid proof without allocating 100MP host pixels:
    // 10000x10000 = 100_000_000 and is the source upper bound.
    let mp100_w = 10_000u32;
    let mp100_h = 10_000u32;
    assert_eq!(u64::from(mp100_w) * u64::from(mp100_h), MAX_SOURCE_PIXELS);
    let edge = PRODUCT_EXPORT_TILE_EDGE;
    let tiles_x = mp100_w.div_ceil(edge);
    let tiles_y = mp100_h.div_ceil(edge);
    assert_eq!((tiles_x, tiles_y), (3, 3));
    assert!(u64::from(edge) * u64::from(edge) <= MAX_PREVIEW_PIXELS);
    // Peak retained product tile mapping is one tile (default 4096^2 RGBA8 = 64 MiB),
    // not a full-frame 100MP intermediate on the worker path.
    let peak_tile_rgba = u64::from(edge) * u64::from(edge) * 4;
    let full_canvas_rgba = MAX_SOURCE_PIXELS * 4;
    assert_eq!(peak_tile_rgba, 64 * 1024 * 1024);
    assert!(peak_tile_rgba < full_canvas_rgba);
    // Nine tiles cover the 100MP canvas, but only one tile mapping is live at a time.
    assert_eq!(tiles_x * tiles_y, 9);
    assert!(peak_tile_rgba * u64::from(tiles_x * tiles_y) > full_canvas_rgba);
}
