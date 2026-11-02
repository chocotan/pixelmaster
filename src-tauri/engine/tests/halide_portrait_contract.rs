use pm_engine::{
    halide_params::indices, AdjustParams, DecodedImage, ExifInfo, HalideParameterSnapshot,
    ProductHalideEngine, SourceEncoding, HALIDE_PARAMETER_SCHEMA_REVISION,
};
use pm_render_contract::{AOT_PIPELINE_REVISION, RENDER_PARAMETER_FLOATS, RENDER_SCHEMA_REVISION};
use std::path::PathBuf;

const PORTRAIT_GRAPH: &str =
    include_str!("../../pm-halide-worker/halide/generator/graph/portrait.h");
const TONE_GENERATOR: &str = include_str!("../../pm-halide-worker/halide/generator/tone_color.cpp");
const PIXCAKE_GRAPH: &str =
    include_str!("../../pm-halide-worker/halide/generator/graph/portraiture_cpu.h");
const SOURCE_BRIDGE: &str = include_str!("../../pm-halide-worker/halide/runtime/source_bridge.cpp");
const HALIDE_PARAMS: &str = include_str!("../src/halide_params.rs");

#[test]
fn supported_beauty_controls_pack_into_their_current_parameter_slots() {
    let params = AdjustParams {
        skin_smooth: 91.0,
        blemish: 82.0,
        keep_texture: 73.0,
        neutral_gray_stereoscopic: 32.0,
        deoil: 64.0,
        skin_texture: -55.0,
        skin_glow: 46.0,
        skin_whiten: 37.0,
        skin_ruddy: 28.0,
        face_bright: 19.0,
        face_skin_uniform: 10.0,
        ..AdjustParams::default()
    };
    let snapshot = HalideParameterSnapshot::new(8, params, []).unwrap();
    let block = snapshot.render_parameters();

    assert_eq!(snapshot.schema_revision, HALIDE_PARAMETER_SCHEMA_REVISION);
    assert_eq!(HALIDE_PARAMETER_SCHEMA_REVISION, 16);
    assert_eq!(RENDER_SCHEMA_REVISION, 17);
    assert_eq!(AOT_PIPELINE_REVISION, 29);
    assert_eq!(block.as_flat_vec().len(), RENDER_PARAMETER_FLOATS);
    assert_eq!(block.get(indices::SKIN_SMOOTH), 91.0);
    assert_eq!(block.get(indices::BLEMISH), 82.0);
    assert_eq!(block.get(indices::SKIN_GLOW), 46.0);
    for (index,value) in [
        (indices::DEOIL,64.0),
        (indices::SKIN_TEXTURE,-55.0),
        (indices::SKIN_WHITEN,37.0),
        (indices::SKIN_RUDDY,28.0),
        (indices::FACE_BRIGHT,19.0),
        (indices::FACE_SKIN_UNIFORM,10.0),
    ] {
        assert_eq!(block.get(index), value);
    }
    assert_eq!(block.get(indices::KEEP_TEXTURE), 73.0);
    assert_eq!(block.get(indices::NEUTRAL_GRAY_STEREOSCOPIC), 32.0);
    assert!(!HALIDE_PARAMS.contains("params.active_face"));
    assert_eq!(block.get(indices::BODY_SKIN_UNIFORM),0.0);
}

#[test]
fn neutral_portrait_contract_has_zero_supported_strengths() {
    let block = HalideParameterSnapshot::new(1, AdjustParams::default(), [])
        .unwrap()
        .render_parameters();
    block.validate().unwrap();
    assert_eq!(block.get(indices::SKIN_SMOOTH), 0.0);
    assert_eq!(block.get(indices::NEUTRAL_GRAY_STEREOSCOPIC), 0.0);
    assert_eq!(block.get(indices::BLEMISH), 0.0);
    assert_eq!(block.get(indices::SKIN_GLOW), 0.0);
}

#[test]
fn blemish_graph_is_selective_mask_confined_and_fused() {
    for forbidden in [
        "HALIDE_REGISTER_GENERATOR",
        "Generator<",
        "Input<",
        "Output<",
        "compute_root",
        "gpu_tile",
        "autoscheduler",
        "RunGen",
    ] {
        assert!(
            !PORTRAIT_GRAPH.contains(forbidden),
            "forbidden graph token {forbidden}"
        );
    }
    assert!(!PORTRAIT_GRAPH.contains("kFeatureProtectionRadius"));
    assert!(!TONE_GENERATOR.contains("portrait::expanded_protection"));
    assert!(TONE_GENERATOR.contains("face_mask_sample(0) * (1.0f - feature_protection(x, y))"));
    assert!(PORTRAIT_GRAPH.contains("kBlemishRadius = 5"));
    assert!(PORTRAIT_GRAPH.contains("neighborhood_average"));
    assert!(PORTRAIT_GRAPH.contains("interior_coverage"));
    assert!(PORTRAIT_GRAPH.contains("blemish_mix"));
    assert!(PORTRAIT_GRAPH.contains("isolated_difference"));
    assert!(PORTRAIT_GRAPH.contains("difference - 0.025f"));
    assert!(PORTRAIT_GRAPH.contains("source_reference - source"));
    assert!(PORTRAIT_GRAPH.contains("watery_mix"));
    assert!(PORTRAIT_GRAPH.contains("watery_glow"));

    assert_eq!(
        TONE_GENERATOR.matches("HALIDE_REGISTER_GENERATOR").count(),
        1
    );
    assert_eq!(TONE_GENERATOR.matches("frame.gpu_tile").count(), 1);
    assert!(TONE_GENERATOR.contains("Input<Buffer<uint8_t, 3>> face_mask"));
    assert!(TONE_GENERATOR.contains("face_mask_sample(0)"));
    assert!(TONE_GENERATOR.contains("face_mask_sample(1)"));
    assert!(TONE_GENERATOR.contains("repair_coverage(x, y)"));
    assert!(TONE_GENERATOR.contains("clamp(p(kBlemish)/100.0f"));
    assert!(TONE_GENERATOR.contains("blemish_difference(x, y), 0.0f"));
    assert!(TONE_GENERATOR.contains("portrait::adjusted_channel"));
    assert!(TONE_GENERATOR.contains("p(kSkinSmooth)"));
    assert!(TONE_GENERATOR.contains("p(kNeutralGrayStereoscopic) * 0.8f"));
    assert!(TONE_GENERATOR.contains("portraiture_cpu::process"));
    assert!(!TONE_GENERATOR.contains("blemish_band_delta"));
    assert!(PIXCAKE_GRAPH.contains("kGetInitY"));
    assert!(PIXCAKE_GRAPH.contains("kChromaY[16]"));
    assert!(PIXCAKE_GRAPH.contains("upsample_luma_strength"));
    assert!(PIXCAKE_GRAPH.contains("kMaximumSourceHalo = 191"));
    assert!(TONE_GENERATOR.contains("p(kSkinGlow)"));
    assert!(TONE_GENERATOR.contains("strength(kSkinWhiten)"));
    assert!(SOURCE_BRIDGE.contains("use_pixcake"));
    assert!(SOURCE_BRIDGE.contains("pm_u5_render_pixcake_preview"));
    assert!(SOURCE_BRIDGE.contains("cached_face_mask"));
    assert!(SOURCE_BRIDGE.contains("face_mask->raw_buffer()"));
    assert!(SOURCE_BRIDGE.contains("channels == 4"));
}

fn worker_path() -> Option<PathBuf> {
    std::env::var_os("PM_HALIDE_WORKER")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
}

fn blemish_source() -> DecodedImage {
    let width = 64u32;
    let height = 48u32;
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let inside_spot = (x as i32 - 20).abs() <= 1 && (y as i32 - 24).abs() <= 1;
            let outside_spot = (x as i32 - 48).abs() <= 1 && (y as i32 - 24).abs() <= 1;
            let rgb = if inside_spot || outside_spot {
                [0.12, 0.03, 0.025]
            } else {
                [0.52, 0.34, 0.27]
            };
            for value in [rgb[0], rgb[1], rgb[2], 1.0] {
                pixels.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16: pixels,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: ExifInfo::default(),
    }
}

#[test]
fn blemish_blends_cached_patch_without_touching_patch_exterior() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&blemish_source()).unwrap();
    let mut mask = vec![0u8; 64 * 48 * 4];
    for y in 8..40 {
        for x in 8..36 {
            let offset = (y * 64 + x) * 4;
            mask[offset] = 255;
            mask[offset + 3] = 255;
        }
    }
    engine.set_face_mask_rgba(64, 48, &mask).unwrap();
    let mut patch = vec![0u8; 64 * 48 * 4];
    for y in 0..48 {
        for x in 0..64 {
            let offset = (y * 64 + x) * 4;
            patch[offset..offset + 3].copy_from_slice(&[133, 87, 69]);
            patch[offset + 3] = if (8..40).contains(&y) && (8..36).contains(&x) {
                255
            } else {
                0
            };
        }
    }
    engine
        .set_inpaint_patches(&[([0, 0, 64, 48], patch.as_slice())])
        .unwrap();

    let neutral = engine
        .render_rgba(64, 48, &AdjustParams::default())
        .unwrap();
    let mut adjusted = AdjustParams::default();
    adjusted.blemish = 100.0;
    let corrected = engine.render_rgba(64, 48, &adjusted).unwrap();

    let inside = (24 * 64 + 20) * 4;
    let outside = (24 * 64 + 48) * 4;
    assert!(corrected.rgba[inside] > neutral.rgba[inside] + 10);
    assert_eq!(
        &corrected.rgba[outside..outside + 3],
        &neutral.rgba[outside..outside + 3]
    );

    for y in 23..=25 {
        for x in 19..=21 {
            patch[(y * 64 + x) * 4 + 3] = 0;
        }
    }
    engine
        .set_inpaint_patches(&[([0, 0, 64, 48], patch.as_slice())])
        .unwrap();
    let protected = engine.render_rgba(64, 48, &adjusted).unwrap();
    assert_eq!(
        &protected.rgba[inside..inside + 3],
        &neutral.rgba[inside..inside + 3],
        "feature exclusion baked into the cached alpha must preserve details"
    );
}

fn smoothing_source() -> DecodedImage {
    let width = 64u32;
    let height = 64u32;
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let texture = if (x + y) % 2 == 0 { -0.025 } else { 0.025 };
            let uneven = if (18..=28).contains(&x) && (18..=30).contains(&y) {
                -0.12
            } else {
                0.0
            };
            for value in [
                0.52 + texture + uneven,
                0.34 + texture + uneven,
                0.27 + texture + uneven,
                1.0,
            ] {
                pixels.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16: pixels,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: ExifInfo::default(),
    }
}

#[test]
fn whitening_uses_source_mask_without_box_holes_or_preview_dependent_expansion() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(worker).unwrap();
    let pixel = [0.35f32, 0.24, 0.18, 1.0].into_iter()
        .flat_map(|value| half::f16::from_f32(value).to_bits().to_le_bytes()).collect::<Vec<_>>();
    let source = DecodedImage { width: 96, height: 96, pixels_f16: pixel.repeat(96 * 96),
        encoding: SourceEncoding::GammaSrgb, as_shot_wb: None, format: "mask-contract".into(), exif: ExifInfo::default() };
    engine.load_source(&source).unwrap();
    let mut mask = vec![0u8; 96 * 96 * 4];
    for y in 0..96usize {
        for x in 0..96usize {
            let offset = (y * 96 + x) * 4;
            mask[offset] = if (16..80).contains(&x) && (12..84).contains(&y) { 255 } else { 0 };
            let eye = ((x as f32 - 48.0) / 6.0).powi(2) + ((y as f32 - 30.0) / 3.0).powi(2) <= 1.0;
            let mouth = ((x as f32 - 48.0) / 9.0).powi(2) + ((y as f32 - 66.0) / 4.0).powi(2) <= 1.0;
            mask[offset + 1] = if eye || mouth { 255 } else { 0 };
            mask[offset + 3] = 255;
        }
    }
    let neutral = engine.render_rgba(96, 96, &AdjustParams::default()).unwrap();
    engine.set_face_mask_rgba(96, 96, &mask).unwrap();
    assert_eq!(engine.render_rgba(96, 96, &AdjustParams::default()).unwrap().rgba, neutral.rgba,
        "zero whitening must not change pixels even with a face mask");
    let params = AdjustParams { skin_whiten: 100.0, ..Default::default() };
    let full = engine.render_rgba(96, 96, &params).unwrap();
    let half = engine.render_rgba(48, 48, &params).unwrap();
    let half_neutral = engine.render_rgba(48, 48, &AdjustParams::default()).unwrap();
    for (x, y) in [(48, 40), (56, 38), (48, 56), (65, 50)] {
        let offset = (y * 96 + x) * 4;
        assert!(full.rgba[offset] > neutral.rgba[offset] + 2,
            "real skin near eyes/nose/cheeks must whiten, not disappear in duplicated protection at {x},{y}");
    }
    for (x, y) in [(48, 30), (48, 66), (8, 8), (90, 50)] {
        let offset = (y * 96 + x) * 4;
        assert_eq!(&full.rgba[offset..offset + 4], &neutral.rgba[offset..offset + 4],
            "feature cores and background remain protected at {x},{y}");
    }
    for (x, y) in [(24, 20), (28, 19), (24, 28), (32, 25)] {
        let small = (y * 48 + x) * 4;
        let large = ((y * 2) * 96 + x * 2) * 4;
        let small_delta = half.rgba[small] as i32 - half_neutral.rgba[small] as i32;
        let large_delta = full.rgba[large] as i32 - neutral.rgba[large] as i32;
        assert!(small_delta > 2 && (small_delta - large_delta).abs() <= 1,
            "the same source skin stays covered at both preview sizes: {x},{y} {small_delta}/{large_delta}");
    }
    assert_eq!(full.rgba, engine.export_rgba(&params).unwrap().rgba, "preview/export whitening");
    assert_eq!(full.rgba, engine.export_rgba_with_tile_edge(&params, 24).unwrap().rgba, "nonzero tile origins preserve skin protection");
    engine.clear_face_mask().unwrap();
    assert_eq!(engine.render_rgba(96, 96, &params).unwrap().rgba, neutral.rgba, "empty mask leaves the image unchanged");
}

fn load_full_skin_mask(engine: &ProductHalideEngine) {
    let mut mask = vec![0u8; 64 * 64 * 4];
    for y in 8..40 {
        for x in 8..56 {
            let offset = (y * 64 + x) * 4;
            mask[offset] = 255;
            mask[offset + 3] = 255;
        }
    }
    engine.set_face_mask_rgba(64, 64, &mask).unwrap();
}

#[test]
fn neutral_gray_reduces_low_frequency_unevenness_and_preserves_background() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&smoothing_source()).unwrap();
    load_full_skin_mask(&engine);
    let neutral = engine
        .render_rgba(64, 64, &AdjustParams::default())
        .unwrap();
    let mut adjusted = AdjustParams::default();
    adjusted.skin_smooth = 100.0;
    let corrected = engine.render_rgba(64, 64, &adjusted).unwrap();

    let boundary_gap = |frame: &pm_engine::Frame| -> u32 {
        (20..29)
            .map(|y| {
                let outside = frame.rgba[(y * 64 + 17) * 4] as i32;
                let inside = frame.rgba[(y * 64 + 18) * 4] as i32;
                outside.abs_diff(inside)
            })
            .sum()
    };
    let before_gap = boundary_gap(&neutral);
    let after_gap = boundary_gap(&corrected);
    let outside = (4 * 64 + 4) * 4;
    let max_delta = neutral
        .rgba
        .iter()
        .zip(&corrected.rgba)
        .map(|(before, after)| before.abs_diff(*after))
        .max()
        .unwrap();
    assert!(
        after_gap < before_gap,
        "before={before_gap} after={after_gap} max_delta={max_delta}"
    );
    assert_eq!(
        &corrected.rgba[outside..outside + 3],
        &neutral.rgba[outside..outside + 3]
    );
}

#[test]
fn pixcake_stereoscopic_control_changes_only_skin_pixels() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&smoothing_source()).unwrap();
    load_full_skin_mask(&engine);
    let neutral = engine
        .render_rgba(64, 64, &AdjustParams::default())
        .unwrap();
    let outside = (4 * 64 + 4) * 4;
    for stereoscopic in [35.0, 70.0] {
        let adjusted = AdjustParams {
            neutral_gray_stereoscopic: stereoscopic,
            ..AdjustParams::default()
        };
        let corrected = engine.render_rgba(64, 64, &adjusted).unwrap();
        assert_ne!(corrected.rgba, neutral.rgba, "stereoscopic={stereoscopic}");
        assert_eq!(
            &corrected.rgba[outside..outside + 3],
            &neutral.rgba[outside..outside + 3]
        );
    }
}

#[test]
fn watery_smoothing_reduces_texture_variation_and_preserves_background() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&smoothing_source()).unwrap();
    load_full_skin_mask(&engine);
    let neutral = engine
        .render_rgba(64, 64, &AdjustParams::default())
        .unwrap();
    let mut adjusted = AdjustParams::default();
    adjusted.skin_glow = 100.0;
    let corrected = engine.render_rgba(64, 64, &adjusted).unwrap();

    let variation = |frame: &pm_engine::Frame| -> u32 {
        (12..36)
            .flat_map(|y| (13..52).map(move |x| (y, x)))
            .map(|(y, x)| {
                let current = frame.rgba[(y * 64 + x) * 4] as i32;
                let previous = frame.rgba[(y * 64 + x - 1) * 4] as i32;
                current.abs_diff(previous)
            })
            .sum()
    };
    assert!(variation(&corrected) < variation(&neutral));
    let outside = (4 * 64 + 4) * 4;
    assert_eq!(
        &corrected.rgba[outside..outside + 3],
        &neutral.rgba[outside..outside + 3]
    );
}

#[test]
fn pixcake_preview_export_and_tiling_are_pixel_identical() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&smoothing_source()).unwrap();
    load_full_skin_mask(&engine);
    let adjusted = AdjustParams {
        skin_smooth: 85.0,
        neutral_gray_stereoscopic: 70.0,
        ..AdjustParams::default()
    };
    let preview = engine
        .render_region_rgba(0, 0, 64, 64, &adjusted)
        .expect("native full-canvas preview");
    let export = engine.export_rgba(&adjusted).expect("single-tile export");
    let tiled = engine
        .export_rgba_with_tile_edge(&adjusted, 16)
        .expect("small-tile export");
    assert_eq!(preview.rgba, export.rgba, "preview/export");
    let differences = export
        .rgba
        .iter()
        .zip(&tiled.rgba)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(index, (a, b))| (index, a.abs_diff(*b)))
        .collect::<Vec<_>>();
    let plan = engine.export_tile_plan(16).unwrap();
    assert!(
        differences.is_empty(),
        "tiles={} first={:?} max_delta={} differing_bytes={}",
        plan.tile_count,
        differences.first(),
        differences.iter().map(|entry| entry.1).max().unwrap_or(0),
        differences.len(),
    );
}
