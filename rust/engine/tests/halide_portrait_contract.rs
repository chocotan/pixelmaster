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
    assert_eq!(HALIDE_PARAMETER_SCHEMA_REVISION, 18);
    assert_eq!(RENDER_SCHEMA_REVISION, 19);
    assert_eq!(AOT_PIPELINE_REVISION, 34);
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
    assert!(TONE_GENERATOR.contains("clamp(p(kBlemish) / 100.0f"));
    assert!(TONE_GENERATOR.contains("blemish_difference(x, y), 0.0f"));
    assert!(TONE_GENERATOR.contains("portrait::adjusted_channel"));
    assert!(TONE_GENERATOR.contains("p(kSkinSmooth)"));
    assert!(TONE_GENERATOR.contains("p(kNeutralGrayStereoscopic)"));
    assert!(TONE_GENERATOR.contains("portrait::build_pixcake_beauty"));
    assert!(PORTRAIT_GRAPH.contains("portraiture_cpu::process"));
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

#[test]
fn pixcake_beauty_graph_wires_all_recovered_algorithms_into_halide() {
    for required in [
        "hlfreq::triangular_lowpass",
        "hlfreq_consumers::simple",
        "hlfreq::apply",
        "skin_smooth::hessian_blur",
        "skin_smooth::retouch_hessian_process",
        "skin_postprocess::spotless_process_with_skin_mask",
        "skin_smooth::facial_smooth_box_blur",
        "skin_smooth::facial_smooth_process_v2",
        "skin_postprocess::ai_soft_light",
        "portraiture_cpu::process",
        "moisturizing::weight",
        "moisturizing::process",
        "skin_foggy::variance",
        "skin_foggy::process_simple_with_mask",
        "face_highlight::apply_sampled",
        "skin_texture::guide",
        "skin_texture::process_with_mask",
        "skin_sharpness::simple_gauss",
        "skin_sharpness::enhance",
        "skin_postprocess::skin_retune_brightness",
    ] {
        assert!(
            PORTRAIT_GRAPH.contains(required),
            "missing PixCake beauty stage {required} in portrait.h"
        );
    }
    assert!(TONE_GENERATOR.contains("portrait::build_pixcake_beauty"));
}

#[test]
fn standalone_hessian_spotless_repairs_blemish_without_inpaint_patch() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&blemish_source()).unwrap();
    let mut mask = vec![0u8; 64 * 48 * 4];
    for y in 8..40 {
        for x in 8..36 {
            let offset = (y * 64 + x) * 4;
            mask[offset] = 255;
        }
    }
    engine.set_face_mask_rgba(64, 48, &mask).unwrap();

    let neutral = engine
        .render_rgba(64, 48, &AdjustParams::default())
        .unwrap();
    let repaired = engine
        .render_rgba(
            64,
            48,
            &AdjustParams {
                blemish: 100.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();

    let inside = (24 * 64 + 20) * 4;
    let outside = (24 * 64 + 48) * 4;
    assert!(
        repaired.rgba[inside] > neutral.rgba[inside] + 12,
        "Hessian+Spotless must lift dark acne spot without cached LaMa patch: neutral={} repaired={}",
        neutral.rgba[inside],
        repaired.rgba[inside]
    );
    assert_eq!(
        &repaired.rgba[outside..outside + 3],
        &neutral.rgba[outside..outside + 3],
        "non-skin spot outside mask must remain unchanged"
    );
}

#[test]
fn keep_texture_modulates_hlfreq_detail_and_stays_dormant_when_smooth_is_zero() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&smoothing_source()).unwrap();
    load_full_skin_mask(&engine);

    let neutral = engine
        .render_rgba(64, 64, &AdjustParams::default())
        .unwrap();
    let dormant = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                keep_texture: 95.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    assert_eq!(
        dormant.rgba, neutral.rgba,
        "keep_texture modifier alone must not alter pixels when skin_smooth is 0"
    );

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
    let smooth_no_tex = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                skin_smooth: 90.0,
                keep_texture: 0.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let smooth_mid_tex = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                skin_smooth: 90.0,
                keep_texture: 50.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let smooth_high_tex = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                skin_smooth: 90.0,
                keep_texture: 100.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let v0 = variation(&smooth_no_tex);
    let v50 = variation(&smooth_mid_tex);
    let v100 = variation(&smooth_high_tex);
    assert!(
        v0 < v50 && v50 < v100,
        "expected monotonic HLFreq pore retention: v0={v0} v50={v50} v100={v100}"
    );
}

#[test]
fn dark_circle_deoil_texture_uniform_and_bright_follow_pixcake_contracts() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();

    let width = 64u32;
    let height = 64u32;
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let pore = if (x + y) % 2 == 0 { -0.028f32 } else { 0.028f32 };
            let pouch_trough = (18..=30).contains(&x) && (20..=23).contains(&y);
            let skin_oil = (36..=42).contains(&x) && (22..=28).contains(&y);
            let bg_oil = (58..=61).contains(&x) && (22..=28).contains(&y);
            let red_blotch = (16..=26).contains(&x) && (30..=38).contains(&y);
            let body_blotch = (20..=32).contains(&x) && (50..=58).contains(&y);

            let rgb = if skin_oil || bg_oil {
                [0.94, 0.88, 0.84]
            } else if pouch_trough {
                [0.24 + pore, 0.14 + pore, 0.11 + pore]
            } else if red_blotch {
                [0.64 + pore, 0.24 + pore, 0.22 + pore]
            } else if body_blotch {
                [0.36 + pore, 0.22 + pore, 0.17 + pore]
            } else {
                [0.52 + pore, 0.35 + pore, 0.28 + pore]
            };
            for value in [rgb[0], rgb[1], rgb[2], 1.0] {
                pixels.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    engine
        .load_source(&DecodedImage {
            width,
            height,
            pixels_f16: pixels,
            encoding: SourceEncoding::GammaSrgb,
            as_shot_wb: None,
            format: "pixcake-stages".into(),
            exif: ExifInfo::default(),
        })
        .unwrap();

    let mut mask = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let offset = (y * 64 + x) * 4;
            if (8..52).contains(&x) && (8..42).contains(&y) {
                mask[offset] = 255; // face skin
            }
            if (10..50).contains(&x) && (46..62).contains(&y) {
                mask[offset + 2] = 255; // body skin
            }
            if (14..34).contains(&x) && (18..26).contains(&y) {
                mask[offset + 3] = 255; // under-eye pouch ROI
            }
        }
    }
    engine.set_face_mask_rgba(64, 64, &mask).unwrap();

    let neutral = engine
        .render_rgba(64, 64, &AdjustParams::default())
        .unwrap();
    let bg_oil_px = (25 * 64 + 59) * 4;

    // 1. Dark circle (FacialSmoothV2) lifts pouch trough without touching cheek blotch or background.
    let pouch_fixed = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                dark_circle: 100.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let pouch_px = (21 * 64 + 24) * 4;
    let cheek_px = (34 * 64 + 21) * 4;
    assert!(
        pouch_fixed.rgba[pouch_px] > neutral.rgba[pouch_px] + 8,
        "dark_circle must lift under-eye trough: {} -> {}",
        neutral.rgba[pouch_px],
        pouch_fixed.rgba[pouch_px]
    );
    assert_eq!(
        &pouch_fixed.rgba[cheek_px..cheek_px + 3],
        &neutral.rgba[cheek_px..cheek_px + 3],
        "dark_circle must remain confined to pouch mask"
    );

    // 2. Deoil (FaceHighlight) suppresses oily specular shine on skin while preserving background highlight.
    let deoiled = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                deoil: 100.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let skin_oil_px = (25 * 64 + 39) * 4;
    assert!(
        deoiled.rgba[skin_oil_px] + 8 < neutral.rgba[skin_oil_px],
        "deoil must suppress specular shine on skin: {} -> {}",
        neutral.rgba[skin_oil_px],
        deoiled.rgba[skin_oil_px]
    );
    assert_eq!(
        &deoiled.rgba[bg_oil_px..bg_oil_px + 3],
        &neutral.rgba[bg_oil_px..bg_oil_px + 3],
        "deoil must not touch highlights outside skin"
    );

    // 3. Bidirectional skin_texture: negative softens pores, positive sharpens pores.
    let pore_var = |frame: &pm_engine::Frame| -> u32 {
        (10..17)
            .flat_map(|y| (11..48).map(move |x| (y, x)))
            .map(|(y, x)| {
                let a = frame.rgba[(y * 64 + x) * 4] as i32;
                let b = frame.rgba[(y * 64 + x - 1) * 4] as i32;
                a.abs_diff(b)
            })
            .sum()
    };
    let tex_soft = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                skin_texture: -85.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let tex_sharp = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                skin_texture: 85.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    assert!(
        pore_var(&tex_soft) < pore_var(&neutral) && pore_var(&neutral) < pore_var(&tex_sharp),
        "bidirectional skin_texture failed: soft={} neutral={} sharp={}",
        pore_var(&tex_soft),
        pore_var(&neutral),
        pore_var(&tex_sharp)
    );

    // 4. Face & body skin uniform reduce chromatic/luminance blotch disparity independently.
    let face_uni = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                face_skin_uniform: 100.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let neutral_rg_gap =
        neutral.rgba[cheek_px] as i32 - neutral.rgba[cheek_px + 1] as i32;
    let uni_rg_gap =
        face_uni.rgba[cheek_px] as i32 - face_uni.rgba[cheek_px + 1] as i32;
    let body_px = (54 * 64 + 26) * 4;
    assert!(
        uni_rg_gap + 6 < neutral_rg_gap,
        "face_skin_uniform must homogenize red blotch chroma: {neutral_rg_gap} -> {uni_rg_gap}"
    );
    assert_eq!(
        &face_uni.rgba[body_px..body_px + 3],
        &neutral.rgba[body_px..body_px + 3],
        "face_skin_uniform must not alter body-only mask pixels"
    );

    let body_uni = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                body_skin_uniform: 100.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    assert!(
        body_uni.rgba[body_px] > neutral.rgba[body_px] + 4,
        "body_skin_uniform must homogenize shadowed body blotch toward surrounding body tone"
    );

    // 5. Skin brightness (SkinRetuneBrightness) lifts midtone skin radiance while preserving background.
    let bright = engine
        .render_rgba(
            64,
            64,
            &AdjustParams {
                face_bright: 85.0,
                ..AdjustParams::default()
            },
        )
        .unwrap();
    let mid_skin_px = (14 * 64 + 24) * 4;
    assert!(
        bright.rgba[mid_skin_px] > neutral.rgba[mid_skin_px] + 5,
        "face_bright must lift midtone skin radiance"
    );
    assert_eq!(
        &bright.rgba[bg_oil_px..bg_oil_px + 3],
        &neutral.rgba[bg_oil_px..bg_oil_px + 3]
    );

    // 6. Full 10-stage PixCake pipeline preview == export == tiled(16) == tiled(23) pixel-exact!
    let all_stages = AdjustParams {
        skin_smooth: 75.0,
        keep_texture: 65.0,
        neutral_gray_stereoscopic: 55.0,
        blemish: 80.0,
        dark_circle: 70.0,
        skin_glow: 60.0,
        deoil: 65.0,
        face_skin_uniform: 55.0,
        body_skin_uniform: 50.0,
        skin_texture: 40.0,
        face_bright: 35.0,
        skin_whiten: 30.0,
        skin_ruddy: 25.0,
        ..AdjustParams::default()
    };
    let preview_all = engine.render_region_rgba(0, 0, 64, 64, &all_stages).unwrap();
    let export_all = engine.export_rgba(&all_stages).unwrap();
    let tiled_16 = engine.export_rgba_with_tile_edge(&all_stages, 16).unwrap();
    let tiled_23 = engine.export_rgba_with_tile_edge(&all_stages, 23).unwrap();
    assert_eq!(preview_all.rgba, export_all.rgba, "all-stage preview == export");
    assert_eq!(export_all.rgba, tiled_16.rgba, "all-stage export == 16x16 tiled");
    assert_eq!(export_all.rgba, tiled_23.rgba, "all-stage export == 23x23 unaligned tiled");
    assert_eq!(
        &export_all.rgba[bg_oil_px..bg_oil_px + 3],
        &neutral.rgba[bg_oil_px..bg_oil_px + 3],
        "all-stage PixCake beauty must leave non-skin background untouched"
    );
}

#[test]
fn newly_wired_silkworm_stretch_and_fx_follow_contracts() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();

    let width = 64u32;
    let height = 64u32;
    let mut pixels = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let checker = if ((x / 2) + (y / 2)) % 2 == 0 { 0.14f32 } else { -0.14f32 };
            let dark_band = (8..=20).contains(&x) && (8..=16).contains(&y);
            let bright_band = (40..=56).contains(&x) && (8..=18).contains(&y);
            let pouch_band = (22..=34).contains(&x) && (22..=26).contains(&y);
            let leg_stripe = (40..=54).contains(&y) && (y % 4 < 2);
            let rgb = if dark_band {
                [0.14, 0.12, 0.11]
            } else if bright_band {
                [0.84, 0.80, 0.76]
            } else if pouch_band {
                [0.42, 0.28, 0.23]
            } else if leg_stripe {
                [0.25, 0.25, 0.25]
            } else {
                [(0.48 + checker).clamp(0.05, 0.95), (0.45 + checker * 0.6).clamp(0.05, 0.95), (0.42 - checker * 0.5).clamp(0.05, 0.95)]
            };
            for value in [rgb[0], rgb[1], rgb[2], 1.0] {
                pixels.extend_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes());
            }
        }
    }
    engine
        .load_source(&DecodedImage {
            width,
            height,
            pixels_f16: pixels,
            encoding: SourceEncoding::GammaSrgb,
            as_shot_wb: None,
            format: "new-wiring".into(),
            exif: ExifInfo::default(),
        })
        .unwrap();

    let mut mask = vec![0u8; 64 * 64 * 4];
    for y in 20..28usize {
        for x in 20..36usize {
            let offset = (y * 64 + x) * 4;
            mask[offset] = 255;
            mask[offset + 3] = 255;
        }
    }
    engine.set_face_mask_rgba(64, 64, &mask).unwrap();

    let neutral = engine.render_rgba(64, 64, &AdjustParams::default()).unwrap();

    // 1. Silkworm lifts/enhances under-eye pouch ROI while sparing distant non-mask pixels.
    let sw = engine
        .render_rgba(64, 64, &AdjustParams { silkworm: 100.0, ..AdjustParams::default() })
        .unwrap();
    let pouch_px = (24 * 64 + 28) * 4;
    let far_px = (5 * 64 + 5) * 4;
    assert_ne!(&sw.rgba[pouch_px..pouch_px + 3], &neutral.rgba[pouch_px..pouch_px + 3]);
    assert_eq!(&sw.rgba[far_px..far_px + 3], &neutral.rgba[far_px..far_px + 3]);

    // 2. Long legs vertically stretches lower region without altering top edge.
    let legs = engine
        .render_rgba(64, 64, &AdjustParams { long_legs: 90.0, ..AdjustParams::default() })
        .unwrap();
    let leg_diff: u32 = (40..56)
        .flat_map(|y| (10..54).map(move |x| (y, x)))
        .map(|(y, x)| {
            let i = (y * 64 + x) * 4;
            legs.rgba[i].abs_diff(neutral.rgba[i]) as u32
        })
        .sum();
    assert!(leg_diff > 50, "long_legs must displace lower vertical region: {leg_diff}");

    // 3. Fade lifts deep shadows.
    let faded = engine
        .render_rgba(64, 64, &AdjustParams { fade: 80.0, ..AdjustParams::default() })
        .unwrap();
    let dark_px = (12 * 64 + 14) * 4;
    assert!(faded.rgba[dark_px] > neutral.rgba[dark_px] + 15);

    // 4. Soft glow blooms bright highlights cleanly.
    let glow = engine
        .render_rgba(64, 64, &AdjustParams { soft_glow: 90.0, ..AdjustParams::default() })
        .unwrap();
    let bright_px = (12 * 64 + 48) * 4;
    assert!(glow.rgba[bright_px] > neutral.rgba[bright_px] + 5);

    // 5. Portrait blur, color dispersion, and radial blur each modify outer textured zones.
    for (name, params) in [
        ("portrait_blur", AdjustParams { portrait_blur: 90.0, ..AdjustParams::default() }),
        ("color_dispersion", AdjustParams { color_dispersion: 90.0, ..AdjustParams::default() }),
        ("radial_blur", AdjustParams { radial_blur: 90.0, ..AdjustParams::default() }),
    ] {
        let fx = engine.render_rgba(64, 64, &params).unwrap();
        assert_ne!(fx.rgba, neutral.rgba, "{name} must alter pixels cleanly");
    }

    // 6. Combined preview == export == tiled(16) parity.
    let combined = AdjustParams {
        silkworm: 50.0,
        long_legs: 45.0,
        fade: 35.0,
        soft_glow: 40.0,
        portrait_blur: 30.0,
        color_dispersion: 25.0,
        radial_blur: 20.0,
        ..AdjustParams::default()
    };
    let preview = engine.render_region_rgba(0, 0, 64, 64, &combined).unwrap();
    let export = engine.export_rgba(&combined).unwrap();
    let tiled_16 = engine.export_rgba_with_tile_edge(&combined, 16).unwrap();
    assert_eq!(preview.rgba, export.rgba, "combined new FX preview == export");
    assert_eq!(export.rgba, tiled_16.rgba, "combined new FX export == tiled(16)");
}


