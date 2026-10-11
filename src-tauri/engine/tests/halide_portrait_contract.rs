use pm_engine::{
    halide_params::indices, AdjustParams, DecodedImage, ExifInfo, HalideParameterSnapshot,
    ProductHalideEngine, SourceEncoding, HALIDE_PARAMETER_SCHEMA_REVISION,
};
use pm_render_contract::{AOT_PIPELINE_REVISION, RENDER_PARAMETER_FLOATS, RENDER_SCHEMA_REVISION};
use std::path::PathBuf;

const PORTRAIT_GRAPH: &str =
    include_str!("../../pm-halide-worker/halide/generator/graph/portrait.h");
const TONE_GENERATOR: &str = include_str!("../../pm-halide-worker/halide/generator/tone_color.cpp");
const SOURCE_BRIDGE: &str = include_str!("../../pm-halide-worker/halide/runtime/source_bridge.cpp");
const HALIDE_PARAMS: &str = include_str!("../src/halide_params.rs");

#[test]
fn supported_beauty_controls_pack_into_their_current_parameter_slots() {
    let params = AdjustParams {
        skin_smooth: 91.0,
        blemish: 82.0,
        keep_texture: 73.0,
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
    assert_eq!(HALIDE_PARAMETER_SCHEMA_REVISION, 15);
    assert_eq!(RENDER_SCHEMA_REVISION, 16);
    assert_eq!(AOT_PIPELINE_REVISION, 28);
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
    assert!(PORTRAIT_GRAPH.contains("kFeatureProtectionRadius = 8"));
    assert!(PORTRAIT_GRAPH.contains("expanded_protection"));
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
    assert!(TONE_GENERATOR.contains("p(kSkinGlow)"));
    assert!(TONE_GENERATOR.contains("strength(kSkinWhiten)"));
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
    let height = 48u32;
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

fn load_full_skin_mask(engine: &ProductHalideEngine) {
    let mut mask = vec![0u8; 64 * 48 * 4];
    for y in 8..40 {
        for x in 8..56 {
            let offset = (y * 64 + x) * 4;
            mask[offset] = 255;
            mask[offset + 3] = 255;
        }
    }
    engine.set_face_mask_rgba(64, 48, &mask).unwrap();
}

#[test]
fn neutral_gray_reduces_low_frequency_unevenness_and_preserves_background() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&smoothing_source()).unwrap();
    load_full_skin_mask(&engine);
    let neutral = engine
        .render_rgba(64, 48, &AdjustParams::default())
        .unwrap();
    let mut adjusted = AdjustParams::default();
    adjusted.skin_smooth = 100.0;
    let corrected = engine.render_rgba(64, 48, &adjusted).unwrap();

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
fn watery_smoothing_reduces_texture_variation_and_preserves_background() {
    let Some(worker) = worker_path() else { return };
    let engine = ProductHalideEngine::spawn(&worker).unwrap();
    engine.load_source(&smoothing_source()).unwrap();
    load_full_skin_mask(&engine);
    let neutral = engine
        .render_rgba(64, 48, &AdjustParams::default())
        .unwrap();
    let mut adjusted = AdjustParams::default();
    adjusted.skin_glow = 100.0;
    let corrected = engine.render_rgba(64, 48, &adjusted).unwrap();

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
