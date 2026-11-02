use pm_engine::{
    halide_params::indices, AdjustParams, HalideParameterSnapshot, HALIDE_PARAMETER_SCHEMA_REVISION,
};
use pm_render_contract::RENDER_PARAMETER_FLOATS;

const DETAIL_GRAPH: &str = include_str!("../../pm-halide-worker/halide/generator/graph/detail.h");
const SOURCE_GENERATOR: &str =
    include_str!("../../pm-halide-worker/halide/generator/source_cache.cpp");
const TONE_GENERATOR: &str = include_str!("../../pm-halide-worker/halide/generator/tone_color.cpp");
const SOURCE_BRIDGE: &str = include_str!("../../pm-halide-worker/halide/runtime/source_bridge.cpp");

#[test]
fn detail_controls_pack_into_distinct_versioned_slots() {
    let params = AdjustParams {
        texture: -91.0,
        clarity: 82.0,
        dehaze: -73.0,
        sharpen: 141.0,
        noise_reduction: 64.0,
        sharpen_radius: 2.6,
        sharpen_detail: 37.0,
        color_noise: 58.0,
        lt_texture: 49.0,
        lt_clarity: -31.0,
        lt_dehaze: 22.0,
        ..AdjustParams::default()
    };
    let snapshot = HalideParameterSnapshot::new(7, params, []).unwrap();
    let block = snapshot.render_parameters();

    assert_eq!(snapshot.schema_revision, HALIDE_PARAMETER_SCHEMA_REVISION);
    assert_eq!(HALIDE_PARAMETER_SCHEMA_REVISION, 16);
    assert_eq!(block.as_flat_vec().len(), RENDER_PARAMETER_FLOATS);
    for (index, expected) in [
        (indices::TEXTURE, -91.0),
        (indices::CLARITY, 82.0),
        (indices::DEHAZE, -73.0),
        (indices::SHARPEN, 141.0),
        (indices::NOISE_REDUCTION, 64.0),
        (indices::SHARPEN_RADIUS, 2.6),
        (indices::SHARPEN_DETAIL, 37.0),
        (indices::COLOR_NOISE, 58.0),
        (indices::LOCAL_TEXTURE, 49.0),
        (indices::LOCAL_CLARITY, -31.0),
        (indices::LOCAL_DEHAZE, 22.0),
    ] {
        assert_eq!(block.get(index), expected);
    }
    assert_eq!(block.get(indices::CALIBRATION_MATRIX_ENABLED), 0.0);
    assert_eq!(block.get(indices::LOCAL_DEHAZE + 1), 0.0);
    assert_eq!(block.get(indices::TONE_LOW_EV), 0.0);
    assert_eq!(block.get(indices::TONE_MEDIAN_EV), 0.0);
    assert_eq!(block.get(indices::TONE_HIGH_EV), 0.0);
}

#[test]
fn neutral_detail_contract_preserves_public_defaults() {
    let block = HalideParameterSnapshot::new(1, AdjustParams::default(), [])
        .unwrap()
        .render_parameters();
    block.validate().unwrap();

    for index in [
        indices::TEXTURE,
        indices::CLARITY,
        indices::DEHAZE,
        indices::SHARPEN,
        indices::NOISE_REDUCTION,
        indices::COLOR_NOISE,
        indices::LOCAL_TEXTURE,
        indices::LOCAL_CLARITY,
        indices::LOCAL_DEHAZE,
    ] {
        assert_eq!(block.get(index), 0.0);
    }
    assert_eq!(block.get(indices::SHARPEN_RADIUS), 1.0);
    assert_eq!(block.get(indices::SHARPEN_DETAIL), 25.0);
}

#[test]
fn detail_guide_is_source_owned_and_composition_remains_fused() {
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
            !DETAIL_GRAPH.contains(forbidden),
            "forbidden graph token {forbidden}"
        );
    }
    assert!(DETAIL_GRAPH.contains("kFineSupport{1, 1, false}"));
    assert!(DETAIL_GRAPH.contains("kMediumSupport{2, 2, false}"));
    assert!(DETAIL_GRAPH.contains("kSharedSourceSupport{5, 5, false}"));
    assert!(DETAIL_GRAPH.contains("kDehazeGuideSupport{1, 1, true}"));
    assert!(DETAIL_GRAPH.contains("kMaximumPipelineHalo = 192"));
    assert!(DETAIL_GRAPH.contains("denoised_channel"));
    assert!(DETAIL_GRAPH.contains("dehazed_luma"));
    assert!(DETAIL_GRAPH.contains("structure_correction_ev"));

    assert!(SOURCE_GENERATOR.contains("HALIDE_REGISTER_GENERATOR(DetailGuide, pm_u6_detail_guide)"));
    assert!(SOURCE_BRIDGE.contains("Buffer<float> detail_guide;"));
    assert_eq!(SOURCE_BRIDGE.matches("pm_u6_detail_guide(").count(), 2,
        "immutable source and accepted denoise blend each build their own source-owned guide");
    assert!(SOURCE_BRIDGE.contains("cache->detail_guide.raw_buffer()"));

    assert_eq!(
        TONE_GENERATOR.matches("HALIDE_REGISTER_GENERATOR").count(),
        1
    );
    assert_eq!(TONE_GENERATOR.matches("frame.gpu_tile").count(), 1);
    assert!(TONE_GENERATOR.contains("Input<Buffer<float, 3>> detail_guide"));
    assert!(TONE_GENERATOR.contains("detail::denoised_channel"));
    assert!(TONE_GENERATOR.contains("detail::dehazed_luma"));
    assert!(TONE_GENERATOR.contains("detail::structure_correction_ev"));
    assert!(SOURCE_GENERATOR.contains("pm_u8_tone_statistics"));
    assert!(SOURCE_BRIDGE.contains("parameter_buffer(168)=(*render_statistics)(0)"),
        "tone statistics follow the selected original or accepted denoise source");
}
