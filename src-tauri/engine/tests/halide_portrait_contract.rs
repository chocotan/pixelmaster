use pm_engine::{
    halide_params::indices, AdjustParams, HalideParameterSnapshot, HALIDE_PARAMETER_SCHEMA_REVISION,
};
use pm_render_contract::{AOT_PIPELINE_REVISION, RENDER_PARAMETER_FLOATS, RENDER_SCHEMA_REVISION};

const PORTRAIT_GRAPH: &str =
    include_str!("../../pm-halide-worker/halide/generator/graph/portrait.h");
const TONE_GENERATOR: &str = include_str!("../../pm-halide-worker/halide/generator/tone_color.cpp");
const SOURCE_BRIDGE: &str = include_str!("../../pm-halide-worker/halide/runtime/source_bridge.cpp");
const HALIDE_PARAMS: &str = include_str!("../src/halide_params.rs");

#[test]
fn portrait_controls_pack_into_versioned_slots() {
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
        active_face: 3.0,
        body_skin_uniform: 88.0,
        ..AdjustParams::default()
    };
    let snapshot = HalideParameterSnapshot::new(8, params, []).unwrap();
    let block = snapshot.render_parameters();

    assert_eq!(snapshot.schema_revision, HALIDE_PARAMETER_SCHEMA_REVISION);
    assert_eq!(HALIDE_PARAMETER_SCHEMA_REVISION, 10);
    assert_eq!(RENDER_SCHEMA_REVISION, 9);
    assert_eq!(AOT_PIPELINE_REVISION, 15);
    assert_eq!(block.as_flat_vec().len(), RENDER_PARAMETER_FLOATS);
    for (index, expected) in [
        (indices::SKIN_SMOOTH, 91.0),
        (indices::BLEMISH, 82.0),
        (indices::KEEP_TEXTURE, 73.0),
        (indices::DEOIL, 64.0),
        (indices::SKIN_TEXTURE, -55.0),
        (indices::SKIN_GLOW, 46.0),
        (indices::SKIN_WHITEN, 37.0),
        (indices::SKIN_RUDDY, 28.0),
        (indices::FACE_BRIGHT, 19.0),
        (indices::FACE_SKIN_UNIFORM, 10.0),
    ] {
        assert_eq!(block.get(index), expected);
    }
    assert_eq!(block.get(indices::FACE_SKIN_UNIFORM + 1), 0.0);
    assert!(!HALIDE_PARAMS.contains("params.active_face"));
    assert!(!HALIDE_PARAMS.contains("params.body_skin_uniform"));
}

#[test]
fn neutral_portrait_contract_requires_a_mask_and_zero_effect_strengths() {
    let block = HalideParameterSnapshot::new(1, AdjustParams::default(), [])
        .unwrap()
        .render_parameters();
    block.validate().unwrap();

    for index in [
        indices::SKIN_SMOOTH,
        indices::BLEMISH,
        indices::DEOIL,
        indices::SKIN_TEXTURE,
        indices::SKIN_GLOW,
        indices::SKIN_WHITEN,
        indices::SKIN_RUDDY,
        indices::FACE_BRIGHT,
        indices::FACE_SKIN_UNIFORM,
    ] {
        assert_eq!(block.get(index), 0.0);
    }
    assert_eq!(block.get(indices::KEEP_TEXTURE), 50.0);
}

#[test]
fn portrait_graph_is_mask_confined_and_remains_in_the_fused_launch() {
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
    assert!(PORTRAIT_GRAPH.contains("kPortraitSupportRadius = 1"));
    assert!(PORTRAIT_GRAPH.contains("adjusted_skin_channel"));
    assert!(PORTRAIT_GRAPH.contains("preserve_outside_mask"));
    assert!(PORTRAIT_GRAPH.contains("mix_coverage"));

    assert_eq!(
        TONE_GENERATOR.matches("HALIDE_REGISTER_GENERATOR").count(),
        1
    );
    assert_eq!(TONE_GENERATOR.matches("frame.gpu_tile").count(), 1);
    assert!(TONE_GENERATOR.contains("Input<Buffer<uint8_t, 3>> face_mask"));
    assert!(TONE_GENERATOR.contains("face_mask_sample(0)"));
    assert!(TONE_GENERATOR.contains("portrait::adjusted_skin_channel"));
    assert!(SOURCE_BRIDGE.contains("cached_face_mask"));
    assert!(SOURCE_BRIDGE.contains("face_mask->raw_buffer()"));
    assert!(SOURCE_BRIDGE.contains("channels == 4"));
}
