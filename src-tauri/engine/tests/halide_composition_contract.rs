use pm_engine::{
    halide_params::indices, AdjustParams, HalideParameterSnapshot, HALIDE_PARAMETER_SCHEMA_REVISION,
};
use pm_render_contract::{AOT_PIPELINE_REVISION, RENDER_PARAMETER_FLOATS, RENDER_SCHEMA_REVISION};

const COMPOSITION_GRAPH: &str =
    include_str!("../../pm-halide-worker/halide/generator/graph/composition.h");
const TONE_GENERATOR: &str = include_str!("../../pm-halide-worker/halide/generator/tone_color.cpp");

#[test]
fn grain_and_vignette_pack_into_current_edit_schema() {
    let params = AdjustParams {
        grain_amount: 71.0,
        grain_size: 3.25,
        vignette: -42.0,
        vignette_mid: 63.0,
        ..AdjustParams::default()
    };
    let snapshot = HalideParameterSnapshot::new(9, params, []).unwrap();
    let block = snapshot.render_parameters();

    assert_eq!(snapshot.schema_revision, HALIDE_PARAMETER_SCHEMA_REVISION);
    assert_eq!(HALIDE_PARAMETER_SCHEMA_REVISION, 14);
    assert_eq!(RENDER_SCHEMA_REVISION, 15);
    assert_eq!(AOT_PIPELINE_REVISION, 27);
    assert_eq!(block.as_flat_vec().len(), RENDER_PARAMETER_FLOATS);
    assert_eq!(block.get(indices::GRAIN_AMOUNT), 71.0);
    assert_eq!(block.get(indices::GRAIN_SIZE), 3.25);
    assert_eq!(block.get(indices::VIGNETTE), -42.0);
    assert_eq!(block.get(indices::VIGNETTE_MID), 63.0);
    assert_eq!(block.get(indices::TONE_LOW_EV), 0.0);
    assert_eq!(block.get(indices::TONE_MEDIAN_EV), 0.0);
    assert_eq!(block.get(indices::TONE_HIGH_EV), 0.0);
}

#[test]
fn neutral_finish_contract_preserves_public_defaults() {
    let block = HalideParameterSnapshot::new(1, AdjustParams::default(), [])
        .unwrap()
        .render_parameters();
    block.validate().unwrap();

    assert_eq!(block.get(indices::GRAIN_AMOUNT), 0.0);
    assert_eq!(block.get(indices::GRAIN_SIZE), 1.0);
    assert_eq!(block.get(indices::VIGNETTE), 0.0);
    assert_eq!(block.get(indices::VIGNETTE_MID), 50.0);
}

#[test]
fn final_composition_is_stateless_global_and_fused() {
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
            !COMPOSITION_GRAPH.contains(forbidden),
            "forbidden graph token {forbidden}"
        );
    }
    assert!(COMPOSITION_GRAPH.contains("kGrainSeed = 0x68bc21ebu"));
    assert!(COMPOSITION_GRAPH.contains("grain_value_noise"));
    assert!(COMPOSITION_GRAPH.contains("vignette_gain"));
    assert!(COMPOSITION_GRAPH.contains("grain_offset"));

    assert_eq!(
        TONE_GENERATOR.matches("HALIDE_REGISTER_GENERATOR").count(),
        1
    );
    assert_eq!(TONE_GENERATOR.matches("frame.gpu_tile").count(), 1);
    assert!(TONE_GENERATOR.contains("tile_origin_x + x"));
    assert!(TONE_GENERATOR.contains("tile_origin_y + y"));
    assert!(TONE_GENERATOR.contains("u6_finish_controls"));
    assert!(TONE_GENERATOR.contains("u6_composed_rgb"));
    assert!(TONE_GENERATOR.contains("composition::lightcraft_vignette"));
    assert!(TONE_GENERATOR.contains("composition::lightcraft_grain_offset"));
}

#[test]
fn public_and_wire_defaults_are_canonical() {
    let typed = HalideParameterSnapshot::new(1, AdjustParams::default(), [])
        .unwrap()
        .render_parameters();
    let wire = pm_render_contract::RenderParameterBlock::default();
    assert!(typed.bitwise_eq(&wire));
    assert_eq!(typed.get(indices::SHARPEN_RADIUS), 1.0);
    assert_eq!(typed.get(indices::SHARPEN_DETAIL), 25.0);
    assert_eq!(typed.get(indices::KEEP_TEXTURE), 50.0);
    assert_eq!(typed.get(indices::GRAIN_SIZE), 1.0);
    assert_eq!(typed.get(indices::VIGNETTE_MID), 50.0);
}
