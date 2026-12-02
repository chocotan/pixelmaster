use pm_engine::{
    halide_params::indices, AdjustParams, HalideParameterSnapshot, HALIDE_PARAMETER_SCHEMA_REVISION,
};

#[test]
fn tone_controls_pack_into_the_versioned_halide_block() {
    let params = AdjustParams {
        exposure: 1.25,
        contrast: -35.0,
        highlights: -42.0,
        shadows: 31.0,
        levels_in_black: 0.05,
        levels_in_white: 0.92,
        levels_gamma: 1.2,
        lt_mask: 4.0,
        lt_semantic: 3.0,
        lt_exposure: -0.75,
        lt_saturation: -100.0,
        ..AdjustParams::default()
    };

    let snapshot = HalideParameterSnapshot::new(9, params, []).unwrap();
    let block = snapshot.render_parameters();
    assert_eq!(snapshot.schema_revision, HALIDE_PARAMETER_SCHEMA_REVISION);
    assert_eq!(block.get(indices::EXPOSURE), 1.25);
    assert_eq!(block.get(indices::CONTRAST), -35.0);
    assert_eq!(block.get(indices::HIGHLIGHTS), -42.0);
    assert_eq!(block.get(indices::SHADOWS), 31.0);
    assert_eq!(block.get(indices::LEVELS_IN_BLACK), 0.05);
    assert_eq!(block.get(indices::LEVELS_IN_WHITE), 0.92);
    assert_eq!(block.get(indices::LEVELS_GAMMA), 1.2);
    assert_eq!(block.get(indices::LOCAL_MASK), 4.0);
    assert_eq!(block.get(indices::LOCAL_SEMANTIC), 3.0);
    assert_eq!(block.get(indices::LOCAL_EXPOSURE), -0.75);
    assert_eq!(block.get(indices::LOCAL_SATURATION), -100.0);
}

#[test]
fn neutral_tone_block_is_finite_and_identity_shaped() {
    let snapshot = HalideParameterSnapshot::new(1, AdjustParams::default(), []).unwrap();
    let block = snapshot.render_parameters();
    block.validate().unwrap();
    assert_eq!(block.get(indices::EXPOSURE), 0.0);
    assert_eq!(block.get(indices::CONTRAST), 0.0);
    assert_eq!(block.get(indices::LEVELS_IN_BLACK), 0.0);
    assert_eq!(block.get(indices::LEVELS_IN_WHITE), 1.0);
    assert_eq!(block.get(indices::LEVELS_GAMMA), 1.0);
    assert_eq!(block.get(indices::LEVELS_OUT_BLACK), 0.0);
    assert_eq!(block.get(indices::LEVELS_OUT_WHITE), 1.0);
    assert_eq!(block.get(indices::APPLY_CURVE), 1.0);
}
