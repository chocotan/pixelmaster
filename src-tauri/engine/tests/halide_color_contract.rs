use pm_engine::{halide_params::indices, AdjustParams, HalideParameterSnapshot};

#[test]
fn color_controls_pack_without_aliasing_other_domains() {
    let mut params = AdjustParams {
        saturation: -100.0,
        vibrance: 40.0,
        cg_mid_h: 195.0,
        cg_mid_s: 35.0,
        cg_mid_l: -8.0,
        calib_bh: 22.0,
        calib_bs: -17.0,
        ..AdjustParams::default()
    };
    params.hsl[3] = [12.0, -21.0, 33.0];
    params.ce_selections[2] = [
        1.0, 120.0, 70.0, 40.0, 35.0, 50.0, 30.0, 40.0, 9.0, -15.0, 18.0, 25.0,
    ];
    params.levels_rgb[1] = [0.03, 0.95, 0.8, 0.02, 0.98];

    let block = HalideParameterSnapshot::new(4, params, [])
        .unwrap()
        .render_parameters();
    assert_eq!(block.get(indices::SATURATION), -100.0);
    assert_eq!(block.get(indices::VIBRANCE), 40.0);
    assert_eq!(block.get(indices::HSL_BASE + 9), 12.0);
    assert_eq!(block.get(indices::HSL_BASE + 10), -21.0);
    assert_eq!(block.get(indices::HSL_BASE + 11), 33.0);
    assert_eq!(block.get(indices::COLOR_EDITOR_BASE + 24), 1.0);
    assert_eq!(block.get(indices::COLOR_EDITOR_BASE + 25), 120.0);
    assert_eq!(block.get(indices::GRADING_BASE + 3), 195.0);
    assert_eq!(block.get(indices::GRADING_BASE + 4), 35.0);
    assert_eq!(block.get(indices::GRADING_BASE + 5), -8.0);
    assert_eq!(block.get(indices::CALIBRATION_BASE + 4), 22.0);
    assert_eq!(block.get(indices::CALIBRATION_BASE + 5), -17.0);
    assert_eq!(block.get(indices::RGB_LEVELS_BASE + 5), 0.03);
    assert_eq!(block.get(indices::RGB_LEVELS_BASE + 9), 0.98);
    assert_eq!(block.get(indices::CALIBRATION_MATRIX_ENABLED), 1.0);
    for row in 0..3 {
        let row_sum = (0..3)
            .map(|column| block.get(indices::CALIBRATION_MATRIX_BASE + row * 3 + column))
            .sum::<f32>();
        assert!((row_sum - 1.0).abs() < 1e-3);
    }
}

#[test]
fn packing_is_deterministic_and_uses_the_full_fixed_contract() {
    let params = AdjustParams::default();
    let first = HalideParameterSnapshot::new(1, params, [])
        .unwrap()
        .render_parameters();
    let second = HalideParameterSnapshot::new(2, params, [])
        .unwrap()
        .render_parameters();
    assert_eq!(first, second);
    assert_eq!(
        first.as_flat_vec().len(),
        pm_render_contract::RENDER_PARAMETER_FLOATS
    );
}
