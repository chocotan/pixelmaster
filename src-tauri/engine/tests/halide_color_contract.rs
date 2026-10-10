use pm_engine::{halide_params::indices, AdjustParams, HalideParameterSnapshot};

#[test]
fn color_controls_pack_without_aliasing_other_domains() {
    let mut params = AdjustParams {
        saturation: -100.0,
        vibrance: 40.0,
        calib_bh: 22.0,
        calib_bs: -17.0,
        ..AdjustParams::default()
    };
    params.hsl[3] = [12.0, -21.0, 33.0];

    let block = HalideParameterSnapshot::new(4, params, [])
        .unwrap()
        .render_parameters();
    assert_eq!(block.get(indices::SATURATION), -100.0);
    assert_eq!(block.get(indices::VIBRANCE), 40.0);
    assert_eq!(block.get(indices::HSL_BASE + 9), 12.0);
    assert_eq!(block.get(indices::HSL_BASE + 10), -21.0);
    assert_eq!(block.get(indices::HSL_BASE + 11), 33.0);
    assert_eq!(block.get(indices::CALIBRATION_BASE + 4), 22.0);
    assert_eq!(block.get(indices::CALIBRATION_BASE + 5), -17.0);
    // Removed color-editor/grading/rgb-levels slots stay at their harmless
    // defaults so legacy project files never shift surviving controls.
    assert_eq!(block.get(indices::COLOR_EDITOR_BASE), 0.0);
    assert_eq!(block.get(indices::GRADING_BASE), 0.0);
    assert_eq!(block.get(indices::RGB_LEVELS_BASE), 0.0);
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

#[test]
fn grading_wheels_match_unmodified_upstream_oklch_offsets() {
    let wheels = [
        [210.0, 35.0, -10.0],
        [45.0, 20.0, 5.0],
        [30.0, 15.0, 10.0],
        [270.0, 5.0, 0.0],
    ];
    let expected = [
        [-0.0075004543f32, -0.0305940062, -0.012],
        [0.0018157162, 0.0179081876, 0.006],
        [0.0081672454, 0.0107492395, 0.012],
        [0.0018136456, -0.0041183359, 0.0],
    ];
    let params = AdjustParams {
        bw_enabled: 1.0,
        bw_mix: [20.0, -10.0, 0.0, 0.0, 0.0, -30.0, 0.0, 0.0],
        color_grading: wheels,
        grading_blending: 60.0,
        grading_balance: -20.0,
        ..Default::default()
    };
    let block = HalideParameterSnapshot::new(1, params, [])
        .unwrap()
        .render_parameters();
    use pm_engine::halide_params::*;
    assert_eq!(block.get(BW_ENABLED), 1.0);
    assert_eq!(block.get(COLOR_GRADING_ENABLED), 1.0);
    assert_eq!(block.get(BW_MIX_BASE + 5), -0.3);
    for i in 0..4 {
        for j in 0..3 {
            assert!((block.get(COLOR_GRADING_BASE + i * 3 + j) - expected[i][j]).abs() < 1e-7);
        }
    }
    assert_eq!(block.get(GRADING_BLENDING), 0.6);
    assert_eq!(block.get(GRADING_BALANCE), -0.2);
    for index in [
        indices::BODY_SKIN_UNIFORM,
        indices::DARK_CIRCLE,
        indices::TEETH_WHITE,
        indices::EYE_BRIGHT,
        indices::EYE_RED,
    ] {
        assert_eq!(block.get(index), 0.0);
    }
}

#[test]
fn edit_extensions_preserve_portrait_and_crop_parameter_owners() {
    let params = AdjustParams {
        body_skin_uniform: 11.0,
        dark_circle: 22.0,
        teeth_white: 33.0,
        eye_bright: 44.0,
        eye_red: 55.0,
        bw_enabled: 1.0,
        grading_blending: 75.0,
        color_grading: [[30.0, 20.0, 10.0]; 4],
        ..Default::default()
    };
    let block = HalideParameterSnapshot::new(1, params, [])
        .unwrap()
        .with_crop_source(600, 400)
        .unwrap()
        .render_parameters();
    for (index, value) in [
        (indices::BODY_SKIN_UNIFORM, 11.0),
        (indices::DARK_CIRCLE, 22.0),
        (indices::TEETH_WHITE, 33.0),
        (indices::EYE_BRIGHT, 44.0),
        (indices::EYE_RED, 55.0),
    ] {
        assert_eq!(block.get(index), value);
    }
    assert_eq!(block.get(pm_engine::halide_params::BW_ENABLED), 1.0);
    assert_eq!(
        block.get(pm_engine::halide_params::COLOR_GRADING_ENABLED),
        1.0
    );
    assert_eq!(block.get(pm_engine::crop::CROP_ACTIVE), 0.0);
}

#[test]
fn crop_validation_uses_the_real_source_extent_at_snapshot_boundary() {
    let params=AdjustParams{crop:pm_engine::crop::CropSettings{
        rect:pm_engine::crop::CropRect{x:0.0,y:0.0,width:0.375,height:0.5},
        aspect:pm_engine::crop::CropAspect::Square,..Default::default()},..Default::default()};
    let snapshot=HalideParameterSnapshot::new(1,params,[]).unwrap()
        .with_crop_source(4000,3000).unwrap();
    assert_eq!(snapshot.render_parameters().get(pm_engine::crop::CROP_ACTIVE),1.0);
    assert!(HalideParameterSnapshot::new(2,params,[]).unwrap()
        .with_crop_source(4000,3000).is_ok());
}

#[test]
fn neutral_point_samples_do_not_enable_processing_and_active_samples_are_dense() {
    use pm_engine::point_color::*;
    let mut params = AdjustParams {
        point_count: 2.0,
        ..Default::default()
    };
    let plain = HalideParameterSnapshot::new(1, params, [])
        .unwrap()
        .render_parameters();
    assert_eq!(plain.get(POINT_COUNT), 0.0);
    params.point_colors[1] = PointColor {
        lum: 0.6,
        chroma: 0.1,
        hue: 45.0,
        hue_shift: 20.0,
        ..Default::default()
    };
    let packed = HalideParameterSnapshot::new(2, params, [])
        .unwrap()
        .render_parameters();
    assert_eq!(packed.get(POINT_COUNT), 1.0);
    assert_eq!(packed.get(POINT_BASE), 0.6);
    assert!((packed.get(POINT_BASE + 3) - 0.1).abs() < 1e-7);
    params.point_count = 9.0;
    assert!(HalideParameterSnapshot::new(3, params, []).is_err());
}
