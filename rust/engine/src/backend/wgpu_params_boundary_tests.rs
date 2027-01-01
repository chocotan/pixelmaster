use super::*;
fn source() -> GpuSourceInfo {
    GpuSourceInfo {
        width: 600,
        height: 400,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        exposure_bias: 0.0,
    }
}
#[test]
fn invalid_metadata_nonfinite_values_and_deferred_auxiliary_settings_are_explicit_errors() {
    let mut src = source();
    src.exposure_bias = f32::NAN;
    assert!(pack(&AdjustParams::default(), src, 300, 200).is_err());
    src = source();
    src.as_shot_wb = Some(AsShotWb { kelvin: 0.0, tint: 0.0 });
    assert!(pack(&AdjustParams::default(), src, 300, 200).is_err());
    assert!(pack(
        &AdjustParams {
            contrast: f32::NAN,
            ..Default::default()
        },
        source(),
        300,
        200
    )
    .is_err());
    assert!(pack(
        &AdjustParams {
            retouch_textured_smooth: 1.0,
            ..Default::default()
        },
        source(),
        300,
        200
    )
    .unwrap_err()
    .to_string()
    .contains("retouchTexturedSmooth"));
    let p = AdjustParams {
        hdr_enabled: true,
        clarity: 90.0,
        sdr_clarity: 50.0,
        lt_mask: 1.0,
        lt_clarity: -40.0,
        ..Default::default()
    };
    let gpu = pack(&p, source(), 300, 200).unwrap();
    assert_eq!(gpu.tone.detail[1], 140.0, "local clarity must be added before clamping");
    assert_eq!(local_records(&p).unwrap()[0].values[8], -40.0);
    assert_eq!(gpu.denoise.input_origin, [4, 4]);
    let mut p = AdjustParams::default();
    p.lt_hsl_bank[1] = 1.0;
    assert!(pack(&p, source(), 300, 200).is_ok());
    assert_eq!(local_records(&p).unwrap()[0].values, [0.; crate::LOCAL_ADJUSTMENT_VALUES]);
    p = AdjustParams::default();
    p.lt_adjustment_bank[0] = f32::NAN;
    assert!(local_records(&p).is_err());
    p = AdjustParams::default();
    p.lt_curve_active[0] = 1;
    assert!(pack(&p, source(), 300, 200).is_ok());
    assert_eq!(local_records(&p).unwrap().len(), 1);
}
