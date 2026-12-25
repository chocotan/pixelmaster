use super::*;
use crate::{AsShotWb, ExifInfo, SourceEncoding};
fn source() -> DecodedImage {
    DecodedImage {
        width: 1,
        height: 1,
        pixels_f16: [0.25f32, 0.5, 0.75, 0.5]
            .into_iter()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: ExifInfo::default(),
        optical: None,
    }
}
#[test]
fn source_validation_accepts_transparency_raw_and_the_complete_legacy_metadata_domain() {
    let mut source = source();
    assert!(validate_source(&source).is_ok());
    source.encoding = SourceEncoding::LinearSrgb;
    for (kelvin, tint) in [(1000.0, -200.0), (50000.0, 200.0), (4321.0, 8.0)] {
        source.as_shot_wb = Some(AsShotWb { kelvin, tint });
        let info = validate_source(&source).unwrap();
        assert!(parameters_for_render(&AdjustParams::default(), info, 1, 1).is_ok());
    }
    source.as_shot_wb = Some(AsShotWb {
        kelvin: 999.0,
        tint: 0.0,
    });
    assert!(validate_source(&source).is_err());
    source.as_shot_wb = None;
    source.pixels_f16.pop();
    assert!(validate_source(&source).is_err());
    source = super::tests::source();
    source.exif.exposure_bias = f32::NAN;
    assert!(validate_source(&source).is_err());
}
#[test]
fn implemented_adjustments_are_accepted_and_unconnected_features_fail_explicitly() {
    let source = GpuSourceInfo::from(&source());
    for p in [
        AdjustParams::default(),
        AdjustParams {
            exposure: 1.0,
            grain_amount: 10.0,
            ..Default::default()
        },
        AdjustParams {
            hsl: [[1.0, 2.0, 3.0]; 8],
            ..Default::default()
        },
        AdjustParams {
            skin_smooth: 1.0,
            ..Default::default()
        },
    ] {
        assert!(parameters_for_render(&p, source, 1, 1).is_ok());
    }
    assert!(parameters_for_render(
        &AdjustParams {
            retouch_textured_smooth: 1.0,
            ..Default::default()
        },
        source,
        1,
        1
    )
    .unwrap_err()
    .to_string()
    .contains("retouchTexturedSmooth"));
    assert!(parameters_for_render(
        &AdjustParams {
            lt_mask: 1.0,
            lt_exposure: 1.0,
            ..Default::default()
        },
        source,
        1,
        1
    )
    .is_ok());
    assert!(parameters_for_render(
        &AdjustParams {
            exposure: f32::NAN,
            ..Default::default()
        },
        source,
        1,
        1
    )
    .is_err());
}
