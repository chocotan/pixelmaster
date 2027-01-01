use super::*;

#[test]
fn skin_color_defaults_and_signed_values() {
    let legacy: AdjustParams =
        serde_json::from_str(r#"{"skinWhiten":55,"futurePortraitField":42}"#).unwrap();
    assert_eq!((legacy.skin_temperature, legacy.skin_tint), (0.0, 0.0));
    for (temperature, tint) in [(-100.0, 100.0), (100.0, -100.0), (-37.5, 18.25)] {
        let params: AdjustParams = serde_json::from_value(serde_json::json!({
            "skinTemperature": temperature, "skinTint": tint
        }))
        .unwrap();
        let json = serde_json::to_value(params).unwrap();
        assert_eq!(json["skinTemperature"], temperature);
        assert_eq!(json["skinTint"], tint);

        assert_eq!(params.skin_temperature, temperature);
        assert_eq!(params.skin_tint, tint);
        assert_eq!(params.teeth_brightness, 70.0);
        assert_eq!(params.teeth_desaturation, 70.0);
        assert_eq!(params.neutral_gray_stereoscopic, 0.0);
        RecipeValidator::validate(1, &params).unwrap();
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -100.01, 100.01] {
        assert!(RecipeValidator::validate(
            1,
            &AdjustParams {
                skin_temperature: value,
                ..Default::default()
            }
        )
        .is_err());
        assert!(RecipeValidator::validate(
            1,
            &AdjustParams {
                skin_tint: value,
                ..Default::default()
            }
        )
        .is_err());
    }
}

#[test]
fn skin_color_project_snapshots_and_general_presets_preserve_photo_state() {
    let mut project: crate::project::Project = serde_json::from_value(serde_json::json!({
        "version": 1, "current": 1, "photos": [
            {"path": "legacy.jpg", "params": {"futurePortrait": {"enabled": true}}},
            {"path": "signed.jpg", "params": {"skinTemperature": -65, "skinTint": -23,
                "futurePortrait": {"strength": 7}}, "futurePhoto": [1, 2]}
        ]
    }))
    .unwrap();
    assert_eq!(
        (
            project.photos[0].params.skin_temperature,
            project.photos[0].params.skin_tint
        ),
        (0.0, 0.0)
    );
    let photo = &mut project.photos[1];
    let snapshot = photo.editor_snapshot();
    photo.params.skin_temperature = 100.0;
    photo.params.skin_tint = 100.0;
    photo.restore_snapshot(&snapshot);
    let preset = crate::presets::EditPreset::capture(
        "skin excluded".into(),
        photo.params,
        photo.curves.clone(),
    )
    .unwrap();
    assert!(!preset.adjustments.contains_key("skinTemperature"));
    assert!(!preset.adjustments.contains_key("skinTint"));
    let (applied, _) = preset.apply(photo.params).unwrap();
    assert_eq!(
        (applied.skin_temperature, applied.skin_tint),
        (-65.0, -23.0)
    );
    let saved = serde_json::to_value(&project).unwrap();
    assert_eq!(saved["current"], 1);
    assert_eq!(
        saved["photos"][0]["params"]["futurePortrait"]["enabled"],
        true
    );
    assert_eq!(
        saved["photos"][1]["params"]["futurePortrait"]["strength"],
        7
    );
    assert_eq!(saved["photos"][1]["futurePhoto"], serde_json::json!([1, 2]));
    let restored: crate::project::Project = serde_json::from_value(saved).unwrap();
    assert_eq!(
        (
            restored.photos[1].params.skin_temperature,
            restored.photos[1].params.skin_tint
        ),
        (-65.0, -23.0)
    );
}

#[test]
fn teeth_children_have_independent_defaults() {
    let old: AdjustParams = serde_json::from_str(r#"{"teethWhite":55}"#).unwrap();
    assert_eq!((old.teeth_brightness, old.teeth_desaturation), (70.0, 70.0));
    let params: AdjustParams =
        serde_json::from_str(r#"{"teethBrightness":0,"teethDesaturation":83}"#).unwrap();

    assert_eq!(params.teeth_brightness, 0.0);
    assert_eq!(params.teeth_desaturation, 83.0);
    assert_eq!(params.teeth_white, 0.0);
    assert_eq!(params.neutral_gray_stereoscopic, 0.0);
    for value in [f32::NAN, f32::INFINITY, -1.0, 101.0] {
        assert!(RecipeValidator::validate(
            1,
            &AdjustParams {
                teeth_brightness: value,
                ..Default::default()
            }
        )
        .is_err());
        assert!(RecipeValidator::validate(
            1,
            &AdjustParams {
                teeth_desaturation: value,
                ..Default::default()
            }
        )
        .is_err());
    }
}

#[test]
fn rejects_non_finite_public_parameter() {
    let params = AdjustParams {
        exposure: f32::NAN,
        ..AdjustParams::default()
    };
    assert!(RecipeValidator::validate(1, &params).is_err());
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
    for (wheel, expected) in wheels.into_iter().zip(expected) {
        let actual = grading_wheel(wheel);
        for j in 0..3 {
            assert!((actual[j] - expected[j]).abs() < 1e-7);
        }
    }
}

#[test]
fn crop_validation_uses_the_real_source_extent_at_render_boundary() {
    let params = AdjustParams {
        crop: crate::crop::CropSettings {
            rect: crate::crop::CropRect {
                x: 0.0,
                y: 0.0,
                width: 0.375,
                height: 0.5,
            },
            aspect: crate::crop::CropAspect::Square,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(params
        .crop
        .frame(crate::crop::SourceSize {
            width: 4000,
            height: 3000
        })
        .is_ok());
}

#[test]
fn neutral_point_samples_do_not_enable_processing_and_active_samples_are_dense() {
    use crate::point_color::*;
    let mut params = AdjustParams {
        point_count: 2.0,
        ..Default::default()
    };
    assert_eq!(params.active_points().count(), 0);
    params.point_colors[1] = PointColor {
        lum: 0.6,
        chroma: 0.1,
        hue: 45.0,
        hue_shift: 20.0,
        ..Default::default()
    };
    let mut active = params.active_points();
    let packed = active.next().unwrap().words();
    assert_eq!(active.count(), 0);
    assert_eq!(packed[0], 0.6);
    assert!((packed[3] - 0.1).abs() < 1e-7);
    params.point_count = 9.0;
    assert!(RecipeValidator::validate(3, &params).is_err());
}
