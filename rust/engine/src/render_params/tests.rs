    use super::*;

    #[test]
    fn skin_color_defaults_signed_values_and_packing_are_compatible() {
        let legacy: AdjustParams = serde_json::from_str(r#"{"skinWhiten":55,"futurePortraitField":42}"#).unwrap();
        assert_eq!((legacy.skin_temperature, legacy.skin_tint), (0.0, 0.0));
        let default_block = HalideParameterSnapshot::new(1, legacy, []).unwrap().render_parameters();
        assert_eq!(default_block.get(indices::SKIN_TEMPERATURE).to_bits(), 0.0f32.to_bits());
        assert_eq!(default_block.get(indices::SKIN_TINT).to_bits(), 0.0f32.to_bits());
        for (temperature, tint) in [(-100.0, 100.0), (100.0, -100.0), (-37.5, 18.25)] {
            let params: AdjustParams = serde_json::from_value(serde_json::json!({
                "skinTemperature": temperature, "skinTint": tint
            })).unwrap();
            let json = serde_json::to_value(params).unwrap();
            assert_eq!(json["skinTemperature"], temperature);
            assert_eq!(json["skinTint"], tint);
            let block = HalideParameterSnapshot::new(1, params, []).unwrap().render_parameters();
            assert_eq!(block.get(indices::SKIN_TEMPERATURE), temperature);
            assert_eq!(block.get(indices::SKIN_TINT), tint);
            assert_eq!(block.get(indices::TEETH_BRIGHTNESS), 70.0);
            assert_eq!(block.get(indices::TEETH_DESATURATION), 70.0);
            assert_eq!(block.get(indices::NEUTRAL_GRAY_STEREOSCOPIC), 0.0);
            assert_eq!(block.as_flat_vec().len(), 1920);
            block.validate().unwrap();
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -100.01, 100.01] {
            assert!(HalideParameterSnapshot::new(1, AdjustParams { skin_temperature: value, ..Default::default() }, []).is_err());
            assert!(HalideParameterSnapshot::new(1, AdjustParams { skin_tint: value, ..Default::default() }, []).is_err());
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
        })).unwrap();
        assert_eq!((project.photos[0].params.skin_temperature, project.photos[0].params.skin_tint), (0.0, 0.0));
        let photo = &mut project.photos[1];
        let snapshot = photo.editor_snapshot();
        photo.params.skin_temperature = 100.0;
        photo.params.skin_tint = 100.0;
        photo.restore_snapshot(&snapshot);
        let preset = crate::presets::EditPreset::capture("skin excluded".into(), photo.params, photo.curves.clone()).unwrap();
        assert!(!preset.adjustments.contains_key("skinTemperature"));
        assert!(!preset.adjustments.contains_key("skinTint"));
        let (applied, _) = preset.apply(photo.params).unwrap();
        assert_eq!((applied.skin_temperature, applied.skin_tint), (-65.0, -23.0));
        let saved = serde_json::to_value(&project).unwrap();
        assert_eq!(saved["current"], 1);
        assert_eq!(saved["photos"][0]["params"]["futurePortrait"]["enabled"], true);
        assert_eq!(saved["photos"][1]["params"]["futurePortrait"]["strength"], 7);
        assert_eq!(saved["photos"][1]["futurePhoto"], serde_json::json!([1, 2]));
        let restored: crate::project::Project = serde_json::from_value(saved).unwrap();
        assert_eq!((restored.photos[1].params.skin_temperature, restored.photos[1].params.skin_tint), (-65.0, -23.0));
    }

    #[test]
    fn teeth_children_keep_legacy_defaults_and_pack_independently() {
        let old: AdjustParams = serde_json::from_str(r#"{"teethWhite":55}"#).unwrap();
        assert_eq!((old.teeth_brightness, old.teeth_desaturation), (70.0, 70.0));
        let params: AdjustParams = serde_json::from_str(r#"{"teethBrightness":0,"teethDesaturation":83}"#).unwrap();
        let block = HalideParameterSnapshot::new(1, params, []).unwrap().render_parameters();
        assert_eq!(block.get(indices::TEETH_BRIGHTNESS), 0.0);
        assert_eq!(block.get(indices::TEETH_DESATURATION), 83.0);
        assert_eq!(block.get(indices::TEETH_WHITE), 0.0);
        assert_eq!(block.get(indices::NEUTRAL_GRAY_STEREOSCOPIC), 0.0);
        for value in [f32::NAN, f32::INFINITY, -1.0, 101.0] {
            assert!(HalideParameterSnapshot::new(1, AdjustParams { teeth_brightness: value, ..Default::default() }, []).is_err());
            assert!(HalideParameterSnapshot::new(1, AdjustParams { teeth_desaturation: value, ..Default::default() }, []).is_err());
        }
    }

    #[test]
    fn packs_every_cosmetic_without_overlapping_local_records() {
        let params = AdjustParams {
            keep_texture: 11.0,
            neutral_gray_stereoscopic: 23.0,
            deoil: 12.0,
            skin_texture: 13.0,
            skin_whiten: 14.0,
            skin_ruddy: 15.0,
            face_bright: 16.0,
            face_skin_uniform: 17.0,
            body_skin_uniform: 18.0,
            dark_circle: 19.0,
            teeth_white: 20.0,
            eye_bright: 21.0,
            eye_red: 22.0,
            ..AdjustParams::default()
        };
        let block = HalideParameterSnapshot::new(1, params, [])
            .unwrap()
            .render_parameters();
        for (slot, value) in [
            (indices::KEEP_TEXTURE, 11.0),
            (indices::NEUTRAL_GRAY_STEREOSCOPIC, 23.0),
            (indices::DEOIL, 12.0),
            // skin_smooth is 0 here, so skin_texture passes through unchanged.
            (indices::SKIN_TEXTURE, 13.0),
            (indices::SKIN_WHITEN, 14.0),
            (indices::SKIN_RUDDY, 15.0),
            (indices::FACE_BRIGHT, 16.0),
            (indices::FACE_SKIN_UNIFORM, 17.0),
            (indices::BODY_SKIN_UNIFORM, 18.0),
            (indices::DARK_CIRCLE, 19.0),
            (indices::TEETH_WHITE, 20.0),
            (indices::EYE_BRIGHT, 21.0),
            (indices::EYE_RED, 22.0),
        ] {
            assert_eq!(block.get(slot), value);
        }
        assert_eq!(
            indices::BODY_SKIN_UNIFORM,
            indices::LOCAL_ADJUSTMENT_BANK
                + indices::LOCAL_ADJUSTMENT_MAX_RECORDS * indices::LOCAL_ADJUSTMENT_RECORD_VALUES
        );
    }

    #[test]
    fn reports_all_extended_local_sidecar_revisions() {
        use pm_render_contract::{
            ElementType, MappingRole, LOCAL_ADJUSTMENT_RECORDS, LOCAL_CURVE_SAMPLES,
        };
        let descriptors = [
            (
                SidecarKind::LocalCurve,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    LOCAL_CURVE_SAMPLES as u32,
                    LOCAL_ADJUSTMENT_RECORDS as u32,
                    4,
                    7,
                    11,
                )
                .unwrap(),
            ),
            (
                SidecarKind::LocalHsl,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    24,
                    LOCAL_ADJUSTMENT_RECORDS as u32,
                    1,
                    7,
                    12,
                )
                .unwrap(),
            ),
            (
                SidecarKind::CustomMask,
                MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 8, 8, 8, 7, 13)
                    .unwrap(),
            ),
        ];
        let revisions = HalideParameterSnapshot::new(1, AdjustParams::default(), descriptors)
            .unwrap()
            .sidecar_revisions();
        assert_eq!(revisions.local_curve, 11);
        assert_eq!(revisions.local_hsl, 12);
        assert_eq!(revisions.custom_mask, 13);
    }

    #[test]
    fn packs_all_local_controls_as_runtime_records() {
        let mut params = AdjustParams::default();
        params.lt_adjustment_bank[4] = 80.0; // slot 0 shadows
        let second = 5 * indices::LOCAL_ADJUSTMENT_VALUE_COUNT;
        params.lt_adjustment_bank[second] = 1.25; // slot 5 exposure
        let block = HalideParameterSnapshot::new(1, params, [])
            .unwrap()
            .render_parameters();
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_COUNT), 2.0);
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_BANK), 32.0);
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_BANK + 1 + 4), 80.0);
        let record = indices::LOCAL_ADJUSTMENT_BANK + indices::LOCAL_ADJUSTMENT_RECORD_VALUES;
        assert_eq!(block.get(record), 37.0);
        assert_eq!(block.get(record + 1), 1.25);
    }

    #[test]
    fn rejects_non_finite_public_parameter() {
        let params = AdjustParams {
            exposure: f32::NAN,
            ..AdjustParams::default()
        };
        assert!(HalideParameterSnapshot::new(1, params, []).is_err());
    }
