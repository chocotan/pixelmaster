//! End-to-end typed body routing and owner isolation; CPU only, no model/device.
use crate::*;

fn two_people() -> PhotoAnalysis {
    let mut a = PhotoAnalysis {
        context: Default::default(),
        source_width: 256,
        source_height: 256,
        proxy_width: 256,
        proxy_height: 256,
        person_count: 2,
        face_mask_rgba: None,
        local_tone_bank: Some(vec![0; 256 * 256 * 68]),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: vec![],
        slot_faces: [0, 1, -1, -1],
        person_previews: std::array::from_fn(|_| None),
        face_flows: vec![],
        face_smooth_flows: vec![],
        body_slim_flows: vec![],
        body_shaping_materials: vec![],
    };
    for (index, x) in [64.0_f32, 192.0].into_iter().enumerate() {
        a.context.faces.push(pm_ai::Face {
            bbox: [x - 12.0, 15.0, x + 12.0, 40.0],
            score: 1.0,
            kps: [
                [x - 5.0, 25.0],
                [x + 5.0, 25.0],
                [x, 30.0],
                [x - 4.0, 35.0],
                [x + 4.0, 35.0],
            ],
            landmarks: vec![[x, 30.0]; 106],
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.5; 3],
            regions: None,
            person_id: Some(index as u8),
            instance_id: None,
        });
        let mut keypoints = [[x, 30.0, 1.0]; 17];
        for (i, dx, y) in [
            (5, -16.0, 60.0),
            (6, 16.0, 60.0),
            (7, -48.0, 85.0),
            (8, 48.0, 85.0),
            (9, -52.0, 110.0),
            (10, 52.0, 110.0),
            (11, -15.0, 120.0),
            (12, 15.0, 120.0),
            (13, -16.0, 170.0),
            (14, 16.0, 170.0),
            (15, -16.0, 220.0),
            (16, 16.0, 220.0),
        ] {
            keypoints[i] = [x + dx, y, 1.0];
        }
        a.context.poses.push(pm_ai::pose::PoseInstance {
            bbox: [x - 60.0, 10.0, x + 60.0, 240.0],
            keypoints,
            score: 1.0,
            reliability: 1.0,
            person_id: index as u8,
            face_index: Some(index),
            instance_id: None,
        });
        for y in 50..130 {
            for px in (x as usize - 24)..(x as usize + 25) {
                a.local_tone_bank.as_mut().unwrap()[(y * 256 + px) * 68 + index * 17] = 255;
            }
        }
    }
    a
}

#[test]
fn all_body_and_bilateral_fields_survive_json_typed_route_without_normalization() -> Result<()> {
    fn check_field(
        key: &str,
        typed: fn(&AdjustParams) -> f32,
        warp: fn(&pm_ai::warp::LiquifyParams) -> f32,
    ) -> Result<()> {
        for raw in [-100.0_f32, -50.0, 0.0, 50.0, 100.0] {
            let p: AdjustParams = serde_json::from_value(serde_json::json!({key:raw}))?;
            let liquify = masks::liquify_params_from_adjust(&p);
            assert_eq!(typed(&p), raw, "typed {key}");
            assert_eq!(warp(&liquify), raw, "warp {key}");
            if raw != 0.0 {
                assert!(
                    pipeline::geometry_sidecar_required(&p),
                    "{key} must request geometry"
                );
            }
        }
        Ok(())
    }
    macro_rules! check {
        ($($field:ident => $key:literal),+ $(,)?) => {$(
            check_field($key, |p| p.$field, |p| p.$field)?;
        )+};
    }
    check!(body_slim=>"bodySlim", body_slim_inc=>"bodySlimInc", body_fluency=>"bodyFluency",
        body_height=>"bodyHeight", upper_body_len=>"upperBodyLen", waist_len=>"waistLen",
        long_legs=>"longLegs", long_legs_thigh=>"longLegsThigh", long_legs_calf=>"longLegsCalf",
        thigh=>"thigh", calf=>"calf", little_head=>"littleHead", neck_len=>"neckLen",
        slim_neck=>"slimNeck", swan_neck=>"swanNeck", right_shoulder=>"rightShoulder",
        shoulder_width=>"shoulderWidth", slim_arm=>"slimArm", chest_enlarge=>"chestEnlarge",
        chest_lift=>"chestLift", slim_waist=>"slimWaist", hips=>"hips", pregnant_protect=>"pregnantProtect",
        eye_size_left=>"eyeSizeLeft", eye_size_right=>"eyeSizeRight",
        pupil_size_left=>"pupilSizeLeft", pupil_size_right=>"pupilSizeRight",
        eye_height_left=>"eyeHeightLeft", eye_height_right=>"eyeHeightRight",
        eye_width_left=>"eyeWidthLeft", eye_width_right=>"eyeWidthRight",
        eye_pos_left=>"eyePosLeft", eye_pos_right=>"eyePosRight",
        eye_corner_in_left=>"eyeCornerInLeft", eye_corner_in_right=>"eyeCornerInRight",
        eye_corner_out_left=>"eyeCornerOutLeft", eye_corner_out_right=>"eyeCornerOutRight",
        eye_lid_down_left=>"eyeLidDownLeft", eye_lid_down_right=>"eyeLidDownRight",
        eye_tilt_left=>"eyeTiltLeft", eye_tilt_right=>"eyeTiltRight",
        gum_reduce_left=>"gumReduceLeft", gum_reduce_right=>"gumReduceRight",
        brow_thick_left=>"browThickLeft", brow_thick_right=>"browThickRight",
        brow_tilt_left=>"browTiltLeft", brow_tilt_right=>"browTiltRight",
        brow_height_left=>"browHeightLeft", brow_height_right=>"browHeightRight",
        brow_shape_left=>"browShapeLeft", brow_shape_right=>"browShapeRight",
        brow_len_left=>"browLenLeft", brow_len_right=>"browLenRight",
        brow_tail_left=>"browTailLeft", brow_tail_right=>"browTailRight");
    Ok(())
}

#[test]
fn sdk_local_body_preserves_signed_range_selection_zero_and_other_person() -> Result<()> {
    let a = std::sync::Arc::new(two_people());
    snapshot::analysis_payload_key_for_handle(&a);
    for selected in [-1.0, 0.0, 1.0, 2.0] {
        let mut fields = Vec::new();
        for raw in [-100.0, -50.0, 0.0, 50.0, 100.0, 0.0] {
            let p = AdjustParams {
                shoulder_width: raw,
                active_face: selected,
                ..Default::default()
            };
            let build = masks::build_dense_warp_for_params(&a, &p)?;
            let report = masks::body_support_for_params(&a, &p)?;
            assert_eq!(report.feature("shoulderWidth").unwrap().raw_value, raw);
            let direct = pm_ai::warp::build_dense_warp_with_report(
                &a,
                &masks::liquify_params_from_adjust(&p),
                (selected >= 0.0).then_some(selected as usize),
                768,
            )?;
            assert_eq!(build.xy, direct.field.xy);
            assert_eq!(report, direct.body_support);
            if raw == 0.0 || selected == 2.0 {
                assert!(build.is_identity());
            } else {
                assert!(report.feature("shoulderWidth").unwrap().applied);
                assert!(!build.is_identity());
                if selected >= 0.0 {
                    let other_x = if selected == 0.0 { 192.0 } else { 64.0 };
                    for y in [60.0, 70.0, 85.0, 110.0] {
                        for dx in [-24.0, 0.0, 24.0] {
                            let (x, y) = build.sample_at_source(other_x + dx, y);
                            assert!(
                                x.abs() < 0.001 && y.abs() < 0.001,
                                "other person moved: selected={selected},raw={raw},delta={x},{y}"
                            );
                        }
                    }
                }
            }
            fields.push(build.xy);
        }
        assert_eq!(fields[2], fields[5]);
        if selected != 2.0 {
            assert_ne!(fields[0], fields[1], "negative half/full must differ");
            assert_ne!(fields[3], fields[4], "positive half/full must differ");
        }
    }
    Ok(())
}

#[test]
fn unilateral_eye_route_keeps_other_side_and_existing_master_clamp() -> Result<()> {
    let mut a = two_people();
    a.context.faces.truncate(1);
    a.context.poses.clear();
    a.local_tone_bank = None;
    a.source_width = 96;
    a.source_height = 100;
    let face = &mut a.context.faces[0];
    face.bbox = [28.0, 20.0, 68.0, 78.0];
    face.kps = [
        [38.0, 42.0],
        [58.0, 42.0],
        [48.0, 52.0],
        [40.0, 62.0],
        [56.0, 62.0],
    ];
    face.landmarks = vec![[48.0, 52.0]; 106];
    for point in &mut face.landmarks[33..=42] {
        *point = [38.0, 42.0];
    }
    for point in &mut face.landmarks[43..=51] {
        *point = [38.0, 36.0];
    }
    for point in &mut face.landmarks[52..=71] {
        *point = [48.0, 62.0];
    }
    for point in &mut face.landmarks[87..=96] {
        *point = [58.0, 42.0];
    }
    for point in &mut face.landmarks[97..=105] {
        *point = [58.0, 36.0];
    }
    for (i, point) in [
        (0, [48.0, 77.0]),
        (1, [28.0, 42.0]),
        (17, [68.0, 42.0]),
        (35, [34.0, 42.0]),
        (39, [42.0, 42.0]),
        (89, [54.0, 42.0]),
        (93, [62.0, 42.0]),
        (72, [48.0, 42.0]),
        (77, [43.0, 56.0]),
        (83, [53.0, 56.0]),
        (52, [40.0, 62.0]),
        (61, [56.0, 62.0]),
    ] {
        face.landmarks[i] = point;
    }
    let a = std::sync::Arc::new(a);
    snapshot::analysis_payload_key_for_handle(&a);
    for left in [false, true] {
        let mut fields = Vec::new();
        for raw in [-100.0, -50.0, 0.0, 50.0, 100.0, 0.0] {
            let mut p = AdjustParams::default();
            if left {
                p.eye_size_left = raw;
            } else {
                p.eye_size_right = raw;
            }
            let field = masks::build_dense_warp_for_params(&a, &p)?;
            let (target, other) = if left { (41.0, 61.0) } else { (61.0, 41.0) };
            let delta = field.sample_at_source(target, 42.0).0;
            let untouched = field.sample_at_source(other, 42.0);
            assert_eq!(untouched, (0.0, 0.0), "left={left}, raw={raw}");
            if raw == 0.0 {
                assert!(field.is_identity());
            } else {
                assert!(delta.abs() > 0.01);
            }
            fields.push(field.xy);
        }
        assert_ne!(fields[0], fields[1]);
        assert_ne!(fields[3], fields[4]);
        assert_eq!(fields[2], fields[5]);
    }
    let half = AdjustParams {
        eye_size: 50.0,
        eye_size_left: 50.0,
        ..Default::default()
    };
    let full = AdjustParams {
        eye_size: 50.0,
        eye_size_left: 100.0,
        ..Default::default()
    };
    assert_eq!(
        masks::build_dense_warp_for_params(&a, &half)?.xy,
        masks::build_dense_warp_for_params(&a, &full)?.xy,
        "existing master+side saturation is an unchanged composition policy"
    );
    Ok(())
}
