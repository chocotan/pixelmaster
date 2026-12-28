use super::*;
use super::face::*;

    fn synthetic_face(point_count: usize) -> Face {
        let mut landmarks = vec![[500.0, 560.0]; point_count];
        if point_count == 106 {
            for pt in &mut landmarks[33..=42] {
                *pt = [435.0, 470.0];
            }
            for pt in &mut landmarks[43..=51] {
                *pt = [435.0, 428.0];
            }
            for pt in &mut landmarks[52..=71] {
                *pt = [500.0, 645.0];
            }
            for pt in &mut landmarks[72..=86] {
                *pt = [500.0, 565.0];
            }
            for pt in &mut landmarks[87..=96] {
                *pt = [565.0, 470.0];
            }
            for pt in &mut landmarks[97..=105] {
                *pt = [565.0, 428.0];
            }
            landmarks[1] = [360.0, 460.0];
            landmarks[9] = [360.0, 490.0];
            landmarks[10] = [361.0, 510.0];
            landmarks[11] = [363.0, 525.0];
            landmarks[12] = [365.0, 540.0];
            landmarks[13] = [370.0, 560.0];
            landmarks[14] = [376.0, 585.0];
            landmarks[15] = [382.0, 610.0];
            landmarks[16] = [392.0, 635.0];
            landmarks[2] = [405.0, 660.0];
            landmarks[3] = [418.0, 682.0];
            landmarks[4] = [431.0, 700.0];
            landmarks[5] = [445.0, 715.0];
            landmarks[6] = [462.0, 730.0];
            landmarks[7] = [474.0, 740.0];
            landmarks[8] = [485.0, 748.0];
            landmarks[0] = [500.0, 752.0];
            landmarks[24] = [515.0, 748.0];
            landmarks[23] = [526.0, 740.0];
            landmarks[22] = [538.0, 730.0];
            landmarks[21] = [555.0, 715.0];
            landmarks[20] = [569.0, 700.0];
            landmarks[19] = [595.0, 660.0];
            landmarks[18] = [601.0, 648.0];
            landmarks[32] = [608.0, 635.0];
            landmarks[31] = [618.0, 610.0];
            landmarks[30] = [624.0, 585.0];
            landmarks[29] = [630.0, 560.0];
            landmarks[28] = [635.0, 540.0];
            landmarks[27] = [637.0, 525.0];
            landmarks[26] = [639.0, 510.0];
            landmarks[25] = [640.0, 490.0];
            landmarks[17] = [640.0, 460.0];

            // Left eye & brow
            landmarks[35] = [405.0, 470.0];
            landmarks[39] = [465.0, 470.0];
            landmarks[40] = [435.0, 456.0];
            landmarks[33] = [435.0, 482.0];
            landmarks[38] = [435.0, 470.0];
            landmarks[43] = [398.0, 434.0];
            landmarks[44] = [408.0, 430.0];
            landmarks[45] = [435.0, 425.0];
            landmarks[46] = [465.0, 432.0];

            // Right eye & brow
            landmarks[89] = [535.0, 470.0];
            landmarks[93] = [595.0, 470.0];
            landmarks[94] = [565.0, 456.0];
            landmarks[87] = [565.0, 482.0];
            landmarks[88] = [565.0, 470.0];
            landmarks[97] = [535.0, 432.0];
            landmarks[98] = [565.0, 425.0];
            landmarks[99] = [592.0, 430.0];
            landmarks[101] = [602.0, 434.0];

            // Nose
            landmarks[72] = [500.0, 465.0];
            landmarks[73] = [500.0, 505.0];
            landmarks[74] = [500.0, 540.0];
            landmarks[86] = [500.0, 565.0];
            landmarks[77] = [465.0, 580.0];
            landmarks[78] = [480.0, 588.0];
            landmarks[80] = [500.0, 594.0];
            landmarks[84] = [520.0, 588.0];
            landmarks[83] = [535.0, 580.0];

            // Mouth
            landmarks[52] = [455.0, 645.0];
            landmarks[61] = [545.0, 645.0];
            landmarks[63] = [490.0, 632.0];
            landmarks[71] = [500.0, 634.0];
            landmarks[67] = [510.0, 632.0];
            landmarks[66] = [485.0, 645.0];
            landmarks[62] = [515.0, 645.0];
            landmarks[53] = [500.0, 668.0];
        }
        Face {
            bbox: [360.0, 380.0, 640.0, 760.0],
            score: 0.99,
            kps: [
                [435.0, 470.0],
                [565.0, 470.0],
                [500.0, 565.0],
                [455.0, 645.0],
                [545.0, 645.0],
            ],
            landmarks,
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.55, 0.50, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    #[test]
    fn geometry_table_encodes_mls_and_native_ops_and_rotates_with_face() {
        let face = synthetic_face(106);
        let all_active = LiquifyParams {
            face_slim: 60.0,
            face_small: 30.0,
            v_face: 50.0,
            chin_len: 40.0,
            chin_sharp: 35.0,
            eye_size: 50.0,
            eye_dist: -25.0,
            nose_size: -45.0,
            mouth_size: 30.0,
            mouth_width: -20.0,
            body_slim: 0.0,
            ..LiquifyParams::default()
        };
        let tables = build_geometry_tables(&face, &all_active, 1000, 1200);
        assert!(!tables.is_empty());
        // Mode B Native EyeRefine/Local_Warp ops (contour + inner organs).
        assert_eq!(tables[0][0][0], NATIVE_MODE_SENTINEL);
        let op_count: usize = tables.iter().map(|t| t[0][1] as usize).sum();
        assert!(op_count >= 16);
        assert!((tables[0][0][2] - 1.0).abs() < 1e-4 && tables[0][0][3].abs() < 1e-4);

        let mut rotated = face.clone();
        let angle = 0.55f32;
        let (s, c) = angle.sin_cos();
        for pt in &mut rotated.landmarks {
            let dx = pt[0] - 500.0;
            let dy = pt[1] - 500.0;
            *pt = [500.0 + dx * c - dy * s, 500.0 + dx * s + dy * c];
        }
        let rot_tables = build_geometry_tables(&rotated, &all_active, 1000, 1200);
        assert_eq!(rot_tables.len(), tables.len());
        let rot_op_count: usize = rot_tables.iter().map(|t| t[0][1] as usize).sum();
        assert_eq!(rot_op_count, op_count);
        assert!((rot_tables[0][0][2] - c).abs() < 1e-3 && (rot_tables[0][0][3] - s).abs() < 1e-3);
        assert!(rot_tables.iter().flatten().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn inactive_or_invalid_faces_emit_identity_table() {
        let zero = LiquifyParams::default();
        assert_eq!(
            build_geometry_table(&synthetic_face(106), &zero, 1000, 1000)[0][0],
            0.0
        );
        let active = LiquifyParams {
            face_slim: 50.0,
            ..LiquifyParams::default()
        };
        assert_eq!(
            build_geometry_table(&synthetic_face(99), &active, 1000, 1000)[0][0],
            0.0
        );
        let mut nan_face = synthetic_face(106);
        nan_face.landmarks[38][0] = f32::NAN;
        assert_eq!(
            build_geometry_table(&nan_face, &active, 1000, 1000)[0][0],
            0.0
        );
    }

    #[test]
    fn face_slim_moves_jaw_and_pins_mouth_eyes_nose() {
        let face = synthetic_face(106);
        let params = LiquifyParams {
            face_slim: 80.0,
            ..LiquifyParams::default()
        };
        let anchors = build_anchors(&face, &params);
        let find_shift = |pt: [f32; 2]| -> [f32; 2] {
            anchors
                .iter()
                .find(|(o, _)| (o[0] - pt[0]).abs() < 1e-3 && (o[1] - pt[1]).abs() < 1e-3)
                .map(|(o, t)| [t[0] - o[0], t[1] - o[1]])
                .unwrap_or([0.0, 0.0])
        };

        let left_jaw = find_shift(face.landmarks[15]);
        let right_jaw = find_shift(face.landmarks[31]);
        assert!(left_jaw[0] > 5.0, "left masseter moves inward: {left_jaw:?}");
        assert!(right_jaw[0] < -5.0, "right masseter moves inward: {right_jaw:?}");
        assert!(left_jaw[1] < 0.0, "masseter lifts mildly upward");

        // Internal features must remain completely protected against jaw dragging.
        for &idx in &[38usize, 88, 52, 61, 77, 83, 86] {
            let shift = find_shift(face.landmarks[idx]);
            assert!(
                shift[0].hypot(shift[1]) < 0.5,
                "protected landmark {idx} moved unexpectedly under face_slim: {shift:?}"
            );
        }

        // Contour profile along jaw peaks on the jaw angle & lower mandible (16/2/3/4),
        // tapering smoothly toward the upper cheekbone (12) and chin tip (7).
        let cheek_chain = [10usize, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7];
        let shifts: Vec<f32> = cheek_chain
            .iter()
            .map(|&idx| find_shift(face.landmarks[idx])[0])
            .collect();
        assert!(shifts.iter().all(|&dx| dx >= 0.0));
        let lower_jaw_peak = shifts[5].max(shifts[6]).max(shifts[7]);
        assert!(lower_jaw_peak > shifts[1] && lower_jaw_peak > shifts[11]);
        assert!(shifts[8] > 5.0, "lower jaw lm[4] slims noticeably inward: {}", shifts[8]);
    }

    #[test]
    fn tight_temple_allows_brow_tail_retraction_but_blocks_extension() {
        let mut face = synthetic_face(106);
        let tail = face.landmarks[101];
        // 8 px of clearance is below 15% of the 67 px brow length.
        face.landmarks[17][0] = tail[0] + 8.0;
        let shift = |brow_tail_right| {
            let params = LiquifyParams { brow_tail_right, ..Default::default() };
            build_anchors(&face, &params)
                .into_iter()
                .find(|(origin, _)| *origin == tail)
                .map_or([0.0; 2], |(_, target)| sub(target, tail))
        };

        let inward = shift(-100.0);
        assert!(inward[0] < -1.0 && len(inward) <= 0.55 * 8.0, "{inward:?}");
        assert_eq!(shift(100.0), [0.0; 2]);
    }

    #[test]
    fn each_control_behaves_anatomically_and_stays_bounded() {
        let face = synthetic_face(106);
        let nose = LiquifyParams {
            nose_size: -80.0,
            ..LiquifyParams::default()
        };
        let table = build_geometry_table(&face, &nose, 1000, 1000);
        assert_eq!(table[0][1] as usize, 4);
        let anchors = build_anchors(&face, &nose);
        let find_shift = |pt: [f32; 2]| -> [f32; 2] {
            anchors
                .iter()
                .find(|(o, _)| (o[0] - pt[0]).abs() < 1e-3 && (o[1] - pt[1]).abs() < 1e-3)
                .map(|(o, t)| [t[0] - o[0], t[1] - o[1]])
                .unwrap_or([0.0, 0.0])
        };
        let l_alar = find_shift(face.landmarks[77]);
        let r_alar = find_shift(face.landmarks[83]);
        assert!(l_alar[0] > 1.0 && r_alar[0] < -1.0, "nose alars contract inward");
        let lip = find_shift(face.landmarks[63]);
        assert!(lip[0].hypot(lip[1]) < 0.5, "upper lip stays protected during nose shrink");
    }

    #[test]
    fn body_slim_requires_new_materials_even_with_reliable_pose() {
        let mut keypoints = [[0.0f32; 3]; 17];
        keypoints[0] = [500.0, 200.0, 0.95];
        keypoints[5] = [420.0, 320.0, 0.95];
        keypoints[6] = [580.0, 320.0, 0.95];
        keypoints[11] = [440.0, 540.0, 0.95];
        keypoints[12] = [560.0, 540.0, 0.95];
        keypoints[13] = [445.0, 760.0, 0.90];
        keypoints[14] = [555.0, 760.0, 0.90];
        let pose = crate::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [360.0, 150.0, 640.0, 920.0],
            score: 0.95,
            keypoints,
            face_index: Some(0),
            reliability: 1.0,
        };
        let mut analysis = synthetic_photo_analysis(synthetic_face(106));
        analysis.context.poses = vec![pose];
        for raw in [0.0, 75.0] {
            let p = LiquifyParams { body_slim: raw, ..Default::default() };
            let build = build_dense_warp_with_report(&analysis, &p, None, 256).unwrap();
            assert!(build.field.is_identity());
            assert_eq!(build.body_support.features[0].raw_value, raw);
            assert!(!build.body_support.features[0].applied);
        }
    }

    #[test]
    fn full_body_and_increment_keep_raw_values_without_old_pose_fallback() {
        let mut keypoints = [[0.0f32; 3]; 17];
        keypoints[0] = [500.0, 160.0, 0.95];
        keypoints[5] = [420.0, 280.0, 0.95];
        keypoints[6] = [580.0, 280.0, 0.95];
        keypoints[7] = [370.0, 410.0, 0.92];
        keypoints[8] = [630.0, 410.0, 0.92];
        keypoints[11] = [440.0, 520.0, 0.95];
        keypoints[12] = [560.0, 520.0, 0.95];
        keypoints[13] = [445.0, 720.0, 0.90];
        keypoints[14] = [555.0, 720.0, 0.90];
        keypoints[15] = [448.0, 920.0, 0.88];
        keypoints[16] = [552.0, 920.0, 0.88];
        let pose = crate::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [340.0, 100.0, 660.0, 960.0],
            score: 0.95,
            keypoints,
            face_index: Some(0),
            reliability: 1.0,
        };
        let mut analysis = synthetic_photo_analysis(synthetic_face(106));
        analysis.context.poses = vec![pose];
        for (base, inc) in [(80.0,0.0), (0.0,100.0), (80.0,100.0)] {
            let p = LiquifyParams { body_slim: base, body_slim_inc: inc, ..Default::default() };
            let build = build_dense_warp_with_report(&analysis, &p, None, 256).unwrap();
            assert!(build.field.is_identity());
            let support = &build.body_support.features;
            assert_eq!((support[0].raw_value,support[1].raw_value), (base,inc));
            assert!(!support[0].applied && !support[1].applied);
            assert!(support[1].reason.contains("base approximately 100"));
        }
    }

    #[test]
    fn nose_root_narrows_radix_without_eye_protection_suppression() {
        let face = synthetic_face(106);
        let p = LiquifyParams {
            nose_root: 100.0,
            ..LiquifyParams::default()
        };
        let tables = build_geometry_tables(&face, &p, 1000, 1200);
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0][0][1] as usize, 2);
        let min_ext = 1000.0f32;
        for op_idx in 0..2 {
            let row_a = tables[0][NATIVE_HEADER_ROWS + op_idx * 2];
            let row_b = tables[0][NATIVE_HEADER_ROWS + op_idx * 2 + 1];
            let protect_bits = row_a[3].round() as u32;
            assert_eq!(
                protect_bits & PROTECT_EYES,
                0,
                "nose_root op must not carry PROTECT_EYES which zeros radix lm[72]"
            );
            let shift_px = row_b[2].hypot(row_b[3]) * min_ext;
            assert!(
                shift_px > 4.0,
                "nose_root must emit visible inward shift (> 4px), got {shift_px}"
            );
        }
    }

    #[test]
    fn neck_controls_require_measured_material_and_keep_requested_values() {
        let mut keypoints = [[0.0f32; 3]; 17];
        keypoints[0] = [500.0, 180.0, 0.95];
        keypoints[5] = [410.0, 320.0, 0.95];
        keypoints[6] = [590.0, 320.0, 0.95];
        keypoints[11] = [435.0, 560.0, 0.95];
        keypoints[12] = [565.0, 560.0, 0.95];
        let pose = crate::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [350.0, 110.0, 650.0, 880.0],
            score: 0.95,
            keypoints,
            face_index: Some(0),
            reliability: 1.0,
        };
        let mut analysis = synthetic_photo_analysis(synthetic_face(106));
        analysis.context.poses = vec![pose];
        for p in [LiquifyParams { slim_neck: 100.0, ..Default::default() },
            LiquifyParams { neck_len: 100.0, ..Default::default() }] {
            let build = build_dense_warp_with_report(&analysis, &p, None, 256).unwrap();
            assert!(build.field.xy.iter().all(|v| v.is_finite()));
            let controls = body_shaping_controls::build_local_controls(&analysis, &p, None);
            for support in controls.support.iter().filter(|s| s.requested_value != 0.0) {
                let rendered = build.body_support.features.iter().find(|s| s.feature_key == support.feature_key.as_str()).unwrap();
                assert_eq!(rendered.raw_value, support.requested_value);
                assert_eq!(rendered.applied, support.applicable);
            }
        }
    }

    #[test]
    fn extended_facial_and_body_geometry_controls_behave_anatomically() {
        let face = synthetic_face(106);

        // 1. Extended contour: quangu (cheekbone), hegu (jaw), temple (fill outward), sym_liquify
        let mut asym = face.clone();
        asym.landmarks[15][0] -= 20.0; // widen left jaw asymmetrically
        let sym_p = LiquifyParams { sym_liquify: 100.0, ..LiquifyParams::default() };
        let sym_anchors = build_anchors(&asym, &sym_p);
        let l_shift = sym_anchors.iter().find(|(o, _)| (o[0] - asym.landmarks[15][0]).abs() < 1e-3 && (o[1] - asym.landmarks[15][1]).abs() < 1e-3).unwrap();
        assert!(l_shift.1[0] > l_shift.0[0] + 5.0, "sym_liquify pulls wider left jaw inward toward midpoint");

        let temple_p = LiquifyParams { temple: 80.0, ..LiquifyParams::default() };
        let t_anchors = build_anchors(&face, &temple_p);
        let lt = t_anchors.iter().find(|(o, _)| (o[0] - face.landmarks[1][0]).abs() < 1e-3 && (o[1] - face.landmarks[1][1]).abs() < 1e-3).unwrap();
        assert!(lt.1[0] < lt.0[0] - 2.0, "positive temple fills sunken left temple outward");

        // 2. Extended organs + multi-block chunking (> 28 ops)
        let full_organs = LiquifyParams {
            face_small: 25.0,
            eye_size: 30.0, eye_dist: 15.0, eye_width: 40.0, eye_height: 40.0,
            eye_tilt: 35.0, eye_corner_in: 50.0, eye_corner_out: 50.0, eye_lid_down: 50.0,
            nose_size: -30.0, nose_len: -20.0, nose_tip: -40.0, nose_wing: -40.0, nose_bridge: -40.0, nose_root: 50.0,
            mouth_size: 20.0, mouth_width: 20.0, mouth_pos: 30.0, upper_lip: 40.0, lower_lip: 40.0, smile: 70.0,
            brow_height: 30.0, brow_thick: 25.0, brow_len: 30.0, brow_tilt: 25.0, brow_tail: 40.0,
            hairline: 50.0, hair_crown: 60.0,
            ..LiquifyParams::default()
        };
        let tables = build_geometry_tables(&face, &full_organs, 1000, 1200);
        assert!(tables.len() >= 2, "many simultaneous organ ops split cleanly into multiple 28-op blocks");
        assert!(tables.iter().all(|t| t[0][0] == NATIVE_MODE_SENTINEL));
        assert!(tables.iter().flatten().flatten().all(|v| v.is_finite()));

        // Smile lifts mouth corners upward (-y)
        let smile_p = LiquifyParams { smile: 100.0, ..LiquifyParams::default() };
        let s_anchors = build_anchors(&face, &smile_p);
        let l_corner = s_anchors.iter().find(|(o, _)| (o[0] - face.landmarks[52][0]).abs() < 1e-3 && (o[1] - face.landmarks[52][1]).abs() < 1e-3).unwrap();
        assert!(l_corner.1[1] < l_corner.0[1] - 1.5, "smile lifts left mouth corner upward");

        // 3. Full body controls + pregnant_protect disables waist ops
        let mut keypoints = [[0.0f32; 3]; 17];
        keypoints[0] = [500.0, 160.0, 0.95];
        keypoints[5] = [420.0, 280.0, 0.95];
        keypoints[6] = [580.0, 280.0, 0.95];
        keypoints[7] = [380.0, 410.0, 0.92];
        keypoints[8] = [620.0, 410.0, 0.92];
        keypoints[11] = [440.0, 500.0, 0.95];
        keypoints[12] = [560.0, 500.0, 0.95];
        keypoints[13] = [445.0, 720.0, 0.90];
        keypoints[14] = [555.0, 720.0, 0.90];
        keypoints[15] = [448.0, 920.0, 0.88];
        keypoints[16] = [552.0, 920.0, 0.88];
        let pose = crate::pose::PoseInstance {
            person_id: 0, instance_id: None, bbox: [350.0, 100.0, 650.0, 960.0],
            score: 0.95, keypoints, face_index: Some(0), reliability: 1.0,
        };
        let mut analysis = synthetic_photo_analysis(face);
        analysis.context.poses = vec![pose];
        let waist_only = LiquifyParams { slim_waist: 80.0, ..LiquifyParams::default() };
        let no_mask = build_dense_warp_with_report(&analysis, &waist_only, None, 256).unwrap();
        assert!(!no_mask.body_support.features.iter().find(|s| s.feature_key == "slimWaist").unwrap().applied);
        let waist_protected = LiquifyParams { slim_waist: 80.0, pregnant_protect: 100.0, ..LiquifyParams::default() };
        let protected = build_dense_warp_with_report(&analysis, &waist_protected, None, 256).unwrap();
        assert!(protected.body_support.features.iter().find(|s| s.feature_key == "slimWaist").unwrap().reason.contains("pregnant"));

        let all_body = LiquifyParams {
            body_slim: 40.0, body_slim_inc: 50.0, little_head: 35.0, neck_len: 30.0,
            slim_neck: 40.0, swan_neck: 45.0, right_shoulder: 50.0, slim_arm: 40.0,
            slim_waist: 50.0, hips: 35.0, thigh: 40.0, calf: 40.0,
            ..LiquifyParams::default()
        };
        let build = build_dense_warp_with_report(&analysis, &all_body, None, 256).unwrap();
        assert!(build.field.xy.iter().all(|v| v.is_finite()));
        assert_eq!(build.body_support.features[0].raw_value, 40.0);
        assert!(!build.body_support.features[0].applied);
    }

    #[test]
    fn dense_field_uv_mesh_cranial_symmetry_and_rigid_organ_rotations_are_finite_and_safe() {
        let face = synthetic_face(106);
        let make_analysis = |f: Face| crate::analyzer::PhotoAnalysis {
            context: crate::AIContext {
                faces: vec![f],
                poses: vec![],
                ..Default::default()
            },
            source_width: 1000,
            source_height: 1000,
            proxy_width: 256,
            proxy_height: 256,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: None,
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: vec![],
            slot_faces: [0, -1, -1, -1],
            person_previews: [None, None, None, None],
            face_smooth_flows: vec![],
            body_shaping_materials: Vec::new(),
        };
        let analysis = make_analysis(face.clone());

        // 1. Canonical UV-atlas fields (v_face, short_face, shouxiaba, philtrum, mid_face, lower_face, mouth_m)
        for p in [
            LiquifyParams { v_face: 100.0, ..LiquifyParams::default() },
            LiquifyParams { short_face: 100.0, ..LiquifyParams::default() },
            LiquifyParams { shouxiaba: 100.0, ..LiquifyParams::default() },
            LiquifyParams { philtrum: 100.0, mid_face: 50.0, lower_face: -50.0, ..LiquifyParams::default() },
            LiquifyParams { mouth_m: 100.0, ..LiquifyParams::default() },
            LiquifyParams { hairline: 100.0, hair_crown: 100.0, ..LiquifyParams::default() },
            LiquifyParams { face_small: 100.0, ..LiquifyParams::default() },
        ] {
            let field = build_dense_warp_field_with_max_edge(&analysis, &p, None, 256).unwrap();
            assert!(!field.is_identity(), "expected active dense field for {p:?}");
            assert!(field.xy.iter().all(|v| v.is_finite()));
            let max_disp = field
                .xy
                .chunks_exact(2)
                .map(|c| c[0].hypot(c[1]))
                .fold(0.0f32, f32::max);
            assert!(max_disp > 0.5 && max_disp < 90.0, "max_disp={max_disp} out of range for {p:?}");
        }

        // 2. Rigid rotation ops (eye_tilt, mouth_tilt, brow_tilt) & aniso scale (brow_thick, eye_height)
        for p in [
            LiquifyParams { eye_tilt: 100.0, ..LiquifyParams::default() },
            LiquifyParams { mouth_tilt: 100.0, ..LiquifyParams::default() },
            LiquifyParams { brow_tilt: 100.0, ..LiquifyParams::default() },
            LiquifyParams { brow_thick: 100.0, ..LiquifyParams::default() },
            LiquifyParams { eye_height: 100.0, ..LiquifyParams::default() },
        ] {
            let field = build_dense_warp_field_with_max_edge(&analysis, &p, None, 256).unwrap();
            assert!(!field.is_identity());
            assert!(field.xy.iter().all(|v| v.is_finite()));
            let max_disp = field
                .xy
                .chunks_exact(2)
                .map(|c| c[0].hypot(c[1]))
                .fold(0.0f32, f32::max);
            assert!(max_disp > 0.5 && max_disp < 40.0, "max_disp={max_disp} for {p:?}");
        }

        // 3. nose_root must vanish strictly before inner eye corners lm[39] and lm[89]
        let nr = LiquifyParams { nose_root: 100.0, ..LiquifyParams::default() };
        let nr_field = build_dense_warp_field_with_max_edge(&analysis, &nr, None, 256).unwrap();
        let sample_px = |f: &DenseWarpField, sx: f32, sy: f32| -> f32 {
            let (dx, dy) = f.sample_at_source(sx, sy);
            dx.hypot(dy)
        };
        let ic_l = sample_px(&nr_field, face.landmarks[39][0], face.landmarks[39][1]);
        let ic_r = sample_px(&nr_field, face.landmarks[89][0], face.landmarks[89][1]);
        assert!(ic_l < 0.25 && ic_r < 0.25, "nose_root leaked onto inner eye corners: L={ic_l}, R={ic_r}");

        // 4. TpsSymmetryField harmonizes asymmetric frontal eyes AND suppresses strongly on 3/4 profile
        let mut asym_face = face.clone();
        asym_face.landmarks[35][1] -= 10.0;
        asym_face.landmarks[38][1] -= 10.0;
        asym_face.landmarks[39][1] -= 10.0;
        asym_face.landmarks[40][1] -= 10.0;
        asym_face.landmarks[33][1] -= 10.0;
        let asym_analysis = make_analysis(asym_face.clone());
        let sym_p = LiquifyParams { sym_liquify: 100.0, ..LiquifyParams::default() };
        let sym_field = build_dense_warp_field_with_max_edge(&asym_analysis, &sym_p, None, 256).unwrap();
        let le_disp = sample_px(&sym_field, asym_face.landmarks[38][0], asym_face.landmarks[38][1]);
        assert!(le_disp > 1.0, "TpsSymmetryField must act on asymmetric frontal eyes, got {le_disp}");

        // 5. Widened bidirectional negative range must produce active smooth displacements
        for p in [
            LiquifyParams { eye_corner_in: -100.0, ..LiquifyParams::default() },
            LiquifyParams { eye_corner_out: -100.0, ..LiquifyParams::default() },
            LiquifyParams { eye_lid_down: -100.0, ..LiquifyParams::default() },
            LiquifyParams { mouth_m: -100.0, ..LiquifyParams::default() },
        ] {
            let field = build_dense_warp_field_with_max_edge(&analysis, &p, None, 256).unwrap();
            assert!(!field.is_identity(), "negative range must emit displacement for {p:?}");
            assert!(field.xy.iter().all(|v| v.is_finite()));
        }
    }

    fn synthetic_photo_analysis(face: Face) -> crate::analyzer::PhotoAnalysis {
        crate::analyzer::PhotoAnalysis {
            context: crate::AIContext {
                faces: vec![face],
                poses: Vec::new(),
                ..crate::AIContext::default()
            },
            source_width: 1000,
            source_height: 1200,
            proxy_width: 0,
            proxy_height: 0,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: None,
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: [None, None, None, None],
            face_smooth_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        }
    }

    fn attach_oval_skin_bank(analysis: &mut crate::analyzer::PhotoAnalysis) {
        const BANK_STRIDE: usize = 68;
        const SEM_WHOLE_PERSON: usize = 0;
        const SEM_FACE_SKIN: usize = 3;
        const SEM_EYES: usize = 7;
        const SEM_BACKGROUND: usize = 11;

        let pw = 250u32;
        let ph = 300u32;
        analysis.proxy_width = pw;
        analysis.proxy_height = ph;
        let mut bank = vec![0u8; (pw * ph) as usize * BANK_STRIDE];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let sx = x as f32 * 4.0;
                let sy = y as f32 * 4.0;
                let base = (y * pw as usize + x) * BANK_STRIDE;
                let in_face =
                    ((sx - 500.0) / 140.0).powi(2) + ((sy - 580.0) / 170.0).powi(2) < 1.0;
                if in_face {
                    bank[base + SEM_FACE_SKIN] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                } else {
                    bank[base + SEM_BACKGROUND] = 255;
                }
                if (sx - 435.0).hypot(sy - 470.0) < 25.0 {
                    bank[base + SEM_EYES] = 255;
                }
            }
        }
        analysis.local_tone_bank = Some(bank);
    }

    #[test]
    fn grid_2005_face_lift_handles_face_slim_with_left_right_split_when_neural_flow_absent() {
        let mut face = synthetic_face(106);
        let frame = FaceFrame::from_face(&face).expect("face frame must build");
        face.landmarks_194 = uv_mesh::resolve_194_points(&face, Some(&frame)).map(|arr| arr.to_vec());

        let both_p = LiquifyParams { face_slim: 100.0, ..LiquifyParams::default() };
        let uv_both = uv_mesh::UvMeshField::build(
            &face,
            &frame,
            &both_p,
            None,
            &[],
            1000.0,
            1200.0,
            250,
            300,
        )
        .expect("Grid_2005 must handle face_slim");
        assert!(uv_both.has_face_lift, "AtlasSlot::FaceLift should mark has_face_lift");

        let analysis = synthetic_photo_analysis(face);
        let field_both = build_dense_warp_field_with_max_edge(&analysis, &both_p, None, 256).unwrap();
        assert!(!field_both.is_identity());
        assert!(field_both.xy.iter().all(|v| v.is_finite()));
        let (ldx_both, _) = field_both.sample_at_source(395.0, 620.0);
        let (rdx_both, _) = field_both.sample_at_source(605.0, 620.0);
        assert!(ldx_both < -0.5, "symmetric face_slim left cheek must pull inward, got {ldx_both}");
        assert!(rdx_both > 0.5, "symmetric face_slim right cheek must pull inward, got {rdx_both}");

        let left_p = LiquifyParams { face_slim_left: 100.0, ..LiquifyParams::default() };
        let field_left = build_dense_warp_field_with_max_edge(&analysis, &left_p, None, 256).unwrap();
        let (ldx_l, _) = field_left.sample_at_source(395.0, 620.0);
        let (rdx_l, _) = field_left.sample_at_source(605.0, 620.0);
        assert!(ldx_l < -0.5, "face_slim_left must deform left cheek inward, got {ldx_l}");
        assert!(rdx_l.abs() < 0.25, "face_slim_left must keep right cheek stable, got {rdx_l}");

        let right_p = LiquifyParams { face_slim_right: 100.0, ..LiquifyParams::default() };
        let field_right = build_dense_warp_field_with_max_edge(&analysis, &right_p, None, 256).unwrap();
        let (ldx_r, _) = field_right.sample_at_source(395.0, 620.0);
        let (rdx_r, _) = field_right.sample_at_source(605.0, 620.0);
        assert!(rdx_r > 0.5, "face_slim_right must deform right cheek inward, got {rdx_r}");
        assert!(ldx_r.abs() < 0.25, "face_slim_right must keep left cheek stable, got {ldx_r}");
    }

    #[test]
    fn small_face_125_delaunay_and_face_warp_3d_use_194_landmarks_and_euler_pose() {
        let mut face = synthetic_face(106);
        let frame = FaceFrame::from_face(&face).expect("face frame");
        let mut pts194 = uv_mesh::resolve_194_points(&face, Some(&frame)).expect("194-pt projection");
        pts194[153][1] -= 8.0;
        face.landmarks_194 = Some(pts194.to_vec());
        face.pose_euler = Some([10.0, -14.0, 4.0]);

        let analysis = synthetic_photo_analysis(face);
        let combined_p = LiquifyParams {
            face_small: 80.0,
            face_width_left: 60.0,
            face_width_right: -40.0,
            face3d_pitch: 50.0,
            face3d_yaw: -45.0,
            face3d_roll: 35.0,
            ..LiquifyParams::default()
        };
        let combined = build_dense_warp_field_with_max_edge(&analysis, &combined_p, None, 256).unwrap();
        assert!(!combined.is_identity());
        assert!(combined.xy.iter().all(|v| v.is_finite()));

        let (bg_tl_dx, bg_tl_dy) = combined.sample_at_source(40.0, 40.0);
        let (bg_bot_dx, bg_bot_dy) = combined.sample_at_source(500.0, 1120.0);
        assert!(bg_tl_dx.hypot(bg_tl_dy) < 0.05, "far corner must stay locked");
        assert!(bg_bot_dx.hypot(bg_bot_dy) < 0.05, "collar/bottom outside face must stay locked");

        let (l_cheek_dx, l_cheek_dy) = combined.sample_at_source(395.0, 580.0);
        assert!(
            l_cheek_dx.hypot(l_cheek_dy) > 0.5,
            "125-vtx Delaunay mesh must move cheek anchor, got ({l_cheek_dx}, {l_cheek_dy})"
        );

        let warp3d_only = LiquifyParams {
            face3d_pitch: 100.0,
            face3d_yaw: 80.0,
            face3d_roll: 60.0,
            ..LiquifyParams::default()
        };
        let field3d = build_dense_warp_field_with_max_edge(&analysis, &warp3d_only, None, 256).unwrap();
        assert!(!field3d.is_identity());
        assert!(field3d.xy.iter().all(|v| v.is_finite()));
        let (nose_dx, nose_dy) = field3d.sample_at_source(500.0, 565.0);
        let (out_dx, out_dy) = field3d.sample_at_source(40.0, 40.0);
        assert!(nose_dx.hypot(nose_dy) > 0.5, "FaceWarp3D must shift facial plane, got ({nose_dx}, {nose_dy})");
        assert!(out_dx.hypot(out_dy) < 0.05, "FaceWarp3D must stay zero outside face anchors");
    }

    #[test]
    fn smooth_flow_background_gating_suppresses_bg_and_hair_leak() {
        let mut analysis = synthetic_photo_analysis(synthetic_face(106));
        attach_oval_skin_bank(&mut analysis);

        let tpl = [
            [95.7, 119.0],
            [160.3, 119.0],
            [128.0, 157.9],
            [98.7, 185.7],
            [157.3, 185.7],
        ];
        let flow_sz = crate::face_flow::FLOW_SIZE;
        let (m, rot) = crate::face_flow::fit_similarity_2d(&analysis.context.faces[0].kps, &tpl)
            .expect("similarity transform for smooth flow");
        let mut leaky_flow = vec![0.0f32; (flow_sz * flow_sz * 2) as usize];
        for y in 0..flow_sz as usize {
            for x in 0..flow_sz as usize {
                let idx = (y * flow_sz as usize + x) * 2;
                // Deliberately extend strong flow to the very edges of the crop (background)
                // and over inner eyes to prove contour_at * (1 - 0.88 * organ_lock_at) gates them.
                leaky_flow[idx] = if x < (flow_sz as usize / 2) { -6.0 } else { 6.0 };
            }
        }
        analysis.face_smooth_flows = vec![Some(crate::face_flow::FaceFlowField {
            width: flow_sz,
            height: flow_sz,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: leaky_flow,
            subtle_xy: Vec::new(),
        })];

        let p = LiquifyParams { face_fluency: 100.0, ..LiquifyParams::default() };
        let field = build_dense_warp_field_with_max_edge(&analysis, &p, None, 256).unwrap();
        assert!(!field.is_identity());
        assert!(field.xy.iter().all(|v| v.is_finite()));

        let (cheek_dx, cheek_dy) = field.sample_at_source(396.0, 620.0);
        let cheek_mag = cheek_dx.hypot(cheek_dy);
        let (bg_near_dx, bg_near_dy) = field.sample_at_source(300.0, 620.0);
        let (bg_far_dx, bg_far_dy) = field.sample_at_source(240.0, 500.0);
        let (eye_dx, eye_dy) = field.sample_at_source(435.0, 470.0);
        assert!(cheek_mag > 1.5, "cheek contour must remain active under face_fluency, got {cheek_mag}");
        assert!(
            bg_near_dx.hypot(bg_near_dy) < cheek_mag * 0.20,
            "near background outside contour must be damped: bg={} cheek={cheek_mag}",
            bg_near_dx.hypot(bg_near_dy)
        );
        assert!(
            bg_far_dx.hypot(bg_far_dy) < 0.15,
            "outer background must be suppressed to ~0, got {}",
            bg_far_dx.hypot(bg_far_dy)
        );
        assert!(
            eye_dx.hypot(eye_dy) < cheek_mag * 0.25,
            "inner eye organ lock must suppress smooth flow, eye={} cheek={cheek_mag}",
            eye_dx.hypot(eye_dy)
        );
    }
