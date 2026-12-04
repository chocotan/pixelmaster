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
            skin_tone: [0.55, 0.50, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    #[test]
    fn geometry_table_encodes_mls_and_pixcake_ops_and_rotates_with_face() {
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
        // Mode B PixCake EyeRefine/Local_Warp ops (contour + inner organs).
        assert_eq!(tables[0][0][0], PIXCAKE_MODE_SENTINEL);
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
    fn each_control_behaves_anatomically_and_stays_bounded() {
        let face = synthetic_face(106);
        let nose = LiquifyParams {
            nose_size: -80.0,
            ..LiquifyParams::default()
        };
        let table = build_geometry_table(&face, &nose, 1000, 1000);
        assert_eq!(table[0][1] as usize, 3);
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
    fn body_slim_builds_finite_waist_and_hip_push_ops_from_pose() {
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
        assert_eq!(build_body_geometry_table(&pose, 0.0, 1000, 1000)[0][0], 0.0);
        let active = build_body_geometry_table(&pose, 75.0, 1000, 1000);
        assert_eq!(active[0][0], PIXCAKE_MODE_SENTINEL);
        assert_eq!(active[0][1] as usize, 6);
        assert!(active.iter().flatten().all(|v| v.is_finite()));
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
        assert!(tables.iter().all(|t| t[0][0] == PIXCAKE_MODE_SENTINEL));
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
        let waist_only = LiquifyParams { slim_waist: 80.0, ..LiquifyParams::default() };
        assert!(!build_body_geometry_tables(&pose, &waist_only, 1000, 1000).is_empty());
        let waist_protected = LiquifyParams { slim_waist: 80.0, pregnant_protect: 100.0, ..LiquifyParams::default() };
        assert!(build_body_geometry_tables(&pose, &waist_protected, 1000, 1000).is_empty(), "pregnant_protect suppresses slim_waist");

        let all_body = LiquifyParams {
            body_slim: 40.0, body_slim_inc: 50.0, little_head: 35.0, neck_len: 30.0,
            slim_neck: 40.0, swan_neck: 45.0, right_shoulder: 50.0, slim_arm: 40.0,
            slim_waist: 50.0, hips: 35.0, thigh: 40.0, calf: 40.0,
            ..LiquifyParams::default()
        };
        let b_tables = build_body_geometry_tables(&pose, &all_body, 1000, 1000);
        assert!(!b_tables.is_empty());
        assert!(b_tables.iter().flatten().flatten().all(|v| v.is_finite()));
    }
