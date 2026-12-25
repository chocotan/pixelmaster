use super::*;

#[test]
fn catchlight_patterns_are_bounded_and_nonzero_in_iris() {
    for id in 1..=12 {
        let mut max_v = 0.0f32;
        for iy in -10..=10 {
            for ix in -10..=10 {
                let v = eval_catchlight_pattern(id, ix as f32 * 0.09, iy as f32 * 0.09);
                assert!((0.0..=1.0).contains(&v));
                max_v = max_v.max(v);
            }
        }
        assert!(max_v > 0.4, "preset {id} had weak catchlight max={max_v}");
        assert_eq!(eval_catchlight_pattern(id, 0.99, 0.0), 0.0);
    }
}

#[test]
fn apply_frame_overlays_aligns_hair_tint_under_rotation() {
    let mut bank = vec![0u8; 10 * 10 * BANK_STRIDE];
    // Hair channel only present in top-left quadrant (x < 5, y < 5)
    for y in 0..5 {
        for x in 0..5 {
            bank[(y * 10 + x) * BANK_STRIDE + LocalToneSemantic::Hair as usize] = 255;
        }
    }
    let analysis = PhotoAnalysis {
        source_width: 100,
        source_height: 100,
        proxy_width: 10,
        proxy_height: 10,
        context: pm_ai::AIContext::default(),
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        face_mask_rgba: None,
        slot_faces: [-1; 4],
        person_count: 0,
        person_previews: [None, None, None, None],
        retouch_patches: Vec::new(),
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    };
    let mut params = AdjustParams::default();
    params.hair_color_preset = 3.0;
    params.hair_color_amount = 100.0;
    params.crop.quarter_turns = 1; // 90 deg CW: source TL -> output TR

    let mut rgba = vec![140u8; 10 * 10 * 4];
    for px in rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
    apply_frame_overlays(
        &mut rgba,
        10,
        10,
        0,
        0,
        10,
        10,
        10,
        10,
        Some(&analysis),
        &params,
    )
    .unwrap();
    let tl = &rgba[(1 * 10 + 1) * 4..(1 * 10 + 1) * 4 + 3];
    let tr = &rgba[(1 * 10 + 8) * 4..(1 * 10 + 8) * 4 + 3];
    assert_eq!(tl, &[140, 140, 140], "empty TL after 90 CW must remain neutral");
    assert_ne!(tr, &[140, 140, 140], "source TL mapped to TR after 90 CW must be tinted");
}

#[test]
fn apply_frame_overlays_lipstick_bounded_matches_unbounded_and_respects_teeth() {
    let pw = 20usize;
    let ph = 20usize;
    let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
    for y in 12..16 {
        for x in 8..13 {
            bank[(y * pw + x) * BANK_STRIDE + LocalToneSemantic::Lips as usize] = 255;
        }
    }
    for y in 14..=15 {
        for x in 10..=11 {
            bank[(y * pw + x) * BANK_STRIDE + LocalToneSemantic::Teeth as usize] = 255;
        }
    }
    let base_rgba = {
        let mut v = vec![145u8; 40 * 40 * 4];
        for px in v.chunks_exact_mut(4) {
            px[0] = 180;
            px[1] = 150;
            px[2] = 140;
            px[3] = 255;
        }
        v
    };
    let face = pm_ai::Face {
        bbox: [10.0, 5.0, 30.0, 35.0],
        score: 0.99,
        kps: [[0.0; 2]; 5],
        landmarks: Vec::new(),
        landmarks_194: None,
        visibility_142: None,
        pose_euler: None,
        skin_tone: [0.7, 0.58, 0.54],
        regions: Some(pm_ai::FaceRegions {
            eye_l: [16.0, 14.0, 2.0],
            eye_r: [24.0, 14.0, 2.0],
            mouth: [21.0, 27.0, 5.0, 4.0],
        }),
        person_id: None,
        instance_id: None,
    };
    let bounded_analysis = PhotoAnalysis {
        source_width: 40,
        source_height: 40,
        proxy_width: pw as u32,
        proxy_height: ph as u32,
        context: pm_ai::AIContext {
            faces: vec![face],
            ..Default::default()
        },
        local_tone_bank: Some(bank.clone()),
        hat_mask: None,
        fine_masks: Default::default(),
        face_mask_rgba: None,
        slot_faces: [0, -1, -1, -1],
        person_count: 1,
        person_previews: [None, None, None, None],
        retouch_patches: Vec::new(),
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    };
    let mut unbounded_analysis = bounded_analysis.clone();
    unbounded_analysis.context.faces.clear();

    let mut params = AdjustParams::default();
    params.makeup_lip_color = 2.0;
    params.makeup_lip_amount = 85.0;

    let mut bounded_rgba = base_rgba.clone();
    let mut unbounded_rgba = base_rgba;
    apply_frame_overlays(
        &mut bounded_rgba, 40, 40, 0, 0, 40, 40, 40, 40, Some(&bounded_analysis), &params,
    )
    .unwrap();
    apply_frame_overlays(
        &mut unbounded_rgba, 40, 40, 0, 0, 40, 40, 40, 40, Some(&unbounded_analysis), &params,
    )
    .unwrap();
    assert_eq!(bounded_rgba, unbounded_rgba, "bounded mouth scan must match full scan");
    let lip_px = (25 * 40 + 21) * 4;
    assert_ne!(&bounded_rgba[lip_px..lip_px + 3], &[180, 150, 140]);
    let teeth_px = (29 * 40 + 21) * 4;
    assert_eq!(&bounded_rgba[teeth_px..teeth_px + 3], &[180, 150, 140]);
    let bg_px = (2 * 40 + 2) * 4;
    assert_eq!(&bounded_rgba[bg_px..bg_px + 3], &[180, 150, 140]);
}
