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
        face_smooth_flows: Vec::new(),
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
fn depth_lens_blur_protects_focus_subject_and_blurs_background() {
    let w = 64u32;
    let h = 64u32;
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = if ((x / 4) + (y / 4)) % 2 == 0 { 220u8 } else { 40u8 };
            let off = ((y * w + x) * 4) as usize;
            rgba[off..off + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let mut bank = vec![0u8; (w * h) as usize * BANK_STRIDE];
    // Mark central subject square (20..44, 20..44) as foreground person.
    for y in 20..44 {
        for x in 20..44 {
            bank[(y as usize * w as usize + x as usize) * BANK_STRIDE
                + LocalToneSemantic::WholePerson as usize] = 255;
        }
    }
    let analysis = PhotoAnalysis {
        source_width: w,
        source_height: h,
        proxy_width: w,
        proxy_height: h,
        context: pm_ai::AIContext::default(),
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        face_mask_rgba: None,
        slot_faces: [-1; 4],
        person_count: 1,
        person_previews: [None, None, None, None],
        retouch_patches: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    };
    let mut params = AdjustParams::default();
    params.lens_blur_amount = 100.0;
    params.lens_blur_focus = 0.8;
    params.lens_blur_range = 0.15;
    let orig = rgba.clone();
    apply_frame_overlays(&mut rgba, w, h, 0, 0, w, h, w, h, Some(&analysis), &params).unwrap();
    // Corner background (high frequency checkerboard) must be noticeably smoothed.
    let corner_diff: u32 = (0..12)
        .map(|y| {
            (0..12)
                .map(|x| {
                    let off = ((y * w + x) * 4) as usize;
                    rgba[off].abs_diff(orig[off]) as u32
                })
                .sum::<u32>()
        })
        .sum();
    // Central person pixel must stay close to crisp original.
    let center_diff: u32 = (28..36)
        .map(|y| {
            (28..36)
                .map(|x| {
                    let off = ((y * w + x) * 4) as usize;
                    rgba[off].abs_diff(orig[off]) as u32
                })
                .sum::<u32>()
        })
        .sum();
    assert!(
        corner_diff > center_diff * 2 + 200,
        "expected blurred corners ({corner_diff}) vs sharp foreground subject ({center_diff})"
    );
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
        face_smooth_flows: Vec::new(),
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

#[test]
fn relight_sidecar_packs_depth_lm194_normal_and_material_masks() {
    let pw = 32usize;
    let ph = 32usize;
    let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
    for y in 8..22 {
        for x in 10..22 {
            let i = y * pw + x;
            bank[i * BANK_STRIDE + LocalToneSemantic::FaceSkin as usize] = 240;
            bank[i * BANK_STRIDE + LocalToneSemantic::WholePerson as usize] = 250;
        }
    }
    for y in 4..10 {
        for x in 9..23 {
            let i = y * pw + x;
            bank[i * BANK_STRIDE + LocalToneSemantic::Hair as usize] = 220;
            bank[i * BANK_STRIDE + LocalToneSemantic::WholePerson as usize] = 230;
        }
    }
    for y in 12..14 {
        for x in 13..15 {
            let i = y * pw + x;
            bank[i * BANK_STRIDE + LocalToneSemantic::Eyes as usize] = 255;
        }
    }

    let mut lm194 = vec![[32.0_f32, 32.0_f32]; pm_ai::anatomy::lm194::TOTAL];
    lm194[pm_ai::anatomy::lm194::NOSE_BRIDGE_TOP] = [32.0, 24.0];
    lm194[pm_ai::anatomy::lm194::NOSE_TIP] = [32.0, 34.0];

    let face = pm_ai::Face {
        bbox: [20.0, 16.0, 44.0, 44.0],
        score: 0.99,
        kps: [[0.0; 2]; 5],
        landmarks: Vec::new(),
        landmarks_194: Some(lm194),
        visibility_142: None,
        pose_euler: Some([0.0, 15.0, 0.0]),
        skin_tone: [0.7, 0.58, 0.54],
        regions: None,
        person_id: None,
        instance_id: None,
    };
    let analysis = PhotoAnalysis {
        source_width: 64,
        source_height: 64,
        proxy_width: pw as u32,
        proxy_height: ph as u32,
        context: pm_ai::AIContext {
            faces: vec![face],
            ..Default::default()
        },
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        face_mask_rgba: None,
        slot_faces: [0, -1, -1, -1],
        person_count: 1,
        person_previews: [None, None, None, None],
        retouch_patches: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    };

    let anchor = crate::overlays::relight::relight_anchor_for_analysis(Some(&analysis), -1.0);
    assert!((anchor[0] - 0.5).abs() < 1e-4);
    assert!((anchor[3] - 15.0).abs() < 1e-4);

    let sidecar = crate::overlays::relight::build_relight_sidecar(None, Some(&analysis), -1.0, true);
    assert_eq!(sidecar.width, 64);
    assert_eq!(sidecar.height, 64);
    sidecar.as_input().validate().expect("valid relight sidecar");

    let px_face = (30 * 64 + 32) * 4;
    assert!(sidecar.material_mask[px_face] > 200, "skin mask R must be active");
    assert!(sidecar.material_mask[px_face + 3] > 200, "person mask A must be active");
    assert!(sidecar.lm194_normal[px_face + 3] > 100, "LM194 normal weight must be active on face");

    let px_hair = (12 * 64 + 32) * 4;
    assert!(sidecar.material_mask[px_hair + 1] > 180, "hair mask G must be active");

    let px_eye = (25 * 64 + 27) * 4;
    assert!(sidecar.material_mask[px_eye + 2] > 200, "feature protect B must be active on eye");

    // Analytic fallback without analysis must also remain valid.
    let fallback = crate::overlays::relight::build_relight_sidecar(None, None, -1.0, true);
    fallback.as_input().validate().expect("valid fallback relight sidecar");
}
