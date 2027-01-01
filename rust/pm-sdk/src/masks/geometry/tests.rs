use super::*;
use crate::masks::{body_support_for_params, strip_halide_vertical_stretch_if_pose, build_dense_warp_for_params, build_local_overlay_rgba_for_params,
    effective_leg_k_for_analysis, liquify_params_from_adjust, BANK_STRIDE};
use crate::masks::warp::DENSE_WARP_BUILD_COUNT;
use pm_ai::{analyzer::PhotoAnalysis, AIContext};

fn dummy_analysis_with_face() -> PhotoAnalysis {
    let mut landmarks = vec![[500.0f32, 560.0]; 106];
    for pt in &mut landmarks[33..=42] { *pt = [435.0, 470.0]; }
    for pt in &mut landmarks[43..=51] { *pt = [435.0, 428.0]; }
    for pt in &mut landmarks[52..=71] { *pt = [500.0, 645.0]; }
    for pt in &mut landmarks[72..=86] { *pt = [500.0, 565.0]; }
    for pt in &mut landmarks[87..=96] { *pt = [565.0, 470.0]; }
    for pt in &mut landmarks[97..=105] { *pt = [565.0, 428.0]; }
    landmarks[1] = [360.0, 460.0];
    landmarks[15] = [382.0, 610.0];
    landmarks[16] = [392.0, 635.0];
    landmarks[0] = [500.0, 752.0];
    landmarks[31] = [618.0, 610.0];
    landmarks[32] = [608.0, 635.0];
    landmarks[17] = [640.0, 460.0];
    landmarks[35] = [405.0, 470.0];
    landmarks[39] = [465.0, 470.0];
    landmarks[38] = [435.0, 470.0];
    landmarks[89] = [535.0, 470.0];
    landmarks[93] = [595.0, 470.0];
    landmarks[88] = [565.0, 470.0];
    landmarks[72] = [500.0, 465.0];
    landmarks[77] = [465.0, 580.0];
    landmarks[83] = [535.0, 580.0];
    landmarks[52] = [455.0, 645.0];
    landmarks[61] = [545.0, 645.0];
    let face = pm_ai::Face {
        bbox: [360.0, 380.0, 640.0, 760.0],
        score: 0.99,
        kps: [[435.0, 470.0], [565.0, 470.0], [500.0, 565.0], [455.0, 645.0], [545.0, 645.0]],
        landmarks,
        landmarks_194: None,
        visibility_142: None,
        pose_euler: None,
        skin_tone: [0.55, 0.50, 0.45],
        regions: None,
        person_id: None,
        instance_id: None,
    };
    PhotoAnalysis {
        source_width: 1000,
        source_height: 1500,
        proxy_width: 0,
        proxy_height: 0,
        context: AIContext {
            faces: vec![face],
            poses: Vec::new(),
            ..AIContext::default()
        },
        local_tone_bank: None,
        hat_mask: None,
        fine_masks: Default::default(),
        face_mask_rgba: None,
        slot_faces: [-1; 4],
        person_count: 1,
        person_previews: [None, None, None, None],
        retouch_patches: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    }
}

#[test]
fn large_zero_dense_grid_reuses_identity_without_rescanning_for_each_mask_sample() -> Result<()> {
    let analysis = dummy_analysis_with_face();
    let params = AdjustParams { distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0, ..Default::default() };
    let mut mapper = OutputToSourceMapper::new(&analysis, &params)?;
    assert!(mapper.dense_identity);
    assert!(mapper.field.field.xy.iter().all(|v| *v == 0.0));
    assert!(!mapper.geometry_identity);
    let expected: Vec<_> = (0..128 * 128).map(|i| mapper.output_to_source_boundary([
        ((i % 128) as f64 + 0.5) / 128.0, ((i / 128) as f64 + 0.5) / 128.0,
    ])).collect();
    // Replacing an identity build with an equivalent large identity preserves the cached predicate.
    let mut build = (*mapper.field).clone();
    build.field = pm_ai::warp::DenseWarpField { width: 768, height: 768,
        source_width: analysis.source_width, source_height: analysis.source_height, xy: vec![0.0; 768 * 768 * 2] };
    mapper.field = std::sync::Arc::new(build);
    let started = std::time::Instant::now();
    for (i, expected) in expected.into_iter().enumerate() {
        assert_eq!(mapper.output_to_source_boundary([
            ((i % 128) as f64 + 0.5) / 128.0, ((i / 128) as f64 + 0.5) / 128.0,
        ]), expected);
    }
    assert!(started.elapsed().as_secs() < 5, "mask sampling must not rescan 1.1M dense values for every pixel");
    Ok(())
}

#[test]
fn mixed_lens_backmap_remains_available_for_output_sampling() -> Result<()> {
    let analysis = dummy_analysis_with_face();
    let params = AdjustParams {
        distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0,
        ..Default::default()
    };
    let mapper = OutputToSourceMapper::new(&analysis, &params)?;
    for y in 0..=32 {
        for x in 0..=32 {
            let source = mapper.output_to_source_boundary([x as f64 / 32.0, y as f64 / 32.0]);
            assert!(source.iter().all(|v| v.is_finite()));
        }
    }
    assert_eq!((params.distortion, params.keystone_v, params.keystone_h), (50.0, 50.0, 50.0));
    Ok(())
}

#[test]
fn lens_signs_combinations_and_reset_preserve_sampling_and_unique_points() -> Result<()> {
    let analysis = dummy_analysis_with_face();
    let neutral = AdjustParams::default();
    let initial = OutputToSourceMapper::new(&analysis, &neutral)?;
    for (kd, kv, kh) in [(-50.0,0.0,0.0), (50.0,0.0,0.0), (0.0,-50.0,0.0),
        (0.0,50.0,0.0), (0.0,0.0,-50.0), (0.0,0.0,50.0), (50.0,50.0,50.0)] {
        let params = AdjustParams { distortion: kd, keystone_v: kv, keystone_h: kh, ..neutral };
        let mapper = OutputToSourceMapper::new(&analysis, &params)?;
        for uv in [[0.25,0.25], [0.5,0.5], [0.7,0.7]] {
            let source = mapper.output_to_source_boundary(uv);
            let point = mapper.source_to_output_norm(source[0] as f32, source[1] as f32)?;
            assert!((point.0 as f64-uv[0]).abs()*1000.0 < 0.02, "{kd},{kv},{kh}: {point:?}");
            assert!((point.1 as f64-uv[1]).abs()*1500.0 < 0.02, "{kd},{kv},{kh}: {point:?}");
        }
        assert!(compute_relative_warp_grid(&analysis, &params, &params, 32, 32)?.iter().all(|v| *v == 0.0));
        // Settled reset samples the original source, including pixels absent from the old texture.
        let reset = OutputToSourceMapper::new(&analysis, &neutral)?;
        for uv in [[0.0,0.0], [0.5,0.5], [1.0,1.0]] {
            assert_eq!(reset.output_to_source_boundary(uv), initial.output_to_source_boundary(uv));
        }
    }
    Ok(())
}

#[test]
fn lens_full_signed_domain_has_unique_roundtrips_and_visible_rois() -> Result<()> {
    let analysis = dummy_analysis_with_face();
    let params = AdjustParams { distortion: 50.0, ..Default::default() };
    let mut mapper = OutputToSourceMapper::new(&analysis, &params)?;
    for signed in -100..=100 {
        for kv in [-100.0,0.0,100.0] {
            for kh in [-100.0,0.0,100.0] {
                mapper.lens = [signed as f32,kv,kh];
                for y in 0..=8 {
                    for x in 0..=8 {
                        let uv = [x as f64/8.0,y as f64/8.0];
                        let source = mapper.output_to_source_boundary(uv);
                        let preimages = mapper.source_preimages(source[0] as f32,source[1] as f32)?;
                        assert_eq!(preimages.len(),1,"{signed},{kv},{kh}: {uv:?}");
                        let (u,v) = mapper.source_to_output_norm(source[0] as f32,source[1] as f32)?;
                        assert!((u as f64-uv[0]).abs()*1000.0 < 0.02,"{signed},{kv},{kh}: {uv:?}");
                        assert!((v as f64-uv[1]).abs()*1500.0 < 0.02,"{signed},{kv},{kh}: {uv:?}");
                        let p = mapper.crop.output_to_source(uv).map(|v| v as f32);
                        let rx = mapper.map_boundary([p[0]+0.25,p[1]]);
                        let lx = mapper.map_boundary([p[0]-0.25,p[1]]);
                        let ry = mapper.map_boundary([p[0],p[1]+0.25]);
                        let ly = mapper.map_boundary([p[0],p[1]-0.25]);
                        let det = (rx[0]-lx[0])*(ry[1]-ly[1])-(ry[0]-ly[0])*(rx[1]-lx[1]);
                        assert!(det > 0.0,"lens fold at {signed},{kv},{kh}: {uv:?}");
                    }
                }
                if signed % 50 == 0 {
                    let uv = [0.89,0.89];
                    let source = mapper.output_to_source_boundary(uv);
                    assert!(mapper.source_is_visible(source.map(|v| v as f32)));
                    let rect = [source[0]-0.5,source[1]-0.5,source[0]+0.5,source[1]+0.5];
                    let [l,t,r,b] = mapper.project_source_rect(rect)?.expect("source ROI is visible");
                    assert!(uv[0] >= l && uv[0] <= r && uv[1] >= t && uv[1] <= b,"{signed},{kv},{kh}: {uv:?} outside {:?}",[l,t,r,b]);
                }
            }
        }
    }
    mapper.lens = [50.0;3];
    assert!(mapper.project_source_rect([2000.0,3000.0,2100.0,3100.0])?.is_none());
    Ok(())
}

#[test]
fn lens_semantic_overlays_and_feature_centers_remain_aligned() -> Result<()> {
    let mut analysis = dummy_analysis_with_face();
    analysis.proxy_width = 64;
    analysis.proxy_height = 96;
    let mut bank = vec![0u8;64*96*BANK_STRIDE];
    for pixel in bank.chunks_exact_mut(BANK_STRIDE) {
        for semantic in [3,4,5,8,16] { pixel[semantic] = 255; }
    }
    analysis.local_tone_bank = Some(bank);
    analysis.slot_faces = [0,-1,-1,-1];
    let lens = AdjustParams { distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0, ..Default::default() };
    let mapper = OutputToSourceMapper::new(&analysis,&lens)?;
    let p = mapper.output_to_source_boundary([0.89,0.89]);
    let (u,v) = mapper.source_to_output_norm(p[0] as f32,p[1] as f32)?;
    assert!((u as f64-0.89).abs()*1000.0 < 0.02);
    assert!((v as f64-0.89).abs()*1500.0 < 0.02);
    analysis.context.faces[0].regions = Some(pm_ai::FaceRegions {
        eye_l: [p[0] as f32-0.5,p[1] as f32-0.5,80.0],
        eye_r: [p[0] as f32-80.5,p[1] as f32-0.5,80.0],
        mouth: [p[0] as f32-0.5,p[1] as f32-0.5,60.0,30.0],
    });
    let overlay = build_local_overlay_rgba_for_params(&analysis,&lens,0,3)?.unwrap();
    assert!(overlay.2.chunks_exact(4).any(|p| p[3] > 0));
    for params in [
        AdjustParams { hair_color_preset: 3.0, hair_color_amount: 50.0, ..lens },
        AdjustParams { makeup_lip_color: 1.0, makeup_lip_amount: 50.0, ..lens },
        AdjustParams { makeup_blush_color: 1.0, makeup_blush_amount: 50.0, ..lens },
        AdjustParams { makeup_contact_preset: 1.0, makeup_contact_amount: 50.0, ..lens },
    ] {
        let original: Vec<_> = (0..64*96).flat_map(|_| [90u8,100,110,255]).collect();
        let mut rgba = original.clone();
        crate::overlays::apply_frame_overlays(&mut rgba,64,96,0,0,64,96,64,96,Some(&analysis),&params)?;
        assert_ne!(rgba,original,"active semantic overlay must actually change pixels");
        assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
    }
    // Eyelight moved to S6. It needs real iris rings, and a second CPU pass would double it.
    let light = AdjustParams { eyelight_preset: 1.0, eyelight_amount: 50.0,
        eyelight_left: 100.0, eyelight_right: 100.0, ..lens };
    let mut points = vec![[0.; 2]; pm_ai::anatomy::lm194::TOTAL];
    let center = [p[0] as f32 - 0.5, p[1] as f32 - 0.5];
    for (start, direction, x) in [(18, 1., center[0]), (36, -1., center[0] - 80.)] {
        points[start + 17] = [x, center[1]];
        for i in 0..8 {
            let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
            points[start + i] = [x - direction * c * 36., center[1] - s * 22.];
            points[start + 9 + i] = [x - direction * c * 18., center[1] - s * 18.];
        }
    }
    analysis.context.faces[0].landmarks_194 = Some(points);
    let eyes = crate::masks::build_eyelight_bank(&analysis).expect("two valid native iris rings");
    assert_eq!(eyes.eyes().len(), 2);
    let original = [90u8,100,110,255].repeat(64*96);
    let mut rgba = original.clone();
    crate::overlays::apply_frame_overlays(&mut rgba,64,96,0,0,64,96,64,96,Some(&analysis),&light)?;
    assert_eq!(rgba, original, "S6 eyelight must not be applied twice");
    #[cfg(feature = "wgpu-backend")]
    {
        use pm_engine::{RenderBackend, WgpuBackend};
        let engine = WgpuBackend::new()?;
        let image = pm_engine::DecodedImage {
            width: analysis.source_width, height: analysis.source_height,
            pixels_f16: [0, 0x38, 0, 0x38, 0, 0x38, 0, 0x3c].repeat(1000*1500),
            encoding: pm_render_contract::SourceEncoding::GammaSrgb,
            format: "png".into(), as_shot_wb: None, exif: Default::default(), optical: None,
        };
        engine.load_source(&image)?;
        assert!(crate::pipeline::upload_selected_portrait(&engine, &analysis, -1., None, false)?);
        let base = engine.render_preview_rgba(320,480,&lens)?;
        let on = engine.render_preview_rgba(320,480,&light)?;
        let mut hits = [0; 2];
        for (i, (a, b)) in base.rgba.chunks_exact(4).zip(on.rgba.chunks_exact(4)).enumerate() {
            assert_eq!(b[3], 255);
            if a == b { continue; }
            let xy = mapper.output_to_source_boundary([
                ((i % 320) as f64 + 0.5) / 320., ((i / 320) as f64 + 0.5) / 480.,
            ]);
            let side = usize::from(xy[0] < p[0] - 40.);
            let r = (xy[0] - p[0] + 80. * side as f64).hypot(xy[1] - p[1]);
            assert!(r <= 18.5, "S6 changed a pixel outside the projected iris: {xy:?}");
            hits[side] += 1;
        }
        assert!(hits.iter().all(|&n| n > 0), "S6 must light both eyes under lens correction: {hits:?}");
    }
    Ok(())
}

#[test]
fn s1_lens_numeric_roundtrip_and_relative_reset() -> Result<()> {
    let analysis = dummy_analysis_with_face();
    let neutral = AdjustParams::default();
    let lens = AdjustParams { distortion: 50.0, ..neutral };
    let mapper = OutputToSourceMapper::new(&analysis, &lens)?;
    let source = mapper.output_to_source_boundary([0.25, 0.75]);
    // At this point normalized r²=0.5, so +50 has radius 1/(1+0.175*0.5).
    assert!((source[0] - 270.1149425287356).abs() < 0.001, "{source:?}");
    assert!((source[1] - 1094.8275862068965).abs() < 0.001, "{source:?}");
    for params in [lens, AdjustParams { distortion: 25.0, keystone_v: -31.0, keystone_h: 23.0, ..neutral }] {
        let mapper = OutputToSourceMapper::new(&analysis, &params)?;
        for uv in [[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]] {
            let p = mapper.output_to_source_boundary(uv);
            let (u, v) = mapper.source_to_output_norm(p[0] as f32, p[1] as f32)?;
            assert!((u as f64-uv[0]).abs()*1000.0 < 0.02);
            assert!((v as f64-uv[1]).abs()*1500.0 < 0.02);
        }
    }
    let forward = compute_relative_warp_grid(&analysis, &neutral, &lens, 32, 32)?;
    assert!(forward.iter().any(|v| v.abs() > 0.005));
    // Removing distortion reveals border pixels absent from the old rendered texture.
    // Reprojection must request an exact render, never clamp/repeat its stale border.
    let reset = compute_relative_warp_grid(&analysis, &lens, &neutral, 32, 32).unwrap_err();
    assert!(reset.to_string().contains("exact render required"));
    let identity = compute_relative_warp_grid(&analysis, &neutral, &neutral, 32, 32)?;
    assert!(identity.iter().all(|v| *v == 0.0));
    Ok(())
}

#[test]
fn mixed_lens_shape_and_crop_share_one_pixel_center_chain() -> Result<()> {
    let analysis = dummy_analysis_with_face();
    let shaped = AdjustParams {
        distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0,
        face_slim: 50.0, face_small: 50.0, face_width: 50.0, v_face: 50.0,
        eye_size: 50.0, eye_dist: 50.0, nose_size: 50.0, mouth_size: 50.0,
        chin_len: 50.0, chin_sharp: 50.0, quangu: 50.0, hegu: 50.0,
        ..Default::default()
    };
    for turn in [0,1] {
        let mut params = shaped;
        params.crop.quarter_turns = turn;
        params.crop.flip_h = turn == 1;
        params.crop.straighten = if turn == 1 { 7.0 } else { 0.0 };
        if turn == 1 {
            params.crop.rect = pm_engine::crop::CropRect { x: 0.1, y: 0.1, width: 0.8, height: 0.8 };
        }
        let mapper = OutputToSourceMapper::new(&analysis,&params)?;
        let lens = OutputToSourceMapper::new(&analysis,&AdjustParams {
            crop: params.crop, distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0,
            ..Default::default()
        })?;
        assert!(!mapper.field.field.is_identity());
        for uv in [[0.4,0.3], [0.5,0.4], [0.6,0.5]] {
            let before = lens.output_to_source_boundary(uv);
            let delta = mapper.field.field.sample_at_source(before[0] as f32-0.5,before[1] as f32-0.5);
            let source = mapper.output_to_source_boundary(uv);
            assert!((source[0]-before[0]-delta.0 as f64).abs() < 0.001);
            assert!((source[1]-before[1]-delta.1 as f64).abs() < 0.001);
            let (u,v) = mapper.source_to_output_norm(source[0] as f32,source[1] as f32)?;
            assert!((u as f64-uv[0]).abs()*1000.0 < 0.02);
            assert!((v as f64-uv[1]).abs()*1500.0 < 0.02);
        }
    }
    Ok(())
}

#[test]
fn lens_and_leg_use_the_same_boundary_center_contract() -> Result<()> {
    let mut analysis = dummy_analysis_with_face();
    let mut keypoints = [[0.0; 3]; 17];
    for (i, x, y) in [(5,420.0,520.0),(6,580.0,520.0),(11,440.0,870.0),(12,560.0,870.0),
        (13,445.0,1110.0),(14,555.0,1110.0),(15,450.0,1350.0),(16,550.0,1350.0)] {
        keypoints[i] = [x,y,0.95];
    }
    analysis.context.poses.push(pm_ai::pose::PoseInstance { bbox: [360.0,380.0,640.0,1420.0],
        keypoints, score: 0.98, reliability: 0.95, person_id: 0, face_index: Some(0), instance_id: None });
    let p = AdjustParams { distortion: 25.0, keystone_h: 17.0, long_legs: 50.0, ..Default::default() };
    let mapper = OutputToSourceMapper::new(&analysis, &p)?;
    let lens_only = OutputToSourceMapper::new(&analysis, &AdjustParams { long_legs: 0.0, ..p })?;
    for uv in [[0.4,0.7], [0.5,0.8], [0.6,0.9]] {
        let before = lens_only.output_to_source_boundary(uv);
        let delta = mapper.field.field.sample_at_source(before[0] as f32-0.5, before[1] as f32-0.5);
        let source = mapper.output_to_source_boundary(uv);
        assert!((source[0]-before[0]-delta.0 as f64).abs() < 0.001);
        assert!((source[1]-before[1]-delta.1 as f64).abs() < 0.001);
        let (u,v) = mapper.source_to_output_norm(source[0] as f32,source[1] as f32)?;
        assert!((u as f64-uv[0]).abs()*1000.0 < 0.02);
        assert!((v as f64-uv[1]).abs()*1500.0 < 0.02);
    }
    Ok(())
}

#[test]
fn long_legs_and_body_height_elongate_lower_body_with_positive_sign() {
    let analysis = dummy_analysis_with_face();
    let base = AdjustParams::default();
    let mut live_legs = AdjustParams::default();
    live_legs.long_legs = 100.0;
    let grid = compute_relative_warp_grid(&analysis, &base, &live_legs, 64, 64).unwrap();
    let nonzero = grid.iter().filter(|v| v.abs() > 1e-4).count();
    assert_eq!(nonzero, 0, "no real lower-body material means no fabricated fixed band");
    assert!(body_support_for_params(&analysis, &live_legs).unwrap().features.iter()
        .any(|s| s.feature_key == "longLegs" && s.status == pm_ai::warp::BodySupportStatus::NotApplicable));

    let mut live_h = AdjustParams::default();
    live_h.body_height = 100.0;
    let grid_h = compute_relative_warp_grid(&analysis, &base, &live_h, 64, 64).unwrap();
    let nonzero_h = grid_h.iter().filter(|v| v.abs() > 1e-4).count();
    assert_eq!(nonzero_h, 0, "height requires real selected pose items");

    // Identity check: base == live must return exact zero everywhere.
    let grid_id = compute_relative_warp_grid(&analysis, &live_legs, &live_legs, 64, 64).unwrap();
    let max_err = grid_id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "identical base & live leg stretch must invert to ~0, got {max_err}");

    // Pose-anchored vertical stretch: when a standing COCO-17 pose is detected (hips at 0.58H,
    // ankles at 0.90H), `DenseWarpField` takes over dynamically and Halide's hardcoded
    // `[0.48, 0.92]` uniform is stripped to 0.0 (zero double-stacking!).
    let mut analysis_pose = dummy_analysis_with_face();
    let mut kps = [[0.0f32; 3]; 17];
    kps[5] = [420.0, 520.0, 0.95]; // LShoulder (0.347H)
    kps[6] = [580.0, 520.0, 0.95]; // RShoulder
    kps[11] = [440.0, 870.0, 0.95]; // LHip (0.580H)
    kps[12] = [560.0, 870.0, 0.95]; // RHip
    kps[13] = [445.0, 1110.0, 0.95]; // LKnee (0.740H)
    kps[14] = [555.0, 1110.0, 0.95]; // RKnee
    kps[15] = [450.0, 1350.0, 0.95]; // LAnkle (0.900H)
    kps[16] = [550.0, 1350.0, 0.95]; // RAnkle
    analysis_pose.context.poses.push(pm_ai::pose::PoseInstance {
        bbox: [360.0, 380.0, 640.0, 1420.0],
        score: 0.98,
        keypoints: kps,
        person_id: 0,
        face_index: Some(0),
        instance_id: None,
        reliability: 0.95,
    });
    assert!(body_support_for_params(&analysis_pose, &live_legs).unwrap().features.iter()
        .any(|s| s.feature_key == "longLegs" && s.applied));
    let stripped = strip_halide_vertical_stretch_if_pose(Some(&analysis_pose), &live_legs);
    assert_eq!(stripped.long_legs, 0.0, "Halide legacy band must be zeroed when pose handles stretch");
    assert_eq!(effective_leg_k_for_analysis(&analysis_pose, &live_legs), 0.0);

    let wf = build_dense_warp_for_params(&analysis_pose, &live_legs).unwrap();
    assert!(!wf.is_identity(), "pose-anchored long_legs must populate DenseWarpField");
    // The projected sole leaves less room than the requested extension. The
    // headroom fallback lifts the torso rigidly. Sample the inverse field at
    // the translated hip rather than the old hip (now inside the thigh).
    let (_, dy_shoulder) = wf.sample_at_source(500.0, 520.0);
    let (_, dy_hip) = wf.sample_at_source(500.0, 870.0 - dy_shoulder);
    let (_, dy_ank) = wf.sample_at_source(500.0, 1350.0);
    assert!(dy_shoulder > 12.0, "missing headroom lift: dy_shoulder={dy_shoulder}");
    assert!((dy_hip - dy_shoulder).abs() < 0.5, "torso changed length: hip={dy_hip} shoulder={dy_shoulder}");
    assert!(dy_ank < -12.0, "ankle should shift up in source to elongate legs: dy_ank={dy_ank}");

    let (grid_pose_id, pose_support) = compute_relative_warp_grid_with_support(
        &analysis_pose, &live_legs, &live_legs, 64, 64,
    ).unwrap();
    let leg_support = pose_support.features.iter().find(|s| s.feature_key == "longLegs").unwrap();
    assert_eq!(leg_support.status, pm_ai::warp::BodySupportStatus::Applied);
    assert_eq!(leg_support.raw_value, 100.0);
    let pose_err = grid_pose_id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(pose_err < 1e-4, "pose-anchored leg stretch must invert cleanly, got {pose_err}");
}

#[test]
fn relative_grid_reports_live_requests_even_when_identity_without_extra_builds() {
    let mut analysis = dummy_analysis_with_face();
    analysis.source_width = 997;
    let base = AdjustParams { body_slim: 38.125, ..AdjustParams::default() };
    let live = AdjustParams {
        body_slim: -73.25,
        body_slim_inc: 28.5,
        slim_waist: 42.0,
        long_legs: -55.0,
        body_height: 37.0,
        ..AdjustParams::default()
    };
    DENSE_WARP_BUILD_COUNT.with(|count| count.set(0));
    let (grid, report) = compute_relative_warp_grid_with_support(
        &analysis, &base, &live, 64, 64,
    ).unwrap();
    assert!(grid.iter().all(|&v| v == 0.0));
    assert_eq!(DENSE_WARP_BUILD_COUNT.with(|count| count.get()), 2,
        "support must reuse base/live builds, never add a 768px build");
    for (key, raw) in [
        ("bodySlim", -73.25), ("bodySlimInc", 28.5), ("slimWaist", 42.0),
        ("longLegs", -55.0), ("bodyHeight", 37.0),
    ] {
        let feature = report.features.iter().find(|f| f.feature_key == key).unwrap();
        assert_eq!(feature.raw_value, raw);
        assert_eq!(feature.status, pm_ai::warp::BodySupportStatus::NotApplicable);
        assert!(!feature.applied);
        assert!(!feature.reason.is_empty());
    }
    assert_eq!(live.body_slim, -73.25);
    let (_, cleared) = compute_relative_warp_grid_with_support(
        &analysis, &live, &AdjustParams::default(), 64, 64,
    ).unwrap();
    assert!(cleared.features.iter().all(|f| f.raw_value == 0.0
        && f.status == pm_ai::warp::BodySupportStatus::Inactive));
}

#[test]
fn relative_warp_grid_inversion_handles_full_face_slim_reversal() {
    let analysis = dummy_analysis_with_face();
    let mut pos = AdjustParams::default();
    pos.face_slim = 100.0;
    let mut neg = AdjustParams::default();
    neg.face_slim = -100.0;

    let id = compute_relative_warp_grid(&analysis, &pos, &pos, 64, 64).unwrap();
    let max_id = id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(max_id < 5e-4, "5-step Picard inversion must keep base==live near zero: {max_id}");

    let rev = compute_relative_warp_grid(&analysis, &pos, &neg, 64, 64).unwrap();
    assert!(rev.iter().all(|v| v.is_finite()));
    assert!(rev.iter().any(|v| v.abs() > 0.005));
}

#[test]
fn retouch_sxb_never_triggers_geometric_chin_lifting() {
    let mut p = AdjustParams::default();
    p.retouch_double_chin = 100.0;
    p.retouch_double_chin_fold = 100.0;
    let lp = liquify_params_from_adjust(&p);
    assert_eq!(lp.double_chin, 0.0);
    assert!(!lp.contour_active());
}

#[test]
fn build_local_overlay_rgba_tracks_crop_and_rotation() {
    let mut analysis = dummy_analysis_with_face();
    analysis.source_width = 100;
    analysis.source_height = 100;
    analysis.proxy_width = 10;
    analysis.proxy_height = 10;
    let mut bank = vec![0u8; 10 * 10 * BANK_STRIDE];
    // Paint only top-left source quadrant (0..5, 0..5) on slot 0 semantic 0 (WholePerson).
    for y in 0..5 {
        for x in 0..5 {
            bank[(y * 10 + x) * BANK_STRIDE] = 255;
        }
    }
    analysis.local_tone_bank = Some(bank);

    let mut params = AdjustParams::default();
    // Crop strictly to the bottom-right empty quadrant: must produce all-zero overlay alpha.
    params.crop.rect = pm_engine::crop::CropRect {
        x: 0.6,
        y: 0.6,
        width: 0.4,
        height: 0.4,
    };
    let (ow, oh, rgba) = build_local_overlay_rgba_for_params(&analysis, &params, 0, 0).unwrap().unwrap();
    assert_eq!((ow, oh), (10, 10));
    assert!(rgba.chunks_exact(4).all(|px| px[3] == 0));

    // Rotate 90 degrees CW without cropping: top-left painted source moves to top-right output!
    params.crop.rect = pm_engine::crop::CropRect { x: 0.0, y: 0.0, width: 1.0, height: 1.0 };
    params.crop.quarter_turns = 1;
    let (rw, rh, r_rgba) = build_local_overlay_rgba_for_params(&analysis, &params, 0, 0).unwrap().unwrap();
    assert_eq!((rw, rh), (10, 10));
    let top_left_alpha = r_rgba[(1 * 10 + 1) * 4 + 3];
    let top_right_alpha = r_rgba[(1 * 10 + 8) * 4 + 3];
    assert_eq!(top_left_alpha, 0);
    assert!(top_right_alpha > 100, "90-deg CW must map painted TL into TR: alpha={top_right_alpha}");
}
