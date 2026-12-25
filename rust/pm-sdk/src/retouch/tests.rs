use super::*;
use super::stages::*;

#[test]
fn under_eye_public_controls_never_activate_qwc_or_change_the_qyd_endpoint_key() {
    let mut previous_key = None;
    for keep in [0.0, 50.0, 100.0] {
        let p = AdjustParams { retouch_eye_bag: 100.0, retouch_aegyosal_keep: keep, ..Default::default() };
        let strengths = degrees(&p);
        assert_eq!(strengths[StageId::EyeBag.index()], 100.0);
        assert_eq!(strengths[StageId::EyeAegyosalRemove.index()], 0.0);
        assert_eq!(strengths.iter().filter(|&&d| d != 0.0).count(), 1);
        assert_eq!(SparseSubParams::from_params(&p).wocan_keep, keep / 100.0);
        let key = feature_delta_key("same geometry", &strengths, keep / 100.0, StageId::EyeBag.index(), StageQuality::Exact);
        if let Some(previous) = previous_key { assert_eq!(key, previous); }
        previous_key = Some(key);
        let only_keep = AdjustParams { retouch_aegyosal_keep: keep, ..Default::default() };
        assert!(degrees(&only_keep).iter().all(|&d| d == 0.0));
    }
    assert_eq!(StageId::EyeDarkCircles.gain(), 1.0);
    assert_eq!(StageId::EyeBag.gain(), 1.0);
    // Independent typed Qwc dispatch remains available, including its true upstream dependency.
    assert_eq!(StageId::EyeAegyosalRemove.spec().preset, RetouchPreset::EyeAegyosalRemove);
}

#[test]
fn cancelled_partial_features_are_retained_but_never_advertised_as_complete() {
    let mut runtime=RetouchRuntime::default();
    let key=FeatureDeltaKey {geom_key:"photo:geometry:upstream".into(),upstream:vec![70.0f32.to_bits()],stage:3,quality:StageQuality::Exact};
    let delta=features::CachedFeatureDelta512 {roi_idx:1,edge:1,delta_512:vec![0.1,0.2,0.3].into(),mask_512:vec![1.].into(),wocan_512:None,multihead_masks_512:None,high_freq_512:None};
    runtime.retain_partial_features(key.clone(),vec![delta]);
    assert!(runtime.feature_delta_cache.get(&key).is_none());
    let completed=runtime.partial_feature_deltas.remove(&key).unwrap();
    assert_eq!(completed[0].roi_idx,1);
    assert_eq!(completed[0].delta_512.as_ref(),[0.1,0.2,0.3]);
    runtime.retain_partial_features(key,completed);
    runtime.clear();
    assert!(runtime.partial_feature_deltas.is_empty());
}
    #[test]
    fn cascade_uses_previous_mixed_result_and_preserves_alpha() {
        let base = vec![100, 120, 140, 17, 10, 20, 30, 255];
        let a = [120, 110, 140, 10, 20, 30]
            .map(|v| v as f32 / 255.0)
            .to_vec();
        let b = [90, 115, 150, 10, 20, 30]
            .map(|v| v as f32 / 255.0)
            .to_vec();
        let mut stages = [
            Some(Stage::new(vec![], StageData::Full(Pixels::Memory(a.into())))),
            Some(Stage::new(vec![50.0], StageData::Full(Pixels::Memory(b.into())))),
            None,
        ];
        let mut no_masks = [None, None];
        assert_eq!(compose(&base, &mut stages, &mut no_masks, [0.0; 3]).unwrap(), base);
        assert_eq!(
            compose(&base, &mut stages, &mut no_masks, [50.0, 100.0, 0.0]).unwrap(),
            vec![90, 115, 150, 17, 10, 20, 30, 255]
        );
        let frame = Frame {
            width: 2,
            height: 1,
            rgba: base.clone(),
            gpu_ms: 0.0,
            mip: 0,
        };
        let input = stage_input(&frame, &mut stages[..1], &mut no_masks, &[50.0], [0, 0, 2, 1]).unwrap();
        assert!((input.pixels()[0] - 110.0 / 255.0).abs() < 1e-7);
        assert!((input.pixels()[1] - 115.0 / 255.0).abs() < 1e-7);
        assert!(compose(&base, &mut stages, &mut no_masks, [25.0, 100.0, 0.0])
            .unwrap_err()
            .to_string()
            .contains("stale downstream"));
        assert!(compose(&base, &mut stages, &mut no_masks, [0.0, 0.0, 1.0]).is_err());
        assert!(compose(&base, &mut stages, &mut no_masks, [f32::NAN, 0.0, 0.0]).is_err());
    }
    #[test]
    fn stage_cache_tracks_only_earlier_strengths() {
        let first = Some(Stage::new(vec![], StageData::Full(Pixels::Memory(vec![0.5; 3].into()))));
        let last = Some(Stage::new(
            vec![30.0, 40.0],
            StageData::Full(Pixels::Memory(vec![0.5; 3].into())),
        ));
        assert!(stage_matches(&first, &[]));
        assert!(stage_matches(&last, &[30.0, 40.0]));
        assert!(!stage_matches(&last, &[30.0, 41.0]));
        let params = AdjustParams {
            retouch_blemish: 30.0,
            retouch_textured_smooth: 40.0,
            retouch_neutral_gray: 50.0,
            ..AdjustParams::default()
        };
        assert_eq!(
            &degrees(&params)[..8],
            &[30.0, 40.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert!(degrees(&params)[8..].iter().all(|&d| d == 0.0));
        assert_eq!(
            &PRESETS[..7],
            &[
                RetouchPreset::FaceBlemishLegacy,
                RetouchPreset::FaceTexturedSmooth,
                RetouchPreset::FaceNeutralGray,
                RetouchPreset::FaceWrinkles,
                RetouchPreset::FaceSkinUnify,
                RetouchPreset::BodyNeutralGray,
                RetouchPreset::EyeRedness,
            ]
        );
        // Verify eye-bag / silkworm-keep & beard screen-blend semantics.
        let eye_beard = AdjustParams {
            retouch_eye_bag: 80.0,
            retouch_aegyosal_keep: 100.0,
            retouch_beard: 50.0,
            retouch_beard_shadow: 50.0,
            retouch_mole: 100.0,
            ..AdjustParams::default()
        };
        let d = degrees(&eye_beard);
        assert_eq!(d[StageId::FaceMole.index()], 100.0); // quzhi switch
        assert_eq!(d[StageId::EyeBag.index()], 80.0); // qyd
        assert_eq!(d[StageId::EyeAegyosalRemove.index()], 0.0); // protection never enables a second model
        assert!((d[StageId::BeardShadow.index()] - 75.0).abs() < 1e-4); // qhq screen(50, 50) = 75
        assert!((d[StageId::BeardStubble.index()] - 50.0).abs() < 1e-4); // qhz screen(50, 0) = 50
    }
    #[test]
    fn large_endpoint_cache_spills_and_reads_without_precision_loss() {
        let mut disk = Pixels::new(DELTA_MEMORY_BYTES / 4 + 1).unwrap();
        assert!(matches!(disk, Pixels::Disk { .. }));
        let expected = [0.12345679, -0.0000001, 0.0, 1.0];
        disk.write(123, &expected).unwrap();
        let mut actual = [0.0; 4];
        disk.read(123, &mut actual).unwrap();
        assert_eq!(actual, expected);
        assert!(disk.read(disk.len(), &mut actual).is_err());
        assert!(disk.write(disk.len(), &expected).is_err());
    }
    #[test]
    fn shared_endpoint_commit_preserves_bits_and_rejects_mutation_without_copying() {
        let mut pixels = Pixels::new(3).unwrap();
        let expected = [f32::from_bits(0x7fc0_1234), -0.0, f32::from_bits(1)];
        pixels.write(0, &expected).unwrap();
        let Pixels::Memory(memory) = &pixels else { panic!("small endpoint must stay in memory") };
        let snapshot = std::sync::Arc::clone(memory);
        assert!(pixels.write(0, &[1.0; 3]).unwrap_err().to_string().contains("committed shared"));
        let Pixels::Memory(memory) = &pixels else { unreachable!() };
        assert!(std::sync::Arc::ptr_eq(memory, &snapshot));
        let mut restored = [0.0; 3];
        pixels.read(0, &mut restored).unwrap();
        assert_eq!(restored.map(f32::to_bits), expected.map(f32::to_bits));
        drop(snapshot);
        pixels.write(0, &[0.5; 3]).unwrap();
    }

    #[test]
    fn preview_work_is_bounded_and_independent_of_the_viewport() {
        assert_eq!(preview_extent(8000, 12000), (1365, 2048));
        assert_eq!(preview_extent(577, 529), (577, 529));
        assert_ne!(View::Preview.slot(), View::Full.slot());
        assert_ne!(View::Preview.slot(), View::Comparison.slot());
        assert_ne!(
            View::Preview.slot(),
            View::Region {
                x: 0,
                y: 0,
                width: 1,
                height: 1
            }
            .slot()
        );
    }
    #[test]
    fn three_tier_l3_transfers_tone_wb_and_bw_over_cached_l2() -> Result<()> {
        let mut cache = Cache {
            key: "k".into(),
            geom_key: "g".into(),
            mask_key: "m".into(),
            non_face_l1_key: "nf".into(),
            origin: [0, 0],
            base: Frame {
                width: 3,
                height: 1,
                // pixel 0: neutral skin-like (160,120,100), pixel 1: untouched (80,90,100), pixel 2: saturated skin (180,100,80)
                rgba: vec![160, 120, 100, 255, 80, 90, 100, 255, 180, 100, 80, 255],
                gpu_ms: 0.0,
                mip: 0,
            },
            stages: std::array::from_fn(|_| None),
            features: None,
            skin_masks: [None, None],
            composed_l2: None,
            base_rgb_f32: None,
            roi_inputs: HashMap::new(),
            native_hd_roi_inputs: HashMap::new(),
            roi_masks: HashMap::new(),
        };
        // L2 retouch lifts blemish at pixel 0 and brightens pixel 2, leaves pixel 1 untouched
        cache.stages[0] = Some(Stage::new(
            vec![],
            StageData::Full(Pixels::Memory(vec![
                190.0 / 255.0,
                145.0 / 255.0,
                120.0 / 255.0,
                80.0 / 255.0,
                90.0 / 255.0,
                100.0 / 255.0,
                210.0 / 255.0,
                130.0 / 255.0,
                105.0 / 255.0,
            ].into())),
        ));
        let mut strengths = [0.0f32; COUNT];
        strengths[0] = 100.0;
        let l2 = ensure_composed_l2(
            &mut cache,
            strengths,
            SparseSubParams::default(),
            0.5,
            View::Full,
            true,
        )?;
        assert!(cache.composed_l2.is_some());

        // Case 1: L3 darkening (-1.5 EV-ish), pixel 1 stays bit-identical to live_l3; pixel 0 scales proportionally
        let live_dark = Frame {
            width: 3,
            height: 1,
            rgba: vec![80, 60, 50, 255, 42, 48, 55, 255, 180, 100, 80, 255],
            gpu_ms: 0.0,
            mip: 0,
        };
        let out_dark = transfer_l3_after_l2(&cache.base, &l2, [0, 0], live_dark)?;
        assert_eq!(&out_dark.rgba[4..8], &[42, 48, 55, 255]);
        // Retouched pixel 0 must stay brighter than dark live_l3[0] yet darker than L2(190,145,120)
        assert!(out_dark.rgba[0] > 80 && out_dark.rgba[0] < 130);
        // Pixel 2 had L3 == L1 so it stays exact L2
        assert_eq!(&out_dark.rgba[8..12], &[210, 130, 105, 255]);

        // Case 2: L3 monochrome desaturation (R=G=B=110) must not leak colored blotches from L2
        let live_bw = Frame {
            width: 1,
            height: 1,
            rgba: vec![110, 110, 110, 255],
            gpu_ms: 0.0,
            mip: 0,
        };
        let out_bw = transfer_l3_after_l2(&cache.base, &l2, [2, 0], live_bw)?;
        assert_eq!(out_bw.rgba[0], out_bw.rgba[1]);
        assert_eq!(out_bw.rgba[1], out_bw.rgba[2]);
        Ok(())
    }
    #[test]
    fn full_requests_keep_the_same_extent_above_preview_caps() {
        assert!(full_preview(
            6000,
            4000,
            PreviewOptions {
                max_width: 6000,
                max_height: 4000,
                neutral_compare: false
            }
        ));
        assert!(full_preview(
            6000,
            4000,
            PreviewOptions {
                max_width: 0,
                max_height: 0,
                neutral_compare: false
            }
        ));
        assert!(!full_preview(6000, 4000, PreviewOptions::default()));
    }
    #[test]
    fn l1_cache_ignores_l3_color_tone_and_curves_but_tracks_geometry() {
        let mut a = Recipe::default();
        let mut b = Recipe::default();
        a.params.retouch_blemish = 100.0;
        b.params.exposure = 1.5;
        b.params.kelvin = 9500.0;
        b.params.shadows = -40.0;
        b.params.saturation = -80.0;
        b.curves[0][1].1 = 0.7;
        b.local_curves.insert(0, b.curves.clone());
        assert_eq!(
            l1_cache_key(&a.params, a.dcp_profile_path.as_deref(), a.lens_profile_override.as_deref()).unwrap(),
            l1_cache_key(&b.params, b.dcp_profile_path.as_deref(), b.lens_profile_override.as_deref()).unwrap(),
        );
        assert!(recipe_has_l3_grading(&b, &b.params, false, false, false, false).unwrap());
        assert!(!recipe_has_l3_grading(&a, &a.params, false, false, false, false).unwrap());

        b.params.face_slim = 25.0;
        assert_ne!(
            l1_cache_key(&a.params, a.dcp_profile_path.as_deref(), a.lens_profile_override.as_deref()).unwrap(),
            l1_cache_key(&b.params, b.dcp_profile_path.as_deref(), b.lens_profile_override.as_deref()).unwrap(),
        );
    }
    #[test]
    fn tiles_keep_global_pooling_grid_and_outer_image_edges() {
        for (w, h) in [(1, 1), (513, 529), (1151, 1739)] {
            for y in (0..h).step_by(CORE as usize) {
                for x in (0..w).step_by(CORE as usize) {
                    let [l, t, r, b] = tile_bounds(w, h, x, y);
                    assert_eq!(l % 16, 0);
                    assert_eq!(t % 16, 0);
                    assert!(l <= x && t <= y && r >= (x + CORE).min(w) && b >= (y + CORE).min(h));
                    assert!(r - l <= CORE + 2 * HALO && b - t <= CORE + 2 * HALO);
                }
            }
        }
    }
    #[test]
    fn region_and_fit_use_completed_frame_without_another_model_pass() {
        let frame = Frame {
            width: 2,
            height: 2,
            rgba: (0..16).collect(),
            gpu_ms: 0.0,
            mip: 0,
        };
        assert_eq!(
            crop_frame(&frame, 1, 0, 1, 2).rgba,
            vec![4, 5, 6, 7, 12, 13, 14, 15]
        );
        let small = fit_frame(
            frame,
            PreviewOptions {
                max_width: 1,
                max_height: 1,
                neutral_compare: false,
            },
        );
        assert_eq!((small.width, small.height, small.rgba.len()), (1, 1, 4));
    }

    #[test]
    fn exec_order_is_complete_permutation_and_tracks_domain_dependencies() {
        let mut seen = [false; COUNT];
        for &stage in &EXEC_ORDER {
            assert!(stage < COUNT, "stage {stage} out of bounds");
            assert!(!seen[stage], "duplicate stage {stage} in EXEC_ORDER");
            seen[stage] = true;
        }
        assert!(seen.iter().all(|&s| s), "all {COUNT} stages must appear in EXEC_ORDER");

        assert_eq!(EXEC_ORDER[0], StageId::ClothesWrinkleCoarse.index(), "ClothesCoarse must run first");
        for pre_smooth in [
            StageId::FaceBlemishLegacy,
            StageId::FaceMole,
            StageId::BeardStubble,
            StageId::BeardShadow,
            StageId::EyeDarkCircles,
            StageId::EyeBag,
            StageId::CrowFeet,
            StageId::ForeheadWrinkles,
            StageId::FrownWrinkles,
            StageId::NasolabialFolds,
            StageId::MarionetteLines,
            StageId::FaceSkinUnify,
        ] {
            assert!(
                stage_exec_pos(pre_smooth.index()) < stage_exec_pos(StageId::FaceTexturedSmooth.index()),
                "expected {pre_smooth:?} before Textured smoothing in EXEC_ORDER"
            );
        }
        assert!(stage_exec_pos(StageId::FaceTexturedSmooth.index()) < stage_exec_pos(StageId::FaceNeutralGray.index()));
        assert!(stage_exec_pos(StageId::FaceNeutralGray.index()) < stage_exec_pos(StageId::FaceDeoil.index()));

        // Overlapping same-domain pairs MUST cascade in strict anatomical order
        let overlapping_pairs = [
            (StageId::FaceBlemishLegacy.index(), StageId::NasolabialFolds.index()),
            (StageId::NasolabialFolds.index(), StageId::FaceDeoil.index()),
            (StageId::FaceTexturedSmooth.index(), StageId::FaceDeoil.index()),
            (StageId::FaceTexturedSmooth.index(), StageId::FaceNeutralGray.index()),
            (StageId::FaceSkinUnify.index(), StageId::FaceNeutralGray.index()),
            (StageId::FaceSkinUnify.index(), StageId::FaceFeatureLighting.index()),
            (StageId::FaceFeatureLighting.index(), StageId::FaceContourLighting.index()),
            (StageId::BodyBlemish.index(), StageId::BodyBlemishDeep.index()),
            (StageId::BodyBlemish.index(), StageId::BodyNeutralGray.index()),
            (StageId::HandVeins.index(), StageId::HandNeutral.index()),
            (StageId::HandVeins.index(), StageId::BodyBlemish.index()),
            (StageId::BeardStubble.index(), StageId::BeardShadow.index()),
            (StageId::EyeDarkCircles.index(), StageId::EyeBag.index()),
            (StageId::EyeBag.index(), StageId::EyeAegyosalRemove.index()),
            (StageId::TeethBlemish.index(), StageId::TeethEdge.index()),
            (StageId::ClothesWrinkleCoarse.index(), StageId::ClothesWrinkleDetail.index()),
            (StageId::HairSmooth.index(), StageId::HairGloss.index()),
            (StageId::DoubleChin.index(), StageId::NeckWrinkles.index()),
        ];
        for (up, down) in overlapping_pairs {
            assert!(
                stage_exec_pos(up) < stage_exec_pos(down),
                "expected stage {up} before {down} in EXEC_ORDER"
            );
            let s0 = [0.0f32; COUNT];
            let mut s1 = [0.0f32; COUNT];
            s1[up] = 100.0;
            assert_ne!(
                feature_upstream_for_view(&s0, 0.0, down, View::Preview),
                feature_upstream_for_view(&s1, 0.0, down, View::Preview),
                "turning on upstream stage {up} must invalidate downstream stage {down}"
            );
            assert_ne!(
                feature_delta_key("g", &s0, 0.0, down, StageQuality::Exact),
                feature_delta_key("g", &s1, 0.0, down, StageQuality::Exact),
                "feature_delta_key for stage {down} must track upstream stage {up}"
            );
            s1[down] = 100.0;
            assert!(
                has_active_earlier_dep(down, &s1),
                "stage {down} must detect active earlier dep {up}"
            );
            assert!(
                !has_active_earlier_dep(down, &s0),
                "stage {down} must report no active earlier dep when upstream is 0"
            );
        }

        // Independent domains must NOT invalidate each other (including Tiled FaceSkin smoothing!)
        let independent_pairs = [
            (StageId::HairSmooth.index(), StageId::BodyBlemishDeep.index()),
            (StageId::HairSmooth.index(), StageId::FaceTexturedSmooth.index()),
            (StageId::ClothesWrinkleCoarse.index(), StageId::FaceSkinUnify.index()),
            (StageId::ClothesWrinkleCoarse.index(), StageId::FaceNeutralGray.index()),
            (StageId::TeethBlemish.index(), StageId::BodyBlemish.index()),
            (StageId::EyeRedness.index(), StageId::NasolabialFolds.index()),
            (StageId::NasolabialFolds.index(), StageId::BodyBlemishDeep.index()),
        ];
        for (other, target) in independent_pairs {
            let s0 = [0.0f32; COUNT];
            let mut s1 = [0.0f32; COUNT];
            s1[other] = 100.0;
            assert_eq!(
                feature_upstream_for_view(&s0, 0.0, target, View::Preview),
                feature_upstream_for_view(&s1, 0.0, target, View::Preview),
                "independent stage {other} must not invalidate stage {target}"
            );
        }
    }

    #[test]
    fn compose_runs_sparse_deoil_after_tiled_smoothing() -> Result<()> {
        // Tiled Textured blends pixel 0 toward 0.50 before sparse Qyg lowers it by 0.20.
        let mut cache = Cache {
            key: "k".into(),
            geom_key: "g".into(),
            mask_key: "m".into(),
            non_face_l1_key: "nf".into(),
            origin: [0, 0],
            base: Frame {
                width: 2,
                height: 1,
                rgba: vec![230, 230, 230, 255, 128, 128, 128, 255],
                gpu_ms: 0.0,
                mip: 0,
            },
            stages: std::array::from_fn(|_| None),
            features: None,
            skin_masks: [None, None],
            composed_l2: None,
            base_rgb_f32: None,
            roi_inputs: HashMap::new(),
            native_hd_roi_inputs: HashMap::new(),
            roi_masks: HashMap::new(),
        };
        let mut strengths = [0.0f32; COUNT];
        strengths[StageId::FaceDeoil.index()] = 100.0;
        strengths[StageId::FaceTexturedSmooth.index()] = 50.0;
        cache.stages[StageId::FaceDeoil.index()] = Some(Stage::new(
            feature_upstream_for_view(&strengths, 0.0, StageId::FaceDeoil.index(), View::Full),
            StageData::Sparse(vec![SparseDeltaPatch {
                rect: [0, 0, 2, 1],
                delta: vec![-0.20, -0.20, -0.20, 0.0, 0.0, 0.0],
                body_mask: None,
                wocan_mask: None,
                multihead_masks: None,
                high_freq_rgb: None,
            }]),
        ));
        cache.stages[StageId::FaceTexturedSmooth.index()] = Some(Stage::new(
            feature_upstream_for_view(
                &strengths,
                0.0,
                StageId::FaceTexturedSmooth.index(),
                View::Full,
            ),
            StageData::Full(Pixels::Memory(vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5].into())),
        ));
        let out = ensure_composed_l2(
            &mut cache,
            strengths,
            SparseSubParams::default(),
            0.5,
            View::Full,
            true,
        )?;
        // Expected: ((230/255)*0.5 + 0.5*0.5 - 0.20)*255 ≈ 128
        assert!(
            (out[0] as i32 - 128).abs() <= 2,
            "Textured must run BEFORE Qyg (expected ~128, got {})",
            out[0]
        );
        Ok(())
    }

    #[test]
    fn bounded_export_transfer_keeps_cross_tile_clean_neighbors() -> Result<()> {
        let (w, h) = (1024, 64);
        let make = |left: [u8; 4], right: [u8; 4]| Frame { width: w, height: h,
            rgba: (0..w * h).flat_map(|i| if i % w < 512 { left } else { right }).collect(), gpu_ms: 0., mip: 0 };
        let base = make([55, 38, 30, 255], [180, 140, 115, 255]);
        let l2 = make([180, 140, 115, 255], [180, 140, 115, 255]);
        let l3 = make([140, 105, 85, 255], [192, 150, 124, 255]);
        let full = transfer_l3_after_l2(&base, &l2.rgba, [0, 0], crop_frame(&l3, 0, 0, w, h))?;
        for x in [0, 512] {
            let [fx, fy, fw, fh] = render::transfer_region([x, 0, 512, h], [w, h]);
            let b = crop_frame(&base, fx, fy, fw, fh);
            let c = crop_frame(&l2, fx, fy, fw, fh);
            let o = crop_frame(&l3, fx, fy, fw, fh);
            let padded = transfer_l3_after_l2(&b, &c.rgba, [0, 0], o)?;
            let tile = crop_frame(&padded, x - fx, 0, 512, h);
            let expected = crop_frame(&full, x, 0, 512, h);
            let first = tile.rgba.iter().zip(&expected.rgba).position(|(a, b)| a != b);
            assert!(first.is_none(), "F/C/O seam at x={x}, first differing byte {first:?}");
        }
        Ok(())
    }

    #[test]
    fn transfer_l3_after_l2_prevents_blemish_double_lift_white_dots() -> Result<()> {
        // 32x32 uniform warm skin (180, 140, 115) with a dark blemish at center (16,16) = (55, 38, 30).
        let (w, h) = (32u32, 32u32);
        let n = (w * h) as usize;
        let mut l1 = vec![0u8; n * 4];
        let mut l2 = vec![0u8; n * 4];
        let mut l3 = vec![0u8; n * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 4;
                let is_spot = (x as i32 - 16).abs() <= 1 && (y as i32 - 16).abs() <= 1;
                if is_spot {
                    // Raw L1 has dark blemish; L2 cleans it to surrounding skin (180,140,115);
                    // L3 (e.g. skinGlow + slight brightening) ALSO lifts the dark blemish from (55,38,30) -> (140,105,85).
                    l1[i..i + 4].copy_from_slice(&[55, 38, 30, 255]);
                    l2[i..i + 4].copy_from_slice(&[180, 140, 115, 255]);
                    l3[i..i + 4].copy_from_slice(&[140, 105, 85, 255]);
                } else {
                    // Clean surrounding skin gets gentle +10% brightness in L3: (180,140,115) -> (192,150,124).
                    l1[i..i + 4].copy_from_slice(&[180, 140, 115, 255]);
                    l2[i..i + 4].copy_from_slice(&[180, 140, 115, 255]);
                    l3[i..i + 4].copy_from_slice(&[192, 150, 124, 255]);
                }
            }
        }
        let base_frame = Frame {
            width: w,
            height: h,
            rgba: l1,
            gpu_ms: 0.0,
            mip: 0,
        };
        let live_l3 = Frame {
            width: w,
            height: h,
            rgba: l3,
            gpu_ms: 0.0,
            mip: 0,
        };
        let out = transfer_l3_after_l2(&base_frame, &l2, [0, 0], live_l3)?;
        let center = (16 * w as usize + 16) * 4;
        // Without the clean-neighbor guard, center would blow out to ~(255, 255, 255) white dot!
        // With the guard, center seamlessly matches surrounding L3 skin ~(192, 150, 124).
        assert!(
            (out.rgba[center] as i32 - 192).abs() <= 6
                && (out.rgba[center + 1] as i32 - 150).abs() <= 6
                && (out.rgba[center + 2] as i32 - 124).abs() <= 6,
            "center blemish must match surrounding L3 skin (192,150,124) without white overshoot, got {:?}",
            &out.rgba[center..center + 3]
        );
        Ok(())
    }

    #[test]
    fn identical_analysis_install_retains_completed_content() -> Result<()> {
        let analysis=Arc::new(pm_ai::analyzer::PhotoAnalysis {
            context:Default::default(),source_width:1,source_height:1,proxy_width:1,proxy_height:1,person_count:0,
            face_mask_rgba:None,local_tone_bank:None,hat_mask:None,fine_masks:Default::default(),retouch_patches:Vec::new(),slot_faces:[-1;4],
            person_previews:std::array::from_fn(|_|None),face_flows:Vec::new(),face_smooth_flows:Vec::new(),body_slim_flows:Vec::new(),
            body_shaping_materials: Vec::new(),
        });
        let mut session=crate::Session::new(crate::SdkConfig::default())?;
        crate::pipeline::install_analysis(&mut session,analysis.clone())?;
        session.sync.last_geometry_sig=vec![0.25];
        let identical=Arc::new((*analysis).clone());
        crate::pipeline::install_analysis(&mut session,identical.clone())?;
        assert_eq!(session.sync.last_geometry_sig,vec![0.25]);
        assert!(Arc::ptr_eq(session.doc.analysis.as_ref().unwrap(),&identical));
        let mut changed=(*analysis).clone();changed.source_width=2;
        crate::pipeline::install_analysis(&mut session,Arc::new(changed))?;
        assert!(session.sync.last_geometry_sig.is_empty());
        Ok(())
    }

    #[test]
    fn global_makeup_protect_builds_proxy_and_restores_makeup_only() -> Result<()> {
        use pm_ai::analyzer::PhotoAnalysis;

        let (w, h) = (64u32, 64u32);
        let mut bank = vec![0u8; (w * h) as usize * 68];
        // Mark semantic 14 (upper lip) at (32, 46)
        bank[(46 * w as usize + 32) * 68 + 14] = 255;

        let analysis = Arc::new(PhotoAnalysis {
            context: pm_ai::AIContext {
                faces: vec![pm_ai::Face {
                    bbox: [12.0, 10.0, 52.0, 54.0],
                    score: 1.0,
                    kps: [[0.0; 2]; 5],
                    landmarks: Vec::new(),
                    landmarks_194: None,
                    visibility_142: None,
                    pose_euler: None,
                    skin_tone: [0.5; 3],
                    person_id: None,
                    instance_id: None,
                    regions: Some(pm_ai::FaceRegions {
                        eye_l: [24.0, 26.0, 4.0],
                        eye_r: [40.0, 26.0, 4.0],
                        mouth: [26.0, 44.0, 38.0, 48.0],
                    }),
                }],
                ..Default::default()
            },
            source_width: w,
            source_height: h,
            proxy_width: w,
            proxy_height: h,
            person_count: 1,
            local_tone_bank: Some(bank),
            hat_mask: None,
            fine_masks: Default::default(),
            face_mask_rgba: None,
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        });

        let proxy = super::makeup_protect::build_makeup_protect_proxy(&analysis, -1.0);
        // Lip semantic pixel (32, 46) must have high makeup protection (~0.95)
        let lip_mp = proxy[46 * w as usize + 32];
        assert!(lip_mp >= 0.90, "lip must be protected, got {lip_mp}");
        // Upper eyelid eyeshadow halo above left eye (24, 24) must be protected (> 0.6)
        let lid_mp = proxy[24 * w as usize + 24];
        assert!(lid_mp >= 0.60, "eyeshadow lid must be protected, got {lid_mp}");
        // Cheekbone blush oval below outer left eye (~20, 35) must be protected (> 0.4)
        let blush_mp = proxy[35 * w as usize + 20];
        assert!(blush_mp >= 0.40, "cheek blush must be protected, got {blush_mp}");
        // Bare forehead (32, 14) must remain completely unprotected (0.0) so smoothing & deoil run freely!
        let forehead_mp = proxy[14 * w as usize + 32];
        assert!(
            forehead_mp < 0.01,
            "bare forehead must stay unprotected so deoil & smoothing run at full power, got {forehead_mp}"
        );

        // End-to-end global restore pass with makeup_protect enabled
        let mut p = AdjustParams::default();
        p.makeup_protect = 1.0;
        let ctx = features::Context::new(analysis, &p, (w, h))?;
        let n = (w * h) as usize;
        // Original base has vivid coral red [230, 60, 80] everywhere; retouched has flat gray [0.5, 0.5, 0.5]
        let mut base_rgba = vec![0u8; n * 4];
        for px in base_rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[230, 60, 80, 255]);
        }
        let mut rgb = vec![0.5f32; n * 3];
        super::makeup_protect::apply_global_makeup_restore(
            &mut rgb,
            &base_rgba,
            w as usize,
            h as usize,
            &ctx,
        );
        // Lip pixel (32, 46) restored strongly toward 230/255 (~0.88)
        let lip_r = rgb[(46 * w as usize + 32) * 3];
        assert!(lip_r > 0.84, "lip pixel must be restored toward original makeup, got {lip_r}");
        // Bare forehead pixel (32, 14) stays untouched at smoothed 0.50
        let fh_r = rgb[(14 * w as usize + 32) * 3];
        assert!(
            (fh_r - 0.5).abs() < 1e-4,
            "bare forehead must remain smoothed/deoiled without rollback, got {fh_r}"
        );
        Ok(())
    }

    #[test]
    fn multihead_blemish_splits_acne_spot_and_texture_keep() {
        let mk_patch = || SparseDeltaPatch {
            rect: [0, 0, 3, 1],
            delta: vec![0.40; 9],
            body_mask: None,
            wocan_mask: None,
            multihead_masks: Some(vec![
                1.0, 1.0, 0.0, // px0: pure acne
                1.0, 0.0, 1.0, // px1: pure spot
                0.0, 0.0, 0.0, // px2: clean skin
            ]),
            high_freq_rgb: Some(vec![-0.10; 9]),
        };
        let stage_idx = StageId::FaceBlemish.index();

        let mut rgb_a = vec![0.40; 9];
        let sub_a = SparseSubParams { blemish_acne: 1.0, blemish_spot: 0.0, blemish_texture: 0.0, ..SparseSubParams::default() };
        apply_sparse_patches(&mut rgb_a, 3, stage_idx, &[mk_patch()], 100.0, sub_a);
        assert!((rgb_a[0] - 0.80).abs() < 1e-5, "acne pixel must be repaired");
        assert!((rgb_a[3] - 0.40).abs() < 1e-5, "spot pixel must stay untouched when F=0");
        assert!((rgb_a[6] - 0.40).abs() < 1e-5, "clean pixel must stay untouched");

        let mut rgb_f = vec![0.40; 9];
        let sub_f = SparseSubParams { blemish_acne: 0.0, blemish_spot: 1.0, blemish_texture: 0.0, ..SparseSubParams::default() };
        apply_sparse_patches(&mut rgb_f, 3, stage_idx, &[mk_patch()], 100.0, sub_f);
        assert!((rgb_f[0] - 0.40).abs() < 1e-5, "acne pixel must stay untouched when A=0");
        assert!((rgb_f[3] - 0.80).abs() < 1e-5, "spot pixel must be repaired");

        let mut rgb_t = vec![0.40; 9];
        let sub_t = SparseSubParams { blemish_acne: 1.0, blemish_spot: 1.0, blemish_texture: 1.0, ..SparseSubParams::default() };
        apply_sparse_patches(&mut rgb_t, 3, stage_idx, &[mk_patch()], 100.0, sub_t);
        assert!((rgb_t[0] - 0.755).abs() < 1e-5, "texture keep must restore 0.45*hf on repaired acne");
        assert!((rgb_t[3] - 0.755).abs() < 1e-5, "texture keep must restore 0.45*hf on repaired spot");
        assert!((rgb_t[6] - 0.40).abs() < 1e-5, "clean pixel must stay untouched with T=1");
    }

    #[test]
    fn legacy_blemish_routes_independently_to_stage0_when_multihead_present() {
        let dir = std::env::temp_dir().join(format!(
            "pm-legacy-blemish-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("retouch")).unwrap();
        // Dummy model files so batch_model_available sees both Blemish and BlemishMultiHead
        std::fs::write(dir.join("retouch/face_blemish_legacy.onnx"), b"stub").unwrap();
        std::fs::write(dir.join("retouch/face_blemish.onnx"), b"stub").unwrap();

        let p = AdjustParams {
            retouch_blemish: 60.0,
            retouch_blemish_legacy: 80.0,
            ..AdjustParams::default()
        };
        let d = degrees_with_dir(&p, Some(&dir));
        assert_eq!(d[StageId::FaceBlemishLegacy.index()], 80.0);
        assert_eq!(d[StageId::FaceBlemish.index()], 60.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn gpu_compose_matches_cpu_reference_for_full_gpu512_sparse_makeup_and_l3() -> Result<()> {
        use pm_ai::analyzer::PhotoAnalysis;

        let (w, h) = (48u32, 48u32);
        let n = (w * h) as usize;
        let mut bank = vec![0u8; n * 68];
        for y in 6..42usize {
            for x in 6..42usize {
                bank[(y * w as usize + x) * 68 + 3] = 220;
                if (12..36).contains(&y) && (12..36).contains(&x) {
                    bank[(y * w as usize + x) * 68 + 0] = 255;
                }
            }
        }
        for y in 26..34usize {
            for x in 18..30usize {
                bank[(y * w as usize + x) * 68 + 14] = 255;
            }
        }
        let analysis = Arc::new(PhotoAnalysis {
            context: pm_ai::AIContext {
                faces: vec![pm_ai::Face {
                    bbox: [8.0, 6.0, 40.0, 42.0],
                    score: 1.0,
                    kps: [[18.0, 18.0], [30.0, 18.0], [24.0, 24.0], [19.0, 30.0], [29.0, 30.0]],
                    landmarks: Vec::new(),
                    landmarks_194: None,
                    visibility_142: None,
                    pose_euler: None,
                    skin_tone: [0.5; 3],
                    person_id: None,
                    instance_id: None,
                    regions: Some(pm_ai::FaceRegions {
                        eye_l: [18.0, 18.0, 4.0],
                        eye_r: [30.0, 18.0, 4.0],
                        mouth: [18.0, 26.0, 30.0, 34.0],
                    }),
                }],
                ..Default::default()
            },
            source_width: w,
            source_height: h,
            proxy_width: w,
            proxy_height: h,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: Some(bank),
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        });

        let p = AdjustParams {
            retouch_neutral_gray: 65.0,
            retouch_nasolabial_folds: 55.0,
            retouch_nasolabial_folds_left: 40.0,
            retouch_nasolabial_folds_right: 75.0,
            retouch_blemish: 70.0,
            retouch_acne: 80.0,
            retouch_spot: 50.0,
            retouch_blemish_texture: 60.0,
            retouch_double_chin: 50.0,
            retouch_double_chin_fold: 60.0,
            retouch_double_chin_shadow: 45.0,
            makeup_protect: 100.0,
            keep_texture: 50.0,
            ..AdjustParams::default()
        };
        let mut strengths = [0.0f32; COUNT];
        strengths[StageId::FaceBlemish.index()] = p.retouch_blemish;
        strengths[StageId::NasolabialFolds.index()] = p.retouch_nasolabial_folds;
        strengths[StageId::FaceNeutralGray.index()] = p.retouch_neutral_gray;
        strengths[StageId::DoubleChin.index()] = p.retouch_double_chin;
        let sub = SparseSubParams::from_params(&p);

        let mut base_rgba = vec![0u8; n * 4];
        let mut live_l3_rgba = vec![0u8; n * 4];
        let mut ng_ep = vec![0.0f32; n * 3];
        let mut face_skin_mask = vec![0.0f32; n];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = y * w as usize + x;
                let r = (100 + (x * 2) % 90) as u8;
                let g = (85 + (y * 2) % 80) as u8;
                let b = (70 + ((x + y) % 60)) as u8;
                base_rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
                live_l3_rgba[i * 4..i * 4 + 4].copy_from_slice(&[
                    r.saturating_add(12),
                    g.saturating_add(8),
                    b.saturating_add(5),
                    255,
                ]);
                ng_ep[i * 3] = (r as f32 / 255.0 + 0.08).min(1.0);
                ng_ep[i * 3 + 1] = (g as f32 / 255.0 + 0.06).min(1.0);
                ng_ep[i * 3 + 2] = (b as f32 / 255.0 + 0.04).min(1.0);
                if (6..42).contains(&x) && (6..42).contains(&y) {
                    face_skin_mask[i] = 0.85;
                }
            }
        }

        let ctx = features::Context::new(analysis, &p, (w, h))?;
        let flw_roi = ctx.rois(StageId::NasolabialFolds.index())[0].rect;
        let mh_roi = ctx.rois(StageId::FaceBlemish.index())[0].rect;

        let edge = 16usize;
        let en = edge * edge;
        let flw_delta = features::CachedFeatureDelta512 {
            roi_idx: 0,
            edge,
            delta_512: vec![0.07; en * 3].into(),
            mask_512: vec![0.75; en].into(),
            wocan_512: Some((0..en).map(|idx| (idx % edge) as f32 / (edge - 1) as f32).collect()),
            multihead_masks_512: None,
            high_freq_512: None,
        };
        let mh_delta = features::CachedFeatureDelta512 {
            roi_idx: 0,
            edge,
            delta_512: vec![0.09; en * 3].into(),
            mask_512: vec![0.9; en].into(),
            wocan_512: None,
            multihead_masks_512: Some(vec![0.8, 0.7, 0.4].repeat(en).into()),
            high_freq_512: Some(vec![0.03; en * 3].into()),
        };
        let sxb_rect = [12, 28, 36, 40];
        let sxb_n = ((sxb_rect[2] - sxb_rect[0]) * (sxb_rect[3] - sxb_rect[1])) as usize;
        let sxb_patch = SparseDeltaPatch {
            rect: sxb_rect,
            delta: vec![0.05; sxb_n * 3],
            body_mask: Some(vec![0.95; sxb_n]),
            wocan_mask: Some(vec![0.5; sxb_n]),
            multihead_masks: None,
            high_freq_rgb: None,
        };

        let mut stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
        stages[StageId::FaceBlemish.index()] = Some(Stage::new(
            feature_upstream_for_view_mode_sub(
                &strengths,
                sub,
                StageId::FaceBlemish.index(),
                View::Preview,
                true,
            ),
            StageData::Gpu512(Gpu512Batch {
                full_roi_rects: vec![mh_roi],
                deltas: vec![mh_delta],
            }),
        ));
        stages[StageId::NasolabialFolds.index()] = Some(Stage::new(
            feature_upstream_for_view_mode_sub(
                &strengths,
                sub,
                StageId::NasolabialFolds.index(),
                View::Preview,
                true,
            ),
            StageData::Gpu512(Gpu512Batch {
                full_roi_rects: vec![flw_roi],
                deltas: vec![flw_delta],
            }),
        ));
        stages[StageId::FaceNeutralGray.index()] = Some(Stage::new(
            feature_upstream_for_view_mode_sub(
                &strengths,
                sub,
                StageId::FaceNeutralGray.index(),
                View::Preview,
                true,
            ),
            StageData::Full(Pixels::Memory(ng_ep.into())),
        ));
        stages[StageId::DoubleChin.index()] = Some(Stage::new(
            feature_upstream_for_view_mode_sub(
                &strengths,
                sub,
                StageId::DoubleChin.index(),
                View::Preview,
                true,
            ),
            StageData::Sparse(vec![sxb_patch]),
        ));

        let mut cache = Cache {
            key: "gpu-parity-test".into(),
            geom_key: "g".into(),
            mask_key: "m".into(),
            non_face_l1_key: "nf".into(),
            origin: [0, 0],
            base: Frame {
                width: w,
                height: h,
                rgba: base_rgba.clone(),
                gpu_ms: 0.0,
                mip: 0,
            },
            stages,
            features: Some(ctx),
            skin_masks: [None, Some(Pixels::Memory(face_skin_mask.into()))],
            composed_l2: None,
            base_rgb_f32: None,
            roi_inputs: HashMap::new(),
            native_hd_roi_inputs: HashMap::new(),
            roi_masks: HashMap::new(),
        };

        let backend = pm_engine::WgpuBackend::new_with_cache_slot(
            pm_engine::PipelineCacheSlot::Ui,
            None,
        )?;
        let mut makeup_masks = HashMap::new();
        let makeup_assets = gpu_compose::prepare_makeup_protect_assets(
            &mut cache,
            &mut makeup_masks,
            &strengths,
        );
        let live_l3 = Frame {
            width: w,
            height: h,
            rgba: live_l3_rgba.clone(),
            gpu_ms: 0.0,
            mip: 0,
        };
        let gpu_first = gpu_compose::execute_gpu_composite(
            &backend,
            &cache,
            makeup_assets.as_ref(),
            &strengths,
            sub,
            sub.wocan_keep,
            0.5,
            View::Preview,
            true,
            Some(&live_l3),
            [0, 0],
            false,
            [0, 0, w, h],
            None,
        )?;
        // Second call must reuse cached GPU atlases (`host_slices: None`) identically!
        let gpu_cached = gpu_compose::execute_gpu_composite(
            &backend,
            &cache,
            makeup_assets.as_ref(),
            &strengths,
            sub,
            sub.wocan_keep,
            0.5,
            View::Preview,
            true,
            Some(&live_l3),
            [0, 0],
            false,
            [0, 0, w, h],
            None,
        )?;
        assert_eq!(gpu_first.rgba, gpu_cached.rgba);

        let mut gpu_kt_outputs = Vec::new();
        for &kt in &[0.15f32, 0.85f32] {
            assert!(gpu_compose::can_use_gpu_composite(
                Some(&backend),
                &cache,
                &strengths,
                kt
            ));
            let g = gpu_compose::execute_gpu_composite(
                &backend,
                &cache,
                makeup_assets.as_ref(),
                &strengths,
                sub,
                sub.wocan_keep,
                kt,
                View::Preview,
                true,
                Some(&live_l3),
                [0, 0],
                false,
                [0, 0, w, h],
                None,
            )?;
            gpu_kt_outputs.push((kt, g));
        }

        let cancel = CancellationToken::default();
        gpu_compose::materialize_gpu512_stages(&mut cache, &strengths, None, &cancel)?;
        let cpu_l2 = ensure_composed_l2(&mut cache, strengths, sub, 0.5, View::Preview, true)?;
        let cpu_final = transfer_l3_after_l2(
            &cache.base,
            &cpu_l2,
            [0, 0],
            Frame {
                width: w,
                height: h,
                rgba: live_l3_rgba.clone(),
                gpu_ms: 0.0,
                mip: 0,
            },
        )?;

        let mut max_diff = 0i32;
        for (a, b) in gpu_first.rgba.iter().zip(cpu_final.rgba.iter()) {
            max_diff = max_diff.max((*a as i32 - *b as i32).abs());
        }
        assert!(
            max_diff <= 2,
            "GPU retouch compositor max pixel delta {max_diff} exceeds 2 LSB vs CPU reference"
        );
        for (kt, gpu_kt) in gpu_kt_outputs {
            let cpu_l2_kt =
                ensure_composed_l2(&mut cache, strengths, sub, kt, View::Preview, true)?;
            let cpu_kt = transfer_l3_after_l2(
                &cache.base,
                &cpu_l2_kt,
                [0, 0],
                Frame {
                    width: w,
                    height: h,
                    rgba: live_l3_rgba.clone(),
                    gpu_ms: 0.0,
                    mip: 0,
                },
            )?;
            let max_kt_diff = gpu_kt
                .rgba
                .iter()
                .zip(cpu_kt.rgba.iter())
                .map(|(a, b)| (*a as i32 - *b as i32).abs())
                .max()
                .unwrap_or(0);
            assert!(
                max_kt_diff <= 2,
                "GPU keep_texture={kt} max pixel delta {max_kt_diff} exceeds 2 LSB vs CPU reference"
            );
        }
        Ok(())
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn gpu_compose_region_then_preview_sparse_eye_whiten_never_collides_atlas_keys() -> Result<()> {
        let mut strengths = [0.0f32; COUNT];
        strengths[StageId::EyeWhiten.index()] = 100.0;
        let sub = SparseSubParams::default();

        let mk_cache = |tag: &str, bw: u32, bh: u32, rect: [u32; 4], view: View| {
            let pw = rect[2] - rect[0];
            let ph = rect[3] - rect[1];
            let mut stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
            stages[StageId::EyeWhiten.index()] = Some(Stage::new(
                feature_upstream_for_view_mode(&strengths, sub.wocan_keep, StageId::EyeWhiten.index(), view, true),
                StageData::Sparse(vec![SparseDeltaPatch {
                    rect,
                    delta: vec![0.12; (pw as usize) * (ph as usize) * 3],
                    body_mask: None,
                    wocan_mask: None,
                    multihead_masks: None,
                    high_freq_rgb: None,
                }]),
            ));
            Cache {
                key: tag.into(),
                geom_key: format!("g:{bw}x{bh}"),
                mask_key: format!("m:{bw}x{bh}"),
                non_face_l1_key: "nf".into(),
                origin: [0, 0],
                base: Frame {
                    width: bw,
                    height: bh,
                    rgba: vec![120; (bw as usize) * (bh as usize) * 4],
                    gpu_ms: 0.0,
                    mip: 0,
                },
                stages,
                features: None,
                skin_masks: [None, None],
                composed_l2: None,
                base_rgb_f32: None,
                roi_inputs: HashMap::new(),
                native_hd_roi_inputs: HashMap::new(),
                roi_masks: HashMap::new(),
            }
        };

        let reg_cache = mk_cache("reg", 400, 400, [10, 10, 368, 368], View::Region { x: 0, y: 0, width: 400, height: 400 });
        let prev_cache = mk_cache("prev", 256, 256, [10, 10, 115, 115], View::Preview);

        let backend = pm_engine::WgpuBackend::new_with_cache_slot(
            pm_engine::PipelineCacheSlot::Ui,
            None,
        )?;
        let out_reg = gpu_compose::execute_gpu_composite(
            &backend,
            &reg_cache,
            None,
            &strengths,
            sub,
            sub.wocan_keep,
            0.5,
            View::Region { x: 0, y: 0, width: 400, height: 400 },
            true,
            None,
            [0, 0],
            false,
            [0, 0, 400, 400],
            None,
        )?;
        assert_eq!(out_reg.width, 400);
        let out_prev = gpu_compose::execute_gpu_composite(
            &backend,
            &prev_cache,
            None,
            &strengths,
            sub,
            sub.wocan_keep,
            0.5,
            View::Preview,
            true,
            None,
            [0, 0],
            false,
            [0, 0, 256, 256],
            None,
        )?;
        assert_eq!(out_prev.width, 256);
        assert!(out_prev.rgba[(20 * 256 + 20) * 4] > 120);
        Ok(())
    }
