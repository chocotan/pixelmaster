use super::*;
use super::stages::*;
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
            Some(Stage {
                upstream: vec![],
                data: StageData::Full(Pixels::Memory(a)),
            }),
            Some(Stage {
                upstream: vec![50.0],
                data: StageData::Full(Pixels::Memory(b)),
            }),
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
        let first = Some(Stage {
            upstream: vec![],
            data: StageData::Full(Pixels::Memory(vec![0.5; 3])),
        });
        let last = Some(Stage {
            upstream: vec![30.0, 40.0],
            data: StageData::Full(Pixels::Memory(vec![0.5; 3])),
        });
        assert!(stage_matches(&first, &[]));
        assert!(stage_matches(&last, &[30.0, 40.0]));
        assert!(!stage_matches(&last, &[30.0, 41.0]));
        let params = AdjustParams {
            retouch_blemish: 30.0,
            retouch_textured: 40.0,
            retouch_neutral_gray: 50.0,
            ..AdjustParams::default()
        };
        assert_eq!(
            &degrees(&params)[..8],
            &[30.0, 40.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert!(degrees(&params)[8..].iter().all(|&d| d == 0.0));
        assert_eq!(
            &PRESETS[..8],
            &[
                RetouchPreset::Blemish,
                RetouchPreset::Textured,
                RetouchPreset::NeutralGray,
                RetouchPreset::Flw,
                RetouchPreset::FaceSkinUnify,
                RetouchPreset::BodyHLSmooth,
                RetouchPreset::BodyNeutralGray,
                RetouchPreset::EyeHxs,
            ]
        );
        // Verify eye-bag / silkworm-keep & beard screen-blend semantics.
        let eye_beard = AdjustParams {
            retouch_qyd: 80.0,
            retouch_wocan_keep: 100.0,
            retouch_huxu: 50.0,
            retouch_qhq: 50.0,
            retouch_quzhi: 100.0,
            ..AdjustParams::default()
        };
        let d = degrees(&eye_beard);
        assert_eq!(d[10], 100.0); // quzhi switch
        assert_eq!(d[14], 80.0); // qyd
        assert_eq!(d[15], 0.0); // qwc fully suppressed when wocan_keep == 100
        assert!((d[19] - 75.0).abs() < 1e-4); // qhq screen(50, 50) = 75
        assert!((d[20] - 50.0).abs() < 1e-4); // qhz screen(50, 0) = 50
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
            roi_masks: HashMap::new(),
        };
        // L2 retouch lifts blemish at pixel 0 and brightens pixel 2, leaves pixel 1 untouched
        cache.stages[0] = Some(Stage {
            upstream: vec![],
            data: StageData::Full(Pixels::Memory(vec![
                190.0 / 255.0,
                145.0 / 255.0,
                120.0 / 255.0,
                80.0 / 255.0,
                90.0 / 255.0,
                100.0 / 255.0,
                210.0 / 255.0,
                130.0 / 255.0,
                105.0 / 255.0,
            ])),
        });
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
            l1_cache_key(&a.params, a.dcp_profile_path.as_deref()).unwrap(),
            l1_cache_key(&b.params, b.dcp_profile_path.as_deref()).unwrap(),
        );
        assert!(recipe_has_l3_grading(&b, &b.params, false, false, false, false, false).unwrap());
        assert!(!recipe_has_l3_grading(&a, &a.params, false, false, false, false, false).unwrap());

        b.params.face_slim = 25.0;
        assert_ne!(
            l1_cache_key(&a.params, a.dcp_profile_path.as_deref()).unwrap(),
            l1_cache_key(&b.params, b.dcp_profile_path.as_deref()).unwrap(),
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

        // Option A canonical order: Blemish runs first; facial spots/beard/under-eye/wrinkles/deoil
        // run BEFORE Textured/NeutralGray smoothing, followed by FaceSkinUnify -> Wg -> Lk.
        assert_eq!(EXEC_ORDER[0], StageId::Blemish.index(), "Blemish must run first");
        for pre_smooth in [
            StageId::Blemish,
            StageId::Quzhi,
            StageId::Qhz,
            StageId::Qhq,
            StageId::Hyq,
            StageId::Qyd,
            StageId::Yzw,
            StageId::Ttw,
            StageId::Czw,
            StageId::Flw,
            StageId::Mow,
            StageId::Cw,
            StageId::Qyg,
        ] {
            assert!(
                stage_exec_pos(pre_smooth.index()) < stage_exec_pos(StageId::Textured.index()),
                "expected {pre_smooth:?} before Textured smoothing in Option A EXEC_ORDER"
            );
        }
        assert!(stage_exec_pos(StageId::Textured.index()) < stage_exec_pos(StageId::NeutralGray.index()));
        assert!(stage_exec_pos(StageId::NeutralGray.index()) < stage_exec_pos(StageId::FaceSkinUnify.index()));

        // Overlapping same-domain pairs MUST cascade in strict anatomical order
        let overlapping_pairs = [
            (StageId::Blemish.index(), StageId::Flw.index()),
            (StageId::Flw.index(), StageId::Qyg.index()),
            (StageId::Qyg.index(), StageId::Textured.index()),
            (StageId::Textured.index(), StageId::NeutralGray.index()),
            (StageId::NeutralGray.index(), StageId::FaceSkinUnify.index()),
            (StageId::FaceSkinUnify.index(), StageId::Wg.index()),
            (StageId::Wg.index(), StageId::Lk.index()),
            (StageId::BodyBlemish.index(), StageId::BodyBlemishDeep.index()),
            (StageId::BodyBlemish.index(), StageId::BodyHlSmooth.index()),
            (StageId::BodyHlSmooth.index(), StageId::BodyNeutralGray.index()),
            (StageId::HandVeins.index(), StageId::HandNeutral.index()),
            (StageId::BodyBlemish.index(), StageId::HandVeins.index()),
            (StageId::Qhz.index(), StageId::Qhq.index()),
            (StageId::Hyq.index(), StageId::Qyd.index()),
            (StageId::Qyd.index(), StageId::Qwc.index()),
            (StageId::Ycxc.index(), StageId::Ycby.index()),
            (StageId::ClothesCoarse.index(), StageId::ClothesDetail.index()),
            (StageId::HairSmooth.index(), StageId::HairGloss.index()),
            (StageId::Jw.index(), StageId::Sxb.index()),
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
                feature_delta_key("g", &s0, 0.0, down),
                feature_delta_key("g", &s1, 0.0, down),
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
            (StageId::HairSmooth.index(), StageId::Textured.index()),
            (StageId::ClothesCoarse.index(), StageId::FaceSkinUnify.index()),
            (StageId::ClothesCoarse.index(), StageId::NeutralGray.index()),
            (StageId::Ycxc.index(), StageId::BodyBlemish.index()),
            (StageId::EyeHxs.index(), StageId::Flw.index()),
            (StageId::Flw.index(), StageId::BodyBlemishDeep.index()),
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
    fn option_a_compose_runs_sparse_deoil_before_tiled_smoothing() -> Result<()> {
        // 2x1 frame: pixel 0 has oily glare (0.90), pixel 1 untouched (0.50).
        // Sparse Qyg lowers pixel 0 by -0.20 (0.90 -> 0.70); then Tiled Textured blends 50%
        // toward endpoint 0.50 (0.70 -> 0.60). If Textured ran BEFORE Qyg, result would be 0.50!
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
            roi_masks: HashMap::new(),
        };
        let mut strengths = [0.0f32; COUNT];
        strengths[StageId::Qyg.index()] = 100.0;
        strengths[StageId::Textured.index()] = 50.0;
        cache.stages[StageId::Qyg.index()] = Some(Stage {
            upstream: feature_upstream_for_view(&strengths, 0.0, StageId::Qyg.index(), View::Full),
            data: StageData::Sparse(vec![SparseDeltaPatch {
                rect: [0, 0, 2, 1],
                delta: vec![-0.20, -0.20, -0.20, 0.0, 0.0, 0.0],
                body_mask: None,
                wocan_mask: None,
                multihead_masks: None,
                high_freq_rgb: None,
            }]),
        });
        cache.stages[StageId::Textured.index()] = Some(Stage {
            upstream: feature_upstream_for_view(
                &strengths,
                0.0,
                StageId::Textured.index(),
                View::Full,
            ),
            data: StageData::Full(Pixels::Memory(vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5])),
        });
        let out = ensure_composed_l2(
            &mut cache,
            strengths,
            SparseSubParams::default(),
            0.5,
            View::Full,
            true,
        )?;
        // Expected: ((230/255 - 0.20) * 0.5 + 0.5 * 0.5) * 255 ≈ 153
        // Wrong old order would give: ((230/255)*0.5 + 0.5*0.5 - 0.20)*255 ≈ 128
        assert!(
            (out[0] as i32 - 153).abs() <= 2,
            "Textured must run AFTER Qyg in Option A order (expected ~153, got {})",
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
            face_mask_rgba: None,
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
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
        let stage_idx = StageId::BlemishMultiHead.index();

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
