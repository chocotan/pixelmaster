use super::*;
use super::stages::*;
    use super::*;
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
            skin_base_rgb: None,
            roi_inputs_upstream: Vec::new(),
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
        let l2 = ensure_composed_l2(&mut cache, strengths, 0.0, &strengths[..3], true)?;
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
        assert!(recipe_has_l3_grading(&b, &b.params, false, false).unwrap());
        assert!(!recipe_has_l3_grading(&a, &a.params, false, false).unwrap());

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
