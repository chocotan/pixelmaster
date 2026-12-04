use super::*;
use super::refine::*;
    use super::*;
    fn analysis(w: u32, h: u32) -> Arc<PhotoAnalysis> {
        let mut bank = vec![0; w as usize * h as usize * 68];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = &mut bank[(y * w as usize + x) * 68..][..68];
                if x > w as usize / 4
                    && x < 3 * w as usize / 4
                    && y > h as usize / 8
                    && y < h as usize / 2
                {
                    p[3] = 220;
                    p[12] = 255;
                }
                if x > w as usize / 4
                    && x < 3 * w as usize / 4
                    && y > h as usize / 2
                    && y < 7 * h as usize / 8
                {
                    p[4] = 190;
                }
                for cx in [w as usize * 3 / 8, w as usize * 5 / 8] {
                    if x.abs_diff(cx) < w as usize / 20
                        && y.abs_diff(h as usize / 3) < h as usize / 40
                    {
                        p[15] = 255;
                    }
                    if x.abs_diff(cx) < w as usize / 80
                        && y.abs_diff(h as usize / 3) < h as usize / 60
                    {
                        p[16] = 255;
                    }
                }
            }
        }
        let face = pm_ai::Face {
            bbox: [
                w as f32 / 4.0,
                h as f32 / 8.0,
                3.0 * w as f32 / 4.0,
                h as f32 / 2.0,
            ],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: vec![],
            skin_tone: [0.5; 3],
            person_id: None,
            instance_id: None,
            regions: Some(pm_ai::FaceRegions {
                eye_l: [w as f32 * 3.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                eye_r: [w as f32 * 5.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                mouth: [0.0; 4],
            }),
        };
        Arc::new(PhotoAnalysis {
            context: pm_ai::AIContext {
                faces: vec![face],
                ..Default::default()
            },
            source_width: w,
            source_height: h,
            proxy_width: w,
            proxy_height: h,
            person_count: 1,
            local_tone_bank: Some(bank),
            face_mask_rgba: None,
            retouch_patches: vec![],
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
        })
    }
    #[test]
    fn masks_follow_crop_rotation_flip_and_preserve_iris() -> Result<()> {
        let a = analysis(96, 128);
        let mut p = AdjustParams::default();
        for turn in 0..4 {
            p.crop.quarter_turns = turn;
            for flip in [false, true] {
                p.crop.flip_h = flip;
                let c = Context::new(a.clone(), &p, (384, 512))?;
                let point = c.crop.source_to_output([36.5, 43.5]);
                let (x, y) = (point[0] * 384.0 - 0.5, point[1] * 512.0 - 0.5);
                assert!(c.mask(x, y, 0, 15) > 0.0);
                let roi = Roi {
                    rect: [0, 0, 384, 512],
                    slot: 0,
                    semantic: 15,
                    iris: true,
                    mode: MaskMode::Standard,
                };
                assert_eq!(c.allowed(x, y, roi), 0.0);
                let point = c.crop.source_to_output([28.5, 90.5]);
                assert!(c.mask(point[0] * 384.0 - 0.5, point[1] * 512.0 - 0.5, 0, 4) > 0.0);
            }
        }
        p.active_face = 1.0;
        let c = Context::new(a, &p, (384, 512))?;
        assert!(c.heads.is_empty() && c.eyes.is_empty() && c.bodies.is_empty());
        Ok(())
    }
    #[test]
    #[ignore = "requires local retouch models, CPU worker and GPU ORT"]
    fn actual_features_sdk_preview_region_export_and_cache() -> Result<()> {
        let output = PathBuf::from(std::env::var("PM_FEATURE_SDK_OUTPUT")?);
        fs::create_dir_all(&output)?;
        let (w, h) = (384, 288);
        let input = image::imageops::resize(
            &image::open(std::env::var("PM_RETOUCH_TEST_IMAGE")?)?.to_rgb8(),
            w,
            h,
            image::imageops::FilterType::Triangle,
        );
        let path = output.join("input.png");
        input.save(&path)?;
        let mut config = SdkConfig::from_environment();
        config.backend = Backend::Cpu;
        config.cache_dir = None;
        let mut session = Session::new(config)?;
        session.open(&path)?;
        let a = analysis(w, h);
        install_analysis(&mut session, a.clone())?;
        let full = PreviewOptions {
            max_width: 0,
            max_height: 0,
            neutral_compare: false,
        };
        let base = session.render_preview(&Recipe::default(), full)?;
        let mut results = vec![];
        for i in 3..COUNT {
            let mut recipe = Recipe::default();
            match i {
                3 => recipe.params.retouch_flw = 100.0,
                4 => recipe.params.retouch_face_skin_unify = 100.0,
                5 => recipe.params.retouch_body_hlsmooth = 100.0,
                6 => recipe.params.retouch_body_neutral_gray = 100.0,
                _ => recipe.params.retouch_eye_hxs = 100.0,
            };
            let start = Instant::now();
            let frame = session.render_preview(&recipe, full)?;
            let cold = start.elapsed().as_secs_f64() * 1000.0;
            let c = Context::new(a.clone(), &recipe.params, (w, h))?;
            let mut changed = 0;
            for y in 0..h {
                for x in 0..w {
                    let offset = (y * w + x) as usize * 4;
                    let allowed = c.rois(i).iter().any(|r| {
                        x >= r.rect[0]
                            && x < r.rect[2]
                            && y >= r.rect[1]
                            && y < r.rect[3]
                            && c.allowed(x as f64, y as f64, *r) > 0.0
                    });
                    if !allowed {
                        assert_eq!(
                            &frame.rgba[offset..offset + 4],
                            &base.rgba[offset..offset + 4],
                            "protected pixel {i}:{x},{y}"
                        );
                    }
                    if frame.rgba[offset..offset + 3] != base.rgba[offset..offset + 3] {
                        changed += 1;
                    }
                }
            }
            if i != 7 {
                assert!(changed > 0, "model {} made no change", PRESETS[i].key());
            }
            let model = session.retouch.models[i].as_ref().unwrap();
            assert_eq!(
                model.execution_provider(),
                Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cuda)
            );
            let start = Instant::now();
            let repeat = session.render_preview(&recipe, full)?;
            assert_eq!(repeat.rgba, frame.rgba);
            let warm = start.elapsed().as_secs_f64() * 1000.0;
            let region = session.render_region(&recipe, 90, 60, 170, 130, false)?;
            assert_eq!(
                region.rgba,
                crop_frame(
                    &Frame {
                        width: w,
                        height: h,
                        rgba: frame.rgba.clone(),
                        gpu_ms: 0.0,
                        mip: 0
                    },
                    90,
                    60,
                    170,
                    130
                )
                .rgba
            );
            let exported = output.join(format!("{}.png", PRESETS[i].key()));
            session.export(
                &recipe,
                ExportOptions {
                    path: exported.clone(),
                    format: "png".into(),
                    quality: 100,
                },
            )?;
            assert_eq!(image::open(exported)?.to_rgba8().into_raw(), frame.rgba);
            results.push(serde_json::json!({"preset":PRESETS[i].key(),"cold_ms":cold,"cached_ms":warm,"changed_pixels":changed,"provider":"Cuda","protected_exact":true,"region_export_exact":true}));
        }
        let mut cascade = Recipe::default();
        cascade.params.retouch_blemish = 30.0;
        cascade.params.retouch_textured = 40.0;
        cascade.params.retouch_neutral_gray = 50.0;
        cascade.params.retouch_flw = 60.0;
        cascade.params.retouch_face_skin_unify = 70.0;
        cascade.params.retouch_body_hlsmooth = 80.0;
        cascade.params.retouch_body_neutral_gray = 90.0;
        cascade.params.retouch_eye_hxs = 100.0;
        let all = session.render_preview(&cascade, full)?;
        for (i, stage) in session.retouch.caches[1]
            .as_ref()
            .unwrap()
            .stages
            .iter()
            .enumerate()
        {
            let degs = degrees(&cascade.params);
            if degs[i] != 0.0 {
                assert!(stage_matches(stage, stage_upstream(&degs, i)));
            }
        }
        cascade.params.retouch_eye_hxs = 50.0;
        let strength_changed = session.render_preview(&cascade, full)?;
        assert_eq!((strength_changed.width, strength_changed.height), (w, h));
        let original = session.render_preview(
            &cascade,
            PreviewOptions {
                neutral_compare: true,
                ..full
            },
        )?;
        assert_eq!(original.rgba, base.rgba);
        let mut rotated = cascade.clone();
        rotated.params.crop.quarter_turns = 1;
        let rotated_frame = session.render_preview(&rotated, full)?;
        let rotated_region = session.render_region(&rotated, 50, 80, 130, 170, false)?;
        assert_eq!(
            rotated_region.rgba,
            crop_frame(
                &Frame {
                    width: rotated_frame.width,
                    height: rotated_frame.height,
                    rgba: rotated_frame.rgba,
                    gpu_ms: 0.0,
                    mip: 0
                },
                50,
                80,
                130,
                170
            )
            .rgba
        );
        image::save_buffer(
            output.join("cascade.png"),
            &all.rgba,
            w,
            h,
            image::ColorType::Rgba8,
        )?;
        fs::write(
            output.join("results.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"models":results,"all_eight_cascade":true,"original_exact":true,"rotated_region_exact":true}),
            )?,
        )?;
        Ok(())
    }
    #[test]
    fn features_accept_crop_and_shape_warp() {
        let mut p = AdjustParams::default();
        p.crop.quarter_turns = 1;
        assert!(validate_feature_geometry(&p).is_ok());
        p.long_legs = 20.0;
        p.face_slim = 35.0;
        assert!(validate_feature_geometry(&p).is_ok());
    }
    #[test]
    fn sdk_body_neutral_mix_uses_cached_condition_and_all_degrees() -> Result<()> {
        let masks = [0.0f32, 0.25, 0.75, 1.0];
        let stages = [Some(Stage {
            upstream: vec![],
            data: StageData::Sparse(vec![SparseDeltaPatch {
                rect: [0, 0, 4, 1],
                delta: vec![0.6; 12],
                body_mask: Some(masks.to_vec()),
                wocan_mask: None,
            }]),
        })];
        for degree in 0..=100 {
            let mut source = vec![0.2; 12];
            apply_sparse_stages(&mut source, 4, &stages, &[degree as f32], 0.0, &[], true)?;
            for (i, m) in masks.iter().copied().enumerate() {
                let ratio = if m == 0.0 {
                    0.0
                } else {
                    (2.0 * m * degree as f32 / 100.0).min(1.0) / (2.0 * m).min(1.0)
                };
                assert!((source[i * 3] - (0.2 + 0.6 * ratio)).abs() < 1e-6);
            }
        }
        Ok(())
    }
    #[test]
    fn skin_masks_exclude_lips_teeth_eyes_brows_and_background() -> Result<()> {
        let mut a = (*analysis(96, 128)).clone();
        let mut bank = a.local_tone_bank.clone().unwrap();
        let set_pt = |bank: &mut [u8], x: usize, y: usize, ch: usize, val: u8| {
            bank[(y * 96 + x) * 68 + ch] = val;
        };
        // Inside face skin region (x in 25..71, y in 17..63): place brow (6), lips (8), teeth (9).
        // Outside face/body skin: x = 5, y = 5 is background (all skin channels = 0).
        set_pt(&mut bank, 36, 24, 6, 255); // brow overlapping faceSkin
        set_pt(&mut bank, 48, 52, 8, 255); // lips overlapping faceSkin
        set_pt(&mut bank, 52, 52, 9, 255); // teeth overlapping faceSkin
        a.local_tone_bank = Some(bank);
        let a = Arc::new(a);
        let p = AdjustParams::default();
        let c = Context::new(a, &p, (96, 128))?;
        let [all_skin, face_skin] = c.build_skin_masks(96, 128, -1.0, true, true)?;
        let mut all = vec![0.0f32; 96 * 128];
        let mut face = vec![0.0f32; 96 * 128];
        all_skin.unwrap().read(0, &mut all)?;
        face_skin.unwrap().read(0, &mut face)?;
        let idx = |x: usize, y: usize| y * 96 + x;
        // Cheek (pure faceSkin) stays enabled
        assert!(all[idx(48, 30)] > 0.8);
        assert!(face[idx(48, 30)] > 0.8);
        // Body skin enables all_skin (blemish/textured) but excludes face_skin (neutralGray)
        assert!(all[idx(48, 80)] > 0.7);
        assert_eq!(face[idx(48, 80)], 0.0);
        // Brow, eye/iris, lips, teeth, and background are excluded from both masks
        for (x, y) in [(36, 24), (36, 42), (48, 52), (52, 52), (5, 5)] {
            assert_eq!(all[idx(x, y)], 0.0, "all_skin leaked at ({x},{y})");
            assert_eq!(face[idx(x, y)], 0.0, "face_skin leaked at ({x},{y})");
        }
        let face_roi = Roi {
            rect: [0, 0, 96, 128],
            slot: 0,
            semantic: 3,
            iris: false,
            mode: MaskMode::Standard,
        };
        assert_eq!(c.allowed(48.0, 52.0, face_roi), 0.0);
        assert_eq!(c.allowed(52.0, 52.0, face_roi), 0.0);
        assert_eq!(c.allowed(36.0, 24.0, face_roi), 0.0);
        assert!(c.allowed(48.0, 30.0, face_roi) > 0.8);
        Ok(())
    }
    #[test]
    fn armpit_rois_follow_pose_shoulders_for_furu() -> Result<()> {
        let mut a = (*analysis(200, 300)).clone();
        let mut kps = [[0.0f32; 3]; 17];
        kps[5] = [60.0, 120.0, 0.95];  // left shoulder
        kps[6] = [140.0, 120.0, 0.95]; // right shoulder (shoulder_w = 80)
        kps[11] = [70.0, 220.0, 0.90]; // left hip
        kps[12] = [130.0, 220.0, 0.90];// right hip
        a.context.poses.push(pm_ai::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [40.0, 40.0, 160.0, 280.0],
            score: 0.95,
            keypoints: kps,
            face_index: Some(0),
            reliability: 1.0,
        });
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (200, 300))?;
        let furu_rois = c.rois(23);
        assert_eq!(furu_rois.len(), 2, "expected distinct left & right armpit ROIs");
        // Left armpit centered near (60 + 8 = 68, 120 + 22.4 = 142.4) with radius ~28.8
        let l = furu_rois[0].rect;
        let r = furu_rois[1].rect;
        let lcx = (l[0] + l[2]) as f32 * 0.5;
        let lcy = (l[1] + l[3]) as f32 * 0.5;
        let rcx = (r[0] + r[2]) as f32 * 0.5;
        let rcy = (r[1] + r[3]) as f32 * 0.5;
        assert!((lcx - 68.0).abs() < 3.0 && (lcy - 142.4).abs() < 3.0, "left armpit center ({lcx},{lcy})");
        assert!((rcx - 132.0).abs() < 3.0 && (rcy - 142.4).abs() < 3.0, "right armpit center ({rcx},{rcy})");
        assert!(l[2] - l[0] < 70 && r[2] - r[0] < 70, "armpit ROIs must be tight local crops");
        Ok(())
    }

    #[test]
    fn resampling_preserves_constant_and_pixel_centers() {
        let a = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(bilinear(0.0, 0.0, 2, 2, |x, y| a[y * 2 + x]), 0.0);
        assert_eq!(bilinear(0.5, 0.5, 2, 2, |x, y| a[y * 2 + x]), 1.5);
        assert_eq!(bilinear(-9.0, 9.0, 2, 2, |x, y| a[y * 2 + x]), 2.0);
        assert_eq!(bilinear(0.3, 0.8, 2, 2, |_, _| 0.375), 0.375);
    }

    #[test]
    fn wocan_keep_protects_pretarsal_pixels_while_removing_eyebag() -> Result<()> {
        // 2 pixels: pixel 0 is pretarsal 卧蚕 (wocan=1.0), pixel 1 is lower eye-bag (wocan=0.0)
        let stages = [Some(Stage {
            upstream: vec![],
            data: StageData::Sparse(vec![SparseDeltaPatch {
                rect: [0, 0, 2, 1],
                delta: vec![0.30; 6],
                body_mask: None,
                wocan_mask: Some(vec![1.0, 0.0]),
            }]),
        })];
        let mut src_no_keep = vec![0.40; 6];
        apply_sparse_stages(&mut src_no_keep, 2, &stages, &[100.0], 0.0, &[], true)?;
        assert!((src_no_keep[0] - 0.70).abs() < 1e-5);
        assert!((src_no_keep[3] - 0.70).abs() < 1e-5);

        let mut src_keep = vec![0.40; 6];
        apply_sparse_stages(&mut src_keep, 2, &stages, &[100.0], 1.0, &[], true)?;
        assert!((src_keep[0] - 0.40).abs() < 1e-5, "wocan pixel must stay preserved");
        assert!((src_keep[3] - 0.70).abs() < 1e-5, "lower eyebag pixel must stay removed");
        Ok(())
    }

    #[test]
    fn body_blemish_extracts_separate_connected_component_rois() -> Result<()> {
        let (w, h) = (160u32, 200u32);
        let mut a = (*analysis(w, h)).clone();
        let mut bank = vec![0u8; w as usize * h as usize * 68];
        // Two separated exposed arms: left (x 10..40, y 70..140) and right (x 120..150, y 70..140)
        for y in 70..140 {
            for x in 10..40 {
                bank[(y * w as usize + x) * 68 + 4] = 220;
            }
            for x in 120..150 {
                bank[(y * w as usize + x) * 68 + 4] = 220;
            }
        }
        a.local_tone_bank = Some(bank);
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (w, h))?;
        let rois = c.rois(8);
        assert!(rois.len() >= 2, "expected separate connected-component body blemish ROIs, got {}", rois.len());
        assert!(rois[0].rect[2] - rois[0].rect[0] < 120, "body blemish ROI should be tight local crop");
        Ok(())
    }

    #[test]
    fn strict_mole_landmark_protection_blocks_nostrils_and_eyes() {
        let mut lm = vec![[128.0f32, 128.0f32]; 106];
        // Nose wings & nostrils
        lm[72] = [128.0, 96.0];
        lm[77] = [110.0, 140.0];
        lm[78] = [118.0, 144.0];
        lm[79] = [122.0, 145.0];
        lm[80] = [128.0, 146.0];
        lm[83] = [146.0, 140.0];
        lm[84] = [134.0, 145.0];
        lm[85] = [138.0, 144.0];
        // Left & right eyes
        for i in 33..43 {
            lm[i] = [92.0 + (i - 33) as f32 * 2.0, 96.0 + ((i % 2) as f32) * 8.0];
        }
        for i in 87..97 {
            lm[i] = [148.0 + (i - 87) as f32 * 2.0, 96.0 + ((i % 2) as f32) * 8.0];
        }
        let prot = rasterize_strict_mole_landmark_protection(&lm, 256);
        // Left & right nostrils must be fully protected
        assert!(prot[144 * 256 + 120] > 0.95, "left nostril must be protected");
        assert!(prot[144 * 256 + 136] > 0.95, "right nostril must be protected");
        // Cheek far from organs must remain unprotected (0.0) so real cheek moles are removed
        assert_eq!(prot[165 * 256 + 70], 0.0, "clean cheek skin must allow mole removal");
    }
