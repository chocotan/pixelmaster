use super::*;
use crate::retouch::dsp::bilinear;
use crate::retouch::guards::rasterize_strict_mole_landmark_protection;
use crate::retouch::refiners::refine_stage_delta;
use crate::retouch::registry::StageId;

#[test]
fn under_eye_refiner_preserves_signed_high_frequency_bits_and_never_invents_corrections() -> Result<()> {
    let edge = 192;
    let mut a = (*analysis(edge, edge)).clone();
    let mut lm = vec![[96.0, 30.0]; 106];
    for (left, low, right, up, x) in [(35, 33, 39, 40, 56.0), (89, 87, 93, 94, 120.0)] {
        lm[left] = [x - 16.0, 40.0]; lm[right] = [x + 16.0, 40.0];
        lm[low] = [x, 44.0]; lm[up] = [x, 36.0];
    }
    lm[72] = [88.0, 36.0]; lm[80] = [88.0, 70.0];
    a.context.faces[0].landmarks = lm;
    let c = Context::new(Arc::new(a), &AdjustParams::default(), (edge, edge))?;
    let roi = Roi { rect: [0, 0, edge, edge], slot: 0, semantic: 3, iris: false, mode: MaskMode::Standard };
    let edge = edge as usize;
    let original: Vec<_> = (0..edge * edge * 3).map(|i|
        [0.03125, -0.0625, -0.0, f32::from_bits(1), 0.1234567, -0.000001][i % 6]).collect();
    let mut mask = vec![0.01; edge * edge];
    let hole = 54 * edge + 56;
    mask[hole] = 0.0;
    for stage in [StageId::EyeDarkCircles, StageId::EyeBag] {
        assert_eq!(stage.gain().to_bits(), 1.0f32.to_bits());
        let mut previous = None;
        for source in [0.0, 0.4] {
            let input = vec![source; original.len()];
            let mut delta = original.clone();
            let aux = refine_stage_delta(stage, &c, roi, roi.rect, edge, &input, &mask, &mut delta).unwrap();
            for x in [55, 56, 57, 119, 120, 121] {
                for y in 53..58 {
                    let i = y * edge + x;
                    if i == hole { continue; }
                    for channel in 0..3 {
                        assert_eq!(delta[i * 3 + channel].to_bits(), original[i * 3 + channel].to_bits(),
                            "{stage:?}: full safety gate must preserve signed/high-frequency bits at {x},{y}");
                    }
                }
            }
            assert_eq!(&delta[hole * 3..hole * 3 + 3], &[0.0; 3]);
            for (x, y) in [(56, 30), (120, 36), (56, 40), (120, 44), (88, 54), (56, 90)] {
                let p = (y * edge + x) * 3;
                assert_eq!(&delta[p..p + 3], &[0.0; 3], "{stage:?}: anatomical safety");
            }
            assert_eq!(aux[48 * edge + 56], if stage == StageId::EyeDarkCircles { 0.95 } else { 1.0 });
            let bits: Vec<_> = delta.iter().map(|d| d.to_bits()).collect();
            if let Some(previous) = previous { assert_eq!(bits, previous, "source RGB must not add a refiner correction"); }
            previous = Some(bits);
            let mut zero = vec![0.0; original.len()];
            refine_stage_delta(stage, &c, roi, roi.rect, edge, &input, &mask, &mut zero);
            assert!(zero.iter().all(|v| v.to_bits() == 0), "{stage:?}: zero model delta stays exact zero");
        }
    }
    Ok(())
}

#[test]
fn unrelated_roi_families_stay_unprepared_and_body_rois_keep_the_same_order() -> Result<()> {
    let c = Context::new(analysis(96, 128), &AdjustParams::default(), (192, 256))?;
    assert!(c.body_blemish_rois.get().is_none());
    assert!(c.hair_halos.get().is_none());
    assert!(!c.rois(StageId::NasolabialFolds.index()).is_empty());
    assert!(c.body_blemish_rois.get().is_none());
    assert!(c.hair_halos.get().is_none());
    let expected: Vec<_> = (0..4).flat_map(|slot| {
        let rects = c.body_blemish_rois_for_slot(slot);
        if rects.is_empty() {
            c.bodies.iter().filter(|r| r.slot == slot).map(|r| (slot, r.rect)).collect()
        } else { rects.into_iter().map(|rect| (slot, rect)).collect::<Vec<_>>() }
    }).collect();
    let actual: Vec<_> = c.rois(StageId::BodyBlemish.index()).iter().map(|r| (r.slot, r.rect)).collect();
    assert_eq!(actual, expected);
    assert!(c.body_blemish_rois.get().is_some());
    assert!(c.hair_halos.get().is_none());
    let bng: Vec<_> = c.rois(StageId::BodyNeutralGray.index()).iter().map(|r| (r.slot, r.rect)).collect();
    assert!(!bng.is_empty());
    assert!(c.body_macro_rois.get().is_some());
    assert!(c.hair_halos.get().is_none());
    Ok(())
}

#[test]
fn shared_semantic_stencil_matches_scalar_projection_and_protection_bit_for_bit() -> Result<()> {
    let mut a = (*analysis(37, 53)).clone();
    a.local_tone_bank = Some((0..37 * 53 * 68).map(|i| ((i * 47 + i / 68 * 11) % 256) as u8).collect());
    for turn in 0..4 {
        for flip in [false, true] {
            for warp in [false, true] {
                let mut p = AdjustParams { makeup_protect: 1.0, ..Default::default() };
                p.crop.quarter_turns = turn;
                p.crop.flip_h = flip;
                p.distortion = if warp { 25.0 } else { 0.0 };
                p.keystone_v = if warp { -17.0 } else { 0.0 };
                let c = Context::new(Arc::new(a.clone()), &p, (83, 97))?;
                for y in [-3.5, 0.0, 18.7, 55.125, 97.5] {
                    for x in [-4.0, 0.0, 0.125, 29.333, 84.0] {
                        let point = c.semantic_point(x, y);
                        for slot in 0..4 {
                            for semantic in 0..17 {
                                assert_eq!(point.mask(slot, semantic).to_bits(), c.mask(x, y, slot, semantic).to_bits());
                            }
                            assert_eq!(point.protection(slot).to_bits(), c.protection(x, y, slot).to_bits());
                        }
                        assert_eq!(point.makeup_protection().to_bits(), c.makeup_protection(x, y).to_bits());
                    }
                }
            }
        }
    }
    Ok(())
}
    pub(super) fn analysis(w: u32, h: u32) -> Arc<PhotoAnalysis> {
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
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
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
            hat_mask: None,
            fine_masks: Default::default(),
            face_mask_rgba: None,
            retouch_patches: vec![],
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_smooth_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        })
    }
    #[test]
    fn lens_landmarks_and_masks_match_in_nonzero_origin_regions() -> Result<()> {
        let mut a = (*analysis(96, 128)).clone();
        a.context.faces[0].landmarks = vec![[36.0, 43.0]; 106];
        let bank = a.local_tone_bank.clone();
        let a = Arc::new(a);
        let neutral = Context::new(a.clone(), &AdjustParams::default(), (192, 256))?;
        let p = AdjustParams { distortion: 25.0, keystone_h: 15.0, ..Default::default() };
        let mut c = Context::new(a.clone(), &p, (192, 256))?;
        c.origin = [11, 17];
        let uv = c.source_to_output([36.0, 43.0]).unwrap();
        let gx = uv[0] * 192.0;
        let gy = uv[1] * 256.0;
        let rect = [2, 3, 90, 120];
        let roi = Roi { rect, slot: 0, semantic: 15, iris: false, mode: MaskMode::Standard };
        let lm = crate::retouch::guards::face_landmarks_in_roi(&c, roi, rect, 64).unwrap();
        assert!((lm[0][0] as f64 - (gx-13.0)*64.0/88.0).abs() < 0.001);
        assert!((lm[0][1] as f64 - (gy-20.0)*64.0/117.0).abs() < 0.001);
        let expected = neutral.mask(36.5*2.0-0.5, 43.5*2.0-0.5, 0, 15);
        assert!((c.mask(gx-0.5, gy-0.5, 0, 15)-expected).abs() < 0.001);
        assert_eq!(a.local_tone_bank, bank, "source bank must remain immutable");
        assert!(c.geometry.project_source_rect([0.0, 0.0, 96.0, 128.0])?.is_some());
        Ok(())
    }

    #[test]
    fn lens_signs_and_folded_combinations_keep_source_masks_and_rois_aligned() -> Result<()> {
        use super::mask_cache::build_roi_mask_with_gate;
        let a = analysis(96,128);
        let original_bank = a.local_tone_bank.clone();
        for (kd,kv,kh) in [(-50.0,0.0,0.0), (50.0,0.0,0.0), (0.0,-50.0,0.0),
            (0.0,50.0,0.0), (0.0,0.0,-50.0), (0.0,0.0,50.0), (50.0,50.0,50.0), (0.0,0.0,0.0)] {
            let p = AdjustParams { distortion: kd, keystone_v: kv, keystone_h: kh, ..Default::default() };
            let c = Context::new(a.clone(), &p, (192,256))?;
            let rect = c.project([24.0,64.0,73.0,113.0],1.0).expect("body is visible");
            for y in 0..256 {
                for x in 0..192 {
                    let source = c.output_to_warped_source(x as f64,y as f64);
                    if source[0] >= 24.0 && source[0] <= 73.0 && source[1] >= 64.0 && source[1] <= 113.0 {
                        assert!(x >= rect[0] && x < rect[2] && y >= rect[1] && y < rect[3],
                            "{kd},{kv},{kh}: mapped pixel {x},{y} absent from ROI {rect:?}");
                    }
                }
            }
            let roi = Roi { rect: [0,0,192,256], slot: 0, semantic: 4, iris: false, mode: MaskMode::IncludeLips };
            let cached = build_roi_mask_with_gate(&c,roi,roi.rect,32,true,&|| Ok(()))?;
            for y in 0..32 {
                for x in 0..32 {
                    let px = (x as f64+0.5)*192.0/32.0-0.5;
                    let py = (y as f64+0.5)*256.0/32.0-0.5;
                    let source = c.geometry.output_to_source_boundary([(px+0.5)/192.0,(py+0.5)/256.0]);
                    let expected = bilinear(source[0]-0.5,source[1]-0.5,96,128,|sx,sy| {
                        a.local_tone_bank.as_ref().unwrap()[(sy*96+sx)*68+4] as f32/255.0
                    });
                    assert_eq!(cached.mask_512.pixels()[y*32+x].to_bits(),expected.to_bits(),
                        "{kd},{kv},{kh}: SourceMask pixel {x},{y}");
                }
            }
            assert_eq!(a.local_tone_bank,original_bank);
            assert_eq!((p.distortion,p.keystone_v,p.keystone_h),(kd,kv,kh));
        }
        Ok(())
    }

    #[test]
    fn lens_full_signed_domain_keeps_unique_landmarks_and_anatomical_protection() -> Result<()> {
        use super::mask_cache::build_roi_mask_with_gate;
        let a = analysis(96,128);
        for signed in -100..=100 {
            let p = AdjustParams { distortion: signed as f32, keystone_v: 50.0, keystone_h: 50.0, ..Default::default() };
            let geometry = crate::masks::OutputToSourceMapper::new(&a,&p)?;
            for uv in [[0.0,0.0],[0.0,1.0],[0.5,0.5],[0.89,0.89],[1.0,0.0],[1.0,1.0]] {
                let source = geometry.output_to_source_boundary(uv);
                let (u,v) = geometry.source_to_output_norm(source[0] as f32,source[1] as f32)?;
                assert!((u as f64-uv[0]).abs()*96.0 < 0.02,"{signed}: {uv:?}");
                assert!((v as f64-uv[1]).abs()*128.0 < 0.02,"{signed}: {uv:?}");
            }
            if signed % 50 != 0 { continue; }
            let point = geometry.output_to_source_boundary([0.89,0.89]);
            let mut face = (*a).clone();
            face.context.faces[0].landmarks = vec![[point[0] as f32-0.5,point[1] as f32-0.5];106];
            let c = Context::new(Arc::new(face),&p,(192,256))?;
            let roi = Roi { rect: [0,0,192,256], slot: 0, semantic: 3, iris: false, mode: MaskMode::Standard };
            let semantic = build_roi_mask_with_gate(&c,roi,roi.rect,32,false,&|| Ok(()))?;
            assert!(semantic.mask_512.pixels().iter().any(|v| *v > 0.0));
            let protected = build_roi_mask_with_gate(&c,Roi { mode: MaskMode::StrictMole,..roi },roi.rect,32,false,&|| Ok(()))?;
            let uv = c.source_to_output([point[0]-0.5,point[1]-0.5]).expect("landmark has one visible preimage");
            assert!((uv[0]-0.89).abs()*192.0 < 0.02);
            assert!((uv[1]-0.89).abs()*256.0 < 0.02);
            let mapped = [uv[0]*192.0-0.5,uv[1]*256.0-0.5];
            assert_eq!(c.allowed(mapped[0],mapped[1],Roi { mode: MaskMode::StrictMole,..roi }),0.0);
            assert!(semantic.mask_512.pixels().iter().zip(protected.mask_512.pixels()).any(|(a,b)| a > b),
                "{signed}: anatomical protection must remove mask coverage");
        }
        Ok(())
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
        for stage in [StageId::EyeDarkCircles, StageId::EyeBag] {
            assert!(c.rois(stage.index()).is_empty(), "under-eye corrections cannot target another person");
        }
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
        let mut config = SdkConfig::from_environment()?;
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
        for i in StageId::NasolabialFolds.index()..=StageId::EyeRedness.index() {
            let mut recipe = Recipe::default();
            match StageId::from_index(i).unwrap() {
                StageId::NasolabialFolds => recipe.params.retouch_nasolabial_folds = 100.0,
                StageId::FaceSkinUnify => recipe.params.retouch_face_skin_unify = 100.0,
                StageId::BodyNeutralGray => recipe.params.retouch_body_neutral_gray = 100.0,
                StageId::EyeRedness => recipe.params.retouch_eye_redness = 100.0,
                _ => unreachable!(),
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
            if i != StageId::EyeRedness.index() {
                assert!(changed > 0, "model {} made no change", PRESETS[i].key());
            }
            assert_eq!(
                session.retouch.models[i].lock().unwrap().as_ref().unwrap().execution_provider(),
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
                    ..Default::default()
                },
            )?;
            assert_eq!(image::open(exported)?.to_rgba8().into_raw(), frame.rgba);
            results.push(serde_json::json!({"preset":PRESETS[i].key(),"cold_ms":cold,"cached_ms":warm,"changed_pixels":changed,"provider":"Cuda","protected_exact":true,"region_export_exact":true}));
        }
        let mut cascade = Recipe::default();
        cascade.params.retouch_blemish = 30.0;
        cascade.params.retouch_textured_smooth = 40.0;
        cascade.params.retouch_neutral_gray = 50.0;
        cascade.params.retouch_nasolabial_folds = 60.0;
        cascade.params.retouch_face_skin_unify = 70.0;
        cascade.params.retouch_body_hlsmooth = 80.0;
        cascade.params.retouch_body_neutral_gray = 90.0;
        cascade.params.retouch_eye_redness = 100.0;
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
                let expected = feature_upstream_for_view(&degs, 0.0, i, View::Full);
                assert!(stage_matches(stage, &expected));
            }
        }
        cascade.params.retouch_eye_redness = 50.0;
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
        let patches = [SparseDeltaPatch {
            rect: [0, 0, 4, 1],
            delta: vec![0.6; 12],
            body_mask: Some(masks.to_vec()),
            wocan_mask: None,
            multihead_masks: None,
            high_freq_rgb: None,
        }];
        for degree in 0..=100 {
            let mut source = vec![0.2; 12];
            apply_sparse_patches(
                &mut source, 4, StageId::BodyNeutralGray.index(), &patches,
                degree as f32, SparseSubParams::default(),
            );
            for (i, m) in masks.iter().copied().enumerate() {
                let ratio = if m == 0.0 { 0.0 } else { degree as f32 / 100.0 };
                assert!((source[i * 3] - (0.2 + 0.6 * ratio)).abs() < 1e-5);
            }
            if degree == 50 {
                assert!((source[3 * 3] - 0.5).abs() < 1e-5, "degree=50 must scale linearly at mask=1");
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
        let furu_rois = c.rois(StageId::ArmpitFold.index());
        assert_eq!(furu_rois.len(), 2, "expected distinct left & right armpit ROIs");
        // Left armpit centered near (60 + 6.4 = 66.4, 120 + 27.2 = 147.2) with radius ~22.4
        let l = furu_rois[0].rect;
        let r = furu_rois[1].rect;
        let lcx = (l[0] + l[2]) as f32 * 0.5;
        let lcy = (l[1] + l[3]) as f32 * 0.5;
        let rcx = (r[0] + r[2]) as f32 * 0.5;
        let rcy = (r[1] + r[3]) as f32 * 0.5;
        assert!((lcx - 66.4).abs() < 3.0 && (lcy - 147.2).abs() < 3.0, "left armpit center ({lcx},{lcy})");
        assert!((rcx - 133.6).abs() < 3.0 && (rcy - 147.2).abs() < 3.0, "right armpit center ({rcx},{rcy})");
        assert!(l[2] - l[0] < 60 && r[2] - r[0] < 60, "armpit ROIs must be tight local crops");

        // Side-profile pose where 2D shoulder width collapses (`sh_w = 10`) must fall back to
        // torso scale instead of collapsing onto the upper shoulder strap.
        let mut a_side = (*analysis(200, 300)).clone();
        let mut kps_side = [[0.0f32; 3]; 17];
        kps_side[5] = [95.0, 100.0, 0.95];
        kps_side[6] = [105.0, 100.0, 0.95]; // collapsed 2D sh_w = 10
        kps_side[11] = [100.0, 220.0, 0.90]; // torso_h = 120 -> ref_scale ~79.2
        kps_side[12] = [100.0, 220.0, 0.90];
        a_side.context.poses.push(pm_ai::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [60.0, 40.0, 140.0, 280.0],
            score: 0.95,
            keypoints: kps_side,
            face_index: Some(0),
            reliability: 1.0,
        });
        let c_side = Context::new(Arc::new(a_side), &AdjustParams::default(), (200, 300))?;
        let side_rois = c_side.rois(StageId::ArmpitFold.index());
        assert_eq!(side_rois.len(), 1, "side-profile pose should emit 1 merged armpit ROI");
        let sr = side_rois[0].rect;
        let scy = (sr[1] + sr[3]) as f32 * 0.5;
        assert!(scy > 122.0 && scy < 138.0, "side-profile armpit ROI must drop below shoulder (scy={scy})");
        assert!(sr[2] - sr[0] >= 40, "side-profile armpit ROI must not collapse to tiny shoulder box");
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
        let stages = [Some(Stage::new(
            vec![],
            StageData::Sparse(vec![SparseDeltaPatch {
                rect: [0, 0, 2, 1],
                delta: vec![0.30; 6],
                body_mask: None,
                wocan_mask: Some(vec![1.0, 0.0]),
                multihead_masks: None,
                high_freq_rgb: None,
            }]),
        ))];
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
        let rois = c.rois(StageId::BodyBlemish.index());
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

    #[test]
    fn hair_gray_preserves_warm_sunlit_rim_light_and_darkens_achromatic_gray() -> Result<()> {
        let c = Context::new(analysis(96, 128), &AdjustParams::default(), (96, 128))?;
        let roi = Roi {
            rect: [0, 0, 64, 64],
            slot: 0,
            semantic: 5,
            iris: false,
            mode: MaskMode::Standard,
        };
        let edge = 16usize;
        let mut input = vec![0.0f32; edge * edge * 3];
        let mask = vec![1.0f32; edge * edge];
        let mut delta = vec![-0.30f32; edge * edge * 3];
        for i in 0..edge * edge {
            let p = i * 3;
            if i == 0 {
                // Warm golden sunlit hair rim-light (high sat, R > B)
                input[p] = 0.92;
                input[p + 1] = 0.68;
                input[p + 2] = 0.32;
            } else if i == 1 {
                // True achromatic silver/white hair strand
                input[p] = 0.86;
                input[p + 1] = 0.86;
                input[p + 2] = 0.87;
            } else {
                // Surrounding dark natural hair (3% dark tail b < 93)
                input[p] = 0.12;
                input[p + 1] = 0.11;
                input[p + 2] = 0.11;
            }
        }
        refine_stage_delta(StageId::HairGray, &c, roi, roi.rect, edge, &input, &mask, &mut delta);
        // Warm sunlit rim-light darkening must be suppressed (< 5% residual)
        assert!(delta[0].abs() < 0.015, "warm sunlit hair must not be darkened: {}", delta[0]);
        // True neutral gray/white strand must retain > 90% darkening
        assert!(delta[3] < -0.27, "achromatic gray hair must remain darkened: {}", delta[3]);
        Ok(())
    }

    #[test]
    fn qyg_deoil_passes_neural_delta_without_post_processing_attenuation() -> Result<()> {
        let c = Context::new(analysis(96, 128), &AdjustParams::default(), (96, 128))?;
        let roi = Roi {
            rect: [0, 0, 64, 64],
            slot: 0,
            semantic: 3,
            iris: false,
            mode: MaskMode::Standard,
        };
        let edge = 64usize;
        let input = vec![0.78f32; edge * edge * 3];
        let mask = vec![1.0f32; edge * edge];
        let mut delta = vec![0.0f32; edge * edge * 3];
        for p in delta.chunks_exact_mut(3) {
            p[0] = -0.05;
            p[1] = -0.05;
            p[2] = -0.05;
        }
        let aux = refine_stage_delta(StageId::FaceDeoil, &c, roi, roi.rect, edge, &input, &mask, &mut delta);
        assert!(aux.is_none());
        let mid = 32 * edge * 3;
        assert!((delta[mid] + 0.05).abs() < 1e-6);
        assert!((delta[mid + 1] + 0.05).abs() < 1e-6);
        assert!((delta[mid + 2] + 0.05).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn body_neutral_gray_uses_exposed_body_rois_and_preserves_identity() -> Result<()> {
        let (w, h) = (160u32, 200u32);
        let mut a = (*analysis(w, h)).clone();
        let mut bank = vec![0u8; w as usize * h as usize * 68];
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
        assert!(!c.rois(StageId::BodyNeutralGray.index()).is_empty(), "body_neutral_gray must emit macro body ROI");

        // A zero model delta is an identity endpoint, including on visibly uneven skin.
        let edge = 48usize;
        let mut input = vec![0.0f32; edge * edge * 3];
        let mask = vec![1.0f32; edge * edge];
        let mut delta = vec![0.0f32; edge * edge * 3];
        for y in 0..edge {
            for x in 0..edge {
                let p = (y * edge + x) * 3;
                let blotch = (x as f32 - 24.0).hypot(y as f32 - 24.0) < 6.0;
                input[p] = if blotch { 0.45 } else { 0.72 };
                input[p + 1] = if blotch { 0.36 } else { 0.62 };
                input[p + 2] = if blotch { 0.32 } else { 0.56 };
            }
        }
        let roi = c.rois(StageId::BodyNeutralGray.index())[0];
        refine_stage_delta(StageId::BodyNeutralGray, &c, roi, roi.rect, edge, &input, &mask, &mut delta);
        assert!(delta.iter().all(|&d| d == 0.0), "identity endpoint must not synthesize tonal leveling");
        Ok(())
    }

    #[test]
    fn keep_texture_modulates_neutral_gray_high_frequency_detail_and_preview_dims_match() {
        let (w, h) = (16usize, 16usize);
        let n = w * h;
        let mut base_rgba = vec![0u8; n * 4];
        for y in 0..h {
            for x in 0..w {
                let v = if (x + y) % 2 == 0 { 190u8 } else { 150u8 };
                let o = (y * w + x) * 4;
                base_rgba[o] = v;
                base_rgba[o + 1] = v;
                base_rgba[o + 2] = v;
                base_rgba[o + 3] = 255;
            }
        }
        let smooth_rgb = vec![170.0 / 255.0; n * 3];
        let mask = vec![1.0f32; n];

        // keep_texture = 0.5 (default 50) is exact identity
        let mut at50 = smooth_rgb.clone();
        apply_neutral_gray_keep_texture(&mut at50, &base_rgba, Some(&mask), w, h, 100.0, 0.5);
        assert_eq!(at50, smooth_rgb);

        // keep_texture = 1.0 (100) restores pore high-frequency contrast from base
        let mut at100 = smooth_rgb.clone();
        apply_neutral_gray_keep_texture(&mut at100, &base_rgba, Some(&mask), w, h, 100.0, 1.0);
        let c0 = (8 * w + 8) * 3;
        let c1 = (8 * w + 9) * 3;
        assert!(
            (at100[c0] - at100[c1]).abs() > 0.04,
            "keep_texture=100 must restore high-frequency texture on NeutralGray"
        );

        // Preview dimension parity: both the GPU and AI retouch use `preview_dimensions`
        for (ow, oh) in [(4688, 7028), (6000, 4000), (4032, 3024)] {
            let opts = PreviewOptions {
                max_width: 900,
                max_height: 900,
                neutral_compare: false,
            };
            let (tw, th) = preview_dimensions(ow, oh, opts);
            let dummy = Frame {
                width: 1366,
                height: 2048,
                rgba: vec![0; 1366 * 2048 * 4],
                gpu_ms: 0.0,
                mip: 0,
            };
            let fitted = fit_frame_to(dummy, tw, th);
            assert_eq!((fitted.width, fitted.height), (tw, th));
        }

        // l1_params must not include retouch_double_chin / retouch_double_chin_fold
        let mut a = AdjustParams::default();
        let mut b = AdjustParams::default();
        b.retouch_double_chin = 100.0;
        b.retouch_double_chin_fold = 80.0;
        a.retouch_double_chin = 0.0;
        assert_eq!(
            serde_json::to_string(&l1_params(&a)).unwrap(),
            serde_json::to_string(&l1_params(&b)).unwrap()
        );
    }

    #[test]
    fn skin_masks_follow_face_slim_warp_field() -> Result<()> {
        let mut a = (*analysis(96, 128)).clone();
        // Attach a synthetic neural face-slim flow shifting left cheek inward by 6px
        let tpl = [
            [97.0, 120.5],
            [159.0, 120.5],
            [128.0, 159.0],
            [100.8, 185.0],
            [155.2, 185.0],
        ];
        let kps = [[36.0, 36.0], [60.0, 36.0], [48.0, 46.0], [40.0, 54.0], [56.0, 54.0]];
        a.context.faces[0].kps = kps;
        let (m, rot) = pm_ai::face_flow::fit_similarity_2d(&kps, &tpl).unwrap();
        let sz = pm_ai::face_flow::FLOW_SIZE as usize;
        let mut primary = vec![0.0f32; sz * sz * 2];
        for y in 0..sz {
            for x in 0..sz {
                if x < 128 {
                    primary[(y * sz + x) * 2] = -18.0; // backward left shift pulls left cheek inward (right)
                }
            }
        }
        a.face_smooth_flows = vec![Some(pm_ai::face_flow::FaceFlowField {
            width: pm_ai::face_flow::FLOW_SIZE,
            height: pm_ai::face_flow::FLOW_SIZE,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: primary,
            subtle_xy: Vec::new(),
        })];
        let a = Arc::new(a);
        let p0 = AdjustParams::default();
        let mut p1 = AdjustParams::default();
        p1.face_fluency = 100.0;
        let c0 = Context::new(a.clone(), &p0, (96, 128))?;
        let c1 = Context::new(a, &p1, (96, 128))?;
        let [_, m0] = c0.build_skin_masks(96, 128, -1.0, false, true)?;
        let [_, m1] = c1.build_skin_masks(96, 128, -1.0, false, true)?;
        let mut v0 = vec![0.0f32; 96 * 128];
        let mut v1 = vec![0.0f32; 96 * 128];
        m0.unwrap().read(0, &mut v0)?;
        m1.unwrap().read(0, &mut v1)?;
        // Right at the original left cheek edge (x=26, y=40), slimming pulls background inward,
        // so the warped skin mask must drop significantly compared to the unwarped mask.
        let idx = 40 * 96 + 26;
        assert!(v0[idx] > 0.8, "unwarped left cheek edge should be skin: {}", v0[idx]);
        assert!(
            v1[idx] < v0[idx] - 0.3,
            "warped L2 skin mask must shrink inward with face_slim: v0={} v1={}",
            v0[idx],
            v1[idx]
        );
        Ok(())
    }

    #[test]
    fn body_refiners_preserve_neural_delta_without_washout_and_taper_seam() -> Result<()> {
        let mut a = (*analysis(96, 128)).clone();
        // Add an intermediate AllFace[12] transition band overlapping BodySkin[4] at y=65..70
        let mut bank = a.local_tone_bank.clone().unwrap();
        for y in 65..70usize {
            for x in 30..65usize {
                bank[(y * 96 + x) * 68 + 12] = 100; // ~0.39 soft AllFace seam
                bank[(y * 96 + x) * 68 + 4] = 200;
            }
        }
        a.local_tone_bank = Some(bank);
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (96, 128))?;

        let mut roi = c.rois(StageId::BodyNeutralGray.index())[0];
        let edge = 48usize;
        let input = vec![0.5f32; edge * edge * 3];
        let mut mask = vec![0.0f32; edge * edge];
        let mut delta = vec![0.0f32; edge * edge * 3];
        for y in 8..40 {
            for x in 8..40 {
                let i = y * edge + x;
                mask[i] = 1.0;
                // Distinct crisp positive pattern from ONNX (alternating texture that blur would wash out)
                let v = if (x + y) % 2 == 0 { 0.08 } else { 0.02 };
                delta[i * 3] = v;
                delta[i * 3 + 1] = v;
                delta[i * 3 + 2] = v;
            }
        }
        let nn_orig = delta.clone();
        refine_stage_delta(StageId::BodyNeutralGray, &c, roi, roi.rect, edge, &input, &mask, &mut delta);
        let p_even = (20 * edge + 20) * 3;
        let p_odd = (20 * edge + 21) * 3;
        assert!(
            (delta[p_even] - nn_orig[p_even]).abs() < 1e-4 && (delta[p_odd] - nn_orig[p_odd]).abs() < 1e-4,
            "BodyNeutralGrayRefiner must preserve neural delta detail without r=16 washout: even={} odd={}",
            delta[p_even],
            delta[p_odd]
        );
        assert_eq!(delta[0], 0.0, "outside mask must remain zero");

        // Verify soft AllFace[12] tapers BodySkin[4] smoothly instead of binary zero cliff
        roi.semantic = 4;
        let soft_seam = c.allowed(48.0, 67.0, roi);
        let full_face = c.allowed(48.0, 30.0, roi);
        assert!(
            soft_seam > 0.10 && soft_seam < 0.70,
            "BodySkin along soft AllFace boundary must taper smoothly, got {soft_seam}"
        );
        assert_eq!(full_face, 0.0, "solid face must exclude BodySkin");
        Ok(())
    }

    #[test]
    fn body_blemish_rois_retain_more_than_four_components() -> Result<()> {
        let mut a = (*analysis(200, 200)).clone();
        let mut bank = vec![0u8; 200 * 200 * 68];
        // Place 6 disjoint body skin components (>= min_area = 26 px)
        for comp in 0..6usize {
            let x0 = 10 + (comp % 3) * 60;
            let y0 = 15 + (comp / 3) * 90;
            for y in y0..(y0 + 18) {
                for x in x0..(x0 + 18) {
                    let p = &mut bank[(y * 200 + x) * 68..][..68];
                    p[0] = 255;
                    p[4] = 240;
                }
            }
        }
        a.local_tone_bank = Some(bank);
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (200, 200))?;
        let rois = c.rois(StageId::BodyBlemish.index());
        assert!(
            rois.len() >= 6,
            "multi-limb portraits must retain 5+ body skin ROIs instead of truncating to 4, got {}",
            rois.len()
        );
        Ok(())
    }

    pub(super) fn synthetic_cache(
        w: u32,
        h: u32,
        context: Context,
        rgba_pixel: [u8; 4],
    ) -> crate::retouch::Cache {
        crate::retouch::Cache {
            key: "test".into(),
            geom_key: "geom".into(),
            mask_key: "mask".into(),
            non_face_l1_key: "non-face".into(),
            origin: [0, 0],
            base_id: crate::retouch::next_retouch_buffer_id(),
            base: crate::Frame {
                width: w,
                height: h,
                rgba: rgba_pixel
                    .iter()
                    .copied()
                    .cycle()
                    .take(w as usize * h as usize * 4)
                    .collect(),
                gpu_ms: 0.0,
                mip: 0,
            },
            stages: std::array::from_fn(|_| None),
            features: Some(context),
            skin_masks: [None, None],
            composed_l2_id: 0,
            composed_l2: None,
            composed_l2_prefix: None,
            base_rgb_f32: None,
            roi_inputs: std::collections::HashMap::new(),
            native_hd_roi_inputs: std::collections::HashMap::new(),
            roi_masks: std::collections::HashMap::new(),
        }
    }

    #[test]
    #[ignore = "manual synthetic CPU-only ROI preparation/projection probe; no image or ORT benchmark"]
    fn hair_cpu_preparation_probe() -> Result<()> {
        use sha2::{Digest, Sha256};
        let mut records = Vec::new();
        for (w, h) in [(1202u32, 794u32), (2404, 1588)] {
            for stage in [StageId::HairFlyaway, StageId::HairStrand] {
                let mut a = (*analysis(120, 160)).clone();
                let mut bank = vec![0u8; 120 * 160 * 68];
                for y in 0..160usize {
                    for x in 0..120usize {
                        let p = &mut bank[(y * 120 + x) * 68..][..68];
                        if (18..100).contains(&x) && (8..148).contains(&y) {
                            p[0] = 255;
                            p[5] = 210 + ((x + y) % 46) as u8;
                        }
                        if (40..80).contains(&x) && (22..65).contains(&y) {
                            p[3] = 220;
                            p[12] = 255;
                            p[5] = 0;
                        }
                        if (30..78).contains(&x) && (100..145).contains(&y) { p[1] = 255; }
                        if (86..105).contains(&x) && (85..135).contains(&y) { p[17] = 255; }
                    }
                }
                a.source_width = 1200;
                a.source_height = 1600;
                a.context.faces[0].bbox = [400.0, 220.0, 800.0, 650.0];
                a.local_tone_bank = Some(bank);
                let context = Context::new(Arc::new(a), &AdjustParams::default(), (w, h))?;
                let rois = context.rois(stage.index()).to_vec();
                assert!(rois.len() > 1);
                assert!(!super::delta::can_use_gpu512_for_stage(stage.index(), &rois, [0, 0], w, h, false));
                let mut cache = synthetic_cache(w, h, context, [128, 128, 128, 255]);
                cache.base_rgb_f32 = Some((0..w as usize * h as usize * 3)
                    .map(|i| ((i * 13 + 29) % 251) as f32 / 255.0).collect());
                let mut raw: HashMap<u64, Vec<f32>> = rois.iter().enumerate().map(|(i, _)| {
                    (super::delta::wrinkle_roi_key(17, i), (0..512 * 512 * 3)
                        .map(|p| ((p * 7 + i * 19) % 61) as f32 / 1024.0 - 0.03125).collect())
                }).collect();
                let cancel = crate::CancellationToken::default();
                let mut completed = Vec::new();
                let started = Instant::now();
                let (patches, endpoints) = super::delta::sparse_deltas(None, None, &mut cache, stage.index(),
                    &[0.0; COUNT], SparseSubParams::default(), None, &mut completed,
                    Some((&mut raw, 17)), &cancel)?;
                let miss_ms = started.elapsed().as_secs_f64() * 1000.0;
                let started = Instant::now();
                let cached = super::delta::sparse_deltas_from_cached(&cache, stage.index(), &endpoints, &cancel)?;
                let cached_ms = started.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(patches.len(), rois.len());
                let mut digest = Sha256::new();
                for (p, c) in patches.iter().zip(&cached) {
                    assert_eq!(p.rect, c.rect);
                    for (a, b) in p.delta.iter().zip(&c.delta) {
                        assert_eq!(a.to_bits(), b.to_bits(), "miss/cached mismatch {:?}", p.rect);
                        digest.update(a.to_bits().to_le_bytes());
                    }
                }
                records.push(serde_json::json!({"stage": format!("{stage:?}"), "width": w, "height": h,
                    "roi_count": rois.len(), "roi_pixels": rois.iter().map(|r|
                        (r.rect[2] - r.rect[0]) as u64 * (r.rect[3] - r.rect[1]) as u64).sum::<u64>(),
                    "prepare_and_project_ms": miss_ms, "cached_project_normalize_ms": cached_ms,
                    "sha256": format!("{:x}", digest.finalize())}));
            }
        }
        let result = serde_json::json!({"scope": "synthetic CPU only: mock deltas, no real image, GPU, ORT or model packing",
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "rayon_threads": rayon::current_num_threads(), "records": records});
        println!("{}", serde_json::to_string_pretty(&result)?);
        if let Some(path) = std::env::var_os("PM_QSF_CPU_PROBE_OUTPUT") {
            fs::write(path, serde_json::to_vec_pretty(&result)?)?;
        }
        Ok(())
    }

    #[test]
    fn hair_halo_widens_beyond_twelve_and_qsf_preserves_neural_delta() -> Result<()> {
        let mut a = (*analysis(200, 200)).clone();
        let mut bank = vec![0u8; 200 * 200 * 68];
        for y in 0..200usize {
            for x in 0..200usize {
                let in_corners = (x < 8 && y < 8) || (x >= 192 && y >= 192);
                let in_center_strand = (95..105).contains(&x) && (95..105).contains(&y);
                if in_corners || in_center_strand {
                    let p = &mut bank[(y * 200 + x) * 68..][..68];
                    p[0] = 255;
                    p[5] = 255;
                }
            }
        }
        a.local_tone_bank = Some(bank);
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (200, 200))?;
        let roi = c.rois(StageId::HairFlyaway.index())[0];
        let [rl, rt, rr, rb] = roi.rect;
        let rw = (rr - rl) as usize;
        let rh = (rb - rt) as usize;
        assert!(
            (rl..rr).contains(&100) && (rt..rb).contains(&100),
            "hair_head ROI {:?} must contain center strand",
            roi.rect
        );
        let mut cache = synthetic_cache(200, 200, c, [128, 128, 128, 255]);

        let cached_mask = super::mask_cache::roi_mask_cached(&mut cache, roi, roi.rect, 512)?;
        let gx_left = (((95.0 - rl as f64) + 0.5) * 512.0 / rw as f64 - 0.5).round() as usize;
        let gx_center = (((100.0 - rl as f64) + 0.5) * 512.0 / rw as f64 - 0.5).round() as usize;
        let gy_center = (((100.0 - rt as f64) + 0.5) * 512.0 / rh as f64 - 0.5).round() as usize;
        // Outside hair seed (>=20px outside on 512 grid): widened halo must be active (> 0.05).
        let wide_sample = cached_mask.mask_512.pixels()[gy_center * 512 + (gx_left - 20)];
        assert!(
            wide_sample > 0.05,
            "widened HairHalo must cover outer flyaways >=20px from hair seed, got {wide_sample}"
        );
        // Inside hair mass: HairHalo keeps training-aligned solid mask (> 0.5) so qsf.onnx
        // preserves its internal stray-hair context without severing root contours.
        let core_sample = cached_mask.mask_512.pixels()[gy_center * 512 + gx_center];
        assert!(
            core_sample > 0.50,
            "HairHalo must retain training-aligned solid hair+halo mask, got {core_sample}"
        );

        let entry = super::delta::CachedFeatureDelta512 {
            roi_idx: 0,
            edge: 4,
            delta_512: vec![0.10; 4 * 4 * 3].into(),
            mask_512: vec![0.25; 4 * 4].into(),
            wocan_512: None,
            multihead_masks_512: None,
            high_freq_512: None,
        };
        let cancel = crate::CancellationToken::default();
        let patches = super::delta::sparse_deltas_from_cached(
            &cache,
            StageId::HairFlyaway.index(),
            &[entry],
            &cancel,
        )?;
        assert_eq!(patches.len(), 1);
        let lx = 100 - rl as usize;
        let ly = 100 - rt as usize;
        let center_delta = patches[0].delta[(ly * rw + lx) * 3];
        assert!(
            center_delta > 0.09,
            "Qsf must preserve internally neural-gated delta without double alpha attenuation, got {center_delta}"
        );
        Ok(())
    }

    #[test]
    fn eye_hxs_uses_aligned_26x_roi_and_protects_iris_core_while_exposing_sclera() -> Result<()> {
        let a = analysis(400, 400);
        let c = Context::new(a, &AdjustParams::default(), (400, 400))?;
        assert_ne!(
            MaskMode::Standard.encode_parts(),
            MaskMode::EyeSclera.encode_parts(),
            "EyeHxs MaskMode::EyeSclera must bump cache/signature parts beyond Standard"
        );

        let hxs_rois = c.rois(StageId::EyeRedness.index());
        let whiten_rois = c.rois(StageId::EyeWhiten.index());
        let eyelid_rois = c.rois(StageId::EyelidEnhance.index());
        assert_eq!(hxs_rois.len(), 2);
        assert_eq!(whiten_rois.len(), 2);
        assert_eq!(eyelid_rois.len(), 2);
        assert_eq!(
            whiten_rois[0].rect, eyelid_rois[0].rect,
            "EyeWhiten and EyelidGen must stay unchanged on 2.0x ROI"
        );
        assert_eq!(hxs_rois[0].mode, MaskMode::EyeSclera);
        assert_eq!(whiten_rois[0].mode, MaskMode::EyeSclera);

        assert_eq!(
            hxs_rois[0].rect, whiten_rois[0].rect,
            "EyeHxs ROI must match 2.0x eye_radius aligned with EyeWhiten and EyelidGen"
        );

        let roi = hxs_rois[0];
        let [rl, rt, rr, rb] = roi.rect;
        let rw = (rr - rl) as f64;
        let rh = (rb - rt) as f64;
        let mut cache = synthetic_cache(400, 400, c, [128, 128, 128, 255]);
        let cached = super::mask_cache::roi_mask_cached(&mut cache, roi, roi.rect, 256)?;
        let pres = cached
            .preserved_512
            .as_ref()
            .expect("EyeHxs must provide preserved iris core mask")
            .pixels();
        let mask = cached.mask_512.pixels();

        let to_grid = |sx: f64, sy: f64| -> usize {
            let gx = (((sx - rl as f64) + 0.5) * 256.0 / rw - 0.5)
                .round()
                .clamp(0.0, 255.0) as usize;
            let gy = (((sy - rt as f64) + 0.5) * 256.0 / rh - 0.5)
                .round()
                .clamp(0.0, 255.0) as usize;
            gy * 256 + gx
        };

        // `analysis(400, 400)` places left eye iris at (150, 133), sclera across +-20px horizontally.
        let iris_idx = to_grid(150.0, 133.0);
        let sclera_idx = to_grid(161.0, 133.0);
        assert!(
            (pres[iris_idx] - 1.0).abs() < 1e-4,
            "inner iris core must stay strictly preserved (1.0), got {}",
            pres[iris_idx]
        );
        assert_eq!(
            mask[iris_idx], 0.0,
            "iris core must be zeroed out of sclera mask"
        );
        assert_eq!(
            pres[sclera_idx], 0.0,
            "adjacent sclera outside iris margin must not be chopped by preserved mask, got {}",
            pres[sclera_idx]
        );
        assert!(
            mask[sclera_idx] > 0.5,
            "adjacent visible sclera (SEM_EYE_WHITE=15) must stay well-covered, got {}",
            mask[sclera_idx]
        );
        Ok(())
    }

    #[test]
    fn qsf_builds_hair_head_and_bounded_perimeter_tiles_preserving_hair_gloss_and_blending_seams(
    ) -> Result<()> {
        // 1. Tall full-body portrait (`4688x6101`): verify Qsf tiles head + outer silhouette rather than 1 giant ROI.
        let (pw, ph) = (468usize, 610usize);
        let mut bank_tall = vec![0u8; pw * ph * 68];
        for y in 20..570usize {
            for x in 120..350usize {
                let p = &mut bank_tall[(y * pw + x) * 68..][..68];
                p[0] = 255;
                p[5] = 255;
                if (40..180).contains(&y) && (160..300).contains(&x) {
                    p[3] = 220;
                    p[12] = 255;
                }
            }
        }
        let mut a_tall = (*analysis(pw as u32, ph as u32)).clone();
        a_tall.source_width = 4688;
        a_tall.source_height = 6101;
        a_tall.local_tone_bank = Some(bank_tall);
        a_tall.context.faces[0].bbox = [1600.0, 400.0, 3000.0, 1800.0];
        let c_tall = Context::new(Arc::new(a_tall), &AdjustParams::default(), (4688, 6101))?;

        let qsf_rois = c_tall.rois(StageId::HairFlyaway.index());
        assert!(
            qsf_rois.len() >= 4,
            "tall full-body hair on 4688x6101 must split into hair_head + perimeter tiles, got {}",
            qsf_rois.len()
        );
        let head = qsf_rois[0].rect;
        let head_w = head[2] - head[0];
        assert!(
            (1950..=2100).contains(&head_w),
            "Qsf primary ROI must be ~1.45x face bbox (~2030px), got {:?}",
            head
        );
        for (i, roi) in qsf_rois.iter().enumerate().skip(1) {
            let max_edge = (roi.rect[2] - roi.rect[0]).max(roi.rect[3] - roi.rect[1]);
            assert!(
                max_edge <= 1400,
                "Qsf perimeter tile #{i} {:?} exceeds bounded downscale edge (max_edge={max_edge})",
                roi.rect
            );
        }
        let gloss_rois = c_tall.rois(StageId::HairGloss.index());
        assert_eq!(gloss_rois.len(), 1);
        let gloss_h = gloss_rois[0].rect[3] - gloss_rois[0].rect[1];
        assert!(
            gloss_h > 4500,
            "HairGloss must retain its single full-hair ROI ({gloss_h}px)"
        );

        // 2. Verify HairHalo exclusions (`FaceSkin`, core hair, `Clothes`, non-active slot) + multi-tile blend.
        let (sw, sh) = (2000u32, 2600u32);
        let (spw, sph) = (200usize, 260usize);
        let mut bank = vec![0u8; spw * sph * 68];
        for y in 0..sph {
            for x in 0..spw {
                let p = &mut bank[(y * spw + x) * 68..];
                // Hair column `x in 45..135, y in 15..220` (`450..1350 x 150..2200`).
                if (15..220).contains(&y) && (45..135).contains(&x) {
                    p[0] = 255;
                    p[5] = 255;
                }
                // Active person FaceSkin (`x in 60..120, y in 25..85`) overrides hair inside face region.
                if (25..85).contains(&y) && (60..120).contains(&x) {
                    p[3] = 240;
                    p[12] = 255;
                    p[5] = 0;
                }
                // Clothes patch adjacent/inside lower hair (`x in 50..85, y in 150..185`).
                if (150..185).contains(&y) && (50..85).contains(&x) {
                    p[1] = 255;
                    p[5] = 0;
                }
                // Non-active person slot 1 (`x in 115..145, y in 140..190`).
                if (140..190).contains(&y) && (115..145).contains(&x) {
                    p[17] = 255;
                    p[17 + 5] = 255;
                }
            }
        }
        let mut a = (*analysis(spw as u32, sph as u32)).clone();
        a.source_width = sw;
        a.source_height = sh;
        a.local_tone_bank = Some(bank);
        a.context.faces[0].bbox = [600.0, 250.0, 1200.0, 850.0];
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (sw, sh))?;
        let rois = c.rois(StageId::HairFlyaway.index()).to_vec();
        assert!(rois.len() >= 3, "expected multiple Qsf tiles on hanging hair, got {}", rois.len());
        for stage in [StageId::HairFlyaway, StageId::HairStrand] {
            assert!(!super::delta::can_use_gpu512_for_stage(stage.index(), &rois, [0, 0], sw, sh, false),
                "overlapping hair ROIs require the CPU partition-of-unity normalization");
        }
        let mut cache = synthetic_cache(sw, sh, c, [128, 128, 128, 255]);

        let sample_halo = |cache: &mut crate::retouch::Cache, r_idx: usize, sx: u32, sy: u32| -> Result<f32> {
            let r = rois[r_idx];
            let m = super::mask_cache::roi_mask_cached(cache, r, r.rect, 512)?;
            let rw = (r.rect[2] - r.rect[0]) as f64;
            let rh = (r.rect[3] - r.rect[1]) as f64;
            let gx = (((sx - r.rect[0]) as f64 + 0.5) * 512.0 / rw - 0.5)
                .round()
                .clamp(0.0, 511.0) as usize;
            let gy = (((sy - r.rect[1]) as f64 + 0.5) * 512.0 / rh - 0.5)
                .round()
                .clamp(0.0, 511.0) as usize;
            Ok(m.mask_512.pixels()[gy * 512 + gx])
        };

        // Check FaceSkin exclusion on `hair_head` (`rois[0]`).
        assert_eq!(sample_halo(&mut cache, 0, 900, 550)?, 0.0, "HairHalo must zero FaceSkin");
        // Find a lower perimeter tile covering `(900, 1200)` (solid core), `(675, 1675)` (clothes),
        // `(1300, 1650)` (slot 1), and `(420, 1200)` (outer flyaway halo).
        let find_tile = |px: u32, py: u32| -> usize {
            rois.iter()
                .enumerate()
                .skip(1)
                .find(|(_, r)| (r.rect[0]..r.rect[2]).contains(&px) && (r.rect[1]..r.rect[3]).contains(&py))
                .map(|(i, _)| i)
                .expect("expected Qsf perimeter tile covering lower silhouette point")
        };
        let t_core = find_tile(900, 1200);
        let t_cloth = find_tile(675, 1675);
        let t_other = find_tile(1300, 1650);
        let t_outer = find_tile(425, 1200);
        assert!(
            sample_halo(&mut cache, t_core, 900, 1200)? > 0.50,
            "HairHalo must keep training-aligned solid hair+halo mask"
        );
        assert_eq!(sample_halo(&mut cache, t_cloth, 675, 1675)?, 0.0, "Clothes must be 0.0");
        assert_eq!(sample_halo(&mut cache, t_other, 1300, 1650)?, 0.0, "Non-active person slot must be 0.0");
        assert!(sample_halo(&mut cache, t_outer, 425, 1200)? > 0.05, "outer hair halo must capture flyaways");

        // Check seamless `Σ(w * delta) / Σw` blend across overlapping Qsf tiles without double-addition.
        let mut pair_opt = None;
        for i in 0..rois.len() {
            for j in (i + 1)..rois.len() {
                let a_r = rois[i].rect;
                let b_r = rois[j].rect;
                let ix0 = a_r[0].max(b_r[0]);
                let iy0 = a_r[1].max(b_r[1]);
                let ix1 = a_r[2].min(b_r[2]);
                let iy1 = a_r[3].min(b_r[3]);
                if ix1 > ix0 + 80 && iy1 > iy0 + 80 {
                    pair_opt = Some((i, j, [ix0, iy0, ix1, iy1]));
                    break;
                }
            }
            if pair_opt.is_some() {
                break;
            }
        }
        let (i0, i1, ov) = pair_opt.expect("expected overlapping Qsf tiles");
        let entries = vec![
            super::delta::CachedFeatureDelta512 {
                roi_idx: i0,
                edge: 8,
                delta_512: vec![0.20; 8 * 8 * 3].into(),
                mask_512: vec![1.0; 8 * 8].into(),
                wocan_512: None,
                multihead_masks_512: None,
                high_freq_512: None,
            },
            super::delta::CachedFeatureDelta512 {
                roi_idx: i1,
                edge: 8,
                delta_512: vec![0.40; 8 * 8 * 3].into(),
                mask_512: vec![1.0; 8 * 8].into(),
                wocan_512: None,
                multihead_masks_512: None,
                high_freq_512: None,
            },
        ];
        let cancel = crate::CancellationToken::default();
        let patches = super::delta::sparse_deltas_from_cached(
            &cache,
            StageId::HairFlyaway.index(),
            &entries,
            &cancel,
        )?;
        assert_eq!(patches.len(), 2);
        let mid_x = (ov[0] + ov[2]) / 2;
        let mut prev_val: Option<f32> = None;
        for gy in (ov[1] + 20)..(ov[3] - 20) {
            let mut sum = 0.0f32;
            for p in &patches {
                let [l, t, r, b] = p.rect;
                if (l..r).contains(&mid_x) && (t..b).contains(&gy) {
                    let pw_p = (r - l) as usize;
                    sum += p.delta[((gy - t) as usize * pw_p + (mid_x - l) as usize) * 3];
                }
            }
            assert!(
                (0.199..=0.401).contains(&sum),
                "multi-tile Qsf partition-of-unity blend at ({mid_x},{gy}) drifted out of [0.20, 0.40]: {sum}"
            );
            if let Some(prev) = prev_val {
                assert!(
                    (sum - prev).abs() < 0.02,
                    "overlap blend must be seam-free (prev={prev}, cur={sum})"
                );
            }
            prev_val = Some(sum);
        }
        Ok(())
    }

    #[test]
    fn sxb_clamps_white_collar_bleed_to_zero_and_lifts_submental_fold() -> Result<()> {
        let (w, h) = (320u32, 320u32);
        let mut bank = vec![0u8; w as usize * h as usize * 68];
        let mut landmarks = vec![[160.0f32, 100.0f32]; 106];
        // Eye points used by `HeadFrame::from_landmarks` (`inter_eye = 60`).
        landmarks[35] = [125.0, 90.0];
        landmarks[39] = [135.0, 90.0];
        landmarks[89] = [185.0, 90.0];
        landmarks[93] = [195.0, 90.0];
        landmarks[80] = [160.0, 120.0];
        landmarks[52] = [152.0, 140.0];
        landmarks[61] = [168.0, 140.0];
        // Smooth U-shaped 17-point mandible contour: left jaw (105,115) -> chin (160,158) -> right jaw (215,115).
        const JAW: [usize; 17] = [16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32];
        for (k, &idx) in JAW.iter().enumerate() {
            let t = (k as f32 / 16.0) * 2.0 - 1.0;
            landmarks[idx] = [160.0 + t * 55.0, 158.0 - 43.0 * t * t];
        }

        let mut base_rgb = vec![0.0f32; w as usize * h as usize * 3];
        let mut base_rgba = vec![0u8; w as usize * h as usize * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let p = &mut bank[(y * w as usize + x) * 68..][..68];
                let mut rgb = [0.5f32, 0.5f32, 0.5f32];
                if (100..220).contains(&x) && (40..160).contains(&y) {
                    p[0] = 255;
                    p[2] = 255;
                    p[3] = 220;
                    p[12] = 255;
                    rgb = [0.76, 0.62, 0.54];
                }
                if (115..205).contains(&x) && (158..182).contains(&y) {
                    p[0] = 255;
                    p[2] = 255;
                    p[4] = 220;
                    p[13] = 220;
                    let in_fold = (138..182).contains(&x) && (164..172).contains(&y);
                    rgb = if in_fold {
                        [0.54, 0.42, 0.36]
                    } else {
                        [0.76, 0.62, 0.54]
                    };
                }
                // White shirt collar right below the submental band (`y in 182..220`, overlapping `sxb_tight`).
                if (90..230).contains(&x) && (182..220).contains(&y) {
                    p[0] = 255;
                    p[1] = 255;
                    p[2] = 0;
                    p[4] = 0;
                    p[13] = 0;
                    rgb = [0.96, 0.96, 0.96];
                }
                let q3 = (y * w as usize + x) * 3;
                base_rgb[q3..q3 + 3].copy_from_slice(&rgb);
                let q4 = (y * w as usize + x) * 4;
                base_rgba[q4] = (rgb[0] * 255.0).round() as u8;
                base_rgba[q4 + 1] = (rgb[1] * 255.0).round() as u8;
                base_rgba[q4 + 2] = (rgb[2] * 255.0).round() as u8;
                base_rgba[q4 + 3] = 255;
            }
        }

        let mut a = (*analysis(w, h)).clone();
        a.local_tone_bank = Some(bank.clone());
        a.context.faces[0].bbox = [100.0, 40.0, 220.0, 160.0];
        a.context.faces[0].landmarks = landmarks;
        let c = Context::new(Arc::new(a), &AdjustParams::default(), (w, h))?;
        let sxb_rois = c.rois(StageId::DoubleChin.index());
        assert_eq!(sxb_rois.len(), 1);
        let roi = sxb_rois[0];
        let mut cache = synthetic_cache(w, h, c, [128, 128, 128, 255]);
        cache.base.rgba = base_rgba;

        let edge = 256usize;
        let input_256 = crate::retouch::dsp::resize_roi_from_rgb(&base_rgb, w as usize, roi.rect, edge)?;
        let cached_mask = super::mask_cache::roi_mask_cached(&mut cache, roi, roi.rect, edge)?;
        let mask_px = cached_mask.mask_512.pixels();
        // Inject neural output globally inside mask (including right up to collar edge)
        // so both refiner safety clamping and target-res clamping are stressed.
        let mut delta_256 = vec![0.08f32; edge * edge * 3];
        let ref_ctx = cache.features.as_ref().unwrap();
        let wocan_256 = refine_stage_delta(
            StageId::DoubleChin,
            ref_ctx,
            roi,
            roi.rect,
            edge,
            input_256.pixels(),
            mask_px,
            &mut delta_256,
        );
        assert!(wocan_256.is_some(), "Sxb refiner must emit blurred submental yy mask");

        let entry = super::delta::CachedFeatureDelta512 {
            roi_idx: 0,
            edge,
            delta_512: delta_256.into(),
            mask_512: mask_px.into(),
            wocan_512: wocan_256.map(Into::into),
            multihead_masks_512: None,
            high_freq_512: None,
        };
        let cancel = crate::CancellationToken::default();
        let patches = super::delta::sparse_deltas_from_cached(
            &cache,
            StageId::DoubleChin.index(),
            &[entry],
            &cancel,
        )?;
        assert_eq!(patches.len(), 1);

        let sub = SparseSubParams {
            sxb_master: 1.0,
            sxb_cd: 1.0,
            sxb_yy: 1.0,
            ..SparseSubParams::default()
        };
        // Active Sxb with full `sxb_cd + sxb_yy`: zero bleed on white shirt collar, positive fold lift!
        let mut out_rgb = base_rgb.clone();
        crate::retouch::stages::apply_sparse_patches(
            &mut out_rgb,
            w as usize,
            StageId::DoubleChin.index(),
            &patches,
            100.0,
            sub,
        );
        let mut collar_max_abs = 0.0f32;
        for y in 182..220usize {
            for x in 90..230usize {
                let q3 = (y * w as usize + x) * 3;
                for c_idx in 0..3 {
                    collar_max_abs = collar_max_abs.max((out_rgb[q3 + c_idx] - base_rgb[q3 + c_idx]).abs());
                }
            }
        }
        assert_eq!(
            collar_max_abs, 0.0,
            "Sxb + sxb_yy must produce exact max_abs == 0.0 on white shirt collar, got {collar_max_abs}"
        );

        let crease_idx = (168 * w as usize + 160) * 3;
        let fold_lift = out_rgb[crease_idx] - base_rgb[crease_idx];
        assert!(
            fold_lift > 0.015,
            "Sxb fold luminance leveling must brighten dark submental crease inside safe band, got {fold_lift}"
        );

        // Master `degree == 0.0`: zero change everywhere even when `sxb_yy/cd == 1.0`.
        let mut gated_rgb = base_rgb.clone();
        crate::retouch::stages::apply_sparse_patches(
            &mut gated_rgb,
            w as usize,
            StageId::DoubleChin.index(),
            &patches,
            0.0,
            sub,
        );
        let gated_max_abs = gated_rgb
            .iter()
            .zip(base_rgb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            gated_max_abs, 0.0,
            "retouchDoubleChin == 0 must block all Sxb/cd/yy edits, got {gated_max_abs}"
        );
        Ok(())
    }
