use super::*;

fn analysis() -> pm_ai::analyzer::PhotoAnalysis {
    let (w, h) = (16, 24);
    let mut bank = vec![0; w * h * 68];
    for y in 0..h {
        for x in 0..w {
            let coverage = (x * 6 + y * 3) as u8;
            // Slot zero deliberately contains no person: mask zero must union all slots.
            for semantic in [0, 3, 6] {
                bank[(y * w + x) * 68 + 3 * 17 + semantic] = coverage;
            }
            bank[(y * w + x) * 68 + 11] = 255 - coverage;
        }
    }
    pm_ai::analyzer::PhotoAnalysis {
        source_width: 64, source_height: 96, proxy_width: w as u32, proxy_height: h as u32,
        context: pm_ai::AIContext::default(), local_tone_bank: Some(bank), hat_mask: None, fine_masks: Default::default(),
        face_mask_rgba: None, slot_faces: [-1; 4], person_count: 1,
        person_previews: [None, None, None, None], retouch_patches: Vec::new(),
        face_flows: Vec::new(), face_smooth_flows: Vec::new(), body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    }
}
fn session() -> Session {
    let mut s = Session::new(SdkConfig::default()).unwrap();
    s.doc.path = Some(PathBuf::from("source.jpg"));
    s.doc.decoded = Some(Arc::new(pm_engine::DecodedImage {
        width: 64, height: 96, pixels_f16: Vec::new(),
        encoding: pm_render_contract::SourceEncoding::GammaSrgb, format: "JPEG".into(),
        exif: pm_engine::decode::ExifInfo::default(), as_shot_wb: None, optical: None,
    }));
    s.doc.analysis = Some(Arc::new(analysis()));
    s.tools.liquify.begin_session(64, 96);
    s
}
fn gradient(su: f32, sv: f32) -> u8 {
    if !(0.0..=1.0).contains(&su) || !(0.0..=1.0).contains(&sv) { return 0; }
    ((su * 16.0 - 0.5).clamp(0.0, 15.0) * 6.0
        + (sv * 24.0 - 0.5).clamp(0.0, 23.0) * 3.0).round() as u8
}
fn freeze_command(s: &mut Session, action: &str, params: &AdjustParams) -> Result<String> {
    s.liquify_command(&serde_json::json!({ "action": action, "params": params, "sourcePath": "source.jpg" }).to_string())
}

#[test]
fn freeze_projection_uses_recipe_output_fit_and_pixel_centers_for_lens_crop_rotation_flip() {
    let analysis = analysis();
    let original = analysis.local_tone_bank.clone();
    let (_, _, mask) = masks::build_person_freeze_mask(&analysis).unwrap();
    let manual = liquify::LiquifyState::default();
    let mut cases = vec![AdjustParams::default()];
    for value in [-50.0, 50.0] {
        cases.push(AdjustParams { distortion: value, ..AdjustParams::default() });
        cases.push(AdjustParams { keystone_v: value, ..AdjustParams::default() });
        cases.push(AdjustParams { keystone_h: value, ..AdjustParams::default() });
    }
    cases.push(AdjustParams { distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0, ..AdjustParams::default() });
    let mut cropped = AdjustParams::default();
    cropped.crop.rect.x = 0.25; cropped.crop.rect.y = 0.25;
    cropped.crop.rect.width = 0.5; cropped.crop.rect.height = 0.5;
    cases.push(cropped.clone());
    cropped.crop.quarter_turns = 1; cropped.crop.flip_h = true; cropped.crop.flip_v = true;
    cropped.crop.straighten = 4.0;
    cases.push(cropped.clone());
    cropped.distortion = 50.0; cropped.keystone_v = 50.0; cropped.keystone_h = 50.0;
    cases.push(cropped);
    for params in cases {
        let mapper = masks::OutputToSourceMapper::new(&analysis, &params).unwrap();
        let (w, h, projected) = project_liquify_freeze_mask(&analysis, &params, &manual, &mask, 16, 24).unwrap();
        assert_eq!((w, h), mapper.output_fit(96, 96));
        for y in 0..h {
            for x in 0..w {
                let (su, sv) = mapper.map_output_norm((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
                assert!((i16::from(projected[(y * w + x) as usize]) - i16::from(gradient(su, sv))).abs() <= 1);
            }
        }
        let zero = vec![0; 16 * 24];
        assert!(project_liquify_freeze_mask(&analysis, &params, &manual, &zero, 16, 24).unwrap().2.iter().all(|v| *v == 0));
    }
    assert_eq!(analysis.local_tone_bank, original);
    assert!(project_liquify_freeze_mask(&analysis, &AdjustParams::default(), &manual, &[], 16, 24).is_err());
}

#[test]
fn automatic_freeze_projects_all_four_presets_and_does_not_rewarp_output_overlay() {
    let params = AdjustParams { distortion: 50.0, keystone_v: 50.0, keystone_h: 50.0, ..AdjustParams::default() };
    for action in ["freezeFace", "freezeOrgans", "freezePerson", "freezeBackground"] {
        let mut s = session();
        let original = s.doc.analysis.as_ref().unwrap().local_tone_bank.clone();
        // Last render state must not choose the freeze recipe.
        s.sync.last_params = Some(AdjustParams::default());
        freeze_command(&mut s, action, &params).unwrap();
        assert!(s.tools.liquify.has_freeze_mask(), "{action}");
        let saved = s.tools.liquify.export_state_json().expect("automatic freeze must survive photo switching");
        let mut restored = liquify::LiquifyState::default();
        restored.import_state_json(64, 96, Some(&saved)).unwrap();
        assert_eq!(restored.freeze_overlay_rgba(), s.tools.liquify.freeze_overlay_rgba());
        let frame = s.liquify_freeze_overlay(Path::new("source.jpg")).unwrap().unwrap();
        let analysis = s.doc.analysis.as_ref().unwrap();
        let (_, _, mask) = if action == "freezeBackground" { masks::build_background_freeze_mask(analysis) }
            else { masks::build_person_freeze_mask(analysis) }.unwrap();
        let (mw, mh, projected) = project_liquify_freeze_mask(analysis, &params, &liquify::LiquifyState::default(), &mask, 16, 24).unwrap();
        let mut expected = liquify::LiquifyState::default();
        expected.freeze_from_mask(64, 96, &projected, mw, mh, false);
        assert_eq!(s.tools.liquify.freeze_overlay_rgba().unwrap(), expected.freeze_overlay_rgba().unwrap(), "{action}");
        assert_eq!((frame.width, frame.height, &frame.rgba), (64, 96, &expected.freeze_overlay_rgba().unwrap().2));
        assert_eq!(s.doc.analysis.as_ref().unwrap().local_tone_bank, original);
        assert!(s.liquify_freeze_overlay(Path::new("other.jpg")).is_err());
        assert!(s.tools.liquify.undo()); assert!(!s.tools.liquify.has_freeze_mask());
        assert!(s.tools.liquify.redo()); assert!(s.tools.liquify.has_freeze_mask());
    }
}

#[test]
fn freeze_samples_the_final_manual_backmap_once_and_overlay_stays_output_anchored() {
    let mut s = session();
    s.tools.liquify.apply_dab(64, 96, &liquify::LiquifyDab {
        mode: liquify::LiquifyBrushMode::Push, x: 0.5, y: 0.5, dx: 0.15, dy: -0.07,
        radius: 0.4, pressure: 1.0, rate: 1.0, density: 0.25, direction: 1.0, pin_edges: false,
    });
    let (_, _, grid) = s.tools.liquify.export_warp_grid(512).unwrap();
    let params = AdjustParams::default();
    freeze_command(&mut s, "freezePerson", &params).unwrap();
    let overlay = s.liquify_freeze_overlay(Path::new("source.jpg")).unwrap().unwrap();
    let mut changed = 0;
    for y in 0..96 {
        for x in 0..64 {
            let i = (y * 64 + x) as usize;
            let u = (x as f32 + 0.5) / 64.0; let v = (y as f32 + 0.5) / 96.0;
            let coverage = gradient((u + grid[i * 2]).clamp(0.0, 1.0), (v + grid[i * 2 + 1]).clamp(0.0, 1.0));
            let expected = if coverage as f32 / 255.0 > 0.01 { (coverage as f32 / 255.0 * 128.0).round() as u8 } else { 0 };
            assert!((i16::from(overlay.rgba[i * 4 + 3]) - i16::from(expected)).abs() <= 1);
            changed += usize::from(coverage != gradient(u, v));
        }
    }
    assert!(changed > 100, "manual field must measurably change the freeze projection");
    assert_eq!(s.tools.liquify.freeze_overlay_rgba().unwrap().2, overlay.rgba);
    assert_ne!(s.tools.liquify.warp_rgba_full(&overlay.rgba, 64, 96, false), overlay.rgba, "overlay must not receive a second manual warp");
}

#[test]
fn automatic_freeze_rejects_stale_source_and_missing_recipe_without_mutating_state() {
    let mut s = session();
    let before = s.tools.liquify.revision();
    let bad = serde_json::json!({ "action": "freezePerson", "params": AdjustParams::default(), "sourcePath": "other.jpg" });
    assert!(s.liquify_command(&bad.to_string()).unwrap_err().to_string().contains("source no longer matches"));
    assert!(s.liquify_command(r#"{"action":"freezePerson"}"#).is_err());
    assert_eq!(s.tools.liquify.revision(), before);
    assert!(!s.tools.liquify.has_freeze_mask());
}
