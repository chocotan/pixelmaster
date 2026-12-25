use super::*;
use std::sync::Mutex;

fn directory() -> Result<tempfile::TempDir> {
    let root = std::env::var_os("PM_REVISION_QA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../ml/qa/wgpu-phase4/revision-cancellation-contract/unit")
        });
    fs::create_dir_all(&root)?;
    Ok(tempfile::tempdir_in(root)?)
}
fn photo(path: &Path, color: u8) -> Result<()> {
    image::RgbaImage::from_pixel(32, 24, image::Rgba([color, 83, 42, 255])).save(path)?;
    Ok(())
}
fn cpu() -> Result<Session> {
    Ok(crate::backend_tests::session(0, false).0)
}
fn options() -> PreviewOptions {
    PreviewOptions {
        max_width: 32,
        max_height: 24,
        ..Default::default()
    }
}

#[test]
fn no_source_snapshot_is_lazy() -> Result<()> {
    let sdk = Session::new(SdkConfig::default())?;
    assert!(sdk.revision_snapshot()?.is_none());
    assert!(sdk.capture_revision_witness()?.is_none());
    assert!(sdk.engine.is_none());
    Ok(())
}

#[test]
fn queued_public_request_and_nested_helpers_do_not_revive() -> Result<()> {
    let mut sdk = cpu()?;
    let token = sdk.cancellation_token();
    let request = token.capture();
    token.cancel();
    token.reset();
    let invoked = Arc::new(Mutex::new(false));
    let flag = invoked.clone();
    let err = sdk
        .with_operation(request, move |_| {
            *flag.lock().unwrap() = true;
            Ok(())
        })
        .unwrap_err();
    assert!(err.is::<SdkCancellation>());
    assert!(!*invoked.lock().unwrap());
    let future = token.capture();
    sdk.with_operation(future, |s| {
        token.cancel();
        token.reset();
        assert!(s
            .set_dcp_profile(None, 100.)
            .unwrap_err()
            .is::<SdkCancellation>());
        assert!(s.analyze(false).unwrap_err().is::<SdkCancellation>());
        Ok(())
    })?;
    // No post-completion check: an already committed request stays successful.
    sdk.with_operation(token.capture(), |_| Ok(()))?;
    Ok(())
}

#[test]
fn cpu_open_and_render_callback_cancel_reset_preserve_accepted_source() -> Result<()> {
    let dir = directory()?;
    let a = dir.path().join("a.png");
    let b = dir.path().join("b.png");
    photo(&a, 37)?;
    photo(&b, 191)?;
    let mut sdk = cpu()?;
    sdk.open(&a)?;
    let recipe = Recipe::default();
    sdk.render_preview(&recipe, options())?;
    let witness = sdk.capture_revision_witness()?.unwrap();
    let token = sdk.cancellation_token();
    sdk.set_progress_handler(Some(Arc::new(move |event| {
        if event.operation == "open" && event.stage == "upload" {
            token.cancel();
            token.reset();
        }
    })));
    assert!(sdk.open(&b).unwrap_err().is::<SdkCancellation>());
    sdk.verify_revision_witness(&witness)?;
    let token = sdk.cancellation_token();
    sdk.set_progress_handler(Some(Arc::new(move |event| {
        if event.operation == "render" && event.stage == "prepare" {
            token.cancel();
            token.reset();
        }
    })));
    assert!(sdk
        .render_preview(&recipe, options())
        .unwrap_err()
        .is::<SdkCancellation>());
    sdk.verify_revision_witness(&witness)?;
    sdk.set_progress_handler(None);
    sdk.render_region(&recipe, 1, 2, 7, 9, false)?;
    sdk.open(&b)?;
    assert!(sdk.verify_revision_witness(&witness).is_err());
    Ok(())
}

#[test]
fn cpu_export_encode_cancel_reset_keeps_sentinel_and_late_commit_succeeds() -> Result<()> {
    let dir = directory()?;
    let source = dir.path().join("source.png");
    let target = dir.path().join("out.png");
    photo(&source, 69)?;
    fs::write(&target, b"old target sentinel")?;
    let mut sdk = cpu()?;
    sdk.open(&source)?;
    let export = || ExportOptions {
        path: target.clone(),
        format: "png".into(),
        quality: 95,
    };
    let token = sdk.cancellation_token();
    sdk.set_progress_handler(Some(Arc::new(move |event| {
        if event.operation == "export" && event.stage == "encode" {
            token.cancel();
            token.reset();
        }
    })));
    assert!(sdk
        .export(&Recipe::default(), export())
        .unwrap_err()
        .is::<SdkCancellation>());
    assert_eq!(fs::read(&target)?, b"old target sentinel");
    let token = sdk.cancellation_token();
    sdk.set_progress_handler(Some(Arc::new(move |event| {
        if event.operation == "export" && event.stage == "ready" {
            token.cancel();
            token.reset();
        }
    })));
    let result = sdk.export(&Recipe::default(), export())?;
    assert_eq!(result.bytes_written, fs::metadata(&target)?.len());
    assert_ne!(fs::read(&target)?, b"old target sentinel");
    let token = sdk.cancellation_token();
    sdk.set_progress_handler(Some(Arc::new(move |event| {
        if event.operation == "render" && event.stage == "ready" {
            token.cancel();
            token.reset();
        }
    })));
    let frame = sdk.render_preview(&Recipe::default(), options())?;
    assert_eq!(sdk.sync.base_preview_cache.as_ref().unwrap().3, frame.rgba);
    Ok(())
}

#[test]
fn published_analysis_identity_is_not_rehashed_by_400_guard_checks() -> Result<()> {
    let dir = directory()?;
    let source = dir.path().join("source.png");
    photo(&source, 101)?;
    let mut sdk = cpu()?;
    sdk.open(&source)?;
    // This measures publication/verification cost; it makes no neural inference claim.
    let analysis = Arc::new(PhotoAnalysis {
        context: pm_ai::AIContext::default(),
        source_width: 32,
        source_height: 24,
        proxy_width: 1,
        proxy_height: 1,
        person_count: 0,
        face_mask_rgba: None,
        local_tone_bank: Some(vec![0; 68]),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces: [-1; 4],
        person_previews: std::array::from_fn(|_| None),
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    });
    let before = snapshot::analysis_payload_walks();
    install_analysis(&mut sdk, analysis.clone())?;
    assert_eq!(snapshot::analysis_payload_walks(), before + 1);
    let witness = sdk.capture_revision_witness()?.unwrap();
    for _ in 0..400 {
        sdk.verify_sdk_revision_witness(&witness)?;
    }
    assert_eq!(snapshot::analysis_payload_walks(), before + 1);
    install_analysis(&mut sdk, Arc::new((*analysis).clone()))?;
    assert!(sdk.verify_sdk_revision_witness(&witness).is_err());
    Ok(())
}

#[cfg(feature = "wgpu-backend")]
#[test]
#[ignore = "requires a real GPU; run explicitly for device revision contract QA"]
fn real_wgpu_scoped_witness_tracks_sidecars_and_failed_publication() -> Result<()> {
    let dir = directory()?;
    let source = dir.path().join("source.png");
    photo(&source, 93)?;
    let mut sdk = Session::new(SdkConfig {
        backend: Backend::Cpu,
        render_backend: Some(RenderBackendKind::Wgpu),
        ..Default::default()
    })?;
    assert!(sdk.revision_snapshot()?.is_none());
    sdk.open(&source)?;
    sdk.render_preview(&Recipe::default(), options())?;
    let initial = sdk.capture_revision_witness()?.unwrap();
    sdk.verify_revision_witness(&initial)?;
    assert!(initial.snapshot.sdk.raw.is_none());
    let engine = sdk.engine.as_deref().unwrap();
    let mut previous = engine.revision_snapshot()?.unwrap();
    engine.set_face_mask_rgba(1, 1, &[255, 0, 0, 0])?;
    assert_ne!(engine.revision_snapshot()?.as_ref(), Some(&previous));
    previous = engine.revision_snapshot()?.unwrap();
    engine.set_local_mask_bank(1, 1, 68, &[0; 68])?;
    assert_ne!(engine.revision_snapshot()?.as_ref(), Some(&previous));
    previous = engine.revision_snapshot()?.unwrap();
    engine.set_warp_field(1, 1, &[0., 0.])?;
    assert_ne!(engine.revision_snapshot()?.as_ref(), Some(&previous));
    previous = engine.revision_snapshot()?.unwrap();
    engine.set_curve_points(0, &[(0., 0.), (0.5, 0.7), (1., 1.)])?;
    assert_ne!(engine.revision_snapshot()?.as_ref(), Some(&previous));
    previous = engine.revision_snapshot()?.unwrap();
    engine.set_local_curve_points(2, 0, &[(0., 0.), (0.5, 0.6), (1., 1.)])?;
    assert_ne!(engine.revision_snapshot()?.as_ref(), Some(&previous));
    previous = engine.revision_snapshot()?.unwrap();
    engine.replace_inpaint_patches(&[([0, 0, 2, 2], [0, 255, 0, 255].repeat(4), true)])?;
    assert_ne!(engine.revision_snapshot()?.as_ref(), Some(&previous));
    previous = engine.revision_snapshot()?.unwrap();
    assert!(engine.set_face_mask_rgba(2, 2, &[0; 3]).is_err());
    assert!(engine.set_curve_points(0, &[(f32::NAN, 1.)]).is_err());
    assert_eq!(engine.revision_snapshot()?.as_ref(), Some(&previous));
    assert!(sdk.verify_revision_witness(&initial).is_err());
    let current = sdk.capture_revision_witness()?.unwrap();
    sdk.verify_revision_witness(&current)?;
    assert_eq!(sdk.revision_snapshot()?.as_ref(), Some(&current.snapshot));
    Ok(())
}

#[test]
fn lockfree_prepared_analysis_discards_stale_result_after_photo_switch() -> Result<()> {
    let dir = directory()?;
    let a = dir.path().join("a.png");
    let b = dir.path().join("b.png");
    photo(&a, 41)?;
    photo(&b, 173)?;
    let models_dir = dir.path().join("models");
    fs::create_dir_all(&models_dir)?;
    let (mut sdk, _, _) = crate::backend_tests::session(0, false);
    sdk.config.models_dir = Some(models_dir);
    sdk.open(&a)?;
    let job = sdk.prepare_analysis_job(true)?;
    sdk.open(&b)?;
    let analysis = PhotoAnalysis {
        context: pm_ai::AIContext::default(),
        source_width: 32,
        source_height: 24,
        proxy_width: 1,
        proxy_height: 1,
        person_count: 0,
        face_mask_rgba: None,
        local_tone_bank: Some(vec![0; 68]),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces: [-1; 4],
        person_previews: std::array::from_fn(|_| None),
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    };
    let outcome = PreparedAnalysisOutcome {
        path: job.path.clone(),
        version: job.version,
        stamp_token: job.stamp_token.clone(),
        key: None,
        modelset_digest: None,
        cache_dir: None,
        cache_store: None,
        from_cache: true,
        analysis_payload_key: snapshot::analysis_payload_key(&analysis),
        analysis: Arc::new(analysis),
        scope: pm_ai::analyzer::AnalysisScope::Full,
        force: true,
    };
    let err = sdk.commit_prepared_analysis(outcome).unwrap_err();
    assert!(
        err.to_string().contains("photo changed during analysis"),
        "expected stale analysis guard, got: {err}"
    );
    Ok(())
}

#[test]
fn analysis_snapshot_preparation_defers_model_and_runtime_io() -> Result<()> {
    let dir = directory()?;
    let source = dir.path().join("snapshot.png");
    photo(&source, 83)?;
    let mut sdk = cpu()?;
    sdk.open(&source)?;
    sdk.config.models_dir = Some(dir.path().join("not-installed-models"));
    sdk.config.ort_library = Some(dir.path().join("not-installed-ort"));
    let decoded = sdk.doc.decoded.clone().unwrap();
    let job = sdk.prepare_analysis_job(false)?;
    assert!(Arc::ptr_eq(&job.decoded, &decoded));
    assert!(sdk.prepare_render_analysis_job(&Recipe::default(), false)?.is_none());
    let mut geometry = Recipe::default();
    geometry.params.face_slim = 20.0;
    assert!(sdk.prepare_render_analysis_job(&geometry, true)?.is_none());
    assert!(sdk.prepare_render_analysis_job(&geometry, false)?.is_some());
    geometry.params.retouch_textured_smooth = f32::NAN;
    assert!(sdk.prepare_render_analysis_job(&geometry, false).is_err());
    fs::write(&source, b"source replaced after snapshot")?;
    let error = Session::run_prepared_analysis(job).err().context("changed source was accepted")?;
    assert!(error.to_string().contains("source changed before analysis"));
    Ok(())
}

#[test]
fn cached_analysis_runs_while_session_is_locked_and_persistence_is_deferred() -> Result<()> {
    let dir = directory()?;
    let source = dir.path().join("cached.png");
    photo(&source, 81)?;
    let mut sdk = cpu()?;
    sdk.open(&source)?;
    let models = dir.path().join("models");
    let cache = dir.path().join("analysis-cache");
    fs::create_dir_all(&models)?;
    sdk.config.models_dir = Some(models.clone());
    sdk.config.cache_dir = Some(cache.clone());
    sdk.config.ort_library = Some(dir.path().join("must-not-load-ort"));
    let job = sdk.prepare_analysis_job(false)?;
    let key = AnalysisCacheKey::for_photo(&job.path, &models).unwrap();
    let analysis = PhotoAnalysis {
        context: pm_ai::AIContext {
            model: pm_ai::analyzer::MODEL_REVISION.into(),
            ..Default::default()
        },
        source_width: 32,
        source_height: 24,
        proxy_width: 1,
        proxy_height: 1,
        person_count: 0,
        face_mask_rgba: None,
        local_tone_bank: Some(vec![0; 68]),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces: [-1; 4],
        person_previews: std::array::from_fn(|_| None),
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    };
    analysis_cache::write_in(&key, &analysis, &cache);
    let state = Arc::new(Mutex::new(sdk));
    let mut locked = state.lock().unwrap();
    let mut outcome = std::thread::spawn(move || Session::run_prepared_analysis(job))
        .join().expect("cached analysis worker")?;
    assert!(outcome.from_cache, "fixture must avoid all model inference");
    let cache_file = analysis_cache::cache_file_in(&key, &cache);
    fs::remove_file(&cache_file)?;
    outcome.from_cache = false;
    let walks_before_publication = snapshot::analysis_payload_walks();
    let summary = locked.commit_prepared_analysis(outcome.clone())?;
    assert_eq!(snapshot::analysis_payload_walks(), walks_before_publication,
        "Session publication must use the identity prepared outside its lock");
    assert!(summary.has_masks);
    assert!(!cache_file.exists(), "publication must not synchronously persist");
    let cancel = locked.cancellation_token();
    cancel.cancel();
    cancel.reset();
    assert!(locked.commit_prepared_analysis(outcome.clone()).unwrap_err().is::<SdkCancellation>());
    drop(locked);
    outcome.persist();
    assert!(analysis_cache::read_in(&key, &cache).is_some());
    Ok(())
}

#[test]
fn render_region_with_options_scales_output_pixels_while_preserving_source_extent() -> Result<()> {
    struct SizedBackend(pm_render_contract::GpuIdentity);
    impl pm_engine::backend::RawDenoiseBackend for SizedBackend {}
    impl RenderBackend for SizedBackend {
        fn backend_identity(&self) -> &pm_render_contract::GpuIdentity { &self.0 }
        fn renderer_state(&self) -> Result<pm_render_contract::RendererState> {
            Ok(pm_render_contract::RendererState::Ready)
        }
        fn load_source(&self, _: &pm_engine::DecodedImage) -> Result<()> { Ok(()) }
        fn source_size(&self) -> Option<(u32, u32)> { Some((32, 24)) }
        fn source_identity(&self) -> Option<(u64, u64)> { Some((1, 1)) }
        fn output_size(&self, _: &AdjustParams) -> Result<(u32, u32)> { Ok((32, 24)) }
        fn render_preview_rgba(&self, width: u32, height: u32, _: &AdjustParams) -> Result<pm_engine::Frame> {
            Ok(pm_engine::Frame {
                width,
                height,
                rgba: vec![120; (width * height * 4) as usize],
                gpu_ms: 0.0,
                mip: 0,
            })
        }
        fn render_region_rgba(&self, _: u32, _: u32, width: u32, height: u32, p: &AdjustParams) -> Result<pm_engine::Frame> {
            self.render_preview_rgba(width, height, p)
        }
        fn set_curve_points(&self, _: u8, _: &[(f32, f32)]) -> Result<()> { Ok(()) }
        fn set_local_curve_points(&self, _: u8, _: u8, _: &[(f32, f32)]) -> Result<()> { Ok(()) }
        fn set_face_mask_rgba(&self, _: u32, _: u32, _: &[u8]) -> Result<()> { Ok(()) }
        fn set_selected_face_mask_rgba(&self, _: u32, _: u32, _: &[u8], _: f32) -> Result<()> { Ok(()) }
        fn set_local_mask_bank(&self, _: u32, _: u32, _: u16, _: &[u8]) -> Result<()> { Ok(()) }
        fn set_custom_mask_bank(&self, _: u32, _: u32, _: u16, _: &[u8]) -> Result<()> { Ok(()) }
        fn set_custom_mask_document_for_crop(&self, _: pm_render_contract::CustomMaskDocument, _: Option<u8>, _: Option<CropSettings>) -> Result<Option<Vec<u8>>> { Ok(None) }
        fn set_geometry_anchors(&self, _: &[[[f32; 4]; 64]]) -> Result<()> { Ok(()) }
        fn set_warp_field(&self, _: u32, _: u32, _: &[f32]) -> Result<()> { Ok(()) }
        fn replace_automatic_inpaint_patches(&self, _: &[([u32; 4], &[u8])]) -> Result<()> { Ok(()) }
        fn apply_remove_operation(&self, _: &pm_render_contract::RemoveOperation) -> Result<u64> { Ok(0) }
        fn remove_patch(&self, _: &pm_render_contract::RemoveOperation) -> Result<Vec<u8>> { Ok(Vec::new()) }
        fn remove_scores(&self, _: &pm_render_contract::RemoveOperation) -> Result<[f32; 48]> { Ok([0.0; 48]) }
        fn export_rgba(&self, p: &AdjustParams) -> Result<pm_engine::Frame> {
            self.render_preview_rgba(32, 24, p)
        }
        fn export_hdr_f32(&self, _: &AdjustParams) -> Result<pm_engine::hdr::HdrFrame> {
            unreachable!()
        }
        fn repair_state(&self) -> Result<(u64, u64, u64)> { Ok((0, 0, 0)) }
        fn inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> { Ok(Vec::new()) }
        fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> { Ok(Vec::new()) }
        fn replace_inpaint_patches(&self, _: &[([u32; 4], Vec<u8>, bool)]) -> Result<()> { Ok(()) }
    }
    let dir = directory()?;
    let a = dir.path().join("region.png");
    photo(&a, 88)?;
    let mut sdk = Session::new(SdkConfig::default())?;
    sdk.engine = Some(Box::new(SizedBackend(pm_render_contract::GpuIdentity {
        backend: "test-sized".into(),
        device_index: -1,
        name: "Sized Region Mock".into(),
        uuid: String::new(),
        compute_capability_major: 0,
        compute_capability_minor: 0,
        cuda_driver_api_version: 0,
        nvidia_kernel_driver: String::new(),
        halide_target: String::new(),
        ptx_target: String::new(),
        platform_name: String::new(),
        platform_vendor: String::new(),
        device_vendor: String::new(),
        device_type: String::new(),
    })));
    sdk.open(&a)?;
    let region = sdk.render_region_with_options(
        &Recipe::default(),
        0,
        0,
        32,
        24,
        Some(16),
        Some(12),
        false,
        false,
    )?;
    assert_eq!(region.width, 32);
    assert_eq!(region.height, 24);
    assert_eq!(region.pixel_width, 16);
    assert_eq!(region.pixel_height, 12);
    assert_eq!(region.rgba.len(), 16 * 12 * 4);
    assert_eq!(region.timings.output_width, Some(16));
    assert_eq!(region.timings.output_height, Some(12));
    Ok(())
}

#[cfg(feature = "wgpu-backend")]
#[test]
fn open_install_analysis_and_switch_preserves_l2_and_stores_effect_pyramid() -> Result<()> {
    let dir = directory()?;
    let cache_dir = tempfile::tempdir()?;
    let a_raw = dir.path().join("photo_a.png");
    let b_raw = dir.path().join("photo_b.png");
    image::RgbaImage::from_pixel(280, 210, image::Rgba([92, 110, 140, 255])).save(&a_raw)?;
    image::RgbaImage::from_pixel(280, 210, image::Rgba([140, 92, 110, 255])).save(&b_raw)?;
    let a = fs::canonicalize(&a_raw)?;
    let b = fs::canonicalize(&b_raw)?;

    let cfg = SdkConfig {
        backend: Backend::Cpu,
        cache_dir: Some(cache_dir.path().to_path_buf()),
        ..Default::default()
    };
    let make_analysis = || {
        Arc::new(PhotoAnalysis {
            context: pm_ai::AIContext::default(),
            source_width: 280,
            source_height: 210,
            proxy_width: 1,
            proxy_height: 1,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: Some(vec![0; 68]),
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        })
    };

    let mut sdk = Session::new(cfg.clone())?;
    sdk.open(&a)?;
    install_analysis(&mut sdk, make_analysis())?;
    let mut recipe = Recipe::default();
    recipe.params.exposure = 0.25;
    let mut opts = options();
    opts.max_width = 512;
    opts.max_height = 512;
    let settled = sdk.render_preview_with_flags(&recipe, opts, true, false)?;
    assert!(settled.width >= 256 || settled.height >= 256);
    sdk.retouch.seed_test_preview_cache(settled.width, settled.height);
    assert!(sdk.retouch.has_active_preview_cache());

    // Switch to B and run install_analysis(B); A must remain stashed in photo_l2_lru!
    sdk.open(&b)?;
    assert!(sdk.retouch.has_stashed_photo(&a));
    install_analysis(&mut sdk, make_analysis())?;
    assert!(
        sdk.retouch.has_stashed_photo(&a),
        "install_analysis on photo B must NOT wipe stashed photo_l2_lru for photo A"
    );
    sdk.retouch.seed_test_preview_cache(settled.width, settled.height);

    // Switch back to A -> A is restored from stash and B is now stashed!
    sdk.open(&a)?;
    assert!(!sdk.retouch.has_stashed_photo(&a));
    assert!(sdk.retouch.has_stashed_photo(&b));
    assert!(sdk.retouch.has_active_preview_cache());

    // Prebake C (without manual analysis) synchronously persists effect_pyramid for target_epoch=1
    let c = dir.path().join("photo_c.png");
    image::RgbaImage::from_pixel(280, 210, image::Rgba([110, 140, 92, 255])).save(&c)?;
    assert!(sdk.prebake_target_photo(&c, &recipe, 1, [0u8; 32], false)?);

    // A brand-new Session sharing the same cache_dir must read back C's settled effect_pyramid
    let sdk2 = Session::new(cfg)?;
    let handle = sdk2.background_cache_handle();
    let hit = handle
        .load_effect_pyramid_preview(&c, &recipe, [0u8; 32], 1, 256, false)?
        .expect("effect_pyramid must persist across Session restart");
    assert_eq!(hit.max_edge, 256);
    assert_eq!(hit.rgba8.len(), (hit.width as usize) * (hit.height as usize) * 4);

    // SyncPrebake plan derives dynamically from STAGE_SPECS without duplicated whitelists
    let fast = crate::retouch::sync_prebake::derive_sync_execution_plan(&recipe, false, false, None);
    assert_eq!(fast.kind, crate::retouch::sync_prebake::SyncPlanKind::FastPaletteOnly);
    assert!(!fast.needs_analysis);

    let mut portrait = Recipe::default();
    portrait.params.retouch_blemish = 35.0;
    let full = crate::retouch::sync_prebake::derive_sync_execution_plan(&portrait, false, false, None);
    assert_eq!(full.kind, crate::retouch::sync_prebake::SyncPlanKind::FullPortraitRetouch);
    assert!(full.needs_analysis);
    assert_eq!(full.heavy_gpu_concurrency, 1);

    Ok(())
}

#[test]
fn m4_global_spool_budget_shared_and_worker_config_slot_parses() -> Result<()> {
    #[cfg(feature = "wgpu-backend")]
    let dir = directory()?;
    let cfg_ui = SdkConfig::from_json_with_environment(r#"{"backend":"cpu"}"#)?;
    assert_eq!(cfg_ui.pipeline_cache_slot, None);
    let cfg_worker = SdkConfig::from_json_with_environment(
        r#"{"backend":"cpu","pipelineCacheSlot":"worker"}"#,
    )?;
    assert_eq!(
        cfg_worker.pipeline_cache_slot,
        Some(crate::PipelineCacheSlotKind::Worker)
    );

    let s_ui = Session::new(cfg_ui)?;
    let s_worker = Session::new(cfg_worker)?;
    assert!(Arc::ptr_eq(&s_ui.retouch_pool, &s_worker.retouch_pool));
    assert!(Arc::ptr_eq(
        &s_ui.global_spool_budget(),
        &s_worker.global_spool_budget()
    ));
    assert_eq!(
        s_ui.global_spool_budget().cap_bytes(),
        24 * 1024 * 1024 * 1024
    );

    #[cfg(feature = "wgpu-backend")]
    {
    // Cross-session raw_owned 16 GiB per-session + 24 GiB global spool enforcement:
    // Use an isolated SpoolBudget with global 24 GiB cap so parallel unit tests never interfere.
    let shared_global = Arc::new(pm_cache::SpoolBudget::default_global());
    s_ui.sync
        .raw_owned
        .attach_external_disk_budget(crate::cache_hub::spool_external_adapter(&shared_global));
    s_worker
        .sync
        .raw_owned
        .attach_external_disk_budget(crate::cache_hub::spool_external_adapter(&shared_global));

    let p1 = dir.path().join("spool_ui.tmp");
    let p2 = dir.path().join("spool_wk.tmp");
    let p_over = dir.path().join("spool_over.tmp");
    let gib = 1024u64 * 1024 * 1024;
    let lease_ui = s_ui
        .sync
        .raw_owned
        .export_budget()
        .disk
        .reserve_spool(&p1, 15 * gib)?;
    // Second session can reserve 9 GiB (15 + 9 = 24 GiB global ceiling), but 10 GiB exceeds 24 GiB!
    assert!(s_worker
        .sync
        .raw_owned
        .export_budget()
        .disk
        .reserve_spool(&p_over, 10 * gib)
        .is_err());
    let lease_wk = s_worker
        .sync
        .raw_owned
        .export_budget()
        .disk
        .reserve_spool(&p2, 9 * gib)?;
    assert_eq!(shared_global.used_bytes(), 24 * gib);
    drop(lease_ui);
    drop(lease_wk);
    assert_eq!(shared_global.used_bytes(), 0);
    }
    Ok(())
}

#[test]
fn analysis_component_digest_matches_before_and_after_pmaic11_quantization() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let models = dir.path().join("models");
    fs::create_dir_all(&models)?;
    let photo_path = dir.path().join("sample.png");
    image::RgbaImage::from_pixel(16, 12, image::Rgba([120, 110, 100, 255])).save(&photo_path)?;

    let mut bank = vec![0u8; 16 * 12 * 68];
    bank[3] = 210;
    let flow = pm_ai::face_flow::FaceFlowField {
        width: 4,
        height: 4,
        flow_from_source: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        source_from_flow_rot: [1.0, 0.0, 0.0, 1.0],
        primary_xy: vec![0.123456; 4 * 4 * 2],
        subtle_xy: vec![-0.43219; 4 * 4 * 2],
    };
    let smooth = pm_ai::face_flow::FaceFlowField {
        width: 4,
        height: 4,
        flow_from_source: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        source_from_flow_rot: [1.0, 0.0, 0.0, 1.0],
        primary_xy: vec![0.77777; 4 * 4 * 2],
        subtle_xy: Vec::new(),
    };
    let fresh = PhotoAnalysis {
        context: pm_ai::AIContext {
            model: pm_ai::analyzer::MODEL_REVISION.to_string(),
            faces: vec![pm_ai::Face {
                bbox: [2.0, 2.0, 12.0, 10.0],
                score: 0.99,
                kps: [[0.0; 2]; 5],
                landmarks: vec![],
                landmarks_194: None,
                visibility_142: None,
                pose_euler: None,
                skin_tone: [0.5; 3],
                person_id: None,
                instance_id: None,
                regions: None,
            }],
            ..Default::default()
        },
        source_width: 16,
        source_height: 12,
        proxy_width: 16,
        proxy_height: 12,
        person_count: 1,
        face_mask_rgba: None,
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces: [0, -1, -1, -1],
        person_previews: [Some(Vec::new()), None, None, None],
        face_flows: vec![Some(flow)],
        face_smooth_flows: vec![Some(smooth.clone())],
        body_slim_flows: vec![Some(smooth)],
        body_shaping_materials: Vec::new(),
    };

    let d_fresh = crate::cache_hub::compute_analysis_component_digest(&fresh);
    let store = pm_cache::CacheStore::open(&dir.path().join("pm-cache"))?;
    let key = pm_ai::analysis_cache::AnalysisCacheKey::for_photo(&photo_path, &models).unwrap();
    pm_ai::analysis_cache::write_to_store(&store, &key, &fresh, pm_cache::PinLevel::SoftProject)?;
    let restored = pm_ai::analysis_cache::read_from_store(&store, &key)
        .expect("PMAIC11 roundtrip must succeed");
    let d_restored = crate::cache_hub::compute_analysis_component_digest(&restored);
    assert_eq!(d_fresh, d_restored);
    Ok(())
}

#[test]
fn geometry_sidecar_required_prepares_warp_field_without_retouch_sliders() -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    struct WarpTrackingBackend {
        identity: pm_render_contract::GpuIdentity,
        has_warp: AtomicBool,
    }
    impl pm_engine::backend::RawDenoiseBackend for WarpTrackingBackend {}
    impl RenderBackend for WarpTrackingBackend {
        fn backend_identity(&self) -> &pm_render_contract::GpuIdentity { &self.identity }
        fn renderer_state(&self) -> Result<pm_render_contract::RendererState> {
            Ok(pm_render_contract::RendererState::Ready)
        }
        fn load_source(&self, _: &pm_engine::DecodedImage) -> Result<()> { Ok(()) }
        fn source_size(&self) -> Option<(u32, u32)> { Some((32, 24)) }
        fn source_identity(&self) -> Option<(u64, u64)> { Some((1, 1)) }
        fn output_size(&self, _: &AdjustParams) -> Result<(u32, u32)> { Some((32, 24)).context("size") }
        fn render_preview_rgba(&self, width: u32, height: u32, p: &AdjustParams) -> Result<pm_engine::Frame> {
            if p.body_fluency != 0.0 && !self.has_warp.load(Ordering::Acquire) {
                anyhow::bail!("wgpu field bodyFluency requires an SDK-prepared geometry sidecar");
            }
            Ok(pm_engine::Frame {
                width,
                height,
                rgba: vec![96; (width * height * 4) as usize],
                gpu_ms: 0.0,
                mip: 0,
            })
        }
        fn render_region_rgba(&self, _: u32, _: u32, width: u32, height: u32, p: &AdjustParams) -> Result<pm_engine::Frame> {
            self.render_preview_rgba(width, height, p)
        }
        fn set_curve_points(&self, _: u8, _: &[(f32, f32)]) -> Result<()> { Ok(()) }
        fn set_local_curve_points(&self, _: u8, _: u8, _: &[(f32, f32)]) -> Result<()> { Ok(()) }
        fn set_face_mask_rgba(&self, _: u32, _: u32, _: &[u8]) -> Result<()> { Ok(()) }
        fn set_selected_face_mask_rgba(&self, _: u32, _: u32, _: &[u8], _: f32) -> Result<()> { Ok(()) }
        fn set_local_mask_bank(&self, _: u32, _: u32, _: u16, _: &[u8]) -> Result<()> { Ok(()) }
        fn set_custom_mask_bank(&self, _: u32, _: u32, _: u16, _: &[u8]) -> Result<()> { Ok(()) }
        fn set_custom_mask_document_for_crop(&self, _: pm_render_contract::CustomMaskDocument, _: Option<u8>, _: Option<CropSettings>) -> Result<Option<Vec<u8>>> { Ok(None) }
        fn set_geometry_anchors(&self, _: &[[[f32; 4]; 64]]) -> Result<()> { Ok(()) }
        fn set_warp_field(&self, _: u32, _: u32, _: &[f32]) -> Result<()> {
            self.has_warp.store(true, Ordering::Release);
            Ok(())
        }
        fn replace_automatic_inpaint_patches(&self, _: &[([u32; 4], &[u8])]) -> Result<()> { Ok(()) }
        fn apply_remove_operation(&self, _: &pm_render_contract::RemoveOperation) -> Result<u64> { Ok(0) }
        fn remove_patch(&self, _: &pm_render_contract::RemoveOperation) -> Result<Vec<u8>> { Ok(Vec::new()) }
        fn remove_scores(&self, _: &pm_render_contract::RemoveOperation) -> Result<[f32; 48]> { Ok([0.0; 48]) }
        fn export_rgba(&self, p: &AdjustParams) -> Result<pm_engine::Frame> {
            self.render_preview_rgba(32, 24, p)
        }
        fn export_hdr_f32(&self, _: &AdjustParams) -> Result<pm_engine::hdr::HdrFrame> { unreachable!() }
        fn repair_state(&self) -> Result<(u64, u64, u64)> { Ok((0, 0, 0)) }
        fn inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> { Ok(Vec::new()) }
        fn automatic_inpaint_patches_snapshot(&self) -> Result<Vec<([u32; 4], Vec<u8>, bool)>> { Ok(Vec::new()) }
        fn replace_inpaint_patches(&self, _: &[([u32; 4], Vec<u8>, bool)]) -> Result<()> { Ok(()) }
    }
    let dir = directory()?;
    let img = dir.path().join("geometry.png");
    photo(&img, 64)?;
    let mut sdk = Session::new(SdkConfig::default())?;
    sdk.engine = Some(Box::new(WarpTrackingBackend {
        identity: pm_render_contract::GpuIdentity {
            backend: "test-wgpu-contract".into(),
            device_index: -1,
            name: "Warp Contract Mock".into(),
            uuid: String::new(),
            compute_capability_major: 0,
            compute_capability_minor: 0,
            cuda_driver_api_version: 0,
            nvidia_kernel_driver: String::new(),
            halide_target: String::new(),
            ptx_target: String::new(),
            platform_name: String::new(),
            platform_vendor: String::new(),
            device_vendor: String::new(),
            device_type: String::new(),
        },
        has_warp: AtomicBool::new(false),
    }));
    sdk.open(&img)?;
    let mut recipe = Recipe::default();
    recipe.params.body_fluency = 25.0;
    let frame = sdk.render_preview(&recipe, PreviewOptions { max_width: 32, max_height: 24, neutral_compare: false })?;
    assert_eq!(frame.width, 32);
    Ok(())
}
