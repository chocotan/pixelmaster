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
fn no_source_snapshot_is_lazy_even_with_unavailable_worker() -> Result<()> {
    let sdk = Session::new(SdkConfig {
        worker_path: Some(PathBuf::from("/unavailable/snapshot-must-stay-lazy")),
        ..Default::default()
    })?;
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
        retouch_patches: Vec::new(),
        slot_faces: [-1; 4],
        person_previews: std::array::from_fn(|_| None),
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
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
