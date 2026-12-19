//! Actual public SDK mid-file-job failure checks, never a synthetic renderer or case hook.
use super::*;
use std::sync::Mutex;

#[test]
#[ignore = "real WGPU + qualified blemish model; second-tile cancellation/input mutation and row-encoder quota failure"]
fn public_session_mid_job_failures_preserve_accepted_witness() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("PM_SDK_BOUNDED_QA_ROOT").context("QA output required")?).join("transactions");
    fs::create_dir_all(&root)?;
    let source = root.join("source.png");
    let image = image::RgbaImage::from_fn(601, 533, |x, y| image::Rgba([
        ((x * 3 + y + 37) % 256) as u8, ((y * 4 + x + 19) % 256) as u8,
        (((x + y) * 2 + 11) % 256) as u8, 255,
    ]));
    let mut sdk = Session::new(SdkConfig { backend: Backend::Cpu, render_backend: Some(RenderBackendKind::Wgpu),
        retouch_models_dir: Some(PathBuf::from(std::env::var_os("PM_SDK_BOUNDED_MODELS").context("qualified model directory required")?)),
        ..Default::default() })?;
    let mut rows = Vec::new();
    for failure in ["cancel", "source-stale", "encode-quota"] {
        image.save(&source)?;
        sdk.open(&source)?;
        let mut bank = vec![0; 68]; bank[pm_ai::body_parser::LocalToneSemantic::Hair as usize] = 255;
        install_analysis(&mut sdk, Arc::new(PhotoAnalysis {
            context: Default::default(), source_width: 601, source_height: 533, proxy_width: 1, proxy_height: 1,
            person_count: 1, face_mask_rgba: None, local_tone_bank: Some(bank), hat_mask: None, fine_masks: Default::default(), retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1], person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(), face_smooth_flows: Vec::new(), body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        }))?;
        sdk.tools.repair.push_stroke(repair::RepairStroke { mode: repair::RepairMode::Stamp,
            blend_mode: repair::CloneBlendMode::Normal, points: vec![[0.84, 0.5]], radius: 0.08,
            feather: 0.3, opacity: 1., source_offset: Some([-0.15, 0.]) }, None);
        let mut recipe = Recipe::default(); recipe.params.retouch_blemish = 23.;
        recipe.params.hair_color_preset = 3.; recipe.params.hair_color_amount = 38.;
        recipe.params.exposure = 0.25;
        let params = sdk.prepare_recipe(&recipe, false)?;
        // Existing full API intentionally publishes a real accepted cache to preserve.
        sdk.render_retouch_models(&recipe, &params, retouch::View::Full)?;
        let witness = sdk.capture_revision_witness()?.context("prepared witness")?;
        let source_before = fs::read(&source)?;
        let budget = sdk.sync.raw_owned.export_budget();
        let disk = budget.disk.clone();
        let held = Arc::new(Mutex::new(Vec::new())); let leases = held.clone();
        let triggered = Arc::new(Mutex::new(false)); let signal = triggered.clone();
        let source_path = source.clone(); let cancel = sdk.cancellation_token(); let token = cancel.clone();
        let directory = root.clone();
        sdk.set_progress_handler(Some(Arc::new(move |progress| {
            if progress.operation != "export" || progress.stage != "render" || progress.fraction <= 0.3 { return; }
            let mut triggered = signal.lock().unwrap(); if *triggered { return; } *triggered = true;
            match failure {
                "cancel" => { token.cancel(); token.reset(); },
                "source-stale" => fs::write(&source_path, b"source replaced during second tile").unwrap(),
                "encode-quota" => leases.lock().unwrap().push(disk.reserve_spool(&directory.join("unallocated-test-quota"),
                    16 * 1024 * 1024 * 1024 - 6 * 1024 * 1024 - disk.used_bytes()).unwrap()),
                _ => unreachable!(),
            }
        })));
        let target = root.join(format!("{failure}.{}", if failure == "encode-quota" { "jpg" } else { "png" }));
        fs::write(&target, b"old target sentinel")?;
        let error = sdk.export(&recipe, ExportOptions { path: target.clone(),
            format: if failure == "encode-quota" { "jpg" } else { "png" }.into(), quality: 95 }).unwrap_err();
        sdk.set_progress_handler(None);
        let verify = sdk.verify_revision_witness(&witness);
        let after = sdk.revision_snapshot()?.context("retained witness")?;
        let row = serde_json::json!({ "case": failure, "secondTileReached": *triggered.lock().unwrap(),
            "error": format!("{error:#}"), "typedCancellation": error.is::<SdkCancellation>(),
            "sentinelPreserved": fs::read(&target)? == b"old target sentinel", "witnessExact": verify.is_ok(),
            "verificationError": verify.err().map(|e| format!("{e:#}")), "before": witness.snapshot, "after": after });
        eprintln!("PUBLIC SDK MID-JOB {failure}: {}", serde_json::to_string(&row)?); rows.push(row);
        fs::write(&source, &source_before)?;
        drop(held); assert_eq!(budget.disk.used_bytes(), 0);
        cancel.reset();
    }
    fs::write(root.join("report.json"), serde_json::to_vec_pretty(&rows)?)?;
    anyhow::ensure!(rows.iter().all(|r| r["secondTileReached"] == true && r["sentinelPreserved"] == true
        && r["witnessExact"] == true), "mid-job failure changed accepted native/SDK witness; exact before/after retained");
    sdk.close(); Ok(())
}
