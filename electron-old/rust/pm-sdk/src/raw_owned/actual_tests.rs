use super::*;
use crate::{PreviewOptions, Recipe, RenderBackendKind, SdkConfig};
use serde_json::json;

#[test]
#[ignore = "real installed model/ORT, GPU and locally packed photo DNG; ml/tools/verify_sdk_raw_owned.py"]
fn sdk_owned_actual_multi_amount() -> Result<()> {
    let directory = PathBuf::from(std::env::var_os("PM_SDK_RAW_QA").context("PM_SDK_RAW_QA")?);
    fs::create_dir_all(&directory)?;
    let photo = PathBuf::from(std::env::var_os("PM_SDK_RAW_PHOTO").context("PM_SDK_RAW_PHOTO")?);
    let config = SdkConfig {
        render_backend: Some(RenderBackendKind::Wgpu),
        backend: Backend::Cpu,
        models_dir: Some(PathBuf::from(
            std::env::var_os("PM_SDK_RAW_MODELS").context("PM_SDK_RAW_MODELS")?,
        )),
        cache_dir: Some(directory.join("cache")),
        ort_library: Some(PathBuf::from(
            std::env::var_os("ORT_DYLIB_PATH").context("ORT_DYLIB_PATH")?,
        )),
        ..Default::default()
    };
    ensure!(
        std::env::var_os("PM_AI_CPU").is_none(),
        "explicit CPU acceptance must not use PM_AI_CPU"
    );
    let mut sdk = Session::new(config)?;
    let info = sdk.open(&photo)?;
    fs::write(
        directory.join("photo.json"),
        serde_json::to_vec_pretty(&info)?,
    )?;
    let options = PreviewOptions {
        max_width: 256,
        max_height: 256,
        ..Default::default()
    };
    let mut recipe = Recipe::default();
    let original = sdk.render_preview(&recipe, options)?;
    fs::write(directory.join("original.rgba8"), &original.rgba)?;
    let mut attempts = None;
    let mut rows = Vec::new();
    let mut reference_rows = Vec::new();
    let mut material_identities = std::collections::BTreeMap::new();
    for amount in [50., 0., 100., 0., 50., 100., 0., 0.] {
        recipe.params.ai_denoise_amount = amount;
        let frame = sdk.render_preview(&recipe, options)?;
        let accepted = sdk
            .sync
            .raw_owned
            .accepted
            .as_ref()
            .context("owned accepted source")?;
        let content = accepted.lineage.accepted_stamp().content;
        if let Some(previous) = material_identities.insert(amount.to_bits(), content) {
            ensure!(previous == content, "repeated amount {amount} rebuilt its accepted native material");
        }
        let model = accepted.input.owners.model.lock().unwrap();
        let model_ref = model.as_ref().unwrap();
        let stats = model_ref.execution_stats();
        if let Some(previous) = attempts {
            assert_eq!(
                stats.attempts(),
                previous,
                "amount/repeat/zero must not run NN"
            );
        }
        attempts = Some(stats.attempts());
        assert_eq!(
            stats.completed(),
            4,
            "three calibration calls plus one owned photo NN"
        );
        assert_eq!(
            stats.attempts(),
            4,
            "the public amount loop must execute one photo NN"
        );
        fs::write(
            directory.join(format!("amount-{amount}.rgba8")),
            &frame.rgba,
        )?;
        if amount == 0. {
            let max = frame
                .rgba
                .iter()
                .zip(&original.rgba)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            let original_reader = &accepted.input.original;
            let mut reader = original_reader.lock().unwrap();
            let descriptor = reader.descriptor();
            let mut expected =
                vec![0; descriptor.extent.width as usize * descriptor.extent.height as usize * 16];
            reader.read_window(
                SourceWindow {
                    origin: [0, 0],
                    extent: descriptor.extent,
                },
                &mut expected,
            )?;
            drop(reader);
            let mut restored = vec![0; expected.len()];
            accepted.lineage.read_source_window(SourceWindow {
                origin: [0, 0], extent: descriptor.extent,
            }, &mut restored)?;
            ensure!(
                restored == expected,
                "zero replay did not restore exact original F32 source"
            );
            ensure!(max == 0, "zero frame differs from original by {max} LSB");
        }
        rows.push(json!({"amount":amount,"attempts":stats.attempts(),"completed":stats.completed(),
            "size":[frame.width,frame.height],"source_stamp":format!("{:?}",accepted.lineage.accepted_stamp())}));
        fs::write(
            directory.join("identity.json"),
            serde_json::to_vec_pretty(model_ref.identity())?,
        )?;
        fs::write(
            directory.join("runtime-estimate.json"),
            serde_json::to_vec_pretty(model_ref.runtime_estimate().unwrap())?,
        )?;
        drop(model);
        if !reference_rows
            .iter()
            .any(|r: &serde_json::Value| r["amount"].as_f64() == Some(f64::from(amount)))
        {
            reference_rows.push(super::reference::compare(
                &sdk,
                amount,
                &frame.rgba,
                &directory,
            )?);
        }
    }
    let tone = super::reference::compare_tone(&mut sdk, &directory)?;
    let renderer = serde_json::to_value(sdk.engine.as_ref().unwrap().backend_identity())?;
    let native_passed = tone["metrics"]["passed"] == true
        && reference_rows.iter().all(|row| {
            ["cleaned_float", "blended_float", "neutral_product"]
                .iter()
                .all(|key| row[key]["passed"] == true)
        });
    let profiles = super::profiles::run(&mut sdk, &directory)?;
    let identities = super::identities::run(&mut sdk, &directory)?;
    let faults = super::faults::run(&mut sdk, &directory, &photo)?;
    fs::write(
        directory.join("actual-report.json"),
        serde_json::to_vec_pretty(&json!({
            "multi_amount_passed":true,"calibration_nn_calls":3,"amount_nn_delta":0,"rows":rows,
            "native_reference":reference_rows,"native_tone":tone,"native_passed":native_passed,"faults":faults,
            "profiles":profiles,"identities":identities,
            "public_preview_without_ensure_workaround":true,
            "host_used":sdk.sync.raw_owned.budget.host.used_bytes(),
            "host_peak":sdk.sync.raw_owned.budget.host.peak_bytes(),
            "disk_used":sdk.sync.raw_owned.budget.disk.used_bytes(),
            "disk_peak":sdk.sync.raw_owned.budget.disk.peak_bytes(),
            "renderer":renderer,
            "explicit_cpu_config":true,"selection":"Backend::Cpu + Wgpu; no PM_AI_CPU environment override",
            "product_acceptance":false
        }))?,
    )?;
    ensure!(
        native_passed,
        "actual SDK Native-v2 comparison failed; report retained"
    );
    Ok(())
}

#[test]
#[ignore = "actual CUDA or failed-CUDA session; isolated provider process via ml/tools/verify_sdk_raw_owned.py"]
fn sdk_owned_actual_provider_rejection() -> Result<()> {
    let directory = PathBuf::from(std::env::var_os("PM_SDK_RAW_QA").context("PM_SDK_RAW_QA")?);
    fs::create_dir_all(&directory)?;
    let photo = PathBuf::from(std::env::var_os("PM_SDK_RAW_PHOTO").context("PM_SDK_RAW_PHOTO")?);
    let mut sdk = Session::new(SdkConfig {
        render_backend: Some(RenderBackendKind::Wgpu),
        backend: Backend::Auto,
        models_dir: Some(PathBuf::from(
            std::env::var_os("PM_SDK_RAW_MODELS").context("PM_SDK_RAW_MODELS")?,
        )),
        cache_dir: Some(directory.join("cache")),
        ort_library: Some(PathBuf::from(
            std::env::var_os("ORT_DYLIB_PATH").context("ORT_DYLIB_PATH")?,
        )),
        ..Default::default()
    })?;
    sdk.open(photo)?;
    let engine = sdk.engine.as_ref().unwrap();
    let before = engine
        .render_preview_rgba(256, 256, &Default::default())?
        .rgba;
    let stamp = engine.raw_source_stamp()?;
    let mut recipe = Recipe::default();
    recipe.params.ai_denoise_amount = 37.;
    let error = sdk
        .render_preview(
            &recipe,
            PreviewOptions {
                max_width: 256,
                max_height: 256,
                ..Default::default()
            },
        )
        .unwrap_err();
    let error = format!("{error:#}");
    let engine = sdk.engine.as_ref().unwrap();
    ensure!(
        engine.raw_source_stamp()? == stamp
            && engine
                .render_preview_rgba(256, 256, &Default::default())?
                .rgba
                == before,
        "provider/budget rejection changed the accepted frame"
    );
    ensure!(
        sdk.sync.raw_owned.input.is_none()
            && sdk.sync.raw_owned.loaded_model.is_none()
            && sdk.sync.raw_owned.budget.host.used_bytes() == 0
            && sdk.sync.raw_owned.budget.disk.used_bytes() == 0,
        "rejected unreserved runtime retained allocations or phantom leases"
    );
    let identity: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join("session-1-identity.json"))?)?;
    let mode =
        std::env::var("PM_SDK_RAW_EXPECT_PROVIDER").context("explicit provider expectation")?;
    if mode == "cuda" {
        ensure!(
            identity["registered_accelerator"] == "CUDA",
            "actual CUDA was not selected: {identity}"
        );
        ensure!(
            error.contains("budget") || error.contains("384 MiB pool") || error.contains("UUID"),
            "CUDA must reject on actual pool/physical-device evidence: {error}"
        );
    } else {
        ensure!(
            !identity["accelerator_failures"]
                .as_array()
                .context("provider failures")?
                .is_empty()
                && error.contains("fallback is not authorized"),
            "actual fallback must be explicit and rejected: {error}"
        );
    }
    fs::write(
        directory.join("provider-report.json"),
        serde_json::to_vec_pretty(&json!({
            "passed":true,"expected_provider_case":mode,"identity":identity,"error":error,
            "accepted_frame_preserved":true,"runtime_dropped":true,"host_used":0,"disk_used":0,
            "wgpu_uuid":engine.backend_identity().uuid,"automatic_cpu_switch":false
        }))?,
    )?;
    Ok(())
}
