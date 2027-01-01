use super::*;
use crate::{PreviewOptions, Recipe, RenderBackendKind, SdkConfig};
use serde_json::json;

#[test]
#[ignore = "requires installed model/ORT, GPU, local 512x512 DNG and DCP fixtures"]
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
        } else {
            capture_blended(accepted, amount, &directory)?;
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
    }
    fs::copy(cleaned_spool(&sdk)?, directory.join("cleaned.f32"))?;
    let tone = render_tone_crop(&mut sdk, options, &directory)?;
    let renderer = serde_json::to_value(sdk.engine.as_ref().unwrap().backend_identity())?;
    let profiles = super::profiles::run(&mut sdk, &directory)?;
    let identities = super::identities::run(&mut sdk, &directory)?;
    let faults = super::faults::run(&mut sdk, &directory, &photo)?;
    fs::write(
        directory.join("actual-report.json"),
        serde_json::to_vec_pretty(&json!({
            "multi_amount_passed":true,"calibration_nn_calls":3,"amount_nn_delta":0,"rows":rows,
            "tone_crop":tone,"faults":faults,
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
    Ok(())
}

fn cleaned_spool(sdk: &Session) -> Result<PathBuf> {
    let root = sdk
        .sync
        .raw_owned
        .directory
        .as_ref()
        .context("RAW directory")?;
    for entry in fs::read_dir(root.path())? {
        let path = entry?.path();
        if path.to_string_lossy().ends_with(".cleaned.f32") {
            return Ok(path);
        }
    }
    anyhow::bail!("missing cleaned F32 spool")
}

fn capture_blended(accepted: &Accepted, amount: f32, directory: &Path) -> Result<()> {
    let raw = &accepted.input.owners.raw;
    let meta = &accepted.input.epoch.metadata;
    ensure!(
        meta.tiles(raw.width, raw.height).len() == 1 && meta.crop == [0, 0, 512, 512],
        "this photographic fixture is explicitly one 512x512 sensor crop"
    );
    let extent = pm_render_contract::RenderExtent {
        width: meta.crop[2],
        height: meta.crop[3],
    };
    let mut pixels = vec![0; extent.pixels() as usize * 16];
    accepted.lineage.read_source_window(
        SourceWindow {
            origin: [0, 0],
            extent,
        },
        &mut pixels,
    )?;
    fs::write(
        directory.join(format!("amount-{amount}.blended.f32")),
        pixels,
    )?;
    Ok(())
}

fn render_tone_crop(
    sdk: &mut Session,
    options: PreviewOptions,
    directory: &Path,
) -> Result<serde_json::Value> {
    let mut recipe = Recipe::default();
    recipe.params.exposure = 0.23;
    recipe.params.highlights = -17.;
    recipe.params.shadows = 11.;
    recipe.params.noise_reduction = 14.;
    recipe.params.dehaze = 7.;
    recipe.params.crop.rect = pm_engine::crop::CropRect {
        x: 0.1,
        y: 0.1,
        width: 0.8,
        height: 0.8,
    };
    let frame = sdk.render_preview(&recipe, options)?;
    let file = "tone-crop.rgba8";
    fs::write(directory.join(file), &frame.rgba)?;
    Ok(json!({"file":file,"size":[frame.width,frame.height]}))
}

#[test]
#[ignore = "requires an isolated process with an actual CUDA or failed-CUDA session"]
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
