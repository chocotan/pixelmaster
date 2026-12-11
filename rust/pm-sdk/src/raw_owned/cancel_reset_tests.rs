use super::*;
use crate::{PreviewOptions, Recipe, RenderBackendKind, SdkCancellation, SdkConfig};

#[test]
#[ignore = "real local DNG/installed RawNIND/ORT/GPU; revision-cancellation-contract QA"]
fn actual_nn_postguard_rejects_cancel_reset_then_reuses_real_session() -> Result<()> {
    let directory = PathBuf::from(std::env::var_os("PM_SDK_RAW_QA").context("PM_SDK_RAW_QA")?);
    fs::create_dir_all(&directory)?;
    let mut sdk = Session::new(SdkConfig {
        render_backend: Some(RenderBackendKind::Wgpu),
        backend: Backend::Cpu,
        models_dir: Some(PathBuf::from(
            std::env::var_os("PM_SDK_RAW_MODELS").context("PM_SDK_RAW_MODELS")?,
        )),
        ort_library: Some(PathBuf::from(
            std::env::var_os("ORT_DYLIB_PATH").context("ORT_DYLIB_PATH")?,
        )),
        cache_dir: Some(directory.join("cache")),
        ..Default::default()
    })?;
    sdk.open(PathBuf::from(
        std::env::var_os("PM_SDK_RAW_PHOTO").context("PM_SDK_RAW_PHOTO")?,
    ))?;
    let options = PreviewOptions {
        max_width: 64,
        max_height: 64,
        ..Default::default()
    };
    let mut recipe = Recipe::default();
    let original = sdk.render_preview(&recipe, options)?;
    let witness = sdk.capture_revision_witness()?.context("source witness")?;
    let queued = sdk.cancel.capture();
    CANCEL_AFTER_NN.store(true, Ordering::Release);
    RESET_AFTER_NN.store(true, Ordering::Release);
    recipe.params.ai_denoise_amount = 37.;
    let error = sdk.render_preview(&recipe, options).unwrap_err();
    ensure!(
        error.is::<SdkCancellation>(),
        "actual NN guard lost typed cancellation: {error:#}"
    );
    ensure!(
        !sdk.cancel.is_cancelled(),
        "callback reset did not clear the future-request flag"
    );
    ensure!(
        sdk.sync.raw_owned.accepted.is_none(),
        "old NN revived and published a RAW source"
    );
    ensure!(
        sdk.cancel.check_stamp(&queued).is_err(),
        "queued request revived"
    );
    sdk.verify_revision_witness(&witness)?;
    let pending = sdk
        .sync
        .raw_owned
        .input
        .as_ref()
        .context("retained actual NN input")?
        .clone();
    let model = pending.owners.model.lock().unwrap();
    let model_ref = model.as_ref().unwrap();
    let attempts = model_ref.execution_stats().attempts();
    let session = model_ref.identity().load_session_id();
    ensure!(
        attempts == 4,
        "expected three existing calibration calls and one actual inference"
    );
    drop(model);
    let recovered = sdk.render_preview(&recipe, options)?;
    let accepted = sdk.revision_snapshot()?.context("accepted snapshot")?;
    let raw = accepted
        .sdk
        .raw
        .as_ref()
        .context("real accepted RAW lineage")?;
    ensure!(
        raw.model_session == session
            && raw.transaction
                == sdk
                    .sync
                    .raw_owned
                    .accepted
                    .as_ref()
                    .unwrap()
                    .lineage
                    .epoch()
                    .transaction,
        "public snapshot differs from exact accepted lineage/session"
    );
    let model = pending.owners.model.lock().unwrap();
    let model_ref = model.as_ref().unwrap();
    ensure!(
        model_ref.execution_stats().attempts() == attempts + 1,
        "retry did not reuse the same loaded session"
    );
    let final_attempts = model_ref.execution_stats().attempts();
    drop(model);
    // Actual sidecar publication changes aux/tensor; amount reuse runs no additional NN.
    sdk.engine
        .as_ref()
        .unwrap()
        .set_local_mask_bank(1, 1, 68, &[0; 68])?;
    sdk.render_preview(&recipe, options)?;
    let after_aux = sdk.revision_snapshot()?.unwrap();
    let next = after_aux.sdk.raw.as_ref().unwrap();
    ensure!(
        next.transaction.auxiliary_revision != raw.transaction.auxiliary_revision
            && next.transaction.tensor_revision != raw.transaction.tensor_revision,
        "actual aux reauthorization did not advance its own transaction fields"
    );
    ensure!(
        pending
            .owners
            .model
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .execution_stats()
            .attempts()
            == final_attempts,
        "aux replay ran NN"
    );
    fs::write(directory.join("original.rgba8"), &original.rgba)?;
    fs::write(directory.join("recovered.rgba8"), &recovered.rgba)?;
    fs::write(
        directory.join("cancel-reset-report.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "typedCancellation": format!("{error:#}"), "cancelResetRejectedAfterActualInference": true,
            "oldSourceAndAcceptedWitnessPreserved": true, "loadedSession": session,
            "calibrationCalls": 3, "cancelledActualCalls": 1, "retryActualCalls": 1, "auxReplayNnDelta": 0,
            "size": [original.width, original.height], "accepted": accepted, "afterAux": after_aux
        }))?,
    )?;
    Ok(())
}
