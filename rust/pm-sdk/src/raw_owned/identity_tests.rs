//! Replace only the QA-owned verified model copy; installed model bytes remain untouched.
use super::*;
use crate::{PreviewOptions, Recipe};
use serde_json::{json, Value};
use std::io::{Seek, SeekFrom, Write};

pub(super) fn run(sdk: &mut Session, directory: &Path) -> Result<Value> {
    let weights =
        pm_ai::model_paths::resolve_model_file(sdk.config.models()?, "rawnind_bayer.onnx");
    ensure!(
        weights.starts_with(directory),
        "identity fault must only touch this QA run's model copy"
    );
    let accepted = sdk
        .sync
        .raw_owned
        .accepted
        .as_ref()
        .context("old accepted before model replacement")?;
    let old_session = accepted.input.epoch.model.session;
    let old_calls = accepted
        .input
        .owners
        .model
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .execution_stats()
        .attempts();
    let lineage = accepted.lineage.clone();
    let old_runtime = Arc::downgrade(accepted.input.residents.session());
    let options = PreviewOptions {
        max_width: 256,
        max_height: 256,
        ..Default::default()
    };
    let before = sdk.render_preview(&Recipe::default(), options)?;
    let stamp = sdk.engine.as_ref().unwrap().raw_source_stamp()?;
    let backup = directory.join("verified-model-original.onnx");
    fs::rename(&weights, &backup)?;
    fs::copy(&backup, &weights)?;
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&weights)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(b"invalid!")?;
    file.sync_all()?;
    drop(file);
    let rejected = sdk.render_preview(&Recipe::default(), options).unwrap_err();
    ensure!(
        sdk.engine.as_ref().unwrap().raw_source_stamp()? == stamp
            && sdk
                .sync
                .raw_owned
                .accepted
                .as_ref()
                .unwrap()
                .input
                .epoch
                .model
                .session
                == old_session
            && sdk
                .sync
                .raw_owned
                .accepted
                .as_ref()
                .unwrap()
                .input
                .owners
                .model
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .execution_stats()
                .attempts()
                == old_calls,
        "invalid model replacement changed accepted source or ran NN"
    );
    let accepted_frame =
        sdk.engine
            .as_ref()
            .unwrap()
            .render_preview_rgba(256, 256, &Default::default())?;
    ensure!(
        accepted_frame.rgba == before.rgba,
        "invalid model replacement changed old accepted frame"
    );
    fs::copy(&backup, &weights)?;
    let mut recipe = Recipe::default();
    recipe.params.ai_denoise_amount = 37.;
    sdk.render_preview(&recipe, options)?;
    let current = sdk
        .sync
        .raw_owned
        .accepted
        .as_ref()
        .context("accepted replacement model")?;
    ensure!(
        current.input.epoch.model.session != old_session,
        "replaced model file revived old cleaned/session evidence"
    );
    let stats = current.input.owners.model.lock().unwrap().as_ref().unwrap().execution_stats();
    ensure!(
        stats.attempts() == 4 && stats.completed() == 4,
        "replacement model needs three actual calibration calls and one actual photo NN"
    );
    let new_session = current.input.epoch.model.session;
    ensure!(
        old_runtime.upgrade().is_some(),
        "retained old lineage lost its runtime lease"
    );
    drop(lineage);
    ensure!(
        old_runtime.upgrade().is_none(),
        "last old model reader retained an orphan runtime charge"
    );
    recipe.params.ai_denoise_amount = 0.;
    sdk.render_preview(&recipe, options)?;
    Ok(
        json!({"passed":true,"old_session":old_session,"new_session":new_session,
        "invalid_model_error":format!("{rejected:#}"),"old_accepted_unchanged":true,
        "verified_replacement_rebuilt_cleaned":true,"new_session_calls":4,"last_old_model_lease_released":true}),
    )
}
