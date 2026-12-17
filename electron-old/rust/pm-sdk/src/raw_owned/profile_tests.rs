//! Public DCP preparation and shared-session lifecycle; all image evaluation stays in GPU code.
use super::*;
use crate::{PreviewOptions, Recipe};
use serde_json::{json, Value};

fn calls(sdk: &Session) -> u64 {
    sdk.sync
        .raw_owned
        .loaded_model
        .as_ref()
        .unwrap()
        .executor
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .execution_stats()
        .attempts()
}
pub(super) fn current_spool(sdk: &Session, cleaned: bool) -> Result<PathBuf> {
    fs::read_dir(
        sdk.sync
            .raw_owned
            .directory
            .as_ref()
            .context("RAW directory")?
            .path(),
    )?
    .map(|entry| entry.map(|entry| entry.path()))
    .collect::<std::io::Result<Vec<_>>>()?
    .into_iter()
    .find(|path| {
        path.extension().is_some_and(|ext| ext == "f32")
            && path.to_string_lossy().ends_with(".cleaned.f32") == cleaned
    })
    .context("current profiled F32 spool")
}
pub(super) fn run(sdk: &mut Session, directory: &Path) -> Result<Value> {
    let source = PathBuf::from(std::env::var_os("PM_SDK_RAW_DCP").context("PM_SDK_RAW_DCP")?);
    let path = directory.join("profile-active.dcp");
    fs::copy(source, &path)?;
    let baseline_calls = calls(sdk);
    let session_id = sdk
        .sync
        .raw_owned
        .loaded_model
        .as_ref()
        .unwrap()
        .executor
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .identity()
        .load_session_id();
    let reservation = Arc::downgrade(
        &sdk.sync
            .raw_owned
            .loaded_model
            .as_ref()
            .unwrap()
            .reservation,
    );
    let options = PreviewOptions {
        max_width: 256,
        max_height: 256,
        ..Default::default()
    };
    let mut recipe = Recipe {
        dcp_profile_path: Some(path.clone()),
        ..Default::default()
    };
    recipe.params.profile_amount = 100.;
    let profiled_original = sdk.render_preview(&recipe, options)?;
    let original_arc = sdk
        .sync
        .raw_owned
        .original
        .as_ref()
        .context("captured profiled original")?
        .clone();
    ensure!(calls(sdk) == baseline_calls, "DCP zero must not run NN");
    let mut rows = Vec::new();
    for amount in [100., 37., 100., 37., 0., 0.] {
        recipe.params.ai_denoise_amount = amount;
        let frame = sdk.render_preview(&recipe, options)?;
        let accepted = sdk
            .sync
            .raw_owned
            .accepted
            .as_ref()
            .context("profiled RAW accepted")?;
        ensure!(
            accepted.input.epoch.model.session == session_id && calls(sdk) == baseline_calls + 1,
            "profiled amount/repeat/zero reloaded, recalibrated or reran NN"
        );
        ensure!(
            Arc::ptr_eq(
                &reservation.upgrade().context("original runtime lease")?,
                accepted.input.residents.session()
            ),
            "DCP duplicated runtime reservation"
        );
        let profile = accepted
            .input
            .profile
            .as_ref()
            .context("complete GPU DCP attachment")?;
        ensure!(
            profile.key().source
                == (
                    accepted.input.epoch.raw.source_id,
                    accepted.input.epoch.raw.revision
                )
                && profile.key().crop == accepted.input.epoch.metadata.crop
                && f32::from_bits(profile.key().profile_amount_bits) == 100.,
            "profile identity mismatch"
        );
        if amount == 0. {
            let mut reader = accepted.input.original.lock().unwrap();
            let descriptor = reader.descriptor();
            ensure!(
                descriptor.element_type == ElementType::F32,
                "profiled original reader was quantized"
            );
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
                "profiled zero did not restore the exact captured original F32"
            );
            ensure!(frame.rgba == profiled_original.rgba,
                "profiled zero differs from original at strict zero");
        }
        if amount == 100. {
            let descriptor = accepted.input.original.lock().unwrap().descriptor();
            let mut pixels = vec![0; descriptor.extent.pixels() as usize * 16];
            accepted.lineage.read_source_window(SourceWindow {
                origin: [0, 0], extent: descriptor.extent,
            }, &mut pixels)?;
            fs::write(directory.join("profiled-cleaned.f32"), pixels)?;
        }
        let native = super::reference::compare_profiled(sdk, amount, &frame.rgba, directory)?;
        ensure!(
            native["passed"] == true,
            "profiled Native-v2 product comparison failed"
        );
        rows.push(
            json!({"amount":amount,"attempts":calls(sdk),"native_product":native,
            "profile_sha256":profile.key().profile_sha256}),
        );
    }
    let retained = sdk
        .sync
        .raw_owned
        .accepted
        .as_ref()
        .unwrap()
        .lineage
        .clone();
    recipe.params.profile_amount = 75.;
    recipe.params.ai_denoise_amount = 37.;
    sdk.render_preview(&recipe, options)?;
    ensure!(
        calls(sdk) == baseline_calls + 2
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
                == session_id,
        "DCP strength change must rebuild cleaned through the same session"
    );
    let before_replacement = sdk.engine.as_ref().unwrap().raw_source_stamp()?;
    let mut bytes = fs::read(&path)?;
    bytes.push(0); // Trailing TIFF padding preserves profile math while changing the exact input identity.
    fs::write(&path, bytes)?;
    sdk.render_preview(&recipe, options)?;
    ensure!(
        calls(sdk) == baseline_calls + 3
            && sdk.engine.as_ref().unwrap().raw_source_stamp()?.content
                != before_replacement.content,
        "changed DCP bytes reused stale cleaned evidence"
    );
    ensure!(
        original_arc.pixels_f16.len() > 0,
        "retained exact original Arc disappeared"
    );
    drop(retained);
    drop(original_arc);
    recipe.dcp_profile_path = None;
    sdk.render_preview(&recipe, options)?;
    recipe.params.ai_denoise_amount = 0.;
    sdk.render_preview(&recipe, options)?;
    ensure!(
        calls(sdk) == baseline_calls + 4,
        "restoring unprofiled development has the wrong NN count"
    );
    Ok(
        json!({"passed":true,"profile_rows":rows,"same_session":session_id,
        "shared_runtime_reservation":true,"amount_nn_delta":0,"profile_changes_nn_delta":4,
        "profile_strength_rebuilt":true,"profile_file_replacement_rebuilt":true,
        "zero_exact_profiled_original_f32":true,
        "native_gate_scope":"Unified Native-v2 renderer consumes the captured GPU-developed F32 cleaned source; independent DCP math validation belongs to task124's GPU DCP contract tests"}),
    )
}
