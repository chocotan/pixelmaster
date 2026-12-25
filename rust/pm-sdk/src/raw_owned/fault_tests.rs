use super::*;
use crate::{PreviewOptions, Recipe};
use serde_json::{json, Value};

fn count(sdk: &Session) -> u64 {
    sdk.sync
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
}
fn accepted_frame(sdk: &Session, amount: f32) -> Result<Vec<u8>> {
    let params = AdjustParams {
        ai_denoise_amount: amount,
        ..Default::default()
    };
    Ok(sdk
        .engine
        .as_ref()
        .unwrap()
        .render_preview_rgba(256, 256, &params)?
        .rgba)
}
fn preview(sdk: &mut Session, params: &AdjustParams) -> Result<crate::RenderedFrame> {
    let recipe = Recipe {
        params: params.clone(),
        ..Default::default()
    };
    sdk.render_preview(
        &recipe,
        PreviewOptions {
            max_width: 256,
            max_height: 256,
            ..Default::default()
        },
    )
}
fn retained_pins(sdk: &Session) -> (Vec<(usize, u32, RawSourceStamp)>, u64, u64) {
    let state = &sdk.sync.raw_owned;
    let sources = state.accepted.iter().chain(state.replay.iter())
        .map(|a| (Arc::as_ptr(&a.input) as usize, a.amount.to_bits(), a.lineage.accepted_stamp()))
        .collect();
    (sources, state.budget.host.used_bytes(), state.budget.disk.used_bytes())
}
pub(super) fn run(sdk: &mut Session, directory: &Path, photo: &Path) -> Result<Value> {
    let zero = accepted_frame(sdk, 0.)?;
    let initial_pins = retained_pins(sdk);
    let initial_calls = count(sdk);
    let initial_stamp = sdk.engine.as_ref().unwrap().raw_source_stamp()?;
    let params = AdjustParams {
        // Exercise fresh replay allocation rather than a previously accepted amount's material.
        ai_denoise_amount: 73.,
        ..Default::default()
    };

    sdk.cancel.cancel();
    assert!(preview(sdk, &params).is_err());
    sdk.cancel.reset();
    ensure!(retained_pins(sdk) == initial_pins, "pre-cancel changed accepted/replay pins or leases");
    ensure!(
        sdk.engine.as_ref().unwrap().raw_source_stamp()? == initial_stamp
            && accepted_frame(sdk, 0.)? == zero,
        "pre-cancel changed old accepted frame"
    );

    // Fill the SAME retained quota; no second pretend pool is used for fault injection.
    let used = sdk.sync.raw_owned.budget.disk.used_bytes();
    let disk = sdk.sync.raw_owned.budget.disk.reserve_spool(
        &directory.join("unbound-disk-filler"),
        16 * 1024 * 1024 * 1024 - used - 1,
    )?;
    let disk_error = preview(sdk, &params).unwrap_err().to_string();
    ensure!(
        disk_error.contains("disk quota"),
        "expected real shared disk quota rejection: {disk_error}"
    );
    drop(disk);
    ensure!(retained_pins(sdk) == initial_pins, "disk rejection changed accepted/replay pins or leases");
    ensure!(
        sdk.engine.as_ref().unwrap().raw_source_stamp()? == initial_stamp
            && accepted_frame(sdk, 0.)? == zero,
        "quota reject changed old accepted frame"
    );

    let used = sdk.sync.raw_owned.budget.host.used_bytes();
    let host = sdk
        .sync
        .raw_owned
        .budget
        .host
        .reserve(3 * 1024 * 1024 * 1024 - used - 1)?;
    let host_error = preview(sdk, &params).unwrap_err().to_string();
    ensure!(
        host_error.contains("host budget"),
        "expected real shared host quota rejection: {host_error}"
    );
    drop(host);
    ensure!(retained_pins(sdk) == initial_pins, "host rejection changed accepted/replay pins or leases");
    ensure!(
        sdk.engine.as_ref().unwrap().raw_source_stamp()? == initial_stamp
            && accepted_frame(sdk, 0.)? == zero,
        "host reject changed old accepted frame"
    );

    let path = sdk.sync.raw_owned.path()?;
    {
        let accepted = sdk.sync.raw_owned.accepted.as_ref().unwrap();
        let mut check = |e: &ImageEpoch| {
            ensure!(e == accepted.lineage.epoch(), "full parent epoch");
            Ok(())
        };
        let engine = sdk.engine.as_ref().unwrap();
        let prepared = engine.prepare_raw_amount(RawAmountRequest {
            lineage: &accepted.lineage,
            bridge: &accepted.input.bridge,
            amount: 0.37,
            path: &path,
            budget: &sdk.sync.raw_owned.budget,
            guard: &mut check,
        })?;
        let mut reject = |_: &ImageEpoch| -> Result<()> {
            anyhow::bail!("injected final parent epoch rejection")
        };
        assert!(engine
            .publish_raw_source(prepared, &accepted.input.bridge, &mut reject)
            .is_err());
    }
    ensure!(
        sdk.engine.as_ref().unwrap().raw_source_stamp()? == initial_stamp
            && accepted_frame(sdk, 0.)? == zero,
        "final publish reject changed old accepted frame"
    );
    ensure!(retained_pins(sdk) == initial_pins, "final publish rejection changed accepted/replay pins or leases");
    let retry_error =
        crate::pipeline::run_with_renderer_retry(sdk, &Default::default(), |_| -> Result<()> {
            anyhow::bail!("injected renderer operation failure")
        })
        .unwrap_err()
        .to_string();
    ensure!(
        retry_error.contains("retry failed"),
        "Wgpu retry must fail explicitly"
    );
    ensure!(
        accepted_frame(sdk, 0.)? == zero,
        "renderer retry discarded accepted source"
    );

    sdk.engine
        .as_ref()
        .unwrap()
        .set_face_mask_rgba(1, 1, &[0; 4])?;
    let auxiliary = sdk.engine.as_ref().unwrap().raw_source_stamp()?;
    ensure!(
        auxiliary.auxiliary != initial_stamp.auxiliary,
        "test must advance a real sidecar epoch"
    );
    preview(sdk, &Default::default())?;
    ensure!(
        sdk.sync
            .raw_owned
            .accepted
            .as_ref()
            .unwrap()
            .lineage
            .accepted_stamp()
            == auxiliary,
        "caller must explicitly reauthorize the complete current epoch"
    );
    for coverage in [51, 211] {
        let mut bank = vec![0; 68];
        bank[3] = coverage;
        let decoded = sdk.doc.decoded.as_ref().unwrap();
        let analysis = Arc::new(pm_ai::analyzer::PhotoAnalysis {
            context: pm_ai::AIContext::default(),
            source_width: decoded.width,
            source_height: decoded.height,
            proxy_width: 1,
            proxy_height: 1,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: Some(bank),
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        });
        crate::pipeline::install_analysis(sdk, analysis.clone())?;
        preview(sdk, &Default::default())?;
        ensure!(
            Arc::ptr_eq(sdk.doc.analysis.as_ref().unwrap(), &analysis)
                && sdk
                    .sync
                    .raw_owned
                    .accepted
                    .as_ref()
                    .unwrap()
                    .lineage
                    .accepted_stamp()
                    == sdk.engine.as_ref().unwrap().raw_source_stamp()?,
            "analysis replacement did not reauthorize the complete current epoch"
        );
    }
    sdk.engine.as_ref().unwrap().trim_vram(true)?;
    preview(sdk, &Default::default())?;
    ensure!(
        accepted_frame(sdk, 0.)? == zero,
        "trim lost original/cleaned source"
    );
    assert_eq!(
        count(sdk),
        initial_calls,
        "quota/reject/reauthorize/trim/retry ran NN"
    );

    // Retain genuine old evidence (and its final FD leases) across a new SDK source.
    let old_reservation = Arc::downgrade(
        sdk.sync
            .raw_owned
            .accepted
            .as_ref()
            .unwrap()
            .input
            .residents
            .session(),
    );
    let (old_lineage, old_session, old_host, old_disk) = {
        let accepted = sdk.sync.raw_owned.accepted.as_ref().unwrap();
        let input = &accepted.input;
        (
            accepted.lineage.clone(),
            input.epoch.model.session,
            input.runtime.host_bytes
                + input.epoch.raw.byte_len
                + u64::from(input.epoch.metadata.crop[2])
                    * u64::from(input.epoch.metadata.crop[3])
                    * 16,
            u64::from(input.epoch.metadata.crop[2]) * u64::from(input.epoch.metadata.crop[3]) * 16,
        )
    };
    let second = photo.with_file_name("camera-crop-2.dng");
    sdk.open(&second)?;
    ensure!(
        sdk.sync.raw_owned.accepted.is_none(),
        "source change retained old cleaned authorization"
    );
    ensure!(
        sdk.sync.raw_owned.budget.host.used_bytes() == old_host
            && sdk.sync.raw_owned.budget.disk.used_bytes() == old_disk,
        "retained old raw/runtime/original/cleaned did not keep exactly one debit"
    );
    let source_two_original = accepted_frame(sdk, 0.)?;
    CANCEL_AFTER_NN.store(true, Ordering::Release);
    let cancel_error = preview(sdk, &params).unwrap_err().to_string();
    ensure!(
        sdk.cancel.is_cancelled(),
        "fault must cancel after actual owned NN"
    );
    sdk.cancel.reset();
    ensure!(
        sdk.sync.raw_owned.accepted.is_none() && accepted_frame(sdk, 0.)? == source_two_original,
        "cancelled actual NN replaced the accepted original"
    );
    let pending = sdk
        .sync
        .raw_owned
        .input
        .as_ref()
        .context("charged pending raw/session")?;
    let pending_session = pending.epoch.model.session;
    let cancelled_calls = pending
        .owners
        .model
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .execution_stats()
        .attempts();
    assert_eq!(
        pending_session, old_session,
        "cross-source must reuse the actual calibrated session"
    );
    assert!(
        Arc::ptr_eq(
            &old_reservation
                .upgrade()
                .context("retained runtime lease")?,
            pending.residents.session()
        ),
        "cross-source duplicated the real runtime charge"
    );
    assert_eq!(
        cancelled_calls,
        initial_calls + 1,
        "source change must not recalibrate or reload"
    );
    preview(sdk, &params)?;
    assert_eq!(
        count(sdk),
        cancelled_calls + 1,
        "retry must reuse calibrated same session with fresh ticket IDs"
    );
    let mut recipe = Recipe::default();
    recipe.params.ai_denoise_amount = 100.;
    let second_frame = sdk.render_preview(
        &recipe,
        PreviewOptions {
            max_width: 256,
            max_height: 256,
            ..Default::default()
        },
    )?;
    fs::write(directory.join("source-two.rgba8"), &second_frame.rgba)?;
    let second_calls = count(sdk);
    let retained_frame = second_frame.rgba.clone();
    sdk.close();
    ensure!(
        retained_frame == second_frame.rgba,
        "retained SDK frame changed on close"
    );
    ensure!(
        sdk.sync.raw_owned.budget.host.used_bytes() == old_host
            && sdk.sync.raw_owned.budget.disk.used_bytes() == old_disk,
        "close prematurely released external old-reader leases"
    );
    let last_alias = old_lineage.clone();
    drop(old_lineage);
    ensure!(
        sdk.sync.raw_owned.budget.host.used_bytes() == old_host
            && sdk.sync.raw_owned.budget.disk.used_bytes() == old_disk,
        "reader alias prematurely released the final FD/runtime leases"
    );
    drop(last_alias);
    ensure!(
        sdk.sync.raw_owned.budget.host.used_bytes() == 0
            && sdk.sync.raw_owned.budget.disk.used_bytes() == 0,
        "last old reader/FD did not release actual host/disk leases"
    );
    Ok(
        json!({"pre_cancel":true,"disk_quota_error":disk_error,"host_quota_error":host_error,
        "final_guard_reject_preserves_accepted":true,"renderer_retry_error":retry_error,
        "reauthorize_current_aux":true,"analysis_replacement_reauthorized":true,"trim_bitexact":true,"fault_nn_delta":0,
        "source_change_discards_old_authorization":true,"old_session":old_session,"new_session":pending_session,
        "cancel_after_actual_nn":cancel_error,"cancelled_session_attempts":cancelled_calls,"retry_attempts":second_calls,
        "retry_reused_calibrated_session":true,"cross_source_shared_same_session":true,
        "one_shared_runtime_reservation":true,"last_reader_alias_owns_final_lease":true,
        "close_retains_external_old_reader_lease":true,"last_fd_host_disk_zero":true,
        "actual_device_loss":false,"device_loss_limit":"no dyn RenderBackend fault-injection hook; not fabricated"}),
    )
}
