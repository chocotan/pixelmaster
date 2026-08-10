use anyhow::{bail, Context, Result};
use pm_engine::{HalideClient, HalideEngine, ShutdownOutcome};
use pm_render_contract::{
    ElementType, ErrorCode, FailureAction, MappingDescriptor, MappingRole, RendererState,
    RevisionSnapshot, SealedMemfd, SidecarKind, SidecarRevisions, WireWorkerState,
    AOT_PIPELINE_REVISION, RENDER_SCHEMA_REVISION,
};
use serde_json::json;
use std::env;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

fn main() -> Result<()> {
    let worker_path = env::args()
        .nth(1)
        .context("usage: halideprotocol PATH_TO_PM_HALIDE_WORKER")?;
    let engine = HalideEngine::spawn(&worker_path)?;
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 2, 4, 77, 1)?;
    let source = SealedMemfd::create("pm-halide-protocol-source", descriptor, &[0; 32])?;
    let snapshot = RevisionSnapshot {
        source_id: 77,
        source_revision: 1,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 1,
        generation: 1,
    };
    engine.load_source(source, snapshot)?;
    let initial_health = engine.health()?;
    if initial_health != (WireWorkerState::Ready, Some(77)) {
        bail!("unexpected health after source load: {initial_health:?}");
    }
    let duplicate = SealedMemfd::create("pm-halide-duplicate-source", descriptor, &[0; 32])?;
    if engine.load_source(duplicate, snapshot).is_ok() || engine.state()? != RendererState::Ready {
        bail!("duplicate source revision was not rejected without a state transition");
    }
    let analysis_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 1, 1, 1, 77, 1)?;
    engine.load_sidecar(
        SidecarKind::SourceAnalysis,
        SealedMemfd::create(
            "pm-halide-protocol-source-analysis",
            analysis_descriptor,
            &[0; 4],
        )?,
    )?;
    let mask_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F16, 2, 2, 1, 77, 1)?;
    engine.load_sidecar(
        SidecarKind::AiMask,
        SealedMemfd::create("pm-halide-protocol-mask", mask_descriptor, &[0; 8])?,
    )?;
    let tensor_descriptor =
        MappingDescriptor::tight(MappingRole::AiTensor, ElementType::F32, 1, 1, 3, 77, 5)?;
    engine.load_sidecar(
        SidecarKind::TensorInput,
        SealedMemfd::create("pm-halide-protocol-tensor", tensor_descriptor, &[0; 12])?,
    )?;
    let render_snapshot = RevisionSnapshot {
        ai_revision: 1,
        sidecars: SidecarRevisions {
            ai_mask: 1,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..snapshot
    };
    let render_error = engine
        .request_frame(
            render_snapshot,
            pm_render_contract::RenderExtent::preview(2, 2)?,
        )
        .expect_err("U2 transport worker must not render before U3");
    if !format!("{render_error:#}").contains("Unsupported")
        || engine.state()? != RendererState::Ready
    {
        bail!("U2 render rejection did not prove current caches and restore Ready");
    }

    let newest_mask_descriptor = MappingDescriptor {
        revision: 2,
        ..mask_descriptor
    };
    engine.load_sidecar(
        SidecarKind::AiMask,
        SealedMemfd::create(
            "pm-halide-protocol-newest-mask",
            newest_mask_descriptor,
            &[0; 8],
        )?,
    )?;
    let stopped_pid = engine.worker_pid()?;
    signal(stopped_pid, libc::SIGSTOP)?;
    let interrupted_snapshot = RevisionSnapshot {
        ai_revision: 2,
        sidecars: SidecarRevisions {
            ai_mask: 2,
            ..render_snapshot.sidecars
        },
        params_revision: 3,
        generation: 3,
        ..render_snapshot
    };
    let started = Instant::now();
    let replay_error = engine
        .request_frame(
            interrupted_snapshot,
            pm_render_contract::RenderExtent::preview(2, 2)?,
        )
        .expect_err("stopped U2 worker must recover, then reject rendering before U3");
    if !format!("{replay_error:#}").contains("Unsupported") {
        bail!("automatic replay restored stale or missing sidecars");
    }
    let hang_detection = started.elapsed();
    if engine.last_recovery_code()? != Some(ErrorCode::Deadline) {
        bail!("preview timeout lost its structured Deadline classification");
    }
    if hang_detection > Duration::from_millis(750) {
        bail!("stopped worker exceeded the parent responsiveness gate");
    }
    let replay_health = engine.health()?;
    if engine.worker_pid()? == stopped_pid
        || engine.state()? != RendererState::Ready
        || replay_health != (WireWorkerState::Ready, Some(77))
    {
        bail!("automatic restart did not replay source, sidecars, and current revisions");
    }

    let exited_pid = engine.worker_pid()?;
    signal(exited_pid, libc::SIGKILL)?;
    let started = Instant::now();
    if engine.health().is_ok() {
        bail!("killed worker unexpectedly answered health check");
    }
    let exit_detection = started.elapsed();
    if exit_detection > Duration::from_millis(500) {
        bail!("worker exit exceeded the parent responsiveness gate");
    }

    if engine.state()? != RendererState::Unavailable {
        bail!("second failure did not enter Unavailable automatically");
    }
    if !wait_until_gone(exited_pid, Duration::from_millis(250)) {
        bail!("terminal worker was not reaped");
    }

    engine.explicit_retry()?;
    let retry_health = engine.health()?;
    if retry_health != (WireWorkerState::Ready, Some(77)) {
        bail!("explicit retry did not replay the source");
    }
    let export_snapshot = RevisionSnapshot {
        params_revision: 4,
        generation: 4,
        ..interrupted_snapshot
    };
    if engine
        .request_export_tile(
            export_snapshot,
            pm_render_contract::RenderExtent::preview(2, 2)?,
        )
        .is_ok()
        || engine.state()? != RendererState::Ready
    {
        bail!("U2 export-tile request contract did not restore Ready");
    }
    verify_graceful_shutdown(Path::new(&worker_path))?;
    verify_initial_source_retry(Path::new(&worker_path))?;
    verify_transactional_source_replacement(Path::new(&worker_path))?;
    verify_live_terminal_kill(Path::new(&worker_path))?;
    verify_restart_spawn_failure(Path::new(&worker_path))?;

    println!(
        "{}",
        serde_json::to_string(&json!({
            "automatic_restart": "passed",
            "deadline_classification": "passed",
            "exit_detection_ms": exit_detection.as_secs_f64() * 1000.0,
            "explicit_retry": "passed",
            "export_contract": "passed",
            "graceful_shutdown": "passed",
            "hang_detection_ms": hang_detection.as_secs_f64() * 1000.0,
            "initial_source_retry": "passed",
            "live_terminal_kill": "passed",
            "protocol": "sock-seqpacket-scm-rights-sealed-memfd",
            "render_rejection_state": "passed",
            "restart_failure_terminal": "passed",
            "sidecar_replay": "passed",
            "source_id": 77,
            "stale_source_rejection": "passed",
            "state": "ready",
            "transactional_source_replacement": "passed"
        }))?
    );
    Ok(())
}

fn verify_graceful_shutdown(worker_path: &Path) -> Result<()> {
    let client = HalideClient::spawn(worker_path)?;
    let worker_pid = client.worker_pid();
    let started = Instant::now();
    if client.shutdown() != ShutdownOutcome::Graceful
        || started.elapsed() > Duration::from_millis(500)
        || !wait_until_gone(worker_pid, Duration::from_millis(250))
    {
        bail!("shutdown ACK did not produce a bounded graceful worker exit");
    }
    Ok(())
}

fn verify_initial_source_retry(worker_path: &Path) -> Result<()> {
    let engine = HalideEngine::spawn(worker_path)?;
    let stopped_pid = engine.worker_pid()?;
    signal(stopped_pid, libc::SIGSTOP)?;
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 121, 1)?;
    let snapshot = RevisionSnapshot {
        source_id: 121,
        source_revision: 1,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 1,
        generation: 1,
    };
    let started = Instant::now();
    engine.load_source(
        SealedMemfd::create("pm-halide-initial-retry", descriptor, &[0; 8])?,
        snapshot,
    )?;
    if engine.last_recovery_code()? != Some(ErrorCode::Deadline) {
        bail!("initial source timeout lost its structured Deadline classification");
    }
    if started.elapsed() > Duration::from_millis(2_500)
        || engine.worker_pid()? == stopped_pid
        || engine.state()? != RendererState::Ready
        || engine.health()? != (WireWorkerState::Ready, Some(121))
    {
        bail!("initial source ambiguity did not restart and commit exactly once");
    }

    let replacement_pid = engine.worker_pid()?;
    signal(replacement_pid, libc::SIGKILL)?;
    if engine.health().is_ok()
        || engine.state()? != RendererState::Unavailable
        || !wait_until_gone(replacement_pid, Duration::from_millis(250))
    {
        bail!("initial source restart incorrectly renewed the automatic allowance");
    }
    Ok(())
}

fn verify_transactional_source_replacement(worker_path: &Path) -> Result<()> {
    let engine = HalideEngine::spawn(worker_path)?;
    let descriptor_a =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 101, 1)?;
    let snapshot_a = RevisionSnapshot {
        source_id: 101,
        source_revision: 1,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 1,
        generation: 1,
    };
    engine.load_source(
        SealedMemfd::create("pm-halide-transaction-a", descriptor_a, &[0; 8])?,
        snapshot_a,
    )?;
    let sidecar_a_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F16, 1, 1, 1, 101, 2)?;
    engine.load_sidecar(
        SidecarKind::AiMask,
        SealedMemfd::create(
            "pm-halide-transaction-a-mask",
            sidecar_a_descriptor,
            &[0; 2],
        )?,
    )?;
    let stopped_pid = engine.worker_pid()?;
    signal(stopped_pid, libc::SIGSTOP)?;

    let descriptor_b =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 102, 1)?;
    let snapshot_b = RevisionSnapshot {
        source_id: 102,
        ..snapshot_a
    };
    let started = Instant::now();
    if engine
        .load_source(
            SealedMemfd::create("pm-halide-transaction-b", descriptor_b, &[0; 8])?,
            snapshot_b,
        )
        .is_ok()
    {
        bail!("ambiguous replacement unexpectedly committed source B");
    }
    if started.elapsed() > Duration::from_millis(2_500)
        || engine.worker_pid()? == stopped_pid
        || engine.state()? != RendererState::Ready
        || engine.active_snapshot()? != Some(snapshot_a)
        || engine.health()? != (WireWorkerState::Ready, Some(101))
    {
        bail!("failed source replacement did not transactionally restore source A");
    }
    let restored_a = RevisionSnapshot {
        ai_revision: 2,
        sidecars: SidecarRevisions {
            ai_mask: 2,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..snapshot_a
    };
    let restored_error = engine
        .request_frame(restored_a, pm_render_contract::RenderExtent::preview(1, 1)?)
        .expect_err("non-AOT worker must reject rendering after restoring source A");
    if !format!("{restored_error:#}").contains("Unsupported") {
        bail!("failed source replacement did not replay source A sidecars");
    }

    engine.load_source(
        SealedMemfd::create("pm-halide-transaction-b-commit", descriptor_b, &[0; 8])?,
        snapshot_b,
    )?;
    if engine
        .load_sidecar(
            SidecarKind::AiMask,
            SealedMemfd::create("pm-halide-old-mask-after-b", sidecar_a_descriptor, &[0; 2])?,
        )
        .is_ok()
    {
        bail!("successful source replacement retained source A sidecars");
    }
    let cleared_error = engine
        .request_frame(snapshot_b, pm_render_contract::RenderExtent::preview(1, 1)?)
        .expect_err("non-AOT worker must reject rendering after source B commit");
    if !format!("{cleared_error:#}").contains("Unsupported")
        || engine.health()? != (WireWorkerState::Ready, Some(102))
    {
        bail!("successful source replacement did not clear source A sidecars");
    }
    Ok(())
}

fn verify_live_terminal_kill(worker_path: &Path) -> Result<()> {
    let engine = HalideEngine::spawn(worker_path)?;
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 111, 1)?;
    engine.load_source(
        SealedMemfd::create("pm-halide-live-terminal", descriptor, &[0; 8])?,
        RevisionSnapshot {
            source_id: 111,
            source_revision: 1,
            source_analysis_revision: 1,
            ai_revision: 0,
            geometry_revision: 0,
            curve_revision: 0,
            sidecars: SidecarRevisions::default(),
            schema_revision: RENDER_SCHEMA_REVISION,
            aot_revision: AOT_PIPELINE_REVISION,
            params_revision: 1,
            generation: 1,
        },
    )?;
    if engine.automatic_restart_and_replay()? != FailureAction::RestartAndReplay {
        bail!("first simulated failure did not restart");
    }
    let live_pid = engine.worker_pid()?;
    if engine.automatic_restart_and_replay()? != FailureAction::BecomeUnavailable
        || engine.state()? != RendererState::Unavailable
        || !wait_until_gone(live_pid, Duration::from_millis(250))
    {
        bail!("live terminal worker was not killed and reaped");
    }
    Ok(())
}

fn verify_restart_spawn_failure(worker_path: &Path) -> Result<()> {
    let copy_path = env::temp_dir().join(format!(
        "pm-halide-worker-restart-failure-{}",
        std::process::id()
    ));
    std::fs::copy(worker_path, &copy_path).context("failed to create worker fault-test copy")?;
    std::fs::set_permissions(&copy_path, std::fs::Permissions::from_mode(0o700))?;

    let engine = HalideEngine::spawn(&copy_path)?;
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 88, 1)?;
    let source = SealedMemfd::create("pm-halide-failed-replay-source", descriptor, &[0; 8])?;
    engine.load_source(
        source,
        RevisionSnapshot {
            source_id: 88,
            source_revision: 1,
            source_analysis_revision: 1,
            ai_revision: 0,
            geometry_revision: 0,
            curve_revision: 0,
            sidecars: SidecarRevisions::default(),
            schema_revision: RENDER_SCHEMA_REVISION,
            aot_revision: AOT_PIPELINE_REVISION,
            params_revision: 1,
            generation: 1,
        },
    )?;
    std::fs::remove_file(&copy_path)?;
    signal(engine.worker_pid()?, libc::SIGKILL)?;
    if engine.health().is_ok() || engine.state()? != RendererState::Unavailable {
        bail!("restart spawn failure did not become terminally Unavailable");
    }
    Ok(())
}

fn wait_until_gone(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if unsafe { libc::kill(pid as i32, 0) } != 0 {
            return std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn signal(pid: u32, signal: i32) -> Result<()> {
    if unsafe { libc::kill(pid as i32, signal) } != 0 {
        return Err(std::io::Error::last_os_error()).context("failed to signal worker");
    }
    Ok(())
}
