use anyhow::{bail, Context, Result};
use pm_engine::{HalideClient, HalideEngine, ShutdownOutcome};
use pm_render_contract::{
    ElementType, ErrorCode, FailureAction, MappingDescriptor, MappingRole, ProtocolError, RendererState,
    RevisionSnapshot, SealedMemfd, SidecarKind, SidecarRevisions, WireWorkerState,
    AOT_PIPELINE_REVISION, RENDER_SCHEMA_REVISION,
};
use serde_json::json;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use std::{env, fs};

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
        snapshot.source_revision,
    )?;
    let mask_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 2, 1, 77, 1)?;
    engine.load_sidecar(
        SidecarKind::SubjectMask,
        SealedMemfd::create("pm-halide-protocol-mask", mask_descriptor, &[0; 4])?,
        snapshot.source_revision,
    )?;
    let render_snapshot = RevisionSnapshot {
        ai_revision: 1,
        sidecars: SidecarRevisions {
            subject_mask: 1,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..snapshot
    };
    engine.request_frame(
        render_snapshot,
        pm_render_contract::RenderExtent::preview(2, 2)?,
    )?;
    if engine.state()? != RendererState::Ready || engine.active_snapshot()? != Some(render_snapshot)
    {
        bail!("initial AOT render did not publish the exact snapshot");
    }

    let rejected_snapshot = RevisionSnapshot {
        ai_revision: 2,
        sidecars: SidecarRevisions {
            subject_mask: 2,
            ..render_snapshot.sidecars
        },
        params_revision: 3,
        generation: 3,
        ..render_snapshot
    };
    let render_error = engine
        .request_frame(
            rejected_snapshot,
            pm_render_contract::RenderExtent::preview(2, 2)?,
        )
        .expect_err("missing canonical render sidecar must reject the candidate snapshot");
    if !format!("{render_error:#}").contains("StaleRevision")
        || engine.state()? != RendererState::Ready
        || engine.active_snapshot()? != Some(render_snapshot)
    {
        bail!("render rejection did not preserve the accepted snapshot and restore Ready");
    }

    drop(engine);
    let temp_root = protocol_temp_root()?;
    let deadline_detection = verify_stopped_preview_deadline(Path::new(&worker_path))?;
    verify_restart_spawn_failure(Path::new(&worker_path), &temp_root)?;
    let (recovery_elapsed, exit_detection) =
        verify_automatic_restart_and_sidecar_replay(Path::new(&worker_path), &temp_root)?;
    verify_graceful_shutdown(Path::new(&worker_path))?;
    verify_initial_source_retry(Path::new(&worker_path))?;
    verify_transactional_source_replacement(Path::new(&worker_path))?;
    verify_live_terminal_kill(Path::new(&worker_path))?;

    println!(
        "{}",
        serde_json::to_string(&json!({
            "aot_render": "passed",
            "automatic_restart": "passed",
            "deadline_classification": "passed",
            "original_failure_preserved": "passed",
            "deadline_detection_ms": deadline_detection.as_secs_f64() * 1000.0,
            "exit_detection_ms": exit_detection.as_secs_f64() * 1000.0,
            "explicit_retry": "passed",
            "export_contract": "passed",
            "graceful_shutdown": "passed",
            "recovery_elapsed_ms": recovery_elapsed.as_secs_f64() * 1000.0,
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

fn protocol_temp_root() -> Result<PathBuf> {
    let build_root = env::var_os("PM_BUILD_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build"));
    let temp_root = env::var_os("PM_BUILD_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(|| build_root.join("tmp"));
    fs::create_dir_all(&temp_root).context("failed to create protocol build temp root")?;
    let build_root = fs::canonicalize(&build_root).context("failed to resolve PM_BUILD_ROOT")?;
    let temp_root = fs::canonicalize(&temp_root).context("failed to resolve PM_BUILD_TMP")?;
    if !temp_root.starts_with(&build_root) {
        bail!(
            "PM_BUILD_TMP must resolve below PM_BUILD_ROOT: {}",
            temp_root.display()
        );
    }
    Ok(temp_root)
}

fn verify_stopped_preview_deadline(worker_path: &Path) -> Result<Duration> {
    let engine = HalideEngine::spawn(worker_path)?;
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 78, 1)?;
    let snapshot = RevisionSnapshot {
        source_id: 78,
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
        SealedMemfd::create("pm-halide-deadline-source", descriptor, &[0; 8])?,
        snapshot,
    )?;
    let stopped_pid = engine.worker_pid()?;
    signal(stopped_pid, libc::SIGSTOP)?;
    let render_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..snapshot
    };
    let started = Instant::now();
    let error = engine
        .request_frame(
            render_snapshot,
            pm_render_contract::RenderExtent::preview(1, 1)?,
        )
        .expect_err("a stopped AOT worker must exhaust the original preview deadline");
    let elapsed = started.elapsed();
    if !matches!(error.downcast_ref::<ProtocolError>(), Some(ProtocolError::Deadline { operation }) if operation == "warmed preview") {
        bail!("initial preview timeout was replaced by recovery: {error:#}");
    }
    if !format!("{error:#}")
        .to_ascii_lowercase()
        .contains("deadline")
        || engine.last_recovery_code()? != Some(ErrorCode::Deadline)
        || engine.state()? != RendererState::Unavailable
        || elapsed > Duration::from_millis(750)
        || !wait_until_gone(stopped_pid, Duration::from_millis(250))
    {
        bail!("stopped preview did not fail closed with a bounded Deadline");
    }
    Ok(elapsed)
}

fn verify_automatic_restart_and_sidecar_replay(
    worker_path: &Path,
    temp_root: &Path,
) -> Result<(Duration, Duration)> {
    let root = temp_root.join(format!(
        "pixelmaster-halide-protocol-restart-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root)?;
    fs::set_permissions(&root, fs::Permissions::from_mode(0o700))?;
    let wrapper = root.join("worker-wrapper.sh");
    let marker = root.join("first-worker-started");
    let quoted_worker = shell_quote(worker_path);
    let quoted_marker = shell_quote(&marker);
    fs::write(
        &wrapper,
        format!(
            "#!/bin/sh\nif [ ! -e {quoted_marker} ]; then\n  umask 077\n  : > {quoted_marker}\n  PM_HALIDE_TEST_RENDER_FAILURES=1 exec {quoted_worker} \"$@\"\nfi\nexec {quoted_worker} \"$@\"\n"
        ),
    )?;
    fs::set_permissions(&wrapper, fs::Permissions::from_mode(0o700))?;

    let result = (|| -> Result<(Duration, Duration)> {
        let engine = HalideEngine::spawn(&wrapper)?;
        let descriptor =
            MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 2, 4, 79, 1)?;
        let snapshot = RevisionSnapshot {
            source_id: 79,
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
            SealedMemfd::create("pm-halide-restart-source", descriptor, &[0; 32])?,
            snapshot,
        )?;
        let mask_descriptor =
            MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 2, 1, 79, 1)?;
        engine.load_sidecar(
            SidecarKind::SubjectMask,
            SealedMemfd::create("pm-halide-restart-mask", mask_descriptor, &[0; 4])?,
            snapshot.source_revision,
        )?;
        let render_snapshot = RevisionSnapshot {
            ai_revision: 1,
            sidecars: SidecarRevisions {
                subject_mask: 1,
                ..SidecarRevisions::default()
            },
            params_revision: 2,
            generation: 2,
            ..snapshot
        };
        let first_pid = engine.worker_pid()?;
        let started = Instant::now();
        engine.request_frame(
            render_snapshot,
            pm_render_contract::RenderExtent::preview(2, 2)?,
        )?;
        let recovery_elapsed = started.elapsed();
        if engine.worker_pid()? == first_pid
            || engine.last_recovery_code()? != Some(ErrorCode::RendererUnavailable)
            || engine.state()? != RendererState::Ready
            || engine.active_snapshot()? != Some(render_snapshot)
            || engine.health()? != (WireWorkerState::Ready, Some(79))
            || recovery_elapsed > Duration::from_millis(300)
        {
            bail!(
                "retryable renderer failure did not restart, replay the SubjectMask, and publish"
            );
        }

        let exited_pid = engine.worker_pid()?;
        signal(exited_pid, libc::SIGKILL)?;
        let started = Instant::now();
        if engine.health().is_ok() {
            bail!("killed replacement worker unexpectedly answered health check");
        }
        let exit_detection = started.elapsed();
        if exit_detection > Duration::from_millis(500)
            || engine.state()? != RendererState::Unavailable
            || !wait_until_gone(exited_pid, Duration::from_millis(250))
        {
            bail!("second renderer failure did not enter bounded terminal Unavailable");
        }

        engine.explicit_retry()?;
        if engine.health()? != (WireWorkerState::Ready, Some(79)) {
            bail!("explicit retry did not replay the accepted source");
        }
        let export_snapshot = RevisionSnapshot {
            params_revision: 3,
            generation: 3,
            ..render_snapshot
        };
        engine.request_export_tile(
            export_snapshot,
            pm_render_contract::RenderExtent::preview(2, 2)?,
        )?;
        if engine.state()? != RendererState::Ready
            || engine.active_snapshot()? != Some(export_snapshot)
        {
            bail!("AOT export did not publish after explicit retry");
        }
        drop(engine);
        Ok((recovery_elapsed, exit_detection))
    })();
    let cleanup = fs::remove_dir_all(&root);
    if result.is_ok() {
        cleanup.context("remove one-shot protocol worker wrapper")?;
    }
    result
}

fn shell_quote(path: &Path) -> String {
    format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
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
    let load_error = engine
        .load_source(
            SealedMemfd::create("pm-halide-initial-retry", descriptor, &[0; 8])?,
            snapshot,
        )
        .expect_err("stopped initial source load must exhaust the original cache deadline");
    if !format!("{load_error:#}")
        .to_ascii_lowercase()
        .contains("deadline")
        || engine.last_recovery_code()? != Some(ErrorCode::Deadline)
        || started.elapsed() > Duration::from_millis(2_500)
        || engine.state()? != RendererState::Unavailable
        || engine.active_snapshot()? != Some(snapshot)
        || !wait_until_gone(stopped_pid, Duration::from_millis(250))
    {
        bail!("initial source ambiguity did not retain exact replay state and fail closed");
    }

    engine.explicit_retry()?;
    if engine.worker_pid()? == stopped_pid
        || engine.state()? != RendererState::Ready
        || engine.active_snapshot()? != Some(snapshot)
        || engine.health()? != (WireWorkerState::Ready, Some(121))
    {
        bail!("explicit retry did not publish the retained initial source");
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
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 1, 1, 1, 101, 2)?;
    engine.load_sidecar(
        SidecarKind::SubjectMask,
        SealedMemfd::create(
            "pm-halide-transaction-a-mask",
            sidecar_a_descriptor,
            &[0; 1],
        )?,
        snapshot_a.source_revision,
    )?;
    let failed_pid = engine.worker_pid()?;
    signal(failed_pid, libc::SIGKILL)?;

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
        || engine.worker_pid()? == failed_pid
        || engine.state()? != RendererState::Ready
        || engine.active_snapshot()? != Some(snapshot_a)
        || engine.health()? != (WireWorkerState::Ready, Some(101))
    {
        bail!("failed source replacement did not transactionally restore source A");
    }
    let restored_a = RevisionSnapshot {
        ai_revision: 2,
        sidecars: SidecarRevisions {
            subject_mask: 2,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..snapshot_a
    };
    engine.request_frame(restored_a, pm_render_contract::RenderExtent::preview(1, 1)?)?;
    if engine.active_snapshot()? != Some(restored_a) {
        bail!("failed source replacement did not replay source A sidecars");
    }

    engine.load_source(
        SealedMemfd::create("pm-halide-transaction-b-commit", descriptor_b, &[0; 8])?,
        snapshot_b,
    )?;
    if engine
        .load_sidecar(
            SidecarKind::SubjectMask,
            SealedMemfd::create("pm-halide-old-mask-after-b", sidecar_a_descriptor, &[0; 1])?,
            snapshot_b.source_revision,
        )
        .is_ok()
    {
        bail!("successful source replacement retained source A sidecars");
    }
    engine.request_frame(snapshot_b, pm_render_contract::RenderExtent::preview(1, 1)?)?;
    if engine.health()? != (WireWorkerState::Ready, Some(102))
        || engine.active_snapshot()? != Some(snapshot_b)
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

fn verify_restart_spawn_failure(worker_path: &Path, temp_root: &Path) -> Result<()> {
    let copy_path = temp_root.join(format!(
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
    let error = engine.health().expect_err("missing worker must fail its restart");
    let text = format!("{error:#}");
    if !text.contains("health")
        || !text.contains("recovery failed")
        || !text.contains("restart/replay failed")
        || engine.state()? != RendererState::Unavailable
    {
        bail!("restart spawn failure lost the initial health transport error: {error:#}");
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
