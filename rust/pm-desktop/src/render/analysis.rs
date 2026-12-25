use super::{Event, Foreground, InstalledAnalysis, Renderer};
use crate::i18n::tr;
use anyhow::{ensure, Context, Result};
use pm_sdk::{PreparedAnalysisOutcome, Session};
use std::{
    io::Write,
    sync::{mpsc, Arc, Mutex, OnceLock},
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub(super) type Request = (u64, u64, bool, pm_sdk::CancellationToken, Instant);

// Keep file I/O off the UI and inference threads, including on slow project disks.
pub(crate) fn mask_timing(source: u64, message: impl std::fmt::Display) {
    static LOG: OnceLock<mpsc::SyncSender<String>> = OnceLock::new();
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let line = format!(
        "[local-masks] unix_ms={time} pid={} source={source} {message}",
        std::process::id()
    );
    let tx = LOG.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<String>(128);
        let writer = thread::Builder::new()
            .name("pm-mask-log".into())
            .spawn(move || {
                let Some(dir) = crate::models::cache_dir() else {
                    return;
                };
                let path = dir.join("local-masks.log");
                let open = std::fs::create_dir_all(dir).and_then(|_| {
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                });
                let mut file = match open {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("[local-masks] log unavailable: {err}");
                        return;
                    }
                };
                for line in rx {
                    if let Err(err) = writeln!(file, "{line}") {
                        eprintln!("[local-masks] log write failed: {err}");
                        break;
                    }
                }
            });
        if let Err(err) = writer {
            eprintln!("[local-masks] log thread unavailable: {err}");
        }
        tx
    });
    eprintln!("{line}");
    let _ = tx.try_send(line);
}

pub(super) fn start(
    ctx: egui::Context,
    shared: Arc<Mutex<Renderer>>,
    latest: Arc<Foreground>,
    events: mpsc::Sender<Event>,
) -> Result<(mpsc::Sender<Request>, thread::JoinHandle<()>)> {
    let (send, requests) = mpsc::channel::<Request>();
    let handle = thread::Builder::new()
        .name("pm-local-masks".into())
        .stack_size(8 << 20)
        .spawn(move || {
            for (trace_id, source, force, interest, queued) in requests {
                let current = || latest.current() == source && !interest.is_cancelled();
                if !current() {
                    mask_timing(source, "cancel before_start");
                    continue;
                }
                let queue_ms = ms(queued);
                mask_timing(source, format_args!("start queue_ms={queue_ms:.2}"));
                crate::trace::emit(
                    trace_id,
                    "worker_dequeue",
                    vec![
                        ("cmd", "Analysis".into()),
                        ("source", source.into()),
                        ("queue_ms", queue_ms.into()),
                    ],
                );
                let _sdk_trace = pm_sdk::perf_trace::enter(trace_id);
                let (result, persist) =
                    match analyze(&shared, &latest, trace_id, source, force, &interest) {
                    Ok((installed, persist)) => (Ok(installed), persist),
                    Err(err) => (Err(err), None),
                };
                if current() {
                    let status = if result.is_ok() { "ready" } else { "failed" };
                    let request_ms = ms(queued);
                    mask_timing(
                        source,
                        format_args!("{status} request_ms={request_ms:.2}"),
                    );
                    crate::trace::emit(
                        trace_id,
                        "analysis_done",
                        vec![
                            ("source", source.into()),
                            ("status", status.into()),
                            ("request_ms", request_ms.into()),
                        ],
                    );
                    if events
                        .send(Event::Analysis(source, interest, result))
                        .is_err()
                    {
                        break;
                    }
                    ctx.request_repaint();
                } else {
                    mask_timing(source, format_args!("cancel request_ms={:.2}", ms(queued)));
                }
                // The installed snapshot is usable before the best-effort disk copy completes.
                if let Some(outcome) = persist {
                    let start = Instant::now();
                    outcome.persist();
                    mask_timing(source, format_args!("persist_ms={:.2}", ms(start)));
                }
            }
        })?;
    Ok((send, handle))
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

fn analyze(
    shared: &Mutex<Renderer>,
    latest: &Foreground,
    trace_id: u64,
    source: u64,
    force: bool,
    interest: &pm_sdk::CancellationToken,
) -> Result<(InstalledAnalysis, Option<PreparedAnalysisOutcome>)> {
    let start = Instant::now();
    let job = {
        let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
        let lock_ms = ms(start);
        ensure!(
            renderer.source == source && latest.current() == source && !interest.is_cancelled(),
            "{}",
            tr("识别请求已失效")
        );
        let session = renderer.session.as_mut().with_context(|| tr("照片未就绪"))?;
        session.set_trace_id(trace_id);
        let job = session
            .prepare_local_masks(force)?
            .with_interest(interest.clone());
        let prepared = ms(start);
        let installed = if force {
            None
        } else {
            session.installed_analysis_for(&job)?
        };
        mask_timing(
            source,
            format_args!(
                "lock_ms={lock_ms:.2} prepare_ms={:.2} installed_probe_ms={:.2} installed={}",
                prepared - lock_ms,
                ms(start) - prepared,
                installed.is_some()
            ),
        );
        if let Some(summary) = installed {
            let (id, _, snapshot) = session
                .installed_analysis_snapshot()
                .with_context(|| tr("识别结果已失效"))?;
            return Ok(((id, summary, snapshot), None));
        }
        job
    };
    let run = Instant::now();
    let outcome = Session::run_prepared_analysis(job)?;
    let t = outcome.timings();
    mask_timing(source, format_args!("run_ms={:.2} cache_read_ms={:.2} base_acquire_ms={:.2} analysis_ms={:.2} digest_ms={:.2} prewarm_ms={:.2} payload_key_ms={:.2}", ms(run), t.cache_read_ms, t.base_acquire_ms, t.base_ms, t.digest_ms, t.prewarm_ms, t.payload_key_ms));
    let install = Instant::now();
    let installed = {
        let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
        let wait_ms = ms(install);
        ensure!(
            renderer.source == source && latest.current() == source && !interest.is_cancelled(),
            "{}",
            tr("照片已切换")
        );
        let summary = renderer
            .session
            .as_mut()
            .with_context(|| tr("照片已关闭"))?
            .commit_prepared_analysis(outcome.clone())?;
        renderer
            .info
            .as_mut()
            .with_context(|| tr("照片未就绪"))?
            .ai_analysis = Some(summary.clone());
        let (id, _, snapshot) = renderer
            .session
            .as_ref()
            .and_then(Session::installed_analysis_snapshot)
            .with_context(|| tr("识别结果已失效"))?;
        mask_timing(
            source,
            format_args!(
                "install_wait_ms={wait_ms:.2} install_ms={:.2} from_cache={} revision={id}",
                ms(install) - wait_ms,
                summary.from_cache
            ),
        );
        (id, summary, snapshot)
    };
    Ok((installed, Some(outcome)))
}
