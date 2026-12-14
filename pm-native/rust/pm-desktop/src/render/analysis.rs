use super::{Event, Foreground, Renderer};
use anyhow::{ensure, Context, Result};
use pm_sdk::{AnalysisSummary, Session};
use std::{
    sync::{mpsc, Arc, Mutex},
    thread,
};

pub(super) fn start(
    ctx: egui::Context,
    shared: Arc<Mutex<Renderer>>,
    latest: Arc<Foreground>,
    events: mpsc::Sender<Event>,
) -> Result<mpsc::Sender<(u64, bool)>> {
    let (send, requests) = mpsc::channel();
    thread::Builder::new()
        .name("pm-local-masks".into())
        .stack_size(8 << 20)
        .spawn(move || {
            for (source, force) in requests {
                if latest.current() != source {
                    continue;
                }
                let result = analyze(&shared, &latest, source, force);
                if latest.current() != source {
                    if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                        eprintln!("[local-masks] cancel source={source} force={force}");
                    }
                    continue;
                }
                if events.send(Event::Analysis(source, result)).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
        })?;
    Ok(send)
}

fn analyze(
    shared: &Mutex<Renderer>,
    latest: &Foreground,
    source: u64,
    force: bool,
) -> Result<(AnalysisSummary, pm_sdk::PhotoAnalysisHandle)> {
    let job = {
        let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(renderer.source == source, "照片已切换");
        let interest = latest.interest(source)?;
        let session = renderer.session.as_mut().context("照片未就绪")?;
        let job = session.prepare_local_masks(force)?.with_interest(interest);
        if !force {
            if let Some(summary) = session.installed_analysis_for(&job)? {
                return Ok((
                    summary,
                    session.analysis_snapshot().context("识别结果已失效")?,
                ));
            }
        }
        job
    };
    // Only snapshot and installation touch the renderer. Inference and disk I/O do not.
    let outcome = Session::run_prepared_analysis(job)?;
    let (summary, snapshot) = {
        let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            renderer.source == source && latest.current() == source,
            "照片已切换"
        );
        let summary = renderer
            .session
            .as_mut()
            .context("照片已关闭")?
            .commit_prepared_analysis(outcome.clone())?;
        renderer.info.as_mut().context("照片未就绪")?.ai_analysis = Some(summary.clone());
        let snapshot = renderer
            .session
            .as_ref()
            .and_then(Session::analysis_snapshot)
            .context("识别结果已失效")?;
        (summary, snapshot)
    };
    outcome.persist();
    Ok((summary, snapshot))
}
