use super::{Event, Foreground, Renderer};
use anyhow::{ensure, Context, Result};
use pm_sdk::Session;
use std::{
    sync::{mpsc, Arc, Mutex},
    thread,
};

pub(super) type Request = (u64, bool, pm_sdk::CancellationToken);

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
            for (source, force, interest) in requests {
                if latest.current() != source || interest.is_cancelled() {
                    continue;
                }
                let result = analyze(&shared, &latest, source, force, &interest);
                if latest.current() != source || interest.is_cancelled() {
                    if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                        eprintln!("[local-masks] cancel source={source} force={force}");
                    }
                    continue;
                }
                if events
                    .send(Event::Analysis(source, interest, result))
                    .is_err()
                {
                    break;
                }
                ctx.request_repaint();
            }
        })?;
    Ok((send, handle))
}

fn analyze(
    shared: &Mutex<Renderer>,
    latest: &Foreground,
    source: u64,
    force: bool,
    interest: &pm_sdk::CancellationToken,
) -> Result<super::InstalledAnalysis> {
    let job = {
        let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            renderer.source == source && latest.current() == source && !interest.is_cancelled(),
            "识别请求已失效"
        );
        let session = renderer.session.as_mut().context("照片未就绪")?;
        let job = session
            .prepare_local_masks(force)?
            .with_interest(interest.clone());
        if !force {
            if let Some(summary) = session.installed_analysis_for(&job)? {
                let (id, _, snapshot) = session
                    .installed_analysis_snapshot()
                    .context("识别结果已失效")?;
                return Ok((id, summary, snapshot));
            }
        }
        job
    };
    // Only snapshot and installation touch the renderer. Inference and disk I/O do not.
    let outcome = Session::run_prepared_analysis(job)?;
    let installed = {
        let mut renderer = shared.lock().unwrap_or_else(|e| e.into_inner());
        ensure!(
            renderer.source == source && latest.current() == source && !interest.is_cancelled(),
            "照片已切换"
        );
        let summary = renderer
            .session
            .as_mut()
            .context("照片已关闭")?
            .commit_prepared_analysis(outcome.clone())?;
        renderer.info.as_mut().context("照片未就绪")?.ai_analysis = Some(summary.clone());
        let (id, _, snapshot) = renderer
            .session
            .as_ref()
            .and_then(Session::installed_analysis_snapshot)
            .context("识别结果已失效")?;
        (id, summary, snapshot)
    };
    outcome.persist();
    Ok(installed)
}
