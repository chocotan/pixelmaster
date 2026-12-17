//! Node adaptation only: all image processing is owned by pm-sdk::Session.
#![allow(clippy::too_many_arguments)]

mod bridge_prep;
mod bridge_snapshot;
mod bridge_progress;
mod bridge_render;
mod bridge_tools;
mod dto;
mod session_task;
mod project_fs;

pub use bridge_prep::{EffectPyramidPreviewDto, PrepStateDto, SyncExecutionPlanDto};

pub use dto::{
    AiAnalysisSummary, BackendInfo, BodyFeatureSupport, BodySupportReport, DcpProfileDto,
    ExportResult, GlobalHistogramDto, HdrColorMetadata, LoadedPhotoInfo,
    OverlayOutput, PresetDto, ProjectSummaryDto, RegionOutput, RenderOutput, WarpGridOutput,
};
pub use project_fs::*;

use anyhow::{anyhow, Context};
use dto::{
    dto as convert_dto, legacy_recipe, napi_err, overlay_output, parse_params, region_output,
    render_output, warp_grid_output,
};
use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ErrorStrategy, ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;
use pm_sdk::{
    compute_warp_grid_for_analysis_with_support, CancellationToken, ExportOptions, PhotoAnalysisHandle,
    PreviewOptions, SdkConfig, Session,
};
use session_task::SessionTask;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
};

#[napi(object)]
#[derive(Clone, Debug)]
pub struct ProgressDto {
    pub operation: String,
    pub stage: String,
    pub fraction: f64,
    pub seq: u32,
    pub cancellation_generation: Option<String>,
}

#[napi]
pub struct PixelMasterBridge {
    state: Arc<Mutex<Session>>,
    render_gate: Arc<tokio::sync::Mutex<()>>,
    analysis_gate: Arc<tokio::sync::Mutex<()>>,
    render_versions: [Arc<std::sync::atomic::AtomicU64>; 3],
    analysis_snapshot: Arc<RwLock<Option<PhotoAnalysisHandle>>>,
    bg_cache: pm_sdk::BackgroundCacheHandle,
    fg_counter: Arc<std::sync::atomic::AtomicUsize>,
    raw_window_cancel: Arc<Mutex<Option<Arc<std::sync::atomic::AtomicBool>>>>,
    cancel: CancellationToken,
    model_work_cancellation: pm_sdk::execution::ModelWorkCancellation,
    progress: Arc<Mutex<Option<ProgressDto>>>,
    progress_callback:
        Arc<Mutex<Option<ThreadsafeFunction<ProgressDto, ErrorStrategy::CalleeHandled>>>>,
}

impl PixelMasterBridge {
    fn with_session<T: Send + napi::bindgen_prelude::ToNapiValue + napi::bindgen_prelude::TypeName + 'static>(
        &self,
        op: impl FnOnce(&mut Session) -> anyhow::Result<T> + Send + 'static,
    ) -> AsyncTask<SessionTask<T>> {
        AsyncTask::new(SessionTask::new(self.state.clone(), self.analysis_snapshot.clone(), self.cancel.capture(), self.cancel.clone(), op))
    }

    /// Queued renders wait on the async gate before occupying a blocking worker.
    async fn with_render_session<T: Send + 'static>(
        &self,
        channel: Option<usize>,
        analysis_recipe: pm_sdk::Recipe,
        neutral: bool,
        op: impl FnOnce(&mut Session) -> anyhow::Result<T> + Send + 'static,
    ) -> Result<T> {
        use std::sync::atomic::Ordering;
        enum Step<T, F> {
            Rendered(T),
            Analyze(pm_sdk::PreparedAnalysisJob, F),
        }
        let version = channel.map(|channel| {
            let version = self.render_versions[channel].clone();
            let ticket = version.fetch_add(1, Ordering::AcqRel) + 1;
            (version, ticket)
        });
        let superseded = move || version.as_ref().is_some_and(|(version, ticket)| {
            version.load(Ordering::Acquire) != *ticket
        });
        let stamp = self.cancel.capture();
        let waiting = std::time::Instant::now();
        let gate = self.render_gate.clone().lock_owned().await;
        if superseded() {
            return Err(napi::Error::new(napi::Status::Cancelled, "SDK operation cancelled: superseded render"));
        }
        self.cancel.check_stamp(&stamp).map_err(dto::sdk_err)?;
        let state = self.state.clone();
        let snapshot = self.analysis_snapshot.clone();
        let prepare_stamp = stamp.clone();
        let prepare_superseded = superseded.clone();
        let step = tokio::task::spawn_blocking(move || {
            let _gate = gate;
            if prepare_superseded() { anyhow::bail!("SDK operation cancelled: superseded render"); }
            let mut session = state.lock().map_err(|_| anyhow!("SDK session lock poisoned"))?;
            session.set_lock_wait_ms(waiting.elapsed().as_secs_f64() * 1000.0);
            let result = session.with_operation(prepare_stamp, |s| {
                if !neutral {
                    if let Some(job) = s.prepare_render_analysis_job(&analysis_recipe, false)? {
                        return Ok(Step::Analyze(job, op));
                    }
                }
                op(s).map(Step::Rendered)
            });
            session_task::update_analysis_snapshot(&session, &snapshot);
            result
        }).await.map_err(napi_err)?.map_err(dto::sdk_err)?;
        let (job, op) = match step {
            Step::Rendered(output) => return Ok(output),
            Step::Analyze(job, op) => (job, op),
        };

        enum Analysis {
            Installed(pm_sdk::PreparedAnalysisJob),
            Fresh(pm_sdk::PreparedAnalysisOutcome),
        }
        let dependency_started = std::time::Instant::now();
        let analysis_gate = self.analysis_gate.clone().lock_owned().await;
        if superseded() {
            return Err(napi::Error::new(napi::Status::Cancelled, "SDK operation cancelled: superseded render"));
        }
        self.cancel.check_stamp(&stamp).map_err(dto::sdk_err)?;
        let state = self.state.clone();
        let (outcome, analysis_gate) = tokio::task::spawn_blocking(move || {
            let installed = state.lock().map_err(|_| anyhow!("SDK session lock poisoned"))?
                .installed_analysis_for(&job)?;
            let outcome = if installed.is_some() {
                Analysis::Installed(job)
            } else {
                Analysis::Fresh(Session::run_prepared_analysis(job)?)
            };
            Ok::<_, anyhow::Error>((outcome, analysis_gate))
        }).await.map_err(napi_err)?.map_err(dto::sdk_err)?;
        eprintln!("[pm-napi] render analysis_dependency_ms={:.2} required=true neutral=false", dependency_started.elapsed().as_secs_f64() * 1000.0);

        let waiting = std::time::Instant::now();
        let gate = self.render_gate.clone().lock_owned().await;
        if superseded() {
            return Err(napi::Error::new(napi::Status::Cancelled, "SDK operation cancelled: superseded render"));
        }
        self.cancel.check_stamp(&stamp).map_err(dto::sdk_err)?;
        let state = self.state.clone();
        let snapshot = self.analysis_snapshot.clone();
        tokio::task::spawn_blocking(move || {
            let _gate = gate;
            if superseded() { anyhow::bail!("SDK operation cancelled: superseded render"); }
            let mut session = state.lock().map_err(|_| anyhow!("SDK session lock poisoned"))?;
            session.set_lock_wait_ms(waiting.elapsed().as_secs_f64() * 1000.0);
            let result = session.with_operation(stamp, |s| {
                // Commit and render under the same source/close barrier, without a second job.
                match outcome {
                    Analysis::Fresh(fresh) => {
                        s.commit_prepared_analysis(fresh.clone())?;
                        tokio::task::spawn_blocking(move || fresh.persist());
                    }
                    Analysis::Installed(previous) => {
                        s.installed_analysis_for(&previous)?.context("analysis changed while waiting for render")?;
                    }
                }
                drop(analysis_gate);
                op(s)
            });
            session_task::update_analysis_snapshot(&session, &snapshot);
            result
        }).await.map_err(napi_err)?.map_err(dto::sdk_err)
    }

    async fn with_session_read<T: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Session) -> anyhow::Result<T> + Send + 'static,
    ) -> Result<T> {
        let state = self.state.clone();
        let snapshot = self.analysis_snapshot.clone();
        tokio::task::spawn_blocking(move || {
            let mut session = state.lock().map_err(|_| anyhow!("SDK session lock poisoned"))?;
            let result = op(&mut session);
            session_task::update_analysis_snapshot(&session, &snapshot);
            result
        }).await.map_err(napi_err)?.map_err(dto::sdk_err)
    }
}

#[cfg(test)]
mod render_gate_tests {
    use super::*;
    use std::{future::Future, task::{Context as TaskContext, Poll, Waker}};

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().build().unwrap()
    }

    fn bridge() -> PixelMasterBridge {
        PixelMasterBridge::new(Some(r#"{"backend":"cpu"}"#.into())).unwrap()
    }

    #[test]
    fn queued_renders_do_not_enter_blocking_pool_or_clone_session_until_admitted() {
        runtime().block_on(async {
            let bridge = bridge();
            let gate = bridge.render_gate.clone().lock_owned().await;
            let session = bridge.state.lock().unwrap();
            let owners = Arc::strong_count(&bridge.state);
            let mut requests: Vec<_> = (0..32).map(|value| Box::pin(
                bridge.with_render_session(None, pm_sdk::Recipe::default(), true, move |_| Ok(value))
            )).collect();
            let mut context = TaskContext::from_waker(Waker::noop());
            for request in &mut requests {
                assert!(matches!(request.as_mut().poll(&mut context), Poll::Pending));
            }
            assert_eq!(Arc::strong_count(&bridge.state), owners,
                "gate waiters must not retain Session in blocked worker closures");
            drop(session);
            drop(gate);
            for (expected, request) in requests.into_iter().enumerate() {
                assert_eq!(request.await.unwrap(), expected as i32);
            }
        });
    }

    #[test]
    fn queued_channel_tickets_and_operation_stamps_are_checked_after_gate_wait() {
        runtime().block_on(async {
            let bridge = bridge();
            let gate = bridge.render_gate.clone().lock_owned().await;
            let mut first = Box::pin(bridge.with_render_session(Some(1), pm_sdk::Recipe::default(), true, |_| Ok(1)));
            let mut latest = Box::pin(bridge.with_render_session(Some(1), pm_sdk::Recipe::default(), true, |_| Ok(2)));
            let mut context = TaskContext::from_waker(Waker::noop());
            assert!(matches!(first.as_mut().poll(&mut context), Poll::Pending));
            assert!(matches!(latest.as_mut().poll(&mut context), Poll::Pending));
            drop(gate);
            assert!(first.await.unwrap_err().reason.contains("superseded render"));
            assert_eq!(latest.await.unwrap(), 2);

            let gate = bridge.render_gate.clone().lock_owned().await;
            let mut cancelled = Box::pin(bridge.with_render_session(None, pm_sdk::Recipe::default(), true, |_| Ok(3)));
            assert!(matches!(cancelled.as_mut().poll(&mut context), Poll::Pending));
            bridge.cancel.cancel();
            bridge.cancel.reset();
            drop(gate);
            assert!(cancelled.await.unwrap_err().reason.contains("cancelled"));
        });
    }

    #[test]
    fn edited_render_waiting_for_analysis_releases_session_and_render_gate() {
        runtime().block_on(async {
            let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../ml/qa/napi-analysis-lock-order")
                .join(format!("{}-{}", std::process::id(), std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
            std::fs::create_dir_all(&directory).unwrap();
            let photo = directory.join("source.png");
            image::RgbaImage::from_pixel(8, 8, image::Rgba([120, 110, 100, 255]))
                .save(&photo).unwrap();
            let bridge = PixelMasterBridge::new(Some(serde_json::json!({
                "backend": "cpu", "modelsDir": directory.join("absent-models")
            }).to_string())).unwrap();
            bridge.state.lock().unwrap().open(&photo).unwrap();
            let analysis = bridge.analysis_gate.clone().lock_owned().await;
            let mut recipe = pm_sdk::Recipe::default();
            recipe.params.face_slim = 20.0;
            let mut render = Box::pin(bridge.with_render_session(None, recipe, false, |_| Ok(9)));
            let mut context = TaskContext::from_waker(Waker::noop());
            assert!(matches!(render.as_mut().poll(&mut context), Poll::Pending));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            loop {
                assert!(matches!(render.as_mut().poll(&mut context), Poll::Pending));
                if bridge.render_gate.try_lock().is_ok() {
                    break;
                }
                assert!(std::time::Instant::now() < deadline, "analysis preparation retained render gate");
                std::thread::yield_now();
            }
            assert!(matches!(render.as_mut().poll(&mut context), Poll::Pending));
            assert!(bridge.state.try_lock().is_ok(), "analysis publication must be able to take Session");
            assert!(bridge.render_gate.try_lock().is_ok(), "neutral and newer render requests must not be blocked");
            bridge.cancel.cancel();
            bridge.cancel.reset();
            drop(analysis);
            assert!(render.await.unwrap_err().reason.contains("cancelled"));
            assert!(bridge.state.try_lock().is_ok());
            assert!(bridge.render_gate.try_lock().is_ok());
            assert!(bridge.analysis_gate.try_lock().is_ok());
            drop(bridge);
            std::fs::remove_dir_all(directory).unwrap();
        });
    }

    #[test]
    fn neutral_display_does_not_wait_for_analysis_producer() {
        runtime().block_on(async {
            let bridge = bridge();
            let _analysis = bridge.analysis_gate.clone().lock_owned().await;
            let mut recipe = pm_sdk::Recipe::default();
            recipe.params.face_slim = 20.0;
            assert_eq!(bridge.with_render_session(None, recipe, true, |_| Ok(7)).await.unwrap(), 7);
        });
    }
}

#[napi]
impl PixelMasterBridge {
    #[napi(constructor)]
    pub fn new(config_json: Option<String>) -> Result<Self> {
        let config = match config_json {
            Some(json) => SdkConfig::from_json_with_environment(&json).map_err(napi_err)?,
            None => SdkConfig::from_environment().map_err(napi_err)?,
        };
        let mut session = Session::new(config).map_err(napi_err)?;
        let bg_cache = session.background_cache_handle();
        let fg_counter = session.warmup_foreground_counter();
        let raw_window_cancel = Arc::new(Mutex::new(None));
        let cancel = session.cancellation_token();
        let model_work_cancellation = session.model_work_cancellation_handle();
        let analysis_snapshot = Arc::new(RwLock::new(session.analysis_snapshot()));
        let progress: Arc<Mutex<Option<ProgressDto>>> = Arc::new(Mutex::new(None));
        let progress_writer = progress.clone();
        let progress_callback: Arc<
            Mutex<Option<ThreadsafeFunction<ProgressDto, ErrorStrategy::CalleeHandled>>>,
        > = Arc::new(Mutex::new(None));
        let callback_writer = progress_callback.clone();
        session.set_progress_handler(Some(Arc::new(move |ev| {
            if let Ok(mut guard) = progress_writer.lock() {
                let next_seq = guard.as_ref().map(|p| p.seq.wrapping_add(1)).unwrap_or(1);
                let event = ProgressDto {
                    operation: ev.operation,
                    stage: ev.stage,
                    fraction: ev.fraction as f64,
                    seq: next_seq,
                    cancellation_generation: ev.cancellation_generation.map(|g| g.to_string()),
                };
                *guard = Some(event.clone());
                if let Ok(callback) = callback_writer.lock() {
                    if let Some(callback) = callback.as_ref() {
                        callback.call(Ok(event), ThreadsafeFunctionCallMode::NonBlocking);
                    }
                }
            }
        })));
        Ok(Self {
            state: Arc::new(Mutex::new(session)),
            render_gate: Arc::new(tokio::sync::Mutex::new(())),
            analysis_gate: Arc::new(tokio::sync::Mutex::new(())),
            render_versions: std::array::from_fn(|_| Arc::new(std::sync::atomic::AtomicU64::new(0))),
            analysis_snapshot,
            bg_cache,
            fg_counter,
            raw_window_cancel,
            cancel,
            model_work_cancellation,
            progress,
            progress_callback,
        })
    }

    #[napi]
    pub async fn capabilities_json(&self) -> Result<String> {
        self.with_session_read(|s| Ok(serde_json::to_string(&s.capabilities())?))
            .await
    }

    #[napi]
    pub fn probe_backend(&self) -> AsyncTask<SessionTask<BackendInfo>> {
        self.with_session(|s| convert_dto(s.probe_backend()?))
    }

    #[napi]
    pub fn load_photo(&self, path: String, defer_analysis: Option<bool>) -> AsyncTask<SessionTask<LoadedPhotoInfo>> {
        self.with_session(move |s| {
            let photo = if defer_analysis.unwrap_or(false) { s.open_for_preview(path)? } else { s.open(path)? };
            convert_dto(photo)
        })
    }

    #[napi]
    pub async fn analyze_current_photo(&self, force: Option<bool>) -> Result<AiAnalysisSummary> {
        let state = self.state.clone();
        let snapshot = self.analysis_snapshot.clone();
        let force_run = force.unwrap_or(false);
        let stamp = self.cancel.capture();
        let analysis_gate = self.analysis_gate.clone().lock_owned().await;
        tokio::task::spawn_blocking(move || -> anyhow::Result<AiAnalysisSummary> {
            let _analysis_gate = analysis_gate;
            let summary = session_task::run_analysis_session(&state, &snapshot, stamp, force_run)?;
            convert_dto(summary)
        })
        .await
        .map_err(napi_err)?
        .map_err(dto::sdk_err)
    }

    #[napi]
    pub fn set_dcp_profile(&self, path: Option<String>, amount: f64) -> AsyncTask<SessionTask<bool>> {
        self.with_session(move |s| s.set_dcp_profile(path.as_deref().map(Path::new), amount as f32))
    }
}
