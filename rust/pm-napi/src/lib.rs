//! Node adaptation only: all image processing is owned by pm-sdk::Session.
#![allow(clippy::too_many_arguments)]

mod bridge_snapshot;
mod bridge_progress;
mod bridge_render;
mod bridge_tools;
mod dto;
mod session_task;
mod project_fs;

pub use dto::{
    AiAnalysisSummary, BackendInfo, DcpProfileDto, ExportResult, HdrColorMetadata, LoadedPhotoInfo,
    OverlayOutput, PresetDto, ProjectSummaryDto, RegionOutput, RenderOutput, WarpGridOutput,
};
pub use project_fs::*;

use anyhow::anyhow;
use dto::{
    dto as convert_dto, legacy_recipe, napi_err, overlay_output, parse_params, region_output,
    render_output, warp_grid_output,
};
use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ErrorStrategy, ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;
use pm_sdk::{
    compute_warp_grid_for_analysis, CancellationToken, ExportOptions, PhotoAnalysisHandle,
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
    analysis_snapshot: Arc<RwLock<Option<PhotoAnalysisHandle>>>,
    cancel: CancellationToken,
    progress: Arc<Mutex<Option<ProgressDto>>>,
    progress_callback:
        Arc<Mutex<Option<ThreadsafeFunction<ProgressDto, ErrorStrategy::CalleeHandled>>>>,
}

impl PixelMasterBridge {
    fn with_session<T: Send + napi::bindgen_prelude::ToNapiValue + napi::bindgen_prelude::TypeName + 'static>(
        &self,
        op: impl FnOnce(&mut Session) -> anyhow::Result<T> + Send + 'static,
    ) -> AsyncTask<SessionTask<T>> {
        AsyncTask::new(SessionTask::new(self.state.clone(), self.analysis_snapshot.clone(), self.cancel.capture(), op))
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

#[napi]
impl PixelMasterBridge {
    #[napi(constructor)]
    pub fn new(config_json: Option<String>) -> Result<Self> {
        let config = match config_json {
            Some(json) => serde_json::from_str::<SdkConfig>(&json).map_err(napi_err)?,
            None => SdkConfig::from_environment(),
        };
        let mut session = Session::new(config).map_err(napi_err)?;
        let cancel = session.cancellation_token();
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
            analysis_snapshot,
            cancel,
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
    pub fn load_photo(&self, path: String) -> AsyncTask<SessionTask<LoadedPhotoInfo>> {
        self.with_session(move |s| convert_dto(s.open(path)?))
    }

    #[napi]
    pub fn analyze_current_photo(&self, force: Option<bool>) -> AsyncTask<SessionTask<AiAnalysisSummary>> {
        self.with_session(move |s| convert_dto(s.analyze(force.unwrap_or(false))?))
    }

    #[napi]
    pub fn set_dcp_profile(&self, path: Option<String>, amount: f64) -> AsyncTask<SessionTask<bool>> {
        self.with_session(move |s| s.set_dcp_profile(path.as_deref().map(Path::new), amount as f32))
    }
}
