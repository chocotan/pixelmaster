//! Headless PixelMaster SDK. All frontends share this processing session.
//! One Session owns one current photo and renderer; use separate sessions for
//! independent photos. No GUI toolkit, Electron runtime, or project store needed.
#![allow(clippy::too_many_arguments)]
mod ai_remove;
mod custom_mask_overlay;
mod decoded_pixels;
#[cfg(test)]
mod backend_tests;
#[cfg(test)]
mod body_routing_tests;
#[cfg(feature = "wgpu-backend")]
mod bounded_export;
mod cache_hub;
mod config;
pub mod culling;
mod export_file;
mod export_hdr;
pub mod execution;
pub mod liquify;
mod lut_inputs;
mod masks;
mod operation;
#[cfg(test)]
mod operation_tests;
pub mod overlays;
mod pipeline;
pub mod repair;
mod retouch;
pub mod runtime;
mod session;
mod session_state;
mod snapshot;
mod structured_hash;
mod tools;
mod types;
#[cfg(test)]
mod viewport_rebuild_tests;
use anyhow::{anyhow, bail, Context, Result};
pub use cache_hub::BackgroundCacheHandle;
pub use config::{Backend, PipelineCacheSlotKind, RenderBackendKind, SdkConfig};
pub use export_file::{
    check_export_path, persist_with_policy, publish_temp_path_with_policy, unique_suffixed_path,
    PendingExport,
};
use pipeline::*;
#[cfg(test)]
use pm_ai::analysis_cache::{self, AnalysisCacheKey};
use pm_ai::analyzer::{NativePhotoAnalyzer, PhotoAnalysis};
use pm_engine::{
    crop::CropSettings, dcp, encode_jpeg_turbo, RenderBackend,
};
use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
pub use pm_render_contract::gpu_budget::{
    ExportVramPlan, GpuExportScopeGuard, LowVramExhaustion,
};
pub use pm_render_contract::{
    DetailedRenderTimings, ExecutionContract, GlobalHistogramResult, RenderFidelity, StageCoverage,
    StageExecutionRecord, ViewportJob, ViewportRect, ViewportResult,
};
pub use retouch::effect_pyramid::CachedEffectLevel;
pub use retouch::registry::{all_stage_capabilities, RetouchStageCapability};
pub use retouch::sync_prebake::{SyncExecutionPlan, SyncPlanKind};
pub use retouch::validate_feature_geometry as validate_retouch_availability;
pub use retouch::GpuDeltaAtlasBridge;
use runtime::{
    CancelGuardInterceptor, DomainEvent, EventBus, InterceptorChain, RenderContext,
    RenderInterceptor, RenderKind, RenderMetricsSnapshot, RenderOutcome,
    SlowFrameMetricsInterceptor, VramBudgetStrategy,
};
use session_state::{DecodedLruCache, LoadedDocument, ManualToolsState, RendererSyncState};
pub use snapshot::RevisionWitness;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};
pub use types::*;
pub use overlays::relight::RelightFaceAnchor;
pub use overlays::{align_bg_to_hp, BgModify, ModifyPlane};
pub use masks::ai_local::LocalAiMaskResult;
pub use pm_engine::project::{sync_local_masks, LocalMaskSyncReport, MaskSyncMode};
pub use pm_render_contract::RasterMaskOrigin;
pub use session::{GingivaInput, GingivaSnapshot};

pub use operation::{CancellationToken, OperationStamp, SdkCancellation};
pub use session_state::AnalysisRevisions;
pub use ai_remove::{
    AiRemoveEngine, AiRemoveOutcome, AiRemoveRequest, AiRemoveResult, AiRemoveRgbKey,
    AiRemoveWorker, MaskTarget, MaskTarget as AiRemoveMaskTarget, PasserbyHitMap, PreparedAiRemove,
    SubjectProtectMode, SubjectProtectMode as AiRemoveProtectMode,
};
pub use pm_ai::model_paths::ModelCatalogSnapshot;
pub use pm_ai::passerby::ScoredPerson;
pub use pm_ai::perf_trace;
pub use pm_ai::sam2::Sam2Point;
pub use pm_ai::scene_seg::{SceneClass, SceneSegOutput, SceneSegmenter};
pub use pm_engine::cube_lut::{BuiltinLutPreset, CubeLut3D};
pub use pm_engine::local_pro_grading::{
    LocalBlendMode, LocalDetailParams, LocalLut3DRef, LocalPointColor, LocalProGradingBank,
    LocalProGradingRecord, MAX_LOCAL_POINT_COLORS,
};
pub use pm_ai::warp::{BodyFeatureSupport, BodySupportReport, BodySupportStatus};

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub operation: String,
    pub stage: String,
    pub fraction: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancellation_generation: Option<u64>,
}
pub type ProgressHandler = Arc<dyn Fn(Progress) + Send + Sync>;

pub type PhotoAnalysisHandle = Arc<pm_ai::analyzer::PhotoAnalysis>;

pub(crate) use session::source_stamp;
pub use session::{
    compute_warp_grid_for_analysis, compute_warp_grid_for_analysis_with_support,
    PreparedAnalysisJob, PreparedAnalysisOutcome, Session,
};
