//! Session state and its responsibility-specific services.

use crate::*;

mod analysis;
mod background;
mod effect_pyramid;
mod export;
mod histogram;
mod lifecycle;
mod materials;
mod metadata;
mod recipe;
mod render;
mod source;

pub use analysis::{
    compute_warp_grid_for_analysis, compute_warp_grid_for_analysis_with_support,
    PreparedAnalysisJob, PreparedAnalysisOutcome,
};
pub(crate) use source::source_stamp;

pub struct Session {
    pub(crate) render_timings: RenderStageTimings,
    pub(crate) detailed_timings: DetailedRenderTimings,
    pub(crate) last_execution_contract: ExecutionContract,
    pub(crate) last_stage_records: Vec<StageExecutionRecord>,
    pub(crate) lock_wait_ms: f64,
    pub(crate) warmup: retouch::model_pool::WarmupState,
    pub(crate) config: SdkConfig,
    pub(crate) cache_hub: Arc<cache_hub::SessionCacheHub>,
    pub(crate) materials: materials::MaterialServices,
    pub(crate) retouch_pool: Arc<retouch::model_pool::RetouchModelPool>,
    pub(crate) last_pyramid_digest: Option<String>,
    pub(crate) latest_recipe: Option<Arc<Recipe>>,
    pub(crate) histogram_cache: Option<GlobalHistogramResult>,
    pub(crate) async_histogram: Arc<std::sync::Mutex<Option<GlobalHistogramResult>>>,
    pub(crate) engine: Option<Box<dyn RenderBackend>>,
    pub(crate) worker_path: String,
    pub(crate) doc: LoadedDocument,
    pub(crate) decoded_cache: DecodedLruCache,
    pub(crate) sync: RendererSyncState,
    pub(crate) tools: ManualToolsState,
    pub(crate) cancel: CancellationToken,
    pub(crate) progress: Option<ProgressHandler>,
    pub(crate) retouch: retouch::RetouchRuntime,
    pub(crate) retouch_revision: AtomicU64,
    pub(crate) interceptors: InterceptorChain,
    pub(crate) metrics_interceptor: Arc<SlowFrameMetricsInterceptor>,
    pub(crate) events: EventBus,
}
