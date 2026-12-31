//! Session state and its responsibility-specific services.

use crate::*;

mod analysis;
mod background;
mod diagnostics;
mod effect_pyramid;
mod export;
mod histogram;
pub(crate) mod gingiva;
pub use gingiva::{GingivaSnapshot, GingivaInput};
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
pub(crate) use render::portrait_uses_analysis;
pub(crate) use source::source_stamp;

pub struct Session {
    pub(crate) diagnostics: diagnostics::SessionDiagnostics,
    pub(crate) warmup: retouch::model_pool::WarmupState,
    pub(crate) config: SdkConfig,
    #[cfg(feature = "local-retouch")]
    pub(crate) sxb_candidate: Option<std::path::PathBuf>,
    pub(crate) cache_hub: Arc<cache_hub::SessionCacheHub>,
    pub(crate) materials: materials::MaterialServices,
    pub(crate) retouch_pool: Arc<retouch::model_pool::RetouchModelPool>,
    last_pyramid_digest: Option<(String, u32)>,
    pub(crate) latest_recipe: Option<Arc<Recipe>>,
    pub(crate) histogram_cache: Option<GlobalHistogramResult>,
    pub(crate) async_histogram: Arc<std::sync::Mutex<Option<GlobalHistogramResult>>>,
    pub(crate) engine: Option<Box<dyn RenderBackend>>,
    pub(crate) owns_renderer: bool,
    pub(crate) worker_path: String,
    pub(crate) doc: LoadedDocument,
    pub(crate) sync: RendererSyncState,
    pub(crate) tools: ManualToolsState,
    pub(crate) cancel: CancellationToken,
    pub(crate) progress: Option<ProgressHandler>,
    pub(crate) depth_wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
    pub(crate) retouch: retouch::RetouchRuntime,
    pub(crate) retouch_revision: AtomicU64,
    pub(crate) trace_id: AtomicU64,
    pub(crate) interceptors: InterceptorChain,
    pub(crate) metrics_interceptor: Arc<SlowFrameMetricsInterceptor>,
    pub(crate) events: EventBus,
}
