//! Cross-cutting architectural patterns for PixelMaster SDK:
//! - Strategy (`VramBudgetStrategy`) for GPU VRAM & host-RAM LRU sizing
//! - Interceptor (`RenderInterceptor` / `InterceptorChain`) for render lifecycle hooks
//! - Observer (`EventBus` / `DomainEvent`) for decoupled domain notifications
pub(crate) mod analysis_models;
#[cfg(feature = "wgpu-backend")]
pub(crate) mod display;
pub mod events;
pub(crate) mod execution_chain;
pub mod gpu_budget;
pub mod interceptor;
pub mod model_manager;
pub mod vram_policy;
pub(crate) mod work_admission;
pub use work_admission::display_intent;

pub use events::{DomainEvent, EventBus};
pub(crate) use execution_chain::{ordered_execution_targets, ExecutionTarget};
pub use gpu_budget::{
    all_global_gpu_coordinators, global_gpu_coordinator, global_gpu_coordinator_count_for_test,
    CrossProcessGpuLock, GlobalGpuBudgetCoordinator, NvmlPhysicalVramProbe, PhysicalVramProbe,
    PhysicalVramSample,
};
pub use interceptor::{
    CancelGuardInterceptor, InterceptorChain, RenderContext, RenderInterceptor, RenderInvocation,
    RenderKind, RenderMetricsSnapshot, RenderOutcome, SlowFrameMetricsInterceptor,
};
pub use model_manager::{
    AcquireSlotOutcome, LoadingTicket, ManagedModel, ModelKey, ModelManager, PoolSlotLease,
};
pub use vram_policy::{
    default_vram_strategy, HighVram24GB, LowVram6GB, StandardVram12GB, VramBudgetStrategy, VramTier,
};
