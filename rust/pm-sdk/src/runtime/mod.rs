//! Cross-cutting architectural patterns for PixelMaster SDK:
//! - Strategy (`VramBudgetStrategy`) for GPU VRAM & host-RAM LRU sizing
//! - Interceptor (`RenderInterceptor` / `InterceptorChain`) for render lifecycle hooks
//! - Observer (`EventBus` / `DomainEvent`) for decoupled domain notifications
pub mod events;
pub mod interceptor;
pub mod vram_policy;

pub use events::{DomainEvent, EventBus};
pub use interceptor::{
    CancelGuardInterceptor, InterceptorChain, RenderContext, RenderInterceptor, RenderKind,
    RenderMetricsSnapshot, RenderOutcome, SlowFrameMetricsInterceptor,
};
pub use vram_policy::{
    default_vram_strategy, HighVram24GB, LowVram6GB, StandardVram12GB, VramBudgetStrategy,
    VramTier,
};
