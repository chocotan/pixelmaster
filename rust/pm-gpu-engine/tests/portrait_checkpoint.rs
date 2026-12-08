// Contracts exercise the registered public API; private GPU/spool checks live in library tests.
pub use pm_gpu_engine::{export, passes, texture_pool, GpuContext};
pub use pm_gpu_engine::export::portrait_checkpoint as checkpoint;
#[path = "portrait_checkpoint/contracts.rs"]
mod contracts;
