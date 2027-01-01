//! Exercise the registered production stream module through its public API.
pub use pm_gpu_engine::{export, passes, texture_pool, uniforms, GpuContext};
#[path = "portrait_stream/artifacts.rs"]
mod artifacts;
#[path = "portrait_stream/exact.rs"]
mod exact;
#[path = "portrait_stream/faults.rs"]
mod faults;
#[path = "portrait_stream/io.rs"]
mod io;
#[path = "portrait_stream/large.rs"]
mod large;
#[path = "portrait_stream/payloads.rs"]
mod payloads;
pub use pm_gpu_engine::export::portrait_stream;
#[path = "portrait_stream/support.rs"]
mod support;
#[path = "portrait_stream/native_closure.rs"]
mod native_closure;
