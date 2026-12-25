//! Exercise the registered production stream module through its public API.
pub use pm_gpu_engine::{export, passes, texture_pool, uniforms, GpuContext};
#[path = "portrait_stream/artifacts.rs"]
mod artifacts;
#[path = "portrait_stream/exact.rs"]
mod exact;
#[path = "portrait_stream/faults.rs"]
mod faults;
#[path = "unification/support.rs"]
mod io;
#[path = "portrait_stream/large.rs"]
mod large;
#[path = "portrait_stream/payloads.rs"]
mod payloads;
pub use pm_gpu_engine::export::portrait_stream;
#[path = "portrait_stream/support.rs"]
mod support;
#[path = "portrait_stream/dcp_repair_probe.rs"]
mod dcp_repair_probe;
#[path = "portrait_stream/dcp_s1_probe.rs"]
mod dcp_s1_probe;
#[path = "portrait_stream/dcp_probe.rs"]
mod dcp_probe;
#[path = "portrait_stream/native_closure.rs"]
mod native_closure;
#[path = "portrait_stream/math_probe.rs"]
mod math_probe;
#[path = "portrait_stream/hlf_probe.rs"]
mod hlf_probe;
#[path = "portrait_stream/surface_probe.rs"]
mod surface_probe;
#[path = "portrait_stream/glow_probe.rs"]
mod glow_probe;
#[path = "portrait_stream/dominant_probe.rs"]
mod dominant_probe;
#[path = "portrait_stream/unify_probe.rs"]
mod unify_probe;
