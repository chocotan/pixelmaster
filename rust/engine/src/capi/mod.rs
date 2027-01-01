//! C ABI bridge for native embedders.
//!
//! The unversioned C symbols in `native_adjustments` retain the historical
//! 110-record ABI. Rust callers keep using the expanded `PmAdjustments`.
//! Output size, preview and JPEG export only persist overlays after success.
//! The separate V2 setter commits its validated document immediately.
//! All handles are opaque pointers owned by the caller. Calls using the same engine must
//! be serialized, including JSON get/set and last_error; a serialized handle
//! may be moved between threads. Source handles retain immutable decoded data.
//!
//! Memory rules:
//! - `pm_*_free` release buffers returned by the engine.
//! - Error strings point at static or engine-owned UTF-8 and stay valid
//!   until the next call on the same handle.

use std::ffi::{c_char, CStr, CString};
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    AdjustParams, DecodedImage, RenderBackend, WgpuBackend, LOCAL_ADJUSTMENT_BANK_LEN,
    LOCAL_CURVE_ACTIVE_LEN, LOCAL_HSL_BANK_LEN,
};

mod types;
pub use types::*;

struct EngineBox {
    engine: WgpuBackend,
    last_error: Option<CString>,
    parameters: serde_json::Value,
}

struct SourceBox {
    decoded: Arc<DecodedImage>,
}

unsafe impl Send for EngineBox {}
unsafe impl Send for SourceBox {}

fn store_error(boxed: &mut EngineBox, error: anyhow::Error) -> *const c_char {
    let message =
        CString::new(format!("{error:#}")).unwrap_or_else(|_| CString::new("error").unwrap());
    let ptr = message.as_ptr();
    boxed.last_error = Some(message);
    ptr
}

use crate::parameter_document::{merge_json, normalized_params_json, typed_params};

macro_rules! engine_mut {
    ($handle:expr) => {
        &mut *(($handle as *mut EngineBox)
            .as_mut()
            .expect("null engine handle"))
    };
}

mod params;
pub use params::pm_engine_set_skin_texture_v1;
use params::effective_params;
#[cfg(test)]
use params::params_from_adjustments;
mod lifecycle;
pub use lifecycle::*;
mod render;
pub use render::*;
mod native_adjustments;
pub use native_adjustments::{pm_adjustments_init_v2, pm_engine_set_adjustments_v2};
#[cfg(test)]
mod tests;
