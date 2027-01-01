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
use std::path::Path;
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

use crate::parameter_document::{merge_json, normalized_params_json, typed_params};

/// A non-null handle must come from pm_engine_create and be exclusively
/// borrowed for the duration of this call. It must never escape the entry point.
unsafe fn engine_mut<'a>(handle: *mut PmEngine) -> Option<&'a mut EngineBox> {
    unsafe { handle.cast::<EngineBox>().as_mut() }
}

impl EngineBox {
    fn store_error(&mut self, error: anyhow::Error) {
        let message = CString::new(format!("{error:#}"))
            .unwrap_or_else(|_| c"error".to_owned());
        self.last_error = Some(message);
    }

    /// Legacy sidecar and source operations retain the previous error on success.
    fn backend_status(&mut self, result: anyhow::Result<()>) -> i32 {
        match result {
            Ok(()) => 0,
            Err(error) => {
                self.store_error(error);
                -1
            }
        }
    }

    /// Parameter setters and successful render transactions clear stale errors.
    fn document_result<T>(&mut self, result: anyhow::Result<T>) -> Option<T> {
        match result {
            Ok(value) => {
                self.last_error = None;
                Some(value)
            }
            Err(error) => {
                self.store_error(error);
                None
            }
        }
    }

    fn document_status<T>(&mut self, result: anyhow::Result<T>) -> i32 {
        if self.document_result(result).is_some() { 0 } else { -1 }
    }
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
