//! Shared rendering data; no renderer construction, worker transport, or backend selection.

mod adjust;
mod defaults;
mod relight;
mod serde_banks;
#[cfg(feature = "native-capi")]
pub(crate) use serde_banks::overlay_local_values;
pub use adjust::AdjustParams;
pub use relight::{apply_relight_preset, relight_light_linear_rgb, RelightSlot, DEFAULT_RELIGHT_ANCHOR};
pub use pm_render_contract::{RendererState, SourceRgbStatistics, SourceRgbStatisticsRegion};
use pm_render_contract::{AiTransaction, ReadOnlyTensorBundle, ReadOnlyMapping, AiArtifactDescriptor, ErrorCode};

pub const LOCAL_ADJUSTMENT_MASKS: usize = pm_render_contract::LOCAL_ADJUSTMENT_MASKS;
pub const LOCAL_ADJUSTMENT_SEMANTICS: usize = pm_render_contract::LOCAL_ADJUSTMENT_SEMANTICS;
pub const LOCAL_ADJUSTMENT_RECORDS: usize = pm_render_contract::LOCAL_ADJUSTMENT_RECORDS;
pub const LOCAL_ADJUSTMENT_VALUES: usize = pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT;
pub const LOCAL_ADJUSTMENT_BANK_LEN: usize = LOCAL_ADJUSTMENT_RECORDS * LOCAL_ADJUSTMENT_VALUES;
pub const LOCAL_HSL_BANK_LEN: usize = LOCAL_ADJUSTMENT_RECORDS * 24;
pub const LOCAL_CURVE_ACTIVE_LEN: usize = LOCAL_ADJUSTMENT_RECORDS;
pub const LOCAL_CURVE_SAMPLES: usize = pm_render_contract::LOCAL_CURVE_SAMPLES;
pub const LOCAL_CURVE_FLOATS: usize = pm_render_contract::LOCAL_CURVE_FLOATS;
pub const PM_LOCAL_ADJUSTMENT_SEMANTICS: usize = LOCAL_ADJUSTMENT_SEMANTICS;
pub const PM_LOCAL_ADJUSTMENT_PERSON_SLOTS: usize = 4;
pub const PM_LOCAL_ADJUSTMENT_RECORDS: usize = LOCAL_ADJUSTMENT_RECORDS;
pub const PM_LOCAL_ADJUSTMENT_VALUES: usize = LOCAL_ADJUSTMENT_VALUES;
pub const PM_LOCAL_ADJUSTMENT_HSL_VALUES: usize = 24;

const _: () = assert!(LOCAL_ADJUSTMENT_SEMANTICS == pm_render_contract::LOCAL_ADJUSTMENT_SEMANTICS);
const _: () = assert!(LOCAL_ADJUSTMENT_RECORDS == pm_render_contract::LOCAL_ADJUSTMENT_RECORDS);
const _: () = assert!(PM_LOCAL_ADJUSTMENT_VALUES == LOCAL_ADJUSTMENT_VALUES);

#[derive(Debug, Clone, Copy, Default)]
pub enum CurvePreset {
    #[default]
    Linear,
    SCurve,
    Fade,
}

impl CurvePreset {
    pub fn from_str(s: &str) -> Self {
        match s {
            "s" | "scurve" => Self::SCurve,
            "fade" => Self::Fade,
            _ => Self::Linear,
        }
    }
}

pub struct Frame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// wall time of render + final RGBA8 readback, milliseconds
    pub gpu_ms: f64,
    /// mipmap level used for this render (0 = full resolution)
    pub mip: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShutdownOutcome {
    Graceful,
    Forced,
}

pub struct PreparedAiInput {
    pub transaction: AiTransaction,
    pub bundle: ReadOnlyTensorBundle,
}

pub enum HalideAiArtifactPayload {
    Mapping(ReadOnlyMapping),
    Tensor(ReadOnlyTensorBundle),
}

pub struct HalideAiArtifact {
    pub descriptor: AiArtifactDescriptor,
    pub payload: HalideAiArtifactPayload,
}

#[derive(Debug)]
pub struct HalideAiRetryRequired {
    pub code: ErrorCode,
    pub detail: String,
}

impl std::fmt::Display for HalideAiRetryRequired {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "worker error {:?} requires retrying the entire AI transaction: {}",
            self.code, self.detail
        )
    }
}

impl std::error::Error for HalideAiRetryRequired {}
