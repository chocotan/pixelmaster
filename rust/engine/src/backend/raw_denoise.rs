//! Data-only compatibility boundary for older RawNIND callers.
//! Owned RAW publication uses `RenderBackend`'s preparation/publication methods.
use super::unsupported;
use crate::{raw::BayerRaw, PreparedAiInput};
use anyhow::Result;
use pm_render_contract::{
    AiDiscardReason, AiTransaction, AiTransform, BayerMetadata, SealedTensorBundle,
};

pub trait RawDenoiseBackend: Send + Sync {
    fn load_bayer(
        &self,
        _source_id: u64,
        _source_revision: u64,
        _raw: &BayerRaw,
        _crop: [u32; 4],
    ) -> Result<BayerMetadata> {
        unsupported("Bayer source preparation")
    }
    fn next_ai_revisions(&self) -> Result<(u64, u64, u64)> {
        unsupported("AI transaction revisions")
    }
    fn prepare_bayer_tile(
        &self,
        _source_id: u64,
        _source_revision: u64,
        _source_analysis_revision: u64,
        _tensor_revision: u64,
        _ai_revision: u64,
        _transform: AiTransform,
    ) -> Result<PreparedAiInput> {
        unsupported("Bayer tile preparation")
    }
    fn postprocess_ai_output(
        &self,
        _transaction: AiTransaction,
        _output: SealedTensorBundle,
    ) -> Result<()> {
        unsupported("AI output publication")
    }
    fn cancel_ai_transaction(
        &self,
        _transaction: AiTransaction,
        _reason: AiDiscardReason,
    ) -> Result<()> {
        unsupported("AI transaction cancellation")
    }
}

#[cfg(feature = "wgpu-backend")]
impl RawDenoiseBackend for super::WgpuBackend {}
