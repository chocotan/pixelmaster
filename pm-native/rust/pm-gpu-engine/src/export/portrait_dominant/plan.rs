use crate::export::portrait_checkpoint::{CheckpointEpoch, CheckpointMemory};
use crate::passes::portrait_beauty::NativeArithmetic;
use anyhow::Result;
/// Full dimensions are metadata; this component never allocates a full image.
pub struct DominantPlan {
    pub(super) epoch: CheckpointEpoch,
    pub(super) arithmetic: NativeArithmetic,
}
impl DominantPlan {
    pub fn new(epoch: CheckpointEpoch) -> Result<Self> {
        Self::with_arithmetic(epoch, NativeArithmetic::HostFma)
    }
    pub fn with_arithmetic(epoch: CheckpointEpoch, arithmetic: NativeArithmetic) -> Result<Self> {
        epoch.validate()?;
        Ok(Self { epoch, arithmetic })
    }
    pub fn arithmetic(&self) -> NativeArithmetic {
        self.arithmetic
    }
    pub fn epoch(&self) -> &CheckpointEpoch {
        &self.epoch
    }
    pub fn memory_plan(&self) -> CheckpointMemory {
        CheckpointMemory {
            texture_bytes: 2 * 12 * 12 * 4 + 2 * 12 * 16 + 2 * 16,
            // Coordinate storage/readback, two padded queue texture uploads,
            // F32 target readback and both resident/uniform upload envelopes.
            buffer_bytes: 2 * 144 * 8 + 2 * 256 * 12 + 256 + 2 * 512,
            host_bytes: 2 * 144 * 8 + 2 * 144 * 4 + 256 + 32 + 512,
            spool_bytes: 0,
        }
    }
}
