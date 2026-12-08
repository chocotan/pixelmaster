use crate::export::portrait_checkpoint::{CheckpointLedger, CheckpointMemory};
use anyhow::Result;
use std::sync::Arc;

/// An actual reservation in the caller's SAME source/runtime/old-output account.
/// GPU payloads must additionally be reserved in the existing TexturePool.
pub struct Reservation {
    ledger: Arc<dyn CheckpointLedger>,
    memory: CheckpointMemory,
    cleanup_failed: bool,
}
impl Reservation {
    pub fn new(ledger: Arc<dyn CheckpointLedger>, memory: CheckpointMemory) -> Result<Self> {
        ledger.reserve(&memory)?;
        Ok(Self { ledger, memory, cleanup_failed:false })
    }
    pub(super) fn cleanup_failed(&mut self) {self.cleanup_failed=true;}
    pub fn ledger(&self) -> &Arc<dyn CheckpointLedger> { &self.ledger }
    pub fn memory(&self) -> &CheckpointMemory { &self.memory }
}
impl Drop for Reservation {
    fn drop(&mut self) { if !self.cleanup_failed {self.ledger.release(&self.memory);} }
}
