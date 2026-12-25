use anyhow::{ensure, Result};

/// Undo/clear must advance inpaint_revision, including when the accepted atlas is empty.
/// Source replacement advances source_revision (or source_id); old prepared jobs then fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RepairEpoch {
    pub source_id: u64,
    pub source_revision: u64,
    pub inpaint_revision: u64,
}
pub const MAX_TRACKED_BYTES: u64 = 384 * 1024 * 1024;
#[derive(Clone, Copy, Debug)]
pub struct ResourcePlan {
    pub gather_bytes: u64,
    pub points_bytes: u64,
    pub scratch_bytes: [u64; 3],
    pub output_bytes: u64,
    pub readback_bytes: u64,
    pub uniform_bytes: u64,
    /// Includes caller-owned inputs, scratch, output and readback; driver memory excluded.
    pub total_bytes: u64,
}
impl ResourcePlan {
    pub fn buffers(&self) -> [u64; 6] {
        [
            self.gather_bytes,
            self.points_bytes,
            self.scratch_bytes[0],
            self.scratch_bytes[1],
            self.scratch_bytes[2],
            self.output_bytes,
        ]
    }
    pub fn validate_allowance(&self, allowance: u64) -> Result<()> {
        ensure!(
            self.total_bytes <= allowance && allowance <= MAX_TRACKED_BYTES,
            "repair resources exceed caller grant or global 384MiB envelope"
        );
        Ok(())
    }
}
