use anyhow::{ensure, Result};
use pm_render_contract::RevisionSnapshot;

/// Digests are of the actual immutable materials, including explicit absence.
/// A missing producer is never represented by an all-zero digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProducerPins {
    pub source: [u8; 32],
    pub analysis: [u8; 32],
    pub prepared: [u8; 32],
    pub guide_mips: [u8; 32],
    pub local_masks: [u8; 32],
    pub repair: [u8; 32],
    pub warp: [u8; 32],
    pub curves: [u8; 32],
    pub dcp: [u8; 32],
    pub ai_aux: [u8; 32],
    pub tensor: [u8; 32],
    pub provider: [u8; 32],
    pub model: [u8; 32],
    pub executable: [u8; 32],
    pub shaders: [u8; 32],
    pub assets: [u8; 32],
    pub device: [u8; 32],
}
impl ProducerPins {
    fn validate(&self) -> Result<()> {
        ensure!([
            self.source, self.analysis, self.prepared, self.guide_mips, self.local_masks,
            self.repair, self.warp, self.curves, self.dcp, self.ai_aux, self.tensor,
            self.provider, self.model, self.executable, self.shaders, self.assets, self.device,
        ].iter().all(|p| *p != [0; 32]), "export snapshot has missing actual producer pins");
        Ok(())
    }
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JobSnapshot {
    pub revisions: RevisionSnapshot,
    pub pins: ProducerPins,
    pub cancellation_generation: u64,
}
impl JobSnapshot {
    pub fn validate(&self) -> Result<()> {
        self.revisions.validate()?;
        self.pins.validate()?;
        Ok(())
    }
    pub fn require(&self, current: &Self) -> Result<()> {
        self.validate()?; current.validate()?;
        ensure!(self == current, "stale full export source/analysis/material/provider/device snapshot");
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExportPoint {
    BeforeTile, BeforeGather, AfterGather, BeforeUpload, BeforeSubmit, AfterGpu,
    BeforeSink, BeforeEncode, EncodeBlock, BeforeCommit,
}
/// The owner checks cancellation, real device state and ALL current material revisions.
/// `commit` must hold the publication lock across the final current check and rename.
/// Never hold that lock over inference, stage execution, gather, or encoding.
pub trait JobSnapshotCurrent {
    fn check(&self, expected: &JobSnapshot, point: ExportPoint) -> Result<()>;
    fn commit<T>(&self, expected: &JobSnapshot, publish: impl FnOnce() -> Result<T>) -> Result<T>;
}
