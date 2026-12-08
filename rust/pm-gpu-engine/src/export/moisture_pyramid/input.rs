//! PRE-MOISTURE working-byte provenance, distinct from ORIGINAL references.
use crate::export::{
    portrait_checkpoint::CheckpointEpoch, SourceDescriptor, SourceReader, SourceWindow,
};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};

/// Caller fingerprints the complete upstream working-frame parameters and arithmetic
/// (including all earlier S3 byte operations). These are opaque pins, not a registry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PyramidEpoch {
    pub prepared: CheckpointEpoch,
    pub working_revision: u64,
    pub upstream_params: [u8; 32],
    pub upstream_arithmetic: [u8; 32],
}
impl PyramidEpoch {
    pub fn validate(&self) -> Result<()> {
        self.prepared.validate()?;
        ensure!(
            self.working_revision > 0
                && self.working_revision != self.prepared.prepared_revision
                && self.upstream_params != [0; 32]
                && self.upstream_arithmetic != [0; 32],
            "missing PRE-MOISTURE working-frame provenance"
        );
        Ok(())
    }
    pub fn require(&self, current: &Self) -> Result<()> {
        self.validate()?;
        current.validate()?;
        ensure!(self == current, "stale PRE-MOISTURE pyramid epoch");
        Ok(())
    }
    pub fn working_descriptor(&self) -> SourceDescriptor {
        SourceDescriptor {
            extent: RenderExtent {
                width: self.prepared.key.canvas[0],
                height: self.prepared.key.canvas[1],
            },
            identity: (self.prepared.key.source_id, self.working_revision),
            encoding: SourceEncoding::GammaSrgb,
            element_type: ElementType::U8,
        }
    }
}
/// Explicit attestation that this is the working RGBA8 checkpoint AFTER all earlier
/// S3 byte stages and BEFORE Moisture. ORIGINAL/Regional is not a substitute.
pub struct PreMoistureWorking<'a> {
    reader: &'a mut dyn SourceReader,
    epoch: PyramidEpoch,
}
impl<'a> PreMoistureWorking<'a> {
    pub fn new(reader: &'a mut dyn SourceReader, epoch: PyramidEpoch) -> Result<Self> {
        epoch.validate()?;
        ensure!(
            reader.descriptor() == epoch.working_descriptor(),
            "not the PRE-MOISTURE working RGBA8 checkpoint"
        );
        Ok(Self { reader, epoch })
    }
    pub(super) fn check(&self, epoch: &PyramidEpoch) -> Result<()> {
        self.epoch.require(epoch)?;
        ensure!(
            self.reader.descriptor() == epoch.working_descriptor(),
            "working source descriptor changed"
        );
        Ok(())
    }
    pub(super) fn gather(&mut self, window: SourceWindow) -> Result<Vec<u8>> {
        self.check(&self.epoch)?;
        window.validate(self.epoch.working_descriptor().extent)?;
        let mut bytes = vec![0; usize::try_from(window.extent.pixels() * 4)?];
        self.reader.read_window(window, &mut bytes)?;
        self.check(&self.epoch)?;
        Ok(bytes)
    }
}
