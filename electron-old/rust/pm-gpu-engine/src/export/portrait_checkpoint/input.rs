use crate::{
    export::{SourceDescriptor, SourceReader, SourceWindow},
    passes::portrait_beauty::correction::CorrectionKey,
};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};

/// All revisions refer to the already prepared FULL canvas. This module never
/// manufactures an S1/S2/prepare revision or projects an original-source mask.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointEpoch {
    pub key: CorrectionKey,
    pub analysis_revision: u64,
    pub prepared_revision: u64,
    pub mip_level: u32,
    pub mip_revision: u64,
    pub mip_extent: RenderExtent,
}
impl CheckpointEpoch {
    pub fn validate(&self) -> Result<()> {
        self.key.validate()?;
        RenderExtent::source(self.key.canvas[0], self.key.canvas[1])?;
        RenderExtent::source(self.mip_extent.width, self.mip_extent.height)?;
        ensure!(
            self.analysis_revision > 0
                && self.prepared_revision > 0
                && self.mip_revision > 0
                && self.mip_level < 32,
            "missing prepared/analysis/mip provenance"
        );
        Ok(())
    }
    pub fn require(&self, current: &Self) -> Result<()> {
        self.validate()?;
        current.validate()?;
        ensure!(
            self == current,
            "stale prepared S3 source/analysis/mask/geometry/mip key"
        );
        Ok(())
    }
    pub fn descriptor(&self, masks: bool) -> SourceDescriptor {
        SourceDescriptor {
            extent: RenderExtent {
                width: self.key.canvas[0],
                height: self.key.canvas[1],
            },
            identity: (
                self.key.source_id,
                if masks {
                    self.key.mask_revision
                } else {
                    self.prepared_revision
                },
            ),
            encoding: SourceEncoding::GammaSrgb,
            element_type: ElementType::U8,
        }
    }
}
pub(super) fn byte_len(window: SourceWindow, descriptor: SourceDescriptor) -> Result<usize> {
    window.validate(descriptor.extent)?;
    ensure!(
        descriptor.element_type == ElementType::U8
            && descriptor.encoding == SourceEncoding::GammaSrgb
            && descriptor.identity.0 > 0
            && descriptor.identity.1 > 0,
        "checkpoint requires native prepared RGBA8 bytes"
    );
    Ok(usize::try_from(
        window
            .extent
            .pixels()
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("byte window overflow"))?,
    )?)
}
/// Native prepared mask lanes: protected face, protected body, face*pouch,
/// unpatched face. The reference kernels consume only R/G, independent of alpha.
pub struct MaskCanvasSourceReader<'a> {
    reader: &'a mut dyn SourceReader,
    descriptor: SourceDescriptor,
}
impl<'a> MaskCanvasSourceReader<'a> {
    pub fn new(reader: &'a mut dyn SourceReader, epoch: &CheckpointEpoch) -> Result<Self> {
        epoch.validate()?;
        ensure!(
            reader.descriptor() == epoch.descriptor(true),
            "mask is not the prepared canvas/key"
        );
        Ok(Self {
            descriptor: reader.descriptor(),
            reader,
        })
    }
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            self.reader.descriptor() == self.descriptor,
            "mask descriptor changed"
        );
        Ok(())
    }
    pub(super) fn read(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()> {
        self.check()?;
        ensure!(
            destination.len() == byte_len(window, self.descriptor)?,
            "mask gather size mismatch"
        );
        self.reader.read_window(window, destination)?;
        self.check()
    }
}
pub struct PreparedCanvas<'a> {
    pub(super) source: &'a mut dyn SourceReader,
    pub(super) masks: MaskCanvasSourceReader<'a>,
    pub(super) epoch: CheckpointEpoch,
}
impl<'a> PreparedCanvas<'a> {
    pub fn new(
        source: &'a mut dyn SourceReader,
        masks: MaskCanvasSourceReader<'a>,
        epoch: CheckpointEpoch,
    ) -> Result<Self> {
        epoch.validate()?;
        ensure!(
            source.descriptor() == epoch.descriptor(false)
                && masks.descriptor == epoch.descriptor(true),
            "prepared source/mask canvas provenance mismatch"
        );
        Ok(Self {
            source,
            masks,
            epoch,
        })
    }
    pub(super) fn check(&self, epoch: &CheckpointEpoch) -> Result<()> {
        self.epoch.require(epoch)?;
        ensure!(
            self.source.descriptor() == epoch.descriptor(false),
            "prepared source descriptor changed"
        );
        self.masks.check()
    }
}
