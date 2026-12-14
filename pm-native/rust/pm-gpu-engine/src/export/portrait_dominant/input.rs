use crate::export::{
    portrait_checkpoint::{CheckpointCandidate, CheckpointEpoch, OriginalReference},
    SourceDescriptor, SourceReader, SourceWindow,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;

/// The only Regional constructor selects its role from the complete typed
/// checkpoint. A Fine reader with an identical descriptor is never accepted.
pub struct DominantInputs<'a> {
    checkpoint: &'a mut CheckpointCandidate,
    masks: &'a mut dyn SourceReader,
}
impl<'a> DominantInputs<'a> {
    pub fn new(
        checkpoint: &'a mut CheckpointCandidate,
        masks: &'a mut dyn SourceReader,
        epoch: &CheckpointEpoch,
    ) -> Result<Self> {
        let mut input = Self { checkpoint, masks };
        input.check(epoch)?;
        Ok(input)
    }
    pub(super) fn check(&mut self, epoch: &CheckpointEpoch) -> Result<()> {
        epoch.validate()?;
        self.checkpoint.epoch().require(epoch)?;
        ensure!(
            self.masks.descriptor() == epoch.descriptor(true),
            "dominant masks are not the same prepared canvas/epoch"
        );
        let regional = self
            .checkpoint
            .reference(OriginalReference::Regional)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "dominant requires a complete ORIGINAL Regional checkpoint, not empty coverage"
                )
            })?;
        ensure!(
            regional.descriptor() == epoch.descriptor(false),
            "dominant ORIGINAL Regional descriptor changed"
        );
        Ok(())
    }
    pub(super) fn gather(
        &mut self,
        epoch: &CheckpointEpoch,
        points: &[[u32; 2]; 144],
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<([u8; 576], [u8; 576])> {
        let mut regional = [0u8; 576];
        let mut masks = [0u8; 576];
        for (index, &point) in points.iter().enumerate() {
            check()?;
            self.check(epoch)?;
            let window = SourceWindow {
                origin: point,
                extent: RenderExtent {
                    width: 1,
                    height: 1,
                },
            };
            window.validate(epoch.descriptor(false).extent)?;
            self.checkpoint
                .reference(OriginalReference::Regional)
                .unwrap()
                .read_window(window, &mut regional[index * 4..index * 4 + 4])?;
            check()?;
            self.check(epoch)?;
            read_mask(
                self.masks,
                epoch.descriptor(true),
                window,
                &mut masks[index * 4..index * 4 + 4],
            )?;
            check()?;
            self.check(epoch)?;
        }
        Ok((regional, masks))
    }
}
fn read_mask(
    reader: &mut dyn SourceReader,
    descriptor: SourceDescriptor,
    window: SourceWindow,
    bytes: &mut [u8],
) -> Result<()> {
    ensure!(
        reader.descriptor() == descriptor,
        "dominant stale mask before read"
    );
    reader.read_window(window, bytes)?;
    ensure!(
        reader.descriptor() == descriptor,
        "dominant stale mask after read"
    );
    Ok(())
}
