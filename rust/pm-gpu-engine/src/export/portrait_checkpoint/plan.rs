use super::{input::byte_len, CheckpointEpoch};
use crate::{
    export::{SourceDescriptor, SourceReader, SourceWindow},
    passes::portrait_beauty::{
        resource_plan::MaskCoverage,
        surface_plan::{SurfaceImage, SurfacePlan, SurfaceStage},
    },
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;

/// Payload reservations join the caller's host/disk ledger, including retained
/// accepted checkpoints. No image payload is accumulated in this module's RAM.
pub trait CheckpointLedger: Send + Sync {
    /// Atomically charge this same caller ledger, or fail without changing it.
    fn reserve(&self, memory: &CheckpointMemory) -> Result<()>;
    fn release(&self, memory: &CheckpointMemory);
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CheckpointMemory {
    pub texture_bytes: u64,
    pub buffer_bytes: u64,
    pub host_bytes: u64,
    pub spool_bytes: u64,
}
pub struct CheckpointPlan {
    pub(super) epoch: CheckpointEpoch,
    pub(super) edge: u32,
    pub(super) surface: SurfacePlan,
}
impl CheckpointPlan {
    pub fn new(epoch: CheckpointEpoch, edge: u32, coverage: MaskCoverage) -> Result<Self> {
        epoch.validate()?;
        ensure!(
            edge > 0 && edge <= 1024,
            "checkpoint tile edge must be 1..1024"
        );
        let surface = SurfacePlan::references(epoch.key.canvas[0], epoch.key.canvas[1], coverage)?;
        let p = Self {
            epoch,
            edge,
            surface,
        };
        p.memory_plan()?;
        Ok(p)
    }
    pub fn epoch(&self) -> &CheckpointEpoch {
        &self.epoch
    }
    pub fn stages(&self) -> &[SurfaceStage] {
        &self.surface.stages[usize::from(!self.surface.is_identity())..]
    }
    pub fn windows(&self) -> impl Iterator<Item = SourceWindow> + '_ {
        let [w, h] = self.epoch.key.canvas;
        (0..h).step_by(self.edge as usize).flat_map(move |y| {
            (0..w)
                .step_by(self.edge as usize)
                .map(move |x| SourceWindow {
                    origin: [x, y],
                    extent: RenderExtent {
                        width: self.edge.min(w - x),
                        height: self.edge.min(h - y),
                    },
                })
        })
    }
    pub fn input_window(&self, stage: &SurfaceStage, core: SourceWindow) -> Result<SourceWindow> {
        ensure!(
            self.stages().iter().any(|s| s.entry == stage.entry
                && s.source == stage.source
                && s.output == stage.output
                && s.blur == stage.blur),
            "stage is not part of this immutable original-reference plan"
        );
        core.validate(self.epoch.descriptor(false).extent)?;
        let [w, h] = self.epoch.key.canvas;
        let [hx, hy] = match stage.entry {
            "triangular" => {
                let r = stage.blur[0]
                    .checked_mul(stage.blur[1])
                    .ok_or_else(|| anyhow::anyhow!("halo overflow"))?;
                if stage.blur[3] == 0 {
                    [r, 0]
                } else {
                    [0, r]
                }
            }
            "skin_reference" => [2 * (w.min(h) / 320).clamp(4, 16); 2],
            "skin_wide" => [2 * (w.min(h) / 96).clamp(4, 48); 2],
            _ => anyhow::bail!("not an original-reference stage"),
        };
        let origin = [
            core.origin[0].saturating_sub(hx),
            core.origin[1].saturating_sub(hy),
        ];
        let end = [
            (core.origin[0] + core.extent.width + hx).min(w),
            (core.origin[1] + core.extent.height + hy).min(h),
        ];
        Ok(SourceWindow {
            origin,
            extent: RenderExtent {
                width: end[0] - origin[0],
                height: end[1] - origin[1],
            },
        })
    }
    pub fn memory_plan(&self) -> Result<CheckpointMemory> {
        if self.surface.is_identity() {
            return Ok(CheckpointMemory::default());
        }
        // The maximum window is bounded analytically, independent of canvas pixels.
        let [w, h] = self.epoch.key.canvas;
        let halo = (2 * (w.min(h) / 96).clamp(4, 48)).max(36);
        let iw = (self.edge + 2 * halo).min(w);
        let ih = (self.edge + 2 * halo).min(h);
        let input = u64::from(iw) * u64::from(ih) * 4;
        let output = u64::from(self.edge.min(w)) * u64::from(self.edge.min(h)) * 4;
        let padded = |width: u32, height: u32| {
            u64::from((width * 4).div_ceil(256) * 256) * u64::from(height)
        };
        let readback = padded(self.edge.min(w), self.edge.min(h));
        let buffers = 2 * padded(iw, ih) + readback + 512; // queue uploads, readback, uniform + uniform upload
                                                           // Two current temporaries + replacement, then four retained originals.
        let spool = u64::from(w) * u64::from(h) * 4 * 6;
        Ok(CheckpointMemory {
            texture_bytes: 2 * input + output,
            buffer_bytes: buffers,
            host_bytes: 2 * input + readback + output + 512,
            spool_bytes: spool,
        })
    }
    pub(super) fn descriptor(&self) -> SourceDescriptor {
        self.epoch.descriptor(false)
    }
    pub(super) fn needed_later(&self, id: SurfaceImage, after: usize) -> bool {
        matches!(
            id,
            SurfaceImage::Fine | SurfaceImage::Coarse | SurfaceImage::Regional | SurfaceImage::Wide
        ) || self.stages()[after + 1..]
            .iter()
            .any(|s| s.source == Some(id))
    }
}
pub(super) fn gather(
    reader: &mut dyn SourceReader,
    descriptor: SourceDescriptor,
    window: SourceWindow,
) -> Result<Vec<u8>> {
    ensure!(
        reader.descriptor() == descriptor,
        "checkpoint reader descriptor changed"
    );
    let mut bytes = vec![0; byte_len(window, descriptor)?];
    reader.read_window(window, &mut bytes)?;
    ensure!(
        reader.descriptor() == descriptor,
        "checkpoint reader changed during gather"
    );
    Ok(bytes)
}
