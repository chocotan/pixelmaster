use super::{PyramidEpoch, PyramidLevel};
use crate::{
    export::{portrait_checkpoint::CheckpointMemory, SourceWindow},
    passes::portrait_beauty::moisture::MoisturePlan,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PyramidStage {
    pub level: PyramidLevel,
    pub entry: &'static str,
    pub extent: RenderExtent,
}
/// Immutable native five-level ORIGINAL packed pyramid schedule only.
pub struct PyramidPlan {
    pub(super) epoch: PyramidEpoch,
    pub(super) edge: u32,
    pub(super) stages: [PyramidStage; 5],
}
#[derive(Clone, Copy, Debug)]
pub(super) struct GatherWindow {
    pub window: SourceWindow,
    pub strip_y: u32,
    pub strip_height: u32,
}
impl GatherWindow {
    pub fn pixels(self) -> u64 {
        self.window.extent.pixels() + u64::from(self.strip_height) + 1
    }
}
impl PyramidPlan {
    pub fn new(epoch: PyramidEpoch, edge: u32, native: &MoisturePlan) -> Result<Self> {
        epoch.validate()?;
        ensure!(
            edge > 0 && edge <= 1024,
            "pyramid tile edge must be 1..1024"
        );
        ensure!(
            [native.width, native.height] == epoch.prepared.key.canvas
                && native.images.len() >= 5
                && native.padded
                    == [
                        native.width.div_ceil(64) * 64,
                        native.height.div_ceil(64) * 64
                    ],
            "native pyramid canvas/padding mismatch"
        );
        let stages: Vec<_> = native
            .original_pyramid_stages()
            .map(|(entry, lv, image)| {
                ensure!(
                    lv < 5
                        && image.words == 2
                        && entry == if lv == 0 { "build" } else { "down" }
                        && [image.width, image.height]
                            == [native.padded[0] >> lv, native.padded[1] >> lv],
                    "non-native pyramid stage"
                );
                Ok(PyramidStage {
                    level: PyramidLevel::ALL[lv as usize],
                    entry,
                    extent: RenderExtent {
                        width: image.width,
                        height: image.height,
                    },
                })
            })
            .collect::<Result<_>>()?;
        let stages: [PyramidStage; 5] = stages
            .try_into()
            .map_err(|_| anyhow::anyhow!("requires five active native pyramid stages"))?;
        ensure!(
            stages
                .iter()
                .enumerate()
                .all(|(i, s)| s.level as usize == i),
            "native pyramid level order"
        );
        let plan = Self {
            epoch,
            edge,
            stages,
        };
        plan.memory_plan()?;
        Ok(plan)
    }
    pub fn epoch(&self) -> &PyramidEpoch {
        &self.epoch
    }
    pub fn stages(&self) -> &[PyramidStage; 5] {
        &self.stages
    }
    pub fn windows(&self, level: PyramidLevel) -> impl Iterator<Item = SourceWindow> + '_ {
        let e = self.stages[level as usize].extent;
        (0..e.height)
            .step_by(self.edge as usize)
            .flat_map(move |y| {
                (0..e.width)
                    .step_by(self.edge as usize)
                    .map(move |x| SourceWindow {
                        origin: [x, y],
                        extent: RenderExtent {
                            width: self.edge.min(e.width - x),
                            height: self.edge.min(e.height - y),
                        },
                    })
            })
    }
    pub(super) fn build_window(&self, core: SourceWindow) -> SourceWindow {
        let [w, h] = self.epoch.prepared.key.canvas;
        let origin = [core.origin[0].min(w - 1), core.origin[1].min(h - 1)];
        SourceWindow {
            origin,
            extent: RenderExtent {
                width: (core.origin[0] + core.extent.width).min(w) - origin[0],
                height: (core.origin[1] + core.extent.height).min(h) - origin[1],
            },
        }
    }
    /// Exact union: regular halo, x=0 carry strip, and global bottom-right fallback.
    /// Includes every tap; a bounding box of the four corners is insufficient.
    pub(super) fn down_window(input: RenderExtent, core: SourceWindow) -> GatherWindow {
        let origin = [
            core.origin[0]
                .saturating_mul(2)
                .saturating_sub(1)
                .min(input.width - 1),
            core.origin[1]
                .saturating_mul(2)
                .saturating_sub(1)
                .min(input.height - 1),
        ];
        let end = [
            ((core.origin[0] + core.extent.width - 1) * 2 + 2).min(input.width),
            ((core.origin[1] + core.extent.height - 1) * 2 + 3).min(input.height),
        ];
        GatherWindow {
            window: SourceWindow {
                origin,
                extent: RenderExtent {
                    width: end[0] - origin[0],
                    height: end[1] - origin[1],
                },
            },
            strip_y: origin[1],
            strip_height: end[1] - origin[1],
        }
    }
    pub fn memory_plan(&self) -> Result<CheckpointMemory> {
        let e = u64::from(self.edge);
        let output = e * e * 8;
        let packed = ((2 * e + 1) * (2 * e + 2) + (2 * e + 2) + 1) * 8;
        let upload = (e * 4).div_ceil(256) * 256 * e;
        let buffers = (packed + 2 * output + 128).max(2 * upload + 2 * output + 128);
        let spool = self.stages.iter().map(|s| s.extent.pixels() * 8).sum();
        Ok(CheckpointMemory {
            texture_bytes: e * e * 4,
            buffer_bytes: buffers,
            host_bytes: packed + 2 * output + 2 * upload + 512,
            spool_bytes: spool,
        })
    }
}
