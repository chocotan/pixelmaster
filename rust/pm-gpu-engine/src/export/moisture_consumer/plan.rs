use super::ConsumerEpoch;
use crate::{
    export::{portrait_checkpoint::CheckpointMemory, SourceWindow},
    passes::portrait_beauty::{
        moisture::{BufferImage, MoistureParams, MoisturePlan},
        resource_plan::MaskCoverage,
    },
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;

/// Metadata copied from MoisturePlan::stage_metadata, never an independent DAG.
#[derive(Clone, Debug)]
pub struct ConsumerStage {
    pub ordinal: usize,
    pub module: usize,
    pub entry: &'static str,
    pub level: u32,
    pub flags: u32,
    pub extent: RenderExtent,
    pub inputs: [Option<usize>; 6],
    pub output: Option<usize>,
}
impl ConsumerStage {
    pub(super) fn bindings(&self) -> &'static [usize] {
        match self.entry {
            "init" => &[0, 1],
            "refine" | "clean" | "top" => &[0],
            "direction" | "majority" => &[0, 4],
            "directed" => &[0, 1, 2, 4, 5],
            "up" => &[0, 1, 2, 3, 4],
            "finish" => &[0, 1, 2, 3],
            _ => unreachable!(),
        }
    }
}
/// Bounded plane footprint for a stage tile. With local x>>1 guide indexing,
/// finish's guide lookup is strictly contained in its half() interpolation window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlaneFootprint {
    pub primary: SourceWindow,
    pub guide: Option<SourceWindow>,
}
impl PlaneFootprint {
    pub fn pixels(self) -> u64 {
        self.primary.extent.pixels() + self.guide.map_or(0, |w| w.extent.pixels())
    }
}
pub struct ConsumerPlan {
    pub(super) epoch: ConsumerEpoch,
    pub(super) edge: u32,
    pub(super) images: Vec<BufferImage>,
    stages: Vec<ConsumerStage>,
    pub(super) ordered_s3: bool,
}
impl ConsumerPlan {
    pub fn new(epoch: ConsumerEpoch, edge: u32) -> Result<Self> {
        epoch.validate()?;
        ensure!(
            (1..=1024).contains(&edge),
            "consumer tile edge must be 1..1024"
        );
        let [w, h] = epoch.pyramid.prepared.key.canvas;
        let p = MoistureParams {
            face_amount: f32::from_bits(epoch.amount_bits[0]),
            body_amount: f32::from_bits(epoch.amount_bits[1]),
            ..Default::default()
        };
        let native = MoisturePlan::new(w, h, &p, MaskCoverage::Present)?;
        ensure!(
            native.original_pyramid_stages().count() == 5,
            "consumer requires active five-level native pyramid"
        );
        let stages = native
            .stage_metadata()
            .enumerate()
            .skip(5)
            .map(
                |(ordinal, (module, entry, level, flags, extent, inputs, output))| ConsumerStage {
                    ordinal,
                    module,
                    entry,
                    level,
                    flags,
                    extent: RenderExtent {
                        width: extent[0],
                        height: extent[1],
                    },
                    inputs,
                    output,
                },
            )
            .collect::<Vec<_>>();
        ensure!(
            stages.last().is_some_and(|s| s.entry == "finish"),
            "incomplete native consumer DAG"
        );
        let plan = Self {
            epoch,
            edge,
            images: native.images,
            ordered_s3: false,
            stages,
        };
        plan.memory_plan()?;
        Ok(plan)
    }
    /// The ordered S3 compositor carries a binary write marker between
    /// operators. Standalone consumers retain their reserved-zero byte API.
    pub(crate) fn for_composition(mut self) -> Self {
        self.ordered_s3 = true;
        self
    }
    pub fn epoch(&self) -> &ConsumerEpoch {
        &self.epoch
    }
    pub fn stages(&self) -> &[ConsumerStage] {
        &self.stages
    }
    pub fn windows(&self, extent: RenderExtent) -> impl Iterator<Item = SourceWindow> + '_ {
        (0..extent.height)
            .step_by(self.edge as usize)
            .flat_map(move |y| {
                (0..extent.width)
                    .step_by(self.edge as usize)
                    .map(move |x| SourceWindow {
                        origin: [x, y],
                        extent: RenderExtent {
                            width: self.edge.min(extent.width - x),
                            height: self.edge.min(extent.height - y),
                        },
                    })
            })
    }
    pub fn footprint(
        &self,
        stage: &ConsumerStage,
        binding: usize,
        core: SourceWindow,
    ) -> Result<PlaneFootprint> {
        ensure!(
            self.stages
                .get(stage.ordinal.saturating_sub(5))
                .is_some_and(|s| s.ordinal == stage.ordinal
                    && s.entry == stage.entry
                    && s.inputs == stage.inputs
                    && s.flags == stage.flags
                    && s.level == stage.level
                    && s.extent == stage.extent
                    && s.output == stage.output
                    && s.module == stage.module)
                && stage.bindings().contains(&binding),
            "foreign consumer stage/binding"
        );
        core.validate_bounds(stage.extent)?;
        let image = &self.images
            [stage.inputs[binding].ok_or_else(|| anyhow::anyhow!("missing native image"))?];
        let full = RenderExtent {
            width: image.width,
            height: image.height,
        };
        let radius = match (stage.entry, binding) {
            ("init", 0) => 3,
            ("refine", 0) | ("majority", 0) | ("direction", 0) => 2,
            ("clean", 0) => (7 - stage.level).max(3),
            ("top", 0) | ("directed", 0) => 5,
            _ => 0,
        };
        let guide = || mapped(core, full, |x, y| [x >> 1, y >> 1], 0);
        let half = || mapped(core, full, |x, y| [x >> 1, y >> 1], 1);
        let primary = match (stage.entry, binding) {
            ("init", 1) if stage.level != 4 => guide(),
            ("directed", 1) => guide(),
            ("up", 2..=3) | ("finish", 1..=3) => half(),
            _ => mapped(core, full, |x, y| [x, y], radius),
        };
        Ok(PlaneFootprint {
            primary,
            guide: None,
        })
    }
    pub fn memory_plan(&self) -> Result<CheckpointMemory> {
        let e = u64::from(self.edge);
        // ca: max radius 5; clean: max radius 6. Six input planes, plus the
        // disjoint finish guide, never a bounding box across the full source.
        let halo = 12;
        let packed = 7 * (e + halo).pow(2) * 8;
        let output = e * e * 8;
        let textures = e * e * 40; // working4 + fields16 + four mask taps16 + final4
        let queue_uploads = (e * 16).div_ceil(256) * 256 * e * 3;
        let buffers = packed + output * 2 + e * e * 32 + queue_uploads + 4096;
        // GPU mask indices, sorted gather requests, gathered texels, readback,
        // outputs and upload staging. Bound independent of full-canvas size.
        let host = packed + output * 2 + e * e * 192 + queue_uploads + 4096;
        let spool = self
            .images
            .iter()
            .skip(5)
            .map(BufferImage::bytes)
            .sum::<u64>()
            + self.epoch.output_descriptor().extent.pixels() * 4;
        Ok(CheckpointMemory {
            texture_bytes: textures,
            buffer_bytes: buffers,
            host_bytes: host,
            spool_bytes: spool,
        })
    }
}
fn mapped(
    core: SourceWindow,
    full: RenderExtent,
    f: impl Fn(u32, u32) -> [u32; 2],
    radius: u32,
) -> SourceWindow {
    let a = f(core.origin[0], core.origin[1]);
    let b = f(
        core.origin[0] + core.extent.width - 1,
        core.origin[1] + core.extent.height - 1,
    );
    let origin = [
        a[0].saturating_sub(radius).min(full.width - 1),
        a[1].saturating_sub(radius).min(full.height - 1),
    ];
    let end = [
        b[0].saturating_add(radius + 1).min(full.width),
        b[1].saturating_add(radius + 1).min(full.height),
    ];
    SourceWindow {
        origin,
        extent: RenderExtent {
            width: end[0] - origin[0],
            height: end[1] - origin[1],
        },
    }
}
