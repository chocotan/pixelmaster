use super::{CheckpointMemory, SourceWindow, StreamEpoch};
use crate::passes::portrait_beauty::composition::{
    CompositionPlan, Compute, Operation, TextureRef,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
#[derive(Clone, Debug)]
pub struct PipelineReadout {
    pub ordinal: usize,
    pub module: &'static str,
    pub entry: &'static str,
    pub reads: Vec<usize>,
    pub writes: Vec<usize>,
    pub halo: [u32; 2],
    pub extent: [u32; 2],
}
/// Owns the production CompositionPlan; there is no second graph or alternate parameter profile.
pub struct PortraitStreamPlan {
    pub(super) native: CompositionPlan,
    pub(super) epoch: StreamEpoch,
    pub(super) edge: u32,
}
impl PortraitStreamPlan {
    pub fn new(native: CompositionPlan, epoch: StreamEpoch, edge: u32) -> Result<Self> {
        epoch.validate()?;
        ensure!((1..=512).contains(&edge), "stream edge must be 1..512");
        // Four 150-byte taps at edge 384 fit a 128 MiB storage binding.
        let edge = if epoch.semantics.is_some() {edge.min(384)} else {edge};
        ensure!(
            native.size == epoch.prepared.key.canvas
                && StreamEpoch::parameter_bits(native.params()) == epoch.params_bits,
            "stream production plan/epoch controls mismatch"
        );
        let has_moisture = native
            .operations()
            .iter()
            .any(|o| matches!(o, Operation::Moisture { .. }));
        ensure!(
            has_moisture == epoch.moisture.is_some(),
            "stream complete moisture epoch required exactly for native Moisture operation"
        );
        if let Some(m) = &epoch.moisture {
            ensure!(
                m.amount_bits
                    == [
                        native.params().moisturize[0].max(0.).to_bits(),
                        native.params().moisturize[1].max(0.).to_bits()
                    ],
                "stream moisture controls differ from original DAG"
            );
        }
        ensure!(
            !native.uses_hlf_mask() || epoch.hlf_mask.is_some(),
            "stream per-face ROI HLF requires an uploaded face HLF mask"
        );
        let plan = Self {
            native,
            epoch,
            edge,
        };
        plan.pipeline_plan()?;
        plan.memory_plan()?;
        Ok(plan)
    }
    pub fn epoch(&self) -> &StreamEpoch {
        &self.epoch
    }
    pub fn composition(&self) -> &CompositionPlan {
        &self.native
    }
    pub fn edge(&self) -> u32 {
        self.edge
    }
    pub fn windows(&self) -> impl Iterator<Item = SourceWindow> + '_ {
        self.domain_windows(self.epoch.source.extent,self.edge)
    }
    pub(super) fn domain_windows(&self, extent: RenderExtent, edge: u32) -> impl Iterator<Item=SourceWindow> + '_ {
        let (w,h)=(extent.width,extent.height);
        (0..h).step_by(edge as usize).flat_map(move |y| {
            (0..w).step_by(edge as usize).map(move |x|SourceWindow {
                origin:[x,y],extent:RenderExtent {width:edge.min(w-x),height:edge.min(h-y)},
            })
        })
    }
    pub(super) fn ranges(&self) -> Result<Vec<std::ops::Range<usize>>> {
        let mut index = 0;
        let mut result = Vec::new();
        let p = self.native.params();
        for operation in self.native.operations() {
            let count = match operation {
                Operation::Compute(_) | Operation::Unification { .. } => 1,
                Operation::Correction { .. } => {
                    2 * usize::from(p.repair[0] > 0.) + 2 * usize::from(p.repair[1] > 0.)
                }
                Operation::Moisture { .. } => self.native.moisture.dispatches(),
            };
            result.push(index..index + count);
            index += count;
        }
        ensure!(
            index == self.native.stages.len(),
            "production operation/stage accounting drift"
        );
        Ok(result)
    }
    pub fn pipeline_plan(&self) -> Result<Vec<PipelineReadout>> {
        let mut out = Vec::new();
        for (op, range) in self.native.operations().iter().zip(self.ranges()?) {
            if matches!(op, Operation::Moisture { .. }) {
                for (offset, (module, entry, _, _, extent, _, _)) in
                    self.native.moisture.stage_metadata().enumerate()
                {
                    let ordinal = range.start + offset;
                    let stage = &self.native.stages[ordinal];
                    out.push(PipelineReadout {
                        ordinal,
                        module: [
                            "moisture_pyramid",
                            "moisture_masks",
                            "moisture_filter",
                            "moisture_up",
                        ][module],
                        entry,
                        reads: stage.reads.clone(),
                        writes: stage.writes.clone(),
                        halo: [0; 2],
                        extent,
                    });
                }
                continue;
            }
            for ordinal in range {
                let stage = &self.native.stages[ordinal];
                let lowered = self.lower(op, ordinal)?;
                let (module, entry, halo) = if let Some(c) = lowered {
                    (c.module, c.entry, self.halo(&c)?)
                } else {
                    ("global", stage.name, [0; 2])
                };
                out.push(PipelineReadout {
                    ordinal,
                    module,
                    entry,
                    reads: stage.reads.clone(),
                    writes: stage.writes.clone(),
                    halo,
                    extent: stage.writes.first().map_or(self.native.size, |id| {
                        let key = self.native.images[*id].key;
                        [key.width, key.height]
                    }),
                });
            }
        }
        Ok(out)
    }
    pub(super) fn lower(&self, op: &Operation, ordinal: usize) -> Result<Option<Compute>> {
        let stage = &self.native.stages[ordinal];
        let p = self.native.params();
        let refs = self.native.references();
        let [src, masks, _, _, fine, coarse, regional, wide] = refs;
        use TextureRef::{Image, Write};
        let (module, entry, textures, uniform_binding, uniform) = match op {
            Operation::Compute(c) => return Ok(Some(c.clone())),
            Operation::Moisture { .. } => return Ok(None),
            Operation::Correction { .. } => {
                let output = *stage
                    .writes
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("correction stage has no output"))?;
                let bindings = match stage.name {
                    "hessian" => vec![(4, Image(src)), (11, Write(output))],
                    "blemish" => vec![
                        (4, Image(src)),
                        (5, Image(masks)),
                        (6, Image(fine)),
                        (7, Image(coarse)),
                        (8, Image(stage.reads[4])),
                        (11, Write(output)),
                    ],
                    "pouch_box" => vec![(7, Image(coarse)), (11, Write(output))],
                    "pouch" => vec![
                        (5, Image(masks)),
                        (6, Image(fine)),
                        (9, Image(stage.reads[2])),
                        (10, Image(stage.reads[3])),
                        (11, Write(output)),
                    ],
                    _ => anyhow::bail!("unknown production correction stage"),
                };
                (
                    "prepare",
                    stage.name,
                    bindings,
                    15,
                    self.uniform(
                        [
                            p.repair[0].max(0.) / 100.,
                            p.repair[1].max(0.) / 100.,
                            0.,
                            0.,
                        ],
                        &[0; 16],
                    ),
                )
            }
            Operation::Unification {
                current,
                output,
                dominant,
            } => {
                let mut bindings = vec![
                    (0, Image(*current)),
                    (1, Image(masks)),
                    (2, Image(fine)),
                    (3, Image(coarse)),
                    (4, Image(regional)),
                    (5, Image(wide)),
                    (6, Image(*dominant)),
                    (10, Write(*output)),
                ];
                if p.unify[1] > 0. {
                    bindings.push((7, TextureRef::Fields));
                }
                // Deltas are appended by the runner from the original verified statistics.
                (
                    "unification",
                    if p.unify[1] > 0. {
                        "unify"
                    } else {
                        "unify_face"
                    },
                    bindings,
                    9,
                    self.uniform(
                        [
                            p.unify[0].max(0.) * 0.01,
                            p.unify[1].max(0.) * 0.01,
                            0.,
                            p.repair[2].max(0.) * 0.01,
                        ],
                        &[0; crate::passes::portrait_beauty::unification::UNIFORM_BYTES - 32],
                    ),
                )
            }
        };
        Ok(Some(Compute {
            module,
            entry,
            textures,
            uniform_binding,
            uniform,
            table: false,
            data: vec![],
            workgroups: self.native.size.map(|v| v.div_ceil(8)),
        }))
    }
    fn uniform(&self, controls: [f32; 4], extra: &[u8]) -> Vec<u8> {
        let mut b =
            bytemuck::cast_slice(&[self.native.size[0], self.native.size[1], 0, 0]).to_vec();
        b.extend_from_slice(bytemuck::cast_slice(&controls));
        b.extend_from_slice(extra);
        b
    }
    pub fn input_window(
        &self,
        module: &str,
        entry: &str,
        uniform: &[u8],
        core: SourceWindow,
    ) -> Result<SourceWindow> {
        ensure!(module!="frequency","HLF windows require the typed input domain and exact resize coefficients");
        core.validate(self.epoch.source.extent)?;
        let halo = self.halo_values(module, entry, uniform)?;
        let origin = std::array::from_fn(|i| core.origin[i].saturating_sub(halo[i]));
        let end = [
            (core.origin[0] + core.extent.width + halo[0]).min(self.native.size[0]),
            (core.origin[1] + core.extent.height + halo[1]).min(self.native.size[1]),
        ];
        Ok(SourceWindow {
            origin,
            extent: RenderExtent {
                width: end[0] - origin[0],
                height: end[1] - origin[1],
            },
        })
    }
    fn halo(&self, c: &Compute) -> Result<[u32; 2]> {
        self.halo_values(c.module, c.entry, &c.uniform)
    }
    fn halo_values(&self, module: &str, entry: &str, u: &[u8]) -> Result<[u32; 2]> {
        let float = |offset: usize| -> Result<f32> {
            Ok(f32::from_ne_bytes(
                u.get(offset..offset + 4)
                    .ok_or_else(|| anyhow::anyhow!("production uniform truncated"))?
                    .try_into()?,
            ))
        };
        let integer = |offset:usize| -> Result<u32> {super::hlf::word(u,offset)};
        let min = self.native.size[0].min(self.native.size[1]) as f32;
        let axis = |r: u32, vertical: bool| if vertical { [0, r] } else { [r, 0] };
        Ok(match (module, entry) {
            ("prepare", "hessian") => [(3. * (min / 1366.).clamp(1., 4.)).ceil() as u32; 2],
            ("prepare", "pouch_box") => {
                [(2. * (min / 1366.).clamp(1., 4.)).ceil().clamp(2., 8.) as u32; 2]
            }
            ("glow", "luma_horizontal" | "water_byte") => axis(
                (4. * ((self.native.size[0] as f32 * self.native.size[1] as f32).sqrt()
                    * (1.85 / 1024.))
                    .clamp(1.1, 3.6))
                .ceil() as u32,
                entry == "water_byte",
            ),
            ("texture", "horizontal" | "finish_byte") => axis(
                ((if float(16)? < 0. { 4. } else { 6. }) * float(20)?).ceil() as u32 + 1,
                entry == "finish_byte",
            ),
            ("frequency", "triangular") => axis(integer(20)?,integer(48)?!=0),
            ("frequency", "surface" | "surface_joint_rgb") => [integer(24)?;2],
            ("clarity", "finish_byte") | ("runtime_clarity", "finish") => {
                [float(20)?.abs().ceil() as u32 + 1; 2]
            }
            ("surface", "triangular" | "skin_reference" | "skin_wide") => [0; 2], // Task89 owns these exact per-kernel footprints.
            ("prepare", "prepare" | "blemish" | "pouch")
            | ("surface", "finish_byte")
            | ("glow", "dominant_rows" | "dominant_finish")
            | ("unification", "unify" | "unify_face")
            | (
                "frequency",
                "resize_byte"
                    | "mean_rows"
                    | "mean_finish"
                    | "reconstruct_byte"
                    | "reconstruct_face_roi"
                    | "combine_byte"
                    | "extract_face_roi"
                    | "composite_face_roi",
            )
            | ("exit", "finish")
            | ("copy", "copy") => [0; 2],
            _ => anyhow::bail!("unclassified production stream kernel footprint: {module}/{entry}"),
        })
    }
    pub(super) fn has_hlf(&self)->bool {
        self.native.needs_hlf_lut()
    }
    pub fn memory_plan(&self) -> Result<CheckpointMemory> {
        let max_halo = self
            .pipeline_plan()?
            .iter()
            .flat_map(|p| p.halo)
            .max()
            .unwrap_or(0);
        let [w, h] = self.native.size;
        let window = u64::from((self.edge + 2 * max_halo).min(w))
            * u64::from((self.edge + 2 * max_halo).min(h));
        let core = u64::from(self.edge.min(w)) * u64::from(self.edge.min(h));
        let taps = if self.epoch.semantics.is_some() {4 * super::input::TAP_BYTES as u64} else {0};
        // Real inputs, compact semantic taps, coordinate requests, padded readbacks,
        // queue staging, uniforms and LUTs all enter the caller's single ledger.
        let (hlf_texture,hlf_buffer,hlf_host)=super::hlf::working_memory(&self.native,self.edge)?;
        let lut=if self.has_hlf() {crate::passes::portrait_beauty::hlf_math::LUT_BYTES} else {0};
        Ok(CheckpointMemory {
            texture_bytes: (window * 8 * 16 + core * 32).max(hlf_texture),
            buffer_bytes: (window * 8 * 16 + core * (taps + 80 + 32) + 131072).max(hlf_buffer)+lut,
            host_bytes: (window * 8 * 16 + core * (taps + 80 + 128) + 131072).max(hlf_host)+lut,
            spool_bytes: 0,
        })
    }
}
