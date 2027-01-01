use super::{CheckpointMemory, SourceWindow, StreamEpoch};
use crate::passes::portrait_beauty::composition::{
    CompositionPlan, Compute, Operation, TextureRef,
};
use anyhow::{ensure, Context, Result};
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
    /// Step down the requested portrait stream tile edge (`512 -> 384 -> 256 -> 128`) according
    /// to live physical VRAM availability so large exports stay within tight GPU memory bounds.
    pub fn adaptive_edge_for_vram(
        requested_edge: u32,
        physical_free_bytes: Option<u64>,
        tier: &pm_render_contract::gpu_budget::GpuBudgetTierConfig,
    ) -> u32 {
        let cap = tier.export_vram_plan(physical_free_bytes).stream_tile_edge;
        requested_edge.clamp(1, 512).min(cap.clamp(1, 512))
    }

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
        if !native.skin_planes.is_empty() {
            let revision = crate::graph::node::fingerprint(&(
                epoch.prepared.prepared_revision, native.skin_revision, "S3-complete-output-f32",
            )).max(1);
            ensure!(epoch.output_revision == revision, "stale skin texture stream revision");
        }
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
        let planes = native.unification_guard_planes();
        if planes > 0 {
            let face = epoch.face_body.extent;
            let atlas = epoch.hlf_mask.context("missing face unification guard")?.extent;
            ensure!(
                atlas.width == face.width && atlas.height == face.height * planes,
                "stream face unification guard extent mismatch"
            );
        }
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
                let planes = self.native.unification_guard_planes();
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
                let body = p.unify[1] > 0.;
                if body || planes > 0 {
                    bindings.push((7, TextureRef::Fields));
                }
                if planes > 0 {
                    bindings.push((11, TextureRef::HlfMask));
                }
                // Deltas are appended by the runner from the original verified statistics.
                (
                    "unification",
                    match (body, planes > 0) {
                        (true, false) => "unify",
                        (false, false) => "unify_face",
                        (true, true) => "unify_guarded",
                        (false, true) => "unify_face_guarded",
                    },
                    bindings,
                    9,
                    self.uniform(
                        [
                            p.unify[0].max(0.) * 0.01,
                            p.unify[1].max(0.) * 0.01,
                            planes as f32,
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
        if module == "skin_texture" {
            return self.skin_window(entry, uniform, core, false);
        }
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
    // The stream spools each intermediate in its native domain. Only gather and
    // reproject cross domains; the two blur axes never read canvas neighbours.
    pub(super) fn skin_window(
        &self, entry: &str, u: &[u8], core: SourceWindow, second: bool,
    ) -> Result<SourceWindow> {
        let word = |offset| super::hlf::word(u, offset);
        ensure!([word(0)?,word(4)?] == self.native.size && [word(8)?,word(12)?] == [0,0],
            "skin stream requires the complete logical canvas");
        let work = [word(24)?,word(28)?];
        let gather = matches!(entry, "gather_area" | "gather_face");
        if !gather && !second {
            let size = match entry {
                "simple_gauss" | "surface_axis" | "gauss9_axis" => work,
                _ => self.native.size,
            };
            return super::hlf::expand(core, size, self.halo_values("skin_texture",entry,u)?);
        }
        let (src, dst) = if gather { (self.native.size, work) } else { (work, self.native.size) };
        core.validate_bounds(RenderExtent {width:dst[0],height:dst[1]})?;
        ensure!(!src.contains(&0), "empty skin input domain");
        let mut origin = [0;2];
        let mut span = [0;2];
        for (i, len) in [core.extent.width,core.extent.height].into_iter().enumerate() {
            let (offset, scale) = if matches!(entry,"gather_face" | "normal_face") {
                (f32::from_bits(word(32+i*4)?), f32::from_bits(word(40+i*4)?))
            } else { (0.,1.) };
            ensure!(offset.is_finite() && scale.is_finite() && scale > 0., "invalid skin ROI");
            let sample = |q: u32| {
                let uv = (q as f32 + 0.5) / dst[i] as f32;
                let mapped = if gather { offset + uv * scale } else { (uv - offset) / scale };
                (mapped * src[i] as f32 - 0.5).floor().clamp(0., (src[i]-1) as f32) as u32
            };
            // Include both linear taps and a guard texel for contracted GPU arithmetic.
            origin[i] = sample(core.origin[i]).saturating_sub(1);
            let end = (sample(core.origin[i]+len-1)+3).min(src[i]);
            span[i] = end-origin[i];
        }
        Ok(SourceWindow {origin,extent:RenderExtent {width:span[0],height:span[1]}})
    }
    pub(super) fn skin_edge(&self, op: &Compute) -> Result<u32> {
        if !matches!(op.entry, "gather_area" | "gather_face") { return Ok(self.edge); }
        // Limit downsampled gathers too: a single 512² face tile may otherwise
        // cover most of a very large source. The work resolution stays fixed.
        let mut edge = self.edge;
        for i in 0..2 {
            let work = super::hlf::word(&op.uniform,24+4*i)?;
            let scale = if op.entry == "gather_face" {
                f32::from_bits(super::hlf::word(&op.uniform,40+4*i)?)
            } else { 1. };
            ensure!(scale.is_finite() && scale > 0. && work > 0, "invalid skin gather scale");
            let ratio = self.native.size[i] as f64 * f64::from(scale) / f64::from(work);
            edge = edge.min((f64::from(self.edge) / ratio).floor() as u32);
        }
        Ok(edge.max(1))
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
            ("skin_texture", "surface_axis") => axis(20, float(52)? != 0.),
            ("skin_texture", "gauss9_axis") => axis(6, float(52)? != 0.),
            ("skin_texture", "simple_gauss" | "gather_area" | "gather_face") => [1;2],
            // Only the second input is resampled. The first must match the fields tile.
            ("skin_texture", "skin_sharp" | "normal_face" | "gray_curve" | "project_overlay") => [0;2],
            ("frequency", "triangular") => axis(integer(20)?,integer(48)?!=0),
            ("frequency", "surface_joint_rgb_1d") => axis(integer(24)?, integer(48)? != 0),
            ("frequency", "surface") => [integer(24)?; 2],
            ("frequency", "reconstruct_face_roi") => [2 * integer(48)?; 2],
            ("surface", "triangular" | "skin_reference" | "skin_wide") => [0; 2], // Task89 owns these exact per-kernel footprints.
            ("prepare", "prepare" | "blemish" | "pouch")
            | ("surface", "finish_byte")
            | ("glow", "dominant_rows" | "dominant_finish")
            | ("unification", "unify" | "unify_face" | "unify_guarded" | "unify_face_guarded")
            | (
                "frequency",
                "resize_byte"
                    | "mean_rows"
                    | "mean_finish"
                    | "reconstruct_byte"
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
        // The source-axis adapter reorders one RGBA8 or RGBA32F tile at a time.
        let moisture_scratch = if self.native.moisture.orientation != 0 { core * 16 } else { 0 };
        let taps = if self.epoch.semantics.is_some() {4 * super::input::TAP_BYTES as u64} else {0};
        // Warped fields can span the full top plane even on a small tile.
        // Reserve its maximum padded upload, never the unused body plane.
        let guard = if self.native.unification_guard_planes() > 0 {
            let face = self.epoch.face_body.extent;
            (u64::from(face.width) * 4).next_multiple_of(256) * u64::from(face.height)
        } else { 0 };
        // Real inputs, compact semantic taps, coordinate requests, padded readbacks,
        // queue staging, uniforms and LUTs all enter the caller's single ledger.
        let (hlf_texture,hlf_buffer,hlf_host)=super::hlf::working_memory(&self.native,self.edge)?;
        let lut=if self.has_hlf() {crate::passes::portrait_beauty::hlf_math::LUT_BYTES} else {0};
        // Each dispatch owns its R8 copies only until readback. Account for padded
        // staging and a whole reprojected face even when the canvas tile is tiny.
        let mut skin_peak = 0;
        for operation in self.native.operations() {
            let Operation::Compute(op) = operation else { continue };
            if op.module != "skin_texture" { continue; }
            let mut bytes = 0u64;
            for (_, reference) in &op.textures {
                let TextureRef::Skin(id) = reference else { continue };
                let plane = self.native.skin_planes.get(*id)
                    .ok_or_else(|| anyhow::anyhow!("missing skin stream plane"))?;
                let [width, height] = plane.size.map(u64::from);
                ensure!(width > 0 && height > 0 && width * height == plane.data.len() as u64,
                    "invalid skin stream plane");
                bytes = bytes.checked_add(width.next_multiple_of(256) * height)
                    .ok_or_else(|| anyhow::anyhow!("skin stream plane size overflow"))?;
            }
            // A gather uses at most edge + 4 per axis, filters use edge + 40.
            let tile = u64::from(self.edge + 40).pow(2);
            let scratch = if op.entry == "normal_face" { 1000 * 1000 * 4 } else { 0 };
            skin_peak = skin_peak.max(bytes + tile * 40 + scratch + 131072);
        }
        Ok(CheckpointMemory {
            texture_bytes: (window * 8 * 16 + core * 32 + guard).max(hlf_texture).max(skin_peak),
            buffer_bytes: (window * 8 * 16 + core * (taps + 80 + 32) + 131072 + guard).max(hlf_buffer).max(skin_peak)+lut,
            host_bytes: (window * 8 * 16 + core * (taps + 80 + 128) + 131072 + guard).max(hlf_host).max(skin_peak)+lut+moisture_scratch,
            spool_bytes: 0,
        })
    }
}
