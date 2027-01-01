use super::{
    globals::reference_kind,
    gpu::{Address, Upload, WindowGpu},
    spool::Spool,
    *,
};
use crate::{
    export::{
        portrait_checkpoint::CheckpointCandidate, portrait_dominant::DominantCandidate,
        SourceReader,
    },
    passes::portrait_beauty::composition::{Compute, Operation, TextureRef},
};
use anyhow::{Context, Result};
use pm_render_contract::ElementType;
pub(super) struct State {
    pub images: Vec<Option<Spool>>,
    pub checkpoint: Option<CheckpointCandidate>,
    pub dominant: Option<DominantCandidate>,
    pub stats: StreamStats,
}
impl PortraitStreamPlan {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute<'ctx>(
        &self,
        ctx: &'ctx GpuContext,
        pool: &mut TexturePool,
        inputs: &mut StreamInputs<'_>,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        host: Arc<Lease>,
        gpu: &WindowGpu,
        guard: &mut impl FnMut(&StreamEpoch, StreamEvent<'_>) -> Result<()>,
    ) -> Result<StreamCandidate<'ctx>> {
        let mut state = State {
            images: (0..=self.native.images.len()).map(|_| None).collect(),
            checkpoint: None,
            dominant: None,
            stats: StreamStats {
                host_reserved_bytes: host.memory.host_bytes,
                ..Default::default()
            },
        };
        let output = self.native.images.len();
        if self.native.is_identity() {
            let mut spool = Spool::create(
                &directory.join("s3-identity.f32"),
                PlaneDescriptor {
                    image: output,
                    extent: self.epoch.source.extent,
                    kind: PlaneKind::LinearRgba32,
                },
                self.edge,
                ledger.clone(),
            )?;
            for core in self.windows() {
                inputs.verify(&self.epoch)?;
                guard(
                    &self.epoch,
                    StreamEvent::at(0, "identity", StreamPoint::BeforeGather, Some(core)),
                )?;
                let bytes = if self.epoch.source.element_type == ElementType::F32 {
                    input::gather(inputs.source, core, 16)?
                } else {
                    let mut address = Address::new(core);
                    address.input(0, core.origin, self.native.size);
                    let upload = Upload {
                        binding: 0,
                        extent: [core.extent.width, core.extent.height],
                        format: wgpu::TextureFormat::Rgba16Float,
                        bytes: input::gather(inputs.source, core, 8)?,
                    };
                    gpu.render(
                        ctx,
                        pool,
                        "copy",
                        "copy",
                        1,
                        bytemuck::cast_slice(&[self.native.size[0], self.native.size[1], 0, 0]),
                        &address,
                        &[upload],
                        &[],
                        &[(2, wgpu::TextureFormat::Rgba32Float)],
                        &mut || {
                            ctx.check()?;
                            guard(
                                &self.epoch,
                                StreamEvent::at(
                                    0,
                                    "identity",
                                    StreamPoint::GpuProgress,
                                    Some(core),
                                ),
                            )
                        },
                    )?
                    .remove(0)
                };
                spool.write_next(core, &bytes)?;
                state.stats.tiles += 1;
            }
            spool.seal()?;
            state.images[output] = Some(spool);
        }
        for (operation, range) in self.native.operations().iter().zip(self.ranges()?) {
            match operation {
                Operation::Moisture { current, output } => {
                    inputs.verify(&self.epoch)?;
                    guard(
                        &self.epoch,
                        StreamEvent::at(range.start, "moisture", StreamPoint::BeforeStage, None),
                    )?;
                    self.moisture(
                        ctx,
                        pool,
                        &mut state,
                        inputs,
                        *current,
                        *output,
                        range.end - 1,
                        directory,
                        ledger.clone(),
                        guard,
                    )?;
                    for (offset, (_, entry, _, _, extent, _, _)) in
                        self.native.moisture.stage_metadata().enumerate()
                    {
                        state.stats.stage_pixels.push((
                            range.start + offset,
                            entry,
                            u64::from(extent[0]) * u64::from(extent[1]),
                        ));
                    }
                    self.release(&mut state, range.end - 1);
                }
                _ => {
                    for ordinal in range {
                        inputs.verify(&self.epoch)?;
                        ctx.check()?;
                        let mut op = self
                            .lower(operation, ordinal)?
                            .context("missing production local dispatch")?;
                        guard(
                            &self.epoch,
                            StreamEvent::at(ordinal, op.entry, StreamPoint::BeforeStage, None),
                        )?;
                        if op.module == "surface"
                            && matches!(op.entry, "triangular" | "skin_reference" | "skin_wide")
                        {
                            self.checkpoint(
                                ctx,
                                pool,
                                &mut state,
                                inputs,
                                directory,
                                ledger.clone(),
                                guard,
                            )?;
                        } else if op.module=="frequency" && op.entry=="mean_rows" {
                            self.hlf_mean_rows(&op,ordinal,&mut state,inputs,directory,ledger.clone(),guard)?;
                        } else if op.module == "glow"
                            && matches!(op.entry, "dominant_rows" | "dominant_finish")
                        {
                            self.dominant(ctx, pool, &mut state, inputs, ledger.clone(), guard)?;
                        } else {
                            if op.module == "unification" {
                                let deltas = inputs
                                    .statistics
                                    .context("missing original statistics")?
                                    .body_deltas();
                                let bank_offset = 32 + std::mem::size_of_val(deltas);
                                op.uniform[32..bank_offset].copy_from_slice(bytemuck::cast_slice(deltas));
                                if let Some(s) = &self.epoch.semantics {
                                    op.uniform[bank_offset..].copy_from_slice(bytemuck::cast_slice(&[
                                        s.extent.width,
                                        s.extent.height,
                                        0,
                                        inputs.statistics.unwrap().semantic_slots(),
                                    ]));
                                }
                            } else if op.module == "surface" && op.entry == "finish_byte" {
                                if let Some(s) = &self.epoch.semantics {
                                    op.uniform[48..64].copy_from_slice(bytemuck::cast_slice(&[
                                        s.extent.width,
                                        s.extent.height,
                                        1u32,
                                        inputs.statistics.map_or(pm_render_contract::semantics::PERSON_SLOTS as u32, |stats|stats.semantic_slots()),
                                    ]));
                                }
                            }
                            self.local(
                                ctx,
                                pool,
                                gpu,
                                &op,
                                ordinal,
                                &mut state,
                                inputs,
                                directory,
                                ledger.clone(),
                                guard,
                            )?;
                        }
                        state.stats.stage_pixels.push((
                            ordinal,
                            self.native.stages[ordinal].name,
                            if op.entry == "dominant_rows" {
                                24
                            } else if op.entry == "dominant_finish" {
                                2
                            } else {
                                self.operation_extent(&op)?.pixels()
                            },
                        ));
                        self.release(&mut state, ordinal);
                    }
                }
            }
        }
        inputs.verify(&self.epoch)?;
        ctx.check()?;
        let output = state.images[output]
            .take()
            .context("S3 did not produce the complete linear exit")?;
        output.check()?;
        state.stats.pool_peak_bytes = pool.peak_allocated_bytes();
        Ok(StreamCandidate {
            epoch: self.epoch.clone(),
            device: &ctx.device,
            output,
            stats: state.stats,
            host,
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn local(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        gpu: &WindowGpu,
        op: &Compute,
        ordinal: usize,
        state: &mut State,
        inputs: &mut StreamInputs<'_>,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        guard: &mut impl FnMut(&StreamEpoch, StreamEvent<'_>) -> Result<()>,
    ) -> Result<()> {
        let outputs: Vec<_> = op
            .textures
            .iter()
            .filter_map(|(b, r)| match r {
                TextureRef::Write(id) => Some((*b, *id, self.native.images[*id].key.format)),
                TextureRef::Output => Some((
                    *b,
                    self.native.images.len(),
                    wgpu::TextureFormat::Rgba32Float,
                )),
                _ => None,
            })
            .collect();
        let output_extent=self.operation_extent(op)?;
        let stage_edge = match (op.module, op.entry) {
            ("frequency", "mean_finish") => self.edge.max(3),
            ("skin_texture", _) => self.skin_edge(op)?,
            _ => self.edge,
        };
        let mut spools = Vec::new();
        for (binding, id, format) in &outputs {
            let refs = self.native.references();
            // HLF atlas colors carry the change marker through each person's
            // ROI. The mask output, intermediate lows and legacy byte path
            // still require a zero fourth lane.
            let hlf_color = op.module == "frequency" && match op.entry {
                "extract_face_roi" => *binding == 8,
                "reconstruct_byte" => super::hlf::word(&op.uniform, 52)? != 0,
                "reconstruct_face_roi" | "composite_face_roi" => true,
                _ => false,
            };
            let kind = if *format == wgpu::TextureFormat::Rgba32Float {
                PlaneKind::LinearRgba32
            } else if *format == wgpu::TextureFormat::Rgba32Uint {
                PlaneKind::IntegerRgba32
            } else if *format == wgpu::TextureFormat::Rgba16Float {
                PlaneKind::FloatRgba16
            } else if op.module == "skin_texture" || hlf_color {
                PlaneKind::SkinRgba
            } else if *id == refs[0] {
                PlaneKind::OriginalBytes
            } else if *id == refs[1] {
                PlaneKind::PreparedMasks
            } else {
                PlaneKind::RgbBytes
            };
            spools.push(Spool::create(
                &directory.join(format!("s3-{ordinal:03}-{id:03}.stage")),
                PlaneDescriptor {
                    image: *id,
                    extent: output_extent,
                    kind,
                },
                stage_edge,
                ledger.clone(),
            )?);
        }
        for core in self.domain_windows(output_extent,stage_edge) {
            inputs.verify(&self.epoch)?;
            guard(
                &self.epoch,
                StreamEvent::at(ordinal, op.entry, StreamPoint::BeforeGather, Some(core)),
            )?;
            let window = if op.module=="frequency" {core} else {self.input_window(op.module, op.entry, &op.uniform, core)?};
            let mut address = Address::new(core);
            let mut uploads = Vec::new();
            let mut check = || {
                ctx.check()?;
                guard(
                    &self.epoch,
                    StreamEvent::at(ordinal, op.entry, StreamPoint::GpuProgress, Some(core)),
                )
            };
            let semantic = super::sparse::sidecars(
                gpu,
                ctx,
                pool,
                op,
                &self.epoch,
                inputs,
                core,
                &mut address,
                &mut uploads,
                self.edge,
                &mut check,
            )?;
            for (binding, reference) in &op.textures {
                if uploads.iter().any(|u| u.binding == *binding)
                    || matches!(reference, TextureRef::Write(_) | TextureRef::Output)
                {
                    continue;
                }
                let (bytes, extent, format, origin, full) = match reference {
                    TextureRef::Skin(id) => {
                        let plane = self.native.skin_planes.get(*id).context("missing skin material")?;
                        (plane.data.to_vec(), plane.size, wgpu::TextureFormat::R8Unorm, [0;2], plane.size)
                    }
                    TextureRef::Original => {
                        // The surface gather reads alpha from the same canvas taps as RGB.
                        let source = if op.module == "skin_texture" { window } else { core };
                        let f32 = self.epoch.source.element_type == ElementType::F32;
                        (
                            input::gather(inputs.source, source, if f32 { 16 } else { 8 })?,
                            [source.extent.width, source.extent.height],
                            if f32 {
                                wgpu::TextureFormat::Rgba32Float
                            } else {
                                wgpu::TextureFormat::Rgba16Float
                            },
                            source.origin,
                            self.native.size,
                        )
                    }
                    TextureRef::Fields => {
                        let fw = if op.module == "frequency" && op.entry == "extract_face_roi" {
                            let rx = super::hlf::word(&op.uniform, 20)?;
                            let ry = super::hlf::word(&op.uniform, 24)?;
                            SourceWindow {
                                origin: [rx + core.origin[0], ry + core.origin[1]],
                                extent: core.extent,
                            }
                        } else {
                            core
                        };
                        (
                            input::gather(inputs.fields, fw, 16)?,
                            [fw.extent.width, fw.extent.height],
                            wgpu::TextureFormat::Rgba32Float,
                            fw.origin,
                            self.native.size,
                        )
                    }
                    TextureRef::HlfMask => {
                        let field_binding = if op.module == "unification" { 7 } else { 6 };
                        let fields_bytes = uploads
                            .iter()
                            .find(|u| u.binding == field_binding)
                            .map(|u| u.bytes.as_slice())
                            .context("face atlas sampling requires fields before hlf_mask")?;
                        let hlf_desc = self
                            .epoch
                            .hlf_mask
                            .context("stream missing face HLF mask descriptor")?;
                        let hlf_reader = inputs
                            .hlf_mask
                            .as_deref_mut()
                            .context("stream missing face HLF mask reader")?;
                        let plane = if op.module == "unification" {
                            u32::from(self.native.unification_guard_planes() == 2)
                        } else {
                            // region.w of the frequency uniform selects the mask plane.
                            super::hlf::word(&op.uniform, 28)?
                        };
                        let w = super::hlf::hlf_mask_window(fields_bytes, hlf_desc.extent, plane)?;
                        (
                            input::gather(hlf_reader, w, 4)?,
                            [w.extent.width, w.extent.height],
                            wgpu::TextureFormat::Rgba8Unorm,
                            w.origin,
                            [hlf_desc.extent.width, hlf_desc.extent.height],
                        )
                    }
                    TextureRef::Image(id) => {
                        let window = match (op.module, *binding) {
                            ("frequency", _) => self.hlf_window(op, *binding, *id, core)?,
                            ("skin_texture", 1 | 2) => self.skin_window(op.entry, &op.uniform, core, true)?,
                            _ => window,
                        };
                        if self.native.images[*id].name == "global dominant" {
                            (
                                state
                                    .dominant
                                    .as_ref()
                                    .context("missing global dominant")?
                                    .value()
                                    .bytes()
                                    .to_vec(),
                                [2, 1],
                                wgpu::TextureFormat::Rgba32Float,
                                [0, 0],
                                [2, 1],
                            )
                        } else {
                            let bytes =
                                if let Some(kind) = reference_kind(self.native.references(), *id) {
                                    let mut b = vec![0; window.extent.pixels() as usize * 4];
                                    state
                                        .checkpoint
                                        .as_mut()
                                        .context("missing ORIGINAL reference candidate")?
                                        .reference(kind)
                                        .context("missing ORIGINAL typed reference")?
                                        .read_window(window, &mut b)?;
                                    b
                                } else {
                                    state.images[*id]
                                        .as_mut()
                                        .context("unmaterialized byte DAG dependency")?
                                        .bytes(window)?
                                };
                            (
                                bytes,
                                [window.extent.width, window.extent.height],
                                self.native.images[*id].key.format,
                                window.origin,
                                [self.native.images[*id].key.width,self.native.images[*id].key.height],
                            )
                        }
                    }
                    TextureRef::Mask | TextureRef::Occupancy => {
                        anyhow::bail!("actual global sidecar was not gathered")
                    }
                    TextureRef::Write(_) | TextureRef::Output => unreachable!(),
                };
                address.input(*binding, origin, full);
                uploads.push(Upload {
                    binding: *binding,
                    extent,
                    format,
                    bytes,
                });
            }
            drop(check);
            inputs.verify(&self.epoch)?;
            let mut aux = Vec::new();
            let empty_semantic = [0u8; 4];
            if !op.data.is_empty() {aux.push((13,op.data.as_slice()));}
            if let Some(s) = &semantic {
                let binding = if op.module == "surface" { 14 } else { 8 };
                aux.push((binding, s.as_slice()));
            } else if op.module == "surface" && op.entry == "finish_byte" {
                aux.push((14, empty_semantic.as_slice()));
            }
            let formats: Vec<_> = outputs.iter().map(|(b, _, f)| (*b, *f)).collect();
            let results = gpu.render(
                ctx,
                pool,
                op.module,
                op.entry,
                op.uniform_binding,
                &op.uniform,
                &address,
                &uploads,
                &aux,
                &formats,
                &mut || {
                    ctx.check()?;
                    inputs.verify(&self.epoch)?;
                    guard(
                        &self.epoch,
                        StreamEvent::at(ordinal, op.entry, StreamPoint::GpuProgress, Some(core)),
                    )
                },
            )?;
            inputs.verify(&self.epoch)?;
            for ((spool, (_, id, _)), bytes) in spools.iter_mut().zip(&outputs).zip(results) {
                guard(
                    &self.epoch,
                    StreamEvent {
                        ordinal,
                        entry: op.entry,
                        point: StreamPoint::AfterGpu,
                        window: Some(core),
                        image: Some(*id),
                        bytes: Some(&bytes),
                    },
                )?;
                spool.write_next(core, &bytes)?;
            }
            state.stats.tiles += 1;
        }
        for ((_, id, _), mut spool) in outputs.into_iter().zip(spools) {
            spool.seal()?;
            guard(
                &self.epoch,
                StreamEvent::at(ordinal, op.entry, StreamPoint::AfterSeal, None),
            )?;
            state.images[id] = Some(spool);
        }
        Ok(())
    }
    fn release(&self, state: &mut State, ordinal: usize) {
        for (id, image) in self.native.images.iter().enumerate() {
            if image.last_dispatch <= ordinal {
                state.images[id] = None;
            }
        }
        let refs = self.native.references();
        if refs[4..]
            .iter()
            .all(|id| self.native.images[*id].last_dispatch <= ordinal)
        {
            state.checkpoint = None;
        }
        if self
            .native
            .images
            .iter()
            .filter(|i| i.name == "global dominant")
            .all(|i| i.last_dispatch <= ordinal)
        {
            state.dominant = None;
        }
    }
}
