use super::{
    gpu::{ConsumerGpu, TextureUpload, Uniform},
    input::gather,
    spool::PlaneSpool,
    *,
};
use crate::{
    export::{
        moisture_pyramid::{NativeYuv, PyramidCandidate, PyramidLevel},
        SourceWindow,
    },
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
use std::{path::Path, sync::Arc};
impl ConsumerPlan {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_reserved<'ctx>(
        &self,
        ctx: &'ctx GpuContext,
        pool: &mut TexturePool,
        mut pyramid: PyramidCandidate,
        inputs: &mut ConsumerInputs<'_>,
        directory: &Path,
        reservation: Arc<Reservation>,
        guard: &mut impl FnMut(&ConsumerEpoch, ConsumerEvent) -> Result<()>,
    ) -> Result<ConsumerCandidate<'ctx>> {
        self.epoch.pyramid.require(pyramid.epoch())?;
        inputs.verify(&self.epoch)?;
        ctx.check()?;
        check_pyramid(&mut pyramid, self)?;
        let memory = &reservation.memory;
        ensure!(
            cfg!(any(unix, target_os = "windows")) && cfg!(target_endian = "little") && directory.is_dir(),
            "consumer requires an existing private directory on a little-endian supported platform"
        );
        ensure!(
            pool.allocated_bytes()
                .checked_add(memory.buffer_bytes)
                .and_then(|n| n.checked_add(memory.texture_bytes))
                .is_some_and(|n| n <= crate::texture_pool::DEFAULT_TEXTURE_BUDGET),
            "consumer plus caller residents exceed 384MiB"
        );
        // RAII charge on the caller's SAME pool; no reservation-class overwrite.
        let gpu_lease = pool.reserve_external(memory.buffer_bytes)?;
        let gpu = ConsumerGpu::new(ctx)?;
        let mut candidate = ConsumerCandidate {
            epoch: self.epoch.clone(),
            device: &ctx.device,
            pyramid,
            planes: (0..self.images.len()).map(|_| None).collect(),
            output: None,
            stats: ConsumerStats {
                host_reserved_bytes: memory.host_bytes,
                spool_reserved_bytes: memory.spool_bytes,
                ..Default::default()
            },
            reservation: reservation.clone(),
        };
        for stage in self.stages() {
            let event = |point, window| ConsumerEvent {
                ordinal: stage.ordinal,
                entry: stage.entry,
                point,
                window,
            };
            inputs.verify(&self.epoch)?;
            ctx.check()?;
            guard(&self.epoch, event(ConsumerPoint::BeforeStage, None))?;
            let descriptor = if let Some(id) = stage.output {
                let image = &self.images[id];
                PlaneDescriptor {
                    image: id,
                    extent: stage.extent,
                    kind: if image.words == 2 {
                        PlaneKind::PackedYuv
                    } else {
                        PlaneKind::Codes
                    },
                }
            } else {
                PlaneDescriptor {
                    image: self.images.len(),
                    extent: stage.extent,
                    kind: PlaneKind::WorkingRgba8,
                }
            };
            let mut output = PlaneSpool::create(
                &directory.join(format!(
                    "moisture-{:02}-{}.words",
                    stage.ordinal, stage.entry
                )),
                descriptor,
                self.edge,
                reservation.clone(),
            )?;
            for core in self.windows(stage.extent) {
                guard(&self.epoch, event(ConsumerPoint::BeforeGather, Some(core)))?;
                inputs.verify(&self.epoch)?;
                let mut windows = [None; 6];
                let mut uploads: [Option<Vec<u8>>; 6] = std::array::from_fn(|_| None);
                let mut dimensions = [[1; 2]; 4];
                for binding in stage.bindings() {
                    let id = stage.inputs[*binding].unwrap();
                    let image = &self.images[id];
                    if *binding < 4 {
                        dimensions[*binding] = [image.width, image.height];
                    }
                    let footprint = self.footprint(stage, *binding, core)?;
                    let mut bytes =
                        vec![0; usize::try_from(footprint.pixels() * u64::from(image.words) * 4)?];
                    let primary_bytes =
                        footprint.primary.extent.pixels() as usize * image.words as usize * 4;
                    read_plane(
                        &mut candidate,
                        id,
                        footprint.primary,
                        &mut bytes[..primary_bytes],
                    )?;
                    if let Some(w) = footprint.guide {
                        read_plane(&mut candidate, id, w, &mut bytes[primary_bytes..])?;
                    }
                    windows[*binding] = Some(footprint);
                    uploads[*binding] = Some(bytes);
                }
                let uniform = Uniform::new(&self.epoch, stage, core, dimensions, &windows);
                let mut check = || {
                    ctx.check()?;
                    inputs.verify(&self.epoch)?;
                    guard(&self.epoch, event(ConsumerPoint::GpuProgress, Some(core)))
                };
                check()?;
                let bytes = if stage.entry == "finish" {
                    drop(check);
                    self.finish(
                        &gpu, ctx, pool, stage, core, &uniform, &uploads, inputs, guard,
                    )?
                } else {
                    gpu.render(
                        ctx,
                        pool,
                        stage.entry,
                        &uniform,
                        &uploads,
                        &[],
                        self.images[stage.output.unwrap()].words,
                        &mut check,
                    )?
                };
                guard(&self.epoch, event(ConsumerPoint::AfterGpu, Some(core)))?;
                inputs.verify(&self.epoch)?;
                output.write_next(core, &bytes)?;
                candidate.stats.tiles += 1;
            }
            output.seal()?;
            guard(&self.epoch, event(ConsumerPoint::AfterSeal, None))?;
            candidate
                .stats
                .stage_pixels
                .push((stage.ordinal, stage.entry, stage.extent.pixels()));
            if let Some(id) = stage.output {
                candidate.planes[id] = Some(output);
            } else {
                candidate.output = Some(output);
            }
        }
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        ctx.check()?;
        candidate.check()?;
        inputs.verify(&self.epoch)?;
        candidate.stats.pool_peak_bytes = pool.peak_allocated_bytes();
        drop(gpu);
        drop(gpu_lease);
        Ok(candidate)
    }
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        gpu: &ConsumerGpu,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        stage: &ConsumerStage,
        core: SourceWindow,
        u: &Uniform,
        uploads: &[Option<Vec<u8>>; 6],
        inputs: &mut ConsumerInputs<'_>,
        guard: &mut impl FnMut(&ConsumerEpoch, ConsumerEvent) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let fields = gather(
            inputs
                .fields
                .as_deref_mut()
                .ok_or_else(|| anyhow::anyhow!("real SourceFields missing"))?,
            self.epoch.fields.unwrap(),
            core,
            16,
        )?;
        ensure!(
            fields
                .chunks_exact(4)
                .all(|p| f32::from_ne_bytes(p.try_into().unwrap()).is_finite()),
            "nonfinite SourceFields"
        );
        let ft = TextureUpload {
            binding: 10,
            extent: core.extent,
            format: wgpu::TextureFormat::Rgba32Float,
            bytes: &fields,
        };
        let mut check = || {
            ctx.check()?;
            inputs.verify(&self.epoch)?;
            guard(
                &self.epoch,
                ConsumerEvent {
                    ordinal: stage.ordinal,
                    entry: "mask_gather",
                    point: ConsumerPoint::GpuProgress,
                    window: Some(core),
                },
            )
        };
        let coordinates = gpu.render(
            ctx,
            pool,
            "mask_gather",
            u,
            &std::array::from_fn(|_| None),
            &[ft],
            4,
            &mut check,
        )?;
        drop(check);
        let mut mask = mask_texels(inputs.mask, self.epoch.mask, &coordinates, self.edge)?;
        // The compositor keeps the original body/neck value in A before
        // applying its separate body guard. Standalone inputs have no guard.
        if !self.ordered_s3 {
            for tap in mask.chunks_exact_mut(4) {
                tap[3] = tap[2];
            }
        }
        let working = gather(
            inputs.working,
            self.epoch.pyramid.working_descriptor(),
            core,
            4,
        )?;
        ensure!(
            working.chunks_exact(4).all(|p| p[3] == 0 || (self.ordered_s3 && p[3] == 255)),
            "invalid PRE-MOISTURE byte write marker"
        );
        let textures = [
            TextureUpload {
                binding: 8,
                extent: core.extent,
                format: wgpu::TextureFormat::Rgba8Uint,
                bytes: &working,
            },
            TextureUpload {
                binding: 9,
                extent: RenderExtent {
                    width: core.extent.width * 4,
                    height: core.extent.height,
                },
                format: wgpu::TextureFormat::Rgba8Unorm,
                bytes: &mask,
            },
            TextureUpload {
                binding: 10,
                extent: core.extent,
                format: wgpu::TextureFormat::Rgba32Float,
                bytes: &fields,
            },
        ];
        let mut check = || {
            ctx.check()?;
            inputs.verify(&self.epoch)?;
            guard(
                &self.epoch,
                ConsumerEvent {
                    ordinal: stage.ordinal,
                    entry: stage.entry,
                    point: ConsumerPoint::GpuProgress,
                    window: Some(core),
                },
            )
        };
        let mut result = gpu.render(ctx, pool, "finish", u, uploads, &textures, 1, &mut check)?;
        // The shader marks a real RGB edit and preserves earlier S3 writes.
        // Check that invariant before removing the marker at a standalone boundary.
        ensure!(result.len() == working.len(), "moisture finish readback length");
        for (src, dst) in working.chunks_exact(4).zip(result.chunks_exact_mut(4)) {
            let marker = if src[..3] != dst[..3] { 255 } else { src[3] };
            ensure!(dst[3] == marker, "moisture finish write marker mismatch");
            if !self.ordered_s3 {
                dst[3] = 0;
            }
        }
        Ok(result)
    }
}
fn read_plane(
    c: &mut ConsumerCandidate<'_>,
    id: usize,
    w: SourceWindow,
    d: &mut [u8],
) -> Result<()> {
    if id < 5 {
        let mut reader = c.pyramid.level(PyramidLevel::ALL[id])?;
        let mut packed = vec![NativeYuv::default(); w.extent.pixels() as usize];
        reader.read_window(w, &mut packed)?;
        d.copy_from_slice(bytemuck::cast_slice(&packed));
        Ok(())
    } else {
        c.planes[id]
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("unmaterialized native dependency"))?
            .read(w, d)
    }
}
fn check_pyramid(c: &mut PyramidCandidate, p: &ConsumerPlan) -> Result<()> {
    for level in PyramidLevel::ALL {
        let reader = c.level(level)?;
        let d = reader.descriptor();
        let image = &p.images[level as usize];
        ensure!(
            d.epoch == p.epoch.pyramid
                && d.extent
                    == RenderExtent {
                        width: image.width,
                        height: image.height
                    },
            "pyramid descriptor mismatch"
        );
    }
    Ok(())
}
/// CPU performs IO gathering only. Coordinates come from the unchanged GPU
/// projection arithmetic. Sort/coalesce adjacent source texels to bound IO RAM.
fn mask_texels(
    reader: &mut dyn VerifiedReader,
    descriptor: crate::export::SourceDescriptor,
    coords: &[u8],
    edge: u32,
) -> Result<Vec<u8>> {
    ensure!(coords.len() % 16 == 0, "mask coordinate output length");
    let e = descriptor.extent;
    let mut requests = Vec::with_capacity(coords.len() / 4);
    for (pixel, p) in coords.chunks_exact(16).enumerate() {
        let q: Vec<_> = p
            .chunks_exact(4)
            .map(|v| u32::from_ne_bytes(v.try_into().unwrap()))
            .collect();
        ensure!(
            q[0] <= q[2] && q[1] <= q[3] && q[2] < e.width && q[3] < e.height,
            "GPU mask coordinate outside source"
        );
        for (tap, [x, y]) in [[q[0], q[1]], [q[2], q[1]], [q[0], q[3]], [q[2], q[3]]]
            .into_iter()
            .enumerate()
        {
            requests.push((
                u64::from(y) * u64::from(e.width) + u64::from(x),
                pixel * 16 + tap * 4,
            ));
        }
    }
    requests.sort_unstable_by_key(|r| r.0);
    let mut samples = vec![0; coords.len()];
    let mut first = 0;
    while first < requests.len() {
        let start = requests[first].0;
        let row = start / u64::from(e.width);
        let mut last = first + 1;
        let mut end = start;
        while last < requests.len()
            && requests[last].0 <= end + 1
            && requests[last].0 / u64::from(e.width) == row
            && requests[last].0 - start < u64::from(edge) * 4
        {
            end = requests[last].0;
            last += 1;
        }
        let w = SourceWindow {
            origin: [(start % u64::from(e.width)) as u32, row as u32],
            extent: RenderExtent {
                width: (end - start + 1) as u32,
                height: 1,
            },
        };
        let bytes = gather(reader, descriptor, w, 4)?;
        for (index, offset) in &requests[first..last] {
            let source = (*index - start) as usize * 4;
            samples[*offset..*offset + 4].copy_from_slice(&bytes[source..source + 4]);
        }
        first = last;
    }
    Ok(samples)
}
