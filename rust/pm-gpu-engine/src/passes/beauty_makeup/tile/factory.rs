use super::super::{
    luts, validation, FacePose, MakeupBoundary, MakeupDomain, MakeupInputs, MakeupMasks,
    MakeupParams, MakeupResources,
};
use super::super::pipeline::{STAGE_AFTER_RED, STAGE_BEFORE_RED, STAGE_MAIN};
use super::{
    pipeline, MakeupTilePlan, MakeupTileProducerKey, MakeupTileReservation, MakeupTileWindow,
};
use crate::{
    lut_registry::LutRegistry,
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::eye_highlight::EyeHighlightBank;
use pm_render_contract::gpu_abi::MakeupSlotMask;
use pm_render_contract::semantics::{FaceMaskChannel, LocalToneSemantic, PERSON_SLOTS};
use wgpu::util::DeviceExt;

/// Ownership witness stamped by the producer at creation; retain the canonical
/// device reference rather than re-stamping a foreign wgpu raw handle.
#[derive(Clone, Copy)]
pub struct MakeupTileTexture<'a> {
    owner: &'a wgpu::Device,
    texture: &'a wgpu::Texture,
    pub window: MakeupTileWindow,
}
impl<'a> MakeupTileTexture<'a> {
    pub fn new(
        owner: &'a wgpu::Device,
        texture: &'a wgpu::Texture,
        window: MakeupTileWindow,
    ) -> Self {
        Self {
            owner,
            texture,
            window,
        }
    }
    pub fn texture(self) -> &'a wgpu::Texture {
        self.texture
    }
    fn validate(
        self,
        ctx: &GpuContext,
        window: MakeupTileWindow,
        format: wgpu::TextureFormat,
        write: bool,
    ) -> Result<()> {
        ensure!(
            std::ptr::eq(self.owner, &ctx.device),
            "S6 tile texture belongs to a different device"
        );
        ensure!(
            self.window == window,
            "S6 tile upload window omits/changes production taps"
        );
        validation::image(self.texture, window.extent, format, write)
    }
}
#[derive(Clone, Copy)]
pub struct MakeupTileInputs<'a> {
    pub full_source: [u32; 2],
    pub producer: MakeupTileProducerKey,
    /// Canonical device used by the selected-face/semantic buffer producer.
    pub mask_owner: &'a wgpu::Device,
    /// Full original-source masks; their extent is never a tile extent.
    pub masks: MakeupMasks<'a>,
    pub poses: Option<[FacePose; PERSON_SLOTS]>,
    /// Per-eye catchlight bank shared by every tile (source-normalized ROIs).
    pub eye_highlight: Option<&'a EyeHighlightBank>,
}
#[derive(Clone, Copy)]
pub struct MakeupTileImages<'a> {
    pub source: MakeupTileTexture<'a>,
    /// Actual S1 normalized full-source centers for W, including crop/flip/warp.
    pub source_fields: MakeupTileTexture<'a>,
    /// Private core-sized destination, never the old accepted image.
    pub output: MakeupTileTexture<'a>,
    /// Curves/contour are shared caller-owned assets; scratch has stage extents.
    pub resources: MakeupResources<'a>,
    /// Canonical device used to create every resource lease above.
    pub resource_owner: &'a wgpu::Device,
}
pub struct MakeupTileFactory<'ctx> {
    pub(super) context: &'ctx GpuContext,
    pub(super) boundary: MakeupBoundary,
    pub(super) pipelines: pipeline::Pipelines,
}
impl<'ctx> MakeupTileFactory<'ctx> {
    pub fn new(context: &'ctx GpuContext, boundary: MakeupBoundary) -> Result<Self> {
        context.check()?;
        Ok(Self {
            context,
            boundary,
            pipelines: pipeline::Pipelines::new(context, boundary)?,
        })
    }
    pub fn boundary(&self) -> MakeupBoundary {
        self.boundary
    }
    /// Preflight and acquire all leases through the same pool before this call.
    /// Keep the node's mutable registry borrow through encode -> submit -> drop.
    pub fn prepare<'a>(
        &'a self,
        pool: &mut TexturePool,
        registry: &'a mut LutRegistry,
        plan: &'a MakeupTilePlan,
        params: &MakeupParams,
        inputs: MakeupTileInputs<'a>,
        images: MakeupTileImages<'a>,
        reservation: &'a MakeupTileReservation,
    ) -> Result<MakeupTileNode<'a, 'ctx>> {
        self.prepare_with_slot_mask(
            pool,
            registry,
            plan,
            params,
            inputs,
            images,
            reservation,
            MakeupSlotMask::All.to_uniform_u32(),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_with_slot_mask<'a>(
        &'a self,
        pool: &mut TexturePool,
        registry: &'a mut LutRegistry,
        plan: &'a MakeupTilePlan,
        params: &MakeupParams,
        inputs: MakeupTileInputs<'a>,
        images: MakeupTileImages<'a>,
        reservation: &'a MakeupTileReservation,
        selected_slot_mask: u32,
    ) -> Result<MakeupTileNode<'a, 'ctx>> {
        let ctx = self.context;
        ctx.check()?;
        ensure!(
            std::ptr::eq(inputs.mask_owner, &ctx.device)
                && std::ptr::eq(images.resource_owner, &ctx.device),
            "S6 tile mask/assets belong to a different device"
        );
        ensure!(
            reservation.pool_address == pool as *const _ as usize,
            "S6 reservation belongs to another pool"
        );
        ensure!(
            pool.allocated_bytes() <= DEFAULT_TEXTURE_BUDGET,
            "S6 shared GPU cap exceeded"
        );
        ensure!(
            plan.boundary == self.boundary,
            "S6 explicit tile boundary differs from factory"
        );
        let actual = MakeupTilePlan::new(
            plan.domain,
            self.boundary,
            params,
            inputs.masks.has_coverage,
            inputs.producer,
        )?;
        plan.require(&actual)?;
        plan.require(&reservation.plan)?;
        ensure!(
            inputs.full_source == plan.domain.full_source && inputs.producer == plan.producer,
            "S6 stale full-source/producer epoch"
        );
        ensure!(
            inputs.masks.active_face == params.active_face,
            "S6 selected-face producer differs from controls"
        );
        let active = plan.dispatches > 0;
        let mut packed = params.pack();
        packed.flags[1] = u32::from(self.boundary.domain() == MakeupDomain::NativeDisplaySrgb);
        packed.flags[2] = MakeupSlotMask::from_uniform_u32(selected_slot_mask).to_uniform_u32();
        let bindings = if active {
            images
                .source
                .validate(ctx, plan.source_window, self.boundary.input_format(), false)?;
            images.source_fields.validate(
                ctx,
                plan.source_window,
                wgpu::TextureFormat::Rgba32Float,
                false,
            )?;
            images
                .output
                .validate(ctx, plan.output_window, self.boundary.output_format(), true)?;
            let ordinary = MakeupInputs {
                masks: Some(inputs.masks),
                geometry: Some(images.source_fields.texture),
                poses: inputs.poses,
                eye_highlight: inputs.eye_highlight,
                ..Default::default()
            };
            validation::inputs(&ctx.device, params, ordinary)?;
            images.resources.validate_window()?;
            let r = images.resources;
            for (texture, key) in [r.catchlight_raw, r.catchlight_horizontal]
                .into_iter()
                .zip(plan.scratch_keys())
            {
                validation::image(texture, [key.width, key.height], key.format, true)?;
            }
            let textures = [
                images.source.texture,
                images.source_fields.texture,
                images.output.texture,
                r.curves,
                r.contour,
                r.catchlight_raw,
                r.catchlight_horizontal,
            ];
            for (i, t) in textures.iter().enumerate() {
                ensure!(
                    !textures[..i].contains(t),
                    "S6 tile image/fields/scratch/assets alias"
                );
            }
            packed.face_mask = [
                inputs.masks.face.metadata.width,
                inputs.masks.face.metadata.height,
                FaceMaskChannel::COUNT as u32,
                1,
            ];
            if let Some(s) = inputs.masks.semantics {
                packed.semantic_mask = [
                    s.metadata.width,
                    s.metadata.height,
                    LocalToneSemantic::BANK_STRIDE as u32,
                    1,
                ];
            }
            for (i, pose) in inputs.poses.unwrap_or_default().iter().enumerate() {
                packed.pose[2 * i] = [
                    pose.source_to_template[0][0],
                    pose.source_to_template[0][1],
                    pose.source_to_template[0][2],
                    f32::from(pose.valid),
                ];
                packed.pose[2 * i + 1] = [
                    pose.source_to_template[1][0],
                    pose.source_to_template[1][1],
                    pose.source_to_template[1][2],
                    0.,
                ];
            }
            super::super::eyes::pack_highlight(&mut packed, inputs.eye_highlight);
            let bindings = luts::prepare(ctx, pool, registry, params)?;
            packed.lut_offsets = bindings.offsets;
            Some(bindings)
        } else {
            None
        };
        let uniforms = if active {
            ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let buffers = [
                bytemuck::bytes_of(&packed),
                bytemuck::cast_slice(&plan.words()),
            ]
            .map(|contents| {
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("S6 global tile controls/window"),
                        contents,
                        usage: wgpu::BufferUsages::UNIFORM,
                    })
            });
            let validation = pollster::block_on(ctx.device.pop_error_scope());
            let allocation = pollster::block_on(ctx.device.pop_error_scope());
            if let Some(error) = validation.or(allocation) {
                for buffer in &buffers {
                    buffer.destroy();
                }
                anyhow::bail!("S6 tile uniform allocation failed: {error}");
            }
            ctx.check()?;
            Some(buffers)
        } else {
            None
        };
        Ok(MakeupTileNode {
            factory: self,
            plan,
            inputs,
            images,
            bindings,
            uniforms,
            _reservation: reservation,
        })
    }
}
pub struct MakeupTileNode<'a, 'ctx> {
    pub(super) factory: &'a MakeupTileFactory<'ctx>,
    pub(super) plan: &'a MakeupTilePlan,
    pub(super) inputs: MakeupTileInputs<'a>,
    pub(super) images: MakeupTileImages<'a>,
    pub(super) bindings: Option<luts::Bindings<'a>>,
    pub(super) uniforms: Option<[wgpu::Buffer; 2]>,
    _reservation: &'a MakeupTileReservation,
}
impl<'a> MakeupTileNode<'a, '_> {
    pub fn is_identity(&self) -> bool {
        self.plan.dispatches == 0
    }
    fn check(&self, current: &MakeupTileProducerKey) -> Result<()> {
        self.factory.context.check()?;
        ensure!(
            *current == self.plan.producer,
            "S6 source/fields/semantic/selected-face/pose producer changed"
        );
        Ok(())
    }
    /// Records private candidate work only. Publication must follow queue success
    /// and the same source/cancellation guard (or use submit + candidate.accept).
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        current: &MakeupTileProducerKey,
        mut guard: impl FnMut(&MakeupTileProducerKey) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            std::ptr::eq(device, &self.factory.context.device),
            "S6 tile encoder belongs to another device"
        );
        self.check(current)?;
        guard(current)?;
        if !self.is_identity() {
            self.factory
                .pipelines
                .encode(encoder, self, self.images.output.texture, STAGE_MAIN)?;
        }
        self.check(current)?;
        guard(current)
    }
    pub fn encode_checkpoint(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        output: MakeupTileTexture<'_>,
        checkpoint: super::super::MakeupCheckpoint,
    ) -> Result<()> {
        ensure!(!self.is_identity(), "identity S6 has no checkpoints");
        output.validate(
            self.factory.context,
            self.plan.output_window,
            wgpu::TextureFormat::Rgba32Float,
            true,
        )?;
        let r = self.images.resources;
        ensure!(
            ![
                self.images.source.texture,
                self.images.source_fields.texture,
                r.curves,
                r.contour,
                r.catchlight_raw,
                r.catchlight_horizontal
            ]
            .contains(&output.texture),
            "S6 checkpoint aliases inputs/assets"
        );
        self.factory.pipelines.encode(
            encoder,
            self,
            output.texture,
            match checkpoint {
                super::super::MakeupCheckpoint::BeforeEyeRed => STAGE_BEFORE_RED,
                super::super::MakeupCheckpoint::AfterEyeRed => STAGE_AFTER_RED,
            },
        )
    }
    pub fn submit(
        &self,
        current: &MakeupTileProducerKey,
        mut guard: impl FnMut(&MakeupTileProducerKey) -> Result<()>,
    ) -> Result<MakeupTileCandidate<'a>> {
        ensure!(
            !self.is_identity(),
            "identity S6 aliases the upstream source; no materialized candidate"
        );
        let ctx = self.factory.context;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        self.encode(&ctx.device, &mut encoder, current, &mut guard)?;
        self.check(current)?;
        guard(current)?;
        ctx.queue.submit([encoder.finish()]);
        ctx.device.poll(wgpu::Maintain::Wait);
        self.check(current)?;
        guard(current)?;
        Ok(MakeupTileCandidate {
            context: ctx,
            plan: self.plan,
            output: self.images.output.texture,
        })
    }
}
pub struct MakeupTileCandidate<'a> {
    context: &'a GpuContext,
    plan: &'a MakeupTilePlan,
    output: &'a wgpu::Texture,
}
impl MakeupTileCandidate<'_> {
    pub fn output(&self) -> &wgpu::Texture {
        self.output
    }
    /// Caller holds its publication lock; failures never invoke the publisher.
    pub fn accept<R>(
        self,
        current: &MakeupTileProducerKey,
        guard: impl FnOnce(&MakeupTileProducerKey) -> Result<()>,
        publish_under_lock: impl FnOnce(&wgpu::Texture) -> Result<R>,
    ) -> Result<R> {
        self.context.check()?;
        ensure!(
            *current == self.plan.producer,
            "S6 candidate source epoch changed"
        );
        guard(current)?;
        self.context.check()?;
        publish_under_lock(self.output)
    }
}
