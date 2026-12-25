use super::upload::{decode_readback_rgba, upload_working_rgba};
use crate::core_pipeline::CorePipeline;
use crate::graph::node::NodeRoi;
use crate::passes::retouch_composite::{
    RetouchAtlasHostSlices, RetouchColorSpace, RetouchCompositeOp, RetouchCompositePass,
    RetouchDeltaAtlas, RetouchKeepTexturePass, RetouchKeepTextureStage, RetouchPipelineStage,
    TransferL3Inputs, TransferL3Pass,
};
use crate::render::ensure_core_pipeline_initialized;
use crate::texture_pool::TextureKey;
use crate::{GpuFrame, Inner, WgpuRenderEngine};
use anyhow::{anyhow, ensure, Result};

impl WgpuRenderEngine {
    pub fn create_retouch_delta_atlas(
        &self,
        slices: &RetouchAtlasHostSlices<'_>,
    ) -> Result<RetouchDeltaAtlas> {
        self.context.check()?;
        RetouchDeltaAtlas::from_slices(&self.context.device, &self.context.queue, slices)
    }

    pub fn composite_retouch_patches_f32(
        &self,
        width: u32,
        height: u32,
        input_rgba: &[f32],
        color_space: RetouchColorSpace,
        ops: &[RetouchCompositeOp<'_>],
        use_f32_working: bool,
    ) -> Result<Vec<f32>> {
        self.composite_retouch_patches_f32_with_keep_texture(
            width,
            height,
            input_rgba,
            color_space,
            ops,
            None,
            use_f32_working,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn composite_retouch_patches_f32_with_keep_texture(
        &self,
        width: u32,
        height: u32,
        input_rgba: &[f32],
        color_space: RetouchColorSpace,
        ops: &[RetouchCompositeOp<'_>],
        keep_texture: Option<&RetouchKeepTextureStage<'_>>,
        use_f32_working: bool,
    ) -> Result<Vec<f32>> {
        ensure!(width > 0 && height > 0, "empty retouch frame");
        let active_kt = keep_texture.filter(|kt| kt.is_active());
        if let Some(kt) = active_kt {
            ensure!(
                kt.after_op_index < ops.len(),
                "composite_retouch_patches_f32_with_keep_texture: after_op_index {} out of bounds (ops.len() = {})",
                kt.after_op_index,
                ops.len()
            );
        }
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let format = if use_f32_working {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let cache = self.context.pipeline_cache();
        let pass = self
            .context
            .with_validation_scope("RetouchComposite", |device, _| {
                RetouchCompositePass::with_format_cached(device, format, cache)
            })?;
        let keep_pass = if active_kt.is_some() {
            Some(
                self.context
                    .with_validation_scope("RetouchKeepTexture", |device, _| {
                        RetouchKeepTexturePass::with_format_cached(device, format, cache)
                    })?,
            )
        } else {
            None
        };
        let Inner { pool, staging, .. } = &mut *inner;
        let projected = staging.projected_bytes_for_format(width, height, format)?;
        pool.reserve_staging(projected)?;
        let ping = upload_working_rgba(
            &self.context.device,
            &self.context.queue,
            pool,
            width,
            height,
            input_rgba,
            use_f32_working,
        )?;
        let key = TextureKey {
            width,
            height,
            format,
        };
        let pong = if ops.is_empty() {
            None
        } else {
            Some(pool.acquire(&self.context.device, key)?)
        };
        let pre_snap = if active_kt.is_some_and(|kt| !kt.is_soften()) {
            Some(pool.acquire(&self.context.device, key)?)
        } else {
            None
        };
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        let out_in_ping = if let Some(pong_tex) = pong.as_ref() {
            if let Some(kp) = keep_pass.as_ref() {
                pass.encode_sequence_with_keep_texture(
                    &self.context.device,
                    &mut encoder,
                    kp,
                    &ping.texture,
                    &pong_tex.texture,
                    pre_snap.as_ref().map(|t| &t.texture),
                    ops,
                    color_space,
                    active_kt,
                )?
            } else {
                pass.encode_sequence(
                    &self.context.device,
                    &mut encoder,
                    &ping.texture,
                    &pong_tex.texture,
                    ops,
                    color_space,
                )?
            }
        } else {
            true
        };
        let final_tex = if out_in_ping {
            &ping.texture
        } else {
            &pong.as_ref().unwrap().texture
        };
        let readback = staging.read_texture(
            &self.context.device,
            &self.context.queue,
            encoder,
            final_tex,
            width,
            height,
        );
        pool.recycle(ping);
        if let Some(p) = pong {
            pool.recycle(p);
        }
        if let Some(s) = pre_snap {
            pool.recycle(s);
        }
        pool.reserve_staging(staging.allocated_bytes())?;
        let bytes = readback?;
        self.context.check()?;
        Ok(decode_readback_rgba(&bytes, use_f32_working))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn transfer_l3_f32(
        &self,
        base_extent: [u32; 2],
        l1_rgba: &[f32],
        l2_rgba: &[f32],
        live_extent: [u32; 2],
        l2_offset: [u32; 2],
        l3_rgba: &[f32],
        clean_neighborhood: bool,
        color_space: RetouchColorSpace,
        use_f32_working: bool,
    ) -> Result<Vec<f32>> {
        self.context.check()?;
        let format = if use_f32_working {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };
        let cache = self.context.pipeline_cache();
        let pass = self
            .context
            .with_validation_scope("TransferL3", |device, _| {
                TransferL3Pass::with_format_cached(device, format, cache)
            })?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { pool, staging, .. } = &mut *inner;
        let projected =
            staging.projected_bytes_for_format(live_extent[0], live_extent[1], format)?;
        pool.reserve_staging(projected)?;
        let device = &self.context.device;
        let queue = &self.context.queue;
        let l1_tex = upload_working_rgba(
            device, queue, pool, base_extent[0], base_extent[1], l1_rgba, use_f32_working,
        )?;
        let l2_tex = upload_working_rgba(
            device, queue, pool, base_extent[0], base_extent[1], l2_rgba, use_f32_working,
        )?;
        let l3_tex = upload_working_rgba(
            device, queue, pool, live_extent[0], live_extent[1], l3_rgba, use_f32_working,
        )?;
        let out_tex = pool.acquire(
            device,
            TextureKey {
                width: live_extent[0],
                height: live_extent[1],
                format,
            },
        )?;
        let mut encoder = device.create_command_encoder(&Default::default());
        pass.encode(
            device,
            &mut encoder,
            &TransferL3Inputs {
                l1_base: &l1_tex.texture,
                l2_retouched: &l2_tex.texture,
                l3_live: &l3_tex.texture,
                l2_offset,
                clean_neighborhood,
                color_space,
            },
            &out_tex.texture,
        )?;
        let readback = staging.read_texture(
            device, queue, encoder, &out_tex.texture, live_extent[0], live_extent[1],
        );
        pool.recycle(l1_tex);
        pool.recycle(l2_tex);
        pool.recycle(l3_tex);
        pool.recycle(out_tex);
        pool.reserve_staging(staging.allocated_bytes())?;
        let bytes = readback?;
        self.context.check()?;
        Ok(decode_readback_rgba(&bytes, use_f32_working))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_adjusted_roi_rgba_with_retouch(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        region: Option<[u32; 4]>,
        retouch: Option<&RetouchPipelineStage<'_>>,
    ) -> Result<GpuFrame> {
        self.render_adjusted_roi_rgba_with_retouch_and_keep_texture(
            params, curves, records, local_color, portrait, region, retouch, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_adjusted_roi_rgba_with_retouch_and_keep_texture(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        region: Option<[u32; 4]>,
        retouch: Option<&RetouchPipelineStage<'_>>,
        keep_texture: Option<&RetouchKeepTextureStage<'_>>,
    ) -> Result<GpuFrame> {
        local_color.validate()?;
        portrait.validate()?;
        crate::uniforms::local::validate_records(records)?;
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        if inner.source.is_none() {
            anyhow::bail!("no source loaded");
        }
        let Inner {
            core,
            pool,
            graph,
            staging,
            source,
            sidecars,
            ..
        } = &mut *inner;
        ensure_core_pipeline_initialized(core, pool, &self.context)?;
        let roi = region
            .map(|[x, y, width, height]| NodeRoi {
                origin_x: x,
                origin_y: y,
                width,
                height,
                canvas_width: params.geometry.canvas_size[0],
                canvas_height: params.geometry.canvas_size[1],
                mip: 0,
            })
            .unwrap_or_else(|| CorePipeline::roi(params));
        let frame_res = core
            .as_mut()
            .unwrap()
            .render_with_local_retouch_roi_and_keep_texture(
                &self.context,
                pool,
                graph,
                staging,
                source.as_ref().unwrap(),
                params,
                curves,
                sidecars,
                records,
                local_color,
                portrait,
                roi,
                retouch,
                keep_texture,
            );
        drop(inner);
        self.sync_gpu_budget();
        self.context.maybe_save_pipeline_cache();
        frame_res
    }
}
