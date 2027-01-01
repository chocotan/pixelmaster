use super::atlas_cache::{resolve_sequence_atlases, RetouchAtlasCache};
use super::pixel_trace::{PixelTrace, Stage as TraceStage};
use super::upload::{
    crop_rgba8_tight, reserve_rgba8_staging, upload_rgba8_pool_tex, upload_scalar_pool_tex,
    validate_keep_texture_for_sequence, validate_rgba8_sequence_inputs, RetouchSequenceRuntime,
    SequenceOutputMode,
};
use crate::passes::retouch_composite::{
    GpuRetouchKeepTexture, GpuRetouchOp, RetouchBlendMode, RetouchColorSpace, RetouchCompositeOp, RetouchDeltaAtlas,
    RetouchKeepTextureInputs, RetouchKeepTextureStage, RetouchPatchDesc, TransferL3Inputs,
};
use crate::texture_pool::{PoolTexture, TextureKey, TexturePool};
use crate::{Inner, WgpuRenderEngine};
use anyhow::{anyhow, ensure, Result};
use std::sync::Arc;

#[derive(Clone, Copy)]
enum L2Slot { L1Work, Ping, Pong }

#[derive(Default)]
struct SequencePoolScratch {
    base_u8: Option<PoolTexture>,
    base_input: Option<wgpu::Texture>,
    l1_work: Option<PoolTexture>,
    ping: Option<PoolTexture>,
    pong: Option<PoolTexture>,
    kt_mask_tex: Option<PoolTexture>,
    kt_snap: Option<PoolTexture>,
    secondary_snap: Option<PoolTexture>,
    l3_u8: Option<PoolTexture>,
    l3_work: Option<PoolTexture>,
    l3_out: Option<PoolTexture>,
    out_u8: Option<PoolTexture>,
    display_u8: Option<PoolTexture>,
    resize_scratch: Option<PoolTexture>,
}

fn tex(slot: &Option<PoolTexture>) -> &wgpu::Texture {
    &slot.as_ref().unwrap().texture
}

impl SequencePoolScratch {
    fn l2_texture(&self, slot: L2Slot) -> &wgpu::Texture {
        match slot {
            L2Slot::L1Work => tex(&self.l1_work),
            L2Slot::Ping => tex(&self.ping),
            L2Slot::Pong => tex(&self.pong),
        }
    }

    fn recycle_all(self, pool: &mut TexturePool) {
        drop(self.base_input);
        for slot in [
            self.resize_scratch, self.display_u8, self.out_u8, self.l3_out, self.l3_work,
            self.l3_u8, self.kt_snap, self.secondary_snap, self.kt_mask_tex, self.pong, self.ping, self.l1_work,
            self.base_u8,
        ] {
            if let Some(t) = slot {
                pool.recycle(t);
            }
        }
    }
}

fn acquire_tex(
    pool: &mut TexturePool, device: &wgpu::Device, width: u32, height: u32,
    format: wgpu::TextureFormat,
) -> Result<PoolTexture> {
    pool.acquire(device, TextureKey { width, height, format })
}

struct SequenceEncoder<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    pool: &'a mut TexturePool,
    retouch_atlases: &'a mut RetouchAtlasCache,
    runtime: &'a RetouchSequenceRuntime,
    encoder: &'a mut wgpu::CommandEncoder,
    scratch: &'a mut SequencePoolScratch,
}

impl SequenceEncoder<'_> {
    fn encode_empty_ops(
        &mut self, base_extent: [u32; 2], base_rgba8: &[u8], [out_w, out_h]: [u32; 2],
        output_mode: &SequenceOutputMode<'_>,
    ) -> Result<()> {
        let out = match output_mode {
            SequenceOutputMode::L3 { l3_rgba8, .. } => {
                upload_rgba8_pool_tex(self.device, self.queue, self.pool, out_w, out_h, l3_rgba8)?
            }
            SequenceOutputMode::Crop { rect } => {
                let base_in = self.retouch_atlases.rgba8_input(
                    0, self.device, self.queue, self.pool, base_extent, base_rgba8,
                    &mut self.scratch.base_u8,
                )?;
                self.scratch.base_input = Some(base_in);
                let cropped = acquire_tex(self.pool, self.device, out_w, out_h, wgpu::TextureFormat::Rgba8Unorm)?;
                self.encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        origin: wgpu::Origin3d { x: rect[0], y: rect[1], z: 0 },
                        ..self.scratch.base_input.as_ref().unwrap().as_image_copy()
                    },
                    cropped.texture.as_image_copy(), cropped.texture.size(),
                );
                cropped
            }
        };
        self.scratch.out_u8 = Some(out);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_tail(
        &mut self, [base_w, base_h]: [u32; 2], work_fmt: wgpu::TextureFormat,
        composite_ops: &[RetouchCompositeOp<'_>], op_offset: usize, ping_slot: L2Slot,
        color_space: RetouchColorSpace, active_kt: Option<&GpuRetouchKeepTexture<'_>>,
    ) -> Result<L2Slot> {
        self.scratch.pong = Some(acquire_tex(self.pool, self.device, base_w, base_h, work_fmt)?);
        // A protected sequence without a texture adjustment can use the
        // same pooled scratch slot for its intermediate entry image.
        let snapshots = |secondary| composite_ops[op_offset..].iter().any(|op| {
            op.desc.mode == RetouchBlendMode::MakeupSnapshot && op.desc.secondary_protection() == secondary
        });
        if (active_kt.is_none() && snapshots(false)) || active_kt.is_some_and(|k| !k.is_soften()) {
            self.scratch.kt_snap =
                Some(acquire_tex(self.pool, self.device, base_w, base_h, work_fmt)?);
        }
        if snapshots(true) {
            self.scratch.secondary_snap =
                Some(acquire_tex(self.pool, self.device, base_w, base_h, work_fmt)?);
        }
        let stage_kt = active_kt.map(|k| RetouchKeepTextureStage {
            after_op_index: k.after_op_index - op_offset, ng_degree: k.ng_degree,
            keep_texture: k.keep_texture, face_mask: self.scratch.kt_mask_tex.as_ref().map(|t| &t.texture),
        });
        let in_ping = self.runtime.composite.encode_sequence_inner(
            self.device, self.encoder, Some(&self.runtime.keep_texture),
            self.scratch.l2_texture(ping_slot), tex(&self.scratch.pong),
            self.scratch.kt_snap.as_ref().map(|t| &t.texture),
            self.scratch.secondary_snap.as_ref().map(|t| &t.texture),
            &composite_ops[op_offset..], color_space, stage_kt.as_ref(),
        )?;
        Ok(if in_ping { ping_slot } else { L2Slot::Pong })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_retouch_chain(
        &mut self, base_extent: [u32; 2], base_rgba8: &[u8], work_fmt: wgpu::TextureFormat,
        color_space: RetouchColorSpace, resolved: &[(RetouchPatchDesc, Arc<RetouchDeltaAtlas>)],
        active_kt: Option<&GpuRetouchKeepTexture<'_>>, preserve_l1: bool,
    ) -> Result<L2Slot> {
        let [base_w, base_h] = base_extent;
        let base_in = self.retouch_atlases.rgba8_input(
            0, self.device, self.queue, self.pool, base_extent, base_rgba8,
            &mut self.scratch.base_u8,
        )?;
        self.scratch.base_input = Some(base_in);
        self.scratch.l1_work = Some(acquire_tex(self.pool, self.device, base_w, base_h, work_fmt)?);
        if let Some(mask_f32) = active_kt.and_then(|k| k.face_mask_f32) {
            self.scratch.kt_mask_tex =
                Some(upload_scalar_pool_tex(self.device, self.queue, self.pool, base_w, base_h, mask_f32)?);
        }
        self.runtime.rgba8.encode_u8_to_work(
            self.device, self.encoder, self.scratch.base_input.as_ref().unwrap(),
            tex(&self.scratch.l1_work), color_space,
        )?;
        let composite_ops: Vec<RetouchCompositeOp<'_>> = resolved.iter()
            .map(|(desc, atlas)| RetouchCompositeOp { desc: *desc, atlas: atlas.as_ref() }).collect();
        if !preserve_l1 {
            return self.encode_tail(
                base_extent, work_fmt, &composite_ops, 0, L2Slot::L1Work, color_space, active_kt,
            );
        }
        // Keep `l1_work` unmodified as L1 base for `TransferL3Pass` or pre-NG restore.
        self.scratch.ping = Some(acquire_tex(self.pool, self.device, base_w, base_h, work_fmt)?);
        self.runtime.composite.encode_patch(
            self.device, self.encoder, tex(&self.scratch.l1_work), tex(&self.scratch.ping),
            &composite_ops[0].desc, composite_ops[0].atlas, color_space,
        )?;
        if let Some(kt) = active_kt.filter(|k| k.after_op_index == 0) {
            self.scratch.pong = Some(acquire_tex(self.pool, self.device, base_w, base_h, work_fmt)?);
            let face_mask = self.scratch.kt_mask_tex.as_ref().map(|t| &t.texture)
                .or(composite_ops[0].atlas.mask.as_ref());
            let mask_roi_rect = self.scratch.kt_mask_tex.is_none().then_some(composite_ops[0].desc.roi_rect);
            self.runtime.keep_texture.encode(
                self.device, self.encoder,
                &RetouchKeepTextureInputs {
                    post_ng: tex(&self.scratch.ping),
                    pre_ng: (!kt.is_soften()).then(|| tex(&self.scratch.l1_work)),
                    face_mask, mask_roi_rect, ng_degree: kt.ng_degree,
                    keep_texture: kt.keep_texture, color_space,
                },
                tex(&self.scratch.pong),
            )?;
            if composite_ops.len() == 1 { return Ok(L2Slot::Pong); }
            let in_pong = self.runtime.composite.encode_sequence(
                self.device, self.encoder, tex(&self.scratch.pong), tex(&self.scratch.ping),
                &composite_ops[1..], color_space,
            )?;
            Ok(if in_pong { L2Slot::Pong } else { L2Slot::Ping })
        } else if composite_ops.len() == 1 {
            Ok(L2Slot::Ping)
        } else {
            self.encode_tail(base_extent, work_fmt, &composite_ops, 1, L2Slot::Ping, color_space, active_kt)
        }
    }

    fn encode_l3_or_crop_tail(
        &mut self, [out_w, out_h]: [u32; 2], work_fmt: wgpu::TextureFormat,
        color_space: RetouchColorSpace, output_mode: SequenceOutputMode<'_>, l2_slot: L2Slot,
        pixel_trace: &mut Option<PixelTrace>,
    ) -> Result<()> {
        self.scratch.out_u8 = Some(acquire_tex(
            self.pool, self.device, out_w, out_h, wgpu::TextureFormat::Rgba8Unorm,
        )?);
        match output_mode {
            SequenceOutputMode::L3 { l3_rgba8, l3_extent, l2_offset, clean_neighborhood } => {
                let [l3_w, l3_h] = l3_extent;
                let l3_input = self.retouch_atlases.rgba8_input(
                    1, self.device, self.queue, self.pool, l3_extent, l3_rgba8,
                    &mut self.scratch.l3_u8,
                )?;
                if pixel_trace.is_none() && work_fmt == wgpu::TextureFormat::Rgba32Float {
                    let inputs = TransferL3Inputs {
                        l1_base: tex(&self.scratch.l1_work),
                        l2_retouched: self.scratch.l2_texture(l2_slot),
                        l3_live: &l3_input, l2_offset, clean_neighborhood, color_space,
                    };
                    self.runtime.transfer_l3.encode_u8(
                        self.device, self.encoder, &inputs, tex(&self.scratch.out_u8),
                    )?;
                } else {
                    self.scratch.l3_work = Some(acquire_tex(self.pool, self.device, l3_w, l3_h, work_fmt)?);
                    self.scratch.l3_out = Some(acquire_tex(self.pool, self.device, l3_w, l3_h, work_fmt)?);
                    self.runtime.rgba8.encode_u8_to_work(
                        self.device, self.encoder, &l3_input, tex(&self.scratch.l3_work), color_space,
                    )?;
                    let inputs = TransferL3Inputs {
                        l1_base: tex(&self.scratch.l1_work),
                        l2_retouched: self.scratch.l2_texture(l2_slot),
                        l3_live: tex(&self.scratch.l3_work),
                        l2_offset, clean_neighborhood, color_space,
                    };
                    self.runtime.transfer_l3.encode(self.device, self.encoder, &inputs, tex(&self.scratch.l3_out))?;
                    if let Some(trace) = pixel_trace.as_mut() {
                        trace.copy(self.encoder, tex(&self.scratch.l3_out), TraceStage::Work, [0, 0])?;
                    }
                    self.runtime.rgba8.encode_work_to_u8(
                        self.device, self.encoder, tex(&self.scratch.l3_out),
                        tex(&self.scratch.out_u8), [0, 0], color_space,
                    )?;
                }
            }
            SequenceOutputMode::Crop { rect } => {
                let l2_tex = self.scratch.l2_texture(l2_slot);
                if let Some(trace) = pixel_trace.as_mut() {
                    trace.copy(self.encoder, l2_tex, TraceStage::Work, [rect[0], rect[1]])?;
                }
                self.runtime.rgba8.encode_work_to_u8(
                    self.device, self.encoder, l2_tex, tex(&self.scratch.out_u8),
                    [rect[0], rect[1]], color_space,
                )?;
            }
        }
        Ok(())
    }

    fn encode_display_resize(
        &mut self, [out_w, out_h]: [u32; 2], [display_w, display_h]: [u32; 2], resizing: bool,
        pixel_trace: &mut Option<PixelTrace>,
    ) -> Result<()> {
        if let Some(trace) = pixel_trace.as_mut() {
            trace.copy(self.encoder, tex(&self.scratch.out_u8), TraceStage::Quantized, [0, 0])?;
        }
        if resizing {
            self.scratch.display_u8 = Some(acquire_tex(
                self.pool, self.device, display_w, display_h, wgpu::TextureFormat::Rgba8Unorm,
            )?);
            if display_w < out_w || display_h < out_h {
                self.scratch.resize_scratch = Some(acquire_tex(
                    self.pool, self.device, display_w, out_h, wgpu::TextureFormat::Rgba32Float,
                )?);
            }
            self.runtime.resize.encode(
                self.device, self.encoder, tex(&self.scratch.out_u8), tex(&self.scratch.display_u8),
                self.scratch.resize_scratch.as_ref().map(|t| &t.texture),
            )?;
        }
        if let Some(trace) = pixel_trace.as_mut() {
            // The vertical pass only reads scratch, so these are the horizontal pass's exact bits.
            if let Some(rs) = self.scratch.resize_scratch.as_ref() {
                trace.copy(self.encoder, &rs.texture, TraceStage::Horizontal, [0, 0])?;
            }
            let read_tex = if resizing { tex(&self.scratch.display_u8) } else { tex(&self.scratch.out_u8) };
            trace.copy(self.encoder, read_tex, TraceStage::Display, [0, 0])?;
        }
        Ok(())
    }
}

impl WgpuRenderEngine {
    /// Resize only after the existing final RGBA8 quantization; stage one readback at display extent.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_retouch_sequence_rgba8_for_display(
        &self, base_extent: [u32; 2], base_rgba8: &[u8], ops: &[GpuRetouchOp<'_>],
        color_space: RetouchColorSpace, l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4], keep_texture: Option<&GpuRetouchKeepTexture<'_>>,
        display_extent: Option<[u32; 2]>,
    ) -> Result<Vec<u8>> {
        let ([out_w, out_h], output_mode) =
            validate_rgba8_sequence_inputs(base_extent, base_rgba8, l3_live, crop_rect_when_no_l3)?;
        let [display_w, display_h] = display_extent.unwrap_or([out_w, out_h]);
        ensure!(display_w > 0 && display_h > 0, "retouch display extent must be nonempty");
        let resizing = [display_w, display_h] != [out_w, out_h];
        self.context.check()?;

        let active_kt = keep_texture.filter(|kt| kt.is_active());
        if ops.is_empty() {
            ensure!(
                active_kt.is_none(),
                "composite_retouch_sequence_rgba8_with_keep_texture: active keep_texture requires at least one op"
            );
            if !resizing {
                return Ok(match output_mode {
                    SequenceOutputMode::L3 { l3_rgba8, .. } => l3_rgba8.to_vec(),
                    SequenceOutputMode::Crop { rect } => crop_rgba8_tight(base_rgba8, base_extent[0], rect),
                });
            }
        }
        let limit = self.context.device.limits().max_texture_dimension_2d;
        ensure!(display_w <= limit && display_h <= limit, "retouch display extent exceeds device limit");
        validate_keep_texture_for_sequence(base_extent, ops, active_kt)?;

        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { pool, staging, retouch_atlases, retouch_runtime, .. } = &mut *inner;
        let resolved = resolve_sequence_atlases(
            &self.context.device, &self.context.queue, pool, retouch_atlases, ops,
        )?;
        let runtime = RetouchSequenceRuntime::ensure_initialized(retouch_runtime, &self.context, pool)?;
        reserve_rgba8_staging(pool, staging, display_w, display_h)?;

        let work_fmt = wgpu::TextureFormat::Rgba32Float;
        let mut scratch = SequencePoolScratch::default();
        let mut pixel_trace = PixelTrace::new(
            &self.context.device, base_extent, [out_w, out_h], [display_w, display_h],
        )?;
        let readback_res = (|| -> Result<Vec<u8>> {
            let (device, queue) = (&self.context.device, &self.context.queue);
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut seq = SequenceEncoder {
                    device, queue, pool, retouch_atlases, runtime,
                    encoder: &mut encoder, scratch: &mut scratch,
                };
                if ops.is_empty() {
                    seq.encode_empty_ops(base_extent, base_rgba8, [out_w, out_h], &output_mode)?;
                } else {
                    let preserve_l1 = matches!(output_mode, SequenceOutputMode::L3 { .. })
                        || active_kt.is_some_and(|k| k.after_op_index == 0 && !k.is_soften());
                    let l2_slot = seq.encode_retouch_chain(
                        base_extent, base_rgba8, work_fmt, color_space, &resolved, active_kt,
                        preserve_l1,
                    )?;
                    seq.encode_l3_or_crop_tail(
                        [out_w, out_h], work_fmt, color_space, output_mode, l2_slot, &mut pixel_trace,
                    )?;
                }
                seq.encode_display_resize([out_w, out_h], [display_w, display_h], resizing, &mut pixel_trace)?;
            }
            let read_tex = if resizing { tex(&scratch.display_u8) } else { tex(&scratch.out_u8) };
            staging.read_rgba(device, queue, encoder, read_tex, display_w, display_h)
        })();

        scratch.recycle_all(pool);
        let staging_bytes = staging.allocated_bytes();
        pool.reserve_staging(staging_bytes)?;
        drop(inner);
        self.sync_gpu_budget();
        self.context.maybe_save_pipeline_cache();
        let bytes = readback_res?;
        self.context.check()?;
        if let Some(trace) = pixel_trace { trace.finish(&self.context.device)?; }
        Ok(bytes)
    }

    /// Run `TransferL3Pass::encode_u8` (+ 16-tap ring neighborhood transfer & optional display resize)
    /// directly on GPU for already-composed `(L1, L2)` RGBA8 buffers, caching `(L1, L2)` textures in VRAM
    /// via `pair_ids` so pure L3 grading updates upload only `l3_rgba8`.
    #[allow(clippy::too_many_arguments)]
    pub fn transfer_l3_rgba8_for_display(
        &self,
        pair_ids: Option<(u64, u64)>,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        l2_rgba8: &[u8],
        l3_rgba8: &[u8],
        l3_extent: [u32; 2],
        l2_offset: [u32; 2],
        clean_neighborhood: bool,
        display_extent: Option<[u32; 2]>,
    ) -> Result<Vec<u8>> {
        let ([out_w, out_h], _) = validate_rgba8_sequence_inputs(
            base_extent,
            base_rgba8,
            Some((l3_rgba8, l3_extent, l2_offset, clean_neighborhood)),
            [0, 0, base_extent[0], base_extent[1]],
        )?;
        ensure!(
            l2_rgba8.len() == base_rgba8.len(),
            "transfer_l3_rgba8_for_display: l2_rgba8 length {} != base_rgba8 {}",
            l2_rgba8.len(),
            base_rgba8.len()
        );
        let [display_w, display_h] = display_extent.unwrap_or([out_w, out_h]);
        ensure!(
            display_w > 0 && display_h > 0,
            "retouch display extent must be nonempty"
        );
        let limit = self.context.device.limits().max_texture_dimension_2d;
        ensure!(
            display_w <= limit && display_h <= limit,
            "retouch display extent exceeds device limit"
        );
        self.context.check()?;

        let resizing = [display_w, display_h] != [out_w, out_h];
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { pool, staging, retouch_atlases, retouch_runtime, .. } = &mut *inner;
        let runtime = RetouchSequenceRuntime::ensure_initialized(retouch_runtime, &self.context, pool)?;
        reserve_rgba8_staging(pool, staging, display_w, display_h)?;

        let mut scratch = SequencePoolScratch::default();
        let readback_res = (|| -> Result<Vec<u8>> {
            let (device, queue) = (&self.context.device, &self.context.queue);
            let l1_tex = retouch_atlases.rgba8_input_tagged(
                0,
                pair_ids.map(|p| p.0),
                device,
                queue,
                pool,
                base_extent,
                base_rgba8,
                &mut scratch.base_u8,
            )?;
            let l2_tex = retouch_atlases.l2_rgba8_input_tagged(
                pair_ids.map(|p| p.1),
                device,
                queue,
                pool,
                base_extent,
                l2_rgba8,
                &mut scratch.kt_snap,
            )?;
            let l3_tex = retouch_atlases.rgba8_input_tagged(
                1,
                None,
                device,
                queue,
                pool,
                l3_extent,
                l3_rgba8,
                &mut scratch.l3_u8,
            )?;
            scratch.out_u8 = Some(acquire_tex(
                pool,
                device,
                out_w,
                out_h,
                wgpu::TextureFormat::Rgba8Unorm,
            )?);
            let mut encoder = device.create_command_encoder(&Default::default());
            runtime.transfer_l3.encode_u8(
                device,
                &mut encoder,
                &TransferL3Inputs {
                    l1_base: &l1_tex,
                    l2_retouched: &l2_tex,
                    l3_live: &l3_tex,
                    l2_offset,
                    clean_neighborhood,
                    color_space: RetouchColorSpace::CanonicalSrgb,
                },
                tex(&scratch.out_u8),
            )?;
            if resizing {
                scratch.display_u8 = Some(acquire_tex(
                    pool,
                    device,
                    display_w,
                    display_h,
                    wgpu::TextureFormat::Rgba8Unorm,
                )?);
                if display_w < out_w || display_h < out_h {
                    scratch.resize_scratch = Some(acquire_tex(
                        pool,
                        device,
                        display_w,
                        out_h,
                        wgpu::TextureFormat::Rgba32Float,
                    )?);
                }
                runtime.resize.encode(
                    device,
                    &mut encoder,
                    tex(&scratch.out_u8),
                    tex(&scratch.display_u8),
                    scratch.resize_scratch.as_ref().map(|t| &t.texture),
                )?;
            }
            let read_tex = if resizing {
                tex(&scratch.display_u8)
            } else {
                tex(&scratch.out_u8)
            };
            staging.read_rgba(device, queue, encoder, read_tex, display_w, display_h)
        })();

        scratch.recycle_all(pool);
        let staging_bytes = staging.allocated_bytes();
        pool.reserve_staging(staging_bytes)?;
        drop(inner);
        self.sync_gpu_budget();
        self.context.maybe_save_pipeline_cache();
        let bytes = readback_res?;
        self.context.check()?;
        Ok(bytes)
    }

    /// Zero-readback direct-to-GPU grading path with active L2 beauty: renders live L3 into a
    /// pooled GPU texture, applies 16-tap `TransferL3Pass::encode_u8` against cached `(L1, L2)`,
    /// and projects only the correction onto a source-sized display render when shrinking.
    #[allow(clippy::too_many_arguments)]
    pub fn render_adjusted_with_l3_transfer_to_texture(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        pair_ids: Option<(u64, u64)>,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        l2_rgba8: &[u8],
        clean_neighborhood: bool,
        target: &wgpu::Texture,
    ) -> Result<()> {
        let [base_w, base_h] = base_extent;
        ensure!(
            base_w > 0 && base_h > 0,
            "render_adjusted_with_l3_transfer_to_texture: empty base extent"
        );
        let expected_len = usize::try_from(base_w)?
            .checked_mul(usize::try_from(base_h)?)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| anyhow!("render_adjusted_with_l3_transfer_to_texture: extent overflow"))?;
        ensure!(
            base_rgba8.len() == expected_len && l2_rgba8.len() == expected_len,
            "render_adjusted_with_l3_transfer_to_texture: L1/L2 buffer length mismatch"
        );
        let [display_w, display_h] = [target.width(), target.height()];
        ensure!(
            display_w > 0 && display_h > 0,
            "render_adjusted_with_l3_transfer_to_texture: empty target extent"
        );
        ensure!(
            target.format() == wgpu::TextureFormat::Rgba8Unorm
                && target.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "render_adjusted_with_l3_transfer_to_texture: target must be STORAGE_BINDING Rgba8Unorm"
        );
        self.context.check()?;

        let mut scratch = SequencePoolScratch::default();
        let resizing = [display_w, display_h] != base_extent;
        let shrinking = resizing && display_w <= base_w && display_h <= base_h;
        let render_pass = |slot: &mut Option<PoolTexture>, p: &crate::uniforms::RenderParams| {
            let [w, h] = p.geometry.canvas_size;
            {
                let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
                *slot = Some(acquire_tex(
                    &mut inner.pool, &self.context.device, w, h, wgpu::TextureFormat::Rgba8Unorm,
                )?);
            }
            self.render_adjusted_to_portrait_target(
                p, curves, records, local_color, portrait, None, tex(slot),
            )
        };
        ensure!(params.geometry.canvas_size == base_extent, "L3 base canvas mismatch");
        let rendered = render_pass(&mut scratch.l3_u8, params).and_then(|()| {
            if !shrinking {
                return Ok(());
            }
            // The window and the canonical pass cover the same source bounds,
            // but the source pyramid and filter footprint depend on output size.
            let mut display = params.clone();
            display.geometry.canvas_size = [display_w, display_h];
            display.color.canvas = [display_w as f32, display_h as f32, 0.0, 0.0];
            render_pass(&mut scratch.display_u8, &display)
        });
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { pool, retouch_atlases, retouch_runtime, .. } = &mut *inner;
        let res = (|| -> Result<()> {
            rendered?;
            let runtime = RetouchSequenceRuntime::ensure_initialized(retouch_runtime, &self.context, pool)?;
            let (device, queue) = (&self.context.device, &self.context.queue);
            let l1_tex = retouch_atlases.rgba8_input_tagged(
                0,
                pair_ids.map(|p| p.0),
                device,
                queue,
                pool,
                base_extent,
                base_rgba8,
                &mut scratch.base_u8,
            )?;
            let l2_tex = retouch_atlases.l2_rgba8_input_tagged(
                pair_ids.map(|p| p.1),
                device,
                queue,
                pool,
                base_extent,
                l2_rgba8,
                &mut scratch.kt_snap,
            )?;
            let mut encoder = device.create_command_encoder(&Default::default());
            if !resizing {
                runtime.transfer_l3.encode_u8(
                    device,
                    &mut encoder,
                    &TransferL3Inputs {
                        l1_base: &l1_tex,
                        l2_retouched: &l2_tex,
                        l3_live: &scratch.l3_u8.as_ref().unwrap().texture,
                        l2_offset: [0, 0],
                        clean_neighborhood,
                        color_space: RetouchColorSpace::CanonicalSrgb,
                    },
                    target,
                )?;
            } else {
                scratch.out_u8 = Some(acquire_tex(
                    pool,
                    device,
                    base_w,
                    base_h,
                    wgpu::TextureFormat::Rgba8Unorm,
                )?);
                if !shrinking && (display_w < base_w || display_h < base_h) {
                    scratch.resize_scratch = Some(acquire_tex(
                        pool,
                        device,
                        display_w,
                        base_h,
                        wgpu::TextureFormat::Rgba32Float,
                    )?);
                }
                runtime.transfer_l3.encode_u8(
                    device,
                    &mut encoder,
                    &TransferL3Inputs {
                        l1_base: &l1_tex,
                        l2_retouched: &l2_tex,
                        l3_live: &scratch.l3_u8.as_ref().unwrap().texture,
                        l2_offset: [0, 0],
                        clean_neighborhood,
                        color_space: RetouchColorSpace::CanonicalSrgb,
                    },
                    tex(&scratch.out_u8),
                )?;
                if shrinking {
                    runtime.resize.encode_residual(
                        device, &mut encoder, tex(&scratch.out_u8), tex(&scratch.l3_u8),
                        tex(&scratch.display_u8), target,
                    )?;
                } else {
                    runtime.resize.encode(
                        device, &mut encoder, tex(&scratch.out_u8), target,
                        scratch.resize_scratch.as_ref().map(|t| &t.texture),
                    )?;
                }
            }
            queue.submit(Some(encoder.finish()));
            Ok(())
        })();
        scratch.recycle_all(pool);
        drop(inner);
        self.sync_gpu_budget();
        self.context.maybe_save_pipeline_cache();
        res?;
        self.context.check()?;
        Ok(())
    }
}
