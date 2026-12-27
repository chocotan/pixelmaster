//! Materialize 80036000 once on the full source before S1. Every mip and
//! export window is read from the same immutable result, including its alpha.
use crate::{
    export::{
        product_renderer::OriginalLinearReader, SliceSource, SourceDescriptor, SourceReader,
        SourceWindow,
    },
    passes::{remove_gingiva, s0_source_pyramid::SourcePyramid},
    staging_ring::{bytes_for_extent_for_format, StagingRing},
    texture_pool::{TextureKey, MAX_PREVIEW_RESOURCE_BYTES},
    Inner, WgpuRenderEngine,
};
use anyhow::{anyhow, ensure, Context, Result};
use pm_render_contract::geometry::GingivaPlan;
use std::sync::{Arc, Mutex};

struct Frame(SourceDescriptor, Vec<u8>);
impl SourceReader for Frame {
    fn descriptor(&self) -> SourceDescriptor {
        self.0
    }
    fn read_window(&mut self, window: SourceWindow, out: &mut [u8]) -> Result<()> {
        SliceSource::new(self.0, &self.1, self.0.extent.width as usize * 16)?
            .read_window(window, out)
    }
}

impl WgpuRenderEngine {
    pub fn set_gingiva_plan(&self, plan: Option<&GingivaPlan>) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner {
            source,
            before_gingiva,
            pool,
            ..
        } = &mut *inner;
        let next = if let Some(plan) = plan {
            plan.validate().map_err(anyhow::Error::msg)?;
            let original = before_gingiva
                .as_ref()
                .or(source.as_ref())
                .context("RemoveGingiva needs source")?;
            let [width, height] = plan.source_size;
            ensure!(
                [original.width, original.height] == plan.source_size,
                "RemoveGingiva source size mismatch"
            );
            let ctx = &self.context;
            ctx.check_cancellation()?;
            let limits = ctx.device.limits();
            let format = wgpu::TextureFormat::Rgba32Float;
            let padded = bytes_for_extent_for_format(width, height, format)?;
            ensure!(
                width.max(height) <= limits.max_texture_dimension_2d
                    && padded <= limits.max_buffer_size,
                "RemoveGingiva exceeds device limits"
            );
            let mut reader = OriginalLinearReader::new(original);
            let desc = reader.descriptor();
            let bytes =
                ctx.with_validation_and_oom_scope("RemoveGingiva 80036000", |device, _| {
                    let queue = &ctx.queue;
                    let _readback = pool.reserve_external(padded)?;
                    let _upload = pool.reserve_transfer(padded)?;
                    let window = SourceWindow {
                        origin: [0, 0],
                        extent: desc.extent,
                    };
                    let mut pixels = vec![0; window.byte_len(desc)?];
                    reader.read_window(window, &mut pixels)?;
                    let base = pool.acquire(device, TextureKey { width, height, format })?;
                    queue.write_texture(
                        base.texture.as_image_copy(),
                        &pixels,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(width * 16),
                            rows_per_image: None,
                        },
                        base.texture.size(),
                    );
                    drop(pixels);
                    let mut encoder = device.create_command_encoder(&Default::default());
                    let out = match remove_gingiva::encode(ctx, pool, &mut encoder, &base.texture, plan) {
                        Ok(out) => out,
                        Err(error) => {
                            queue.submit([]);
                            pool.discard(base);
                            return Err(error);
                        }
                    };
                    let bytes = StagingRing::default().read_texture(
                        device,
                        queue,
                        encoder,
                        &out.texture,
                        width,
                        height,
                    );
                    for texture in [out, base] {
                        if bytes.is_ok() && texture.bytes <= MAX_PREVIEW_RESOURCE_BYTES {
                            pool.recycle(texture);
                        } else {
                            pool.discard(texture);
                        }
                    }
                    bytes
                })?;
            ctx.check_cancellation()?;
            let frame = Box::new(Frame(desc, bytes)) as Box<dyn SourceReader + Send>;
            let next =
                SourcePyramid::from_f32_reader(Arc::new(Mutex::new(frame)), original.identity)?;
            if before_gingiva.is_none() {
                *before_gingiva = source.take();
                // Undo needs the original pixels, not a second set of resident GPU proxies.
                if let Some(original) = before_gingiva {
                    original.release_mips(pool);
                }
            }
            next
        } else if let Some(original) = before_gingiva.take() {
            original
        } else {
            return Ok(());
        };
        inner.replace_source(next);
        Ok(())
    }
}
