use super::*;
use crate::graph::node::{fingerprint, NodeKey};
use crate::passes::s0_source_pyramid::write_f16;
impl WgpuRenderEngine {
    pub(super) fn preview_texture(
        &self,
        inner: &mut Inner,
        out_width: u32,
        out_height: u32,
    ) -> Result<(wgpu::Texture, u32, SourceEncoding)> {
        let source = inner
            .source
            .as_ref()
            .ok_or_else(|| anyhow!("no source loaded"))?;
        let (width, height, mip) = source.preview_level(out_width, out_height);
        let encoding = if mip == 0 {
            source.encoding
        } else {
            SourceEncoding::LinearSrgb
        };
        let key = NodeKey {
            node: NodeId::SourcePyramid,
            upstream: fingerprint(&source.content_identity()),
            parameters: fingerprint(&source.encoding),
            sidecars: 0,
            roi: NodeRoi {
                width,
                height,
                canvas_width: source.width,
                canvas_height: source.height,
                mip,
                ..Default::default()
            },
        };
        if let Some(texture) = inner.graph.cache.get(key) {
            return Ok((texture, mip, encoding));
        }
        let upload = source.preview_source_gpu(&self.context, &mut inner.pool, out_width, out_height)?;
        let input = inner.acquire(
            &self.context.device,
            TextureKey {
                width: upload.width,
                height: upload.height,
                format: upload.format,
            },
            &[],
        )?;
        write_f16(
            &self.context.queue,
            &input.texture,
            upload.width,
            upload.height,
            &upload.bytes,
            if upload.format == wgpu::TextureFormat::Rgba16Float {
                8
            } else {
                16
            },
        );
        self.context.queue.submit([]);
        let texture = input.texture.clone();
        inner.graph.cache.insert(key, input, &mut inner.pool);
        Ok((texture, upload.mip, upload.encoding))
    }
}
