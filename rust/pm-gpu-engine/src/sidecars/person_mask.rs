//! Cached S1 person coverage: only native 68-channel AI banks participate.
use super::{masks::MaskSlot, SidecarStore};
use crate::{
    passes::s1_geometry::GeometryTexture,
    texture_pool::{PoolTexture, TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::semantics::{LocalToneSemantic, BANK_STRIDE, PERSON_SLOTS};
use std::sync::Arc;

#[derive(Clone)]
struct PersonHost {
    key: ((u64, u64), u64),
    size: [u32; 2],
    rgba: Arc<[u8]>,
}
impl PersonHost {
    fn derive(source: (u64, u64), revision: u64, mask: &MaskSlot) -> Result<Self> {
        ensure!(
            mask.metadata.channels == BANK_STRIDE as u32,
            "S1 person coverage requires native 68-channel bank"
        );
        ensure!(
            mask.metadata.byte_len()? == mask.host.len() as u64,
            "person mask bank length mismatch"
        );
        let rgba = mask
            .host
            .chunks_exact(BANK_STRIDE)
            .flat_map(|pixel| {
                let mut person = 0u8;
                for slot in 0..PERSON_SLOTS {
                    person = person.max(pixel[LocalToneSemantic::channel_index(
                        slot,
                        LocalToneSemantic::WholePerson,
                    )]);
                }
                [
                    person,
                    pixel[LocalToneSemantic::channel_index(0, LocalToneSemantic::Background)],
                    0,
                    255,
                ]
            })
            .collect();
        Ok(Self {
            key: (source, revision),
            size: [mask.metadata.width, mask.metadata.height],
            rgba,
        })
    }
    fn upload(&self, ctx: &GpuContext, pool: &mut TexturePool) -> Result<PoolTexture> {
        ctx.check()?;
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let candidate = pool.acquire(
            &ctx.device,
            TextureKey {
                width: self.size[0],
                height: self.size[1],
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
        );
        if let Ok(texture) = &candidate {
            ctx.queue.write_texture(
                texture.texture.as_image_copy(),
                &self.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.size[0] * 4),
                    rows_per_image: Some(self.size[1]),
                },
                texture.texture.size(),
            );
        }
        // Flush writes before a failed candidate or replaced texture can be destroyed.
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let memory = pollster::block_on(ctx.device.pop_error_scope());
        let candidate = candidate?;
        let accepted = (|| {
            ensure!(
                validation.is_none() && memory.is_none(),
                "person mask upload failed: {validation:?} {memory:?}"
            );
            ctx.check()
        })();
        if let Err(error) = accepted {
            pool.discard(candidate);
            return Err(error);
        }
        Ok(candidate)
    }
}
#[derive(Default)]
pub(super) struct PersonMask {
    host: Option<PersonHost>,
    gpu: Option<PoolTexture>,
}
impl PersonMask {
    pub(super) fn replacement_bytes(&self, ctx: &GpuContext, metadata: super::MaskMetadata) -> Result<u64> {
        if metadata.channels != BANK_STRIDE as u32 || self.gpu.is_none() { return Ok(0); }
        ensure!(
            metadata.width <= ctx.device.limits().max_texture_dimension_2d
                && metadata.height <= ctx.device.limits().max_texture_dimension_2d,
            "texture exceeds adapter dimension limit"
        );
        Ok(u64::from(metadata.width) * u64::from(metadata.height) * 4)
    }
    pub(super) fn retained_host_bytes(&self)->u64 {self.host.as_ref().map_or(0,|h|h.rgba.len()as u64)}
    /// Existing resident views update transactionally; unused banks stay lazy.
    pub(super) fn candidate(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
        revision: u64,
        mask: &MaskSlot,
    ) -> Result<Self> {
        if mask.metadata.channels != BANK_STRIDE as u32 || self.host.is_none() {
            return Ok(Self::default());
        }
        let host = PersonHost::derive(source, revision, mask)?;
        let gpu = if self.gpu.is_some() {
            Some(host.upload(ctx, pool)?)
        } else {
            None
        };
        Ok(Self {
            host: Some(host),
            gpu,
        })
    }
    pub(super) fn commit(&mut self, candidate: Self, pool: &mut TexturePool) {
        self.trim(pool);
        *self = candidate;
    }
    pub(super) fn trim(&mut self, pool: &mut TexturePool) {
        if let Some(texture) = self.gpu.take() {
            pool.discard(texture);
        }
    }
    fn ensure(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
        revision: u64,
        mask: &MaskSlot,
    ) -> Result<Option<GeometryTexture<'_>>> {
        // 1/20/48-channel banks do not enable source_bridge.cpp's local_masks slot.
        if mask.metadata.channels != BANK_STRIDE as u32 {
            return Ok(None);
        }
        if self
            .host
            .as_ref()
            .is_none_or(|host| host.key != (source, revision))
        {
            let host = PersonHost::derive(source, revision, mask)?;
            let gpu = host.upload(ctx, pool)?;
            self.commit(
                Self {
                    host: Some(host),
                    gpu: Some(gpu),
                },
                pool,
            );
        } else if self.gpu.is_none() {
            self.gpu = Some(self.host.as_ref().unwrap().upload(ctx, pool)?);
        }
        Ok(self.gpu.as_ref().map(|gpu| GeometryTexture {
            texture: &gpu.texture,
            revision,
        }))
    }
}
impl SidecarStore {
    pub fn person_mask(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
    ) -> Result<Option<GeometryTexture<'_>>> {
        ensure!(
            self.source == Some(source),
            "person mask belongs to another source revision"
        );
        self.person
            .ensure(ctx, pool, source, self.ai_revision, &self.ai)
    }
}
#[cfg(test)]
#[path = "../../tests/person_bokeh/lifecycle.rs"]
mod gpu_tests;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::aux::local_controls::MaskMetadata;
    #[test]
    fn union_and_hint_preserve_native_bytes_and_layout_rules() {
        let mut bytes = [0; 68 * 2];
        bytes[17] = 201;
        bytes[34] = 153;
        bytes[51] = 254;
        bytes[11] = 3;
        bytes[68] = 2;
        let mask = MaskSlot::candidate(
            MaskMetadata {
                width: 2,
                height: 1,
                channels: 68,
            },
            &bytes,
            false,
        )
        .unwrap();
        let host = PersonHost::derive((1, 2), 3, &mask).unwrap();
        assert_eq!(&*host.rgba, &[254, 3, 0, 255, 2, 0, 0, 255]);
        assert_eq!(host.key, ((1, 2), 3));
        assert!(PersonHost::derive((1, 2), 3, &MaskSlot::fallback()).is_err());
    }
}
