//! Cached S1 person coverage: RGB derived from semantic owners, A from the
//! regional reconstruction policy of the currently published inverse warp.
mod regions;

use super::{masks::MaskSlot, SidecarStore};
use crate::{
    graph::node::fingerprint,
    passes::{s1_geometry::GeometryTexture, warp_build::WarpSlot},
    texture_pool::{PoolTexture, TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::semantics::Bank;
use std::sync::Arc;

#[derive(Clone)]
struct PersonHost {
    key: ((u64, u64), u64),
    region_revision: Option<u64>,
    size: [u32; 2],
    rgba: Arc<[u8]>,
}
impl PersonHost {
    fn derive(source: (u64, u64), revision: u64, mask: &MaskSlot) -> Result<Self> {
        mask.metadata.validate_bytes(&mask.host)?;
        let width = mask.metadata.width as usize;
        let height = mask.metadata.height as usize;
        let bank = Bank::new(&mask.host, width, height).ok_or_else(|| anyhow::anyhow!("invalid person mask"))?;
        let mut rgba: Vec<u8> = (0..width*height).flat_map(|i| [0,bank.background(i),0,255]).collect();
        for slot in 0..bank.slots() {
            let [l,t,r,b] = bank.rect(slot);
            for y in t..b { for x in l..r {
                let i = y*width+x;
                rgba[i*4] = rgba[i*4].max(bank.slot(i,slot)[0]);
            }}
        }
        mark_enclosed_gaps(&mut rgba, width, height);
        let rgba = rgba.into();
        Ok(Self {
            key: (source, revision),
            region_revision: None,
            size: [mask.metadata.width, mask.metadata.height],
            rgba,
        })
    }
    fn with_regions(mut self, warp: &WarpSlot) -> Self {
        let revision = warp.region_revision();
        if self.region_revision != revision {
            regions::project(Arc::make_mut(&mut self.rgba), self.size, warp.subject_regions());
            self.region_revision = revision;
        }
        self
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
        pool.confirm_allocations();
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
/// Keep enclosed objects such as a microphone or a card with the moving body.
/// B is reserved for gaps. The person and background channels used by the lens
/// pipeline keep their original soft coverage. Flood from the outside only.
fn mark_enclosed_gaps(pixels: &mut [u8], w: usize, h: usize) {
    use std::collections::VecDeque;
    if !pixels.chunks_exact(4).any(|p| p[0] >= 96) {
        // Pose estimates can exist on a photograph with no usable union.
        // Preserve the inverse field in that case, as with an absent mask.
        for p in pixels.chunks_exact_mut(4) {
            p[2] = 255;
        }
        return;
    }
    let mut queue = VecDeque::new();
    for (i, rgba) in pixels.chunks_exact_mut(4).enumerate() {
        if rgba[0] < 96 {
            let (x, y) = (i % w, i / w);
            if x == 0 || x + 1 == w || y == 0 || y + 1 == h {
                queue.push_back(i);
            } else {
                rgba[2] = 255;
            }
        }
    }
    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % w, i / w);
        for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let j = ny * w + nx;
                if pixels[4 * j + 2] != 0 {
                    pixels[4 * j + 2] = 0;
                    queue.push_back(j);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct PersonMask {
    host: Option<PersonHost>,
    gpu: Option<PoolTexture>,
}
impl PersonMask {
    pub(super) fn replacement_bytes(&self, ctx: &GpuContext, metadata: super::MaskMetadata) -> Result<u64> {
        if !metadata.is_semantic() || self.gpu.is_none() { return Ok(0); }
        ensure!(
            metadata.width <= ctx.device.limits().max_texture_dimension_2d
                && metadata.height <= ctx.device.limits().max_texture_dimension_2d,
            "texture exceeds adapter dimension limit"
        );
        Ok(u64::from(metadata.width) * u64::from(metadata.height) * 4)
    }
    pub(super) fn retained_host_bytes(&self)->u64 {self.host.as_ref().map_or(0,|h|h.rgba.len()as u64)}
    pub(super) fn current_host_bytes(&self, warp: &WarpSlot) -> u64 {
        // A stale plane is charged as retained storage but also needs room for
        // a complete new host candidate before it can be replaced.
        self.host.as_ref()
            .filter(|h| h.region_revision == warp.region_revision())
            .map_or(0, |h| h.rgba.len() as u64)
    }
    /// Existing resident views update transactionally; unused banks stay lazy.
    pub(super) fn candidate(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
        revision: u64,
        mask: &MaskSlot,
        warp: &WarpSlot,
    ) -> Result<Self> {
        if !mask.metadata.is_semantic() || self.host.is_none() {
            return Ok(Self::default());
        }
        let host = PersonHost::derive(source, revision, mask)?.with_regions(warp);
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
        warp: &WarpSlot,
    ) -> Result<Option<GeometryTexture<'_>>> {
        // 1/20/48-channel banks do not enable source_bridge.cpp's local_masks slot.
        if !mask.metadata.is_semantic() {
            return Ok(None);
        }
        let region_revision = warp.region_revision();
        let current = self.host.as_ref().filter(|host| host.key == (source, revision));
        if current.is_none_or(|host| host.region_revision != region_revision) {
            // A changed warp may reuse RGB without re-reading the semantic bank.
            // Keep the last valid host and texture until the candidate uploads.
            let host = match current {
                Some(host) => host.clone(),
                None => PersonHost::derive(source, revision, mask)?,
            }.with_regions(warp);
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
            revision: region_revision.map_or(revision, |r| fingerprint(&(revision, r))),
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
            .ensure(ctx, pool, source, self.ai_revision, &self.ai, &self.warp.slot)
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
