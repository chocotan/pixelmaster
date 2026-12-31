use super::upload::upload_rgba8_pool_tex;
use crate::passes::retouch_composite::{
    GpuRetouchOp, RetouchAtlasCacheMissError, RetouchDeltaAtlas, RetouchPatchDesc,
};
use crate::texture_pool::{ExternalReservation, PoolTexture, TexturePool};
use crate::WgpuRenderEngine;
use anyhow::{ensure, Result};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

pub(crate) const RETOUCH_ATLAS_CACHE_MAX_ENTRIES: usize = 96;

struct CachedRetouchAtlas {
    atlas: Arc<RetouchDeltaAtlas>,
    _reservation: ExternalReservation,
}

// Bound retained host mirrors and device inputs; larger frames keep the existing transient path.
const RETOUCH_RGBA8_INPUT_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;

pub(super) struct CachedRetouchRgba8 {
    extent: [u32; 2],
    fast_id: Option<u64>,
    pub(super) host: Vec<u8>,
    texture: wgpu::Texture,
    _reservation: ExternalReservation,
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct Rgba8InputTransfers {
    pub(super) uploads: u64,
    pub(super) uploaded_bytes: u64,
    pub(super) hits: u64,
    pub(super) reused_bytes: u64,
}

pub(crate) struct RetouchAtlasCache {
    entries: HashMap<u64, CachedRetouchAtlas>,
    order: VecDeque<u64>,
    max_entries: usize,
    pub(super) rgba8_inputs: [Option<CachedRetouchRgba8>; 2],
    pub(super) l2_rgba8_input: Option<CachedRetouchRgba8>,
    pub(super) rgba8_transfers: [Rgba8InputTransfers; 2],
    #[cfg(test)]
    pub(super) disable_rgba8_reuse: bool,
}

impl Default for RetouchAtlasCache {
    fn default() -> Self {
        Self::new(RETOUCH_ATLAS_CACHE_MAX_ENTRIES)
    }
}

impl RetouchAtlasCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(max_entries),
            order: VecDeque::with_capacity(max_entries),
            max_entries: max_entries.max(1),
            rgba8_inputs: [None, None],
            l2_rgba8_input: None,
            rgba8_transfers: [Rgba8InputTransfers::default(); 2],
            #[cfg(test)]
            disable_rgba8_reuse: false,
        }
    }

    pub(crate) fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    pub(crate) fn atlas_extent(&self, key: u64) -> Option<[u32; 2]> {
        self.entries.get(&key).map(|entry| entry.atlas.extent)
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.rgba8_inputs = [None, None];
        self.l2_rgba8_input = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rgba8_input(
        &mut self,
        slot: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
        extent: [u32; 2],
        rgba8: &[u8],
        transient: &mut Option<PoolTexture>,
    ) -> Result<wgpu::Texture> {
        cached_rgba8_slot(
            &mut self.rgba8_inputs[slot],
            Some(&mut self.rgba8_transfers[slot]),
            #[cfg(test)]
            self.disable_rgba8_reuse,
            None,
            device,
            queue,
            pool,
            extent,
            rgba8,
            transient,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rgba8_input_tagged(
        &mut self,
        slot: usize,
        fast_id: Option<u64>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
        extent: [u32; 2],
        rgba8: &[u8],
        transient: &mut Option<PoolTexture>,
    ) -> Result<wgpu::Texture> {
        cached_rgba8_slot(
            &mut self.rgba8_inputs[slot],
            Some(&mut self.rgba8_transfers[slot]),
            #[cfg(test)]
            self.disable_rgba8_reuse,
            fast_id,
            device,
            queue,
            pool,
            extent,
            rgba8,
            transient,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn l2_rgba8_input_tagged(
        &mut self,
        fast_id: Option<u64>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
        extent: [u32; 2],
        rgba8: &[u8],
        transient: &mut Option<PoolTexture>,
    ) -> Result<wgpu::Texture> {
        cached_rgba8_slot(
            &mut self.l2_rgba8_input,
            None,
            #[cfg(test)]
            self.disable_rgba8_reuse,
            fast_id,
            device,
            queue,
            pool,
            extent,
            rgba8,
            transient,
        )
    }

    pub(crate) fn get_and_touch(&mut self, key: u64) -> Option<Arc<RetouchDeltaAtlas>> {
        let atlas = self.entries.get(&key)?.atlas.clone();
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key);
        Some(atlas)
    }

    pub(crate) fn evict_for_key(&mut self, key: u64) {
        if self.entries.remove(&key).is_some() {
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
            return;
        }
        while self.entries.len() >= self.max_entries {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
    }

    pub(crate) fn insert(
        &mut self,
        key: u64,
        atlas: Arc<RetouchDeltaAtlas>,
        reservation: ExternalReservation,
    ) {
        self.evict_for_key(key);
        self.entries.insert(
            key,
            CachedRetouchAtlas {
                atlas,
                _reservation: reservation,
            },
        );
        self.order.push_back(key);
    }
}

pub(super) fn resolve_sequence_atlases(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    cache: &mut RetouchAtlasCache,
    ops: &[GpuRetouchOp<'_>],
) -> Result<Vec<(RetouchPatchDesc, Arc<RetouchDeltaAtlas>)>> {
    // Pre-validate every op before mutating cache or uploading textures.
    let mut provided_extents: HashMap<u64, [u32; 2]> = HashMap::new();
    let mut seen_keys = HashSet::with_capacity(ops.len());
    for op in ops {
        let [rl, rt, rr, rb] = op.desc.roi_rect;
        ensure!(rr > rl && rb > rt, "RetouchCompositePass empty ROI rect");
        if let Some(slices) = op.host_slices {
            ensure!(
                op.desc.patch_extent == slices.extent,
                "RetouchCompositePass patch/atlas extent mismatch (slices): key={} desc={:?} slices={:?}",
                op.atlas_key,
                op.desc.patch_extent,
                slices.extent
            );
            provided_extents.insert(op.atlas_key, slices.extent);
        } else {
            let ext = provided_extents
                .get(&op.atlas_key)
                .copied()
                .or_else(|| cache.atlas_extent(op.atlas_key))
                .ok_or(RetouchAtlasCacheMissError {
                    atlas_key: op.atlas_key,
                })?;
            ensure!(
                op.desc.patch_extent == ext,
                "RetouchCompositePass patch/atlas extent mismatch (cache): key={} desc={:?} cache={:?}",
                op.atlas_key,
                op.desc.patch_extent,
                ext
            );
        }
        seen_keys.insert(op.atlas_key);
    }
    let _ = seen_keys;

    let mut local_uploaded: HashMap<u64, Arc<RetouchDeltaAtlas>> = HashMap::new();
    let mut resolved = Vec::with_capacity(ops.len());
    for op in ops {
        let atlas = if let Some(slices) = op.host_slices {
            let built = Arc::new(RetouchDeltaAtlas::from_slices(device, queue, &slices)?);
            cache.evict_for_key(op.atlas_key);
            let reservation = pool.reserve_external(built.gpu_bytes())?;
            cache.insert(op.atlas_key, Arc::clone(&built), reservation);
            local_uploaded.insert(op.atlas_key, Arc::clone(&built));
            built
        } else if let Some(hit) = cache.get_and_touch(op.atlas_key) {
            hit
        } else if let Some(recent) = local_uploaded.get(&op.atlas_key) {
            Arc::clone(recent)
        } else {
            return Err(anyhow::Error::new(RetouchAtlasCacheMissError {
                atlas_key: op.atlas_key,
            }));
        };
        resolved.push((op.desc, atlas));
    }
    Ok(resolved)
}

impl WgpuRenderEngine {
    pub fn has_retouch_atlas(&self, atlas_key: u64) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retouch_atlases
            .contains(atlas_key)
    }

    pub fn has_retouch_atlases(&self, atlas_keys: &[u64]) -> Vec<bool> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        atlas_keys
            .iter()
            .map(|&k| inner.retouch_atlases.contains(k))
            .collect()
    }

    pub fn clear_retouch_atlases(&self) {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retouch_atlases
            .clear();
        self.sync_gpu_budget();
    }

    pub fn retouch_atlas_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retouch_atlases
            .len()
    }
}

#[allow(clippy::too_many_arguments)]
fn cached_rgba8_slot(
    slot: &mut Option<CachedRetouchRgba8>,
    mut stats: Option<&mut Rgba8InputTransfers>,
    #[cfg(test)] disable_reuse: bool,
    fast_id: Option<u64>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    extent: [u32; 2],
    rgba8: &[u8],
    transient: &mut Option<PoolTexture>,
) -> Result<wgpu::Texture> {
    let limit = device.limits().max_texture_dimension_2d;
    ensure!(
        extent[0] > 0 && extent[1] > 0 && extent[0] <= limit && extent[1] <= limit,
        "texture exceeds adapter dimension limit"
    );
    #[cfg(test)]
    if disable_reuse {
        *slot = None;
        *transient = Some(upload_rgba8_pool_tex(
            device, queue, pool, extent[0], extent[1], rgba8,
        )?);
        if let Some(stats) = stats.as_deref_mut() {
            stats.uploads += 1;
            stats.uploaded_bytes += rgba8.len() as u64;
        }
        return Ok(transient.as_ref().unwrap().texture.clone());
    }
    if let Some(hit) = slot.as_ref().filter(|cached| {
        cached.extent == extent
            && match fast_id {
                Some(id) => cached.fast_id == Some(id),
                None => cached.fast_id.is_none() && cached.host == rgba8,
            }
    }) {
        if let Some(stats) = stats.as_deref_mut() {
            stats.hits += 1;
            stats.reused_bytes += rgba8.len() as u64;
        }
        return Ok(hit.texture.clone());
    }
    let mut cached = slot.take().filter(|input| input.extent == extent);
    if cached.is_none() && rgba8.len() <= RETOUCH_RGBA8_INPUT_CACHE_MAX_BYTES {
        if let Ok(reservation) = pool.reserve_external(rgba8.len() as u64) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Retouch retained RGBA8 input"),
                size: wgpu::Extent3d {
                    width: extent[0],
                    height: extent[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            cached = Some(CachedRetouchRgba8 {
                extent,
                fast_id: None,
                host: if fast_id.is_some() {
                    Vec::new()
                } else {
                    Vec::with_capacity(rgba8.len())
                },
                texture,
                _reservation: reservation,
            });
        }
    }
    let texture = if let Some(mut input) = cached {
        queue.write_texture(
            input.texture.as_image_copy(),
            rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(extent[0] * 4),
                rows_per_image: Some(extent[1]),
            },
            input.texture.size(),
        );
        input.fast_id = fast_id;
        input.host.clear();
        if fast_id.is_none() {
            input.host.extend_from_slice(rgba8);
        }
        let texture = input.texture.clone();
        *slot = Some(input);
        texture
    } else {
        *transient = Some(upload_rgba8_pool_tex(
            device, queue, pool, extent[0], extent[1], rgba8,
        )?);
        transient.as_ref().unwrap().texture.clone()
    };
    if let Some(stats) = stats.as_deref_mut() {
        stats.uploads += 1;
        stats.uploaded_bytes += rgba8.len() as u64;
    }
    Ok(texture)
}
