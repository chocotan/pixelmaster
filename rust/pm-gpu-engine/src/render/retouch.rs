//! Additive WgpuRenderEngine helpers for GPU retouch delta compositing & L3 color transfer.
use super::*;
use crate::passes::retouch_composite::resize::RetouchRgba8ResizePass;
use crate::passes::retouch_composite::{
    GpuRetouchKeepTexture, GpuRetouchOp, RetouchAtlasCacheMissError, RetouchAtlasHostSlices,
    RetouchColorSpace, RetouchCompositeOp, RetouchCompositePass, RetouchDeltaAtlas,
    RetouchKeepTextureInputs, RetouchKeepTexturePass, RetouchKeepTextureStage, RetouchPatchDesc,
    RetouchPipelineStage, RetouchRgba8Pass, TransferL3Inputs, TransferL3Pass,
};
use anyhow::ensure;
use half::f16;
use std::collections::{HashMap, HashSet, VecDeque};

mod pixel_trace;
use pixel_trace::{PixelTrace, Stage as TraceStage};

pub(crate) const RETOUCH_ATLAS_CACHE_MAX_ENTRIES: usize = 96;

struct CachedRetouchAtlas {
    atlas: Arc<RetouchDeltaAtlas>,
    _reservation: crate::texture_pool::ExternalReservation,
}

// Bound retained host mirrors and device inputs; larger frames keep the existing transient path.
const RETOUCH_RGBA8_INPUT_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;

struct CachedRetouchRgba8 {
    extent: [u32; 2],
    host: Vec<u8>,
    texture: wgpu::Texture,
    _reservation: crate::texture_pool::ExternalReservation,
}

#[derive(Default, Debug, Clone, Copy)]
struct Rgba8InputTransfers {
    uploads: u64,
    uploaded_bytes: u64,
    hits: u64,
    reused_bytes: u64,
}

pub(crate) struct RetouchAtlasCache {
    entries: HashMap<u64, CachedRetouchAtlas>,
    order: VecDeque<u64>,
    max_entries: usize,
    rgba8_inputs: [Option<CachedRetouchRgba8>; 2],
    rgba8_transfers: [Rgba8InputTransfers; 2],
    #[cfg(test)]
    disable_rgba8_reuse: bool,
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
    }

    fn rgba8_input(
        &mut self,
        slot: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
        extent: [u32; 2],
        rgba8: &[u8],
        transient: &mut Option<PoolTexture>,
    ) -> Result<wgpu::Texture> {
        let limit = device.limits().max_texture_dimension_2d;
        ensure!(extent[0] > 0 && extent[1] > 0 && extent[0] <= limit && extent[1] <= limit,
            "texture exceeds adapter dimension limit");
        let stats = &mut self.rgba8_transfers[slot];
        #[cfg(test)]
        if self.disable_rgba8_reuse {
            self.rgba8_inputs[slot] = None;
            *transient = Some(upload_rgba8_pool_tex(device, queue, pool, extent[0], extent[1], rgba8)?);
            stats.uploads += 1;
            stats.uploaded_bytes += rgba8.len() as u64;
            return Ok(transient.as_ref().unwrap().texture.clone());
        }
        // Exact bytes, not a pointer or lossy hash, identify this quantized representation.
        if let Some(hit) = self.rgba8_inputs[slot].as_ref()
            .filter(|cached| cached.extent == extent && cached.host == rgba8)
        {
            stats.hits += 1;
            stats.reused_bytes += rgba8.len() as u64;
            return Ok(hit.texture.clone());
        }
        // The backend lock and completed synchronous readback leave no outstanding consumer.
        let mut cached = self.rgba8_inputs[slot].take().filter(|input| input.extent == extent);
        if cached.is_none() && rgba8.len() <= RETOUCH_RGBA8_INPUT_CACHE_MAX_BYTES {
            if let Ok(reservation) = pool.reserve_external(rgba8.len() as u64) {
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Retouch retained RGBA8 input"),
                    size: wgpu::Extent3d { width: extent[0], height: extent[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                cached = Some(CachedRetouchRgba8 {
                    extent, host: Vec::with_capacity(rgba8.len()), texture, _reservation: reservation,
                });
            }
        }
        let texture = if let Some(mut input) = cached {
            queue.write_texture(input.texture.as_image_copy(), rgba8, wgpu::TexelCopyBufferLayout {
                offset: 0, bytes_per_row: Some(extent[0] * 4), rows_per_image: Some(extent[1]),
            }, input.texture.size());
            input.host.clear();
            input.host.extend_from_slice(rgba8);
            let texture = input.texture.clone();
            self.rgba8_inputs[slot] = Some(input);
            texture
        } else {
            *transient = Some(upload_rgba8_pool_tex(device, queue, pool, extent[0], extent[1], rgba8)?);
            transient.as_ref().unwrap().texture.clone()
        };
        stats.uploads += 1;
        stats.uploaded_bytes += rgba8.len() as u64;
        Ok(texture)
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
        reservation: crate::texture_pool::ExternalReservation,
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

pub(crate) struct RetouchSequenceRuntime {
    composite: RetouchCompositePass,
    keep_texture: RetouchKeepTexturePass,
    transfer_l3: TransferL3Pass,
    rgba8: RetouchRgba8Pass,
    resize: RetouchRgba8ResizePass,
}

impl RetouchSequenceRuntime {
    pub(crate) fn ensure_initialized<'a>(
        slot: &'a mut Option<Self>,
        ctx: &GpuContext,
        pool: &mut TexturePool,
    ) -> Result<&'a Self> {
        if slot.is_none() {
            let delta = RetouchCompositePass::IMMUTABLE_ASSET_BYTES
                + RetouchKeepTexturePass::IMMUTABLE_ASSET_BYTES;
            pool.reserve_pipeline_asset_delta(delta)?;
            let cache = ctx.pipeline_cache();
            let fmt = wgpu::TextureFormat::Rgba32Float;
            let built = ctx.with_validation_scope("RetouchSequenceRuntime", |device, _| {
                Ok(Self {
                    composite: RetouchCompositePass::with_format_cached(device, fmt, cache)?,
                    keep_texture: RetouchKeepTexturePass::with_format_cached(device, fmt, cache)?,
                    transfer_l3: TransferL3Pass::with_format_cached(device, fmt, cache)?,
                    rgba8: RetouchRgba8Pass::with_format_cached(device, fmt, cache)?,
                    resize: RetouchRgba8ResizePass::new(device, cache)?,
                })
            });
            match built {
                Ok(runtime) => {
                    ctx.mark_pipeline_cache_dirty();
                    *slot = Some(runtime);
                }
                Err(error) => {
                    pool.rollback_pipeline_asset_delta(delta);
                    return Err(error);
                }
            }
        }
        Ok(slot.as_ref().unwrap())
    }
}

enum SequenceOutputMode<'a> {
    L3 {
        l3_rgba8: &'a [u8],
        l3_extent: [u32; 2],
        l2_offset: [u32; 2],
        clean_neighborhood: bool,
    },
    Crop {
        rect: [u32; 4],
    },
}

fn validate_rgba8_sequence_inputs<'a>(
    base_extent: [u32; 2],
    base_rgba8: &[u8],
    l3_live: Option<(&'a [u8], [u32; 2], [u32; 2], bool)>,
    crop_rect_when_no_l3: [u32; 4],
) -> Result<([u32; 2], SequenceOutputMode<'a>)> {
    let [base_w, base_h] = base_extent;
    ensure!(
        base_w > 0 && base_h > 0,
        "composite_retouch_sequence_rgba8: empty base extent"
    );
    let base_len = usize::try_from(base_w)?
        .checked_mul(usize::try_from(base_h)?)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| anyhow!("composite_retouch_sequence_rgba8: base extent overflow"))?;
    ensure!(
        base_rgba8.len() == base_len,
        "composite_retouch_sequence_rgba8: base_rgba8 length {} != expected {base_len}",
        base_rgba8.len()
    );

    if let Some((l3_rgba8, l3_extent, l2_offset, clean_neighborhood)) = l3_live {
        let [l3_w, l3_h] = l3_extent;
        ensure!(
            l3_w > 0 && l3_h > 0,
            "composite_retouch_sequence_rgba8: empty l3 extent"
        );
        let l3_len = usize::try_from(l3_w)?
            .checked_mul(usize::try_from(l3_h)?)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| anyhow!("composite_retouch_sequence_rgba8: l3 extent overflow"))?;
        ensure!(
            l3_rgba8.len() == l3_len,
            "composite_retouch_sequence_rgba8: l3_rgba8 length {} != expected {l3_len}",
            l3_rgba8.len()
        );
        ensure!(
            l2_offset[0].checked_add(l3_w).is_some_and(|r| r <= base_w)
                && l2_offset[1].checked_add(l3_h).is_some_and(|b| b <= base_h),
            "composite_retouch_sequence_rgba8: l3 region exceeds base extent"
        );
        Ok((
            l3_extent,
            SequenceOutputMode::L3 {
                l3_rgba8,
                l3_extent,
                l2_offset,
                clean_neighborhood,
            },
        ))
    } else {
        let [cx, cy, cw, ch] = crop_rect_when_no_l3;
        ensure!(
            cw > 0 && ch > 0,
            "composite_retouch_sequence_rgba8: empty crop rect"
        );
        ensure!(
            cx.checked_add(cw).is_some_and(|r| r <= base_w)
                && cy.checked_add(ch).is_some_and(|b| b <= base_h),
            "composite_retouch_sequence_rgba8: crop rect exceeds base extent"
        );
        Ok((
            [cw, ch],
            SequenceOutputMode::Crop {
                rect: crop_rect_when_no_l3,
            },
        ))
    }
}

fn crop_rgba8_tight(rgba8: &[u8], full_w: u32, rect: [u32; 4]) -> Vec<u8> {
    let [rx, ry, rw, rh] = rect;
    let row_bytes = rw as usize * 4;
    let full_stride = full_w as usize * 4;
    let mut out = vec![0u8; row_bytes * rh as usize];
    for row in 0..rh as usize {
        let from = (ry as usize + row) * full_stride + rx as usize * 4;
        let to = row * row_bytes;
        out[to..to + row_bytes].copy_from_slice(&rgba8[from..from + row_bytes]);
    }
    out
}

fn upload_rgba8_pool_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Result<PoolTexture> {
    let tex = pool.acquire(
        device,
        TextureKey {
            width,
            height,
            format: wgpu::TextureFormat::Rgba8Unorm,
        },
    )?;
    queue.write_texture(
        tex.texture.as_image_copy(),
        rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(
                width
                    .checked_mul(4)
                    .ok_or_else(|| anyhow!("row stride overflow"))?,
            ),
            rows_per_image: Some(height),
        },
        tex.texture.size(),
    );
    Ok(tex)
}

fn resolve_sequence_atlases(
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

fn upload_working_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    width: u32,
    height: u32,
    rgba: &[f32],
    use_f32: bool,
) -> Result<crate::texture_pool::PoolTexture> {
    let pixels = usize::try_from(width)?
        .checked_mul(usize::try_from(height)?)
        .unwrap();
    let ch = if rgba.len() == pixels * 4 {
        4usize
    } else if rgba.len() == pixels * 3 {
        3usize
    } else {
        anyhow::bail!(
            "retouch working buffer expects {} or {} floats for {width}x{height}, got {}",
            pixels * 3,
            pixels * 4,
            rgba.len()
        );
    };
    let format = if use_f32 {
        wgpu::TextureFormat::Rgba32Float
    } else {
        wgpu::TextureFormat::Rgba16Float
    };
    let tex = pool.acquire(
        device,
        TextureKey {
            width,
            height,
            format,
        },
    )?;
    let bpp = if use_f32 { 16u32 } else { 8u32 };
    let mut bytes = Vec::with_capacity(pixels * bpp as usize);
    for px in rgba.chunks_exact(ch) {
        let p4 = [px[0], px[1], px[2], if ch == 4 { px[3] } else { 1.0 }];
        if use_f32 {
            bytes.extend_from_slice(bytemuck::cast_slice(&p4));
        } else {
            for v in p4 {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
    }
    queue.write_texture(
        tex.texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * bpp),
            rows_per_image: Some(height),
        },
        tex.texture.size(),
    );
    Ok(tex)
}

fn upload_scalar_pool_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    width: u32,
    height: u32,
    values: &[f32],
) -> Result<PoolTexture> {
    let pixels = usize::try_from(width)?
        .checked_mul(usize::try_from(height)?)
        .unwrap();
    ensure!(
        values.len() == pixels,
        "scalar mask upload expects {} floats for {width}x{height}, got {}",
        pixels,
        values.len()
    );
    let tex = pool.acquire(
        device,
        TextureKey {
            width,
            height,
            format: wgpu::TextureFormat::R32Float,
        },
    )?;
    queue.write_texture(
        tex.texture.as_image_copy(),
        bytemuck::cast_slice(values),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(
                width
                    .checked_mul(4)
                    .ok_or_else(|| anyhow!("row stride overflow"))?,
            ),
            rows_per_image: Some(height),
        },
        tex.texture.size(),
    );
    Ok(tex)
}

fn decode_readback_rgba(bytes: &[u8], use_f32: bool) -> Vec<f32> {
    if use_f32 {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    } else {
        bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect()
    }
}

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
        let pong = if ops.is_empty() {
            None
        } else {
            Some(pool.acquire(
                &self.context.device,
                TextureKey {
                    width,
                    height,
                    format,
                },
            )?)
        };
        let pre_snap = if active_kt.is_some_and(|kt| !kt.is_soften()) {
            Some(pool.acquire(
                &self.context.device,
                TextureKey {
                    width,
                    height,
                    format,
                },
            )?)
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
        let l1_tex = upload_working_rgba(
            &self.context.device,
            &self.context.queue,
            pool,
            base_extent[0],
            base_extent[1],
            l1_rgba,
            use_f32_working,
        )?;
        let l2_tex = upload_working_rgba(
            &self.context.device,
            &self.context.queue,
            pool,
            base_extent[0],
            base_extent[1],
            l2_rgba,
            use_f32_working,
        )?;
        let l3_tex = upload_working_rgba(
            &self.context.device,
            &self.context.queue,
            pool,
            live_extent[0],
            live_extent[1],
            l3_rgba,
            use_f32_working,
        )?;
        let out_tex = pool.acquire(
            &self.context.device,
            TextureKey {
                width: live_extent[0],
                height: live_extent[1],
                format,
            },
        )?;
        let mut encoder = self
            .context
            .device
            .create_command_encoder(&Default::default());
        pass.encode(
            &self.context.device,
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
            &self.context.device,
            &self.context.queue,
            encoder,
            &out_tex.texture,
            live_extent[0],
            live_extent[1],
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
            params,
            curves,
            records,
            local_color,
            portrait,
            region,
            retouch,
            None,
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
        if inner.core.is_none() {
            let delta = crate::core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES;
            inner.pool.reserve_pipeline_asset_delta(delta)?;
            let cache = self.context.pipeline_cache();
            let candidate = self
                .context
                .with_validation_scope("CorePipeline", |device, _| {
                    crate::core_pipeline::CorePipeline::new_cached(device, cache)
                });
            match candidate {
                Ok(core) => {
                    self.context.mark_pipeline_cache_dirty();
                    inner.core = Some(core);
                }
                Err(error) => {
                    inner.pool.rollback_pipeline_asset_delta(delta);
                    return Err(error);
                }
            }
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
        let g = &params.geometry;
        let [x, y, width, height] = region.unwrap_or([
            g.tile_origin[0],
            g.tile_origin[1],
            g.canvas_size[0].saturating_sub(g.tile_origin[0]),
            g.canvas_size[1].saturating_sub(g.tile_origin[1]),
        ]);
        let roi = NodeRoi {
            origin_x: x,
            origin_y: y,
            width,
            height,
            canvas_width: g.canvas_size[0],
            canvas_height: g.canvas_size[1],
            mip: 0,
        };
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

    /// Execute an ordered sequence of retouch patches (`LerpEndpoint` + sparse stages) and optional
    /// linear-light `TransferL3Pass` in one GPU command submission with `Rgba8Unorm` host I/O.
    pub fn composite_retouch_sequence_rgba8(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[GpuRetouchOp<'_>],
        color_space: RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
    ) -> Result<Vec<u8>> {
        self.composite_retouch_sequence_rgba8_with_keep_texture(
            base_extent,
            base_rgba8,
            ops,
            color_space,
            l3_live,
            crop_rect_when_no_l3,
            None,
        )
    }

    /// Execute an ordered sequence of retouch patches, optional `NeutralGray` `keep_texture`
    /// GPU compute pass (`RetouchKeepTexturePass`), and optional linear-light `TransferL3Pass`
    /// in a single GPU command submission with `Rgba8Unorm` host I/O.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_retouch_sequence_rgba8_with_keep_texture(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[GpuRetouchOp<'_>],
        color_space: RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
        keep_texture: Option<&GpuRetouchKeepTexture<'_>>,
    ) -> Result<Vec<u8>> {
        self.composite_retouch_sequence_rgba8_for_display(
            base_extent,
            base_rgba8,
            ops,
            color_space,
            l3_live,
            crop_rect_when_no_l3,
            keep_texture,
            None,
        )
    }

    /// Resize only after the existing final RGBA8 quantization; stage one readback at display extent.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_retouch_sequence_rgba8_for_display(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[GpuRetouchOp<'_>],
        color_space: RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
        keep_texture: Option<&GpuRetouchKeepTexture<'_>>,
        display_extent: Option<[u32; 2]>,
    ) -> Result<Vec<u8>> {
        let ([out_w, out_h], output_mode) =
            validate_rgba8_sequence_inputs(base_extent, base_rgba8, l3_live, crop_rect_when_no_l3)?;
        let [display_w, display_h] = display_extent.unwrap_or([out_w, out_h]);
        ensure!(
            display_w > 0 && display_h > 0,
            "retouch display extent must be nonempty"
        );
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
                    SequenceOutputMode::Crop { rect } => {
                        crop_rgba8_tight(base_rgba8, base_extent[0], rect)
                    }
                });
            }
        }
        let limit = self.context.device.limits().max_texture_dimension_2d;
        ensure!(
            display_w <= limit && display_h <= limit,
            "retouch display extent exceeds device limit"
        );
        if let Some(kt) = active_kt {
            ensure!(
                kt.after_op_index < ops.len(),
                "composite_retouch_sequence_rgba8_with_keep_texture: after_op_index {} out of bounds (ops.len() = {})",
                kt.after_op_index,
                ops.len()
            );
            if let Some(mask) = kt.face_mask_f32 {
                let expected = usize::try_from(base_extent[0])?
                    .checked_mul(usize::try_from(base_extent[1])?)
                    .ok_or_else(|| {
                        anyhow!("composite_retouch_sequence_rgba8_with_keep_texture: mask overflow")
                    })?;
                ensure!(
                    mask.len() == expected,
                    "composite_retouch_sequence_rgba8_with_keep_texture: face_mask_f32 length {} != expected {expected}",
                    mask.len()
                );
            }
        }

        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner {
            pool,
            staging,
            retouch_atlases,
            retouch_runtime,
            ..
        } = &mut *inner;

        let resolved = resolve_sequence_atlases(
            &self.context.device,
            &self.context.queue,
            pool,
            retouch_atlases,
            ops,
        )?;

        let runtime =
            RetouchSequenceRuntime::ensure_initialized(retouch_runtime, &self.context, pool)?;
        let projected = staging.projected_bytes(display_w, display_h)?;
        if pool.reserve_staging(projected).is_err() {
            staging.trim();
            pool.reserve_staging(0)?;
            let projected = staging.projected_bytes(display_w, display_h)?;
            pool.reserve_staging(projected)?;
        }

        let [base_w, base_h] = base_extent;
        let work_fmt = wgpu::TextureFormat::Rgba32Float;
        let mut base_u8: Option<PoolTexture> = None;
        let mut base_input: Option<wgpu::Texture> = None;
        let mut l1_work: Option<PoolTexture> = None;
        let mut ping: Option<PoolTexture> = None;
        let mut pong: Option<PoolTexture> = None;
        let mut kt_mask_tex: Option<PoolTexture> = None;
        let mut kt_snap: Option<PoolTexture> = None;
        let mut l3_u8: Option<PoolTexture> = None;
        let mut l3_work: Option<PoolTexture> = None;
        let mut l3_out: Option<PoolTexture> = None;
        let mut out_u8: Option<PoolTexture> = None;
        let mut display_u8: Option<PoolTexture> = None;
        let mut resize_scratch: Option<PoolTexture> = None;
        let mut pixel_trace = PixelTrace::new(
            &self.context.device, base_extent, [out_w, out_h], [display_w, display_h],
        )?;

        let readback_res = (|| -> Result<Vec<u8>> {
            let device = &self.context.device;
            let queue = &self.context.queue;
            let mut encoder = device.create_command_encoder(&Default::default());
            if ops.is_empty() {
                out_u8 = Some(match &output_mode {
                    SequenceOutputMode::L3 { l3_rgba8, .. } => {
                        upload_rgba8_pool_tex(device, queue, pool, out_w, out_h, l3_rgba8)?
                    }
                    SequenceOutputMode::Crop { rect } => {
                        base_input = Some(retouch_atlases.rgba8_input(
                            0, device, queue, pool, base_extent, base_rgba8, &mut base_u8,
                        )?);
                        let cropped = pool.acquire(
                            device,
                            TextureKey {
                                width: out_w,
                                height: out_h,
                                format: wgpu::TextureFormat::Rgba8Unorm,
                            },
                        )?;
                        encoder.copy_texture_to_texture(
                            wgpu::TexelCopyTextureInfo {
                                origin: wgpu::Origin3d {
                                    x: rect[0],
                                    y: rect[1],
                                    z: 0,
                                },
                                ..base_input.as_ref().unwrap().as_image_copy()
                            },
                            cropped.texture.as_image_copy(),
                            cropped.texture.size(),
                        );
                        cropped
                    }
                });
            } else {
                base_input = Some(retouch_atlases.rgba8_input(
                    0, device, queue, pool, base_extent, base_rgba8, &mut base_u8,
                )?);
                l1_work = Some(pool.acquire(
                    device,
                    TextureKey {
                        width: base_w,
                        height: base_h,
                        format: work_fmt,
                    },
                )?);
                if let Some(mask_f32) = active_kt.and_then(|k| k.face_mask_f32) {
                    kt_mask_tex = Some(upload_scalar_pool_tex(
                        device, queue, pool, base_w, base_h, mask_f32,
                    )?);
                }

                runtime.rgba8.encode_u8_to_work(
                    device,
                    &mut encoder,
                    base_input.as_ref().unwrap(),
                    &l1_work.as_ref().unwrap().texture,
                    color_space,
                )?;

                let composite_ops: Vec<RetouchCompositeOp<'_>> = resolved
                    .iter()
                    .map(|(desc, atlas)| RetouchCompositeOp {
                        desc: *desc,
                        atlas: atlas.as_ref(),
                    })
                    .collect();

                let preserve_l1 = matches!(output_mode, SequenceOutputMode::L3 { .. })
                    || active_kt.is_some_and(|k| k.after_op_index == 0 && !k.is_soften());
                let l2_tex: &wgpu::Texture = if preserve_l1 {
                    // Keep `l1_work` unmodified as L1 base for `TransferL3Pass` or pre-NG restore.
                    ping = Some(pool.acquire(
                        device,
                        TextureKey {
                            width: base_w,
                            height: base_h,
                            format: work_fmt,
                        },
                    )?);
                    runtime.composite.encode_patch(
                        device,
                        &mut encoder,
                        &l1_work.as_ref().unwrap().texture,
                        &ping.as_ref().unwrap().texture,
                        &composite_ops[0].desc,
                        composite_ops[0].atlas,
                        color_space,
                    )?;
                    if let Some(kt) = active_kt.filter(|k| k.after_op_index == 0) {
                        pong = Some(pool.acquire(
                            device,
                            TextureKey {
                                width: base_w,
                                height: base_h,
                                format: work_fmt,
                            },
                        )?);
                        let face_mask = kt_mask_tex.as_ref().map(|t| &t.texture).or(composite_ops
                            [0]
                        .atlas
                        .mask
                        .as_ref());
                        let mask_roi_rect = if kt_mask_tex.is_some() {
                            None
                        } else {
                            Some(composite_ops[0].desc.roi_rect)
                        };
                        runtime.keep_texture.encode(
                            device,
                            &mut encoder,
                            &RetouchKeepTextureInputs {
                                post_ng: &ping.as_ref().unwrap().texture,
                                pre_ng: if kt.is_soften() {
                                    None
                                } else {
                                    Some(&l1_work.as_ref().unwrap().texture)
                                },
                                face_mask,
                                mask_roi_rect,
                                ng_degree: kt.ng_degree,
                                keep_texture: kt.keep_texture,
                                color_space,
                            },
                            &pong.as_ref().unwrap().texture,
                        )?;
                        if composite_ops.len() == 1 {
                            &pong.as_ref().unwrap().texture
                        } else {
                            let in_pong = runtime.composite.encode_sequence(
                                device,
                                &mut encoder,
                                &pong.as_ref().unwrap().texture,
                                &ping.as_ref().unwrap().texture,
                                &composite_ops[1..],
                                color_space,
                            )?;
                            if in_pong {
                                &pong.as_ref().unwrap().texture
                            } else {
                                &ping.as_ref().unwrap().texture
                            }
                        }
                    } else if composite_ops.len() == 1 {
                        &ping.as_ref().unwrap().texture
                    } else {
                        pong = Some(pool.acquire(
                            device,
                            TextureKey {
                                width: base_w,
                                height: base_h,
                                format: work_fmt,
                            },
                        )?);
                        if active_kt.is_some_and(|k| !k.is_soften()) {
                            kt_snap = Some(pool.acquire(
                                device,
                                TextureKey {
                                    width: base_w,
                                    height: base_h,
                                    format: work_fmt,
                                },
                            )?);
                        }
                        let tail_kt = active_kt.map(|k| RetouchKeepTextureStage {
                            after_op_index: k.after_op_index - 1,
                            ng_degree: k.ng_degree,
                            keep_texture: k.keep_texture,
                            face_mask: kt_mask_tex.as_ref().map(|t| &t.texture),
                        });
                        let in_ping = runtime.composite.encode_sequence_with_keep_texture(
                            device,
                            &mut encoder,
                            &runtime.keep_texture,
                            &ping.as_ref().unwrap().texture,
                            &pong.as_ref().unwrap().texture,
                            kt_snap.as_ref().map(|t| &t.texture),
                            &composite_ops[1..],
                            color_space,
                            tail_kt.as_ref(),
                        )?;
                        if in_ping {
                            &ping.as_ref().unwrap().texture
                        } else {
                            &pong.as_ref().unwrap().texture
                        }
                    }
                } else {
                    pong = Some(pool.acquire(
                        device,
                        TextureKey {
                            width: base_w,
                            height: base_h,
                            format: work_fmt,
                        },
                    )?);
                    if active_kt.is_some_and(|k| !k.is_soften()) {
                        kt_snap = Some(pool.acquire(
                            device,
                            TextureKey {
                                width: base_w,
                                height: base_h,
                                format: work_fmt,
                            },
                        )?);
                    }
                    let stage_kt = active_kt.map(|k| RetouchKeepTextureStage {
                        after_op_index: k.after_op_index,
                        ng_degree: k.ng_degree,
                        keep_texture: k.keep_texture,
                        face_mask: kt_mask_tex.as_ref().map(|t| &t.texture),
                    });
                    let in_ping = runtime.composite.encode_sequence_with_keep_texture(
                        device,
                        &mut encoder,
                        &runtime.keep_texture,
                        &l1_work.as_ref().unwrap().texture,
                        &pong.as_ref().unwrap().texture,
                        kt_snap.as_ref().map(|t| &t.texture),
                        &composite_ops,
                        color_space,
                        stage_kt.as_ref(),
                    )?;
                    if in_ping {
                        &l1_work.as_ref().unwrap().texture
                    } else {
                        &pong.as_ref().unwrap().texture
                    }
                };

                out_u8 = Some(pool.acquire(
                    device,
                    TextureKey {
                        width: out_w,
                        height: out_h,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                    },
                )?);

                match output_mode {
                    SequenceOutputMode::L3 {
                        l3_rgba8,
                        l3_extent,
                        l2_offset,
                        clean_neighborhood,
                    } => {
                        let [l3_w, l3_h] = l3_extent;
                        let l3_input = retouch_atlases.rgba8_input(
                            1, device, queue, pool, l3_extent, l3_rgba8, &mut l3_u8,
                        )?;
                        l3_work = Some(pool.acquire(
                            device,
                            TextureKey {
                                width: l3_w,
                                height: l3_h,
                                format: work_fmt,
                            },
                        )?);
                        l3_out = Some(pool.acquire(
                            device,
                            TextureKey {
                                width: l3_w,
                                height: l3_h,
                                format: work_fmt,
                            },
                        )?);
                        runtime.rgba8.encode_u8_to_work(
                            device,
                            &mut encoder,
                            &l3_input,
                            &l3_work.as_ref().unwrap().texture,
                            color_space,
                        )?;
                        runtime.transfer_l3.encode(
                            device,
                            &mut encoder,
                            &TransferL3Inputs {
                                l1_base: &l1_work.as_ref().unwrap().texture,
                                l2_retouched: l2_tex,
                                l3_live: &l3_work.as_ref().unwrap().texture,
                                l2_offset,
                                clean_neighborhood,
                                color_space,
                            },
                            &l3_out.as_ref().unwrap().texture,
                        )?;
                        if let Some(trace) = pixel_trace.as_mut() {
                            trace.copy(&mut encoder, &l3_out.as_ref().unwrap().texture, TraceStage::Work, [0, 0])?;
                        }
                        runtime.rgba8.encode_work_to_u8(
                            device,
                            &mut encoder,
                            &l3_out.as_ref().unwrap().texture,
                            &out_u8.as_ref().unwrap().texture,
                            [0, 0],
                            color_space,
                        )?;
                    }
                    SequenceOutputMode::Crop { rect } => {
                        if let Some(trace) = pixel_trace.as_mut() {
                            trace.copy(&mut encoder, l2_tex, TraceStage::Work, [rect[0], rect[1]])?;
                        }
                        runtime.rgba8.encode_work_to_u8(
                            device,
                            &mut encoder,
                            l2_tex,
                            &out_u8.as_ref().unwrap().texture,
                            [rect[0], rect[1]],
                            color_space,
                        )?;
                    }
                }
            }

            if let Some(trace) = pixel_trace.as_mut() {
                trace.copy(&mut encoder, &out_u8.as_ref().unwrap().texture, TraceStage::Quantized, [0, 0])?;
            }
            let read_texture = if resizing {
                display_u8 = Some(pool.acquire(
                    device,
                    TextureKey {
                        width: display_w,
                        height: display_h,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                    },
                )?);
                if display_w < out_w || display_h < out_h {
                    resize_scratch = Some(pool.acquire(
                        device,
                        TextureKey {
                            width: display_w,
                            height: out_h,
                            format: wgpu::TextureFormat::Rgba32Float,
                        },
                    )?);
                }
                runtime.resize.encode(
                    device,
                    &mut encoder,
                    &out_u8.as_ref().unwrap().texture,
                    &display_u8.as_ref().unwrap().texture,
                    resize_scratch.as_ref().map(|t| &t.texture),
                )?;
                &display_u8.as_ref().unwrap().texture
            } else {
                &out_u8.as_ref().unwrap().texture
            };
            if let Some(trace) = pixel_trace.as_mut() {
                // The vertical pass only reads scratch, so these are the horizontal pass's exact bits.
                if let Some(scratch) = resize_scratch.as_ref() {
                    trace.copy(&mut encoder, &scratch.texture, TraceStage::Horizontal, [0, 0])?;
                }
                trace.copy(&mut encoder, read_texture, TraceStage::Display, [0, 0])?;
            }
            staging.read_rgba(device, queue, encoder, read_texture, display_w, display_h)
        })();

        for slot in [
            resize_scratch,
            display_u8,
            out_u8,
            l3_out,
            l3_work,
            l3_u8,
            kt_snap,
            kt_mask_tex,
            pong,
            ping,
            l1_work,
            base_u8,
        ] {
            if let Some(tex) = slot {
                pool.recycle(tex);
            }
        }
        let staging_bytes = staging.allocated_bytes();
        pool.reserve_staging(staging_bytes)?;
        drop(inner);
        self.sync_gpu_budget();
        self.context.maybe_save_pipeline_cache();
        let bytes = readback_res?;
        self.context.check()?;
        if let Some(trace) = pixel_trace {
            trace.finish(&self.context.device)?;
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod residency_tests;

#[cfg(test)]
mod output_resize_tests {
    use super::*;

    #[test]
    #[ignore = "requires an explicitly selected GPU; verifies display-only staging with no model inference"]
    fn gpu_output_resize_stages_only_final_extent() -> Result<()> {
        let engine = WgpuRenderEngine::new()?;
        eprintln!("display-only staging device={:?}", engine.backend_identity());
        let base: Vec<u8> = (0..257 * 193 * 4).map(|i| (i * 31) as u8).collect();
        let l3: Vec<u8> = (0..193 * 129 * 4).map(|i| (i * 17) as u8).collect();
        let delta = [0.01f32; 4 * 4 * 3];
        let ops = [GpuRetouchOp {
            atlas_key: 0x535447524553495a,
            desc: RetouchPatchDesc::standard([0, 0, 257, 193], [4, 4], 50.0),
            host_slices: Some(RetouchAtlasHostSlices {
                extent: [4, 4], delta_f32: &delta, mask_f32: None, mask_u8: None,
                body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None,
                high_freq_f32: None, use_f32_delta: true,
            }),
        }];
        let expected = crate::staging_ring::bytes_for_extent(127, 91)?;
        for active in [false, true] {
            for live in [None, Some((l3.as_slice(), [193, 129], [17, 13], true))] {
                engine.inner.lock().unwrap().staging.trim();
                let bytes = engine.composite_retouch_sequence_rgba8_for_display(
                    [257, 193], &base, if active { &ops } else { &[] },
                    RetouchColorSpace::CanonicalSrgb, live, [17, 13, 193, 129],
                    None, Some([127, 91]),
                )?;
                assert_eq!(bytes.len(), 127 * 91 * 4);
                let allocated = engine.inner.lock().unwrap().staging.allocated_bytes();
                eprintln!("display-only staging active={active} L3={} allocation={allocated} expected={expected}", live.is_some());
                assert_eq!(allocated, expected, "only one final-size staging slot may be allocated");
            }
        }
        Ok(())
    }
}
