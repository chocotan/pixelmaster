//! Source-independent, bounded LUT residency; each registry owns a charge in the same pool.
//! Call `clear` before dropping a registry while retaining its TexturePool.
use crate::{texture_pool::{TexturePool,ExternalReservation}, GpuContext};
use anyhow::{ensure, Result};
use std::collections::HashMap;

#[path = "lut_registry/packed_bank.rs"]
mod packed_bank;
#[path = "lut_registry/catalog.rs"]
mod catalog;
#[path = "lut_registry/decode.rs"]
mod decode;
#[path = "lut_registry/curve_buffer.rs"]
mod curve_buffer;
pub use catalog::{CurveId, LutId, ALL_CURVES, ALL_LUTS};
pub use decode::{
    decode_lut, lut_coordinates, ContourAtlas, ContourChannel, Curve256, CONTOUR_SOURCE,
};

pub const DEFAULT_LUT_BUDGET: u64 = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct AssetMetadata {
    pub name: &'static str,
    pub sha256: &'static str,
    pub source_bytes: usize,
    /// Runtime cube edge; zero for 1D curves. All 512² RGB atlases preserve the complete 64³ lattice.
    pub edge: u32,
}

pub struct GpuLut {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    pub edge: u32,
}

impl GpuLut {
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    pub fn bytes(&self) -> u64 {
        u64::from(self.edge).pow(3) * 4
    }
}

struct Resident {
    gpu: GpuLut,
    touched: u64,
}

/// No source identity or per-photo mutable state is stored in this cache.
pub struct LutRegistry {
    entries: HashMap<LutId, Resident>,
    rgb_bank: Option<packed_bank::PackedBank>,
    skin_curves: Option<curve_buffer::CurveBuffer>,
    sampler: Option<wgpu::Sampler>,
    budget: u64,
    bytes: u64,
    clock: u64,
    reservation: Option<ExternalReservation>,
}

impl Default for LutRegistry {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            rgb_bank: None,
            skin_curves: None,
            sampler: None,
            budget: DEFAULT_LUT_BUDGET,
            bytes: 0,
            clock: 0,
            reservation: None,
        }
    }
}

impl LutRegistry {
    pub fn new(budget: u64) -> Result<Self> {
        ensure!(
            budget > 0 && budget <= DEFAULT_LUT_BUDGET,
            "LUT budget must be in 1..=8 MiB"
        );
        Ok(Self {
            budget,
            ..Self::default()
        })
    }

    pub fn resident_bytes(&self) -> u64 {
        self.bytes
    }

    pub fn resident_count(&self) -> usize {
        self.entries.len()
    }

    pub fn contains(&self, id: LutId) -> bool {
        self.entries.contains_key(&id)
    }

    pub fn resident(&self, id: LutId) -> Option<&GpuLut> {
        self.entries.get(&id).map(|entry| &entry.gpu)
    }

    pub fn sampler(&self) -> Option<&wgpu::Sampler> {
        self.sampler.as_ref()
    }

    /// Half-texel WGSL coordinates: `(clamp(rgb, 0, 1)*(edge-1)+0.5)/edge`.
    /// Returned handles borrow this cache; consumers must not retain clones beyond eviction.
    pub fn load(
        &mut self,
        context: &GpuContext,
        pool: &mut TexturePool,
        id: LutId,
    ) -> Result<&GpuLut> {
        context.check()?;
        self.clock = self.clock.wrapping_add(1);
        if self.entries.contains_key(&id) {
            let entry = self.entries.get_mut(&id).unwrap();
            entry.touched = self.clock;
            return Ok(&entry.gpu);
        }
        let edge = id.metadata().edge;
        let bytes = u64::from(edge).pow(3) * 4;
        ensure!(bytes <= self.budget, "LUT exceeds registry budget");
        ensure!(
            edge <= context.device.limits().max_texture_dimension_3d,
            "LUT exceeds adapter 3D limit"
        );
        let rgba = decode_lut(id, id.source())?;
        self.reserve_new(pool, bytes)?;
        let uploaded = upload(context, id.metadata().name, edge, &rgba);
        let gpu = match uploaded {
            Ok(gpu) => gpu,
            Err(error) => {
                self.reserve_total(pool,self.bytes)?;
                return Err(error);
            }
        };
        if self.sampler.is_none() {
            self.sampler = Some(context.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("LUT trilinear clamp"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Nearest,
                ..Default::default()
            }));
        }
        if let Err(error) = context.check() {
            gpu.texture.destroy();
            self.reserve_total(pool,self.bytes)?;
            return Err(error);
        }
        self.bytes += bytes;
        self.entries.insert(
            id,
            Resident {
                gpu,
                touched: self.clock,
            },
        );
        Ok(&self.entries[&id].gpu)
    }

    fn reserve_total(&mut self,pool:&mut TexturePool,bytes:u64)->Result<()> {
        if let Some(reservation)=&mut self.reservation {pool.resize_external(reservation,bytes)}
        else {self.reservation=Some(pool.reserve_external(bytes)?);Ok(())}
    }
    fn reserve_new(&mut self, pool: &mut TexturePool, bytes: u64) -> Result<()> {
        ensure!(bytes <= self.budget, "asset exceeds registry budget");
        while self.bytes + bytes > self.budget {
            self.evict_oldest();
            self.reserve_total(pool,self.bytes)?;
        }
        loop {
            match self.reserve_total(pool,self.bytes + bytes) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    if self.bytes == 0 { return Err(error); }
                    self.evict_oldest();
                    self.reserve_total(pool,self.bytes)?;
                }
            }
        }
    }

    fn evict_oldest(&mut self) {
        let cube = self.entries.iter().min_by_key(|(_, entry)| entry.touched)
            .map(|(id, entry)| (*id, entry.touched));
        let curve_time=self.skin_curves.as_ref().map(|curve|curve.touched).unwrap_or(u64::MAX);
        let cube_time=cube.map(|(_,time)|time).unwrap_or(u64::MAX);
        if self.rgb_bank.as_ref().is_some_and(|bank|bank.touched<=curve_time.min(cube_time)) {
            let bank=self.rgb_bank.take().unwrap();self.bytes-=bank.buffer.size();bank.buffer.destroy();
        } else if self.skin_curves.as_ref().is_some_and(|curve| cube.is_none_or(|(_, touched)| curve.touched < touched)) {
            let curve = self.skin_curves.take().unwrap();
            self.bytes -= curve.buffer.size();
            curve.buffer.destroy();
        } else if let Some((id, _)) = cube {
            let entry = self.entries.remove(&id).unwrap();
            self.bytes -= entry.gpu.bytes();
            entry.gpu.texture.destroy();
        }
    }

    /// Release oldest entries until actual resident GPU bytes fit `target_bytes`.
    pub fn trim(&mut self, pool: &mut TexturePool, target_bytes: u64) -> Result<()> {
        while self.bytes > target_bytes {
            self.evict_oldest();
        }
        self.reserve_total(pool,self.bytes)
    }

    pub fn clear(&mut self, pool: &mut TexturePool) -> Result<()> {
        self.trim(pool, 0)?;
        // A cleared registry may be prepared in a new pool after a budget failure.
        self.reservation = None;
        self.sampler = None;
        Ok(())
    }
}

#[cfg(test)]
mod reservation_tests {
    use super::*;
    #[test]
    fn independent_registries_never_overwrite_each_others_charge() {
        let mut pool=TexturePool::new(100);let mut skin=LutRegistry::default();let mut makeup=LutRegistry::default();
        skin.reserve_total(&mut pool,60).unwrap();makeup.reserve_total(&mut pool,40).unwrap();
        assert_eq!(pool.allocated_bytes(),100);
        assert!(skin.reserve_total(&mut pool,61).is_err());assert_eq!(pool.allocated_bytes(),100);
        skin.reserve_total(&mut pool,20).unwrap();assert_eq!(pool.allocated_bytes(),60);
        drop(skin);assert_eq!(pool.allocated_bytes(),40);drop(makeup);assert_eq!(pool.allocated_bytes(),0);
    }
}

fn upload(context: &GpuContext, label: &str, edge: u32, rgba: &[u8]) -> Result<GpuLut> {
    let device = &context.device;
    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: edge,
            height: edge,
            depth_or_array_layers: edge,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    context.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(edge * 4),
            rows_per_image: Some(edge),
        },
        wgpu::Extent3d {
            width: edge,
            height: edge,
            depth_or_array_layers: edge,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    // write_texture is deferred until submit; publish only after it can survive eviction.
    context.queue.submit([]);
    device.poll(wgpu::Maintain::Wait);
    let validation = pollster::block_on(device.pop_error_scope());
    let allocation = pollster::block_on(device.pop_error_scope());
    if let Some(error) = validation.or(allocation) {
        texture.destroy();
        return Err(anyhow::anyhow!("LUT upload failed: {error}"));
    }
    if let Err(error) = context.check() {
        texture.destroy();
        return Err(error);
    }
    Ok(GpuLut {
        texture,
        view,
        edge,
    })
}
