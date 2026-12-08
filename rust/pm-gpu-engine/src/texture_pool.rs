use anyhow::{bail, ensure, Result};
use std::sync::{Arc, Mutex};

pub const DEFAULT_TEXTURE_BUDGET: u64 = 384 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureKey {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

impl TextureKey {
    fn bytes(self) -> Result<u64> {
        ensure!(self.width > 0 && self.height > 0, "zero texture extent");
        let pixel_bytes = match self.format {
            wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rg32Float => 8,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8Uint | wgpu::TextureFormat::R32Float => 4,
            wgpu::TextureFormat::Rgba32Float => 16,
            other => bail!("unsupported pool texture format: {other:?}"),
        };
        u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|pixels| pixels.checked_mul(pixel_bytes))
            .ok_or_else(|| anyhow::anyhow!("texture byte size overflow"))
    }
}

pub struct PoolTexture {
    pub texture: wgpu::Texture,
    pub key: TextureKey,
    pub(crate) bytes: u64,
}

/// Counts live/idle textures, staging and independently owned external work.
pub struct TexturePool {
    budget: Arc<Mutex<Budget>>,
    staging_bytes: u64,
    assets_bytes: u64,
    pipeline_bytes: u64,
    sidecar_bytes: u64,
    idle: Vec<PoolTexture>,
    allocations: u64,
    reuses: u64,
}

#[derive(Debug)]
struct Budget {
    limit: u64,
    allocated: u64,
    peak: u64,
}

impl Budget {
    fn reserve(&mut self, bytes: u64) -> Result<()> {
        ensure!(
            bytes <= self.limit.saturating_sub(self.allocated),
            "texture budget exceeded: {} live bytes + {bytes} requested > {}",
            self.allocated,
            self.limit
        );
        self.allocated += bytes;
        self.peak = self.peak.max(self.allocated);
        Ok(())
    }

    fn release(&mut self, bytes: u64) {
        self.allocated -= bytes;
    }
}

/// A charge on the SAME pool. Dropping it releases only this reservation, even
/// after concurrent source replacement, trimming or another reservation.
pub struct ExternalReservation {
    budget: Arc<Mutex<Budget>>,
    bytes: u64,
}
impl Drop for ExternalReservation {
    fn drop(&mut self) {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).release(self.bytes);
    }
}

impl TexturePool {
    fn available_bytes(&self) -> u64 {
        let budget = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        budget.limit - budget.allocated
    }
    fn reserve_bytes(&self, bytes: u64) -> Result<()> {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).reserve(bytes)
    }
    fn release_bytes(&self, bytes: u64) {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).release(bytes);
    }
    pub fn reserve_external(&mut self, bytes: u64) -> Result<ExternalReservation> {
        if bytes > self.available_bytes() { self.trim(true); }
        self.reserve_bytes(bytes)?;
        Ok(ExternalReservation { budget: self.budget.clone(), bytes })
    }
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget: Arc::new(Mutex::new(Budget {
                limit: budget_bytes,
                allocated: 0,
                peak: 0,
            })),
            staging_bytes: 0,
            assets_bytes: 0,
            pipeline_bytes: 0,
            sidecar_bytes: 0,
            idle: Vec::new(),
            allocations: 0,
            reuses: 0,
        }
    }

    pub fn acquire(&mut self, device: &wgpu::Device, key: TextureKey) -> Result<PoolTexture> {
        self.acquire_array(device, key, 1)
    }

    pub fn acquire_array(
        &mut self,
        device: &wgpu::Device,
        key: TextureKey,
        layers: u32,
    ) -> Result<PoolTexture> {
        ensure!(
            layers > 0 && layers <= device.limits().max_texture_array_layers,
            "texture array exceeds adapter layer limit"
        );
        let bytes = key
            .bytes()?
            .checked_mul(u64::from(layers))
            .ok_or_else(|| anyhow::anyhow!("texture array byte size overflow"))?;
        ensure!(
            key.width <= device.limits().max_texture_dimension_2d
                && key.height <= device.limits().max_texture_dimension_2d,
            "texture exceeds adapter dimension limit"
        );
        if let Some(index) = self.idle.iter().position(|texture| {
            texture.key == key && texture.texture.depth_or_array_layers() == layers
        }) {
            self.reuses += 1;
            return Ok(self.idle.swap_remove(index));
        }
        if bytes > self.available_bytes() {
            self.trim(true);
        }
        self.reserve_bytes(bytes)?;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("PixelMaster pooled texture"),
            size: wgpu::Extent3d {
                width: key.width,
                height: key.height,
                depth_or_array_layers: layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: key.format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.allocations += 1;
        Ok(PoolTexture {
            texture,
            key,
            bytes,
        })
    }

    pub fn recycle(&mut self, texture: PoolTexture) {
        self.idle.push(texture);
    }

    pub fn discard(&mut self, texture: PoolTexture) {
        self.release_bytes(texture.bytes);
        texture.texture.destroy();
    }

    pub fn trim(&mut self, aggressive: bool) {
        let keep = if aggressive { 0 } else { self.idle.len() / 2 };
        while self.idle.len() > keep {
            let texture = self.idle.remove(0);
            self.discard(texture);
        }
    }

    /// Reserve the ring's projected *total* capacity before creating any buffer.
    pub fn reserve_staging(&mut self, total: u64) -> Result<()> {
        self.resize_reservation(self.staging_bytes, total)?;
        self.staging_bytes = total;
        Ok(())
    }

    pub fn reserve_assets(&mut self, total: u64) -> Result<()> {
        self.resize_reservation(self.assets_bytes, total)?;
        self.assets_bytes = total;
        Ok(())
    }

    pub fn reserve_pipeline_assets(&mut self, total: u64) -> Result<()> {
        self.resize_reservation(self.pipeline_bytes, total)?;
        self.pipeline_bytes = total;
        Ok(())
    }

    pub fn pipeline_asset_bytes(&self) -> u64 {
        self.pipeline_bytes
    }

    /// Transfer an existing aggregate charge to its retained resource owner, without reserving twice.
    pub(crate) fn retain_sidecars(&mut self, bytes: u64) -> Result<ExternalReservation> {
        ensure!(bytes <= self.sidecar_bytes, "retained sidecar charge exceeds residency");
        self.sidecar_bytes -= bytes;
        Ok(ExternalReservation { budget: self.budget.clone(), bytes })
    }

    /// Missing bytes after the idle textures that reservation already reclaims.
    pub(crate) fn sidecar_deficit(&self, total: u64) -> u64 {
        let idle: u64 = self.idle.iter().map(|texture| texture.bytes).sum();
        total.saturating_sub(self.sidecar_bytes)
            .saturating_sub(self.available_bytes() + idle)
    }

    pub fn reserve_sidecars(&mut self, total: u64) -> Result<()> {
        self.resize_reservation(self.sidecar_bytes, total)?;
        self.sidecar_bytes = total;
        Ok(())
    }

    fn resize_reservation(&mut self, current: u64, total: u64) -> Result<()> {
        if total > current {
            let growth = total - current;
            if growth > self.available_bytes() {
                self.trim(true);
            }
            self.reserve_bytes(growth)?;
        } else {
            self.release_bytes(current - total);
        }
        Ok(())
    }

    pub fn peak_allocated_bytes(&self) -> u64 {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).peak
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).allocated
    }
    pub fn allocation_count(&self) -> u64 {
        self.allocations
    }
    pub fn reuse_count(&self) -> u64 {
        self.reuses
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_rejects_overcommit_and_recovers_after_release() {
        let mut budget = Budget {
            limit: 100,
            allocated: 0,
            peak: 0,
        };
        budget.reserve(80).unwrap();
        assert!(budget.reserve(21).is_err());
        assert_eq!(budget.allocated, 80);
        budget.release(80);
        budget.reserve(100).unwrap();
        assert!(budget.reserve(u64::MAX).is_err());
    }

    #[test]
    fn staging_and_textures_share_one_budget_without_failed_reservation_leaks() {
        let mut pool = TexturePool::new(100);
        pool.reserve_bytes(60).unwrap();
        pool.reserve_staging(40).unwrap();
        assert_eq!(pool.allocated_bytes(), 100);
        assert!(pool.reserve_staging(41).is_err());
        assert_eq!(pool.staging_bytes, 40);
        assert_eq!(pool.allocated_bytes(), 100);
        pool.reserve_staging(0).unwrap();
        assert_eq!(pool.allocated_bytes(), 60);
        pool.reserve_staging(20).unwrap();
        assert_eq!(pool.allocated_bytes(), 80);
    }

    #[test]
    fn all_reservation_classes_share_the_limit_and_fail_without_overwriting_totals() {
        let mut pool = TexturePool::new(100);
        pool.reserve_staging(40).unwrap();
        pool.reserve_assets(30).unwrap();
        pool.reserve_sidecars(30).unwrap();
        assert_eq!(pool.allocated_bytes(), 100);
        assert!(pool.reserve_pipeline_assets(1).is_err());
        assert!(pool.reserve_assets(31).is_err());
        assert!(pool.reserve_sidecars(31).is_err());
        assert_eq!(pool.allocated_bytes(), 100);
        pool.reserve_assets(0).unwrap();
        pool.reserve_pipeline_assets(10).unwrap();
        assert_eq!(pool.pipeline_asset_bytes(), 10);
        pool.reserve_sidecars(50).unwrap();
        assert_eq!(pool.allocated_bytes(), 100);
        pool.reserve_sidecars(0).unwrap();
        pool.reserve_staging(0).unwrap();
        pool.reserve_pipeline_assets(0).unwrap();
        assert_eq!(pool.allocated_bytes(), 0);
    }

    #[test]
    fn external_charges_survive_trim_and_release_only_their_own_bytes() {
        let mut pool = TexturePool::new(100);
        let a = pool.reserve_external(40).unwrap();
        pool.reserve_staging(20).unwrap();
        let b = pool.reserve_external(30).unwrap();
        pool.trim(true);
        pool.reserve_staging(0).unwrap();
        assert_eq!(pool.allocated_bytes(), 70);
        assert!(pool.reserve_external(31).is_err());
        drop(a);
        assert_eq!(pool.allocated_bytes(), 30);
        let c = pool.reserve_external(70).unwrap();
        drop(b);
        assert_eq!(pool.allocated_bytes(), 70);
        drop(c);
        assert_eq!(pool.allocated_bytes(), 0);
        assert_eq!(pool.peak_allocated_bytes(), 100);
    }

    #[test]
    fn texture_sizes_are_validated_before_allocating() {
        let key = TextureKey {
            width: 3,
            height: 5,
            format: wgpu::TextureFormat::Rgba16Float,
        };
        assert_eq!(key.bytes().unwrap(), 120);
        assert_eq!(TextureKey { format:wgpu::TextureFormat::R32Float,..key }.bytes().unwrap(),60);
        assert!(TextureKey { width:0,format:wgpu::TextureFormat::R32Float,..key }.bytes().is_err());
        assert_eq!(
            TextureKey {
                format: wgpu::TextureFormat::Rg32Float,
                ..key
            }
            .bytes()
            .unwrap(),
            120
        );
        assert_eq!(
            TextureKey {
                format: wgpu::TextureFormat::Rgba8Uint,
                ..key
            }
            .bytes()
            .unwrap(),
            60
        );
        assert!(TextureKey { width: 0, ..key }.bytes().is_err());
        assert!(TextureKey {
            format: wgpu::TextureFormat::R8Unorm,
            ..key
        }
        .bytes()
        .is_err());
        assert!(TextureKey {
            width: u32::MAX,
            height: u32::MAX,
            ..key
        }
        .bytes()
        .is_err());
    }
}
