use anyhow::{bail, ensure, Result};
use pm_render_contract::gpu_budget::{lookup_gpu_budget, GpuBudgetCoordinator, GpuOwnerFootprint};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub const DEFAULT_TEXTURE_BUDGET: u64 = 384 * 1024 * 1024;
/// Retained idle textures only; interactive frames may use more than this.
pub const DEFAULT_TEXTURE_CACHE_BYTES: u64 = 384 * 1024 * 1024;
// Only at phase boundaries: keep up to three 2048² RGBA16F preview surfaces.
pub(crate) const MAX_PREVIEW_RESOURCE_BYTES: u64 = 32 * 1024 * 1024;
const SOFT_IDLE_BYTES: u64 = 3 * MAX_PREVIEW_RESOURCE_BYTES;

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
            wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::Rgba32Uint => 16,
            other => bail!("unsupported pool texture format: {other:?}"),
        };
        u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|pixels| pixels.checked_mul(pixel_bytes))
            .ok_or_else(|| anyhow::anyhow!("texture byte size overflow"))
    }
}

pub struct PoolBuffer {
    pub buffer: wgpu::Buffer,
    device: wgpu::Device,
    bytes: u64,
    pending: Pending,
}

pub struct PoolTexture {
    pub texture: wgpu::Texture,
    pub(crate) device: wgpu::Device,
    pub key: TextureKey,
    pub(crate) bytes: u64,
    pending: Pending,
}

/// Counts live/idle textures, staging and independently owned external work.
pub struct TexturePool {
    budget: Arc<Mutex<PoolAccount>>,
    staging_bytes: u64,
    assets_bytes: u64,
    pipeline_bytes: u64,
    sidecar_bytes: u64,
    idle: Vec<PoolTexture>,
    idle_buffers: Vec<PoolBuffer>,
    cache_bytes: u64,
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

// A late fence must not settle bytes reserved after the last whole-pool submission.
#[derive(Default)]
struct Pending {
    epoch: u64,
    bytes: u64,
}

impl Pending {
    fn take(&mut self, epoch: u64, limit: u64) -> u64 {
        if self.epoch != epoch { return 0; }
        let delta = self.bytes.min(limit);
        self.bytes -= delta;
        delta
    }
}

// A fence or external artifact can outlive the renderer. Its charge must follow
// this account, not the lifetime of WgpuRenderEngine or a snapshot in the SDK.
struct PoolAccount {
    local: Budget,
    owner: GpuOwnerFootprint,
    device_key: Option<String>,
    auto_lookup: bool,
    coordinator: Option<Arc<dyn GpuBudgetCoordinator>>,
    eviction_hook: Option<Arc<dyn Fn() -> usize + Send + Sync>>,
    epoch: u64,
    // Total outstanding; aggregate and retained are subsets, never additional charges.
    pending_bytes: u64,
    aggregate_pending: u64,
    retained_pending: u64,
    retained: u64,
    uploads: u64,
}

impl PoolAccount {
    fn publish(&mut self) -> Result<()> {
        self.owner.wgpu_working_set_bytes = self.local.allocated
            - self.owner.wgpu_idle_pool_bytes - self.owner.pipeline_build_bytes - self.owner.staging_bytes;
        debug_assert_eq!(self.owner.total_bytes(), self.local.allocated);
        debug_assert!(self.retained_pending <= self.pending_bytes && self.pending_bytes <= self.local.allocated);
        if let Some(coord) = &self.coordinator {
            coord.try_update_wgpu_pool_with_pending(&self.owner, Some(self.pending_bytes))
                .map_err(anyhow::Error::msg)?;
        }
        Ok(())
    }

    fn reserve(&mut self, bytes: u64) -> Result<()> {
        if bytes == 0 { return Ok(()); }
        let peak = self.local.peak;
        self.local.reserve(bytes)?;
        self.pending_bytes += bytes;
        let binding = self.auto_lookup && self.coordinator.is_none();
        if binding {
            self.coordinator = self.device_key.as_deref().and_then(|key| {
                lookup_gpu_budget(key).filter(|coord| coord.device_key().canonical_uuid_or_key() == key)
            });
            if let (Some(coord), Some(hook)) = (&self.coordinator, &self.eviction_hook) {
                coord.register_engine_eviction_hook(&self.owner.owner_id, Arc::clone(hook));
            }
        }
        if let Err(error) = self.publish() {
            self.local.release(bytes);
            self.pending_bytes -= bytes;
            self.local.peak = peak;
            self.owner.wgpu_working_set_bytes -= bytes;
            if binding {
                if let Some(coord) = self.coordinator.take() {
                    coord.unregister_engine_eviction_hook(&self.owner.owner_id);
                }
            }
            return Err(error);
        }
        self.aggregate_pending += bytes;
        Ok(())
    }

    fn release(&mut self, bytes: u64, pending: u64) {
        self.local.release(bytes);
        self.pending_bytes = (self.pending_bytes - pending).min(self.local.allocated);
        self.publish().expect("GPU pool release cannot require admission");
    }
}

impl Drop for PoolAccount {
    fn drop(&mut self) {
        if let Some(coord) = &self.coordinator {
            coord.unregister_engine_eviction_hook(&self.owner.owner_id);
            coord.release_owner(&self.owner.owner_id);
        }
    }
}

impl Drop for TexturePool {
    fn drop(&mut self) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        account.owner.wgpu_idle_pool_bytes = 0;
        account.owner.pipeline_build_bytes = 0;
        account.owner.staging_bytes = account.uploads;
        let owned = account.local.allocated - account.retained;
        let pending = account.pending_bytes - account.retained_pending;
        account.release(owned, pending);
    }
}

/// A charge on the SAME pool. Dropping it releases only this reservation, even
/// after concurrent source replacement, trimming or another reservation.
pub struct ExternalReservation {
    budget: Arc<Mutex<PoolAccount>>,
    bytes: u64,
    upload: bool,
    pending: Pending,
}
impl Drop for ExternalReservation {
    fn drop(&mut self) {
        if self.bytes == 0 { return; }
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        account.retained -= self.bytes;
        if self.upload {
            account.uploads -= self.bytes;
            account.owner.staging_bytes -= self.bytes;
        }
        let pending = self.pending.take(account.epoch, self.bytes);
        account.retained_pending -= pending;
        account.release(self.bytes, pending);
    }
}

/// Read-only weak view of the original physical pool accounting; never another charge.
#[derive(Clone)]
pub struct AllocationLedger(Weak<Mutex<PoolAccount>>);
impl AllocationLedger {
    pub fn owner_id(&self) -> usize { self.0.as_ptr() as usize }
    pub fn resident_bytes(&self) -> Option<u64> {
        let budget = self.0.upgrade()?;
        let bytes = budget.lock().unwrap_or_else(|p| p.into_inner()).local.allocated;
        Some(bytes)
    }
}

impl TexturePool {
    pub(crate) fn bind_device_budget(&mut self, key: String) -> Result<()> {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        ensure!(account.device_key.as_ref().is_none_or(|old| old == &key),
            "GPU pool belongs to another device");
        account.device_key = Some(key);
        Ok(())
    }

    pub(crate) fn set_budget(&self, coordinator: Option<Arc<dyn GpuBudgetCoordinator>>) -> Result<()> {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(next) = &coordinator {
            let key = next.device_key().canonical_uuid_or_key();
            ensure!(account.device_key.as_ref().is_none_or(|old| old == &key),
                "GPU budget belongs to another device");
            if account.coordinator.as_ref().is_some_and(|old| Arc::ptr_eq(old, next)) { return Ok(()); }
            next.try_update_wgpu_pool_with_pending(&account.owner, Some(account.pending_bytes))
                .map_err(anyhow::Error::msg)?;
            account.device_key = Some(key);
        }
        if let Some(previous) = account.coordinator.take() {
            previous.unregister_engine_eviction_hook(&account.owner.owner_id);
            previous.release_owner(&account.owner.owner_id);
        }
        if let (Some(next), Some(hook)) = (&coordinator, &account.eviction_hook) {
            next.register_engine_eviction_hook(&account.owner.owner_id, Arc::clone(hook));
        }
        account.coordinator = coordinator;
        account.auto_lookup = false;
        Ok(())
    }

    /// Install a non-blocking eviction hook for this pool's owning engine. Automatically
    /// registered whenever a `GpuBudgetCoordinator` is bound (explicitly or via lazy lookup).
    pub(crate) fn set_eviction_hook(&self, hook: Arc<dyn Fn() -> usize + Send + Sync>) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(coord) = &account.coordinator {
            coord.register_engine_eviction_hook(&account.owner.owner_id, Arc::clone(&hook));
        }
        account.eviction_hook = Some(hook);
    }

    pub(crate) fn is_pressure_or_export_active(&self) -> bool {
        let coord = {
            let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
            if account.coordinator.is_none() && account.auto_lookup {
                if let Some(key) = account.device_key.as_deref() {
                    if let Some(found) = lookup_gpu_budget(key)
                        .filter(|c| c.device_key().canonical_uuid_or_key() == key)
                    {
                        if let Some(hook) = &account.eviction_hook {
                            found.register_engine_eviction_hook(
                                &account.owner.owner_id,
                                Arc::clone(hook),
                            );
                        }
                        account.coordinator = Some(found);
                    }
                }
            }
            account.coordinator.clone()
        };
        coord.is_some_and(|c| c.export_active() || c.pressure_trim_requested())
    }

    /// True when an active export is running under tight VRAM (`proactive_evict == true`),
    /// signaling `load_source` to skip uploading preview-only GPU source mips that bounded
    /// tiled export does not read.
    pub(crate) fn should_defer_preview_mips(&self) -> bool {
        let coord = {
            let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
            if account.coordinator.is_none() && account.auto_lookup {
                if let Some(key) = account.device_key.as_deref() {
                    if let Some(found) = lookup_gpu_budget(key)
                        .filter(|c| c.device_key().canonical_uuid_or_key() == key)
                    {
                        if let Some(hook) = &account.eviction_hook {
                            found.register_engine_eviction_hook(
                                &account.owner.owner_id,
                                Arc::clone(hook),
                            );
                        }
                        account.coordinator = Some(found);
                    }
                }
            }
            account.coordinator.clone()
        };
        coord.is_some_and(|c| c.export_active() && c.export_vram_plan().proactive_evict)
    }

    pub(crate) fn owner_id(&self) -> String {
        self.budget
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .owner
            .owner_id
            .clone()
    }

    pub(crate) fn confirm_allocations(&self) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        account.epoch += 1;
        account.pending_bytes = 0;
        account.aggregate_pending = 0;
        account.retained_pending = 0;
        if let Some(coord) = &account.coordinator {
            coord.confirm_wgpu_pool(&account.owner.owner_id);
        }
    }

    fn confirm_created(&self, pending: &mut Pending, bytes: u64) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        let delta = pending.take(account.epoch, bytes);
        if delta != 0 {
            account.pending_bytes -= delta;
            account
                .publish()
                .expect("confirming created GPU allocation cannot require admission");
        }
    }

    pub(crate) fn confirm_upload(&self, textures: &mut [PoolTexture], transfers: &mut [ExternalReservation]) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        let mut delta = 0;
        for transfer in transfers {
            debug_assert!(self.owns_allocation(transfer));
            delta += transfer.pending.take(account.epoch, transfer.bytes);
        }
        account.retained_pending -= delta;
        for texture in textures {
            delta += texture.pending.take(account.epoch, texture.bytes);
        }
        if delta != 0 {
            account.pending_bytes -= delta;
            account.publish().expect("confirming GPU uploads cannot require admission");
        }
    }

    pub fn allocation_ledger(&self) -> AllocationLedger { AllocationLedger(Arc::downgrade(&self.budget)) }
    fn available_bytes(&self) -> u64 {
        let budget = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        budget.local.limit - budget.local.allocated
    }
    fn reserve_bytes(&self, bytes: u64) -> Result<()> {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).reserve(bytes)
    }
    fn release_bytes(&self, bytes: u64) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        let pending = bytes.min(account.aggregate_pending);
        account.aggregate_pending -= pending;
        account.release(bytes, pending);
    }
    fn grow(&mut self, bytes: u64) -> Result<()> {
        match self.reserve_bytes(bytes) {
            Err(_) if !self.idle.is_empty() || !self.idle_buffers.is_empty() => {
                self.trim(true);
                self.reserve_bytes(bytes)
            }
            result => result,
        }
    }

    fn grow_tracked(&mut self, bytes: u64) -> Result<Pending> {
        self.grow(bytes)?;
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        account.aggregate_pending -= bytes;
        Ok(Pending { epoch: account.epoch, bytes })
    }

    fn classify(&self) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        account.owner.wgpu_idle_pool_bytes = self.idle_cache_bytes();
        account.owner.staging_bytes = self.staging_bytes + account.uploads;
        account.owner.pipeline_build_bytes = self.pipeline_bytes;
        account.publish().expect("reclassifying existing GPU bytes cannot require admission");
    }
    /// Move an already charged allocation to an immutable owner; no new bytes are reserved.
    pub(crate) fn retain_allocation(&self, bytes: u64) -> ExternalReservation {
        self.retain_charge(bytes, Pending::default())
    }
    fn retain_charge(&self, bytes: u64, pending: Pending) -> ExternalReservation {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        account.retained += bytes;
        account.retained_pending += pending.bytes;
        ExternalReservation { budget: self.budget.clone(), bytes, upload: false, pending }
    }
    pub(crate) fn owns_allocation(&self, reservation: &ExternalReservation) -> bool {
        Arc::ptr_eq(&self.budget, &reservation.budget)
    }
    pub(crate) fn return_allocation(&self, mut reservation: ExternalReservation) {
        assert!(Arc::ptr_eq(&self.budget, &reservation.budget), "foreign GPU allocation owner");
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        account.retained -= reservation.bytes;
        let pending = reservation.pending.take(account.epoch, reservation.bytes);
        account.retained_pending -= pending;
        reservation.bytes = 0;
    }
    pub fn reserve_external(&mut self, bytes: u64) -> Result<ExternalReservation> {
        let pending = self.grow_tracked(bytes)?;
        Ok(self.retain_charge(bytes, pending))
    }
    pub(crate) fn reserve_transfer(&mut self, bytes: u64) -> Result<ExternalReservation> {
        let mut charge = self.reserve_external(bytes)?;
        charge.upload = true;
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).uploads += bytes;
        self.classify();
        Ok(charge)
    }
    /// Resize one owner's charge without overwriting another registry's reservation.
    pub fn resize_external(&mut self,reservation:&mut ExternalReservation,bytes:u64)->Result<()> {
        ensure!(Arc::ptr_eq(&self.budget,&reservation.budget),"external reservation belongs to another pool");
        ensure!(!reservation.upload, "in-flight upload cannot be resized");
        if bytes == reservation.bytes { return Ok(()); }
        let growth = bytes.saturating_sub(reservation.bytes);
        if growth > 0 { self.grow(growth)?; }
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        if growth > 0 {
            account.aggregate_pending -= growth;
            account.retained_pending += growth;
            let pending = reservation.pending.take(account.epoch, reservation.bytes);
            reservation.pending = Pending { epoch: account.epoch, bytes: pending + growth };
        } else {
            let shrink = reservation.bytes - bytes;
            let pending = reservation.pending.take(account.epoch, shrink);
            account.retained_pending -= pending;
            account.release(shrink, pending);
        }
        account.retained = account.retained - reservation.bytes + bytes;
        reservation.bytes = bytes;
        Ok(())
    }
    pub fn new(budget_bytes: u64) -> Self {
        static NEXT_POOL: AtomicU64 = AtomicU64::new(1);
        Self {
            budget: Arc::new(Mutex::new(PoolAccount {
                local: Budget { limit: budget_bytes, allocated: 0, peak: 0 },
                owner: GpuOwnerFootprint {
                    owner_id: format!("wgpu:{}", NEXT_POOL.fetch_add(1, Ordering::Relaxed)),
                    ..Default::default()
                },
                device_key: None,
                auto_lookup: true,
                coordinator: None,
                eviction_hook: None,
                epoch: 0,
                pending_bytes: 0,
                aggregate_pending: 0,
                retained_pending: 0,
                retained: 0,
                uploads: 0,
            })),
            staging_bytes: 0,
            assets_bytes: 0,
            pipeline_bytes: 0,
            sidecar_bytes: 0,
            idle: Vec::new(),
            idle_buffers: Vec::new(),
            cache_bytes: budget_bytes,
            allocations: 0,
            reuses: 0,
        }
    }

    /// Bound reusable idle storage without rejecting a frame's live working set.
    pub fn with_cache_budget(cache_bytes: u64) -> Self {
        let mut pool = Self::new(u64::MAX);
        pool.cache_bytes = cache_bytes;
        pool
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
            texture.device == *device && texture.key == key && texture.texture.depth_or_array_layers() == layers
        }) {
            self.reuses += 1;
            let texture = self.idle.swap_remove(index);
            self.classify();
            return Ok(texture);
        }
        let mut pending = self.grow_tracked(bytes)?;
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
        // `device.create_texture` synchronously commits the physical GPU allocation in the
        // graphics driver (immediately visible in NVML `physical_free`). Clear this texture's
        // pending-physical marker so subsequent textures in the same pass do not double-count
        // already-committed VRAM against freshly sampled NVML free memory.
        self.confirm_created(&mut pending, bytes);
        self.allocations += 1;
        Ok(PoolTexture {
            texture,
            device: device.clone(),
            key,
            bytes,
            pending,
        })
    }

    /// Borrow a storage buffer from the same physical budget as textures and staging.
    pub fn acquire_buffer(&mut self, device: &wgpu::Device, bytes: u64) -> Result<PoolBuffer> {
        ensure!(bytes > 0 && bytes <= device.limits().max_buffer_size, "invalid pooled buffer size");
        if let Some(index) = self.idle_buffers.iter().position(|b| b.device == *device && b.bytes == bytes) {
            self.reuses += 1;
            let buffer = self.idle_buffers.swap_remove(index);
            self.classify();
            return Ok(buffer);
        }
        let mut pending = self.grow_tracked(bytes)?;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("PixelMaster pooled storage"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.confirm_created(&mut pending, bytes);
        self.allocations += 1;
        Ok(PoolBuffer { bytes, pending, device: device.clone(), buffer })
    }
    pub fn recycle_buffer(&mut self, buffer: PoolBuffer) {
        self.idle_buffers.push(buffer);
        self.trim_idle_cache();
    }

    pub fn recycle(&mut self, texture: PoolTexture) {
        self.idle.push(texture);
        self.trim_idle_cache();
    }
    fn trim_idle_cache(&mut self) {
        let mut idle_bytes:u64=self.idle.iter().map(|t|t.bytes).sum::<u64>()+self.idle_buffers.iter().map(|b|b.bytes).sum::<u64>();
        while idle_bytes>self.cache_bytes {
            if !self.idle.is_empty() {
                let texture=self.idle.remove(0);idle_bytes-=texture.bytes;
                self.classify();
                self.discard(texture);
            } else {
                let buffer=self.idle_buffers.remove(0);idle_bytes-=buffer.bytes;
                self.classify();
                self.discard_buffer(buffer);
            }
        }
        self.classify();
    }

    fn release_tracked(&self, bytes: u64, mut pending: Pending) {
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        let delta = pending.take(account.epoch, bytes);
        account.release(bytes, delta);
    }

    fn discard_buffer(&self, buffer: PoolBuffer) {
        self.release_tracked(buffer.bytes, buffer.pending);
        buffer.buffer.destroy();
    }

    pub fn discard(&mut self, texture: PoolTexture) {
        self.release_tracked(texture.bytes, texture.pending);
        texture.texture.destroy();
    }

    pub fn trim(&mut self, aggressive: bool) {
        let mut idle = self.idle_cache_bytes();
        if !aggressive {
            self.idle.sort_unstable_by_key(|t| t.bytes);
            self.idle_buffers.sort_unstable_by_key(|b| b.bytes);
        }
        while idle > 0 {
            let texture_bytes = self.idle.last().map_or(0, |t| t.bytes);
            let buffer_bytes = self.idle_buffers.last().map_or(0, |b| b.bytes);
            let largest = texture_bytes.max(buffer_bytes);
            if !aggressive && idle <= SOFT_IDLE_BYTES && largest <= MAX_PREVIEW_RESOURCE_BYTES {
                break;
            }
            idle -= largest;
            if texture_bytes > buffer_bytes {
                let texture = self.idle.pop().unwrap();
                self.classify();
                self.discard(texture);
            } else {
                let buffer = self.idle_buffers.pop().unwrap();
                self.classify();
                self.discard_buffer(buffer);
            }
        }
    }

    /// Reserve the ring's projected *total* capacity before creating any buffer.
    pub fn reserve_staging(&mut self, total: u64) -> Result<()> {
        let old = self.staging_bytes;
        if total > old { self.grow(total - old)?; }
        self.staging_bytes = total;
        self.classify();
        if total < old { self.release_bytes(old - total); }
        Ok(())
    }

    pub fn reserve_assets(&mut self, total: u64) -> Result<()> {
        self.resize_reservation(self.assets_bytes, total)?;
        self.assets_bytes = total;
        Ok(())
    }

    pub fn reserve_pipeline_assets(&mut self, total: u64) -> Result<()> {
        let old = self.pipeline_bytes;
        if total > old { self.grow(total - old)?; }
        self.pipeline_bytes = total;
        self.classify();
        if total < old { self.release_bytes(old - total); }
        Ok(())
    }

    /// Incrementally reserve pipeline asset bytes without clobbering concurrent reservations (`P0-3`).
    pub fn reserve_pipeline_asset_delta(&mut self, delta: u64) -> Result<()> {
        let target = self
            .pipeline_bytes
            .checked_add(delta)
            .ok_or_else(|| anyhow::anyhow!("pipeline asset reservation overflow"))?;
        self.reserve_pipeline_assets(target)
    }

    /// Roll back only the caller's failed delta without reverting another concurrent owner's reserve.
    pub fn rollback_pipeline_asset_delta(&mut self, delta: u64) {
        let target = self.pipeline_bytes.saturating_sub(delta);
        let _ = self.reserve_pipeline_assets(target);
    }

    pub fn pipeline_asset_bytes(&self) -> u64 {
        self.pipeline_bytes
    }

    pub fn idle_cache_bytes(&self) -> u64 {
        self.idle.iter().map(|t| t.bytes).sum::<u64>()
            + self.idle_buffers.iter().map(|b| b.bytes).sum::<u64>()
    }

    pub fn working_set_bytes(&self) -> u64 {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).owner.wgpu_working_set_bytes
    }

    /// Transfer an existing aggregate charge to its retained resource owner, without reserving twice.
    pub(crate) fn retain_sidecars(&mut self, bytes: u64) -> Result<ExternalReservation> {
        ensure!(bytes <= self.sidecar_bytes, "retained sidecar charge exceeds residency");
        self.sidecar_bytes -= bytes;
        let mut account = self.budget.lock().unwrap_or_else(|p| p.into_inner());
        let pending = Pending { epoch: account.epoch, bytes: bytes.min(account.aggregate_pending) };
        account.aggregate_pending -= pending.bytes;
        drop(account);
        Ok(self.retain_charge(bytes, pending))
    }

    /// Missing bytes after the idle textures that reservation already reclaims.
    pub(crate) fn sidecar_deficit(&self, total: u64) -> u64 {
        let idle: u64 = self.idle.iter().map(|texture| texture.bytes).sum::<u64>()+self.idle_buffers.iter().map(|buffer|buffer.bytes).sum::<u64>();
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
            self.grow(total - current)?;
        } else {
            self.release_bytes(current - total);
        }
        Ok(())
    }

    pub fn peak_allocated_bytes(&self) -> u64 {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).local.peak
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).local.allocated
    }
    /// Budget this pool was created with (`u64::MAX` for the interactive engine pool).
    pub fn limit_bytes(&self) -> u64 {
        self.budget.lock().unwrap_or_else(|p| p.into_inner()).local.limit
    }
    pub(crate) fn debug_stats(&self) -> String {
        let alloc = self.allocated_bytes();
        let idle: u64 = self.idle.iter().map(|t| t.bytes).sum();
        format!(
            "alloc={alloc}, staging={}, assets={}, pipeline={}, sidecar={}, idle={idle}",
            self.staging_bytes, self.assets_bytes, self.pipeline_bytes, self.sidecar_bytes
        )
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
    fn retained_artifact_transfers_one_real_charge_and_outlives_pool_owner() {
        let pool = TexturePool::new(100);
        pool.reserve_bytes(64).unwrap();
        let ledger = pool.allocation_ledger();
        let retained = Arc::new(pool.retain_allocation(64));
        let consumer = retained.clone();
        assert_eq!(ledger.resident_bytes(), Some(64));
        drop(retained);
        drop(pool);
        assert_eq!(ledger.resident_bytes(), Some(64), "the lease still owns the original physical charge");
        drop(consumer);
        assert_eq!(ledger.resident_bytes(), None, "the observer must not retain the allocation owner");
    }

    #[test]
    fn returning_an_unpinned_artifact_to_its_pool_never_charges_twice() {
        let pool = TexturePool::new(100);
        pool.reserve_bytes(64).unwrap();
        let retained = pool.retain_allocation(64);
        assert!(pool.owns_allocation(&retained));
        assert!(!TexturePool::new(100).owns_allocation(&retained));
        pool.return_allocation(retained);
        assert_eq!(pool.allocated_bytes(), 64);
        pool.release_bytes(64);
        assert_eq!(pool.allocated_bytes(), 0);
    }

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
    fn resizing_one_external_owner_preserves_other_charges_and_rejects_foreign_pools() {
        let mut pool=TexturePool::new(100);let mut first=pool.reserve_external(60).unwrap();let second=pool.reserve_external(20).unwrap();
        pool.resize_external(&mut first,80).unwrap();assert_eq!(pool.allocated_bytes(),100);
        assert!(pool.resize_external(&mut first,81).is_err());assert_eq!(pool.allocated_bytes(),100);
        pool.resize_external(&mut first,50).unwrap();assert_eq!(pool.allocated_bytes(),70);
        assert!(TexturePool::new(100).resize_external(&mut first,0).is_err());
        drop(first);assert_eq!(pool.allocated_bytes(),20);drop(second);assert_eq!(pool.allocated_bytes(),0);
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
