use super::node::{NodeId, NodeKey};
use crate::texture_pool::{ExternalReservation, PoolTexture, TexturePool};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

/// Qualifies this graph's native node arithmetic only, never a whole-frame fidelity claim.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NodeFidelity {
    GraphNative,
    Feedback,
}
pub use wgpu::TextureFormat as NodeTextureFormat;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NodeRepresentation {
    pub device_id: u64,
    pub device_generation: u64,
    pub format: wgpu::TextureFormat,
    pub fidelity: NodeFidelity,
}

/// The application coordinator uses this owner directly; it must not retain another node cache.
pub trait NodeArtifactOwner {
    type Lease;
    fn representation(&self, key: NodeKey) -> Option<NodeRepresentation>;
    fn acquire_lease(&mut self, key: NodeKey, required: NodeRepresentation) -> Option<Self::Lease>;
    fn allocation_ledger(&self) -> Option<crate::texture_pool::AllocationLedger> {
        None
    }
}

pub trait NodeCacheCoordinator: Send + Sync {
    fn acquire_node(&self, owner: &mut NodeHashCache, key: NodeKey) -> Option<NodeArtifactLease>;
}

struct NodeTextures {
    texture: PoolTexture,
    auxiliary: Vec<PoolTexture>,
    // Transfer of the pool's existing charge, not another reservation.
    accounting: ExternalReservation,
}

/// Pins the immutable pool allocation. A submitted consumer must use `retain_until_completed`.
#[derive(Clone)]
pub struct NodeArtifactLease {
    textures: Arc<NodeTextures>,
    pub key: NodeKey,
    pub representation: NodeRepresentation,
    queue: wgpu::Queue,
}
impl NodeArtifactLease {
    pub fn texture(&self) -> &wgpu::Texture {
        &self.textures.texture.texture
    }
    pub fn auxiliary(&self, index: usize) -> Option<&wgpu::Texture> {
        self.textures.auxiliary.get(index).map(|t| &t.texture)
    }
    pub fn resident_bytes(&self) -> u64 {
        self.textures.texture.bytes + self.textures.auxiliary.iter().map(|t| t.bytes).sum::<u64>()
    }
    /// Register after the consumer's submission. Cancellation and owner close cannot release it early.
    pub fn retain_until_completed(self) {
        let queue = self.queue.clone();
        queue.on_submitted_work_done(move || drop(self));
    }
}

struct CachedNode {
    key: NodeKey,
    textures: Arc<NodeTextures>,
    used: u64,
}

pub struct NodeHashCache {
    entries: HashMap<NodeKey, CachedNode>,
    tick: u64,
    device: Option<wgpu::Device>,
    available: bool,
    queue: Option<wgpu::Queue>,
    device_id: u64,
    generation: u64,
    coordinator: Option<Arc<dyn NodeCacheCoordinator>>,
    consumers: Vec<NodeArtifactLease>,
    ledger: Option<crate::texture_pool::AllocationLedger>,
}
static NEXT_DEVICE_OWNER: AtomicU64 = AtomicU64::new(1);
impl Default for NodeHashCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            tick: 0,
            device: None,
            available: false,
            queue: None,
            device_id: NEXT_DEVICE_OWNER
                .try_update(Ordering::AcqRel, Ordering::Acquire, |id| id.checked_add(1))
                .expect("GPU owner identity exhausted"),
            generation: 1,
            coordinator: None,
            consumers: Vec::new(),
            ledger: None,
        }
    }
}
impl NodeHashCache {
    pub fn set_coordinator(&mut self, coordinator: Option<Arc<dyn NodeCacheCoordinator>>) {
        self.coordinator = coordinator;
    }
    /// Called with the actual device, including standalone RenderGraph users.
    pub fn bind_device(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
    ) {
        if self.device.as_ref().is_some_and(|old| old != device) {
            self.invalidate_device(pool);
            if let Some(old) = &self.device {
                old.poll(wgpu::Maintain::Wait);
            }
            pool.trim(true);
        }
        self.device = Some(device.clone());
        self.available = true;
        self.queue = Some(queue.clone());
        self.ledger = Some(pool.allocation_ledger());
    }
    /// Invalidate future acquisitions; existing consumers retain their resources and budget.
    pub fn invalidate_device(&mut self, pool: &mut TexturePool) {
        self.submitted();
        for (_, entry) in self.entries.drain() {
            Self::release(entry, pool, true);
        }
        self.available = false;
        self.generation = self
            .generation
            .checked_add(1)
            .expect("GPU owner generation exhausted");
    }
    pub fn representation(&self, key: NodeKey) -> Option<NodeRepresentation> {
        if !self.available {
            return None;
        }
        let device = self.device.as_ref()?;
        let entry = self.entries.get(&key)?;
        if &entry.textures.texture.device != device
            || entry.textures.auxiliary.iter().any(|t| &t.device != device)
        {
            return None;
        }
        Some(NodeRepresentation {
            device_id: self.device_id,
            device_generation: self.generation,
            format: entry.textures.texture.key.format,
            fidelity: NodeFidelity::GraphNative,
        })
    }
    /// Real miss on stale device/generation/format; no Host substitution.
    pub fn acquire_lease(
        &mut self,
        key: NodeKey,
        required: NodeRepresentation,
    ) -> Option<NodeArtifactLease> {
        if self.representation(key)? != required {
            return None;
        }
        let entry = self.entries.get_mut(&key)?;
        self.tick = self.tick.wrapping_add(1);
        entry.used = self.tick;
        Some(NodeArtifactLease {
            textures: entry.textures.clone(),
            key,
            representation: required,
            queue: self.queue.clone()?,
        })
    }
    fn node_slot_cap(node: NodeId) -> usize {
        match node {
            NodeId::SourcePyramid => 3,
            _ => 8,
        }
    }
    pub(crate) fn accepted_keys(&self) -> Vec<NodeKey> {
        let mut keys: Vec<_> = self.entries.values().map(|entry| entry.key).collect();
        keys.sort_by_key(|key| {
            (
                key.node as u8,
                key.roi.mip,
                key.roi.origin_x,
                key.roi.origin_y,
                key.roi.width,
                key.roi.height,
            )
        });
        keys
    }
    #[cfg(test)]
    pub(crate) fn snapshot(&self, node: NodeId) -> Option<(NodeKey, wgpu::Texture)> {
        self.entries
            .iter()
            .filter(|(k, _)| k.node == node)
            .max_by_key(|(_, entry)| entry.used)
            .map(|(_, entry)| (entry.key, entry.textures.texture.texture.clone()))
    }
    pub fn get(&mut self, key: NodeKey) -> Option<wgpu::Texture> {
        // All production graph lookups use the registered application's resource coordinator.
        if let Some(coordinator) = self.coordinator.clone() {
            let lease = coordinator.acquire_node(self, key)?;
            let texture = lease.texture().clone();
            if !self
                .consumers
                .iter()
                .any(|pin| Arc::ptr_eq(&pin.textures, &lease.textures))
            {
                self.consumers.push(lease);
            }
            return Some(texture);
        }
        let entry = self.entries.get_mut(&key)?;
        self.tick = self.tick.wrapping_add(1);
        entry.used = self.tick;
        Some(entry.textures.texture.texture.clone())
    }
    pub fn auxiliary(&self, key: NodeKey, index: usize) -> Option<wgpu::Texture> {
        self.entries
            .get(&key)?
            .textures
            .auxiliary
            .get(index)
            .map(|t| t.texture.clone())
    }
    pub fn insert(&mut self, key: NodeKey, texture: PoolTexture, pool: &mut TexturePool) {
        self.insert_bundle(key, texture, Vec::new(), pool);
    }
    pub fn insert_bundle(
        &mut self,
        key: NodeKey,
        texture: PoolTexture,
        auxiliary: Vec<PoolTexture>,
        pool: &mut TexturePool,
    ) {
        self.tick = self.tick.wrapping_add(1);
        self.submitted();
        let bytes = texture.bytes + auxiliary.iter().map(|t| t.bytes).sum::<u64>();
        let textures = Arc::new(NodeTextures {
            texture,
            auxiliary,
            accounting: pool.retain_allocation(bytes),
        });
        if let Some(queue) = &self.queue {
            let producer = textures.clone();
            queue.on_submitted_work_done(move || drop(producer));
        }
        if let Some(previous) = self.entries.insert(
            key,
            CachedNode {
                key,
                textures,
                used: self.tick,
            },
        ) {
            Self::release(previous, pool, false);
        } else {
            let cap = Self::node_slot_cap(key.node);
            while self.entries.keys().filter(|k| k.node == key.node).count() > cap {
                let victim = self
                    .entries
                    .iter()
                    .filter(|(k, _)| k.node == key.node && **k != key)
                    .min_by_key(|(_, e)| e.used)
                    .map(|(&k, _)| k);
                let Some(victim) = victim else {
                    break;
                };
                Self::release(self.entries.remove(&victim).unwrap(), pool, false);
            }
        }
    }
    fn release(entry: CachedNode, pool: &mut TexturePool, discard: bool) {
        if let Ok(textures) = Arc::try_unwrap(entry.textures) {
            if !pool.owns_allocation(&textures.accounting) {
                return;
            }
            let NodeTextures {
                texture,
                auxiliary,
                accounting,
            } = textures;
            pool.return_allocation(accounting);
            if discard {
                pool.discard(texture);
            } else {
                pool.recycle(texture);
            }
            for texture in auxiliary {
                if discard {
                    pool.discard(texture);
                } else {
                    pool.recycle(texture);
                }
            }
        }
        // An external/fence lease owns the allocation and charge until the last reference drops.
    }
    pub(crate) fn reclaimable_bytes(&self) -> u64 {
        if let Some(device) = &self.device {
            device.poll(wgpu::Maintain::Poll);
        }
        self.entries
            .values()
            .filter(|e| Arc::strong_count(&e.textures) == 1)
            .map(|e| {
                e.textures.texture.bytes + e.textures.auxiliary.iter().map(|t| t.bytes).sum::<u64>()
            })
            .sum()
    }
    /// Call only between passes, protecting every active texture the remaining graph needs.
    pub fn evict_oldest(&mut self, protected: &[NodeId], pool: &mut TexturePool) -> bool {
        if let Some(device) = &self.device {
            device.poll(wgpu::Maintain::Poll);
        }
        let evictable = |entry: &&CachedNode| Arc::strong_count(&entry.textures) == 1;
        let victim = self
            .entries
            .iter()
            .filter(|(k, e)| !protected.contains(&k.node) && evictable(e))
            .min_by_key(|(_, e)| e.used)
            .map(|(&k, _)| k)
            .or_else(|| {
                self.entries
                    .iter()
                    .filter(|(k, e)| {
                        evictable(e) && self.entries.keys().filter(|o| o.node == k.node).count() > 1
                    })
                    .min_by_key(|(_, e)| e.used)
                    .map(|(&k, _)| k)
            });
        if let Some(victim) = victim {
            Self::release(self.entries.remove(&victim).unwrap(), pool, true);
            true
        } else {
            false
        }
    }
    /// Call after submitting consumer commands, or after abandoning their encoder.
    pub fn submitted(&mut self) {
        if self.consumers.is_empty() {
            return;
        }
        let consumers = std::mem::take(&mut self.consumers);
        if let Some(queue) = &self.queue {
            queue.on_submitted_work_done(move || drop(consumers));
        }
    }
    pub fn clear(&mut self, pool: &mut TexturePool) {
        self.submitted();
        for (_, entry) in self.entries.drain() {
            Self::release(entry, pool, false);
        }
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
impl NodeArtifactOwner for NodeHashCache {
    type Lease = NodeArtifactLease;
    fn representation(&self, key: NodeKey) -> Option<NodeRepresentation> {
        NodeHashCache::representation(self, key)
    }
    fn acquire_lease(&mut self, key: NodeKey, required: NodeRepresentation) -> Option<Self::Lease> {
        NodeHashCache::acquire_lease(self, key, required)
    }
    fn allocation_ledger(&self) -> Option<crate::texture_pool::AllocationLedger> {
        self.ledger.clone()
    }
}
impl Drop for NodeHashCache {
    fn drop(&mut self) {
        self.submitted();
        // Finish registered callbacks before dropping the last device/queue owner.
        if let Some(device) = &self.device {
            device.poll(wgpu::Maintain::Wait);
        }
    }
}

#[cfg(test)]
mod lease_tests {
    use super::super::node::NodeRoi;
    use super::*;
    use crate::{texture_pool::TextureKey, GpuContext};

    #[test]
    #[ignore = "parent runs on explicitly selected GPU1; 4x4 RGBA8 real lease/fence verification"]
    fn actual_owner_lease_survives_reset_and_copy_until_its_own_queue_finishes() {
        let ctx = GpuContext::new().unwrap();
        let mut pool = TexturePool::new(256);
        let mut cache = NodeHashCache::default();
        cache.bind_device(&ctx.device, &ctx.queue, &mut pool);
        let texture_key = TextureKey {
            width: 4,
            height: 4,
            format: wgpu::TextureFormat::Rgba8Unorm,
        };
        let texture = pool.acquire(&ctx.device, texture_key).unwrap();
        ctx.queue.write_texture(
            texture.texture.as_image_copy(),
            &[123; 64],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(4),
            },
            wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit([]);
        let key = NodeKey {
            node: NodeId::GeomWarp,
            upstream: 1,
            parameters: 2,
            sidecars: 0,
            roi: NodeRoi {
                width: 4,
                height: 4,
                canvas_width: 4,
                canvas_height: 4,
                ..Default::default()
            },
        };
        cache.insert(key, texture, &mut pool);
        ctx.device.poll(wgpu::Maintain::Wait);
        let original = cache.representation(key).unwrap();
        let lease = cache.acquire_lease(key, original).unwrap();
        assert_eq!(lease.resident_bytes(), 64);
        assert!(!cache.evict_oldest(&[], &mut pool));
        cache.invalidate_device(&mut pool);
        assert!(cache.acquire_lease(key, original).is_none());
        assert_eq!(pool.allocated_bytes(), 64);
        let output = pool.acquire(&ctx.device, texture_key).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(
            lease.texture().as_image_copy(),
            output.texture.as_image_copy(),
            wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit([encoder.finish()]);
        lease.retain_until_completed();
        ctx.device.poll(wgpu::Maintain::Wait);
        assert_eq!(
            pool.allocated_bytes(),
            64,
            "only the copy target remains charged"
        );
        let mut staging = crate::staging_ring::StagingRing::default();
        let bytes = staging
            .read_rgba(
                &ctx.device,
                &ctx.queue,
                ctx.device.create_command_encoder(&Default::default()),
                &output.texture,
                4,
                4,
            )
            .unwrap();
        assert_eq!(bytes, [123; 64]);
        cache.bind_device(&ctx.device, &ctx.queue, &mut pool);
        let new = pool.acquire(&ctx.device, texture_key).unwrap();
        cache.insert(key, new, &mut pool);
        assert_ne!(
            cache.representation(key).unwrap().device_generation,
            original.device_generation
        );
        assert!(cache.acquire_lease(key, original).is_none());
        ctx.device.poll(wgpu::Maintain::Wait);
        cache.clear(&mut pool);
        pool.trim(true);
        pool.discard(output);
        assert_eq!(pool.allocated_bytes(), 0);
        ctx.check().unwrap();
    }
}
