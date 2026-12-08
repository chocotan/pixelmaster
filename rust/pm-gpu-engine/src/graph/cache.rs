use super::node::{NodeId, NodeKey};
use crate::texture_pool::{PoolTexture, TexturePool};
use std::collections::HashMap;

struct CachedNode {
    key: NodeKey,
    texture: PoolTexture,
    auxiliary: Vec<PoolTexture>,
    used: u64,
}

#[derive(Default)]
pub struct NodeHashCache {
    entries: HashMap<NodeId, CachedNode>,
    tick: u64,
}

impl NodeHashCache {
    pub(crate) fn accepted_keys(&self) -> Vec<NodeKey> {
        let mut keys: Vec<_> = self.entries.values().map(|entry| entry.key).collect();
        keys.sort_by_key(|key| key.node as u8);
        keys
    }
    #[cfg(test)]
    pub(crate) fn snapshot(&self, node: NodeId) -> Option<(NodeKey, wgpu::Texture)> {
        self.entries.get(&node).map(|entry| (entry.key, entry.texture.texture.clone()))
    }
    pub fn get(&mut self, key: NodeKey) -> Option<wgpu::Texture> {
        let entry = self.entries.get_mut(&key.node)?;
        if entry.key != key {
            return None;
        }
        self.tick = self.tick.wrapping_add(1);
        entry.used = self.tick;
        Some(entry.texture.texture.clone())
    }

    pub fn auxiliary(&self, key: NodeKey, index: usize) -> Option<wgpu::Texture> {
        let entry = self.entries.get(&key.node)?;
        (entry.key == key).then_some(())?;
        entry
            .auxiliary
            .get(index)
            .map(|texture| texture.texture.clone())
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
        if let Some(previous) = self.entries.insert(
            key.node,
            CachedNode {
                key,
                texture,
                auxiliary,
                used: self.tick,
            },
        ) {
            pool.recycle(previous.texture);
            for texture in previous.auxiliary {
                pool.recycle(texture);
            }
        }
    }

    pub(crate) fn reclaimable_bytes(&self) -> u64 {
        self.entries.values().map(|entry| {
            entry.texture.bytes + entry.auxiliary.iter().map(|texture| texture.bytes).sum::<u64>()
        }).sum()
    }

    /// Call only between passes, protecting every texture the remaining graph may read.
    pub fn evict_oldest(&mut self, protected: &[NodeId], pool: &mut TexturePool) -> bool {
        let victim = self
            .entries
            .iter()
            .filter(|(id, _)| !protected.contains(id))
            .min_by_key(|(_, entry)| entry.used)
            .map(|(&id, _)| id);
        if let Some(victim) = victim {
            let entry = self.entries.remove(&victim).unwrap();
            pool.discard(entry.texture);
            for texture in entry.auxiliary {
                pool.discard(texture);
            }
            true
        } else {
            false
        }
    }

    pub fn clear(&mut self, pool: &mut TexturePool) {
        for (_, entry) in self.entries.drain() {
            pool.recycle(entry.texture);
            for texture in entry.auxiliary {
                pool.recycle(texture);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
