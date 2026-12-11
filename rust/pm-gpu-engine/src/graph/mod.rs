pub mod cache;
pub mod node;
#[cfg(test)]
mod tests;

use crate::texture_pool::{PoolTexture, TextureKey, TexturePool};
use anyhow::{ensure, Result};
use cache::NodeHashCache;
use node::{fingerprint, DirtyMask, NodeKey, NodeRoi, RenderPassNode};

#[derive(Clone, Copy, Debug, Default)]
pub struct GraphStats {
    pub hits: u32,
    pub dispatches: u32,
    pub bypasses: u32,
    pub dirty: DirtyMask,
}

pub struct GraphOutput {
    pub texture: wgpu::Texture,
    pub key: NodeKey,
    pub stats: GraphStats,
}

#[derive(Default)]
pub struct RenderGraph {
    pub cache: NodeHashCache,
    pub last_stats: GraphStats,
}

impl RenderGraph {
    pub fn execute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
        source: &wgpu::Texture,
        source_key: NodeKey,
        roi: NodeRoi,
        nodes: &[&dyn RenderPassNode],
    ) -> Result<GraphOutput> {
        self.cache.bind_device(device, queue, pool);
        pm_render_contract::RenderExtent::preview(roi.width, roi.height)?;
        ensure!(
            roi.origin_x
                .checked_add(roi.width)
                .is_some_and(|right| right <= roi.canvas_width)
                && roi
                    .origin_y
                    .checked_add(roi.height)
                    .is_some_and(|bottom| bottom <= roi.canvas_height),
            "graph ROI is outside its canvas"
        );
        let mut previous = source_key.node;
        for node in nodes {
            ensure!(
                (node.id() as u8) > previous as u8,
                "render graph nodes must be unique and topologically ordered"
            );
            previous = node.id();
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("PixelMaster incremental graph"),
        });
        let mut pending: Vec<(NodeKey, PoolTexture)> = Vec::new();
        let mut pinned = vec![source_key.node];
        let mut stats = GraphStats::default();
        let result = (|| {
            let mut input = source.clone();
            let mut upstream = source_key;
            for node in nodes {
                if node.is_identity() {
                    stats.bypasses += 1;
                    continue;
                }
                let key = NodeKey {
                    node: node.id(),
                    upstream: upstream.fingerprint(),
                    parameters: fingerprint(&node.parameters()),
                    sidecars: node.sidecar_hash(),
                    roi,
                };
                if let Some(cached) = self.cache.get(key) {
                    pinned.push(node.id());
                    stats.hits += 1;
                    input = cached;
                } else {
                    let texture_key = TextureKey {
                        width: roi.width,
                        height: roi.height,
                        format: node.output_format(),
                    };
                    let output = loop {
                        match pool.acquire(device, texture_key) {
                            Ok(texture) => break texture,
                            Err(error) => {
                                if !self.cache.evict_oldest(&pinned, pool) {
                                    return Err(error);
                                }
                            }
                        }
                    };
                    let texture = output.texture.clone();
                    pending.push((key, output));
                    node.encode(device, &mut encoder, &input, &texture)?;
                    input = texture;
                    stats.dispatches += 1;
                    stats.dirty.insert(node.id());
                }
                upstream = key;
            }
            Ok((input, upstream))
        })();
        match result {
            Ok((texture, key)) => {
                queue.submit(Some(encoder.finish()));
                self.cache.submitted();
                for (key, texture) in pending {
                    self.cache.insert(key, texture, pool);
                }
                self.last_stats = stats;
                Ok(GraphOutput {
                    texture,
                    key,
                    stats,
                })
            }
            Err(error) => {
                // Never publish outputs whose encoder was abandoned partway through the graph.
                drop(encoder);
                self.cache.submitted();
                for (_, texture) in pending {
                    pool.discard(texture);
                }
                Err(error)
            }
        }
    }

    pub fn clear(&mut self, pool: &mut TexturePool) {
        self.cache.clear(pool);
        self.last_stats = GraphStats::default();
    }
}
