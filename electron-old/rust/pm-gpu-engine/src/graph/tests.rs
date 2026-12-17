use super::*;
use crate::{graph::node::NodeId, GpuContext};

struct CopyNode {
    id: NodeId,
    parameter: [u8; 1],
    identity: bool,
    fail: bool,
}
impl RenderPassNode for CopyNode {
    fn id(&self) -> NodeId {
        self.id
    }
    fn parameters(&self) -> &[u8] {
        &self.parameter
    }
    fn is_identity(&self) -> bool {
        self.identity
    }
    fn output_format(&self) -> wgpu::TextureFormat {
        wgpu::TextureFormat::Rgba8Unorm
    }
    fn encode(
        &self,
        _: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> Result<()> {
        ensure!(!self.fail, "intentional encoding failure");
        encoder.copy_texture_to_texture(
            input.as_image_copy(),
            output.as_image_copy(),
            wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }
}

#[test]
#[ignore = "requires a selected GPU; bundle allocation is 320 bytes"]
fn cached_auxiliary_fields_cannot_outlive_or_mismatch_their_image() {
    let context = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(512);
    let main = pool
        .acquire(
            &context.device,
            TextureKey {
                width: 4,
                height: 4,
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
        )
        .unwrap();
    let aux = pool
        .acquire(
            &context.device,
            TextureKey {
                width: 4,
                height: 4,
                format: wgpu::TextureFormat::Rgba32Float,
            },
        )
        .unwrap();
    let key = NodeKey {
        node: NodeId::GeomWarp,
        upstream: 1,
        parameters: 2,
        sidecars: 3,
        roi: NodeRoi {
            width: 4,
            height: 4,
            canvas_width: 4,
            canvas_height: 4,
            ..Default::default()
        },
    };
    let mut cache = NodeHashCache::default();
    cache.insert_bundle(key, main, vec![aux], &mut pool);
    assert!(cache.get(key).is_some());
    assert!(cache.auxiliary(key, 0).is_some());
    assert!(cache
        .auxiliary(
            NodeKey {
                parameters: 4,
                ..key
            },
            0
        )
        .is_none());
    assert!(cache.auxiliary(key, 1).is_none());
    assert!(!cache.evict_oldest(&[NodeId::GeomWarp], &mut pool));
    assert_eq!(pool.allocated_bytes(), 320);
    assert!(cache.evict_oldest(&[], &mut pool));
    assert_eq!(pool.allocated_bytes(), 0);
    assert!(cache.get(key).is_none());
    assert!(cache.auxiliary(key, 0).is_none());
}

#[test]
#[ignore = "requires a selected GPU; graph uses only 4x4 textures"]
fn graph_cache_bypasses_identity_reuses_ancestors_and_rolls_back_failed_encoders() {
    let context = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(2048);
    let source = pool
        .acquire(
            &context.device,
            TextureKey {
                width: 4,
                height: 4,
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
        )
        .unwrap();
    context.queue.write_texture(
        source.texture.as_image_copy(),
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
    let roi = NodeRoi {
        width: 4,
        height: 4,
        canvas_width: 4,
        canvas_height: 4,
        ..Default::default()
    };
    let root = NodeKey {
        node: NodeId::SourcePyramid,
        upstream: 1,
        parameters: 0,
        sidecars: 0,
        roi,
    };
    let mut graph = RenderGraph::default();
    let first = CopyNode {
        id: NodeId::GeomWarp,
        parameter: [0],
        identity: false,
        fail: false,
    };
    let bypass = CopyNode {
        id: NodeId::DenoiseDehaze,
        parameter: [0],
        identity: true,
        fail: false,
    };
    let mut last = CopyNode {
        id: NodeId::ColorGradeFinish,
        parameter: [0],
        identity: false,
        fail: false,
    };
    let run = |graph: &mut RenderGraph, pool: &mut TexturePool, last: &CopyNode| {
        graph.execute(
            &context.device,
            &context.queue,
            pool,
            &source.texture,
            root,
            roi,
            &[&first, &bypass, last],
        )
    };
    let initial = run(&mut graph, &mut pool, &last).unwrap();
    assert_eq!(
        (
            initial.stats.hits,
            initial.stats.dispatches,
            initial.stats.bypasses
        ),
        (0, 2, 1)
    );
    let allocations = pool.allocation_count();
    let repeated = run(&mut graph, &mut pool, &last).unwrap();
    assert_eq!((repeated.stats.hits, repeated.stats.dispatches), (2, 0));
    assert_eq!(pool.allocation_count(), allocations);
    last.parameter = [1];
    let changed = run(&mut graph, &mut pool, &last).unwrap();
    assert_eq!((changed.stats.hits, changed.stats.dispatches), (1, 1));
    assert!(changed.stats.dirty.contains(NodeId::ColorGradeFinish));
    assert!(!changed.stats.dirty.contains(NodeId::GeomWarp));
    assert_eq!(graph.cache.len(), 2);
    let encoder = context.device.create_command_encoder(&Default::default());
    let pixels = crate::staging_ring::StagingRing::default()
        .read_rgba(
            &context.device,
            &context.queue,
            encoder,
            &changed.texture,
            4,
            4,
        )
        .unwrap();
    assert_eq!(pixels, vec![123; 64]);
    graph.clear(&mut pool);
    pool.trim(true);
    let baseline = pool.allocated_bytes();
    last.fail = true;
    assert!(run(&mut graph, &mut pool, &last).is_err());
    assert!(
        graph.cache.is_empty(),
        "an abandoned encoder cannot populate the cache"
    );
    assert_eq!(pool.allocated_bytes(), baseline);
    last.fail = false;
    assert_eq!(
        run(&mut graph, &mut pool, &last).unwrap().stats.dispatches,
        2
    );
    graph.clear(&mut pool);
    pool.discard(source);
    pool.trim(true);
    context.device.poll(wgpu::Maintain::Wait);
    context.check().unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
}

#[test]
#[ignore = "requires a selected GPU; checks multi-slot cache retention across preview and region"]
fn multi_slot_cache_retains_preview_and_region_and_evicts_older_sibling_under_budget() {
    let context = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(512);
    let mut cache = NodeHashCache::default();
    let mk_tex = |pool: &mut TexturePool| {
        pool.acquire(
            &context.device,
            TextureKey {
                width: 4,
                height: 4,
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
        )
        .unwrap()
    };
    let preview_key = NodeKey {
        node: NodeId::SourcePyramid,
        upstream: 1,
        parameters: 1,
        sidecars: 0,
        roi: NodeRoi {
            width: 4,
            height: 4,
            canvas_width: 8,
            canvas_height: 8,
            mip: 1,
            ..Default::default()
        },
    };
    let region_key = NodeKey {
        roi: NodeRoi {
            mip: 0,
            canvas_width: 16,
            canvas_height: 16,
            ..preview_key.roi
        },
        ..preview_key
    };
    cache.insert(preview_key, mk_tex(&mut pool), &mut pool);
    cache.insert(region_key, mk_tex(&mut pool), &mut pool);
    assert!(cache.get(preview_key).is_some());
    assert!(cache.get(region_key).is_some());
    assert_eq!(cache.snapshot(NodeId::SourcePyramid).unwrap().0, region_key);
    assert!(cache.evict_oldest(&[NodeId::SourcePyramid], &mut pool));
    assert!(cache.get(preview_key).is_none());
    assert!(cache.get(region_key).is_some());
    assert!(!cache.evict_oldest(&[NodeId::SourcePyramid], &mut pool));
    cache.clear(&mut pool);
    pool.trim(true);
    assert_eq!(pool.allocated_bytes(), 0);
}
