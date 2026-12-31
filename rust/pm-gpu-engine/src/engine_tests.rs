use super::*;

fn engine_with_budget(bytes: u64) -> WgpuRenderEngine {
    let engine = WgpuRenderEngine::new().unwrap();
    engine.inner.lock().unwrap().pool = TexturePool::new(bytes);
    engine
}

fn pixels(width: usize, height: usize) -> Vec<u8> {
    [half::f16::from_f32(0.5).to_le_bytes(); 4]
        .concat()
        .repeat(width * height)
}

#[test]
#[ignore = "requires a GPU; verifies tiny integrated allocation failure paths"]
fn failed_source_upload_preserves_old_source_and_pool_count() {
    let engine = engine_with_budget(800);
    engine
        .load_source(1, 1, &pixels(1, 1), SourceEncoding::GammaSrgb)
        .unwrap();
    let identity = engine.source_identity();
    let old_bytes = engine.inner.lock().unwrap().pool.allocated_bytes();
    // 9x9 first proxy fits (648 B), the following 5x5 does not (200 B).
    assert!(engine
        .load_source(9, 9, &pixels(9, 9), SourceEncoding::GammaSrgb)
        .is_err());
    assert_eq!(engine.source_identity(), identity);
    assert_eq!(engine.source_size(), Some((1, 1)));
    assert_eq!(
        engine.inner.lock().unwrap().pool.allocated_bytes(),
        old_bytes
    );
    assert!(engine
        .load_source(0, 1, &[], SourceEncoding::GammaSrgb)
        .is_err());
    assert_eq!(
        engine.inner.lock().unwrap().pool.allocated_bytes(),
        old_bytes
    );
    engine.trim_vram(true).unwrap();
    assert_eq!(engine.inner.lock().unwrap().pool.allocated_bytes(), 0);
    assert_eq!(engine.source_identity(), identity);
    assert_eq!(
        engine.render_preview_rgba(1, 1).unwrap().rgba,
        vec![127, 127, 127, 255]
    );
}

#[test]
#[ignore = "requires a GPU; immutable LUT reservation fails before pipeline construction"]
fn core_immutable_assets_are_reserved_before_allocation() {
    let engine = engine_with_budget(1024);
    engine
        .load_source(1, 1, &pixels(1, 1), SourceEncoding::GammaSrgb)
        .unwrap();
    let before = engine.inner.lock().unwrap().pool.allocated_bytes();
    let source = engine.source_identity();
    let params = crate::uniforms::RenderParams {
        geometry: Default::default(),
        denoise: bytemuck::Zeroable::zeroed(),
        tone: Default::default(),
        color: Default::default(),
        ..Default::default()
    };
    assert!(engine
        .render_adjusted_rgba(&params, &Default::default())
        .is_err());
    let inner = engine.inner.lock().unwrap();
    assert!(inner.core.is_none());
    assert_eq!(inner.pool.pipeline_asset_bytes(), 0);
    assert_eq!(inner.pool.allocated_bytes(), before);
    drop(inner);
    assert_eq!(engine.source_identity(), source);
}

#[test]
#[ignore = "requires a GPU; verifies warm source residency"]
fn repeated_preview_keeps_source_node_and_allocations_stable() {
    let engine = engine_with_budget(64 * 1024);
    engine
        .load_source(17, 9, &pixels(17, 9), SourceEncoding::GammaSrgb)
        .unwrap();
    let first = engine.render_preview_rgba(5, 3).unwrap();
    let allocations = engine.inner.lock().unwrap().pool.allocation_count();
    for _ in 0..4 {
        assert_eq!(engine.render_preview_rgba(5, 3).unwrap().rgba, first.rgba);
        let inner = engine.inner.lock().unwrap();
        assert_eq!(inner.pool.allocation_count(), allocations);
        assert_eq!(inner.graph.cache.len(), 1);
    }
    engine.trim_vram(true).unwrap();
    assert!(engine.inner.lock().unwrap().graph.cache.is_empty());
    assert_eq!(engine.render_preview_rgba(5, 3).unwrap().rgba, first.rgba);
}

#[test]
#[ignore = "requires a GPU; verifies shared texture and two-slot staging cap"]
fn staging_growth_trims_before_allocating_and_never_exceeds_total_budget() {
    let engine = engine_with_budget(1600);
    engine
        .load_source(4, 4, &pixels(4, 4), SourceEncoding::GammaSrgb)
        .unwrap();
    for _ in 0..4 {
        engine.render_preview_rgba(4, 4).unwrap();
        let inner = engine.inner.lock().unwrap();
        // Two retained slots would total 2048 B, so the older slot must be dropped.
        assert_eq!(inner.staging.allocated_bytes(), 1024);
        assert_eq!(inner.pool.allocated_bytes(), 168 + 128 + 64 + 1024);
    }
    // A wider one-row output needs a larger texture but a smaller staging slot.
    // Allocation must evict the old 1024 B ring before rejecting the new texture.
    engine.render_preview_rgba(80, 1).unwrap();
    {
        let inner = engine.inner.lock().unwrap();
        assert_eq!(inner.staging.allocated_bytes(), 512);
        assert_eq!(inner.pool.allocated_bytes(), 168 + 64 + 320 + 512);
    }
    engine.trim_vram(true).unwrap();
    let inner = engine.inner.lock().unwrap();
    assert_eq!(inner.pool.allocated_bytes(), 0);
    assert_eq!(inner.staging.allocated_bytes(), 0);
    drop(inner);

    let engine = engine_with_budget(1024);
    engine
        .load_source(4, 4, &pixels(4, 4), SourceEncoding::GammaSrgb)
        .unwrap();
    let identity = engine.source_identity();
    for _ in 0..2 {
        assert!(engine.render_preview_rgba(4, 4).is_err());
        let inner = engine.inner.lock().unwrap();
        assert_eq!(inner.staging.allocated_bytes(), 0);
        assert_eq!(inner.pool.allocated_bytes(), 168 + 128 + 64);
    }
    assert_eq!(engine.source_identity(), identity);
    engine.trim_vram(true).unwrap();
    assert_eq!(engine.inner.lock().unwrap().pool.allocated_bytes(), 0);
}
