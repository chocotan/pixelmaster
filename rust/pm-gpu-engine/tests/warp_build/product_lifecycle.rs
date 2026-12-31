use crate::{
    graph::node::NodeId,
    texture_pool::TexturePool,
    uniforms::{
        color::{ColorParams, ColorSidecars},
        denoise::DenoiseParams,
        geometry::GeometryParams,
        tone::ToneParams,
        RenderParams,
    },
    SourceEncoding, WgpuRenderEngine,
};
fn source() -> Vec<u8> {
    (0..16 * 12)
        .flat_map(|i| {
            [
                0.1 + (i % 16) as f32 / 20.,
                0.1 + (i / 16) as f32 / 16.,
                0.25,
                0.5,
            ]
            .into_iter()
            .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect()
}
fn params() -> RenderParams {
    RenderParams {
        geometry: GeometryParams {
            full_size: [16, 12],
            canvas_size: [16, 12],
            ..Default::default()
        },
        tone: ToneParams::default(),
        color: ColorParams::default(),
        denoise: DenoiseParams {
            luminance_amount: 0.,
            chroma_amount: 0.,
            luminance_detail: 50.,
            luminance_contrast: 0.,
            color_detail: 50.,
            color_smoothness: 50.,
            dehaze: 0.,
            tone_high_ev: 0.,
            input_origin: [0; 2],
            padding: [0; 2],
        },
        ..Default::default()
    }
}
#[test]
#[ignore = "selected GPU; product Warp API cache, trim, source reset, budget rollback"]
fn warp_product_transaction_lifecycle_and_dirty_nodes() {
    let engine = WgpuRenderEngine::new().unwrap();
    assert!(engine.set_warp_field(1, 1, &[0., 0.]).is_err());
    assert!(engine.set_geometry_anchors(&[]).is_err());
    engine.inner.lock().unwrap().pool = TexturePool::new(128 * 1024);
    let source = source();
    engine
        .load_source(16, 12, &source, SourceEncoding::LinearSrgb)
        .unwrap();
    engine
        .set_local_mask_bank(2, 2, 68, &[127; 2 * 2 * 68])
        .unwrap();
    let p = params();
    let curves = ColorSidecars::default();
    let baseline = engine.render_adjusted_rgba(&p, &curves).unwrap().rgba;
    engine
        .set_warp_field(2, 2, &[1., 0.5, 1., 0.5, 1., 0.5, 1., 0.5])
        .unwrap();
    let warped = engine.render_adjusted_rgba(&p, &curves).unwrap().rgba;
    assert_ne!(baseline, warped);
    assert!(engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::GeomWarp));
    assert!(!engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::SourcePyramid));
    let mut colored = p.clone();
    colored.color.controls[0] = 15.;
    engine.render_adjusted_rgba(&colored, &curves).unwrap();
    let stats = engine.graph_stats().unwrap();
    assert_eq!(stats.dispatches, 1);
    assert!(stats.dirty.contains(NodeId::ColorGradeFinish));
    let (revision, mask_bytes) = {
        let inner = engine.inner.lock().unwrap();
        (
            inner.sidecars.warp.slot.revision(),
            inner.sidecars.gpu_bytes(),
        )
    };
    for (w, h, xy) in [(0, 1, vec![]), (1, 4097, vec![]), (1, 1, vec![])] {
        assert!(engine.set_warp_field(w, h, &xy).is_err());
    }
    {
        let mut inner = engine.inner.lock().unwrap();
        inner.pool.trim(true);
        let live = inner.pool.allocated_bytes();
        inner.pool.reserve_assets(128 * 1024 - live - 16).unwrap();
    }
    assert!(engine
        .set_warp_field(2, 2, &[0.; 8])
        .unwrap_err()
        .to_string()
        .contains("budget"));
    assert!(engine
        .set_geometry_anchors(&[[[0.; 4]; 64]])
        .unwrap_err()
        .to_string()
        .contains("budget"));
    {
        let mut inner = engine.inner.lock().unwrap();
        assert_eq!(inner.sidecars.warp.slot.revision(), revision);
        assert_eq!(inner.sidecars.gpu_bytes(), mask_bytes);
        inner.pool.reserve_assets(0).unwrap();
    }
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        warped
    );
    engine.trim_vram(true).unwrap();
    assert!(engine
        .inner
        .lock()
        .unwrap()
        .sidecars
        .warp
        .slot
        .texture()
        .is_none());
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        warped
    );
    assert_eq!(
        engine.inner.lock().unwrap().sidecars.warp.slot.revision(),
        revision
    );
    let candidate = vec![0u8; 128 * 128 * 8];
    assert!(engine
        .load_source(128, 128, &candidate, SourceEncoding::LinearSrgb)
        .is_err());
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        warped
    );
    engine
        .set_warp_field(1, 1, &[f32::NAN, f32::INFINITY])
        .unwrap();
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        baseline
    );
    engine.set_geometry_anchors(&[[[0.; 4]; 64]; 9]).unwrap();
    let eight = engine.render_adjusted_rgba(&p, &curves).unwrap().rgba;
    engine.trim_vram(true).unwrap();
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        eight
    );
    engine
        .load_source(16, 12, &source, SourceEncoding::LinearSrgb)
        .unwrap();
    assert!(!engine.has_geometry_sidecar().unwrap());
    assert_eq!(
        engine.render_adjusted_rgba(&p, &curves).unwrap().rgba,
        baseline
    );
    engine.context.check().unwrap();
}
