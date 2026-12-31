use crate::{
    texture_pool::TexturePool,
    uniforms::{
        color::{ColorParams, ColorSidecars},
        denoise::DenoiseParams,
        geometry::GeometryParams,
        local::LocalControlRecord,
        local_color::{identity_curves, LocalColorSidecars},
        tone::ToneParams,
        RenderParams,
    },
    SourceEncoding, WgpuRenderEngine,
};
fn setup(budget: Option<u64>) -> (WgpuRenderEngine, RenderParams, Vec<LocalControlRecord>) {
    let engine = WgpuRenderEngine::new().unwrap();
    if let Some(budget) = budget {
        engine.inner.lock().unwrap().pool = TexturePool::new(budget);
    }
    let bytes: Vec<u8> = (0..64)
        .flat_map(|_| {
            [0.1, 0.04, 0.02, 1.]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    engine.load_source(8, 8, &bytes, SourceEncoding::LinearSrgb).unwrap();
    let mut mask = [0u8; 68];
    mask[0] = 255;
    engine.set_local_mask_bank(1, 1, 68, &mask).unwrap();
    let params = RenderParams {
        geometry: GeometryParams {
            full_size: [8, 8],
            canvas_size: [8, 8],
            ..Default::default()
        },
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
        tone: ToneParams::default(),
        color: ColorParams::default(),
        ..Default::default()
    };
    (
        engine,
        params,
        vec![LocalControlRecord {
            mask: 3,
            semantic: 0,
            values: [0.; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT],
        }],
    )
}
#[test]
#[ignore = "GPU; local LUT old/new peak must be reserved before publishing host material"]
fn local_curve_peak_failure_preserves_host_gpu_revision_and_pixels() {
    let (engine, params, records) = setup(Some(800 * 1024));
    let mut lut = identity_curves();
    engine.set_local_curve_lut(&lut).unwrap();
    let global = ColorSidecars::default();
    let local = LocalColorSidecars::default();
    let before = engine
        .render_adjusted_rgba_with_local_color(&params, &global, &records, &local)
        .unwrap()
        .rgba;
    let (revision, host, bytes) = {
        let inner = engine.inner.lock().unwrap();
        (
            inner.sidecars.color.revision,
            inner.sidecars.color.host.clone().unwrap(),
            inner.sidecars.gpu_bytes(),
        )
    };
    for sample in &mut lut[34 * 256..35 * 256] {
        sample[0] *= 0.8;
    }
    let error = engine.set_local_curve_lut(&lut).unwrap_err();
    assert!(error.to_string().contains("budget"), "{error}");
    {
        let inner = engine.inner.lock().unwrap();
        assert_eq!(inner.sidecars.color.revision, revision);
        assert_eq!(inner.sidecars.gpu_bytes(), bytes);
        assert!(std::sync::Arc::ptr_eq(
            inner.sidecars.color.host.as_ref().unwrap(),
            &host
        ));
    }
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local_color(&params, &global, &records, &local)
            .unwrap()
            .rgba,
        before
    );
    engine.trim_vram(true).unwrap();
    assert_eq!(
        engine
            .render_adjusted_rgba_with_local_color(&params, &global, &records, &local)
            .unwrap()
            .rgba,
        before
    );
}
#[test]
#[ignore = "GPU; changing only local curve or HSL values must dispatch S7 alone"]
fn local_color_changes_only_invalidate_tail() {
    use crate::graph::node::NodeId;
    let (engine, params, records) = setup(None);
    let mut lut = identity_curves();
    let mut local = LocalColorSidecars::default();
    let global = ColorSidecars::default();
    engine.set_local_curve_lut(&lut).unwrap();
    let before = engine
        .render_adjusted_rgba_with_local_color(&params, &global, &records, &local)
        .unwrap()
        .rgba;
    for sample in &mut lut[34 * 256..35 * 256] {
        sample[0] *= 0.8;
    }
    engine.set_local_curve_lut(&lut).unwrap();
    let after = engine
        .render_adjusted_rgba_with_local_color(&params, &global, &records, &local)
        .unwrap()
        .rgba;
    assert_ne!(before, after);
    let stats = engine.graph_stats().unwrap();
    assert_eq!(stats.dispatches, 1);
    assert!(stats.dirty.contains(NodeId::ColorGradeFinish));
    assert!(!stats.dirty.contains(NodeId::GeomWarp));
    assert!(!stats.dirty.contains(NodeId::ToneExposureLocal));
    local.hsl[34][1] = 20.;
    engine
        .render_adjusted_rgba_with_local_color(&params, &global, &records, &local)
        .unwrap();
    let stats = engine.graph_stats().unwrap();
    assert_eq!(stats.dispatches, 1);
    assert!(!stats.dirty.contains(NodeId::ToneExposureLocal));
    engine
        .render_adjusted_rgba_with_local_color(&params, &global, &records, &local)
        .unwrap();
    assert_eq!(engine.graph_stats().unwrap().dispatches, 0);
}
