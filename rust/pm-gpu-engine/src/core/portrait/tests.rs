use super::*;
use crate::{
    uniforms::{
        color::ColorSidecars, denoise::DenoiseParams, geometry::GeometryParams, RenderParams,
    },
    SourceEncoding, WgpuRenderEngine,
};
#[test]
#[ignore = "GPU; S4 submitted/S6 LUT failure must not publish any partial graph"]
fn shared_lut_budget_failure_after_s4_submission_rolls_back_graph() {
    let engine = WgpuRenderEngine::new().unwrap();
    let bytes: Vec<_> = (0..16 * 12)
        .flat_map(|_| {
            [0.22, 0.13, 0.08, 0.5]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    engine
        .load_source(16, 12, &bytes, SourceEncoding::LinearSrgb)
        .unwrap();
    let face: Vec<_> = (0..8 * 8).flat_map(|_| [255u8, 255, 0, 0]).collect();
    engine.set_face_mask_rgba(8, 8, &face).unwrap();
    let mut bank = vec![0u8; 8 * 8 * 68];
    for pixel in bank.chunks_exact_mut(68) {
        pixel[9] = 255;
        pixel[8] = 255;
        pixel[6] = 255;
    }
    engine.set_local_mask_bank(8, 8, 68, &bank).unwrap();
    let p = RenderParams {
        geometry: GeometryParams {
            full_size: [16, 12],
            canvas_size: [16, 12],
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
        tone: Default::default(),
        color: Default::default(),
        ..Default::default()
    };
    let render = |portrait: &PortraitParams| {
        engine.render_adjusted_roi_rgba_with_portrait(
            &p,
            &ColorSidecars::default(),
            &[],
            &Default::default(),
            portrait,
            None,
        )
    };
    let baseline = render(&Default::default()).unwrap().rgba;
    let count = {
        let mut inner = engine.inner.lock().unwrap();
        inner.core.as_mut().unwrap().portrait.registry = LutRegistry::new(2 * 1024 * 1024).unwrap();
        inner.graph.cache.len()
    };
    let active = PortraitParams {
        skin_texture_overrides: [None; pm_render_contract::semantics::PERSON_SLOTS],
        beauty: Default::default(),
        skin: SkinToneParams {
            whiten: 30.,
            ..Default::default()
        },
        makeup: MakeupParams {
            teeth_white: 30.,
            teeth_brightness: 70.,
            teeth_desaturation: 70.,
            lip_enhance: 30.,
            lip_saturation: 30.,
            brow_enhance: 30.,
            ..Default::default()
        },
    };
    // Protection is nonzero for S6; retain real skin coverage as well.
    let face: Vec<_> = (0..8 * 8).flat_map(|_| [255u8, 128, 0, 0]).collect();
    engine.set_face_mask_rgba(8, 8, &face).unwrap();
    let error = render(&active)
        .err()
        .expect("S6 LUT set must exceed the reduced budget");
    assert!(error.to_string().contains("budget"), "{error}");
    {
        let inner = engine.inner.lock().unwrap();
        assert_eq!(
            inner.graph.cache.len(),
            count,
            "failed S6 must not publish S1/S4/S5/S6 graph images"
        );
        assert_eq!(inner.graph.last_stats.dispatches, 0);
        assert_eq!(inner.graph.last_stats.hits, 0);
        assert!(
            inner
                .core
                .as_ref()
                .unwrap()
                .portrait
                .registry
                .resident_bytes()
                <= 2 * 1024 * 1024
        );
    }
    assert_eq!(render(&Default::default()).unwrap().rgba, baseline);
    {
        let mut inner = engine.inner.lock().unwrap();
        let crate::Inner { core, pool, .. } = &mut *inner;
        core.as_mut()
            .unwrap()
            .portrait
            .registry
            .clear(pool)
            .unwrap();
        core.as_mut().unwrap().portrait.registry = LutRegistry::default();
    }
    render(&active).unwrap();
    assert!(engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::SkinToneLut));
    assert!(engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::BeautyMakeup));
    let bytes = engine
        .inner
        .lock()
        .unwrap()
        .core
        .as_ref()
        .unwrap()
        .portrait
        .registry
        .resident_bytes();
    render(&active).unwrap();
    assert_eq!(engine.graph_stats().unwrap().dispatches, 0);
    assert_eq!(
        engine
            .inner
            .lock()
            .unwrap()
            .core
            .as_ref()
            .unwrap()
            .portrait
            .registry
            .resident_bytes(),
        bytes
    );
    assert!(bytes <= crate::lut_registry::DEFAULT_LUT_BUDGET);
    engine.context.check().unwrap();
}
