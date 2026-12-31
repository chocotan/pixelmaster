use super::*;
use crate::{
    graph::node::NodeId,
    uniforms::{
        color::{ColorParams, ColorSidecars},
        denoise::DenoiseParams,
        geometry::GeometryParams,
        portrait::PortraitParams,
        skin::SkinToneParams,
        tone::ToneParams,
        RenderParams,
    },
};
fn source(engine: &WgpuRenderEngine) {
    let bytes: Vec<_> = (0..32 * 24)
        .flat_map(|i| {
            [0.1 + (i % 32) as f32 / 80., 0.12, 0.08, 0.5]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect();
    engine
        .load_source(32, 24, &bytes, crate::SourceEncoding::LinearSrgb)
        .unwrap();
}
fn params() -> RenderParams {
    RenderParams {
        geometry: GeometryParams {
            full_size: [32, 24],
            canvas_size: [32, 24],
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
    }
}
fn render(
    engine: &WgpuRenderEngine,
    p: &RenderParams,
    portrait: &PortraitParams,
) -> Result<Vec<u8>> {
    Ok(engine
        .render_adjusted_roi_rgba_with_portrait(
            p,
            &ColorSidecars::default(),
            &[],
            &Default::default(),
            portrait,
            None,
        )?
        .rgba)
}
#[test]
#[ignore = "GPU; real Core S4/S6 order, caching, source/selection/mask revisions and trim"]
fn portrait_core_lifecycle_and_cache_dependencies() {
    let engine = WgpuRenderEngine::new().unwrap();
    source(&engine);
    let mut p = params();
    let portrait = PortraitParams {
        skin: SkinToneParams {
            whiten: 42.,
            translucency: 37.,
            ..Default::default()
        },
        ..Default::default()
    };
    let neutral = render(&engine, &p, &Default::default()).unwrap();
    assert_eq!(
        render(&engine, &p, &portrait).unwrap(),
        neutral,
        "missing native masks are identity"
    );
    let face: Vec<_> = (0..16 * 12).flat_map(|_| [255u8, 0, 0, 0]).collect();
    engine.set_face_mask_rgba(16, 12, &face).unwrap();
    let adjusted = render(&engine, &p, &portrait).unwrap();
    assert_ne!(adjusted, neutral);
    assert!(engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::SkinToneLut));
    assert_eq!(render(&engine, &p, &portrait).unwrap(), adjusted);
    assert_eq!(engine.graph_stats().unwrap().dispatches, 0);
    p.color.controls[0] = 10.;
    render(&engine, &p, &portrait).unwrap();
    let stats = engine.graph_stats().unwrap();
    assert_eq!(stats.dispatches, 1);
    assert!(stats.dirty.contains(NodeId::ColorGradeFinish));
    p.tone.basic[0] = 0.25;
    render(&engine, &p, &portrait).unwrap();
    assert!(!engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::SkinToneLut));
    engine.trim_vram(true).unwrap();
    let trimmed = render(&engine, &p, &portrait).unwrap();
    assert_eq!(render(&engine, &p, &portrait).unwrap(), trimmed);
    engine
        .set_selected_face_mask_rgba(16, 12, &face, ActiveFace::Index(1))
        .unwrap();
    assert!(render(&engine, &p, &portrait)
        .unwrap_err()
        .to_string()
        .contains("activeFace"));
    let mut selected = portrait;
    selected.skin.active_face = ActiveFace::Index(1);
    selected.makeup.active_face = ActiveFace::Index(1);
    assert_eq!(render(&engine, &p, &selected).unwrap(), trimmed);
    let mut makeup = selected;
    makeup.makeup.teeth_white = 30.;
    makeup.makeup.teeth_brightness = 70.;
    assert!(render(&engine, &p, &makeup)
        .unwrap_err()
        .to_string()
        .contains("semantic bank"));
    let mut bank = vec![0u8; 16 * 12 * 68];
    for pixel in bank.chunks_exact_mut(68) {
        pixel[9] = 255;
    }
    engine.set_local_mask_bank(16, 12, 68, &bank).unwrap();
    let protected: Vec<_> = (0..16 * 12).flat_map(|_| [255u8, 255, 0, 0]).collect();
    engine
        .set_selected_face_mask_rgba(16, 12, &protected, ActiveFace::Index(1))
        .unwrap();
    let with_makeup = render(&engine, &p, &makeup).unwrap();
    assert!(engine
        .graph_stats()
        .unwrap()
        .dirty
        .contains(NodeId::BeautyMakeup));
    assert_eq!(render(&engine, &p, &makeup).unwrap(), with_makeup);
    assert_eq!(engine.graph_stats().unwrap().dispatches, 0);
    engine.trim_vram(true).unwrap();
    assert_eq!(render(&engine, &p, &makeup).unwrap(), with_makeup);
    source(&engine);
    assert_eq!(engine.inner.lock().unwrap().sidecars.portrait.revision, 0);
    assert!(!engine
        .inner
        .lock()
        .unwrap()
        .sidecars
        .portrait
        .face
        .is_some());
}
#[test]
#[ignore = "GPU; coexisting face-mask budget reservation must preserve host/GPU publication"]
fn portrait_mask_budget_rollback_and_host_arc_survive_trim() {
    let engine = WgpuRenderEngine::new().unwrap();
    engine.inner.lock().unwrap().pool = TexturePool::new(32 * 1024);
    source(&engine);
    let old: Vec<_> = (0..8 * 8).flat_map(|_| [255u8, 0, 0, 0]).collect();
    engine.set_face_mask_rgba(8, 8, &old).unwrap();
    let (revision, host, gpu, bytes) = {
        let inner = engine.inner.lock().unwrap();
        let face = inner.sidecars.portrait.face.as_ref().unwrap();
        (
            inner.sidecars.portrait.revision,
            face.host.clone(),
            face.packed().buffer.clone(),
            inner.pool.allocated_bytes(),
        )
    };
    let error = engine
        .set_face_mask_rgba(128, 128, &vec![0; 128 * 128 * 4])
        .unwrap_err();
    assert!(error.to_string().contains("budget"));
    {
        let inner = engine.inner.lock().unwrap();
        let face = inner.sidecars.portrait.face.as_ref().unwrap();
        assert_eq!(inner.sidecars.portrait.revision, revision);
        assert!(std::sync::Arc::ptr_eq(&host, &face.host));
        assert_eq!(face.packed().buffer, &gpu);
        assert_eq!(inner.pool.allocated_bytes(), bytes);
    }
    engine.trim_vram(true).unwrap();
    let inner = engine.inner.lock().unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &host,
        &inner.sidecars.portrait.face.as_ref().unwrap().host
    ));
    assert_eq!(inner.sidecars.gpu_bytes(), 0);
}
