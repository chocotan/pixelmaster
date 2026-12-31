use super::*;
use crate::{
    uniforms::{
        color::ColorSidecars, geometry::GeometryParams, local::LocalControlRecord, RenderParams,
    },
    WgpuRenderEngine,
};
use pm_render_contract::{CustomMaskComponent, CustomMaskGeometry as G, CustomMaskOperation as Op};
const W: u32 = 32;
const H: u32 = 24;
fn source() -> Vec<u8> {
    (0..W * H)
        .flat_map(|i| {
            [0.02 + (i % W) as f32 * 0.003, 0.04, 0.07, 1.]
                .into_iter()
                .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
        })
        .collect()
}
fn document(geometry: G) -> CustomMaskDocument {
    let mut doc = CustomMaskDocument::default();
    doc.slots[0].components.push(CustomMaskComponent {
        operation: Op::Add,
        geometry,
    });
    doc
}
fn radial() -> CustomMaskDocument {
    document(G::Radial {
        center: [0.5; 2],
        radii: [0.35; 2],
        feather: 0.4,
        density: 1.,
    })
}
fn params() -> RenderParams {
    RenderParams {
        geometry: GeometryParams {
            full_size: [W, H],
            canvas_size: [W, H],
            ..Default::default()
        },
        denoise: crate::uniforms::denoise::DenoiseParams::from_halide(&[0.; 1920], [0; 2]),
        tone: Default::default(),
        color: Default::default(),
        ..Default::default()
    }
}
fn render(engine: &WgpuRenderEngine) -> Vec<u8> {
    let params = params();
    let mut record = LocalControlRecord {
        mask: 7,
        semantic: 0,
        values: [0.; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT],
    };
    record.values[0] = 0.5;
    engine
        .render_adjusted_rgba_with_local(&params, &ColorSidecars::default(), &[record])
        .unwrap()
        .rgba
}
fn key(engine: &WgpuRenderEngine) -> MaskKey {
    let inner = engine.inner.lock().unwrap();
    let Some(CustomProducer::Document(doc)) = &inner.sidecars.custom else {
        panic!("persistent document required")
    };
    doc.resident.as_ref().unwrap().key
}
#[test]
#[ignore = "requires selected GPU"]
fn persistent_document_direct_storage_trim_source_reset_and_bank_replacement() {
    let engine = WgpuRenderEngine::new().unwrap();
    assert!(engine
        .set_custom_mask_document(radial(), None, None)
        .is_err());
    engine
        .load_source(W, H, &source(), SourceEncoding::LinearSrgb)
        .unwrap();
    let neutral = render(&engine);
    assert!(engine
        .set_custom_mask_document(radial(), None, None)
        .unwrap()
        .is_none());
    let old_key = key(&engine);
    let old = render(&engine);
    assert_ne!(old, neutral);
    {
        let inner = engine.inner.lock().unwrap();
        let Some(CustomProducer::Document(doc)) = &inner.sidecars.custom else {
            panic!()
        };
        assert_eq!(doc.request.document, radial());
        assert!(Arc::ptr_eq(&doc.host, &inner.source.as_ref().unwrap().host));
        assert_eq!(
            doc.resident.as_ref().unwrap().buffer.usage(),
            wgpu::BufferUsages::STORAGE
        );
        assert_eq!(doc.resident.as_ref().unwrap().metadata.channels, 4);
    }
    engine.trim_vram(true).unwrap();
    {
        let inner = engine.inner.lock().unwrap();
        let Some(CustomProducer::Document(doc)) = &inner.sidecars.custom else {
            panic!()
        };
        assert!(doc.resident.is_none());
        assert_eq!(doc.request.document, radial());
        assert_eq!(inner.sidecars.gpu_bytes(), 0);
    }
    assert_eq!(render(&engine), old);
    assert_eq!(key(&engine), old_key);
    let overlay = engine
        .set_custom_mask_document(radial(), Some(0), None)
        .unwrap()
        .unwrap();
    assert_eq!(overlay.len(), (W * H * 4) as usize);
    assert_eq!(render(&engine), old);
    engine.set_custom_mask_bank(1, 1, 1, &[0]).unwrap();
    engine.trim_vram(true).unwrap();
    assert_eq!(render(&engine), neutral);
    engine
        .set_custom_mask_document(radial(), None, None)
        .unwrap();
    engine
        .load_source(W, H, &source(), SourceEncoding::LinearSrgb)
        .unwrap();
    assert!(engine.inner.lock().unwrap().sidecars.custom.is_none());
    assert_eq!(render(&engine), neutral);
}
#[test]
#[ignore = "requires selected GPU"]
fn semantic_contract_versions_controls_hash_and_trim_rebuild() {
    let engine = WgpuRenderEngine::new().unwrap();
    engine
        .load_source(W, H, &source(), SourceEncoding::LinearSrgb)
        .unwrap();
    let semantic = document(G::Semantic {
        mask: 0,
        semantic: 0,
    });
    let revision = engine.inner.lock().unwrap().sidecars.revision();
    assert!(engine
        .set_custom_mask_document(semantic.clone(), None, None)
        .is_err());
    assert_eq!(engine.inner.lock().unwrap().sidecars.revision(), revision);
    engine.set_local_mask_bank(1, 1, 20, &[0; 20]).unwrap();
    assert!(engine
        .set_custom_mask_document(semantic.clone(), None, None)
        .is_err());
    let mut ai = [0; 68];
    ai[0] = 255;
    engine.set_local_mask_bank(1, 1, 68, &ai).unwrap();
    engine
        .set_custom_mask_document(semantic.clone(), None, None)
        .unwrap();
    let full = render(&engine);
    let before = key(&engine);
    ai[0] = 0;
    engine.set_local_mask_bank(1, 1, 68, &ai).unwrap();
    let empty = render(&engine);
    let after = key(&engine);
    assert_ne!(full, empty);
    assert_ne!(before.semantic_revision, after.semantic_revision);
    assert_eq!(before.controls_hash, after.controls_hash);
    assert_eq!(before.mask_revision, after.mask_revision);
    engine.trim_vram(true).unwrap();
    assert_eq!(render(&engine), empty);
    assert_eq!(key(&engine), after);
    let mut edited = semantic;
    edited.slots[0].invert = true;
    engine.set_custom_mask_document(edited, None, None).unwrap();
    assert_ne!(key(&engine).controls_hash, after.controls_hash);
    assert!(key(&engine).mask_revision > after.mask_revision);
    assert_eq!(render(&engine), full);
    engine.set_local_mask_bank(1, 1, 20, &[0; 20]).unwrap();
    let params = params();
    let mut record = LocalControlRecord {
        mask: 7,
        semantic: 0,
        values: [0.; pm_render_contract::LOCAL_ADJUSTMENT_VALUE_COUNT],
    };
    record.values[0] = 0.5;
    assert!(engine
        .render_adjusted_rgba_with_local(&params, &ColorSidecars::default(), &[record])
        .is_err());
}
#[test]
#[ignore = "requires selected GPU"]
fn candidate_budget_failure_keeps_document_bank_curves_warp_revision_and_assets() {
    let engine = WgpuRenderEngine::new().unwrap();
    const LIMIT: u64 = 4 * 1024 * 1024;
    engine.inner.lock().unwrap().pool = TexturePool::new(LIMIT);
    engine
        .load_source(W, H, &source(), SourceEncoding::LinearSrgb)
        .unwrap();
    engine.set_local_mask_bank(1, 1, 68, &[255; 68]).unwrap();
    engine
        .set_local_curve_lut(&crate::uniforms::local_color::identity_curves())
        .unwrap();
    engine.set_warp_field(2, 2, &[0.; 8]).unwrap();
    engine
        .set_custom_mask_document(radial(), None, None)
        .unwrap();
    let old = render(&engine);
    let old_key = key(&engine);
    let (revision, bytes, assets) = {
        let mut inner = engine.inner.lock().unwrap();
        let values = (
            inner.sidecars.revision(),
            inner.sidecars.gpu_bytes(),
            inner.pool.pipeline_asset_bytes(),
        );
        inner.pool.trim(true);
        let occupied = inner.pool.allocated_bytes();
        inner.pool.reserve_assets(LIMIT - occupied - 1).unwrap();
        values
    };
    let error = engine
        .set_custom_mask_document(
            document(G::LuminanceRange {
                lower: 0.,
                upper: 1.,
                feather: 0.1,
                density: 1.,
            }),
            Some(0),
            None,
        )
        .unwrap_err();
    assert!(error.to_string().contains("budget"), "{error}");
    {
        let mut inner = engine.inner.lock().unwrap();
        assert_eq!(inner.sidecars.revision(), revision);
        assert_eq!(inner.sidecars.gpu_bytes(), bytes);
        assert_eq!(inner.pool.pipeline_asset_bytes(), assets);
        assert_eq!(crate::passes::s5_tone_local::TonePass::IMMUTABLE_ASSET_BYTES, 2056);
        assert_eq!(assets, crate::core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES);
        assert!(inner.sidecars.color.bytes() > 0);
        assert!(inner.sidecars.warp_texture().is_some());
        assert_eq!(inner.pool.allocated_bytes(), LIMIT - 1);
        inner.pool.reserve_assets(0).unwrap();
    }
    assert_eq!(key(&engine), old_key);
    assert_eq!(render(&engine), old);
    engine.trim_vram(true).unwrap();
    assert_eq!(render(&engine), old);
    assert_eq!(key(&engine), old_key);
}
#[test]
#[ignore = "requires selected GPU"]
fn first_document_budget_failure_does_not_allocate_fallback_or_publish() {
    let engine = WgpuRenderEngine::new().unwrap();
    const LIMIT: u64 = 32 * 1024;
    engine.inner.lock().unwrap().pool = TexturePool::new(LIMIT);
    let source: Vec<_> = (0..32 * 24 * 4)
        .flat_map(|_| half::f16::from_f32(0.1).to_le_bytes())
        .collect();
    engine
        .load_source(32, 24, &source, SourceEncoding::LinearSrgb)
        .unwrap();
    {
        let mut inner = engine.inner.lock().unwrap();
        let occupied = inner.pool.allocated_bytes();
        inner.pool.reserve_assets(LIMIT - occupied - 1).unwrap();
    }
    let error = engine
        .set_custom_mask_document(CustomMaskDocument::default(), Some(0), None)
        .unwrap_err();
    assert!(error.to_string().contains("budget"), "{error}");
    let inner = engine.inner.lock().unwrap();
    assert!(inner.sidecars.custom.is_none());
    assert!(inner.sidecars.ai.gpu.is_none());
    assert_eq!(inner.sidecars.revision().1, 0);
    assert_eq!(inner.sidecars.gpu_bytes(), 0);
    assert_eq!(inner.pool.allocated_bytes(), LIMIT - 1);
}
