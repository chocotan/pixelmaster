use super::*;
#[test]
#[ignore="GPU; actual canonical Core cache must miss Host for identical source, ROI and controls"]
fn actual_core_cache_does_not_reuse_host_arithmetic_key() {
    use crate::passes::portrait_beauty::{NativeArithmetic,composition::sidecar_hash,correction::CorrectionKey,moisture::SourcePrecision};
    let (engine,params,portrait)=super::beauty_tests::setup();
    engine.render_adjusted_roi_rgba_with_portrait(&params,&Default::default(),&[],&Default::default(),&portrait,None).unwrap();
    let mut inner=engine.inner.lock().unwrap();
    let canonical=inner.graph.cache.snapshot(NodeId::PortraitBeauty).unwrap().0;
    let geometry=inner.graph.cache.snapshot(NodeId::GeomWarp).unwrap().0;
    let crate::Inner {sidecars,pool,source,..}=&mut *inner;
    let source=source.as_ref().unwrap();let frame=sidecars.portrait(&engine.context,pool,source,crate::uniforms::skin::ActiveFace::All).unwrap().unwrap();
    let sk=frame.statistics_key;let correction=CorrectionKey {source_id:sk.source_id,source_revision:sk.source_revision,mask_revision:frame.mask_revision,geometry_revision:geometry.fingerprint(),repair_revision:sidecars.repair_epoch().unwrap().inpaint_revision,canvas:[127,97]};
    assert_eq!(canonical.sidecars,sidecar_hash(correction,sk,SourcePrecision::LinearRgba32,NativeArithmetic::CanonicalSse41));
    let host=NodeKey {sidecars:sidecar_hash(correction,sk,SourcePrecision::LinearRgba32,NativeArithmetic::HostFma),..canonical};
    assert!(inner.graph.cache.get(host).is_none());assert!(inner.graph.cache.get(canonical).is_some());
}
#[test]
fn arithmetic_contract_is_part_of_same_source_portrait_cache_key() {
    use crate::passes::portrait_beauty::{NativeArithmetic,composition::sidecar_hash,correction::CorrectionKey,moisture::SourcePrecision,statistics::{StatisticsKey,StatisticsOrigin}};
    let sk=StatisticsKey::new([11,3],3,7,5,crate::uniforms::skin::ActiveFace::All,StatisticsOrigin::Original).unwrap();
    let correction=CorrectionKey {source_id:11,source_revision:3,mask_revision:7,geometry_revision:13,repair_revision:0,canvas:[127,97]};
    let key=|arithmetic|NodeKey {node:NodeId::PortraitBeauty,upstream:17,parameters:19,sidecars:sidecar_hash(correction,sk,SourcePrecision::LinearRgba32,arithmetic),roi:NodeRoi {width:127,height:97,canvas_width:127,canvas_height:97,..Default::default()}};
    let host=key(NativeArithmetic::HostFma);let canonical=key(NativeArithmetic::CanonicalSse41);
    assert_ne!(host,canonical);assert_ne!(host.fingerprint(),canonical.fingerprint());
    assert_eq!(canonical,key(NativeArithmetic::CanonicalSse41));
}
#[test]
#[ignore="GPU; legal 1x1 positive coverage must equal a constant 2x2 mask, while zero remains empty"]
fn positive_one_pixel_mask_is_coverage_not_an_empty_fallback() {
    let (engine,params,mut portrait)=super::beauty_tests::setup();
    portrait.beauty=Default::default();portrait.beauty.smooth[3]=75.;
    let render=||engine.render_adjusted_roi_rgba_with_portrait(&params,&Default::default(),&[],&Default::default(),&portrait,None).unwrap().rgba;
    engine.set_face_mask_rgba(1,1,&[0;4]).unwrap();let empty=render();
    assert!(!engine.graph_stats().unwrap().dirty.contains(NodeId::PortraitBeauty));
    engine.set_face_mask_rgba(1,1,&[255,0,0,0]).unwrap();let one=render();
    assert!(engine.graph_stats().unwrap().dirty.contains(NodeId::PortraitBeauty));assert!(one!=empty);
    engine.set_face_mask_rgba(2,2,&[255,0,0,0].repeat(4)).unwrap();assert!(render()==one);
    engine.set_face_mask_rgba(1,1,&[0;4]).unwrap();assert!(render()==empty);
    assert!(!engine.graph_stats().unwrap().dirty.contains(NodeId::PortraitBeauty));
    engine.context.check().unwrap();
}
#[test]
fn portrait_rejects_reserved_lanes_even_for_identity() {
    for lane in [3usize,7,19,22,23] {
        let mut p=PortraitParams::default();
        let values:&mut [f32]=bytemuck::cast_slice_mut(std::slice::from_mut(&mut p.beauty));
        values[lane]=1.;
        assert!(p.beauty.is_identity());
        assert!(p.validate().is_err(),"reserved lane {lane} must not silently bypass validation");
    }
}
#[test]
#[ignore="GPU; exact Native outer gate must retain legacy precision and cached output"]
fn dormant_s3_does_not_select_f32_s2_or_invalidate_default_nodes() {
    use crate::{WgpuRenderEngine,SourceEncoding,uniforms::{RenderParams,geometry::GeometryParams,denoise::DenoiseParams,color::ColorSidecars}};
    let engine=WgpuRenderEngine::new().unwrap();
    let bytes:Vec<_>=(0..8*8).flat_map(|_|[0.2,0.1,0.05,1.].into_iter().flat_map(|v|half::f16::from_f32(v).to_le_bytes())).collect();
    engine.load_source(8,8,&bytes,SourceEncoding::LinearSrgb).unwrap();
    let face:Vec<_>=(0..4*4).flat_map(|_|[255u8,0,0,0]).collect();engine.set_face_mask_rgba(4,4,&face).unwrap();
    let params=RenderParams {geometry:GeometryParams {full_size:[8,8],canvas_size:[8,8],..Default::default()},denoise:DenoiseParams {luminance_amount:13.,chroma_amount:7.,luminance_detail:50.,luminance_contrast:0.,color_detail:50.,color_smoothness:50.,dehaze:3.,tone_high_ev:0.,input_origin:[0;2],padding:[0;2]},tone:Default::default(),color:Default::default(),..Default::default()};
    let render=|p:&PortraitParams|engine.render_adjusted_roi_rgba_with_portrait(&params,&ColorSidecars::default(),&[],&Default::default(),p,None).unwrap().rgba;
    let before=render(&Default::default());
    for amount in [0.0000001,0.00001,-0.00001] {
        let mut p=PortraitParams::default();p.beauty.unify[1]=amount;
        assert!(!crate::passes::portrait_beauty::composition::native_enabled(&p.beauty));
        assert!(render(&p)==before);
        assert_eq!(engine.graph_stats().unwrap().dispatches,0);
        assert!(engine.inner.lock().unwrap().core.as_ref().unwrap().denoise_f32.is_none());
    }
    engine.context.check().unwrap();
}
