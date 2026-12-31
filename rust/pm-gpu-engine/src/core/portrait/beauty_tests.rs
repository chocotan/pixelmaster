use super::*;
use crate::{uniforms::{beauty::BeautyParams, color::ColorSidecars, denoise::DenoiseParams, geometry::GeometryParams, RenderParams}, SourceEncoding, WgpuRenderEngine};
pub(super) fn setup() -> (WgpuRenderEngine, RenderParams, PortraitParams) {
    let engine = WgpuRenderEngine::new().unwrap();
    engine.inner.lock().unwrap().pool = crate::texture_pool::TexturePool::new(crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    let pixels: Vec<_> = (0..127*97).flat_map(|i| {
        [0.15+(i%31) as f32/100.,0.08+(i%19) as f32/130.,0.04+(i%13) as f32/140.,[0.,0.5,1.][i%3]]
            .into_iter().flat_map(|v|half::f16::from_f32(v).to_le_bytes())
    }).collect();
    engine.load_source(127,97,&pixels,SourceEncoding::LinearSrgb).unwrap();
    let face:Vec<_>=(0..64*48).flat_map(|i|if i%64<32 {[255u8,0,0,128]} else {[0u8,0,255,0]}).collect();
    engine.set_face_mask_rgba(64,48,&face).unwrap();
    let mut bank=vec![0;64*48*68];
    for (i,p) in bank.chunks_exact_mut(68).enumerate() {p[if i%64<32 {3} else {4}]=255;}
    engine.set_local_mask_bank(64,48,68,&bank).unwrap();
    let p=RenderParams {geometry:GeometryParams {full_size:[127,97],canvas_size:[127,97],..Default::default()},denoise:DenoiseParams {luminance_amount:13.,chroma_amount:11.,luminance_detail:50.,luminance_contrast:0.,color_detail:50.,color_smoothness:50.,dehaze:3.,tone_high_ev:0.,input_origin:[0;2],padding:[0;2]},tone:Default::default(),color:Default::default(),..Default::default()};
    let portrait=PortraitParams {beauty:BeautyParams {smooth:[37.,50.,23.,41.],repair:[43.,31.,37.,-29.],unify:[31.,47.,23.,0.],moisturize:[51.,37.,0.,0.],..Default::default()},..Default::default()};
    (engine,p,portrait)
}
fn render(e:&WgpuRenderEngine,p:&RenderParams,b:&PortraitParams,roi:Option<[u32;4]>)->Result<crate::GpuFrame> {
    e.render_adjusted_roi_rgba_with_portrait(p,&ColorSidecars::default(),&[],&Default::default(),b,roi)
}
#[test]
#[ignore="GPU; actual single-node composition, F32 S2, ROI and failure transaction"]
fn complete_s3_core_is_ordered_cached_and_roi_is_a_global_gpu_crop() {
    let (engine,mut p,mut portrait)=setup();
    let full=render(&engine,&p,&portrait,None).unwrap().rgba;
    let stats=engine.graph_stats().unwrap();
    assert!(stats.dirty.contains(NodeId::PortraitBeauty)&&stats.dirty.contains(NodeId::DenoiseDehaze));
    let assets=engine.inner.lock().unwrap().pool.pipeline_asset_bytes();
    assert!(engine.inner.lock().unwrap().core.as_ref().unwrap().denoise_f32.is_some());
    assert_eq!(render(&engine,&p,&portrait,None).unwrap().rgba,full);
    assert_eq!(engine.graph_stats().unwrap().dispatches,0);
    p.geometry.tile_origin=[17,13];
    let tile=render(&engine,&p,&portrait,Some([17,13,83,61])).unwrap().rgba;
    let mut expected=Vec::new();
    for y in 13..74 {let start=(y*127+17)*4;expected.extend_from_slice(&full[start..start+83*4]);}
    assert_eq!(tile,expected);assert_eq!(engine.graph_stats().unwrap().dispatches,0);
    assert_eq!(engine.inner.lock().unwrap().pool.pipeline_asset_bytes(),assets,"S3 transient resources must be released after submit");
    p.geometry.tile_origin=[0,0];p.color.controls[0]=13.;
    render(&engine,&p,&portrait,None).unwrap();
    assert_eq!(engine.graph_stats().unwrap().dispatches,1);
    assert!(engine.graph_stats().unwrap().dirty.contains(NodeId::ColorGradeFinish));
    portrait.beauty.repair[0]=-41.;
    render(&engine,&p,&portrait,None).unwrap();
    assert!(engine.graph_stats().unwrap().dirty.contains(NodeId::PortraitBeauty));
    assert!(!engine.graph_stats().unwrap().dirty.contains(NodeId::DenoiseDehaze));
    assert!(!engine.graph_stats().unwrap().dirty.contains(NodeId::PortraitReferences),"slider edits must not rebuild pyramid/Hessian/pouch references");
    assert!(engine.inner.lock().unwrap().pool.reuse_count()>0,"S3 scratch must return to the pool");
    let before=render(&engine,&p,&portrait,None).unwrap().rgba;
    engine.trim_vram(true).unwrap();
    assert_eq!(render(&engine,&p,&portrait,None).unwrap().rgba,before);
    assert!(engine.peak_gpu_bytes().unwrap()<=crate::texture_pool::DEFAULT_TEXTURE_BUDGET);
    engine.context.check().unwrap();
}
#[test]
#[ignore="GPU; exact SourceWindow/global sampling parity at narrow and wide S0 boundaries"]
fn source_windows_preserve_full_canvas_sampling_in_f16_and_f32() {
    for encoding in [SourceEncoding::LinearSrgb,SourceEncoding::GammaSrgb] {
        let (engine,mut params,_)=setup();
        if encoding==SourceEncoding::GammaSrgb {
            let pixels:Vec<_>=(0..127*97).flat_map(|i|[0.15+(i%31) as f32/100.,0.08+(i%19) as f32/130.,0.04+(i%13) as f32/140.,1.]
                .into_iter().flat_map(|v|half::f16::from_f32(v).to_le_bytes())).collect();
            engine.load_source(127,97,&pixels,encoding).unwrap();
            engine.set_face_mask_rgba(1,1,&[255,0,0,255]).unwrap();
        }
        params.denoise.luminance_amount=0.;params.denoise.chroma_amount=0.;params.denoise.dehaze=0.;
        params.geometry.distortion=21.;params.geometry.keystone_vertical=-17.;
        params.geometry.crop_affine=Some([110.,6.,4.,-5.,90.,7.]);
        for whiten in [0.,17.] {
            let mut portrait=PortraitParams::default();portrait.skin.whiten=whiten;
            let full=render(&engine,&params,&portrait,None).unwrap().rgba;
            params.geometry.tile_origin=[17,13];
            let region=render(&engine,&params,&portrait,Some([17,13,83,61])).unwrap();
            let mut expected=Vec::new();
            for y in 13..74 {let start=(y*127+17)*4;expected.extend_from_slice(&full[start..start+83*4]);}
            assert_eq!(region.rgba.len(),expected.len());
            let mismatch=region.rgba.iter().zip(&expected).position(|(a,b)|a!=b);
            assert!(mismatch.is_none(),"ROI changed global sampling for {encoding:?}, whiten={whiten}, first differing byte={mismatch:?}");
            params.geometry.tile_origin=[0,0];
        }
    }
}

#[test]
#[ignore="GPU; S3 body semantics and complete allocation failures publish no graph"]
fn complete_s3_failure_preserves_the_last_graph_and_releases_reservations() {
    let (engine,p,portrait)=setup();
    let before=render(&engine,&p,&portrait,None).unwrap().rgba;
    let count=engine.inner.lock().unwrap().graph.cache.len();
    engine.set_local_mask_bank(1,1,20,&[0;20]).unwrap();
    let err=render(&engine,&p,&portrait,None).err().unwrap();
    assert!(err.to_string().contains("semantic"));
    assert_eq!(engine.graph_stats().unwrap().dispatches,0);
    assert_eq!(engine.inner.lock().unwrap().graph.cache.len(),count);
    let mut bank=vec![0;64*48*68];for (i,p) in bank.chunks_exact_mut(68).enumerate() {p[if i%64<32 {3} else {4}]=255;}
    engine.set_local_mask_bank(64,48,68,&bank).unwrap();
    assert_eq!(render(&engine,&p,&portrait,None).unwrap().rgba,before);
    let previous={let mut inner=engine.inner.lock().unwrap();inner.pool.trim(true);let previous=inner.pool.pipeline_asset_bytes();let remain=crate::texture_pool::DEFAULT_TEXTURE_BUDGET-inner.pool.allocated_bytes();inner.pool.reserve_pipeline_assets(previous+remain-64).unwrap();previous};
    let mut changed=portrait;changed.beauty.smooth[3]=71.;
    assert!(render(&engine,&p,&changed,None).is_err());
    assert_eq!(engine.graph_stats().unwrap().dispatches,0);
    engine.inner.lock().unwrap().pool.reserve_pipeline_assets(previous).unwrap();
    assert_eq!(render(&engine,&p,&portrait,None).unwrap().rgba,before);
    engine.context.check().unwrap();
}
#[test]
#[ignore="GPU; zoomed S3 ROI on >25MP source runs bounded local window without envelope rejection"]
fn zoomed_s3_on_large_canvas_renders_bounded_local_window() {
    let (engine, mut p, portrait) = setup();
    // Simulate a 4688x3000 (>25MP / >4096w) photo rendering a zoomed 64x48 viewport ROI
    // backed by the 127x97 test source (S1 normalizes coordinates via canvas_size/full_size).
    p.geometry.canvas_size = [4688, 3000];
    p.geometry.tile_origin = [1200, 900];
    let frame = render(&engine, &p, &portrait, Some([1200, 900, 64, 48])).unwrap();
    assert_eq!((frame.width, frame.height), (64, 48));
    assert_eq!(frame.rgba.len(), 64 * 48 * 4);
    engine.context.check().unwrap();
}
