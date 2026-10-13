//! Real-model regression for the retained AI mask bank and product local tone.
use pm_ai::analyzer::NativePhotoAnalyzer;
use pm_engine::{AdjustParams, ProductHalideEngine};
use std::path::PathBuf;

#[test]
#[ignore = "requires PM_AI_MASK_RAW, PM_MODELS, PM_HALIDE_WORKER and ORT_DYLIB_PATH"]
fn retained_face_semantics_drive_production_local_adjustments() {
    let input=PathBuf::from(std::env::var_os("PM_AI_MASK_RAW").expect("PM_AI_MASK_RAW required"));
    let models=PathBuf::from(std::env::var_os("PM_MODELS").expect("PM_MODELS required"));
    let worker=PathBuf::from(std::env::var_os("PM_HALIDE_WORKER").expect("PM_HALIDE_WORKER required"));
    let decoded=pm_engine::decode_file(&input).expect("decode actual RAW");
    let analysis=NativePhotoAnalyzer::new(models).analyze(&decoded).expect("run installed AI models");
    let bank=analysis.local_tone_bank.expect("actual AI semantic bank required");
    assert_eq!(bank.len(),analysis.proxy_width as usize*analysis.proxy_height as usize*68);
    for semantic in [3usize,6,7,8,9,12,15,16] {
        assert!(bank.chunks_exact(68).any(|pixel|(0..4).any(|person|pixel[person*17+semantic]>0)),
            "retained face semantic {semantic} must contain actual model coverage");
    }
    let engine=ProductHalideEngine::spawn(worker).expect("spawn production worker");
    engine.load_source(&decoded).unwrap();
    engine.set_local_mask_bank(analysis.proxy_width,analysis.proxy_height,68,&bank).unwrap();
    let params=AdjustParams::default();
    let baseline=engine.render_rgba(512,512,&params).unwrap();
    let mut face=params;
    face.lt_adjustment_bank[3*12]=1.0;
    let adjusted=engine.render_rgba(512,512,&face).unwrap();
    let changed=baseline.rgba.chunks_exact(4).zip(adjusted.rgba.chunks_exact(4))
        .filter(|(a,b)|(0..3).any(|channel|a[channel].abs_diff(b[channel])>2)).count();
    assert!(changed>20,"real face bank must change actual production pixels");
    assert!(changed<(baseline.width*baseline.height/10) as usize,
        "face-only exposure must remain spatially confined: {changed} pixels changed");
    face.lt_adjustment_bank[3*12]=0.0;
    assert_eq!(baseline.rgba,engine.render_rgba(512,512,&face).unwrap().rgba,
        "clearing the AI face adjustment restores the original rendered source");
    use pm_render_contract::{CustomMaskDocument,CustomMaskComponent,CustomMaskGeometry as G,CustomMaskOperation as O};
    let mut document=CustomMaskDocument::default();
    document.slots[0].components.push(CustomMaskComponent {operation:O::Add,geometry:G::Semantic {mask:0,semantic:3}});
    let overlay=engine.set_custom_mask_document(document.clone(),Some(0)).unwrap().unwrap();
    assert!(overlay.as_slice().chunks_exact(4).any(|p|p[3]>0),"real AI face becomes editable coverage");
    let mut custom=params;custom.lt_adjustment_bank[102*12]=1.0;
    let semantic_frame=engine.render_rgba(512,512,&custom).unwrap();
    assert_ne!(semantic_frame.rgba,baseline.rgba,"semantic component drives actual local adjustment");
    document.slots[1]=document.slots[0].clone();document.slots[1].invert=true;
    let inverse=engine.set_custom_mask_document(document.clone(),Some(1)).unwrap().unwrap();
    for (a,b) in overlay.as_slice().chunks_exact(4).zip(inverse.as_slice().chunks_exact(4)) {
        assert!((i32::from(a[3])+i32::from(b[3])-255).abs()<=1,"copied inverted coverage complements original");
    }
    document.slots[0].components.push(CustomMaskComponent {operation:O::Subtract,geometry:G::LuminanceRange {lower:0.0,upper:65504.0,feather:0.0,density:1.0}});
    engine.set_custom_mask_document(document.clone(),Some(0)).unwrap();
    assert_eq!(engine.render_rgba(512,512,&custom).unwrap().rgba,baseline.rgba,"subtract all removes actual AI face coverage");
    document.slots[0]=Default::default();engine.set_custom_mask_document(document,None).unwrap();
    assert_eq!(engine.render_rgba(512,512,&custom).unwrap().rgba,baseline.rgba,"delete restores actual pixels");
    eprintln!("retained face AI local effect: {changed} changed pixels; all facial semantic planes nonempty");
}
