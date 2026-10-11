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
    eprintln!("retained face AI local effect: {changed} changed pixels; all facial semantic planes nonempty");
}
