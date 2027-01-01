use pm_gpu_engine::{
    passes::{
        portrait_beauty::statistics::*,
        skin_tone::{SkinMeanPixels, SkinMeanSource},
    },
    uniforms::skin::ActiveFace,
};

#[test]
fn statistics_missing_inputs_and_keys_are_not_zero_defaults() {
    let pixels=[[0.2,0.3,0.4,1.];16];let origin=StatisticsOrigin::Original;
    let key=StatisticsKey::new([1,1],1,0,0,ActiveFace::All,origin).unwrap();
    let source=||StatisticsSource {pixels:SkinMeanSource {extent:[4,4],pixels:SkinMeanPixels::LinearF32(&pixels)},origin};
    assert!(measure_portrait_statistics(source(),None,None,key).unwrap().is_none());
    assert!(StatisticsKey::new([0,1],1,0,0,ActiveFace::All,origin).is_err());
    let bad=StatisticsKey {mask_revision:1,..key};assert!(measure_portrait_statistics(source(),None,None,bad).is_err());
    let blended=StatisticsKey::new([1,1],1,0,0,ActiveFace::All,StatisticsOrigin::DenoiseBlended {amount:0.4}).unwrap();assert!(measure_portrait_statistics(source(),None,None,blended).is_err());
}
