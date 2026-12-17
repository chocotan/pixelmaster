#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::{passes::{portrait_beauty::statistics::*,skin_tone::{SkinMeanSource,SkinMeanPixels}},uniforms::skin::ActiveFace};
#[path="portrait/support.rs"] mod support;
use support::*;
use std::{fs,path::Path};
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
#[test]
#[ignore="requires externally configured native fixtures"]
fn real_host_stats_match_actual_production_producer() {
    let dir=Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase2/portrait/statistics");let report=dir.join("report.json");if report.exists() {fs::remove_file(&report).unwrap();}
    let reference=fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();let index=fs::read_to_string(dir.join("cases.tsv")).unwrap();assert!(reference.contains(&sha(&dir.join("cases.tsv"))));let mut rows=Vec::new();
    for (ordinal,row) in index.lines().enumerate() {
        let c:Vec<_>=row.split_whitespace().collect();let name=c[0];let number=|i:usize|c[i].parse::<u32>().unwrap();let extent=[number(3),number(4)];let mask_extent=[number(5),number(6)];let has_face=number(7)!=0;let has_semantics=number(8)!=0;let amount=c[9].parse::<f32>().unwrap();
        for suffix in [".source.f32",".face.u8",".semantic.u8",&reference_fixture::name(".reference.f32")] {assert!(reference.contains(&sha(&dir.join(format!("{name}{suffix}")))));}
        let raw=fs::read(dir.join(format!("{name}.source.f32"))).unwrap();let pixels:Vec<[f32;4]>=raw.chunks_exact(16).map(|p|std::array::from_fn(|i|f32::from_le_bytes(p[i*4..i*4+4].try_into().unwrap()))).collect();let face=fs::read(dir.join(format!("{name}.face.u8"))).unwrap();let semantics=fs::read(dir.join(format!("{name}.semantic.u8"))).unwrap();
        let origin=if amount==0. {StatisticsOrigin::Original} else {StatisticsOrigin::DenoiseBlended {amount}};let key=StatisticsKey::new([ordinal as u64+1,1],1,u64::from(has_face),u64::from(has_semantics),ActiveFace::All,origin).unwrap();
        let measured=measure_portrait_statistics(StatisticsSource {pixels:SkinMeanSource {extent,pixels:SkinMeanPixels::LinearF32(&pixels)},origin},has_face.then_some(StatisticsMask {extent:mask_extent,channels:4,bytes:&face}),has_semantics.then_some(StatisticsMask {extent:mask_extent,channels:68,bytes:&semantics}),key).unwrap();
        if name=="absent" {assert!(measured.is_none());rows.push(format!("{{\"case\":\"{name}\",\"missing_is_none\":true,\"passed\":true}}"));continue;}
        let measured=measured.unwrap();measured.require_key(key).unwrap();assert!(measured.require_key(StatisticsKey {source_revision:2,..key}).is_err());
        let bytes=fs::read(dir.join(reference_fixture::name(&format!("{name}.reference.f32")))).unwrap();assert_eq!(bytes.len(),84);let expected:Vec<f32>=bytes.chunks_exact(4).map(|b|f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut actual=vec![measured.mean().mean_luma()];actual.extend(measured.body_deltas().iter().flatten());let max=actual.iter().zip(&expected).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
        eprintln!("actual portrait host stats {name}: maxAbs={max} samples={:?}",measured.sample_counts());
        assert!(actual.iter().zip(&expected).all(|(a,b)|a.to_bits()==b.to_bits()),"native host stats mismatch {name}: {actual:?} vs {expected:?}");
        if name=="face15" {assert_eq!(measured.sample_counts()[4],[15,16]);assert_eq!(measured.body_deltas()[4][3],0.);}
        if name=="face16" {assert_eq!(measured.sample_counts()[4],[16,16]);assert_eq!(measured.body_deltas()[4][3],1.);}
        if name=="protection64" {assert!(measured.sample_counts()[..4].iter().all(|c|*c==[0,0]));}
        rows.push(format!("{{\"case\":\"{name}\",\"max_abs_error\":{max},\"eligible\":{},\"passed\":true}}",measured.eligible_skin_samples));
    }
    fs::write(report,format!("{{\"scope\":\"source host-analysis metadata parity against actual production template, not image pixel acceptance\",\"reference\":{reference},\"cases\":[{}]}}",rows.join(","))).unwrap();
}
