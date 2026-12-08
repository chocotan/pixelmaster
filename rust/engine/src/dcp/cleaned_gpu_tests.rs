//! Direct-F32 test oracle: reused CPU profile helpers, no intermediate F16 image.
use super::*;
use super::apply::*;
use std::{fs,path::PathBuf};
#[test]
#[ignore="test-only reference for the real RawNIND/Native product caller"]
fn export_cleaned_float_oracle()->Result<()> {
    let prefix=PathBuf::from(std::env::var_os("PM_RAW_DCP_CLEANED_ORACLE").context("explicit cleaned oracle prefix")?);
    let config:serde_json::Value=serde_json::from_slice(&fs::read(prefix.with_extension("json"))?)?;
    let profile=load_dcp(&prefix.with_extension("dcp"))?;
    let bytes=fs::read(prefix.with_extension("input"))?;
    anyhow::ensure!(bytes.len()%16==0,"cleaned oracle RGBA F32 layout");
    let source:Vec<f32>=bytes.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();
    let kelvin=config["kelvin"].as_f64().context("WB kelvin")?;let amount=config["amount"].as_f64().context("profile amount")?as f32;
    let metadata:Option<RawColorMeta>=config.get("rgb_cam").filter(|v|!v.is_null()).map(|m|->Result<_>{Ok(RawColorMeta{make:String::new(),model:String::new(),rgb_cam:serde_json::from_value(m.clone())?})}).transpose()?;
    let g=profile.illuminant_weight(kelvin);let m_in=profile.srgb_to_prophoto_matrix(metadata.as_ref(),g);
    let m_out=to_f32_mat(mat3_mul(XYZ_D65_TO_SRGB,mat3_mul(BRADFORD_D50_TO_D65,PROPHOTO_TO_XYZ_D50)));
    let hue=match(&profile.hue_sat_map[0],&profile.hue_sat_map[1]){(Some(a),Some(b))=>HsvTable::blend(a,b,g).or_else(||Some(a.clone())),(Some(a),None)=>Some(a.clone()),(None,Some(b))=>Some(b.clone()),_=>None};
    let curve=profile.tone_curve.as_deref().map(ToneCurveLut::from_points);let exp=2f32.powf(profile.baseline_exposure_offset as f32);let k=(amount/100.).clamp(0.,2.);
    let mut output=Vec::with_capacity(source.len());
    for pixel in source.chunks_exact(4) {
        let original=[pixel[0],pixel[1],pixel[2]];
        let rgb=if k<=1e-5 {original}else {
            let mut pp=mul_mat3_f32(&m_in,original);
            if let Some(hs)=&hue {pp=hs.apply(pp);}
            if (exp-1.).abs()>1e-6 {pp=pp.map(|v|v*exp);}
            if let Some(look)=&profile.look_table {pp=look.apply(pp);}
            if let Some(tc)=&curve {pp=tc.apply_hue_preserving(pp);}
            let dcp=mul_mat3_f32(&m_out,pp);
            [0,1,2].map(|c|(original[c]+(dcp[c]-original[c])*k).max(0.))
        };
        output.extend([rgb[0],rgb[1],rgb[2],pixel[3]]);
    }
    let bytes:Vec<u8>=output.iter().flat_map(|v|v.to_le_bytes()).collect();fs::write(prefix.with_extension("output"),bytes)?;Ok(())
}
