//! Test-only stage evidence calls the existing CPU helpers, never product image rendering.
use super::*;
use serde_json::json;
use std::{fs,path::{Path,PathBuf}};
fn floats(values:&[f32])->Vec<u8> {values.iter().flat_map(|v|v.to_le_bytes()).collect()}
fn fixture_bytes(mode:usize)->Vec<u8> {
    let mut tags:Vec<(u16,u16,u32,Vec<u8>)>=vec![];
    let mut add=|tag,ty,count,data|tags.push((tag,ty,count,data));
    let matrix=[0.68f32,0.22,0.0642,0.17,0.77,0.06,0.04,0.15,0.6351];
    add(if mode==7{TAG_COLOR_MATRIX_1}else{TAG_FORWARD_MATRIX_1},11,9,floats(&matrix));
    add(TAG_CALIBRATION_ILLUMINANT_1,3,1,17u16.to_le_bytes().to_vec());
    if mode>=1 {
        add(if mode==7{TAG_COLOR_MATRIX_2}else{TAG_FORWARD_MATRIX_2},11,9,floats(&[0.71,0.18,0.0742,0.12,0.83,0.05,0.02,0.11,0.6951]));
        add(TAG_CALIBRATION_ILLUMINANT_2,3,1,21u16.to_le_bytes().to_vec());
    }
    if mode>=2 {
        let dims:Vec<u8>=[6u32,3,3].into_iter().flat_map(u32::to_le_bytes).collect();
        add(TAG_PROFILE_HUE_SAT_MAP_DIMS,4,3,dims.clone());
        for illum in 0..2 {
            let data:Vec<f32>=(0..3).flat_map(|v|(0..6).flat_map(move|h|(0..3).flat_map(move|s|[
                (h as f32-2.0)*1.3*(illum as f32+1.0),1.0+s as f32*0.027,1.0-v as f32*0.019+illum as f32*0.013]))).collect();
            add(if illum==0{TAG_PROFILE_HUE_SAT_MAP_DATA_1}else{TAG_PROFILE_HUE_SAT_MAP_DATA_2},11,data.len()as u32,floats(&data));
        }
        add(TAG_PROFILE_HUE_SAT_MAP_ENCODING,4,1,(u32::from(mode>=3)).to_le_bytes().to_vec());
        if mode>=4 {
            add(TAG_PROFILE_LOOK_TABLE_DIMS,4,3,dims);
            let data:Vec<f32>=(0..54).flat_map(|i|[((i/3)%6)as f32*0.8-2.0,1.04,0.94+(i%3)as f32*0.018]).collect();
            add(TAG_PROFILE_LOOK_TABLE_DATA,11,data.len()as u32,floats(&data));
            add(TAG_PROFILE_LOOK_TABLE_ENCODING,4,1,1u32.to_le_bytes().to_vec());
        }
    }
    if mode>=5 {add(TAG_PROFILE_TONE_CURVE,11,10,floats(&[0.,0.,0.13,0.09,0.42,0.48,0.77,0.88,1.,1.]));}
    if mode>=6 {add(TAG_BASELINE_EXPOSURE_OFFSET,11,1,floats(&[0.27]));}
    tags.sort_by_key(|t|t.0);
    let mut out=b"IIRC".to_vec();out.extend(8u32.to_le_bytes());out.extend((tags.len()as u16).to_le_bytes());
    let start=10+tags.len()*12+4;let mut payload=vec![];
    for(tag,ty,count,data)in tags {
        out.extend(tag.to_le_bytes());out.extend(ty.to_le_bytes());out.extend(count.to_le_bytes());
        if data.len()<=4 {let mut slot=[0u8;4];slot[..data.len()].copy_from_slice(&data);out.extend(slot);}
        else {out.extend(((start+payload.len())as u32).to_le_bytes());payload.extend(data);}
    }
    out.extend(0u32.to_le_bytes());out.extend(payload);out
}
fn original()->DecodedImage {
    let mut values=vec![];
    for i in 0..577u32 {
        let rgb=match i%11 {
            0=>[0.,0.,0.],1=>[0.18;3],2=>[1.;3],3=>[3.75,1.1,0.1],4=>[-0.13,0.4,0.03],
            5=>[0.3,0.3,0.3+0.00000005],6=>[0.001,0.5,0.9],
            _=>[(i*47%997)as f32/997.,(i*73%991)as f32/991.,(i*113%983)as f32/983.],
        };
        values.extend([rgb[0],rgb[1],rgb[2],match i%3{0=>0.,1=>0.375,_=>1.}]);
    }
    DecodedImage{width:577,height:1,pixels_f16:values.iter().flat_map(|v|half::f16::from_f32(*v).to_le_bytes()).collect(),
        encoding:crate::SourceEncoding::LinearSrgb,as_shot_wb:None,format:"DCP-oracle".into(),exif:Default::default(),optical:None}
}
fn export_case(dir:&Path,name:&str,bytes:&[u8],mut base:DecodedImage,kelvin:f32,amount:f32,meta:Option<&RawColorMeta>)->Result<serde_json::Value> {
    base.as_shot_wb=Some(crate::raw::AsShotWb{kelvin,tint:0.});
    let profile=parse_dcp(bytes)?;let g=profile.illuminant_weight(kelvin as f64);
    let prepared=prepare_raw_dcp(bytes,&base,meta,(71,9),[0,0,base.width,base.height],amount,1)?;
    let m_in=profile.srgb_to_prophoto_matrix(if base.is_linear(){meta}else{None},g);
    let m_out=to_f32_mat(mat3_mul(XYZ_D65_TO_SRGB,mat3_mul(BRADFORD_D50_TO_D65,PROPHOTO_TO_XYZ_D50)));
    let hue=match(&profile.hue_sat_map[0],&profile.hue_sat_map[1]){(Some(a),Some(b))=>HsvTable::blend(a,b,g).or_else(||Some(a.clone())),(Some(a),None)=>Some(a.clone()),(None,Some(b))=>Some(b.clone()),_=>None};
    let curve=profile.tone_curve.as_deref().map(ToneCurveLut::from_points);
    let exp=2f32.powf(profile.baseline_exposure_offset as f32);
    let input:Vec<f32>=base.pixels_f16.chunks_exact(2).map(|b|half::f16::from_le_bytes(b.try_into().unwrap()).to_f32()).collect();
    let mut stages:Vec<Vec<f32>>=(0..7).map(|_|Vec::new()).collect();
    for px in input.chunks_exact(4) {
        let orig=[px[0],px[1],px[2]];let mut pp=mul_mat3_f32(&m_in,orig);
        stages[0].extend([pp[0],pp[1],pp[2],px[3]]);
        if let Some(hs)=&hue {pp=hs.apply(pp);}stages[1].extend([pp[0],pp[1],pp[2],px[3]]);
        if (exp-1.0).abs()>1e-6 {pp=pp.map(|v|v*exp);}stages[2].extend([pp[0],pp[1],pp[2],px[3]]);
        if let Some(look)=&profile.look_table {pp=look.apply(pp);}stages[3].extend([pp[0],pp[1],pp[2],px[3]]);
        if let Some(tc)=&curve {pp=tc.apply_hue_preserving(pp);}stages[4].extend([pp[0],pp[1],pp[2],px[3]]);
        let out=mul_mat3_f32(&m_out,pp);stages[5].extend([out[0],out[1],out[2],px[3]]);
        let k=(amount/100.).clamp(0.,2.);let out=if k<=1e-5{orig}else{[0,1,2].map(|c|(orig[c]+(out[c]-orig[c])*k).max(0.))};
        stages[6].extend([out[0],out[1],out[2],px[3]]);
    }
    let path=dir.join(name);fs::create_dir_all(&path)?;
    fs::write(path.join("profile.dcp"),bytes)?;fs::write(path.join("input.f32"),floats(&input))?;
    fs::write(path.join("cpu.f16"),profile.apply_to_decoded(&base,meta,amount).pixels_f16)?;
    for(i,values)in stages.iter().enumerate(){fs::write(path.join(format!("stage-{i}.f32")),floats(values))?;}
    Ok(json!({"name":name,"width":base.width,"height":base.height,"kelvin":kelvin,"amount":amount,"profile_sha256":format!("{:x}",Sha256::digest(bytes)),
        "payload_sha256":format!("{:x}",Sha256::digest(floats(prepared.payload()))),"payload_bytes":prepared.payload_bytes(),"raw_meta":meta.map(|m|m.rgb_cam)}))
}
#[test]
fn profile_preparation_key_pins_real_contents_strength_wb_and_revision()->Result<()> {
    let bytes=fixture_bytes(6);let original=original();let p=prepare_raw_dcp(&bytes,&original,None,(71,9),[0,0,577,1],37.,1)?;
    assert_eq!(p.key().profile_sha256,<[u8;32]>::from(Sha256::digest(&bytes)));
    assert_eq!(p.payload_bytes(),(54*3*2+4096)*4);
    let mut other=prepare_raw_dcp(&bytes,&original,None,(71,9),[0,0,577,1],37.,2)?;assert_ne!(p,other);
    other=prepare_raw_dcp(&bytes,&original,None,(71,9),[0,0,577,1],100.,1)?;assert_ne!(p,other);
    let mut warm=original;warm.as_shot_wb=Some(crate::raw::AsShotWb{kelvin:2856.,tint:0.});
    other=prepare_raw_dcp(&bytes,&warm,None,(71,9),[0,0,577,1],37.,1)?;assert_ne!(p,other);Ok(())
}
#[test]
#[ignore="writes pinned CPU stage oracle to an explicit QA directory"]
fn export_cpu_stage_oracle()->Result<()> {
    let dir=PathBuf::from(std::env::var_os("PM_RAW_DCP_CPU_ORACLE").context("explicit CPU oracle path")?);fs::create_dir_all(&dir)?;
    let mut rows=vec![];
    for mode in 0..=7 {for kelvin in [2856.,4700.,6504.] {for amount in [0.,37.,100.,200.] {
        let name=format!("mode-{mode}-wb-{kelvin}-strength-{amount}");
        rows.push(export_case(&dir,&name,&fixture_bytes(mode),original(),kelvin,amount,None)?);
    }}}
    let meta=RawColorMeta{make:"real camera matrix".into(),model:"fixture".into(),rgb_cam:[[1.6360618,-0.44861874,-0.187443],[-0.11516476,1.4889708,-0.37380603],[-0.004740228,-0.32360125,1.3283415]]};
    for mode in [0,1,6,7] {for kelvin in [2856.,4700.,6504.] {for amount in [0.,37.,100.,200.] {
        rows.push(export_case(&dir,&format!("camera-matrix-{mode}-wb-{kelvin}-strength-{amount}"),&fixture_bytes(mode),original(),kelvin,amount,Some(&meta))?);
    }}}
    let local=fs::read(std::env::var_os("PM_RAW_DCP_LOCAL_PROFILE").context("pinned real local profile")?)?;
    for amount in [0.,37.,100.] {rows.push(export_case(&dir,&format!("local-camera-profile-{amount}"),&local,original(),4700.,amount,None)?);}
    fs::write(dir.join("cases.json"),serde_json::to_vec_pretty(&rows)?)?;Ok(())
}
