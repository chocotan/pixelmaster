//! CPU profile parsing/matrix/LUT preparation only. CPU image evaluator is unchanged.
#[cfg(test)]
#[path="gpu_tests.rs"]
mod tests;
use super::{apply::*,*};
use anyhow::ensure;
pub use pm_gpu_engine::raw_publication::dcp::{DcpKey,DcpTable,PreparedDcp};
use sha2::{Digest,Sha256};
use std::sync::Arc;

/// The bytes are hashed and parsed together, so the key cannot describe another payload.
/// `original` supplies only actual source encoding/WB, never pixel processing or copies.
/// Source identity and crop are exactly those of the caller's RawImagePlan.
pub fn prepare_raw_dcp(bytes:&[u8],original:&DecodedImage,raw_meta:Option<&RawColorMeta>,
    source:(u64,u64),crop:[u32;4],profile_amount:f32,prepared_revision:u64)->Result<Arc<PreparedDcp>> {
    prepare_raw_dcp_with_kelvin(bytes,original,raw_meta,source,crop,profile_amount,None,prepared_revision)
}

/// Prepare GPU DCP matrices/tables using an explicit active white-balance `kelvin_override`
/// (falling back to `original.as_shot_wb` when `None` or `<= 0`) for dual-illuminant interpolation.
pub fn prepare_raw_dcp_with_kelvin(bytes:&[u8],original:&DecodedImage,raw_meta:Option<&RawColorMeta>,
    source:(u64,u64),crop:[u32;4],profile_amount:f32,kelvin_override:Option<f32>,prepared_revision:u64)->Result<Arc<PreparedDcp>> {
    ensure!(bytes.len()as u64<=MAX_DCP_BYTES,"DCP profile exceeds 64 MiB");
    let profile=parse_dcp(bytes)?;
    ensure!(original.is_linear(),"RAW DCP requires the developed linear sRGB domain");
    ensure!([original.width,original.height]==[crop[2],crop[3]],"RAW DCP crop differs from the developed source");
    let kelvin=kelvin_override.filter(|k|k.is_finite()&&*k>0.0)
        .or_else(||original.as_shot_wb.map(|wb|wb.kelvin).filter(|k|k.is_finite()&&*k>0.0))
        .unwrap_or(5500.0);
    let tint=if kelvin_override.is_some_and(|k|k.is_finite()&&k>0.0) {0.0} else {original.as_shot_wb.map_or(0.0,|wb|wb.tint)};
    let key=DcpKey{profile_sha256:Sha256::digest(bytes).into(),prepared_revision,source,crop,
        wb_kelvin_bits:kelvin.to_bits(),wb_tint_bits:tint.to_bits(),profile_amount_bits:profile_amount.to_bits()};
    prepare_profile(&profile,key,raw_meta,original.is_linear())
}
fn prepare_profile(profile:&DcpProfile,key:DcpKey,raw_meta:Option<&RawColorMeta>,linear:bool)->Result<Arc<PreparedDcp>> {
    let g=profile.illuminant_weight(f32::from_bits(key.wb_kelvin_bits)as f64);
    let input=profile.srgb_to_prophoto_matrix(if linear{raw_meta}else{None},g);
    let output=to_f32_mat(mat3_mul(XYZ_D65_TO_SRGB,mat3_mul(BRADFORD_D50_TO_D65,PROPHOTO_TO_XYZ_D50)));
    let hue=match (&profile.hue_sat_map[0],&profile.hue_sat_map[1]) {
        (Some(a),Some(b))=>HsvTable::blend(a,b,g).or_else(||Some(a.clone())),
        (Some(a),None)=>Some(a.clone()),(None,Some(b))=>Some(b.clone()),(None,None)=>None,
    };
    let table=|t:HsvTable|->Result<DcpTable> {Ok(DcpTable{dimensions:[u32::try_from(t.hue_divisions)?,
        u32::try_from(t.sat_divisions)?,u32::try_from(t.val_divisions)?],srgb_value:t.srgb_value,data:t.data})};
    let curve=profile.tone_curve.as_deref().map(|points|ToneCurveLut::from_points(points).lut);
    PreparedDcp::from_components(key,input,output,hue.map(table).transpose()?,profile.look_table.clone().map(table).transpose()?,
        curve,2.0f32.powf(profile.baseline_exposure_offset as f32),linear)
}
