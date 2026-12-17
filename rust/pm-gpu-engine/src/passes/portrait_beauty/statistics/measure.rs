use super::*;
use crate::{passes::skin_tone::SkinMeanPixels, SourceEncoding};
use pm_render_contract::gpu_abi::color_constants::REC601_LUMA;
use pm_render_contract::semantics::{
    body_unification_coverage, FaceMaskChannel, LocalToneSemantic, BANK_STRIDE,
    FACE_MASK_CHANNELS, FACE_PROTECTION, PERSON_SLOTS, SEMANTICS_PER_SLOT,
};
use pm_render_contract::MAX_SOURCE_DIMENSION;
#[derive(Default)]
struct Samples {face:[Vec<f32>;3],body:[Vec<f32>;3]}
fn median(values:&mut [f32])->f32 {let mid=values.len()/2;values.select_nth_unstable_by(mid,|a,b|a.total_cmp(b));values[mid]}
fn validate_mask(mask:StatisticsMask<'_>,channels:u32)->Result<()> {
    ensure!(mask.channels==channels&&mask.extent[0]>0&&mask.extent[1]>0&&mask.extent[0].max(mask.extent[1])<=MAX_SOURCE_DIMENSION,"portrait statistics invalid mask shape/channels");
    ensure!(mask.bytes.len() as u64==u64::from(mask.extent[0])*u64::from(mask.extent[1])*u64::from(channels),"portrait statistics mask byte count mismatch");Ok(())
}
fn at(mask:StatisticsMask<'_>,nx:f32,ny:f32)->usize {
    let x=((nx*mask.extent[0] as f32) as usize).min(mask.extent[0] as usize-1);
    let y=((ny*mask.extent[1] as f32) as usize).min(mask.extent[1] as usize-1);(y*mask.extent[0] as usize+x)*mask.channels as usize
}
fn add(samples:&mut Samples,is_face:bool,value:[f32;3]) {let vectors=if is_face {&mut samples.face} else {&mut samples.body};for c in 0..3 {vectors[c].push(value[c]);}}
pub fn measure_portrait_statistics(source:StatisticsSource<'_>,face:Option<StatisticsMask<'_>>,semantics:Option<StatisticsMask<'_>>,key:StatisticsKey)->Result<Option<PortraitStatistics>> {
    key.validate()?;
    ensure!(source.origin.amount()?.to_bits()==key.denoise_bits,"portrait statistics source blend provenance mismatch");
    let [w,h]=source.pixels.extent;ensure!(w>0&&h>0&&w.max(h)<=512,"portrait statistics require original <=512 linear source mip");let n=(w*h) as usize;
    match &source.pixels.pixels {SkinMeanPixels::LinearF32(p)=>ensure!(p.len()==n,"portrait statistics source count mismatch"),SkinMeanPixels::EncodedF16 {rgba,..}=>ensure!(rgba.len()==n*8,"portrait statistics f16 source count mismatch")}
    if let Some(m)=face {validate_mask(m,FACE_MASK_CHANNELS as u32)?;ensure!(key.mask_revision>0,"portrait statistics unrevisioned face mask");} else {ensure!(key.mask_revision==0,"portrait statistics face data missing for its revision");}
    if let Some(m)=semantics {validate_mask(m,BANK_STRIDE as u32)?;ensure!(key.semantic_revision>0,"portrait statistics unrevisioned semantic mask");} else {ensure!(key.semantic_revision==0,"portrait statistics semantic data missing for its revision");}
    if face.is_none()&&semantics.is_none() {return Ok(None);}
    let face=face.filter(|m|m.extent[0]>1||m.extent[1]>1);
    let mut groups:[Samples;PERSON_SLOTS+1]=std::array::from_fn(|_|Samples::default());let mut mean_sum=0f64;let mut eligible=0u32;
    for y in 0..h {let ny=(y as f32+0.5)/h as f32;for x in 0..w {let nx=(x as f32+0.5)/w as f32;let index=(y*w+x) as usize;
        let rgb=match &source.pixels.pixels {SkinMeanPixels::LinearF32(p)=>[p[index][0],p[index][1],p[index][2]],SkinMeanPixels::EncodedF16 {rgba,encoding}=>std::array::from_fn(|c| {let o=index*8+c*2;let v=half::f16::from_bits(u16::from_le_bytes(rgba[o..o+2].try_into().unwrap())).to_f32();if *encoding==SourceEncoding::GammaSrgb {colour::decode(v)} else {v}})};
        let mut pixel_lab=None;
        if let Some(mask)=face {
            let i=at(mask,nx,ny);
            let f=mask.bytes[i+FaceMaskChannel::FaceSkinAndNeck.as_usize()] as f32*(1.0f32/255.);
            let protection=mask.bytes[i+FaceMaskChannel::Protection.as_usize()] as f32*(1.0f32/255.);
            let b=mask.bytes[i+FaceMaskChannel::BodySkin.as_usize()] as f32*(1.0f32/255.);
            let fw=f*(1.-protection);let bw=b*(1.-protection);
            if fw.max(bw)>0.5 {let [r,g,b]=rgb.map(|v|colour::encode(v)*255.);mean_sum+=f64::from(REC601_LUMA[0]*r+REC601_LUMA[1]*g+REC601_LUMA[2]*b);eligible+=1;}
            if fw>0.5||bw>0.5 {let lab=colour::lab(rgb);pixel_lab=Some(lab);add(&mut groups[PERSON_SLOTS],fw>0.5,lab);}
        }
        if let Some(mask)=semantics {
            let i=at(mask,nx,ny);
            for person in 0..PERSON_SLOTS {
                let base=i+person*SEMANTICS_PER_SLOT;
                let f=mask.bytes[base+LocalToneSemantic::FaceSkin.as_usize()];
                let b=body_unification_coverage(
                    mask.bytes[base+LocalToneSemantic::BodySkin.as_usize()],
                    mask.bytes[base+LocalToneSemantic::NeckSkin.as_usize()],
                );
                if f<=127&&b<=127 {continue;}
                let protection=FACE_PROTECTION.into_iter().map(|sem|mask.bytes[base+sem.as_usize()]).max().unwrap();
                if protection>=64 {continue;}
                let lab=*pixel_lab.get_or_insert_with(||colour::lab(rgb));add(&mut groups[person],f>127,lab);
            }
        }
    }}
    let counts=std::array::from_fn(|i|[groups[i].face[0].len() as u32,groups[i].body[0].len() as u32]);
    let mut face_medians:[Option<[f32;3]>;PERSON_SLOTS+1]=[None;PERSON_SLOTS+1];let mut body_medians:[Option<[f32;3]>;PERSON_SLOTS+1]=[None;PERSON_SLOTS+1];
    for i in 0..PERSON_SLOTS+1 {if counts[i][0]>=16 {face_medians[i]=Some(std::array::from_fn(|c|median(&mut groups[i].face[c])));}if counts[i][1]>=16 {body_medians[i]=Some(std::array::from_fn(|c|median(&mut groups[i].body[c])));}}
    let mut deltas=[[0.;4];PERSON_SLOTS+1];for i in 0..PERSON_SLOTS+1 {if let (Some(f),Some(b))=(face_medians[i].or(face_medians[PERSON_SLOTS]),body_medians[i]) {deltas[i]=[((f[0]-b[0])*0.72).clamp(-14.12,14.12),((f[1]-b[1])*0.85).clamp(-18.,18.),((f[2]-b[2])*0.85).clamp(-22.,22.),1.];}}
    let mean=if eligible>=16 {(mean_sum/f64::from(eligible)) as f32} else {160.};
    Ok(Some(PortraitStatistics {key,mean:SkinToneStats::new(mean.clamp(0.,255.))?,deltas,counts,eligible_skin_samples:eligible,has_semantics:semantics.is_some()}))
}
