use super::CompositionPlan;
use super::super::{surface_plan::SurfacePlan,correction::{CorrectionPlan,CorrectionImage}};
use anyhow::Result;
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub enum TextureRef {Original,Mask,HlfMask,Fields,Occupancy,Output,Image(usize),Write(usize)}
#[derive(Clone,Debug)]
pub struct Compute {
    pub module:&'static str,pub entry:&'static str,pub textures:Vec<(u32,TextureRef)>,
    pub uniform_binding:u32,pub uniform:Vec<u8>,pub table:bool,pub workgroups:[u32;2],
    /// Exact binary64-derived resize coefficients, charged with the stage buffers.
    pub data:Vec<u8>,
}
#[derive(Clone,Debug)]
pub enum Operation {
    Compute(Compute),
    Correction {output:usize,scratch:Vec<usize>},
    Unification {current:usize,output:usize,dominant:usize},
    Moisture {current:usize,output:usize},
}
pub(super) fn uniform(size:[u32;2],controls:[f32;4],extra:&[u8])->Vec<u8> {
    let mut bytes=bytemuck::cast_slice(&[size[0],size[1],0,0]).to_vec();bytes.extend_from_slice(bytemuck::cast_slice(&controls));bytes.extend_from_slice(extra);bytes
}
pub(super) fn build(plan:&mut CompositionPlan,force_references:bool)->Result<()> {
    use TextureRef::*;
    let p=plan.params;let size=plan.size;let groups=size.map(|v|v.div_ceil(8));
    let refs=std::array::from_fn(|i|plan.byte(["original bytes","native masks","reference horizontal","reference temporary","original fine","original coarse","original regional","original wide"][i]));plan.refs=refs;
    let [src,masks,_,_,fine,coarse,regional,wide]=refs;
    plan.compute("prepare","prepare",vec![(0,Original),(1,Mask),(2,Fields),(3,Occupancy),(11,Write(src)),(12,Write(masks))],15,uniform(size,[0.;4],&[0;16]),false,groups);
    let needs_refs=[p.smooth[0],p.smooth[2],p.smooth[3],p.repair[0],p.repair[1],p.repair[2],p.unify[0],p.unify[1]].iter().any(|v|*v>0.);
    if needs_refs || force_references {
        let reference=SurfacePlan::references(size[0],size[1],super::super::resource_plan::MaskCoverage::Present)?;
        for stage in reference.stages.iter().skip(1) {
            let mut bindings=match stage.entry {
                "triangular"=>vec![(3,Image(refs[stage.source.unwrap() as usize]))],
                "skin_reference"=>vec![(5,Image(masks)),(7,Image(coarse))],
                _=>vec![(5,Image(masks)),(8,Image(regional))],
            };
            bindings.push((10,Write(refs[stage.output.unwrap() as usize])));
            let mut extra=bytemuck::cast_slice(&stage.blur).to_vec();extra.extend_from_slice(&[0;16]);
            plan.compute("surface",stage.entry,bindings,13,uniform(size,[0.;4],&extra),false,groups);
        }
    }
    let cp=super::correction_params(&p);let correction=CorrectionPlan::byte(size[0],size[1],&cp,super::super::resource_plan::MaskCoverage::Present)?;
    let mut current=src;
    if !correction.is_identity() {
        let first=plan.stages.len();let out=plan.byte("post pouch");
        let scratch:Vec<_>=correction.images.iter().map(|i|plan.byte(match i {CorrectionImage::Hessian=>"hessian",CorrectionImage::Blemish=>"blemish",_=>"pouch box"})).collect();
        let get=|id|scratch[correction.images.iter().position(|v|*v==id).unwrap()];
        let mut before=src;
        if cp.degrees[0]>0. {
            let h=get(CorrectionImage::Hessian);let b=if cp.degrees[1]>0. {get(CorrectionImage::Blemish)} else {out};
            plan.record("hessian",&[src],&[h]);plan.record("blemish",&[src,masks,fine,coarse,h],&[b]);before=b;
        }
        if cp.degrees[1]>0. {let bx=get(CorrectionImage::PouchBox);plan.record("pouch_box",&[coarse],&[bx]);plan.record("pouch",&[masks,fine,before,bx],&[out]);}
        // The public leaf leases all scratch as disjoint for its entire call.
        for &i in &scratch {plan.images[i].first_dispatch=first;plan.images[i].last_dispatch=plan.stages.len()-1;}
        plan.images[out].first_dispatch=first;
        for i in [src,masks,fine,coarse] {plan.images[i].last_dispatch=plan.images[i].last_dispatch.max(plan.stages.len()-1);}
        plan.uniform_bytes+=correction.uniform_bytes();plan.operations.push(Operation::Correction {output:out,scratch});current=out;
    }
    if p.smooth[0]>0. || p.smooth[2]>0. {
        let out=plan.byte("surface neutral bytes");let effects=[p.smooth[0].max(0.)/100.,p.smooth[1].max(0.)/100.,p.smooth[2].max(0.)/100.,0.];
        // blur=[0;4], bank=[0;4] (populated at dispatch time from CompositionInputs / StreamEpoch semantics).
        let extra=[0u8;32];
        plan.compute("surface","finish_byte",vec![(2,Fields),(4,Image(current)),(5,Image(masks)),(6,Image(fine)),(7,Image(coarse)),(8,Image(regional)),(9,Image(wide)),(10,Write(out))],13,uniform(size,effects,&extra),false,groups);
        current=out;
    }
    let needs_dom=p.smooth[3]>0. || [p.unify[0],p.unify[1],p.repair[2]].iter().any(|v|*v>0.);
    let dominant=if needs_dom {
        let rows=plan.image("dominant rows",wgpu::TextureFormat::Rgba32Float,[2,12]);let dom=plan.image("global dominant",wgpu::TextureFormat::Rgba32Float,[2,1]);
        plan.compute("glow","dominant_rows",vec![(1,Image(masks)),(2,Image(regional)),(9,Write(rows))],12,uniform(size,[0.;4],&[]),false,[2,12]);
        plan.compute("glow","dominant_finish",vec![(5,Image(rows)),(10,Write(dom))],12,vec![],false,[2,1]);dom
    } else {0};
    if p.smooth[3]>0. {
        let horizontal=plan.byte("glow luma horizontal");let water=plan.byte("water u8");let u=uniform(size,[p.smooth[3]*0.01,0.,0.,0.],&[]);
        plan.compute("glow","luma_horizontal",vec![(0,Image(current)),(1,Image(masks)),(8,Write(horizontal))],12,u.clone(),false,groups);
        plan.compute("glow","water_byte",vec![(0,Image(current)),(1,Image(masks)),(2,Image(regional)),(3,Image(wide)),(4,Image(horizontal)),(6,Image(dominant)),(14,Write(water))],12,u,false,groups);current=water;
    }
    if [p.unify[0],p.unify[1],p.repair[2]].iter().any(|v|*v>0.) {
        let out=plan.byte("deoil unification u8");plan.record("deoil_unification",&[current,masks,fine,coarse,regional,wide,dominant],&[out]);plan.uniform_bytes+=super::super::unification::UNIFORM_BYTES as u64;
        plan.operations.push(Operation::Unification {current,output:out,dominant});current=out;
    }
    super::late::build(plan,&mut current)?;
    plan.final_byte=current;
    // ROI composites tag every touched pixel with alpha 255; legacy Body (no atlas) never does.
    let strict_alpha_exit=plan.is_hlf_only()
        && matches!(&plan.face_hlf,super::super::hlf_math::FaceHlfPlan::PerFaceRoi {body_planned,..} if *body_planned || p.body_hl[0]<=0.);
    plan.compute("exit","finish",vec![(0,Original),(1,Mask),(2,Fields),(3,Image(current)),(4,Output)],5,uniform(size,[p.repair[1].max(0.),if strict_alpha_exit {1.} else {0.},0.,0.],&[]),false,groups);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{uniforms::beauty::BeautyParams, passes::portrait_beauty::resource_plan::MaskCoverage};

    #[test]
    fn glow_uniform_keeps_native_percentage_rounding() {
        let mut params = BeautyParams::default();
        params.smooth[3] = 73.;
        let plan = CompositionPlan::new(127, 67, &params, MaskCoverage::Present).unwrap();
        let uploads: Vec<_> = plan.operations.iter().filter_map(|op| match op {
            Operation::Compute(c) if c.module == "glow" && matches!(c.entry, "luma_horizontal" | "water_byte") => Some(c),
            _ => None,
        }).collect();
        assert_eq!(uploads.len(), 2);
        for upload in uploads {
            let bits = u32::from_ne_bytes(upload.uniform[16..20].try_into().unwrap());
            // Native u6_pb_water.ll %a1681 multiplies by the f32 reciprocal; division differs by one ULP.
            assert_eq!(bits, 0x3f3ae147);
            assert_ne!(bits, (73.0f32 / 100.).to_bits());
        }
    }
}
