use super::{CompositionPlan,stages::{Operation,TextureRef::*,uniform}};
use anyhow::Result;
pub(super) fn build(plan:&mut CompositionPlan,current:&mut usize)->Result<()> {
    let p=plan.params;let size=plan.size;let groups=size.map(|v|v.div_ceil(8));let masks=plan.refs[1];
    if p.repair[3]!=0. {
        let texture=super::super::texture::TexturePlan::new(size[0],size[1],&super::super::texture::TextureParams {amount:p.repair[3],reserved:[0.;3]},super::super::resource_plan::MaskCoverage::Present)?;
        let horizontal=plan.byte("texture horizontal");let out=plan.byte("signed texture u8");let u=uniform(size,[p.repair[3]/100.,texture.step,0.,0.],&[0;32]);
        plan.compute("texture","horizontal",vec![(3,Image(*current)),(4,Image(*current)),(5,Image(masks)),(10,Write(horizontal))],13,u.clone(),false,groups);
        plan.compute("texture","finish_byte",vec![(3,Image(horizontal)),(4,Image(*current)),(5,Image(masks)),(10,Write(out))],13,u,false,groups);*current=out;
    }
    if p.face_hl[0]>0. || p.body_hl[0]>0. {
        let u=super::super::blur::FrequencyUniform::new(size[0],size[1],&p);let u=bytemuck::bytes_of(&u).to_vec();
        let dh=plan.byte("frequency decomposition H");let dv=plan.byte("frequency decomposition V");let sh=plan.byte("frequency surface H");let sv=plan.byte("frequency surface V");let out=plan.byte("HLFreq u8");
        for (entry,previous,dest) in [("decompose_h",*current,dh),("decompose_v",dh,dv),("surface_h",dv,sh),("surface_v",sh,sv)] {
            let mut bindings=vec![(3,Image(previous)),(5,Image(masks)),(8,Write(dest))];if entry.starts_with("decompose") {bindings.push((4,Image(*current)));}
            plan.compute("frequency",entry,bindings,11,u.clone(),false,groups);
        }
        plan.compute("frequency","reconstruct",vec![(4,Image(*current)),(5,Image(masks)),(6,Image(dv)),(7,Image(sv)),(8,Write(out))],11,u,false,groups);*current=out;
    }
    let runtime_active=size.iter().all(|v|*v>=4) && p.moisturize[..2].iter().any(|v|v.abs()>0.00001);
    if runtime_active && !plan.moisture.is_identity() {
        let out=plan.byte("runtime moisturized u8");
        // All packed-buffer subdispatches are exposed; their native plan carries
        // exact buffer lifetimes and physical reuse separately from byte textures.
        let count=plan.moisture.dispatches();
        for i in 0..count {plan.record(if i==0 {"moisture build"} else if i+1==count {"moisture finish"} else {"moisture packed stage"},&[*current],if i+1==count {std::slice::from_ref(&out)} else {&[]});}
        plan.uniform_bytes+=count as u64*80;plan.operations.push(Operation::Moisture {current:*current,output:out});*current=out;
    }
    let clarity=p.unify[2]/100.;
    if clarity.abs()>0.001 && (!runtime_active || !plan.moisture.is_identity()) {
        let area=size[0] as f32*size[1] as f32;let scale=if area>4_000_000. {(area/4_000_000.).sqrt()} else {1.};let out=plan.byte("clarity u8");
        if runtime_active {
            plan.compute("runtime_clarity","finish",vec![(0,Image(*current)),(1,Mask),(3,Write(out))],4,uniform(size,[clarity,0.730000019*scale,0.,0.],&[]),false,groups);
        } else {
            plan.compute("clarity","finish_byte",vec![(4,Image(*current)),(5,Image(masks)),(10,Write(out))],13,uniform(size,[clarity,0.730000019*scale,0.,0.],&[0;32]),false,groups);
        }
        *current=out;
    }
    Ok(())
}
