use super::{CompositionPlan,stages::Operation};
use anyhow::Result;
pub(super) fn build(plan:&mut CompositionPlan,current:&mut usize)->Result<()> {
    let p=plan.params;let size=plan.size;let masks=plan.refs[1];
    if p.face_hl[0]>0. || p.body_hl[0]>0. {
        *current=super::hlf::append(plan,*current,masks)?;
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
    Ok(())
}
