use super::{CompositionPlan, stages::Operation};
use anyhow::Result;

pub(super) fn build(plan: &mut CompositionPlan, current: &mut usize) -> Result<()> {
    // Both the full and streamed paths feed the moisturized bytes into HLF.
    *current = append_moisture(plan, *current);
    if plan.params.face_hl[0] > 0. || plan.params.body_hl[0] > 0. {
        let masks = plan.refs[1];
        *current = super::hlf::append(plan, *current, masks)?;
    }
    Ok(())
}

fn append_moisture(plan: &mut CompositionPlan, current: usize) -> usize {
    if plan.moisture.is_identity() || plan.size.iter().any(|&v| v < 4) {
        return current;
    }
    let output = plan.byte("runtime moisturized u8");
    // Packed buffers have their own lifetimes. Keep the byte input live
    // through the final mixed write, where it also supplies the edit marker.
    let count = plan.moisture.dispatches();
    for i in 0..count {
        let finish = i + 1 == count;
        let name = match (i, finish) {
            (0, _) => "moisture build",
            (_, true) => "moisture finish",
            _ => "moisture packed stage",
        };
        plan.record(name, &[current], if finish { std::slice::from_ref(&output) } else { &[] });
    }
    plan.uniform_bytes += plan.moisture.uniform_bytes();
    plan.operations.push(Operation::Moisture { current, output });
    output
}
