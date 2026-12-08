use super::{uniforms::RepairParams, RepairEpoch, RepairTask};
use anyhow::{ensure, Result};
use pm_render_contract::RemoveDiagnostic;

pub(super) fn pack(
    epoch: RepairEpoch,
    task: &RepairTask,
    op: &RemoveDiagnostic,
    p: &mut RepairParams,
) -> Result<()> {
    op.validate()?;
    let visualize = matches!(task, RepairTask::Visualize(_));
    ensure!(
        op.visualize == visualize
            && epoch
                == RepairEpoch {
                    source_id: op.source_id,
                    source_revision: op.source_revision,
                    inpaint_revision: op.inpaint_revision
                },
        "stale or mismatched Remove diagnostic"
    );
    p.extent[0] = op.width;
    p.extent[1] = op.height;
    p.roi = [0, 0, op.width, op.height];
    p.gather = [0, 0, op.width as i32, op.height as i32];
    p.operation[3] = if visualize { 5 } else { 4 };
    p.flags[2] = u32::from(op.sensitivity);
    if !visualize {
        p.operation[2] = (3.0 * (0.02 * op.width.max(op.height) as f32).max(3.0)).ceil() as u32;
    }
    Ok(())
}
