use super::{uniforms::RepairParams, RepairEpoch, ResourcePlan};
use anyhow::{ensure, Result};
use pm_render_contract::{RemoveDiagnostic, RemoveOperation};

#[derive(Clone, Debug)]
pub enum RepairTask {
    Patch(RemoveOperation),
    Scores(RemoveOperation),
    /// Native LaMa/source preview: alpha remains accepted coverage, not source alpha.
    Preview([u32; 4]),
    Dust(RemoveDiagnostic),
    /// Encoded post-tone RGBA8 input is provided separately to gather().
    Visualize(RemoveDiagnostic),
}
#[derive(Clone, Debug)]
pub struct PreparedRepair {
    pub(super) epoch: RepairEpoch,
    pub(super) task: RepairTask,
    pub(super) params: RepairParams,
    pub(super) plan: ResourcePlan,
}
impl PreparedRepair {
    pub fn new(epoch: RepairEpoch, source_extent: [u32; 2], task: RepairTask) -> Result<Self> {
        let [sw, sh] = source_extent;
        ensure!(
            epoch.source_id != 0
                && epoch.source_revision != 0
                && sw > 0
                && sh > 0
                && sw <= pm_render_contract::MAX_SOURCE_DIMENSION
                && sh <= pm_render_contract::MAX_SOURCE_DIMENSION
                && u64::from(sw) * u64::from(sh) <= pm_render_contract::MAX_SOURCE_PIXELS,
            "invalid repair source envelope"
        );
        let mut p = RepairParams {
            extent: [0, 0, sw, sh],
            ..bytemuck::Zeroable::zeroed()
        };
        let mut points = 1;
        match &task {
            RepairTask::Patch(op) | RepairTask::Scores(op) => {
                op.validate_source(sw, sh)?;
                ensure!(
                    epoch
                        == RepairEpoch {
                            source_id: op.source_id,
                            source_revision: op.source_revision,
                            inpaint_revision: op.inpaint_revision
                        },
                    "stale Remove operation"
                );
                p.roi = op.rect;
                p.extent[0] = op.rect[2];
                p.extent[1] = op.rect[3];
                p.brush = [op.radius, op.feather, op.opacity, 0.0];
                p.offset_eye = [op.offset[0], op.offset[1], op.radius, 0.0];
                p.operation = [u32::from(op.mode), op.points.len() as u32, 0, 0];
                points = op.points.len();
                if matches!(task, RepairTask::Scores(_)) {
                    ensure!(op.mode < 3, "eye operations cannot request source scores");
                    let span = (op.radius * 5.8).ceil() as i32 + 2;
                    let x = (op.points[0][0].floor() as i32 - span).max(0);
                    let y = (op.points[0][1].floor() as i32 - span).max(0);
                    let right = (op.points[0][0].ceil() as i32 + span + 1).min(sw as i32);
                    let bottom = (op.points[0][1].ceil() as i32 + span + 1).min(sh as i32);
                    p.gather = [x, y, right - x, bottom - y];
                    p.extent[0] = 48;
                    p.extent[1] = 1;
                    p.operation[3] = 1;
                } else if op.mode >= 3 {
                    pack_red_eye(op, &mut p);
                    p.gather = [
                        op.rect[0] as i32,
                        op.rect[1] as i32,
                        op.rect[2] as i32,
                        op.rect[3] as i32,
                    ];
                    p.operation[3] = 2;
                } else {
                    let support = if op.mode == 2 {
                        0
                    } else {
                        (3.0 * (op.radius * 0.6).max(1.0)).ceil() as u32
                    };
                    p.operation[2] = support;
                    p.gather = [
                        op.rect[0] as i32 - support as i32,
                        op.rect[1] as i32 - support as i32,
                        (op.rect[2] + 2 * support) as i32,
                        (op.rect[3] + 2 * support) as i32,
                    ];
                }
            }
            RepairTask::Preview(rect) => {
                let [x, y, w, h] = *rect;
                ensure!(
                    w > 0
                        && h > 0
                        && w <= 4096
                        && h <= 8192
                        && u64::from(w) * u64::from(h) <= 25165824
                        && x < sw
                        && y < sh
                        && w <= sw - x
                        && h <= sh - y,
                    "invalid native source preview ROI"
                );
                p.roi = *rect;
                p.extent[0] = w;
                p.extent[1] = h;
                p.gather = [x as i32, y as i32, w as i32, h as i32];
                p.operation[3] = 3;
            }
            RepairTask::Dust(op) | RepairTask::Visualize(op) => {
                pack_diagnostic(epoch, &task, op, &mut p)?;
            }
        }
        let n = p.gather[2] as u64 * p.gather[3] as u64;
        let gather_pixels = n + if p.operation[3] == 2 { 1600 } else { 0 };
        let out = u64::from(p.extent[0]) * u64::from(p.extent[1]) * 4;
        let scratch = match p.operation[3] {
            0 if p.operation[0] != 2 => {
                [n * 16, u64::from(p.extent[0]) * p.gather[3] as u64 * 16, 16]
            }
            2 => [16, 16, 16],
            4 | 5 => {
                let expanded = u64::from(p.extent[0] + 2 * p.operation[2])
                    * u64::from(p.extent[1] + 2 * p.operation[2])
                    * 16;
                [expanded; 3]
            }
            _ => [16; 3],
        };
        let mut plan = ResourcePlan {
            gather_bytes: gather_pixels * 32,
            points_bytes: points as u64 * 8,
            scratch_bytes: scratch,
            output_bytes: out,
            readback_bytes: out,
            uniform_bytes: std::mem::size_of::<RepairParams>() as u64,
            total_bytes: 0,
        };
        plan.total_bytes =
            plan.buffers().iter().sum::<u64>() + plan.readback_bytes + plan.uniform_bytes;
        plan.validate_allowance(super::MAX_TRACKED_BYTES)?;
        Ok(Self {
            epoch,
            task,
            params: p,
            plan,
        })
    }
    pub fn epoch(&self) -> RepairEpoch {
        self.epoch
    }
    pub fn task(&self) -> &RepairTask {
        &self.task
    }
    pub fn resource_plan(&self) -> ResourcePlan {
        self.plan
    }
    pub fn output_extent(&self) -> [u32; 2] {
        [self.params.extent[0], self.params.extent[1]]
    }
    pub fn uniforms(&self) -> &RepairParams {
        &self.params
    }
    pub(super) fn points(&self) -> &[[f32; 2]] {
        match &self.task {
            RepairTask::Patch(op) | RepairTask::Scores(op) => &op.points,
            _ => &[[0.0; 2]],
        }
    }
}

fn pack_red_eye(op: &RemoveOperation, p: &mut RepairParams) {
    let eye = op
        .eye
        .as_ref()
        .expect("RemoveOperation::validate_source checked eye fields");
    p.offset_eye[2] = op.radius;
    p.offset_eye[3] = eye.radius_y;
    let light = eye.catchlight.unwrap_or([0.0; 2]);
    p.eye = [eye.pupil_size, eye.darken, light[0], light[1]];
    p.flags[0] = u32::from(op.mode == 4);
    p.flags[1] = u32::from(eye.catchlight.is_some());
}

fn pack_diagnostic(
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
