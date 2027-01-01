use super::engine::{
    export::{
        moisture_pyramid::{PyramidEpoch, PyramidPlan},
        portrait_checkpoint::CheckpointEpoch,
    },
    passes::portrait_beauty::{
        correction::CorrectionKey,
        moisture::{MoistureParams, MoisturePlan},
        resource_plan::MaskCoverage,
    },
};
use pm_render_contract::RenderExtent;

pub fn epoch(w: u32, h: u32) -> PyramidEpoch {
    PyramidEpoch {
        prepared: CheckpointEpoch {
            key: CorrectionKey {
                source_id: 7,
                source_revision: 2,
                mask_revision: 3,
                geometry_revision: 4,
                repair_revision: 5,
                canvas: [w, h],
            },
            analysis_revision: 6,
            prepared_revision: 8,
            mip_level: 0,
            mip_revision: 9,
            mip_extent: RenderExtent {
                width: w,
                height: h,
            },
        },
        working_revision: 10,
        upstream_params: [11; 32],
        upstream_arithmetic: [12; 32],
    }
}
pub fn plan(e: PyramidEpoch, edge: u32) -> PyramidPlan {
    let [w, h] = e.prepared.key.canvas;
    let native = MoisturePlan::new(
        w,
        h,
        &MoistureParams {
            face_amount: 50.,
            ..Default::default()
        },
        MaskCoverage::Present,
    )
    .unwrap();
    PyramidPlan::new(e, edge, &native).unwrap()
}
