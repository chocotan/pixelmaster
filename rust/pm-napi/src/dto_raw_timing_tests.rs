use super::*;
use pm_render_contract::{DetailedRenderTimings, ExecutionContract, RenderExtent, RenderFidelity, ViewportRect, ViewportResult};
use pm_render_contract::raw_timing::{RawProfileCounters, RawProviderTiming};

#[test]
fn napi_preserves_raw_model_calibration_run_uuid_replay_and_failure_fields() {
    let mut raw = RawProfileCounters { wall_ms:20., success:true, ..Default::default() };
    raw.model_load.wall_ms = 3.;
    raw.calibration.runs.run_ms = 5.;
    raw.calibration.runs.run_attempts = 3;
    raw.calibration.runs.run_completed = 3;
    raw.inference.run_ms = 7.;
    raw.inference.run_attempts = 1;
    raw.inference.run_completed = 1;
    raw.provider = Some(RawProviderTiming { model:"rawnind_bayer.onnx".into(), weights_sha256:"cpu-test-fixture".into(),
        load_session_id:42, graph_providers:vec!["CUDAExecutionProvider".into()],
        selected_cuda_device_id:Some(1), gpu_uuid:Some("GPU-test-observed".into()) });
    let extent = RenderExtent { width:1, height:1 };
    let mut vp = ViewportResult { width:1, height:1, canvas_size:extent, visible_rect:ViewportRect::new(0,0,1,1),
        render_rect:ViewportRect::new(0,0,1,1), output_extent:extent, fidelity:RenderFidelity::ExactSettled,
        revision:1, execution_contract:ExecutionContract::default(), pixels:vec![], body_support:None,
        timings:DetailedRenderTimings { ort_load_ms:3., ort_run_ms:12., raw_prepare:vec![raw], ..Default::default() } };
    let legacy = pm_sdk::RenderStageTimings { provider:Some("CUDAExecutionProvider".into()),
        device_name:Some("GPU-test-observed".into()), ..Default::default() };
    let output = viewport_render_timings(&vp,&legacy);
    assert_eq!(output["ortLoadMs"],3.);
    assert_eq!(output["ortRunMs"],12.);
    assert_eq!(output["ortMs"],12.);
    assert_eq!(output["provider"],"CUDAExecutionProvider");
    assert_eq!(output["rawPrepare"][0]["provider"]["gpuUuid"],"GPU-test-observed");
    assert_eq!(output["rawPrepare"][0]["calibration"]["runs"]["runCompleted"],3);
    assert_eq!(output["rawPrepare"][0]["inference"]["runCompleted"],1);
    vp.timings.ort_load_ms = 0.; vp.timings.ort_run_ms = 0.;
    vp.timings.raw_prepare = vec![RawProfileCounters::default()];
    let failed = viewport_render_timings(&vp,&legacy);
    assert_eq!(failed["ortMs"],0.);
    assert_eq!(failed["rawPrepare"][0]["success"],false);
    assert_eq!(failed["rawPrepare"][0]["inference"]["completed"],0);
}
