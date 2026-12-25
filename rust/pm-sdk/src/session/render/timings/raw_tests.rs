use super::*;
use pm_render_contract::raw_timing::{measure, observe_provider, RawPhase, RawRequestScope};

fn provider() -> RawProviderTiming {
    RawProviderTiming { model: "rawnind_bayer.onnx".into(), weights_sha256: "fixture-sha".into(),
        load_session_id: 42, graph_providers: vec!["CUDAExecutionProvider".into()],
        selected_cuda_device_id: Some(1), gpu_uuid: Some("GPU-cpu-test-fixture".into()) }
}
#[test]
fn raw_publication_preserves_wall_totals_and_propagates_real_run_and_provider() {
    let (mut session, _, _) = crate::backend_tests::session(0, false);
    session.diagnostics.timings.prepare_ms = 37.0;
    session.diagnostics.timings.backend_wall_ms = 2.0;
    session.diagnostics.timings.total_native_ms = 40.0;
    let scope = RawRequestScope::start();
    observe_provider(provider()); // Metadata fixture only; this test never initializes CUDA.
    measure(RawPhase::ModelLoad, || Ok::<_, ()>(())).unwrap();
    measure(RawPhase::Calibration, || measure(RawPhase::Execution, ||
        measure(RawPhase::OrtRun, || Ok::<_, ()>(())))).unwrap();
    measure(RawPhase::Execution, || measure(RawPhase::OrtRun, || Ok::<_, ()>(()))).unwrap();
    session.record_raw_prepare_timings(scope.finish(true));
    assert_eq!(session.diagnostics.timings.prepare_ms, 37.0);
    assert_eq!(session.diagnostics.timings.backend_wall_ms, 2.0);
    assert_eq!(session.diagnostics.timings.total_native_ms, 40.0);
    assert!(session.diagnostics.timings.ort_ms > 0.0);
    assert!(session.diagnostics.detailed.ort_load_ms > 0.0);
    assert_eq!(session.diagnostics.timings.ort_ms, session.diagnostics.detailed.ort_run_ms);
    assert_eq!(session.diagnostics.timings.provider.as_deref(), Some("CUDAExecutionProvider"));
    let json = serde_json::to_value(&session.diagnostics.detailed).unwrap();
    assert_eq!(json["rawPrepare"][0]["provider"]["gpuUuid"], "GPU-cpu-test-fixture");
    assert_eq!(json["rawPrepare"][0]["inference"]["runAttempts"], 1);
    assert_eq!(json["rawPrepare"][0]["calibration"]["runs"]["runAttempts"], 1);
    assert_eq!(session.diagnostics.stages[0].stage_id, "RawNindDenoise");
    assert_eq!(session.diagnostics.stages[0].cache_outcome, "miss");
    let legacy = serde_json::to_value(&session.diagnostics.timings).unwrap();
    assert_eq!(legacy["rawPrepare"], json["rawPrepare"]);
    let mut old = json.as_object().unwrap().clone();
    old.remove("rawPrepare");
    let old: DetailedRenderTimings = serde_json::from_value(serde_json::Value::Object(old)).unwrap();
    assert!(old.raw_prepare.is_empty());
}
#[test]
fn replay_and_failed_raw_work_have_honest_run_counts_and_stage_outcomes() {
    let (mut session, _, _) = crate::backend_tests::session(0, false);
    let replay = RawRequestScope::start();
    observe_provider(provider());
    measure(RawPhase::Replay, || Ok::<_, ()>(())).unwrap();
    session.record_raw_prepare_timings(replay.finish(true));
    assert_eq!(session.diagnostics.timings.ort_ms, 0.0);
    assert_eq!(session.diagnostics.stages.last().unwrap().cache_outcome, "replay");
    let failed = RawRequestScope::start();
    observe_provider(provider());
    let _ = measure(RawPhase::Execution, || Err::<(), _>(()));
    session.record_raw_prepare_timings(failed.finish(false));
    let failed = session.diagnostics.detailed.raw_prepare.last().unwrap();
    assert!(!failed.success);
    assert_eq!((failed.inference.attempts, failed.inference.completed), (1, 0));
    assert_eq!(session.diagnostics.stages.last().unwrap().cache_outcome, "failed");
}
#[cfg(feature = "wgpu-backend")]
#[test]
fn accepted_snapshot_provider_uses_observed_model_uuid_and_graph_assignments() {
    let identity = serde_json::json!({"weights_sha256":"actual-loaded-sha", "load_session_id":19,
        "selected_cuda_device_id":1, "gpu_uuid":"GPU-observed", "graph_assignments":[
            {"provider":"CUDAExecutionProvider","nodes":200}, {"provider":"CPUExecutionProvider","nodes":2}]});
    let provider = provider_from_identity(&identity).unwrap();
    assert_eq!(provider.gpu_uuid.as_deref(), Some("GPU-observed"));
    assert_eq!(provider.load_session_id, 19);
    assert_eq!(provider.graph_providers, ["CUDAExecutionProvider", "CPUExecutionProvider"]);
    assert!(provider_from_identity(&serde_json::json!({})).is_none());
}
