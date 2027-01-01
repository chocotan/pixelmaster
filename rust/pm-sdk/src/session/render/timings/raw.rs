//! Publish RAW observations without changing prepare/native/backend aggregate definitions.
use crate::*;
use pm_render_contract::raw_timing::RawProfileCounters;
#[cfg(any(test, feature = "wgpu-backend"))]
use pm_render_contract::raw_timing::RawProviderTiming;

impl Session {
    pub(crate) fn record_raw_prepare_timings(&mut self, timing: RawProfileCounters) {
        #[cfg(feature = "wgpu-backend")]
        let mut timing = timing;
        #[cfg(feature = "wgpu-backend")]
        if timing.provider.is_none() && timing.success {
            timing.provider = self.sync.raw_owned.accepted_snapshot()
                .and_then(|snapshot| provider_from_identity(&snapshot.model_identity));
        }
        self.diagnostics.timings.ort_ms += timing.ort_run_ms();
        self.diagnostics.detailed.ort_run_ms += timing.ort_run_ms();
        self.diagnostics.detailed.ort_load_ms += timing.model_load.wall_ms;
        if let Some(provider) = &timing.provider {
            let mut providers = provider.graph_providers.clone();
            providers.sort();
            providers.dedup();
            let provider_name = providers.join("+");
            if !provider_name.is_empty() {
                self.diagnostics.timings.provider = Some(provider_name.clone());
            }
            if let Some(uuid) = &provider.gpu_uuid {
                self.diagnostics.timings.device_name = Some(uuid.clone());
            }
            self.diagnostics.stages.push(StageExecutionRecord {
                stage_id: "RawNindDenoise".into(),
                execution_provider: provider_name,
                cache_outcome: if !timing.success { "failed" }
                    else if timing.inference.attempts > 0 { "miss" }
                    else if timing.replay.operation.attempts > 0 || timing.publication.attempts > 0 { "replay" }
                    else { "hit" }.into(),
                hit_miss_reason: format!("model={} session={} cudaDevice={:?} gpuUuid={:?}; calibrationRuns={}/{} imageRuns={}/{} prepareSuccess={}",
                    provider.model, provider.load_session_id, provider.selected_cuda_device_id, provider.gpu_uuid,
                    timing.calibration.runs.completed, timing.calibration.runs.attempts,
                    timing.inference.completed, timing.inference.attempts, timing.success),
                coverage: None,
                gpu_fallback: false,
            });
        }
        self.diagnostics.detailed.raw_prepare.push(timing.clone());
        self.diagnostics.timings.raw_prepare.push(timing);
        self.diagnostics.contract.stage_providers = self.diagnostics.stages.clone();
    }
}

#[cfg(feature = "wgpu-backend")]
fn provider_from_identity(identity: &serde_json::Value) -> Option<RawProviderTiming> {
    Some(RawProviderTiming {
        model: "rawnind_bayer.onnx".into(),
        weights_sha256: identity.get("weights_sha256")?.as_str()?.into(),
        load_session_id: identity.get("load_session_id")?.as_u64()?,
        graph_providers: identity.get("graph_assignments")?.as_array()?.iter()
            .map(|g| g.get("provider")?.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>()?,
        selected_cuda_device_id: identity.get("selected_cuda_device_id").and_then(|v| v.as_i64()).and_then(|n| i32::try_from(n).ok()),
        gpu_uuid: identity.get("gpu_uuid").and_then(|v| v.as_str()).map(str::to_owned),
    })
}

#[cfg(test)]
#[path = "raw_tests.rs"]
mod tests;
