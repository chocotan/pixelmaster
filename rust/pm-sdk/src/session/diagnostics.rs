//! Per-session observations. Reset request-local counters together at every render entry.
use crate::*;

#[derive(Default)]
pub(crate) struct SessionDiagnostics {
    pub(crate) timings: RenderStageTimings,
    pub(crate) detailed: DetailedRenderTimings,
    pub(crate) contract: ExecutionContract,
    pub(crate) stages: Vec<StageExecutionRecord>,
    pub(super) lock_wait_ms: f64,
}

impl SessionDiagnostics {
    pub(super) fn begin_render(&mut self) {
        self.timings = RenderStageTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        self.detailed = DetailedRenderTimings {
            lock_wait_ms: self.lock_wait_ms,
            ..Default::default()
        };
        // A complete frame hit bypasses the stage executor. Its provider list
        // and fallback count must not describe an earlier render or failure.
        self.contract = ExecutionContract::default();
        self.stages.clear();
    }
}
