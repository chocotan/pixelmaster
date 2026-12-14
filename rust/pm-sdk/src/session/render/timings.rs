//! Request cache timing attribution shared by render entry points.

use crate::*;

mod raw;

impl Session {
    pub(crate) fn record_request_cache_timings(&mut self) {
        let timing = self.cache_hub.take_request_cache_timings();
        self.diagnostics.timings.cache_key_ms = timing.key_build_ms;
        self.diagnostics.timings.cache_restore_ms = timing.restore_ms;
        self.diagnostics.timings.cache_persist_ms = timing.persist_ms;
        self.diagnostics.detailed.cache_key_ms = timing.key_build_ms;
        self.diagnostics.detailed.cache_restore_ms = timing.restore_ms;
        self.diagnostics.detailed.cache_persist_ms = timing.persist_ms;
    }

    pub(crate) fn record_viewport_timings(&mut self, out_w: u32, out_h: u32, total_ms: f64) {
        self.diagnostics.timings.total_native_ms = total_ms;
        self.diagnostics.timings.output_width = Some(out_w);
        self.diagnostics.timings.output_height = Some(out_h);
        if self.diagnostics.timings.cache_status.is_empty() {
            self.diagnostics.timings.cache_status = "miss".into();
        }

        let wgpu_ms = self.diagnostics.timings.wgpu_ms.unwrap_or(0.0);
        let readback_ms = self.diagnostics.timings.readback_ms.unwrap_or(0.0);
        self.diagnostics.detailed.wgpu_ms = wgpu_ms;
        self.diagnostics.detailed.readback_ms = readback_ms;
        self.diagnostics.detailed.prepare_ms = self.diagnostics.timings.prepare_ms;
        self.diagnostics.detailed.l1_ms = self.diagnostics.timings.l1_ms;
        self.diagnostics.detailed.l2_compose_ms = self.diagnostics.timings.cpu_compose_ms;
        self.diagnostics.detailed.l3_transfer_ms = self.diagnostics.timings.l3_transfer_ms;
        self.diagnostics.detailed.ort_run_ms = self.diagnostics.timings.ort_ms;
        self.diagnostics.detailed.total_native_ms = total_ms;
        self.diagnostics.detailed.stage_hits = self.diagnostics.timings.stage_hits;
        self.diagnostics.detailed.stage_misses = self.diagnostics.timings.stage_misses;
        self.diagnostics.detailed.spans = pm_render_contract::span_timing::snapshot();
    }
}
