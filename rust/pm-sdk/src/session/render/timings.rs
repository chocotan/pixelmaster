//! Request cache timing attribution shared by render entry points.

use crate::*;

mod raw;

impl Session {
    pub(crate) fn record_request_cache_timings(&mut self) {
        let timing = self.cache_hub.take_request_cache_timings();
        self.render_timings.cache_key_ms = timing.key_build_ms;
        self.render_timings.cache_restore_ms = timing.restore_ms;
        self.render_timings.cache_persist_ms = timing.persist_ms;
        self.detailed_timings.cache_key_ms = timing.key_build_ms;
        self.detailed_timings.cache_restore_ms = timing.restore_ms;
        self.detailed_timings.cache_persist_ms = timing.persist_ms;
    }

    pub(crate) fn record_viewport_timings(&mut self, out_w: u32, out_h: u32, total_ms: f64) {
        self.render_timings.total_native_ms = total_ms;
        self.render_timings.output_width = Some(out_w);
        self.render_timings.output_height = Some(out_h);
        if self.render_timings.cache_status.is_empty() {
            self.render_timings.cache_status = "miss".into();
        }

        let wgpu_ms = self.render_timings.wgpu_ms.unwrap_or(0.0);
        let readback_ms = self.render_timings.readback_ms.unwrap_or(0.0);
        self.detailed_timings.wgpu_ms = wgpu_ms;
        self.detailed_timings.readback_ms = readback_ms;
        self.detailed_timings.prepare_ms = self.render_timings.prepare_ms;
        self.detailed_timings.l1_ms = self.render_timings.l1_ms;
        self.detailed_timings.l2_compose_ms = self.render_timings.cpu_compose_ms;
        self.detailed_timings.l3_transfer_ms = self.render_timings.l3_transfer_ms;
        self.detailed_timings.ort_run_ms = self.render_timings.ort_ms;
        self.detailed_timings.total_native_ms = total_ms;
        self.detailed_timings.stage_hits = self.render_timings.stage_hits;
        self.detailed_timings.stage_misses = self.render_timings.stage_misses;
        self.detailed_timings.spans = pm_render_contract::span_timing::snapshot();
    }
}
