//! During a color drag reuse display-sized source and retouch buffers.
//! A changing retouch strength stays on the native GPU compositor.
use super::*;

impl Session {
    pub(super) fn try_draft_grading(
        &mut self,
        plan: &RenderPlan<'_>,
        target: Option<(u32, u32)>,
    ) -> Result<Option<Frame>> {
        let StageRequest {
            params,
            strengths,
            view,
            caller_interactive,
            ..
        } = plan.request;
        if !caller_interactive || !plan.has_l3 || !matches!(view, View::Preview) {
            return Ok(None);
        }
        let Some((w, h)) = target
            .filter(|&(w, h)| w > 0 && h > 0 && w <= plan.rect.width && h <= plan.rect.height)
        else {
            return Ok(None);
        };
        let cache = self
            .retouch
            .cache(view)
            .context("draft preview base unavailable")?;
        let keep = (params.keep_texture / 100.).clamp(0., 1.);
        let sub_key = compose_sub_key(plan.sub);
        let keep_tex_q = keys::keep_texture_key(keep);
        let signature = (cache.key.clone(), *strengths, sub_key, keep_tex_q);
        let repeat = self.retouch.last_interactive_l2_sig.as_ref() == Some(&signature);
        let hit = self.retouch.draft_l1_l2_cache.as_ref().filter(|d| {
            d.key == cache.key
                && &d.strengths == strengths
                && d.sub_key == sub_key
                && d.keep_tex_q == keep_tex_q
                && (d.width, d.height) == (w, h)
        });
        let changing_l2 = !repeat
            && hit.is_none()
            && gpu_compose::can_use_gpu_composite(self.engine.as_deref(), cache, strengths, keep);
        // Borrowing the cache ends before the new draft is composed.
        let cached = hit.map(|d| {
            (
                d.base_id,
                d.l2_id,
                Arc::clone(&d.base_rgba),
                Arc::clone(&d.l2_rgba),
            )
        });
        self.retouch.last_interactive_l2_sig = Some(signature);
        if changing_l2 {
            return Ok(None);
        }

        let (base_id, l2_id, base, l2) = if let Some(hit) = cached {
            if self.diagnostics.timings.cache_status.is_empty() {
                self.diagnostics.timings.cache_status = "draft_l2_hit".into();
            }
            hit
        } else {
            let cache = self
                .retouch
                .cache(view)
                .context("draft preview base unavailable")?;
            let frame = &cache.base;
            let source = [0, 0, frame.width, frame.height];
            let key = cache.key.clone();
            let (base_id, base): (u64, Arc<[u8]>) = if (frame.width, frame.height) == (w, h) {
                (cache.base_id, Arc::from(frame.rgba.as_slice()))
            } else {
                let resized = dsp::resample::fit_frame_ref(frame, w, h);
                (next_retouch_buffer_id(), Arc::from(resized.rgba))
            };
            let composite = self.compose_l2_and_transfer_l3_ref(
                view,
                None,
                None,
                strengths,
                plan.sub,
                keep,
                true,
                false,
                source,
                Some([w, h]),
            )?;
            let l2_id = next_retouch_buffer_id();
            let l2: Arc<[u8]> = Arc::from(composite.rgba);
            self.retouch.draft_l1_l2_cache = Some(DraftL1L2Cache {
                key,
                strengths: *strengths,
                sub_key,
                keep_tex_q,
                width: w,
                height: h,
                base_id,
                l2_id,
                base_rgba: Arc::clone(&base),
                l2_rgba: Arc::clone(&l2),
            });
            (base_id, l2_id, base, l2)
        };

        let grading = self.grading_inputs(plan)?;
        let live = run_with_renderer_retry(self, &grading, |engine| {
            engine.render_preview_rgba(w, h, &grading)
        })?;
        let ids = (base_id, l2_id);
        #[cfg(feature = "wgpu-backend")]
        if let Some(engine) = self
            .engine
            .as_deref()
            .filter(|e| e.supports_gpu_retouch_composite())
        {
            let rgba = engine.transfer_l3_rgba8_for_display(
                Some(ids),
                [w, h],
                &base,
                &l2,
                &live.rgba,
                [live.width, live.height],
                [0, 0],
                true,
                None,
            )?;
            return Ok(Some(Frame {
                width: w,
                height: h,
                rgba,
                gpu_ms: self.diagnostics.timings.backend_wall_ms,
                mip: 0,
            }));
        }
        let _ = ids;
        let mut frame = transfer_l3_after_l2_slices(&base, w, h, &l2, [0, 0], live, false)?;
        frame.gpu_ms = self.diagnostics.timings.backend_wall_ms;
        Ok(Some(frame))
    }
}
