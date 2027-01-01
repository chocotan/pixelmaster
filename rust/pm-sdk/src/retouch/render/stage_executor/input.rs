use super::*;

#[derive(Default)]
pub(super) struct RunningInput {
    rgb: Option<Vec<f32>>,
    applied_until: usize,
    restore: makeup_protect::GroupRestore,
}

pub(super) struct StageInput<'a> {
    pub origin: [u32; 2],
    pub extent: (u32, u32),
    pub rgb: Option<&'a [f32]>,
}

impl StageExchange {
    /// Wrinkle zones share one input, as do both eye models. The exclusive
    /// prefix end applies both to composition and to the source cache key.
    pub(super) fn input_end(&self) -> usize {
        if matches!(self.route, StageRoute::Wrinkles(_)) {
            stage_exec_pos(StageId::CrowFeet.index()).min(self.exec_pos)
        } else {
            stage_exec_pos(registry::input_anchor(self.index()))
        }
    }
}

impl FrameExchange<'_> {
    pub(super) fn contributes(&self, index: usize) -> bool {
        self.request.strengths[index] != 0.0 && self.filter.is_none_or(|filter| filter[index])
    }
}

impl RunningInput {
    /// Materialize only the ordered upstream pixels this model actually consumes.
    /// Geometry-only ROI inputs/masks remain in Cache and are reused by the feature adapter.
    pub(super) fn prepare<'a>(
        &'a mut self,
        session: &mut Session,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
    ) -> Result<StageInput<'a>> {
        let started = Instant::now();
        let request = &frame.request;
        let cache = session
            .retouch
            .cache_mut(request.view)
            .context("retouch cache missing during input preparation")?;
        // Native face stages also consume preceding edits. Their ROI fetch
        // adds the ordered change to the HD base.
        let need_running = registry::needs_ordered_input(stage.index(), request.strengths);
        let rgb = if need_running && ensure_base_rgb_f32(cache) {
            if self.rgb.is_none() {
                self.rgb = Some(cache.base_rgb_f32.as_ref().context("ordered RGB base missing")?.clone());
                self.applied_until = 0;
            }
            if let Some(buf) = self.rgb.as_mut() {
                let stop_pos = stage.input_end();
                if self.applied_until < stop_pos {
                    for &prev in &EXEC_ORDER[self.applied_until..stop_pos] {
                        if frame.contributes(prev) {
                            self.restore.begin(
                                prev,
                                request.strengths,
                                cache.features.as_ref(),
                                buf,
                            );
                            gpu_compose::apply_stage_to_cpu_input(
                                cache,
                                buf,
                                prev,
                                request.strengths,
                                frame.sub,
                                request.view,
                                !request.interactive,
                                &session.cancel,
                            )?;
                        }
                        // A later model must see the same restored pixels as final composition.
                        self.restore.finish(
                            prev,
                            cache.features.as_ref(),
                            buf,
                            &cache.base.rgba,
                            cache.base.width as usize,
                            [0, 0],
                        );
                    }
                    self.applied_until = stop_pos;
                }
            }
            self.rgb.as_deref()
        } else {
            if need_running && self.applied_until < stage.input_end() {
                // No full-frame staging buffer. Prepare native gains once,
                // then let each consumer project just the rows it reads.
                let stop = stage.input_end();
                prepare_row_stages(
                    &mut cache.stages,
                    &EXEC_ORDER[self.applied_until..stop],
                    request.strengths,
                    frame.sub,
                    cache.features.as_ref(),
                    request.view,
                    !request.interactive,
                    &session.cancel,
                )?;
                self.applied_until = stop;
            }
            None
        };
        let input = StageInput {
            origin: cache.origin,
            extent: (cache.base.width, cache.base.height),
            rgb,
        };
        session.diagnostics.detailed.mask_and_roi_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(input)
    }
}
