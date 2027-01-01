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
        let is_tiled = matches!(stage.spec.prepare(), PreparePolicy::SkinMask(_));
        let need_running = (is_tiled || has_active_earlier_dep(stage.index(), request.strengths))
            && ensure_base_rgb_f32(cache);
        let rgb = if need_running {
            if self.rgb.is_none() {
                self.rgb = Some(cache.base_rgb_f32.as_ref().unwrap().clone());
                self.applied_until = 0;
            }
            if let Some(buf) = self.rgb.as_mut() {
                let stop_pos = if request.native_wrinkle323(stage.spec.id) {
                    crate::retouch::registry::stage_exec_pos(StageId::CrowFeet.index()).min(stage.exec_pos)
                } else {
                    stage_exec_pos(registry::input_anchor(stage.index()))
                };
                if self.applied_until < stop_pos {
                    for &prev in &EXEC_ORDER[self.applied_until..stop_pos] {
                        if request.strengths[prev] != 0.0
                            && frame.filter.is_none_or(|filter| filter[prev])
                        {
                            self.restore.begin(prev, request.strengths, cache.features.as_ref(), buf);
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
                            prev, cache.features.as_ref(), buf, &cache.base.rgba,
                            cache.base.width as usize, [0, 0],
                        );
                    }
                    self.applied_until = stop_pos;
                }
            }
            self.rgb.as_deref()
        } else {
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
