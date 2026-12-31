use super::*;

impl Session {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compose_l2_and_transfer_l3_for_cache(
        &mut self,
        view: View,
        contain_region_idx: Option<usize>,
        live_l3: Option<Frame>,
        strengths: &[f32; COUNT],
        sub: SparseSubParams,
        keep_texture: f32,
        interactive: bool,
        strict_upstream: bool,
        crop_rect_when_no_l3: [u32; 4],
        display_extent: Option<[u32; 2]>,
    ) -> Result<Frame> {
        self.compose_l2_and_transfer_l3_ref(
            view,
            contain_region_idx,
            live_l3.as_ref(),
            strengths,
            sub,
            keep_texture,
            interactive,
            strict_upstream,
            crop_rect_when_no_l3,
            display_extent,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compose_l2_and_transfer_l3_ref(
        &mut self,
        view: View,
        contain_region_idx: Option<usize>,
        live_l3: Option<&Frame>,
        strengths: &[f32; COUNT],
        sub: SparseSubParams,
        keep_texture: f32,
        interactive: bool,
        strict_upstream: bool,
        crop_rect_when_no_l3: [u32; 4],
        display_extent: Option<[u32; 2]>,
    ) -> Result<Frame> {
        let can_gpu = !matches!(view, View::Full) && {
            let cache_opt = match contain_region_idx {
                Some(idx) => self.retouch.region_caches.get(idx),
                None => match view {
                    View::Region { .. } => self.retouch.region_caches.last(),
                    _ => self.retouch.caches[view.slot()].as_ref(),
                },
            };
            cache_opt.is_some_and(|c| {
                gpu_compose::can_use_gpu_composite(
                    self.engine.as_deref(),
                    c,
                    strengths,
                    keep_texture,
                )
            })
        };
        if can_gpu {
            let engine_box = self.engine.take().context("renderer unavailable")?;
            let readback_before = engine_box.readback_ms_total();
            engine_box.set_cancellation_flag(Some(self.cancel.operation_flag()));
            let started = Instant::now();
            let gpu_res = {
                let rt = &mut self.retouch;
                let cache = match contain_region_idx {
                    Some(idx) => &mut rt.region_caches[idx],
                    None => match view {
                        View::Region { .. } => rt.region_caches.last_mut().unwrap(),
                        _ => rt.caches[view.slot()].as_mut().unwrap(),
                    },
                };
                let makeup_assets = gpu_compose::prepare_makeup_protect_assets(
                    cache,
                    &mut rt.makeup_protect_masks,
                    strengths,
                );
                let l2_offset = live_l3.map_or([0, 0], |_| {
                    [crop_rect_when_no_l3[0], crop_rect_when_no_l3[1]]
                });
                gpu_compose::execute_gpu_composite(
                    engine_box.as_ref(),
                    cache,
                    makeup_assets.as_ref(),
                    strengths,
                    sub,
                    sub.wocan_keep,
                    keep_texture,
                    view,
                    strict_upstream,
                    live_l3,
                    l2_offset,
                    interactive,
                    crop_rect_when_no_l3,
                    display_extent,
                )
            };
            engine_box.set_cancellation_flag(None);
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            let readback = readback_before
                .zip(engine_box.readback_ms_total())
                .map(|(b, a)| (a - b).max(0.0));
            self.engine = Some(engine_box);
            crate::pipeline::record_backend_timings(self, elapsed, readback);
            let mut out = gpu_res?;
            pm_ai::portrait_trace::event("retouch_gpu_compose", || serde_json::json!({
                "interactive": interactive, "elapsed_ms": elapsed,
            }));
            self.cancel.check()?;
            out.gpu_ms = self.diagnostics.timings.backend_wall_ms;
            if live_l3.is_none()
                && display_extent.is_none()
                && out.rgba.len() <= L2_COMPOSED_CACHE_MAX_BYTES
            {
                let sub_key = compose_sub_key(sub);
                let keep_tex_q = (keep_texture.clamp(0.0, 1.0) * 1000.0).round() as u32;
                let rt = &mut self.retouch;
                let cache = match contain_region_idx {
                    Some(idx) => &mut rt.region_caches[idx],
                    None => match view {
                        View::Region { .. } => rt.region_caches.last_mut().unwrap(),
                        _ => rt.caches[view.slot()].as_mut().unwrap(),
                    },
                };
                if crop_rect_when_no_l3 == [0, 0, cache.base.width, cache.base.height]
                    && out.width == cache.base.width
                    && out.height == cache.base.height
                {
                    cache.composed_l2_id = next_retouch_buffer_id();
                    cache.composed_l2 = Some(Box::new((
                        *strengths,
                        sub_key,
                        keep_tex_q,
                        Arc::from(out.rgba.as_slice()),
                    )));
                }
            }
            return Ok(out);
        }

        let compose_started = Instant::now();
        let (base_id, l2_id, base_w, base_h, l2_arc) = {
            let cancel = self.cancel.clone();
            let cache = match contain_region_idx {
                Some(idx) => &mut self.retouch.region_caches[idx],
                None => match view {
                    View::Region { .. } => self.retouch.region_caches.last_mut().unwrap(),
                    _ => self.retouch.caches[view.slot()].as_mut().unwrap(),
                },
            };
            gpu_compose::materialize_gpu512_stages(cache, strengths, None, &cancel)?;
            let (l2_id, l2_arc) = ensure_composed_l2_arc(
                cache,
                *strengths,
                sub,
                keep_texture,
                view,
                strict_upstream,
            )?;
            (cache.base_id, l2_id, cache.base.width, cache.base.height, l2_arc)
        };
        let compose_ms = compose_started.elapsed().as_secs_f64() * 1000.0;
        self.diagnostics.timings.cpu_compose_ms += compose_ms;
        self.diagnostics.detailed.l2_compose_ms += compose_ms;

        #[cfg(feature = "wgpu-backend")]
        if let Some(l3) = live_l3.filter(|_| {
            self.engine
                .as_deref()
                .is_some_and(|e| e.supports_gpu_retouch_composite())
        }) {
            let l2_offset = [crop_rect_when_no_l3[0], crop_rect_when_no_l3[1]];
            let engine = self.engine.as_deref().unwrap();
            let cache_ref = match contain_region_idx {
                Some(idx) => &self.retouch.region_caches[idx],
                None => match view {
                    View::Region { .. } => self.retouch.region_caches.last().unwrap(),
                    _ => self.retouch.caches[view.slot()].as_ref().unwrap(),
                },
            };
            let transfer_started = Instant::now();
            let rgba = engine.transfer_l3_rgba8_for_display(
                Some((base_id, l2_id)),
                [base_w, base_h],
                &cache_ref.base.rgba,
                &l2_arc,
                &l3.rgba,
                [l3.width, l3.height],
                l2_offset,
                !interactive,
                display_extent,
            )?;
            let transfer_ms = transfer_started.elapsed().as_secs_f64() * 1000.0;
            crate::pipeline::record_backend_timings(self, transfer_ms, None);
            let [out_w, out_h] = display_extent.unwrap_or([l3.width, l3.height]);
            return Ok(Frame {
                width: out_w,
                height: out_h,
                rgba,
                gpu_ms: self.diagnostics.timings.backend_wall_ms,
                mip: 0,
            });
        }
        let _ = base_id;
        let _ = l2_id;

        let out = if let Some(l3) = live_l3 {
            let l2_offset = [crop_rect_when_no_l3[0], crop_rect_when_no_l3[1]];
            let base_rgba = match contain_region_idx {
                Some(idx) => &self.retouch.region_caches[idx].base.rgba,
                None => match view {
                    View::Region { .. } => &self.retouch.region_caches.last().unwrap().base.rgba,
                    _ => &self.retouch.caches[view.slot()].as_ref().unwrap().base.rgba,
                },
            };
            let transfer_started = Instant::now();
            let mut out = transfer_l3_after_l2_slices(
                base_rgba,
                base_w,
                base_h,
                &l2_arc,
                l2_offset,
                Frame {
                    width: l3.width,
                    height: l3.height,
                    rgba: l3.rgba.clone(),
                    gpu_ms: l3.gpu_ms,
                    mip: l3.mip,
                },
                interactive,
            )?;
            let transfer_ms = transfer_started.elapsed().as_secs_f64() * 1000.0;
            self.diagnostics.timings.l3_transfer_ms += transfer_ms;
            self.diagnostics.detailed.l3_transfer_ms += transfer_ms;
            out.gpu_ms = self.diagnostics.timings.backend_wall_ms;
            out
        } else {
            let gpu_ms = self.diagnostics.timings.backend_wall_ms;
            let [cx, cy, cw, ch] = crop_rect_when_no_l3;
            let rgba = if cx == 0 && cy == 0 && cw == base_w && ch == base_h {
                l2_arc.to_vec()
            } else {
                crop_rgba_slice(&l2_arc, base_w, crop_rect_when_no_l3)
            };
            Frame {
                width: cw,
                height: ch,
                rgba,
                gpu_ms,
                mip: 0,
            }
        };
        Ok(match display_extent {
            Some([w, h]) => fit_frame_to(out, w, h),
            None => out,
        })
    }
}
