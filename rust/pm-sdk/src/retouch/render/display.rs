use super::*;

impl Session {
    pub(super) fn render_retouch_display(
        &mut self,
        plan: &RenderPlan<'_>,
        contain_region_idx: Option<usize>,
        target_extent: Option<(u32, u32)>,
    ) -> Result<Frame> {
        let PersistentStageCtx {
            params,
            strengths,
            view,
            interactive,
            ..
        } = plan.request;
        let RenderPlan {
            recipe,
            native_p,
            l1_p,
            has_l3,
            sub,
            ..
        } = *plan;
        let (width, height) = (plan.rect.width, plan.rect.height);
        let keep_texture = (params.keep_texture / 100.0).clamp(0.0, 1.0);
        let sub_key = compose_sub_key(sub);
        let keep_tex_q = (keep_texture.clamp(0.0, 1.0) * 1000.0).round() as u32;
        // Fast interactive L3 color-drag path when AI retouch is active:
        // Instead of rendering Halide L3 at 2048px (~47ms) + 3x 11MB clones + 16-tap exp()
        // + downscaling 2048->1024 on CPU, cache a downscaled (base_l1, l2) pair at the
        // requested draft target size (e.g. 1024px) and run Halide L3 + linear transfer
        // directly at draft resolution (~5-8ms total!).
        let draft_l3_target = if interactive && has_l3 && matches!(view, View::Preview) {
            target_extent.filter(|&(tw, th)| {
                tw > 0 && th > 0 && tw <= width && th <= height && (tw < width || th < height)
            })
        } else {
            None
        };
        if let Some((tw, th)) = draft_l3_target {
            let (cache_key, can_gpu_now) = {
                let cache = self.retouch.cache_mut(view).unwrap();
                let cg = gpu_compose::can_use_gpu_composite(
                    self.engine.as_deref(),
                    cache,
                    strengths,
                    keep_texture,
                );
                (cache.key.clone(), cg)
            };
            let cur_l2_sig = (cache_key.clone(), *strengths, sub_key, keep_tex_q);
            let draft_hit = self.retouch.draft_l1_l2_cache.as_ref().filter(|d| {
                d.key == cache_key
                    && &d.strengths == strengths
                    && d.sub_key == sub_key
                    && d.keep_tex_q == keep_tex_q
                    && d.width == tw
                    && d.height == th
            }).is_some();
            // Only populate the draft L1/L2 cache when L2 stayed constant across interactive ticks
            // (i.e. dragging an L3 grading slider) or when GPU composite is unavailable.
            // Dragging an L2 strength slider goes directly through the single-submission GPU
            // compositor + cached live_l3 + GPU display resize, avoiding double CPU fit_frame_to!
            let use_draft_path = draft_hit
                || !can_gpu_now
                || self.retouch.last_interactive_l2_sig.as_ref() == Some(&cur_l2_sig);
            self.retouch.last_interactive_l2_sig = Some(cur_l2_sig);
            if use_draft_path {
                let (draft_base, draft_l2) = {
                    let hit = self.retouch.draft_l1_l2_cache.as_ref().filter(|d| {
                        d.key == cache_key
                            && &d.strengths == strengths
                            && d.sub_key == sub_key
                            && d.keep_tex_q == keep_tex_q
                            && d.width == tw
                            && d.height == th
                    });
                    if let Some(d) = hit {
                        if self.diagnostics.timings.cache_status.is_empty() {
                            self.diagnostics.timings.cache_status = "draft_l2_hit".into();
                        }
                        (
                            std::sync::Arc::clone(&d.base_rgba),
                            std::sync::Arc::clone(&d.l2_rgba),
                        )
                    } else {
                        let (bw, bh, base_full) = {
                            let cache = self.retouch.cache_mut(view).unwrap();
                            (cache.base.width, cache.base.height, cache.base.rgba.clone())
                        };
                        let l2_small = self.compose_l2_and_transfer_l3_ref(
                            view,
                            None,
                            None,
                            strengths,
                            sub,
                            keep_texture,
                            true,
                            false,
                            [0, 0, bw, bh],
                            Some([tw, th]),
                        )?;
                        let b_small = fit_frame_to(
                            Frame {
                                width: bw,
                                height: bh,
                                rgba: base_full,
                                gpu_ms: 0.0,
                                mip: 0,
                            },
                            tw,
                            th,
                        );
                        let b_arc = std::sync::Arc::new(b_small.rgba);
                        let l2_arc = std::sync::Arc::new(l2_small.rgba);
                        self.retouch.draft_l1_l2_cache = Some(DraftL1L2Cache {
                            key: cache_key,
                            strengths: *strengths,
                            sub_key,
                            keep_tex_q,
                            width: tw,
                            height: th,
                            base_rgba: std::sync::Arc::clone(&b_arc),
                            l2_rgba: std::sync::Arc::clone(&l2_arc),
                        });
                        (b_arc, l2_arc)
                    }
                };
                apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
                let l3_hp = backend_params(
                    self,
                    &crate::masks::strip_halide_vertical_stretch_if_pose(
                        self.doc.analysis.as_deref(),
                        &native_p,
                    ),
                );
                let live_l3 = run_with_renderer_retry(self, &l3_hp, |engine| {
                    engine.render_preview_rgba(tw, th, &l3_hp)
                })?;
                let mut out =
                    transfer_l3_after_l2_slices(&draft_base, tw, th, &draft_l2, [0, 0], live_l3, true)?;
                out.gpu_ms = self.diagnostics.timings.backend_wall_ms;
                return Ok(out);
            }
        }
        let (cache_origin, base_w, base_h) = {
            let cache = match contain_region_idx {
                Some(idx) => &self.retouch.region_caches[idx],
                None => self.retouch.cache_mut(view).unwrap(),
            };
            (cache.origin, cache.base.width, cache.base.height)
        };
        let crop_rect = match view {
            View::Region {
                x: ox,
                y: oy,
                width: w,
                height: h,
            } => [ox - cache_origin[0], oy - cache_origin[1], w, h],
            _ => [0, 0, base_w, base_h],
        };
        let live_l3: Option<std::sync::Arc<Frame>> = if has_l3 {
            apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            let l3_hp = backend_params(
                self,
                &crate::masks::strip_halide_vertical_stretch_if_pose(
                    self.doc.analysis.as_deref(),
                    &native_p,
                ),
            );
            let cacheable_l3 = !matches!(view, View::Full);
            let l3_key = if cacheable_l3 {
                let hp_hash = crate::structured_hash::structured_hash(&l3_hp).unwrap_or(0);
                Some(format!(
                    "{}:{:016x}:{}:{}:{}:{}x{}",
                    plan.key, hp_hash, self.sync.last_curves_sig, crop_rect[0], crop_rect[1], width, height
                ))
            } else {
                None
            };
            if let Some(ref k) = l3_key {
                if let Some(cached) = self.retouch.cached_live_l3.as_ref().filter(|c| &c.key == k) {
                    Some(std::sync::Arc::clone(&cached.frame))
                } else {
                    let f = run_with_renderer_retry(self, &l3_hp, |engine| match view {
                        View::Full => engine.export_rgba(&l3_hp),
                        View::Preview | View::Comparison => {
                            engine.render_preview_rgba(width, height, &l3_hp)
                        }
                        View::Region {
                            x: ox,
                            y: oy,
                            width: w,
                            height: h,
                        } => render_base_region(engine, ox, oy, w, h, &l3_hp),
                    })?;
                    self.cancel.check()?;
                    let arc = std::sync::Arc::new(f);
                    self.retouch.cached_live_l3 = Some(CachedLiveL3 {
                        key: k.clone(),
                        frame: std::sync::Arc::clone(&arc),
                    });
                    Some(arc)
                }
            } else {
                let f = run_with_renderer_retry(self, &l3_hp, |engine| match view {
                    View::Full => engine.export_rgba(&l3_hp),
                    View::Preview | View::Comparison => {
                        engine.render_preview_rgba(width, height, &l3_hp)
                    }
                    View::Region {
                        x: ox,
                        y: oy,
                        width: w,
                        height: h,
                    } => render_base_region(engine, ox, oy, w, h, &l3_hp),
                })?;
                self.cancel.check()?;
                Some(std::sync::Arc::new(f))
            }
        } else {
            None
        };
        // The display base is always sampled once from source at the display size; only the sparse
        // canonical correction field (canonical minus reference, exactly zero outside every
        // modified ROI) is projected onto it when enlarging beyond canonical or settling a shrunk
        // preview, preventing whole-image double-resampling shifts relative to direct preview.
        let source_display = target_extent
            .filter(|_| matches!(view, View::Preview | View::Comparison))
            .filter(|&(w, h)| {
                w > base_w
                    || h > base_h
                    || (!interactive && matches!(view, View::Preview) && (w != base_w || h != base_h))
            });
        let display_params = if has_l3 { native_p } else { l1_p };
        let source_params =
            source_display.and_then(|_| canonical_region::display_source_params(display_params));
        let need_l3_ref_clone =
            source_display.is_some() && source_params.is_none() && live_l3.is_some();
        let l3_display_reference =
            need_l3_ref_clone.then(|| live_l3.as_ref().unwrap().rgba.clone());
        let out = pm_render_contract::span_timing::measure(
            "retouch.composeL2L3",
            "backend.total",
            || {
                self.compose_l2_and_transfer_l3_ref(
                    view,
                    contain_region_idx,
                    live_l3.as_deref(),
                    strengths,
                    sub,
                    keep_texture,
                    interactive,
                    !interactive,
                    crop_rect,
                    target_extent
                        .filter(|_| matches!(view, View::Preview) && source_display.is_none())
                        .map(|(w, h)| [w, h]),
                )
            },
        )?;
        if let Some((w, h)) = source_display {
            pm_render_contract::RenderExtent::preview(w, h)?;
            let effective_source_params = source_params.unwrap_or(display_params);
            let hp = backend_params(
                self,
                &crate::masks::strip_halide_vertical_stretch_if_pose(
                    self.doc.analysis.as_deref(),
                    &effective_source_params,
                ),
            );
            let source_matches_l1 = source_params.is_some()
                && !recipe_has_l3_grading(
                    recipe,
                    &effective_source_params,
                    false,
                    false,
                    false,
                    false,
                )?;
            let rendered_reference = if source_params.is_some() && !source_matches_l1 {
                // Subtract the same S3-free producer used by the source display, keeping all
                // canonical native beauty (including global HLF statistics) in the correction.
                Some(
                    pm_render_contract::span_timing::measure(
                        "retouch.displayReferenceRender",
                        "backend.total",
                        || {
                            run_with_renderer_retry(self, &hp, |engine| {
                                engine.render_preview_rgba(base_w, base_h, &hp)
                            })
                        },
                    )?
                    .rgba,
                )
            } else {
                None
            };
            let source = pm_render_contract::span_timing::measure(
                "retouch.displaySourceRender",
                "backend.total",
                || -> Result<Frame> {
                    let source_key = (!interactive).then(|| {
                        let hp_hash = crate::structured_hash::structured_hash(&hp).unwrap_or(0);
                        format!(
                            "{}:{:016x}:{}:{}x{}",
                            plan.key, hp_hash, self.sync.last_curves_sig, w, h
                        )
                    });
                    if let Some(ref key) = source_key {
                        if let Some(cached) = self.retouch.cached_display_source.as_ref().filter(
                            |c| &c.key == key && (c.frame.width, c.frame.height) == (w, h),
                        ) {
                            return Ok(Frame {
                                width: cached.frame.width,
                                height: cached.frame.height,
                                rgba: cached.frame.rgba.clone(),
                                gpu_ms: 0.0,
                                mip: cached.frame.mip,
                            });
                        }
                    }
                    let rendered = run_with_renderer_retry(self, &hp, |engine| {
                        engine.render_preview_rgba(w, h, &hp)
                    })?;
                    anyhow::ensure!(
                        (rendered.width, rendered.height) == (w, h),
                        "source display render extent mismatch"
                    );
                    if let Some(key) = source_key {
                        let arc = std::sync::Arc::new(Frame {
                            width: rendered.width,
                            height: rendered.height,
                            rgba: rendered.rgba.clone(),
                            gpu_ms: rendered.gpu_ms,
                            mip: rendered.mip,
                        });
                        self.retouch.cached_display_source = Some(CachedLiveL3 { key, frame: arc });
                    }
                    Ok(rendered)
                },
            )?;
            self.cancel.check()?;
            let cache_ref = self.retouch.caches[view.slot()].as_ref();
            let display_reference: &[u8] = if let Some(ref buf) = rendered_reference {
                buf.as_slice()
            } else if let Some(ref buf) = l3_display_reference {
                buf.as_slice()
            } else {
                &cache_ref.unwrap().base.rgba
            };
            let hd_details = cache_ref
                .map(|c| {
                    gpu_compose::high_res_roi_details(
                        c,
                        strengths,
                        SparseSubParams::from_params(params),
                    )
                })
                .unwrap_or_default();
            let l1_base_rgba = cache_ref.map(|c| c.base.rgba.as_slice());
            let mut display = pm_render_contract::span_timing::measure(
                "retouch.displayResidual",
                "backend.total",
                || {
                    gpu_compose::project_display_residual_with_hd_rois(
                        display_reference,
                        l1_base_rgba,
                        &out,
                        source,
                        &hd_details,
                        cache_ref.and_then(|c| gpu_compose::flyaway_guide(c, strengths)),
                        cache_ref.and_then(|c| features::GarmentGuard::new(c, strengths, sub)),
                    )
                },
            )?;
            if !interactive && matches!(view, View::Preview) && (out.width, out.height) == (base_w, base_h) {
                let full = plan.request.full;
                let reference = display_reference.to_vec();
                self.remember_zoom_material(recipe, params, [full.0, full.1], out, reference)?;
            }
            self.cache_interactive_warp_base(plan, &display, sub_key, keep_tex_q);
            display.gpu_ms = self.diagnostics.timings.backend_wall_ms;
            Ok(display)
        } else {
            self.cache_interactive_warp_base(plan, &out, sub_key, keep_tex_q);
            Ok(out)
        }
    }

    pub(super) fn cache_interactive_warp_base(
        &mut self,
        plan: &RenderPlan<'_>,
        frame: &Frame,
        sub_key: [u32; 24],
        keep_tex_q: u32,
    ) {
        let PersistentStageCtx {
            params,
            strengths,
            view,
            interactive,
            ..
        } = plan.request;
        if !(matches!(view, View::Preview)
            && (!interactive
                || self
                    .retouch
                    .interactive_warp_base
                    .as_ref()
                    .is_none_or(|b| b.model_generation != self.retouch.model_generation)))
        {
            return;
        }
        let non_warp_l3_sig = crate::structured_hash::structured_hash(&(
            strip_liquify_params(params),
            plan.recipe.dcp_profile_path.as_deref(),
            plan.recipe.lens_profile_override.as_deref(),
            &self.sync.last_curves_sig,
        ))
        .unwrap_or(0);
        let current_sig = self.fast_retouch_models_sig(params, plan.request.dir);
        if let Some(model_stamps_sig) = plan.model_stamps_sig.filter(|&frozen| {
            plan.model_generation == self.retouch.model_generation && current_sig == Some(frozen)
        }) {
            self.retouch.interactive_warp_base = Some(InteractiveWarpBase {
                mask_key: plan.mask_key.clone(),
                non_warp_l3_sig,
                strengths: *strengths,
                sub_key,
                keep_tex_q,
                model_generation: plan.model_generation,
                model_stamps_sig,
                width: frame.width,
                height: frame.height,
                base_params: *params,
                rgba: std::sync::Arc::new(frame.rgba.clone()),
            });
        } else {
            self.retouch.interactive_warp_base = None;
        }
    }
}
