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
            interactive: stage_interactive,
            caller_interactive,
            ..
        } = plan.request;
        let interactive = stage_interactive;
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
        let draft_l3_target = if caller_interactive && has_l3 && matches!(view, View::Preview) {
            target_extent.filter(|&(tw, th)| tw > 0 && th > 0 && tw <= width && th <= height)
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
                let (draft_base_id, draft_l2_id, draft_base, draft_l2) = {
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
                            d.base_id,
                            d.l2_id,
                            std::sync::Arc::clone(&d.base_rgba),
                            std::sync::Arc::clone(&d.l2_rgba),
                        )
                    } else {
                        let (bw, bh, base_id, base_full) = {
                            let cache = self.retouch.cache_mut(view).unwrap();
                            (cache.base.width, cache.base.height, cache.base_id, cache.base.rgba.clone())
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
                        let (b_id, b_arc): (u64, Arc<[u8]>) = if (bw, bh) == (tw, th) {
                            (base_id, Arc::from(base_full))
                        } else {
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
                            (next_retouch_buffer_id(), Arc::from(b_small.rgba))
                        };
                        let l2_id = next_retouch_buffer_id();
                        let l2_arc: Arc<[u8]> = Arc::from(l2_small.rgba);
                        self.retouch.draft_l1_l2_cache = Some(DraftL1L2Cache {
                            key: cache_key,
                            strengths: *strengths,
                            sub_key,
                            keep_tex_q,
                            width: tw,
                            height: th,
                            base_id: b_id,
                            l2_id,
                            base_rgba: Arc::clone(&b_arc),
                            l2_rgba: Arc::clone(&l2_arc),
                        });
                        (b_id, l2_id, b_arc, l2_arc)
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
                #[cfg(feature = "wgpu-backend")]
                if let Some(engine) = self
                    .engine
                    .as_deref()
                    .filter(|e| e.supports_gpu_retouch_composite())
                {
                    let rgba = engine.transfer_l3_rgba8_for_display(
                        Some((draft_base_id, draft_l2_id)),
                        [tw, th],
                        &draft_base,
                        &draft_l2,
                        &live_l3.rgba,
                        [live_l3.width, live_l3.height],
                        [0, 0],
                        false,
                        None,
                    )?;
                    return Ok(Frame {
                        width: tw,
                        height: th,
                        rgba,
                        gpu_ms: self.diagnostics.timings.backend_wall_ms,
                        mip: 0,
                    });
                }
                let _ = draft_base_id;
                let _ = draft_l2_id;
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
                    caller_interactive,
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
            if !caller_interactive && matches!(view, View::Preview) && (out.width, out.height) == (base_w, base_h) {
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
            caller_interactive: interactive,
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
                base_params: Box::new(*params),
                rgba: std::sync::Arc::new(frame.rgba.clone()),
            });
        } else {
            self.retouch.interactive_warp_base = None;
        }
    }

    /// Zero-readback direct-to-GPU grading path when active L2 beauty stages and base cache are
    /// already exact and materialized for `View::Preview`: renders live L3 and runs 16-tap
    /// `TransferL3Pass::encode_u8` directly into `target` on GPU.
    #[cfg(feature = "wgpu-backend")]
    pub(crate) fn try_render_beauty_l3_display(
        &mut self,
        recipe: &Recipe,
        target: &wgpu::Texture,
        interactive: bool,
    ) -> Result<bool> {
        let p = &recipe.params;
        if self.owns_renderer
            || self.tools.is_active()
            || p.hdr_enabled
            || p.ai_denoise_amount > 0.0
            || p.portrait_blur.abs() > 0.001
            || p.long_legs.abs() > 0.001
            || !recipe.makeup_face_overrides.is_empty()
            || crate::overlays::has_active_overlays(p)
            || self.sync.raw_owned.has_source()
            || self.doc.decoded.is_none()
            || self.doc.analysis.is_none()
        {
            return Ok(false);
        }
        if target.format() != wgpu::TextureFormat::Rgba8Unorm
            || !target
                .usage()
                .contains(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING)
            || !self
                .engine
                .as_deref()
                .is_some_and(|e| e.supports_gpu_retouch_composite())
        {
            return Ok(false);
        }
        let dir = self.config.retouch_models_dir.as_deref();
        let mut eff_p = recipe.params;
        if dir.is_some() {
            self.prune_faceless_retouch(&mut eff_p);
        }
        let strengths = released_degrees(&eff_p, dir);
        if !strengths.iter().any(|&s| s != 0.0) {
            return Ok(false);
        }
        let native_p = native_params(&eff_p, dir);
        let l1_p = l1_params(&eff_p);
        let sub = SparseSubParams::from_params(&eff_p);
        let sub_key = compose_sub_key(sub);
        let keep_tex_q = ((eff_p.keep_texture / 100.0).clamp(0.0, 1.0) * 1000.0).round() as u32;
        let mp_flag = u8::from(eff_p.makeup_protect > 0.5);
        let role_key = crate::retouch::role_routing::role_policy_key(&eff_p);

        let Some((base_w, base_h, cached_key)) = self
            .retouch
            .caches[View::Preview.slot()]
            .as_ref()
            .map(|c| (c.base.width, c.base.height, c.key.clone()))
        else {
            return Ok(false);
        };
        let (tw, th) = (target.width(), target.height());
        if tw == 0 || th == 0 || tw > base_w || th > base_h {
            return Ok(false);
        }
        if !interactive && (tw != base_w || th != base_h) {
            return Ok(false);
        }

        let provenance = self.render_l1_material_identity(true)?;
        let material_scope: String = provenance.0.iter().map(|v| format!("{v:02x}")).collect();
        let l1_key_str = l1_cache_key(
            &l1_p,
            recipe.dcp_profile_path.as_deref(),
            recipe.lens_profile_override.as_deref(),
        )?;
        let expected_key = format!(
            "{material_scope}:{mp_flag}:{role_key:x}:0:0:{base_w}:{base_h}:{l1_key_str}"
        );
        if cached_key != expected_key {
            return Ok(false);
        }

        let halo_pad = HALO
            * (0..COUNT)
                .filter(|&i| is_tiled_stage(i) && strengths[i] != 0.0)
                .count() as u32;
        let req_rect = pm_render_contract::ViewportRect::new(0, 0, base_w, base_h);
        {
            let Some(cache) = self.retouch.caches[View::Preview.slot()].as_ref() else {
                return Ok(false);
            };
            for &i in &EXEC_ORDER {
                if strengths[i] == 0.0 {
                    continue;
                }
                let expected_up = feature_upstream_for_view_mode_sub(
                    &strengths,
                    sub,
                    i,
                    View::Preview,
                    true,
                );
                if !cache.stages[i]
                    .as_ref()
                    .is_some_and(|s| s.quality == StageQuality::Exact && s.upstream == expected_up)
                {
                    return Ok(false);
                }
                if !self.retouch.stage_coverage_valid(
                    cache,
                    i,
                    req_rect,
                    halo_pad,
                    &expected_up,
                ) {
                    return Ok(false);
                }
            }
        }

        let (base_id, l2_id, l2_arc) = {
            let existing = self.retouch.caches[View::Preview.slot()]
                .as_ref()
                .and_then(|c| {
                    c.composed_l2.as_deref().and_then(|(cs, csub, ckt, c_rgba)| {
                        (*cs == strengths
                            && *csub == sub_key
                            && *ckt == keep_tex_q
                            && c_rgba.len() == c.base.rgba.len())
                        .then(|| (c.base_id, c.composed_l2_id, Arc::clone(c_rgba)))
                    })
                });
            if let Some(hit) = existing {
                hit
            } else {
                let keep_tex = (eff_p.keep_texture / 100.0).clamp(0.0, 1.0);
                let frame = self.compose_l2_and_transfer_l3_ref(
                    View::Preview,
                    None,
                    None,
                    &strengths,
                    sub,
                    keep_tex,
                    false,
                    true,
                    [0, 0, base_w, base_h],
                    None,
                )?;
                let cache = self.retouch.caches[View::Preview.slot()].as_mut().unwrap();
                let (l2_id, l2_arc) = if let Some((_, _, _, c_rgba)) = cache.composed_l2.as_deref()
                {
                    (cache.composed_l2_id, Arc::clone(c_rgba))
                } else {
                    let id = next_retouch_buffer_id();
                    let arc: Arc<[u8]> = Arc::from(frame.rgba);
                    (id, arc)
                };
                (cache.base_id, l2_id, l2_arc)
            }
        };

        let gpu = self.cache_hub.gpu_coordinator();
        let _foreground = self.warmup.enter_with_gpu(gpu.clone());
        let _lease = self.cancel.enter(None)?;
        let Some(_work) = crate::runtime::work_admission::try_display(
            &gpu,
            tw,
            th,
            || self.cancel.check(),
        )?
        else {
            return Ok(false);
        };
        let _ = self.prepare_materialized_recipe(recipe, false)?;
        let l3_hp = backend_params(
            self,
            &crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &native_p,
            ),
        );
        let engine = self.engine.as_deref().context("display renderer unavailable")?;
        let cache = self.retouch.caches[View::Preview.slot()]
            .as_ref()
            .context("preview cache missing")?;
        match engine.render_display_with_l3_transfer(
            target,
            &l3_hp,
            Some((base_id, l2_id)),
            [base_w, base_h],
            &cache.base.rgba,
            &l2_arc,
            !interactive,
        ) {
            Ok(()) => {}
            Err(err) if err.downcast_ref::<pm_engine::DisplayRoiNotResident>().is_some() => {
                return Ok(false);
            }
            Err(err) => return Err(err),
        }
        self.sync.base_preview_cache = None;
        self.sync.base_preview_artifact = None;
        Ok(true)
    }
}
