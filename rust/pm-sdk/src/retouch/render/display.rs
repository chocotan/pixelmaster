use super::*;
#[cfg(feature = "wgpu-backend")]
use crate::runtime::display::{Attempt, Attempt::Declined, Reason, Route};

impl Session {
    fn live_grading(&mut self, plan: &RenderPlan<'_>, crop: [u32; 4]) -> Result<Arc<Frame>> {
        let view = plan.request.view;
        let (width, height) = (plan.rect.width, plan.rect.height);
        let params = self.grading_inputs(plan)?;
        let key = if matches!(view, View::Full) {
            None
        } else {
            let hash = crate::structured_hash::structured_hash(&params)?;
            Some(format!(
                "{}:{hash:016x}:{}:{}:{}:{width}x{height}",
                plan.key, self.sync.last_curves_sig, crop[0], crop[1],
            ))
        };
        if let Some(hit) = self
            .retouch
            .cached_live_l3
            .as_ref()
            .filter(|c| Some(&c.key) == key.as_ref())
        {
            return Ok(Arc::clone(&hit.frame));
        }
        let frame = run_with_renderer_retry(self, &params, |engine| match view {
            View::Full => engine.export_rgba(&params),
            View::Preview | View::Comparison => engine.render_preview_rgba(width, height, &params),
            View::Region {
                x,
                y,
                width,
                height,
            } => render_base_region(engine, x, y, width, height, &params),
        })?;
        self.cancel.check()?;
        let frame = Arc::new(frame);
        if let Some(key) = key {
            self.retouch.cached_live_l3 = Some(CachedLiveL3 {
                key,
                frame: Arc::clone(&frame),
            });
        }
        Ok(frame)
    }

    pub(super) fn grading_inputs(&mut self, plan: &RenderPlan<'_>) -> Result<AdjustParams> {
        apply_curves_if_changed(self, &plan.recipe.curves, &plan.recipe.local_curves)?;
        Ok(backend_params(self, &plan.native_p))
    }

    pub(super) fn render_retouch_display(
        &mut self,
        plan: &RenderPlan<'_>,
        contain_region_idx: Option<usize>,
        target_extent: Option<(u32, u32)>,
    ) -> Result<Frame> {
        let StageRequest {
            params,
            strengths,
            view,
            interactive,
            caller_interactive,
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
        let keep_texture = (params.keep_texture / 100.0).clamp(0.0, 1.0);
        let sub_key = compose_sub_key(sub);
        let keep_tex_q = crate::retouch::keys::keep_texture_key(keep_texture);
        if let Some(frame) = self.try_draft_grading(plan, target_extent)? {
            return Ok(frame);
        }
        let cache = CacheTarget {
            view,
            containing: contain_region_idx,
        }
        .get(&self.retouch)?;
        let (cache_origin, base_w, base_h) = (cache.origin, cache.base.width, cache.base.height);
        let crop_rect = match view {
            View::Region {
                x: ox,
                y: oy,
                width: w,
                height: h,
            } => [
                ox.checked_sub(cache_origin[0])
                    .context("retouch region left of cache")?,
                oy.checked_sub(cache_origin[1])
                    .context("retouch region above cache")?,
                w,
                h,
            ],
            _ => [0, 0, base_w, base_h],
        };
        let live_l3 = if has_l3 {
            Some(self.live_grading(plan, crop_rect)?)
        } else {
            None
        };
        // The display base is always sampled once from source at the display size; only the sparse
        // canonical correction field (canonical minus reference, exactly zero outside every
        // modified ROI) is projected onto it. A smaller preview must use the same source
        // sampling during a retouch drag and on release, or even the background jumps.
        let source_display = target_extent
            .filter(|_| matches!(view, View::Preview | View::Comparison))
            .filter(|&(w, h)| {
                w > base_w
                    || h > base_h
                    || (matches!(view, View::Preview) && (w != base_w || h != base_h))
            });
        let display_params = if has_l3 { native_p } else { l1_p };
        let source_params =
            source_display.and_then(|_| canonical_region::display_source_params(display_params));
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
            let hp = backend_params(self, &effective_source_params);
            let source_matches_l1 = source_params.is_some()
                && !recipe_has_l3_grading(recipe, &effective_source_params)?;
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
                    let source_key = if interactive {
                        None
                    } else {
                        let hash = crate::structured_hash::structured_hash(&hp)?;
                        Some(format!(
                            "{}:{hash:016x}:{}:{w}x{h}",
                            plan.key, self.sync.last_curves_sig
                        ))
                    };
                    if let Some(ref key) = source_key {
                        if let Some(cached) =
                            self.retouch.cached_display_source.as_ref().filter(|c| {
                                &c.key == key && (c.frame.width, c.frame.height) == (w, h)
                            })
                        {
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
            } else if let Some(frame) = live_l3.as_deref().filter(|_| source_params.is_none()) {
                &frame.rgba
            } else {
                &cache_ref
                    .context("missing canonical preview base")?
                    .base
                    .rgba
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
            if !caller_interactive
                && matches!(view, View::Preview)
                && (out.width, out.height) == (base_w, base_h)
            {
                let full = plan.request.full;
                let reference = match rendered_reference {
                    Some(pixels) => pixels,
                    None => display_reference.to_vec(),
                };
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
        sub_key: crate::retouch::CompositionKey,
        keep_tex_q: u32,
    ) {
        let StageRequest {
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
        let Some(non_warp_l3_sig) = self.non_warp_signature(plan.recipe, params) else {
            self.retouch.interactive_warp_base = None;
            return;
        };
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
    ) -> Result<Attempt> {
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
        {
            return Ok(Declined(Reason::UnsupportedMode));
        }
        if self.doc.decoded.is_none() {
            return Ok(Declined(Reason::SourceNotReady));
        }
        if self.doc.analysis.is_none() {
            return Ok(Declined(Reason::AnalysisNotReady));
        }
        if target.format() != wgpu::TextureFormat::Rgba8Unorm
            || !target.usage().contains(
                wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            )
        {
            return Ok(Declined(Reason::UnsupportedTarget));
        }
        if !self
            .engine
            .as_deref()
            .is_some_and(|e| e.supports_gpu_retouch_composite())
        {
            return Ok(Declined(Reason::BackendUnavailable));
        }
        let Some((base_w, base_h)) = self.retouch.caches[View::Preview.slot()]
            .as_ref()
            .map(|c| (c.base.width, c.base.height))
        else {
            return Ok(Declined(Reason::MaterialNotReady));
        };
        let (tw, th) = (target.width(), target.height());
        if tw == 0 || th == 0 || tw > base_w || th > base_h {
            return Ok(Declined(Reason::UnsupportedTarget));
        }
        if !interactive && (tw != base_w || th != base_h) {
            return Ok(Declined(Reason::UnsupportedTarget));
        }

        let gpu = self.cache_hub.gpu_coordinator();
        let _foreground = self.warmup.enter_with_gpu(gpu.clone());
        let _lease = self.cancel.enter(None)?;
        let Some(_work) =
            crate::runtime::work_admission::try_display(&gpu, tw, th, || self.cancel.check())?
        else {
            return Ok(Declined(Reason::Busy));
        };
        // DCP and gingiva can replace the source during prepare. Check the
        // binding once, against the same effective inputs as settled rendering.
        let eff_p = self.prepare_materialized_recipe(recipe, false)?;
        let Some(cache) = self.retouch.caches[View::Preview.slot()].as_ref() else {
            return Ok(Declined(Reason::MaterialNotReady));
        };
        let strengths = self.retouch_degrees(&eff_p);
        if !strengths.iter().any(|&s| s != 0.0) {
            return Ok(Declined(Reason::NoActiveStages));
        }
        let Some(dir) = self.config.retouch_models_dir.as_deref() else {
            return Ok(Declined(Reason::MaterialNotReady));
        };
        let sub = SparseSubParams::from_params(&eff_p);
        let sub_key = compose_sub_key(sub);
        let keep_tex_q = keys::keep_texture_key(eff_p.keep_texture / 100.0);
        let scope = MaterialScope::capture(self, &eff_p)?;
        let l1_key_str = l1_cache_key(
            &eff_p,
            recipe.dcp_profile_path.as_deref(),
            recipe.lens_profile_override.as_deref(),
        )?;
        let req_rect = pm_render_contract::ViewportRect::new(0, 0, base_w, base_h);
        let expected_key = scope.frame(req_rect, &l1_key_str);
        if cache.key != expected_key || (cache.base.width, cache.base.height) != (base_w, base_h) {
            return Ok(Declined(Reason::MaterialMismatch));
        }

        {
            // Wrinkle zones use one producer. Compare each resident stage
            // against a single metadata lookup for its shared graph.
            let mut wrinkles = None;
            for &i in &EXEC_ORDER {
                if strengths[i] == 0.0 {
                    continue;
                }
                let expected_up =
                    feature_upstream_for_view_mode_sub(&strengths, sub, i, View::Preview, true);
                if !cache.stages[i]
                    .as_ref()
                    .is_some_and(|s| s.quality == StageQuality::Exact && s.upstream == expected_up)
                {
                    return Ok(Declined(Reason::InexactStage));
                }
                if !self.retouch.stage_coverage_valid(
                    cache,
                    i,
                    req_rect,
                    ROI_STAGE_HALO,
                    &expected_up,
                ) {
                    return Ok(Declined(Reason::IncompleteCoverage));
                }
                let spec = &STAGE_SPECS[i];
                let Some(previous) = self.retouch.last_model_digests[i] else {
                    return Ok(Declined(Reason::MaterialNotReady));
                };
                let lookup = || {
                    self.cache_hub
                        .retouch_stage_digests(dir, spec.id, spec.preset, false)
                        .ok()
                        .flatten()
                };
                let current = if registry::is_wrinkle_v2_stage(i) {
                    *wrinkles.get_or_insert_with(lookup)
                } else {
                    lookup()
                };
                if current != Some(previous) {
                    return Ok(Declined(Reason::MaterialMismatch));
                }
            }
        }

        let (base_id, l2_id, l2_arc) = {
            let existing = cache.composed_l2.as_deref().and_then(|(cs, csub, ckt, c_rgba)| {
                (*cs == strengths
                    && *csub == sub_key
                    && *ckt == keep_tex_q
                    && c_rgba.len() == cache.base.rgba.len())
                .then(|| (cache.base_id, cache.composed_l2_id, Arc::clone(c_rgba)))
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
                let Some(cache) = self.retouch.cache(View::Preview) else {
                    return Ok(Declined(Reason::MaterialNotReady));
                };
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

        let native_p = strip_native_retouch_stages(eff_p, &strengths);
        let l3_hp = backend_params(self, &native_p);
        let engine = self
            .engine
            .as_deref()
            .context("display renderer unavailable")?;
        let Some(cache) = self.retouch.cache(View::Preview) else {
            return Ok(Declined(Reason::MaterialNotReady));
        };
        let result = engine.render_display_with_l3_transfer(
            target,
            &l3_hp,
            Some((base_id, l2_id)),
            [base_w, base_h],
            &cache.base.rgba,
            &l2_arc,
            true,
        );
        Attempt::from_render(result, || {
            self.sync.base_preview_cache = None;
            self.sync.base_preview_artifact = None;
            Route::BeautyL3
        })
    }
}
