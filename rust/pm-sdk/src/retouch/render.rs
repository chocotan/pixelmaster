use super::*;
pub(super) use base::render_base_region;
pub(crate) use base::render_full_base;
pub(super) use canonical_region::ZoomMaterial;
pub(super) use coverage::compute_tiled_need_rect;
use super::request::{ModelSource, StageRequest, StageRoute, StageRoutes};

mod base;
mod canonical_region;
mod compose;
mod coverage;
mod display;
mod native;
use native::{NativeProjection, Surface};
mod plan;
mod stage_executor;
#[cfg(test)]
mod support_tests;

struct RenderPlan<'a> {
    recipe: &'a Recipe,
    request: StageRequest<'a>,
    native_p: AdjustParams,
    l1_p: AdjustParams,
    sub: SparseSubParams,
    rect: pm_render_contract::ViewportRect,
    halo_pad: u32,
    exact_activation: [bool; COUNT],
    has_l3: bool,
    key: String,
    geom_key: String,
    mask_key: String,
    non_face_l1_key: String,
    model_generation: u64,
    model_stamps_sig: Option<u64>,
}

pub(super) fn transfer_region([x, y, w, h]: [u32; 4], [full_w, full_h]: [u32; 2]) -> [u32; 4] {
    let left = x.saturating_sub(16);
    let top = y.saturating_sub(16);
    [
        left,
        top,
        (x + w + 16).min(full_w) - left,
        (y + h + 16).min(full_h) - top,
    ]
}

impl Session {
    pub(crate) fn render_retouch_models(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
    ) -> Result<Frame> {
        self.render_retouch_models_with_mode(recipe, params, view, false)
    }
    pub(crate) fn render_retouch_models_with_mode(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
        interactive: bool,
    ) -> Result<Frame> {
        if let View::Region {
            x,
            y,
            width,
            height,
        } = view
        {
            if !interactive {
                let strengths = self.retouch_degrees(params);
                let native_p = strip_native_retouch_stages(*params, &strengths);
                let need_transfer_pad = recipe_has_l3_grading(
                    recipe,
                    &native_p,
                    strengths[StageId::EyeDarkCircles.index()] > 0.0,
                    strengths[StageId::FaceDeoil.index()] > 0.0,
                    strengths[StageId::EyeWhiten.index()] > 0.0,
                    strengths[StageId::BodySkinUnify.index()] > 0.0,
                )?;
                if need_transfer_pad {
                    let hp = backend_params(self, &native_p);
                    let (full_w, full_h) = self
                        .engine
                        .as_ref()
                        .context("renderer unavailable")?
                        .output_size(&hp)?;
                    let [fx, fy, fw, fh] = transfer_region([x, y, width, height], [full_w, full_h]);
                    let frame = self.render_retouch_models_for_target(
                        recipe,
                        params,
                        View::Region {
                            x: fx,
                            y: fy,
                            width: fw,
                            height: fh,
                        },
                        false,
                        None,
                    )?;
                    let rgba =
                        crop_rgba_slice(&frame.rgba, frame.width, [x - fx, y - fy, width, height]);
                    return Ok(Frame {
                        width,
                        height,
                        rgba,
                        ..frame
                    });
                }
            }
        }
        self.render_retouch_models_for_target(recipe, params, view, interactive, None)
    }
    pub(crate) fn render_retouch_scaled_region_with_mode(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        display_canvas: [u32; 2],
        rect: [u32; 4],
        interactive: bool,
    ) -> Result<Frame> {
        self.cancel.check()?;
        let path = self.doc.path.as_ref().context("no photo loaded")?;
        if !interactive && Some(source_stamp(path)?) != self.doc.source_stamp {
            bail!("source changed since open; reopen before retouch");
        }
        let dir = self.config.retouch_models_dir.clone();
        let strengths = self.retouch_degrees(params);
        let any_enabled = strengths.iter().any(|&d| d != 0.0);
        if any_enabled && dir.is_none() {
            bail!(
                "AI 精修模型未配置：请设置 retouchModelsDir 或 PM_RETOUCH_MODELS，指向 ml/exports"
            );
        }
        let native_p = strip_native_retouch_stages(*params, &strengths);
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&backend_params(self, &native_p))?;
        if !any_enabled {
            self.ensure_gpu_warp_synced(params)?;
            let hp = backend_params(
                self,
                &crate::masks::strip_halide_vertical_stretch_if_pose(
                    self.doc.analysis.as_deref(),
                    &native_p,
                ),
            );
            return run_with_renderer_retry(self, &hp, |engine| {
                base::render_base_scaled_region(
                    engine,
                    display_canvas[0],
                    display_canvas[1],
                    rect[0],
                    rect[1],
                    rect[2],
                    rect[3],
                    &hp,
                )
            });
        }
        self.ensure_gpu_warp_synced(params)?;
        self.render_canonical_retouch_region_on_canvas(
            recipe,
            params,
            native_p,
            interactive,
            [full_w, full_h],
            display_canvas,
            rect,
        )
    }
    /// Preview model inputs stay canonical; target_extent only sizes the final display.
    pub(crate) fn render_retouch_models_for_target(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
        interactive: bool,
        target_extent: Option<(u32, u32)>,
    ) -> Result<Frame> {
        let result =
            self.render_retouch_target_inner(recipe, params, view, interactive, target_extent);
        if result.is_err() {
            self.cancel.check()?;
        }
        result.map(|frame| match (view, target_extent) {
            (View::Preview, Some((w, h))) => fit_frame_to(frame, w, h),
            _ => frame,
        })
    }
    /// Ensure the GPU warp texture matches `params` before any GPU pixel producer runs
    /// whenever `Prepare` deferred warp upload for an interactive relative-grid fast path.
    fn ensure_gpu_warp_synced(&mut self, params: &AdjustParams) -> Result<()> {
        if !self.sync.gpu_warp_deferred {
            return Ok(());
        }
        let sig = crate::pipeline::geometry_sig(params);
        if sig == self.sync.last_geometry_sig {
            self.sync.gpu_warp_deferred = false;
            return Ok(());
        }
        if let (Some(analysis), Some(engine)) =
            (self.doc.analysis.clone(), self.engine.as_deref())
        {
            self.sync.geometry_body_support =
                Some(crate::masks::upload_geometry_anchors(engine, &analysis, params)?);
            self.sync.last_geometry_sig = sig.clone();
            self.sync.body_support_sig = sig;
            self.sync.gpu_warp_deferred = false;
        }
        Ok(())
    }

    /// Fast single-`stat` signature over active retouch models (and optional `.data` weights)
    /// without `canonicalize()` or file-body I/O, guarding interactive warp hits against hot-swaps.
    pub(super) fn fast_retouch_models_sig(
        &self,
        params: &AdjustParams,
        dir: Option<&Path>,
    ) -> Option<u64> {
        let identity = self
            .cache_hub
            .active_retouch_model_identity_fast(params, dir)
            .ok()?;
        crate::structured_hash::structured_hash(&identity).ok()
    }

    /// Fast pre-check used by `PreviewCommand::Prepare` to avoid uploading an unused 3MB GPU warp
    /// texture when `render_retouch_target_inner` will satisfy an interactive liquify drag via
    /// `interactive_warp_base` without invoking the GPU L1/L3 renderer.
    pub(crate) fn can_use_interactive_warp_base(&self, recipe: &Recipe) -> bool {
        if crate::masks::skin_texture::requested(&recipe.params) { return false; }
        let Some(base) = self.retouch.interactive_warp_base.as_ref() else {
            return false;
        };
        if self.doc.analysis.is_none() || base.model_generation != self.retouch.model_generation {
            return false;
        }
        let dir = self.config.retouch_models_dir.as_deref();
        let params = &recipe.params;
        let strengths = self.retouch_degrees(params);
        if !strengths.iter().any(|&v| v > 0.0) {
            return false;
        }
        let sub_key = compose_sub_key(SparseSubParams::from_params(params));
        let keep_tex_q = ((params.keep_texture / 100.0).clamp(0.0, 1.0) * 1000.0).round() as u32;
        base.strengths == strengths
            && base.sub_key == sub_key
            && base.keep_tex_q == keep_tex_q
            && [params, base.base_params.as_ref()].iter().all(|p| p.gum_reduce == 0.0 && p.gum_reduce_left == 0.0 && p.gum_reduce_right == 0.0)
            && crate::pipeline::geometry_sig(&base.base_params)
                != crate::pipeline::geometry_sig(params)
            && same_non_liquify_frame_transform(&base.base_params, params)
            && self.fast_retouch_models_sig(params, dir) == Some(base.model_stamps_sig)
    }

    fn render_retouch_target_inner(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
        interactive: bool,
        target_extent: Option<(u32, u32)>,
    ) -> Result<Frame> {
        self.cancel.check()?;
        let path = self.doc.path.as_ref().context("no photo loaded")?;
        if !interactive && Some(source_stamp(path)?) != self.doc.source_stamp {
            bail!("source changed since open; reopen before retouch");
        }
        let dir = self.config.retouch_models_dir.clone();
        let strengths = self.retouch_degrees(params);
        // Per-stage exactness for native stages is enforced inside `stage_executor::cache::lookup`;
        // keep caller interactive mode intact so non-native stages (hair/hand/foot/etc.) can reuse
        // interactive approximations during slider drag without forcing pipeline-wide exact misses.
        let caller_interactive = interactive;
        let any_enabled = strengths.iter().any(|&d| d != 0.0);
        let any_features = strengths
            .iter()
            .enumerate()
            .any(|(i, &d)| d != 0.0 && !is_tiled_stage(i));
        if any_enabled && dir.is_none() {
            bail!(
                "AI 精修模型未配置：请设置 retouchModelsDir 或 PM_RETOUCH_MODELS，指向 ml/exports"
            );
        }
        let native_p = strip_native_retouch_stages(*params, &strengths);
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&backend_params(self, &native_p))?;
        // Keep preview and region model deltas independent of the skin texture canvas.
        if any_enabled && matches!(view, View::Preview) && crate::masks::skin_texture::requested(params) {
            self.ensure_gpu_warp_synced(params)?;
            let (w, h) = target_extent.unwrap_or_else(|| preview_extent(full_w, full_h));
            return self.render_canonical_retouch_region_on_canvas(
                recipe, params, native_p, caller_interactive, [full_w, full_h], [w, h], [0, 0, w, h],
            );
        }
        if any_enabled {
            if let View::Region {
                x,
                y,
                width,
                height,
            } = view
            {
                self.ensure_gpu_warp_synced(params)?;
                return self.render_canonical_retouch_region(
                    recipe,
                    params,
                    native_p,
                    caller_interactive,
                    [full_w, full_h],
                    [x, y, width, height],
                );
            }
        }
        // Display size/fidelity must not change L1/model inputs or their cache identity.
        let canvas = match view {
            View::Preview | View::Comparison => preview_extent(full_w, full_h),
            _ => (full_w, full_h),
        };
        // Real-time interactive warp drag over an already-rendered retouched preview:
        // when ONLY face/body/hair liquify sliders change while dragging (`caller_interactive`),
        // warp the cached exact retouched preview by the relative warp field `W_live o W_base^-1`
        // so dragging stays <= 20ms without re-running all ONNX models per tick. Settled renders
        // (`caller_interactive == false`) always bypass this and compute exact warped retouch endpoints.
        if caller_interactive && matches!(view, View::Preview) && any_enabled {
            if let (Some(base), Some(analysis)) = (
                self.retouch.interactive_warp_base.as_ref(),
                self.doc.analysis.as_ref(),
            ) {
                let want_extent = target_extent.unwrap_or(canvas);
                let sub_key = compose_sub_key(SparseSubParams::from_params(params));
                let keep_tex_q = ((params.keep_texture / 100.0).clamp(0.0, 1.0) * 1000.0).round() as u32;
                if base.model_generation == self.retouch.model_generation
                    && base.width > 0
                    && base.height > 0
                    && want_extent.0 > 0
                    && want_extent.1 > 0
                    && base.strengths == strengths
                    && base.sub_key == sub_key
                    && base.keep_tex_q == keep_tex_q
                    && [params, base.base_params.as_ref()].iter().all(|p| p.gum_reduce == 0.0 && p.gum_reduce_left == 0.0 && p.gum_reduce_right == 0.0)
                    && crate::pipeline::geometry_sig(&base.base_params)
                        != crate::pipeline::geometry_sig(params)
                    && same_non_liquify_frame_transform(&base.base_params, params)
                    && self.fast_retouch_models_sig(params, dir.as_deref())
                        == Some(base.model_stamps_sig)
                {
                    let provenance = self.render_l1_material_identity(true)?;
                    let material_scope: String = provenance.0.iter().map(|v| format!("{v:02x}")).collect();
                    let mp_flag = u8::from(params.makeup_protect > 0.5);
                    let role_key = crate::retouch::role_routing::role_policy_key(params);
                    let cur_mask_key = format!(
                        "{material_scope}:{mp_flag}:{role_key:x}:{}:0:0:{}:{}:{:?}",
                        params.active_face.to_bits(),
                        canvas.0,
                        canvas.1,
                        params.crop
                    );
                    let cur_non_warp_sig = crate::structured_hash::structured_hash(&(
                        strip_liquify_params(params),
                        recipe.dcp_profile_path.as_deref(),
                        recipe.lens_profile_override.as_deref(),
                        &self.sync.last_curves_sig,
                    ))
                    .unwrap_or(0);
                    if base.mask_key == cur_mask_key && base.non_warp_l3_sig == cur_non_warp_sig {
                        let grid_res = if base.base_params.face_small != 0.0 || params.face_small != 0.0 {
                            crate::masks::compute_relative_warp_grid_with_support_and_optical(
                                analysis,
                                &base.base_params,
                                params,
                                self.sync.active_optical_lut.clone(),
                                self.sync.active_optical_lut.clone(),
                                64,
                                64,
                            )
                            .map(|(g, _)| g)
                        } else {
                            crate::masks::compute_relative_warp_grid_cached_768_with_optical(
                                analysis,
                                &base.base_params,
                                params,
                                self.sync.active_optical_lut.clone(),
                                64,
                                64,
                            )
                        };
                        if let Ok(rel_grid) = grid_res {
                            let rgba = crate::masks::warp_rgba8_by_relative_grid(
                                &base.rgba,
                                base.width,
                                base.height,
                                &rel_grid,
                                64,
                                64,
                            );
                            let frame = fit_frame_to(
                                Frame {
                                    width: base.width,
                                    height: base.height,
                                    rgba,
                                    gpu_ms: self.diagnostics.timings.backend_wall_ms,
                                    mip: 0,
                                },
                                want_extent.0,
                                want_extent.1,
                            );
                            self.diagnostics.timings.cache_status = "interactive_warp_hit".into();
                            return Ok(frame);
                        }
                    }
                }
            }
        }
        // Any non-relative-grid path (View::Full, View::Comparison, View::Preview miss, or
        // interactive_warp_base miss) produces GPU L1/L3 pixels and must have current warp uploaded.
        self.ensure_gpu_warp_synced(params)?;
        let request = StageRequest {
            routes: StageRoutes::resolve(&strengths, dir.as_deref()),
            params,
            strengths: &strengths,
            canvas,
            full: (full_w, full_h),
            view,
            interactive,
            caller_interactive,
            any_features,
            dir: dir.as_deref(),
        };
        let plan = RenderPlan::prepare(self, recipe, request, native_p)?;
        self.render_retouch_plan(&plan, target_extent)
    }

    fn render_retouch_plan(
        &mut self,
        plan: &RenderPlan<'_>,
        target_extent: Option<(u32, u32)>,
    ) -> Result<Frame> {
        let contained = self.prepare_retouch_base(plan)?;
        if contained.is_none() {
            self.prepare_retouch_masks(plan)?;
            self.execute_retouch_stages(plan)?;
        }
        let surface = if target_extent.is_none_or(|e| e == plan.request.canvas) {
            Surface::WholeCanvas
        } else {
            Surface::Viewport
        };
        let projection = NativeProjection::select(
            self.retouch.caches[plan.request.view.slot()].as_ref(),
            plan.request.strengths,
            &plan.request.routes,
            surface,
        );
        if let Some(projection) = projection.filter(|_| !plan.has_l3 && plan.request.params.makeup_protect <= 0.5) {
            let view = plan.request.view;
            let (w, h) = target_extent.unwrap_or(plan.request.canvas);
            let mut output = if matches!(view, View::Preview) && (w, h) != plan.request.canvas {
                let hp = backend_params(self, &plan.native_p);
                run_with_renderer_retry(self, &hp, |engine| engine.render_preview_rgba(w, h, &hp))?
            } else {
                let base = &self.retouch.cache_mut(view).context("missing native stage base")?.base;
                Frame { width: base.width, height: base.height, rgba: base.rgba.clone(), gpu_ms: base.gpu_ms, mip: base.mip }
            };
            let extent = [output.width, output.height];
            let cache = self.retouch.cache_mut(view).context("missing native stage cache")?;
            projection.project(cache, plan.sub, &mut output, extent, [0, 0], &self.cancel)?;
            let sub_key = compose_sub_key(plan.sub);
            let keep_tex_q =
                ((plan.request.params.keep_texture / 100.0).clamp(0.0, 1.0) * 1000.0).round() as u32;
            self.cache_interactive_warp_base(plan, &output, sub_key, keep_tex_q);
            return Ok(output);
        }
        self.render_retouch_display(plan, contained, target_extent)
    }

    fn execute_retouch_stages(&mut self, plan: &RenderPlan<'_>) -> Result<()> {
        let StageRequest {
            view, strengths, ..
        } = plan.request;
        let cache = self.retouch.cache(view)
        .context("retouch cache missing before stage execution")?;
        if plan.endpoint_ready(&self.retouch, cache) {
            self.diagnostics.timings.cache_status = "endpoint_hit".into();
        }
        let region_filter = coverage::compute_region_safe_stage_filter(view, cache, strengths);
        let stale: Vec<_> = EXEC_ORDER
            .iter()
            .copied()
            .filter(|&i| {
                strengths[i] != 0.0
                    && cache.stages[i].is_some()
                    && !plan.stage_ready(&self.retouch, cache, i)
            })
            .collect();
        for i in stale {
            self.retouch.invalidate_stage_and_downstream(view, i);
        }
        pm_render_contract::span_timing::measure("retouch.stageExec", "backend.total", || {
            let mut frame = stage_executor::FrameExchange::new(
                plan.request,
                &plan.geom_key,
                plan.rect,
                plan.sub,
                region_filter.as_ref().map(|(mask, _)| mask),
                region_filter.map(|(_, completeness)| completeness),
            );
            frame.exact_activation = plan.exact_activation;
            stage_executor::execute(self, &frame)
        })
    }
}

#[cfg(test)]
fn seed_test_endpoint_base(
    session: &mut Session,
    recipe: &Recipe,
    full: (u32, u32),
    dir: &Path,
) -> Result<Frame> {
    // Seed L1 in the enabled producer scope; synthetic endpoints below replace inference only.
    for (degree, spec) in released_degrees(&recipe.params, Some(dir))
        .iter()
        .zip(&STAGE_SPECS)
    {
        if *degree == 0.0 {
            continue;
        }
        let path = pm_ai::model_paths::resolve_retouch_paths(dir, spec.preset.key()).model;
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, b"CPU fixture producer identity; never loaded")?;
    }
    let request = StageRequest {
        routes: StageRoutes::resolve(&[0.0; COUNT], Some(dir)),
        params: &recipe.params,
        strengths: &[0.0; COUNT],
        view: View::Preview,
        full,
        canvas: preview_extent(full.0, full.1),
        interactive: false,
        caller_interactive: false,
        any_features: false,
        dir: Some(dir),
    };
    let plan = RenderPlan::prepare(
        session,
        recipe,
        request,
        native_params(&recipe.params, Some(dir)),
    )?;
    session.render_retouch_plan(&plan, None)
}

pub(crate) fn full_preview(w: u32, h: u32, options: PreviewOptions) -> bool {
    (options.max_width == 0 && options.max_height == 0)
        || (options.max_width >= w && options.max_height >= h)
}

/// Canonical preview target dimensions shared by BOTH Halide-only and AI-retouch preview paths
/// so enabling/disabling AI retouch never shifts output size by 1px due to intermediate rounding.
pub(crate) fn preview_dimensions(out_w: u32, out_h: u32, options: PreviewOptions) -> (u32, u32) {
    let ow = out_w.max(1);
    let oh = out_h.max(1);
    if full_preview(ow, oh, options) {
        return (ow, oh);
    }
    let cap_w = if options.max_width == 0 {
        pm_render_contract::MAX_PREVIEW_WIDTH
    } else {
        options.max_width.min(pm_render_contract::MAX_PREVIEW_WIDTH)
    };
    let cap_h = if options.max_height == 0 {
        pm_render_contract::MAX_PREVIEW_HEIGHT
    } else {
        options
            .max_height
            .min(pm_render_contract::MAX_PREVIEW_HEIGHT)
    };
    let mut scale = (cap_w as f64 / ow as f64)
        .min(cap_h as f64 / oh as f64)
        .min(1.0);
    let pixels = (ow as f64 * scale) * (oh as f64 * scale);
    if pixels > pm_render_contract::MAX_PREVIEW_PIXELS as f64 {
        scale *= (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / pixels).sqrt() * 0.999;
    }
    (
        ((ow as f64 * scale).floor() as u32).clamp(1, pm_render_contract::MAX_PREVIEW_WIDTH),
        ((oh as f64 * scale).floor() as u32).clamp(1, pm_render_contract::MAX_PREVIEW_HEIGHT),
    )
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn fit_frame(frame: Frame, options: PreviewOptions) -> Frame {
    let (w, h) = preview_dimensions(frame.width, frame.height, options);
    fit_frame_to(frame, w, h)
}

#[cfg(test)]
pub(crate) fn crop_frame(frame: &Frame, x: u32, y: u32, w: u32, h: u32) -> Frame {
    let mut rgba = Vec::with_capacity(w as usize * h as usize * 4);
    for row in y..y + h {
        let start = (row as usize * frame.width as usize + x as usize) * 4;
        rgba.extend_from_slice(&frame.rgba[start..start + w as usize * 4]);
    }
    Frame {
        width: w,
        height: h,
        rgba,
        gpu_ms: frame.gpu_ms,
        mip: 0,
    }
}
