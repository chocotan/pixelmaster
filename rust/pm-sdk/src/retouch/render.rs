use super::*;
use base::render_base_region;
pub(super) use canonical_region::ZoomMaterial;
pub(super) use coverage::compute_tiled_need_rect;
use request_cache::PersistentStageCtx;

mod base;
mod canonical_region;
mod compose;
mod coverage;
mod display;
mod plan;
mod stage_executor;
#[cfg(test)]
mod support_tests;

struct RenderPlan<'a> {
    recipe: &'a Recipe,
    request: PersistentStageCtx<'a>,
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
                let strengths = released_degrees(params, self.config.retouch_models_dir.as_deref());
                let native_p = without_retouch_model_params(
                    *params,
                    strengths[StageId::Hyq.index()] > 0.0,
                    strengths[StageId::Qyg.index()] > 0.0,
                    strengths[StageId::EyeWhiten.index()] > 0.0,
                    strengths[StageId::BodySkinUnify.index()] > 0.0,
                );
                let need_transfer_pad = recipe_has_l3_grading(
                    recipe,
                    &native_p,
                    strengths[StageId::Hyq.index()] > 0.0,
                    strengths[StageId::Qyg.index()] > 0.0,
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
        let strengths = released_degrees(params, dir.as_deref());
        let any_enabled = strengths.iter().any(|&d| d != 0.0);
        if any_enabled && dir.is_none() {
            bail!(
                "AI 精修模型未配置：请设置 retouchModelsDir 或 PM_RETOUCH_MODELS，指向 ml/exports"
            );
        }
        let native_p = without_retouch_model_params(
            *params,
            strengths[StageId::Hyq.index()] > 0.0,
            strengths[StageId::Qyg.index()] > 0.0,
            strengths[StageId::EyeWhiten.index()] > 0.0,
            strengths[StageId::BodySkinUnify.index()] > 0.0,
        );
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&backend_params(self, &native_p))?;
        if !any_enabled {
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
        let strengths = released_degrees(params, dir.as_deref());
        let any_enabled = strengths.iter().any(|&d| d != 0.0);
        let any_features = strengths
            .iter()
            .enumerate()
            .any(|(i, &d)| d != 0.0 && !is_tiled_stage(i));
        let hyq_active = strengths[StageId::Hyq.index()] > 0.0;
        let qyg_active = strengths[StageId::Qyg.index()] > 0.0;
        let eye_whiten_active = strengths[StageId::EyeWhiten.index()] > 0.0;
        let body_skin_unify_active = strengths[StageId::BodySkinUnify.index()] > 0.0;
        if any_enabled && dir.is_none() {
            bail!(
                "AI 精修模型未配置：请设置 retouchModelsDir 或 PM_RETOUCH_MODELS，指向 ml/exports"
            );
        }
        let native_p = without_retouch_model_params(
            *params,
            hyq_active,
            qyg_active,
            eye_whiten_active,
            body_skin_unify_active,
        );
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&backend_params(self, &native_p))?;
        if any_enabled {
            if let View::Region {
                x,
                y,
                width,
                height,
            } = view
            {
                return self.render_canonical_retouch_region(
                    recipe,
                    params,
                    native_p,
                    interactive,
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
        let request = PersistentStageCtx {
            params,
            strengths: &strengths,
            canvas,
            full: (full_w, full_h),
            view,
            interactive,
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
        self.render_retouch_display(plan, contained, target_extent)
    }

    fn execute_retouch_stages(&mut self, plan: &RenderPlan<'_>) -> Result<()> {
        let PersistentStageCtx {
            view, strengths, ..
        } = plan.request;
        let cache = match view {
            View::Region { .. } => self.retouch.region_caches.last(),
            _ => self.retouch.caches[view.slot()].as_ref(),
        }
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
    let request = PersistentStageCtx {
        params: &recipe.params,
        strengths: &[0.0; COUNT],
        view: View::Preview,
        full,
        canvas: preview_extent(full.0, full.1),
        interactive: false,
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
