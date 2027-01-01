use super::*;

impl Session {
    /// A containing region with complete endpoints can skip base and model production.
    pub(super) fn prepare_retouch_base(&mut self, plan: &RenderPlan<'_>) -> Result<Option<usize>> {
        let PersistentStageCtx {
            view, strengths, ..
        } = plan.request;
        let slot = view.slot();
        let RenderPlan {
            l1_p,
            has_l3,
            rect: req_rect,
            halo_pad,
            ..
        } = *plan;
        let pm_render_contract::ViewportRect {
            x,
            y,
            width,
            height,
        } = req_rect;
        let exact_pos = match view {
            View::Region { .. } => self
                .retouch
                .region_caches
                .iter()
                .position(|c| c.key == plan.key),
            _ => self.retouch.caches[slot]
                .as_ref()
                .filter(|c| c.key == plan.key)
                .map(|_| 0),
        };
        self.diagnostics.timings.cache_status = if exact_pos.is_some() {
            "l1_hit"
        } else {
            "miss"
        }
        .into();
        self.diagnostics.stages.clear();
        self.diagnostics.detailed.prepare_ms = self.diagnostics.timings.prepare_ms;
        self.diagnostics.detailed.lock_wait_ms = self.diagnostics.timings.lock_wait_ms;

        if let Some(pos) = exact_pos {
            if matches!(view, View::Region { .. }) && pos + 1 < self.retouch.region_caches.len() {
                let item = self.retouch.region_caches.remove(pos);
                self.retouch.region_caches.push(item);
            }
        } else {
            let contain_idx = match view {
                View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } => self.retouch.region_caches.iter().rposition(|c| {
                    c.geom_key == plan.geom_key
                        && c.origin[0] <= ox
                        && c.origin[1] <= oy
                        && c.origin[0] + c.base.width >= ox + rw
                        && c.origin[1] + c.base.height >= oy + rh
                        && plan.endpoint_ready(&self.retouch, c)
                }),
                _ => None,
            };
            if let Some(idx) = contain_idx {
                self.diagnostics.timings.cache_status = "region_l2_hit".into();
                return Ok(Some(idx));
            }
            let carried = if !matches!(view, View::Region { .. }) {
                self.retouch.caches[slot]
                    .take()
                    .filter(|old| old.mask_key == plan.mask_key)
            } else {
                self.retouch
                    .region_caches
                    .iter()
                    .rposition(|old| old.mask_key == plan.mask_key)
                    .map(|idx| self.retouch.region_caches.remove(idx))
            };
            self.notify("render", "retouch-base", 0.1);
            if has_l3 {
                let neutral_curves = Recipe::default().curves;
                let empty_local = HashMap::new();
                apply_curves_if_changed(self, &neutral_curves, &empty_local)?;
            }
            let l1_hp = backend_params(
                self,
                &crate::masks::strip_halide_vertical_stretch_if_pose(
                    self.doc.analysis.as_deref(),
                    &l1_p,
                ),
            );
            let l1_started = Instant::now();
            let base = run_with_renderer_retry(self, &l1_hp, |engine| match view {
                View::Full => render_full_base(engine, &l1_hp),
                View::Preview | View::Comparison => {
                    engine.render_preview_rgba(width, height, &l1_hp)
                }
                View::Region { .. } => render_base_region(engine, x, y, width, height, &l1_hp),
            })?;
            let l1_elapsed = l1_started.elapsed().as_secs_f64() * 1000.0;
            self.diagnostics.timings.l1_ms += l1_elapsed;
            self.diagnostics.detailed.l1_ms += l1_elapsed;
            self.cancel.check()?;
            let mut carried_stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
            let mut carried_cov: [Option<pm_render_contract::StageCoverage>; COUNT] =
                std::array::from_fn(|_| None);
            let mut carried_delta_pairs: Vec<(
                FeatureDeltaKey,
                Vec<features::CachedFeatureDelta512>,
            )> = Vec::new();
            let (carried_features, carried_skin_masks, carried_roi_masks) = match carried {
                Some(mut old) => {
                    let delta_mask = self
                        .retouch
                        .l1_snapshots
                        .get(&old.key)
                        .map(|prev_l1| warp_delta_mask(prev_l1, &l1_p))
                        .unwrap_or_else(|| {
                            if old.geom_key == plan.geom_key {
                                WarpZoneMask::NONE
                            } else if old.non_face_l1_key == plan.non_face_l1_key {
                                WarpZoneMask::EYE
                                    .union(WarpZoneMask::NOSE)
                                    .union(WarpZoneMask::MOUTH)
                                    .union(WarpZoneMask::LOWER_JAW_CHEEK)
                            } else {
                                WarpZoneMask::ALL
                            }
                        });
                    let mut dirty_domains = DomainMask::NONE;
                    for &i in &EXEC_ORDER {
                        let expected_up = feature_upstream_for_view_mode_sub(
                            strengths,
                            plan.sub,
                            i,
                            view,
                            plan.exact_stage(i),
                        );
                        let footprint = crate::retouch::registry::material_warp_footprint(i);
                        let cov_ok = self.retouch.stage_coverage_valid(
                            &old,
                            i,
                            req_rect,
                            halo_pad,
                            &expected_up,
                        );
                        let dom = stage_domains(i);
                        // A jaw drag may display the previous flyaway pass, but that pass
                        // must never seed the new geometry's exact RAM or disk entries.
                        if i == StageId::HairFlyaway.index()
                            && strengths[i] > 0.0
                            && matches!(view, View::Preview | View::Comparison)
                            && !plan.exact_stage(i)
                            && delta_mask == WarpZoneMask::LOWER_JAW_CHEEK
                            && cov_ok
                            && old.stages[i].as_ref().is_some_and(|s| s.upstream == expected_up)
                        {
                            let mut preview = old.stages[i].take().unwrap();
                            preview.quality = StageQuality::InteractiveApprox;
                            carried_stages[i] = Some(preview);
                            carried_cov[i] = self.retouch.coverage_for(&old.key, i);
                            dirty_domains = dirty_domains.union(dom);
                            continue;
                        }
                        let invariant = i != StageId::FaceTexturedSmooth.index()
                            && i != StageId::HairSmooth.index()
                            && i != StageId::JawlineEnhance.index()
                            && !matches!(old.stages[i].as_ref().map(|s| &s.data), Some(StageData::Teeth(_) | StageData::Glasses(_)))
                            && old.base.width == plan.rect.width
                            && old.base.height == plan.rect.height
                            && (old.geom_key == plan.geom_key
                                || (i != StageId::FaceBlemish.index()
                                    && !keys::uses_blemish_input(i, strengths)))
                            && !footprint.intersects(delta_mask)
                            && !dom.intersects(dirty_domains)
                            && cov_ok
                            && old.stages[i].is_some()
                            && stage_matches(&old.stages[i], &expected_up);
                        if invariant {
                            carried_stages[i] = old.stages[i].take();
                            carried_cov[i] = self.retouch.coverage_for(&old.key, i);
                            self.diagnostics.detailed.stage_warp_carried += 1;
                            if matches!(view, View::Preview | View::Comparison) {
                                let old_dk = feature_delta_key_sub(
                                    &old.geom_key,
                                    strengths,
                                    plan.sub,
                                    i,
                                    StageQuality::Exact,
                                );
                                if let Some(d) =
                                    self.retouch.feature_delta_cache.get(&old_dk).map(|d| d.as_ref().clone())
                                {
                                    carried_delta_pairs.push((
                                        feature_delta_key_sub(
                                            &plan.geom_key,
                                            strengths,
                                            plan.sub,
                                            i,
                                            StageQuality::Exact,
                                        ),
                                        d,
                                    ));
                                }
                            }
                        } else if strengths[i] != 0.0 {
                            dirty_domains = dirty_domains.union(dom);
                        }
                    }
                    self.retouch.clear_cache_metadata(&old.key);
                    if delta_mask == WarpZoneMask::NONE && old.geom_key == plan.geom_key {
                        (old.features, old.skin_masks, old.roi_masks)
                    } else {
                        (None, [None, None], HashMap::new())
                    }
                }
                None => (None, [None, None], HashMap::new()),
            };
            for (dk, d) in carried_delta_pairs {
                self.retouch.insert_feature_delta(dk, d);
            }
            let entry = Cache {
                key: plan.key.clone(),
                geom_key: plan.geom_key.clone(),
                mask_key: plan.mask_key.clone(),
                non_face_l1_key: plan.non_face_l1_key.clone(),
                origin: [x, y],
                base_id: next_retouch_buffer_id(),
                base,
                stages: carried_stages,
                features: carried_features,
                skin_masks: carried_skin_masks,
                composed_l2_id: 0,
                composed_l2: None,
                composed_l2_prefix: None,
                base_rgb_f32: None,
                roi_inputs: HashMap::new(),
                native_hd_roi_inputs: HashMap::new(),
                roi_masks: carried_roi_masks,
            };
            for (i, cov) in carried_cov.into_iter().enumerate() {
                if cov.is_some() {
                    self.retouch.set_coverage(&plan.key, i, cov);
                }
            }
            self.retouch.record_l1_snapshot(plan.key.clone(), l1_p);
            match view {
                View::Region { .. } => {
                    if self.retouch.region_caches.len() >= REGION_CACHE_LIMIT {
                        let evicted = self.retouch.region_caches.remove(0);
                        self.retouch.clear_cache_metadata(&evicted.key);
                    }
                    self.retouch.region_caches.push(entry);
                }
                _ => {
                    self.retouch.caches[slot] = Some(entry);
                }
            }
        }
        Ok(None)
    }

    pub(super) fn prepare_retouch_masks(&mut self, plan: &RenderPlan<'_>) -> Result<()> {
        let PersistentStageCtx {
            view,
            params,
            canvas,
            strengths,
            any_features,
            ..
        } = plan.request;
        // A carried sparse flyaway correction already has its mask and feathering
        // baked in. Defer scanning the new geometry until an actual producer needs it.
        let qsf = StageId::HairFlyaway.index();
        if matches!(view, View::Preview | View::Comparison)
            && !plan.exact_stage(qsf)
            && strengths[qsf] > 0.0
            && strengths.iter().enumerate().all(|(i, &s)| i == qsf || s == 0.0)
            && self.retouch.caches[view.slot()].as_ref().is_some_and(|cache| {
                matches!(cache.stages[qsf].as_ref(), Some(Stage {
                    quality: StageQuality::InteractiveApprox,
                    data: StageData::Sparse(_),
                    ..
                })) && plan.stage_ready(&self.retouch, cache, qsf)
            })
        {
            return self.cancel.check();
        }
        let (x, y) = (plan.rect.x, plan.rect.y);
        let optical = self.resolve_optical_lut_for_recipe_params(
            params,
            plan.recipe.lens_profile_override.as_deref(),
        );
        // Lazily initialize semantic feature context ONLY when this cache lacks one.
        let mask_roi_started = Instant::now();
        if self.retouch.cache_mut(view).unwrap().features.is_none() {
            let feature_context = if any_features {
                Some(self.retouch_feature_context_with_optical(params, canvas, optical.clone())?)
            } else if strengths.iter().any(|&d| d != 0.0) {
                self.doc
                    .analysis
                    .as_ref()
                    .and_then(|_| {
                        self.retouch_feature_context_with_optical(params, canvas, optical.clone())
                            .ok()
                    })
            } else {
                None
            };
            if let Some(mut context) = feature_context {
                let cache = self.retouch.cache_mut(view).unwrap();
                context.origin = [x, y];
                cache.features = Some(context);
            }
        }
        self.bind_retouch_preprocess_with_optical(view, params, canvas, optical)?;
        {
            let cache = self.retouch.cache_mut(view).unwrap();
            let need_all = (0..COUNT).any(|i| {
                strengths[i] != 0.0
                    && matches!(
                        StageId::from_index(i).map(|s| s.spec().exec),
                        Some(ExecKind::TiledFullFrame {
                            mask_slot: SkinMaskSlot::AllSkin
                        })
                    )
            }) && cache.skin_masks[SkinMaskSlot::AllSkin.index()].is_none();
            let need_face = (0..COUNT).any(|i| {
                strengths[i] != 0.0
                    && matches!(
                        StageId::from_index(i).map(|s| s.spec().exec),
                        Some(ExecKind::TiledFullFrame {
                            mask_slot: SkinMaskSlot::FaceSkin
                        })
                    )
            }) && cache.skin_masks[SkinMaskSlot::FaceSkin.index()].is_none();
            if (need_all || need_face) && cache.features.is_some() {
                let [all_m, face_m] = cache.features.as_ref().unwrap().skin_masks_for(
                    cache.base.width,
                    cache.base.height,
                    params.active_face,
                    need_all,
                    need_face,
                )?;
                if need_all {
                    cache.skin_masks[SkinMaskSlot::AllSkin.index()] = all_m;
                }
                if need_face {
                    let mut face_m = face_m;
                    if let Some(Pixels::Memory(ref mut buf)) = face_m {
                        let face_rects: Vec<[u32; 4]> = cache
                            .features
                            .as_ref()
                            .unwrap()
                            .rois(StageId::FaceBlemish.index())
                            .iter()
                            .map(|r| r.rect)
                            .collect();
                        if !face_rects.is_empty() {
                            let mut owned = buf.to_vec();
                            crate::retouch::refiners::face_skin_guard::attenuate_face_skin_mask_for_paint(
                                &cache.base.rgba,
                                cache.base.width as usize,
                                cache.base.height as usize,
                                &face_rects,
                                cache.origin,
                                &mut owned,
                            );
                            *buf = owned.into();
                        }
                    }
                    cache.skin_masks[SkinMaskSlot::FaceSkin.index()] = face_m;
                }
            }
        }
        self.diagnostics.detailed.mask_and_roi_ms += mask_roi_started.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

pub(crate) fn render_full_base(engine: &dyn RenderBackend, params: &AdjustParams) -> Result<Frame> {
    #[cfg(all(debug_assertions, not(feature = "wgpu-backend")))]
    if option_env!("PM_TEXTURED_FULL_DIAGNOSTIC") == Some("1") {
        let (w, h) = engine.output_size(params)?;
        return render_base_region(engine, 0, 0, w, h, params);
    }
    engine.export_rgba(params)
}

pub(in crate::retouch) fn render_base_region(
    engine: &dyn RenderBackend,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    params: &AdjustParams,
) -> Result<Frame> {
    if width <= 2560
        && height <= 2560
        && pm_render_contract::RenderExtent::preview(width, height).is_ok()
    {
        return engine.render_region_rgba(x, y, width, height, params);
    }
    let mut rgba = vec![0; width as usize * height as usize * 4];
    let mut gpu_ms = 0.0;
    for top in (0..height).step_by(1024) {
        for left in (0..width).step_by(1024) {
            let tile = engine.render_region_rgba(
                x + left,
                y + top,
                (width - left).min(1024),
                (height - top).min(1024),
                params,
            )?;
            gpu_ms += tile.gpu_ms;
            for row in 0..tile.height {
                let to = ((top + row) as usize * width as usize + left as usize) * 4;
                let from = row as usize * tile.width as usize * 4;
                rgba[to..to + tile.width as usize * 4]
                    .copy_from_slice(&tile.rgba[from..from + tile.width as usize * 4]);
            }
        }
    }
    Ok(Frame {
        width,
        height,
        rgba,
        gpu_ms,
        mip: 0,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_base_scaled_region(
    engine: &dyn RenderBackend,
    canvas_w: u32,
    canvas_h: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    params: &AdjustParams,
) -> Result<Frame> {
    if width <= 2560
        && height <= 2560
        && pm_render_contract::RenderExtent::preview(width, height).is_ok()
    {
        return engine.render_scaled_region_rgba(canvas_w, canvas_h, x, y, width, height, params);
    }
    let mut rgba = vec![0; width as usize * height as usize * 4];
    let mut gpu_ms = 0.0;
    for top in (0..height).step_by(1024) {
        for left in (0..width).step_by(1024) {
            let tile = engine.render_scaled_region_rgba(
                canvas_w,
                canvas_h,
                x + left,
                y + top,
                (width - left).min(1024),
                (height - top).min(1024),
                params,
            )?;
            gpu_ms += tile.gpu_ms;
            for row in 0..tile.height {
                let to = ((top + row) as usize * width as usize + left as usize) * 4;
                let from = row as usize * tile.width as usize * 4;
                rgba[to..to + tile.width as usize * 4]
                    .copy_from_slice(&tile.rgba[from..from + tile.width as usize * 4]);
            }
        }
    }
    Ok(Frame {
        width,
        height,
        rgba,
        gpu_ms,
        mip: 0,
    })
}
