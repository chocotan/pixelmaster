use super::*;

mod stage_executor;
mod canonical_region;

pub(super) fn transfer_region([x, y, w, h]: [u32; 4], [full_w, full_h]: [u32; 2]) -> [u32; 4] {
    let left = x.saturating_sub(16);
    let top = y.saturating_sub(16);
    [left, top, (x + w + 16).min(full_w) - left, (y + h + 16).min(full_h) - top]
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
        if let View::Region { x, y, width, height } = view {
            if !interactive {
                let strengths = degrees_with_dir(params, self.config.retouch_models_dir.as_deref());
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
                    let (full_w, full_h) = self.engine.as_ref().context("renderer unavailable")?.output_size(&hp)?;
                    let [fx, fy, fw, fh] = transfer_region([x, y, width, height], [full_w, full_h]);
                    let frame = self.render_retouch_models_for_target(recipe, params,
                        View::Region { x: fx, y: fy, width: fw, height: fh }, false, None)?;
                    let rgba = crop_rgba_slice(&frame.rgba, frame.width, [x - fx, y - fy, width, height]);
                    return Ok(Frame { width, height, rgba, ..frame });
                }
            }
        }
        self.render_retouch_models_for_target(recipe, params, view, interactive, None)
    }
    /// Preview model inputs stay canonical; target_extent only sizes the final display.
    pub(crate) fn render_retouch_models_for_target(
        &mut self, recipe: &Recipe, params: &AdjustParams, view: View,
        interactive: bool, target_extent: Option<(u32, u32)>,
    ) -> Result<Frame> {
        let result = self.render_retouch_target_inner(recipe, params, view, interactive, target_extent);
        if result.is_err() { self.cancel.check()?; }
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
        let strengths = degrees_with_dir(params, dir.as_deref());
        let any_enabled = strengths.iter().any(|&d| d != 0.0);
        let any_features = strengths
            .iter()
            .enumerate()
            .any(|(i, &d)| d != 0.0 && !is_tiled_stage(i));
        let hyq_active = strengths[StageId::Hyq.index()] > 0.0;
        let qyg_active = strengths[StageId::Qyg.index()] > 0.0;
        let eye_whiten_active = strengths[StageId::EyeWhiten.index()] > 0.0;
        let body_skin_unify_active = strengths[StageId::BodySkinUnify.index()] > 0.0;
        let sub = SparseSubParams::from_params(params);
        let wocan_keep = sub.wocan_keep;
        let makeup_protect = params.makeup_protect > 0.5;
        if any_enabled && dir.is_none() {
            bail!("AI 精修模型未配置：请设置 retouchModelsDir 或 PM_RETOUCH_MODELS，指向 ml/exports");
        }
        let native_p = without_retouch_model_params(
            *params, hyq_active, qyg_active, eye_whiten_active,
            body_skin_unify_active,
        );
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&backend_params(self, &native_p))?;
        if any_enabled {
            if let View::Region { x, y, width, height } = view {
                return self.render_canonical_retouch_region(
                    recipe, params, native_p, interactive, [full_w, full_h], [x, y, width, height],
                );
            }
        }
        // Display size/fidelity must not change L1/model inputs or their cache identity.
        let canvas = match view {
            View::Preview | View::Comparison => preview_extent(full_w, full_h),
            _ => (full_w, full_h),
        };
        self.render_retouch_target_body(
            recipe, params, view, interactive, target_extent,
            dir, strengths, any_enabled, any_features,
            hyq_active, qyg_active, eye_whiten_active, body_skin_unify_active,
            sub, wocan_keep, makeup_protect, native_p, full_w, full_h, canvas,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn render_retouch_target_body(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
        interactive: bool,
        target_extent: Option<(u32, u32)>,
        dir: Option<PathBuf>,
        strengths: [f32; COUNT],
        any_enabled: bool,
        any_features: bool,
        hyq_active: bool,
        qyg_active: bool,
        eye_whiten_active: bool,
        body_skin_unify_active: bool,
        sub: SparseSubParams,
        wocan_keep: f32,
        makeup_protect: bool,
        native_p: AdjustParams,
        full_w: u32,
        full_h: u32,
        canvas: (u32, u32),
    ) -> Result<Frame> {
        let slot = view.slot();
        if let Some(dir) = dir.as_deref() {
            for (i, (&deg, spec)) in strengths.iter().zip(STAGE_SPECS.iter()).enumerate() {
                if deg == 0.0 {
                    continue;
                }
                let path = pm_ai::model_paths::resolve_retouch_paths(dir, spec.preset.key()).model;
                let digest = self.cache_hub.model_digests(&path)
                    .with_context(|| format!("active retouch model {}: {}", spec.preset.key(), path.display()))?;
                if self.retouch.last_model_digests[i].is_some_and(|prev| prev != digest) {
                    self.retouch.invalidate_model_changed(i);
                }
                self.retouch.last_model_digests[i] = Some(digest);
            }
        }
        let provenance = self.render_l1_material_identity(true)?;
        let material_scope: String = provenance.0.iter().map(|v| format!("{v:02x}")).collect();
        let revision = u64::from_le_bytes(provenance.0[..8].try_into().unwrap());
        let l1_p = l1_params(params);
        let mp_flag = u8::from(makeup_protect);
        let l1_key_str = l1_cache_key(&l1_p, recipe.dcp_profile_path.as_deref())?;
        let non_face_l1_key = format!(
            "{material_scope}:{mp_flag}:{}",
            l1_cache_key(&non_face_l1_params(params), recipe.dcp_profile_path.as_deref())?
        );
        let (x, y, width, height) = match view {
            View::Full => (0, 0, full_w, full_h),
            View::Preview | View::Comparison => {
                let (w, h) = canvas;
                (0, 0, w, h)
            }
            View::Region {
                x,
                y,
                width,
                height,
            } => {
                // Only expand by HALO per active whole-image tiled stage so single-stage
                // presets (e.g. blemish only) avoid 3x padding overhead. Feature stages (3..41)
                // project cached 512x512 ROI deltas directly onto this clipped region instead of
                // ballooning the region bbox to cover whole-head/body ROIs.
                let layers = (0..COUNT)
                    .filter(|&i| is_tiled_stage(i) && strengths[i] != 0.0)
                    .count() as u32;
                let context = HALO * layers;
                let left = x.saturating_sub(context) / 16 * 16;
                let top = y.saturating_sub(context) / 16 * 16;
                (
                    left,
                    top,
                    (x + width + context).min(full_w) - left,
                    (y + height + context).min(full_h) - top,
                )
            }
        };
        let req_rect = pm_render_contract::ViewportRect::new(x, y, width, height);
        let active_tiled_count = (0..COUNT)
            .filter(|&i| is_tiled_stage(i) && strengths[i] != 0.0)
            .count() as u32;
        let halo_pad = HALO * active_tiled_count;
        let key = format!("{material_scope}:{mp_flag}:{x}:{y}:{width}:{height}:{l1_key_str}");
        let geom_key = format!(
            "{material_scope}:{mp_flag}:{}:{}x{}",
            geometry_cache_key(&l1_p, revision, recipe.dcp_profile_path.as_deref())?,
            canvas.0,
            canvas.1,
        );
        // Decouple spatial crop/origin/face-selection match key from localized sculpting warps so
        // eye/mouth/jaw slider changes keep all disjoint AI stages cached cleanly!
        let mask_key = format!(
            "{material_scope}:{mp_flag}:{}:{}:{}:{}:{}:{:?}",
            params.active_face.to_bits(),
            x,
            y,
            width,
            height,
            params.crop
        );
        let has_l3 = recipe_has_l3_grading(
            recipe,
            params,
            hyq_active,
            qyg_active,
            eye_whiten_active,
            body_skin_unify_active,
        )?;
        let stage_is_ready_in = |rt: &RetouchRuntime, c: &Cache| {
            strengths.iter().enumerate().all(|(i, &d)| {
                if d == 0.0 {
                    return true;
                }
                let expected =
                    feature_upstream_for_view_mode(&strengths, wocan_keep, i, view, !interactive);
                if !rt.stage_coverage_valid(c, i, req_rect, halo_pad, &expected) {
                    return false;
                }
                if interactive && c.stages[i].is_some() {
                    return true;
                }
                stage_matches(&c.stages[i], &expected)
            })
        };
        let exact_pos = match view {
            View::Region { .. } => self.retouch.region_caches.iter().position(|c| c.key == key),
            _ => self.retouch.caches[slot]
                .as_ref()
                .filter(|c| c.key == key)
                .map(|_| 0),
        };
        self.render_timings.cache_status =
            if exact_pos.is_some() { "l1_hit" } else { "miss" }.into();
        self.last_stage_records.clear();
        self.detailed_timings.prepare_ms = self.render_timings.prepare_ms;
        self.detailed_timings.lock_wait_ms = self.render_timings.lock_wait_ms;

        // Interactive drags NEVER strip active AI retouch stages, and zoomed Region renders
        // directly reuse/project cached ROI deltas without running a duplicate 22-stage prewarm pass.
        let exact_pos = match view {
            View::Region { .. } => self.retouch.region_caches.iter().position(|c| c.key == key),
            _ => self.retouch.caches[slot]
                .as_ref()
                .filter(|c| c.key == key)
                .map(|_| 0),
        };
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
                    c.geom_key == geom_key
                        && c.origin[0] <= ox
                        && c.origin[1] <= oy
                        && c.origin[0] + c.base.width >= ox + rw
                        && c.origin[1] + c.base.height >= oy + rh
                        && stage_is_ready_in(&self.retouch, c)
                }),
                _ => None,
            };
            if let Some(idx) = contain_idx {
                self.render_timings.cache_status = "region_l2_hit".into();
                let View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } = view
                else {
                    unreachable!()
                };
                let (cx, cy, base_w, base_h) = {
                    let cache = &self.retouch.region_caches[idx];
                    (cache.origin[0], cache.origin[1], cache.base.width, cache.base.height)
                };
                let keep_texture = (params.keep_texture / 100.0).clamp(0.0, 1.0);
                let live_l3 = if has_l3 {
                    apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
                    let l3_p = backend_params(
                        self,
                        &crate::masks::strip_halide_vertical_stretch_if_pose(
                            self.doc.analysis.as_deref(),
                            &native_p,
                        ),
                    );
                    let f = run_with_renderer_retry(self, &l3_p, |engine| {
                        render_base_region(engine, ox, oy, rw, rh, &l3_p)
                    })?;
                    self.cancel.check()?;
                    Some(f)
                } else {
                    None
                };
                let _ = (base_w, base_h);
                return self.compose_l2_and_transfer_l3_for_cache(
                    view,
                    Some(idx),
                    live_l3,
                    &strengths,
                    sub,
                    keep_texture,
                    interactive,
                    !interactive,
                    [ox - cx, oy - cy, rw, rh],
                    None,
                );
            }
            let carried = if !matches!(view, View::Region { .. }) {
                self.retouch.caches[slot]
                    .take()
                    .filter(|old| old.mask_key == mask_key)
            } else {
                self.retouch
                    .region_caches
                    .iter()
                    .rposition(|old| old.mask_key == mask_key)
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
                View::Full => engine.export_rgba(&l1_hp),
                View::Preview | View::Comparison => engine.render_preview_rgba(width, height, &l1_hp),
                View::Region { .. } => render_base_region(engine, x, y, width, height, &l1_hp),
            })?;
            let l1_elapsed = l1_started.elapsed().as_secs_f64() * 1000.0;
            self.render_timings.l1_ms += l1_elapsed;
            self.detailed_timings.l1_ms += l1_elapsed;
            self.cancel.check()?;
            let mut carried_stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
            let mut carried_cov: [Option<pm_render_contract::StageCoverage>; COUNT] =
                std::array::from_fn(|_| None);
            let mut carried_delta_pairs: Vec<(FeatureDeltaKey, Vec<features::CachedFeatureDelta512>)> =
                Vec::new();
            let (carried_features, carried_skin_masks, carried_roi_masks) = match carried {
                Some(mut old) => {
                    let delta_mask = self
                        .retouch
                        .l1_snapshots
                        .get(&old.key)
                        .map(|prev_l1| warp_delta_mask(prev_l1, &l1_p))
                        .unwrap_or_else(|| {
                            if old.geom_key == geom_key {
                                WarpZoneMask::NONE
                            } else if old.non_face_l1_key == non_face_l1_key {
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
                        let expected_up = feature_upstream_for_view_mode(
                            &strengths,
                            wocan_keep,
                            i,
                            view,
                            !interactive,
                        );
                        let footprint = stage_warp_footprint(i);
                        let cov_ok = self
                            .retouch
                            .stage_coverage_valid(&old, i, req_rect, halo_pad, &expected_up);
                        let dom = stage_domains(i);
                        let invariant = !footprint.intersects(delta_mask)
                            && !dom.intersects(dirty_domains)
                            && cov_ok
                            && old.stages[i].is_some()
                            && stage_matches(&old.stages[i], &expected_up);
                        if invariant {
                            carried_stages[i] = old.stages[i].take();
                            carried_cov[i] = self.retouch.coverage_for(&old.key, i);
                            self.detailed_timings.stage_warp_carried += 1;
                            if matches!(view, View::Preview | View::Comparison) {
                                let old_dk =
                                    feature_delta_key(&old.geom_key, &strengths, wocan_keep, i, StageQuality::Exact);
                                if let Some(d) = self.retouch.feature_delta_cache.get(&old_dk).cloned() {
                                    carried_delta_pairs.push((
                                        feature_delta_key(&geom_key, &strengths, wocan_keep, i, StageQuality::Exact),
                                        d,
                                    ));
                                }
                            }
                        } else if strengths[i] != 0.0 {
                            dirty_domains = dirty_domains.union(dom);
                        }
                    }
                    self.retouch.clear_cache_metadata(&old.key);
                    if delta_mask == WarpZoneMask::NONE && old.geom_key == geom_key {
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
                key: key.clone(),
                geom_key: geom_key.clone(),
                mask_key,
                non_face_l1_key,
                origin: [x, y],
                base,
                stages: carried_stages,
                features: carried_features,
                skin_masks: carried_skin_masks,
                composed_l2: None,
                base_rgb_f32: None,
                roi_inputs: HashMap::new(),
                roi_masks: carried_roi_masks,
            };
            for (i, cov) in carried_cov.into_iter().enumerate() {
                if cov.is_some() {
                    self.retouch.set_coverage(&key, i, cov);
                }
            }
            self.retouch.record_l1_snapshot(key.clone(), l1_p);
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
        // Lazily initialize semantic feature context ONLY when this cache lacks one.
        let mask_roi_started = Instant::now();
        if self.retouch.cache_mut(view).unwrap().features.is_none() {
            let feature_context = if any_features {
                Some(self.retouch_feature_context(params, canvas)?)
            } else if any_enabled {
                self.doc.analysis.as_ref()
                    .and_then(|_| self.retouch_feature_context(params, canvas).ok())
            } else {
                None
            };
            if let Some(mut context) = feature_context {
                let cache = self.retouch.cache_mut(view).unwrap();
                context.origin = [x, y];
                cache.features = Some(context);
            }
        }
        self.bind_retouch_preprocess(view, params, canvas)?;
        {
            let cache = self.retouch.cache_mut(view).unwrap();
            let need_all = (0..COUNT).any(|i| {
                strengths[i] != 0.0
                    && matches!(
                        StageId::from_index(i).map(|s| s.spec().exec),
                        Some(ExecKind::TiledFullFrame { mask_slot: SkinMaskSlot::AllSkin })
                    )
            }) && cache.skin_masks[SkinMaskSlot::AllSkin.index()].is_none();
            let need_face = (strengths[StageId::Textured.index()] != 0.0
                || strengths[StageId::NeutralGray.index()] != 0.0)
                && cache.skin_masks[SkinMaskSlot::FaceSkin.index()].is_none();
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
                    cache.skin_masks[SkinMaskSlot::FaceSkin.index()] = face_m;
                }
            }
        }
        self.detailed_timings.mask_and_roi_ms += mask_roi_started.elapsed().as_secs_f64() * 1000.0;
        let is_endpoint_hit = match view {
            View::Region { .. } => self
                .retouch
                .region_caches
                .last()
                .is_some_and(|c| stage_is_ready_in(&self.retouch, c)),
            _ => self.retouch.caches[view.slot()]
                .as_ref()
                .is_some_and(|c| stage_is_ready_in(&self.retouch, c)),
        };
        if is_endpoint_hit {
            self.render_timings.cache_status = "endpoint_hit".into();
        }
        let region_filter = self
            .retouch
            .cache_mut(view)
            .and_then(|c| request_cache::compute_region_safe_stage_filter(view, c, &strengths));
        let region_mask = region_filter.as_ref().map(|(m, _)| *m);
        let region_completeness = region_filter.as_ref().map(|(_, comp)| *comp);

        let to_invalidate: Vec<usize> = {
            let mut bad = Vec::new();
            let cache_opt = match view {
                View::Region { .. } => self.retouch.region_caches.last(),
                _ => self.retouch.caches[view.slot()].as_ref(),
            };
            if let Some(c) = cache_opt {
                for &i in &EXEC_ORDER {
                    if strengths[i] == 0.0 || c.stages[i].is_none() {
                        continue;
                    }
                    let expected =
                        feature_upstream_for_view_mode(&strengths, wocan_keep, i, view, !interactive);
                    let valid_cov =
                        self.retouch
                            .stage_coverage_valid(c, i, req_rect, halo_pad, &expected);
                    let matches = stage_matches(&c.stages[i], &expected);
                    if !valid_cov || (!interactive && !matches) {
                        bad.push(i);
                    }
                }
            }
            bad
        };
        for st_idx in to_invalidate {
            self.retouch.invalidate_stage_and_downstream(view, st_idx);
        }

        pm_render_contract::span_timing::measure("retouch.stageExec", "backend.total", || {
            self.execute_retouch_stages(
                view,
                interactive,
                full_w,
                full_h,
                x,
                y,
                width,
                height,
                &geom_key,
                params,
                canvas,
                &strengths,
                sub,
                wocan_keep,
                any_features,
                dir.as_deref(),
                region_mask.as_ref(),
                region_completeness,
            )
        })?;
        let keep_texture = (params.keep_texture / 100.0).clamp(0.0, 1.0);
        let sub_key = compose_sub_key(sub);
        let keep_tex_q = (keep_texture.clamp(0.0, 1.0) * 1000.0).round() as u32;
        // Fast interactive L3 color-drag path when AI retouch is active:
        // Instead of rendering Halide L3 at 2048px (~47ms) + 3x 11MB clones + 16-tap exp()
        // + downscaling 2048->1024 on CPU, cache a downscaled (base_l1, l2) pair at the
        // requested draft target size (e.g. 1024px) and run Halide L3 + linear transfer
        // directly at draft resolution (~5-8ms total!).
        let draft_l3_target = if interactive && has_l3 && matches!(view, View::Preview) {
            target_extent.filter(|&(tw, th)| tw > 0 && th > 0 && tw <= width && th <= height && (tw < width || th < height))
        } else {
            None
        };
        if let Some((tw, th)) = draft_l3_target {
            let cache_key = self.retouch.cache_mut(view).unwrap().key.clone();
            let (draft_base, draft_l2) = {
                let hit = self.retouch.draft_l1_l2_cache.as_ref().filter(|d| {
                    d.key == cache_key
                        && d.strengths == strengths
                        && d.sub_key == sub_key
                        && d.keep_tex_q == keep_tex_q
                        && d.width == tw
                        && d.height == th
                });
                if let Some(d) = hit {
                    if self.render_timings.cache_status.is_empty() {
                        self.render_timings.cache_status = "draft_l2_hit".into();
                    }
                    (std::sync::Arc::clone(&d.base_rgba), std::sync::Arc::clone(&d.l2_rgba))
                } else {
                    let (bw, bh, base_full) = {
                        let cache = self.retouch.cache_mut(view).unwrap();
                        (cache.base.width, cache.base.height, cache.base.rgba.clone())
                    };
                    let l2_frame = self.compose_l2_and_transfer_l3_for_cache(
                        view,
                        None,
                        None,
                        &strengths,
                        sub,
                        keep_texture,
                        true,
                        false,
                        [0, 0, bw, bh],
                        None,
                    )?;
                    let b_small = fit_frame_to(
                        Frame { width: bw, height: bh, rgba: base_full, gpu_ms: 0.0, mip: 0 },
                        tw,
                        th,
                    );
                    let l2_small = fit_frame_to(
                        l2_frame,
                        tw,
                        th,
                    );
                    let b_arc = std::sync::Arc::new(b_small.rgba);
                    let l2_arc = std::sync::Arc::new(l2_small.rgba);
                    self.retouch.draft_l1_l2_cache = Some(DraftL1L2Cache {
                        key: cache_key,
                        strengths,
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
            let l3_hp = backend_params(self, &crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &native_p,
            ));
            let live_l3 = run_with_renderer_retry(self, &l3_hp, |engine| {
                engine.render_preview_rgba(tw, th, &l3_hp)
            })?;
            let mut out = transfer_l3_after_l2_slices(
                &draft_base,
                tw,
                th,
                &draft_l2,
                [0, 0],
                live_l3,
                true,
            )?;
            out.gpu_ms = self.render_timings.backend_wall_ms;
            return Ok(out);
        }
        let (cache_origin, base_w, base_h) = {
            let cache = self.retouch.cache_mut(view).unwrap();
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
        let live_l3 = if has_l3 {
            apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            let l3_hp = backend_params(self, &crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &native_p,
            ));
            let f = run_with_renderer_retry(self, &l3_hp, |engine| match view {
                View::Full => engine.export_rgba(&l3_hp),
                View::Preview | View::Comparison => engine.render_preview_rgba(width, height, &l3_hp),
                View::Region {
                    x: ox,
                    y: oy,
                    width: w,
                    height: h,
                } => render_base_region(engine, ox, oy, w, h, &l3_hp),
            })?;
            self.cancel.check()?;
            Some(f)
        } else {
            None
        };
        // The display base is always sampled from source at the display size; only the correction field
        // (canonical minus L1, exactly zero outside every ROI) is projected when enlarging beyond canonical.
        let source_display = target_extent
            .filter(|_| matches!(view, View::Preview | View::Comparison))
            .filter(|&(w, h)| w > base_w || h > base_h);
        let display_params = if has_l3 { native_p } else { l1_p };
        let source_params = source_display.and_then(|_| canonical_region::display_source_params(display_params));
        let need_l3_ref_clone = source_display.is_some() && source_params.is_none() && live_l3.is_some();
        let l3_display_reference = need_l3_ref_clone.then(|| live_l3.as_ref().unwrap().rgba.clone());
        let out = pm_render_contract::span_timing::measure("retouch.composeL2L3", "backend.total", || {
            self.compose_l2_and_transfer_l3_for_cache(
                view,
                None,
                live_l3,
                &strengths,
                sub,
                keep_texture,
                interactive,
                !interactive,
                crop_rect,
                target_extent.filter(|_| matches!(view, View::Preview) && source_display.is_none()).map(|(w, h)| [w, h]),
            )
        })?;
        if let Some((w, h)) = source_display {
            pm_render_contract::RenderExtent::preview(w, h)?;
            let effective_source_params = source_params.unwrap_or(display_params);
            let hp = backend_params(self, &crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(), &effective_source_params,
            ));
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
                Some(pm_render_contract::span_timing::measure(
                    "retouch.displayReferenceRender",
                    "backend.total",
                    || run_with_renderer_retry(self, &hp, |engine| {
                        engine.render_preview_rgba(base_w, base_h, &hp)
                    }),
                )?.rgba)
            } else {
                None
            };
            let source = pm_render_contract::span_timing::measure(
                "retouch.displaySourceRender",
                "backend.total",
                || run_with_renderer_retry(self, &hp, |engine| {
                    engine.render_preview_rgba(w, h, &hp)
                }),
            )?;
            self.cancel.check()?;
            anyhow::ensure!((source.width, source.height) == (w, h), "source display render extent mismatch");
            let display_reference: &[u8] = if let Some(ref buf) = rendered_reference {
                buf.as_slice()
            } else if let Some(ref buf) = l3_display_reference {
                buf.as_slice()
            } else {
                &self.retouch.caches[view.slot()].as_ref().unwrap().base.rgba
            };
            let mut display = pm_render_contract::span_timing::measure(
                "retouch.displayResidual",
                "backend.total",
                || gpu_compose::project_display_residual(display_reference, &out, source),
            )?;
            display.gpu_ms = self.render_timings.backend_wall_ms;
            Ok(display)
        } else {
            Ok(out)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compose_l2_and_transfer_l3_for_cache(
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
        let can_gpu = !matches!(view, View::Full) && {
            let cache_opt = match contain_region_idx {
                Some(idx) => self.retouch.region_caches.get(idx),
                None => match view {
                    View::Region { .. } => self.retouch.region_caches.last(),
                    _ => self.retouch.caches[view.slot()].as_ref(),
                },
            };
            cache_opt.is_some_and(|c| {
                gpu_compose::can_use_gpu_composite(self.engine.as_deref(), c, strengths, keep_texture)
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
                let l2_offset = live_l3.as_ref().map_or([0, 0], |_| {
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
                    live_l3.as_ref(),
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
            self.cancel.check()?;
            out.gpu_ms = self.render_timings.backend_wall_ms;
            return Ok(out);
        }

        let compose_started = Instant::now();
        let (base_w, base_h, base_rgba, l2_rgba) = {
            let need_l1_clone = live_l3.is_some();
            let cancel = self.cancel.clone();
            let cache = match contain_region_idx {
                Some(idx) => &mut self.retouch.region_caches[idx],
                None => match view {
                    View::Region { .. } => self.retouch.region_caches.last_mut().unwrap(),
                    _ => self.retouch.caches[view.slot()].as_mut().unwrap(),
                },
            };
            gpu_compose::materialize_gpu512_stages(cache, strengths, None, &cancel)?;
            let l2 = ensure_composed_l2(
                cache,
                *strengths,
                sub,
                keep_texture,
                view,
                strict_upstream,
            )?;
            (
                cache.base.width,
                cache.base.height,
                if need_l1_clone {
                    cache.base.rgba.clone()
                } else {
                    Vec::new()
                },
                l2,
            )
        };
        let compose_ms = compose_started.elapsed().as_secs_f64() * 1000.0;
        self.render_timings.cpu_compose_ms += compose_ms;
        self.detailed_timings.l2_compose_ms += compose_ms;

        let out = if let Some(l3) = live_l3 {
            let l2_offset = [crop_rect_when_no_l3[0], crop_rect_when_no_l3[1]];
            let transfer_started = Instant::now();
            let mut out = transfer_l3_after_l2_slices(
                &base_rgba,
                base_w,
                base_h,
                &l2_rgba,
                l2_offset,
                l3,
                interactive,
            )?;
            let transfer_ms = transfer_started.elapsed().as_secs_f64() * 1000.0;
            self.render_timings.l3_transfer_ms += transfer_ms;
            self.detailed_timings.l3_transfer_ms += transfer_ms;
            out.gpu_ms = self.render_timings.backend_wall_ms;
            out
        } else {
            let gpu_ms = self.render_timings.backend_wall_ms;
            let [cx, cy, cw, ch] = crop_rect_when_no_l3;
            let rgba = if cx == 0 && cy == 0 && cw == base_w && ch == base_h {
                l2_rgba
            } else {
                crop_rgba_slice(&l2_rgba, base_w, crop_rect_when_no_l3)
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

    #[allow(clippy::too_many_arguments)]
    fn execute_retouch_stages(
        &mut self,
        view: View,
        interactive: bool,
        full_w: u32,
        full_h: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        geom_key: &str,
        params: &AdjustParams,
        canvas: (u32, u32),
        strengths: &[f32; COUNT],
        sub: SparseSubParams,
        wocan_keep: f32,
        any_features: bool,
        dir: Option<&Path>,
        stage_filter: Option<&[bool; COUNT]>,
        completeness: Option<sync_prebake::ClosureCompleteness>,
    ) -> Result<()> {
        debug_assert_eq!(wocan_keep.to_bits(), sub.wocan_keep.to_bits());
        let frame = stage_executor::FrameExchange::new(
            request_cache::PersistentStageCtx {
                params, strengths, canvas, full: (full_w, full_h), view,
                interactive, any_features, dir,
            },
            geom_key,
            pm_render_contract::ViewportRect::new(x, y, width, height),
            sub,
            stage_filter,
            completeness,
        );
        stage_executor::execute(self, &frame)
    }

    fn all_rois_meet_min_side(cache: Option<&Cache>, stage: usize, edge: usize) -> bool {
        let Some(cache) = cache else {
            return false;
        };
        let Some(feat) = cache.features.as_ref() else {
            return false;
        };
        let rois = feat.rois(stage);
        let min_req = ((edge as f32) * 0.70) as u32;
        !rois.is_empty()
            && rois.iter().all(|roi| {
                let [rl, rt, rr, rb] = roi.rect;
                (rr.saturating_sub(rl)).min(rb.saturating_sub(rt)) >= min_req
            })
    }

    fn has_all_raw_wrinkles_for_cache(
        raw_map: &HashMap<u64, Vec<f32>>,
        cache: Option<&Cache>,
        stage: usize,
        prefix: u64,
    ) -> bool {
        let Some(cache) = cache else {
            return false;
        };
        let Some(feat) = cache.features.as_ref() else {
            return false;
        };
        let rois = feat.rois(stage);
        if rois.is_empty() {
            return false;
        }
        let ox = cache.origin[0];
        let oy = cache.origin[1];
        let (w, h) = (cache.base.width, cache.base.height);
        rois.iter().enumerate().all(|(roi_idx, roi)| {
            let l = roi.rect[0].saturating_sub(ox);
            let t = roi.rect[1].saturating_sub(oy);
            let r = roi.rect[2].saturating_sub(ox).min(w);
            let b = roi.rect[3].saturating_sub(oy).min(h);
            if r <= l || b <= t {
                true
            } else {
                raw_map.contains_key(&features::wrinkle_roi_key(prefix, roi_idx))
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_cross_scale_delta_if_eligible(
        &mut self,
        view: View,
        canvas: (u32, u32),
        cross_geom_key: Option<&str>,
        strengths: &[f32; COUNT],
        wocan_keep: f32,
        stage: usize,
        deltas: &[features::CachedFeatureDelta512],
    ) {
        if matches!(view, View::Region { .. }) || canvas.0.max(canvas.1) < 1600 || deltas.is_empty()
        {
            return;
        }
        let Some(cgk) = cross_geom_key else {
            return;
        };
        let eligible = self.retouch.caches[view.slot()]
            .as_ref()
            .and_then(|c| c.features.as_ref())
            .is_some_and(|feat| {
                let rois = feat.rois(stage);
                deltas.iter().all(|e| {
                    rois.get(e.roi_idx).is_some_and(|roi| {
                        let [rl, rt, rr, rb] = roi.rect;
                        let min_req = ((e.edge as f32) * 0.70) as u32;
                        (rr.saturating_sub(rl)).min(rb.saturating_sub(rt)) >= min_req
                    })
                })
            });
        if eligible {
            self.retouch.insert_feature_delta(
                feature_delta_key(cgk, strengths, wocan_keep, stage, StageQuality::Exact),
                deltas.to_vec(),
            );
        }
    }
}

/// Shared `need_rect` + `future_halo` computation for tiled full-frame endpoints and `RequestCache`.
pub(super) fn compute_tiled_need_rect(
    view: View,
    exec_pos: usize,
    stage: usize,
    x: u32,
    y: u32,
    strengths: &[f32; COUNT],
    cache: &Cache,
    any_features: bool,
) -> (Option<[u32; 4]>, u32) {
    let remaining_tiled = EXEC_ORDER[exec_pos + 1..]
        .iter()
        .filter(|&&s| is_tiled_stage(s) && strengths[s] != 0.0)
        .count() as u32;
    let future_halo = HALO * remaining_tiled;
    let mut need_rect = match view {
        View::Region {
            x: ox,
            y: oy,
            width: w,
            height: h,
        } => {
            let (cw, ch) = (cache.base.width, cache.base.height);
            Some([
                (ox - x).saturating_sub(future_halo),
                (oy - y).saturating_sub(future_halo),
                ((ox - x) + w + future_halo).min(cw),
                ((oy - y) + h + future_halo).min(ch),
            ])
        }
        _ => None,
    };
    if matches!(view, View::Preview | View::Comparison) {
        let feature_rects = if any_features {
            cache
                .features
                .as_ref()
                .map(|f| f.rects_for_strengths(strengths))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mask_slot = match STAGE_SPECS[stage].exec {
            ExecKind::TiledFullFrame { mask_slot } => mask_slot.index(),
            _ => return (need_rect, future_halo),
        };
        if let Some(Pixels::Memory(mask)) = &cache.skin_masks[mask_slot] {
            let mut bounds = skin_support_bounds(mask, cache.base.width, cache.base.height);
            for rect in &feature_rects {
                bounds = Some(match bounds {
                    Some(b) => [
                        b[0].min(rect[0]),
                        b[1].min(rect[1]),
                        b[2].max(rect[2]),
                        b[3].max(rect[3]),
                    ],
                    None => *rect,
                });
            }
            need_rect = Some(
                bounds
                    .map(|b| {
                        [
                            b[0].saturating_sub(future_halo),
                            b[1].saturating_sub(future_halo),
                            (b[2] + future_halo).min(cache.base.width),
                            (b[3] + future_halo).min(cache.base.height),
                        ]
                    })
                    .unwrap_or([0; 4]),
            );
        }
    }
    (need_rect, future_halo)
}

/// Inclusive nonzero mask support, represented as an exclusive-right/bottom rectangle.
pub(super) fn skin_support_bounds(mask:&[f32],width:u32,height:u32)->Option<[u32;4]> {
    let mut bounds=[width,height,0,0];
    for (index,&value) in mask.iter().enumerate() {
        if value<=0. {continue;}
        let x=index as u32%width;let y=index as u32/width;
        bounds=[bounds[0].min(x),bounds[1].min(y),bounds[2].max(x+1),bounds[3].max(y+1)];
    }
    (bounds[2]>bounds[0] && bounds[3]>bounds[1]).then_some(bounds)
}

#[cfg(test)]
fn seed_test_endpoint_base(session: &mut Session, recipe: &Recipe, full: (u32, u32), dir: &Path) -> Result<Frame> {
    // Seed L1 in the enabled producer scope; synthetic endpoints below replace inference only.
    for (degree, spec) in degrees_with_dir(&recipe.params, None).iter().zip(&STAGE_SPECS) {
        if *degree == 0.0 { continue; }
        let path = pm_ai::model_paths::resolve_retouch_paths(dir, spec.preset.key()).model;
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, b"CPU fixture producer identity; never loaded")?;
    }
    session.render_retouch_target_body(recipe, &recipe.params, View::Preview, false, None,
        Some(dir.to_path_buf()), [0.0; COUNT], false, false, false, false, false, false,
        SparseSubParams::from_params(&recipe.params), 0.0, false,
        native_params(&recipe.params, Some(dir)), full.0, full.1, preview_extent(full.0, full.1))
}

#[cfg(test)]
mod support_tests {
    use super::*;
    use std::sync::Mutex;

    struct WorkDomainBackend {
        inner: Box<dyn RenderBackend>,
        full: (u32, u32),
        calls: Arc<Mutex<Vec<(u32, u32)>>>,
        source: Option<Vec<u8>>,
    }

    impl pm_engine::backend::RawDenoiseBackend for WorkDomainBackend {}
    impl RenderBackend for WorkDomainBackend {
        fn backend_identity(&self) -> &pm_render_contract::GpuIdentity { self.inner.backend_identity() }
        fn renderer_state(&self) -> Result<pm_render_contract::RendererState> { self.inner.renderer_state() }
        fn load_source(&self, image: &pm_engine::DecodedImage) -> Result<()> { self.inner.load_source(image) }
        fn source_size(&self) -> Option<(u32, u32)> { Some(self.full) }
        fn source_identity(&self) -> Option<(u64, u64)> { self.inner.source_identity() }
        fn output_size(&self, _: &AdjustParams) -> Result<(u32, u32)> { Ok(self.full) }
        fn set_curve_points(&self, channel: u8, points: &[(f32, f32)]) -> Result<()> {
            self.inner.set_curve_points(channel, points)
        }
        fn render_preview_rgba(&self, w: u32, h: u32, p: &AdjustParams) -> Result<Frame> {
            self.calls.lock().unwrap().push((w, h));
            if let Some(source) = &self.source {
                let mut frame = fit_frame_to(Frame {
                    width: self.full.0, height: self.full.1, rgba: source.clone(), gpu_ms: 0.0, mip: 0,
                }, w, h);
                for pixel in frame.rgba.chunks_exact_mut(4) {
                    for value in &mut pixel[..3] {
                        *value = (*value as f32 + p.exposure * 10.0).round().clamp(0.0, 255.0) as u8;
                    }
                }
                return Ok(frame);
            }
            self.inner.render_preview_rgba(w, h, p)
        }
        fn render_region_rgba(&self, _: u32, _: u32, w: u32, h: u32, p: &AdjustParams) -> Result<Frame> {
            self.render_preview_rgba(w, h, p)
        }
        fn export_rgba(&self, p: &AdjustParams) -> Result<Frame> {
            self.render_preview_rgba(self.full.0, self.full.1, p)
        }
    }

    fn work_domain_session(full: (u32, u32)) -> Result<(Session, Arc<Mutex<Vec<(u32, u32)>>>, tempfile::TempDir)> {
        let (mut session, _, _) = crate::backend_tests::session(0, false);
        session.config.backend = crate::config::Backend::Cpu;
        let calls = Arc::new(Mutex::new(Vec::new()));
        session.engine = Some(Box::new(WorkDomainBackend {
            inner: session.engine.take().unwrap(), full, calls: Arc::clone(&calls), source: None,
        }));
        let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/stable_work_domain");
        fs::create_dir_all(&qa)?;
        let source = tempfile::tempdir_in(qa)?;
        let path = source.path().join("source.fixture");
        fs::write(&path, b"CPU planner source identity; no model or GPU")?;
        session.doc.source_stamp = Some(source_stamp(&path)?);
        session.doc.path = Some(path);
        Ok((session, calls, source))
    }

    #[test]
    fn preview_work_domain_is_stable_across_fidelity_and_display_extent() -> Result<()> {
        let (mut session, calls, _source) = work_domain_session((2048, 3072))?;
        let recipe = Recipe::default();
        let canonical = (1365, 2048);
        let display = (1027, 1540);
        let settled = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, false, None,
        )?;
        assert_eq!((settled.width, settled.height), canonical);
        let key = session.retouch.caches[0].as_ref().unwrap().key.clone();
        let geom_key = session.retouch.caches[0].as_ref().unwrap().geom_key.clone();
        let draft = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, true, Some(display),
        )?;
        assert_eq!((draft.width, draft.height), display);
        assert_eq!(draft.rgba, fit_frame_to(settled, display.0, display.1).rgba);
        let cache = session.retouch.caches[0].as_ref().unwrap();
        eprintln!("L1 calls: {:?}; canonical geometry: {}", calls.lock().unwrap(), geom_key);
        assert_eq!(cache.key, key);
        assert_eq!(cache.geom_key, geom_key);
        assert_eq!((cache.base.width, cache.base.height), canonical);
        assert_eq!(*calls.lock().unwrap(), [canonical], "warm draft must reuse the same L1/model canvas");
        let settled_again = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, false, Some(display),
        )?;
        assert_eq!(settled_again.rgba, draft.rgba);
        assert_eq!(*calls.lock().unwrap(), [canonical]);
        Ok(())
    }

    #[test]
    fn returning_to_zero_geometry_discards_region_and_full_semantic_context() -> Result<()> {
        for view in [View::Region { x: 19, y: 23, width: 29, height: 37 }, View::Full] {
            for lens in [false, true] {
                let (mut session, _, _source) = work_domain_session((127, 191))?;
                let analysis = Arc::new(PhotoAnalysis {
                    context: pm_ai::AIContext::default(),
                    source_width: 127, source_height: 191, proxy_width: 1, proxy_height: 1,
                    person_count: 0, face_mask_rgba: None, local_tone_bank: Some(vec![0; 68]),
                    retouch_patches: vec![], slot_faces: [-1; 4],
                    person_previews: std::array::from_fn(|_| None),
                    face_flows: vec![], face_smooth_flows: vec![], body_slim_flows: vec![],
                    body_shaping_materials: vec![],
                });
                session.doc.analysis = Some(Arc::clone(&analysis));
                let mut previous = Recipe::default();
                if lens { previous.params.distortion = 50.0; }
                else { previous.params.long_legs = 50.0; }
                session.render_retouch_models_for_target(&previous, &previous.params, view, false, None)?;
                let mut context = features::Context::new(analysis, &previous.params, (127, 191))?;
                let old = session.retouch.cache_mut(view).unwrap();
                context.origin = old.origin;
                old.features = Some(context);
                let mask_len = (old.base.width * old.base.height) as usize;
                old.skin_masks = [
                    Some(Pixels::Memory(vec![0.25; mask_len].into())),
                    Some(Pixels::Memory(vec![0.75; mask_len].into())),
                ];
                let old_geometry = old.geom_key.clone();

                let zero = Recipe::default();
                session.render_retouch_models_for_target(&zero, &zero.params, view, false, None)?;
                let current = session.retouch.cache_mut(view).unwrap();
                assert_ne!(current.geom_key, old_geometry);
                assert!(current.features.is_none(), "old geometry context survived view slot {}, lens={lens}", view.slot());
                assert!(current.skin_masks.iter().all(Option::is_none), "old skin masks survived geometry reset");
            }
        }
        Ok(())
    }

    #[test]
    fn display_hint_does_not_change_full_comparison_or_region_work_domain() -> Result<()> {
        for view in [View::Full, View::Comparison, View::Region { x: 19, y: 23, width: 29, height: 37 }] {
            for interactive in [false, true] {
                let (mut session, _, _source) = work_domain_session((127, 191))?;
                let recipe = Recipe::default();
                let out = session.render_retouch_models_for_target(
                    &recipe, &recipe.params, view, interactive, Some((2, 3)),
                )?;
                let cache = session.retouch.cache_mut(view).unwrap();
                assert!(cache.geom_key.ends_with(":127x191"));
                if matches!(view, View::Region { .. }) {
                    assert_eq!((out.width, out.height), (29, 37));
                    assert_eq!(cache.origin, [16, 16]);
                    assert_eq!((cache.base.width, cache.base.height), (32, 44));
                } else {
                    assert_eq!((out.width, out.height), (127, 191));
                    assert_eq!(cache.origin, [0, 0]);
                    assert_eq!((cache.base.width, cache.base.height), (127, 191));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_output_fallback_resizes_crop_and_l3_without_resizing_cache() -> Result<()> {
        let (mut session, _, _) = crate::backend_tests::session(0, false);
        let duplicate = |frame: &Frame| Frame {
            width: frame.width, height: frame.height, rgba: frame.rgba.clone(),
            gpu_ms: frame.gpu_ms, mip: frame.mip,
        };
        let base = Frame { width: 5, height: 7, rgba: (0..140).map(|i| (i * 17) as u8).collect(), gpu_ms: 0.0, mip: 0 };
        session.retouch.caches[View::Preview.slot()] = Some(Cache {
            key: String::new(), geom_key: String::new(), mask_key: String::new(),
            non_face_l1_key: String::new(), origin: [0, 0], base: duplicate(&base),
            stages: std::array::from_fn(|_| None), features: None, skin_masks: [None, None],
            composed_l2: None, base_rgb_f32: None, roi_inputs: HashMap::new(), roi_masks: HashMap::new(),
        });
        let live = Frame { width: 3, height: 5, rgba: (0..60).map(|i| (i * 31) as u8).collect(), gpu_ms: 0.0, mip: 0 };
        for l3 in [None, Some(live)] {
            let native = session.compose_l2_and_transfer_l3_for_cache(
                View::Preview, None, l3.as_ref().map(duplicate), &[0.0; COUNT], SparseSubParams::default(),
                0.5, false, true, [1, 1, 3, 5], None,
            )?;
            let out = session.compose_l2_and_transfer_l3_for_cache(
                View::Preview, None, l3, &[0.0; COUNT], SparseSubParams::default(),
                0.5, false, true, [1, 1, 3, 5], Some([2, 3]),
            )?;
            assert_eq!((out.width, out.height), (2, 3));
            assert_eq!(out.rgba, fit_frame_to(native, 2, 3).rgba);
            let cache = session.retouch.caches[View::Preview.slot()].as_ref().unwrap();
            assert_eq!((cache.base.width, cache.base.height), (5, 7));
            assert_eq!(cache.base.rgba, base.rgba);
            assert_eq!(cache.composed_l2.as_ref().unwrap().3.len(), base.rgba.len());
        }
        Ok(())
    }

    #[test]
    fn dpr2_display_recovers_source_detail_without_changing_canonical_cache() -> Result<()> {
        let full = (3072, 48); // 1536 CSS pixels at DPR 2, beyond the 2048 model canvas.
        let canonical = preview_extent(full.0, full.1);
        let source: Vec<u8> = (0..full.0 * full.1).flat_map(|i| {
            let v = if i % 2 == 0 { 40 } else { 180 };
            [v, 210 - v, v, (i % 251) as u8]
        }).collect();
        for exposure in [0.0, 1.0] {
            for view in [View::Preview, View::Comparison] {
                let (mut session, calls, _source) = work_domain_session(full)?;
                session.engine = Some(Box::new(WorkDomainBackend {
                    inner: session.engine.take().unwrap(), full, calls: Arc::clone(&calls),
                    source: Some(source.clone()),
                }));
                // Only the outer fixture records calls.
                calls.lock().unwrap().clear();
                let mut recipe = Recipe::default();
                recipe.params.exposure = exposure;
                let old = session.render_retouch_models_for_target(
                    &recipe, &recipe.params, view, false, None,
                )?;
                let cache = session.retouch.caches[view.slot()].as_ref().unwrap();
                let key = cache.key.clone();
                let geom_key = cache.geom_key.clone();
                let base = cache.base.rgba.clone();
                let display = session.render_retouch_models_for_target(
                    &recipe, &recipe.params, view, false, Some(full),
                )?;
                let mut expected = source.clone();
                for pixel in expected.chunks_exact_mut(4) {
                    for value in &mut pixel[..3] { *value += (exposure * 10.0) as u8; }
                }
                assert_eq!(display.rgba, expected, "source high-frequency pixels and alpha must survive");
                assert_ne!(display.rgba, fit_frame_to(Frame {
                    width: old.width, height: old.height, rgba: old.rgba.clone(), gpu_ms: 0.0, mip: 0,
                }, full.0, full.1).rgba, "returning more pixels must not disguise canonical upscale");
                let cache = session.retouch.caches[view.slot()].as_ref().unwrap();
                assert_eq!((cache.base.width, cache.base.height), canonical);
                assert_eq!(cache.key, key);
                assert_eq!(cache.geom_key, geom_key);
                assert_eq!(cache.base.rgba, base);
                let again = session.render_retouch_models_for_target(
                    &recipe, &recipe.params, view, false, Some(canonical),
                )?;
                assert_eq!(again.rgba, old.rgba, "canonical old pixels must remain maxLSB 0");
                let recorded = calls.lock().unwrap();
                assert_eq!(recorded.iter().filter(|&&size| size == full).count(), 1);
                assert!(recorded.iter().all(|&size| size == full || size == canonical));
                drop(recorded);
                let mixed = (full.0, canonical.1 - 1);
                let display = session.render_retouch_models_for_target(
                    &recipe, &recipe.params, view, true, Some(mixed),
                )?;
                let mut expected = fit_frame_to(Frame {
                    width: full.0, height: full.1, rgba: source.clone(), gpu_ms: 0.0, mip: 0,
                }, mixed.0, mixed.1);
                for pixel in expected.rgba.chunks_exact_mut(4) {
                    for value in &mut pixel[..3] { *value += (exposure * 10.0) as u8; }
                }
                assert_eq!(display.rgba, expected.rgba, "a shrinking axis must not permit a low-resolution base on the enlarged axis");
            }
        }
        Ok(())
    }

    #[test]
    fn enlarged_display_reuses_exact_model_endpoint_and_projects_only_its_correction() -> Result<()> {
        let full = (3072, 48);
        let (mut session, calls, directory) = work_domain_session(full)?;
        let source: Vec<u8> = (0..full.0 * full.1).flat_map(|i| {
            let v = if i % 2 == 0 { 40 } else { 180 };
            [v, v, v, (i % 251) as u8]
        }).collect();
        session.engine = Some(Box::new(WorkDomainBackend {
            inner: session.engine.take().unwrap(), full, calls: Arc::clone(&calls), source: Some(source.clone()),
        }));
        session.config.retouch_models_dir = Some(directory.path().to_path_buf());
        let mut recipe = Recipe::default();
        recipe.params.retouch_textured = 100.0;
        seed_test_endpoint_base(&mut session, &recipe, full, directory.path())?;
        let strengths = degrees_with_dir(&recipe.params, session.config.retouch_models_dir.as_deref());
        let cache = session.retouch.caches[0].as_mut().unwrap();
        let (cw, ch) = (cache.base.width, cache.base.height);
        let endpoint: Vec<f32> = cache.base.rgba.chunks_exact(4).enumerate().flat_map(|(i, px)| {
            let delta = if (512..1024).contains(&(i as u32 % cw)) { 10.0 } else { 0.0 };
            [px[0], px[1], px[2]].map(|v| (v as f32 + delta) / 255.0)
        }).collect();
        let stage = Stage::new(
            feature_upstream_for_view_mode(&strengths, 0.0, StageId::Textured.index(), View::Preview, true),
            StageData::Full(Pixels::Memory(Arc::new(endpoint))),
        );
        let tag = stage.gpu_tag;
        cache.stages[StageId::Textured.index()] = Some(stage);
        cache.composed_l2 = None;
        let canonical = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, false, Some((cw, ch)),
        )?;
        for interactive in [false, true] {
            let display = session.render_retouch_models_for_target(
                &recipe, &recipe.params, View::Preview, interactive, Some(full),
            )?;
            for x in [0, 100, 900, 1200, 2000, 3071] {
                let i = x * 4;
                let delta = if (768..1536).contains(&x) { 10 } else { 0 };
                assert_eq!(&display.rgba[i..i + 3], &[source[i] + delta; 3]);
                assert_eq!(display.rgba[i + 3], source[i + 3]);
            }
            let cache = session.retouch.caches[0].as_ref().unwrap();
            assert_eq!((cache.base.width, cache.base.height), (cw, ch));
            assert_eq!(cache.stages[StageId::Textured.index()].as_ref().unwrap().gpu_tag, tag);
        }
        let after = session.render_retouch_models_for_target(
            &recipe, &recipe.params, View::Preview, false, Some((cw, ch)),
        )?;
        assert_eq!(canonical.rgba, after.rgba, "existing canonical endpoint pixels must stay maxLSB 0");
        assert_eq!(*calls.lock().unwrap(), [(cw, ch), full, full]);
        Ok(())
    }

    #[test]
    fn support_preserves_soft_edges_and_empty_masks() {
        assert_eq!(skin_support_bounds(&[0.;12],4,3),None);
        let mut mask=[0.;12];mask[5]=0.00001;mask[11]=1.;
        assert_eq!(skin_support_bounds(&mask,4,3),Some([1,1,4,3]));
    }
}

fn render_base_region(
    engine: &dyn RenderBackend,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    params: &AdjustParams,
) -> Result<Frame> {
    if width <= 1536 && height <= 1536 && pm_render_contract::RenderExtent::preview(width, height).is_ok() {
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
        ((ow as f64 * scale).floor() as u32)
            .clamp(1, pm_render_contract::MAX_PREVIEW_WIDTH),
        ((oh as f64 * scale).floor() as u32)
            .clamp(1, pm_render_contract::MAX_PREVIEW_HEIGHT),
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
