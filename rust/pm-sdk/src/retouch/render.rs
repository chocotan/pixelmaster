use super::*;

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
        self.render_retouch_models_for_target(recipe, params, view, interactive, None)
    }
    pub(crate) fn render_retouch_models_for_target(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        view: View,
        interactive: bool,
        target_extent: Option<(u32, u32)>,
    ) -> Result<Frame> {
        let started = Instant::now();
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
        let body_hl_active = strengths[StageId::BodyHlSmooth.index()] > 0.0;
        let body_skin_unify_active = strengths[StageId::BodySkinUnify.index()] > 0.0;
        let sub = SparseSubParams::from_params(params);
        let wocan_keep = sub.wocan_keep;
        let makeup_protect = params.makeup_protect > 0.5;
        if any_enabled && dir.is_none() {
            bail!("AI 精修模型未配置：请设置 retouchModelsDir 或 PM_RETOUCH_MODELS，指向 ml/exports");
        }
        let (full_w, full_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(params)?;
        let canvas = match view {
            View::Preview | View::Comparison => preview_extent(full_w, full_h),
            _ => (full_w, full_h),
        };
        let slot = view.slot();
        let revision = self.retouch_revision.load(Ordering::Acquire);
        let l1_p = l1_params(params);
        let mp_flag = u8::from(makeup_protect);
        let l1_key_str = l1_cache_key(&l1_p, recipe.dcp_profile_path.as_deref())?;
        let non_face_l1_key = format!(
            "{revision}:{mp_flag}:{}",
            l1_cache_key(&non_face_l1_params(params), recipe.dcp_profile_path.as_deref())?
        );
        let (x, y, width, height) = match view {
            View::Full => (0, 0, full_w, full_h),
            View::Preview | View::Comparison => {
                let (w, h) = preview_extent(full_w, full_h);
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
        let key = format!("{revision}:{mp_flag}:{x}:{y}:{width}:{height}:{l1_key_str}");
        let geom_key = format!(
            "{mp_flag}:{}",
            geometry_cache_key(&l1_p, revision, recipe.dcp_profile_path.as_deref())?
        );
        let mask_key = format!(
            "{revision}:{mp_flag}:{}:{}:{}:{}:{}:{}:{:?}",
            params.active_face.to_bits(),
            if features::shape_warp_active(params) {
                geom_key.as_str()
            } else {
                "0"
            },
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
            body_hl_active,
            body_skin_unify_active,
        )?;
        let stages_ready = |c: &Cache| {
            strengths.iter().enumerate().all(|(i, &d)| {
                if d == 0.0 {
                    return true;
                }
                if interactive && c.stages[i].is_some() {
                    return true;
                }
                let expected = feature_upstream_for_view(&strengths, wocan_keep, i, view);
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
        // Fast interactive L1-geometry drag path: while dragging faceSlim/hegu/eyeSize/bodySlim/crop
        // on Preview or zoomed Region with AI retouch active, render the live GPU-warped frame
        // immediately (~15-35ms) instead of blocking the UI by re-running 15+ ONNX models on every
        // drag tick. Only trigger when L1 geometry actually changed from the cached preview/region
        // so panning/zooming into a new Region tile with the same L1 geometry still renders exact AI.
        let l1_geom_changed = match view {
            View::Region { .. } => {
                // Only treat a zoomed tile as an interactive geometry drag when NO cached region
                // tile already matches `geom_key`, AND there is a prior region cache with a
                // different geometry. Never let a stale `caches[0]` preview entry cause half of
                // the visible tiles to drop AI retouch while panning/pumping settled tiles!
                !self.retouch.region_caches.is_empty()
                    && !self
                        .retouch
                        .region_caches
                        .iter()
                        .any(|c| c.geom_key == geom_key)
            }
            View::Preview | View::Comparison => self.retouch.caches[slot]
                .as_ref()
                .is_some_and(|c| c.key != key),
            View::Full => false,
        };
        if interactive && exact_pos.is_none() && l1_geom_changed {
            let mut l3_p = *params;
            if hyq_active {
                l3_p.dark_circle = 0.0;
            }
            if qyg_active {
                l3_p.deoil = 0.0;
            }
            if eye_whiten_active {
                l3_p.eye_red = 0.0;
            }
            if body_hl_active {
                l3_p.retouch_body_hlsmooth = 0.0;
            }
            if body_skin_unify_active {
                l3_p.body_skin_uniform = 0.0;
            }
            if has_l3 {
                apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            }
            let l3_hp = crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &l3_p,
            );
            let mut live = run_with_renderer_retry(self, &l3_hp, |engine| match view {
                View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } => render_base_region(engine, ox, oy, rw, rh, &l3_hp),
                _ => engine.render_rgba(width, height, &l3_hp),
            })?;
            live.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            return Ok(live);
        }
        // For zoomed Region tiles with feature stages (3..41), prewarm the shared 512x512
        // feature deltas via View::Preview once so region tiles stay tiny and seamless without
        // running multi-megapixel tiled U-Nets across the entire head/body bbox.
        if matches!(view, View::Region { .. }) && any_features {
            let missing_feature_delta = (0..COUNT).any(|i| {
                !is_tiled_stage(i)
                    && strengths[i] != 0.0
                    && !self
                        .retouch
                        .feature_delta_cache
                        .contains_key(&feature_delta_key(&geom_key, &strengths, wocan_keep, i))
            });
            if missing_feature_delta {
                let _ = self.render_retouch_models_with_mode(recipe, params, View::Preview, false)?;
            }
        }
        if let Some(pos) = exact_pos {
            if matches!(view, View::Region { .. }) && pos + 1 < self.retouch.region_caches.len() {
                let item = self.retouch.region_caches.remove(pos);
                self.retouch.region_caches.push(item);
            }
        } else {
            // For zoomed region sub-rects covered by an existing neutral L1+L2 tile,
            // reuse the containing tile's cached ONNX/L2 output directly (L1/L2 are L3-invariant).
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
                        && stages_ready(c)
                }),
                _ => None,
            };
            if let Some(idx) = contain_idx {
                let (cx, cy, l2_rgba, base_l1_w, base_l1_h, base_l1_rgba) = {
                    let cache = &mut self.retouch.region_caches[idx];
                    let keep_texture = (params.keep_texture / 100.0).clamp(0.0, 1.0);
                    let l2 = ensure_composed_l2(
                        cache,
                        strengths,
                        sub,
                        keep_texture,
                        view,
                        !interactive,
                    )?;
                    (
                        cache.origin[0],
                        cache.origin[1],
                        l2,
                        cache.base.width,
                        cache.base.height,
                        cache.base.rgba.clone(),
                    )
                };
                let View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } = view
                else {
                    unreachable!()
                };
                let mut l3_p = *params;
                if hyq_active {
                    l3_p.dark_circle = 0.0;
                }
                if qyg_active {
                    l3_p.deoil = 0.0;
                }
                if eye_whiten_active {
                    l3_p.eye_red = 0.0;
                }
                if body_hl_active {
                    l3_p.retouch_body_hlsmooth = 0.0;
                }
                if body_skin_unify_active {
                    l3_p.body_skin_uniform = 0.0;
                }
                let mut out = if has_l3 {
                    let live_l3 = run_with_renderer_retry(self, &l3_p, |engine| {
                        render_base_region(engine, ox, oy, rw, rh, &l3_p)
                    })?;
                    self.cancel.check()?;
                    let base_frame = Frame {
                        width: base_l1_w,
                        height: base_l1_h,
                        rgba: base_l1_rgba,
                        gpu_ms: 0.0,
                        mip: 0,
                    };
                    transfer_l3_after_l2(&base_frame, &l2_rgba, [ox - cx, oy - cy], live_l3)?
                } else {
                    Frame {
                        width: rw,
                        height: rh,
                        rgba: crop_rgba_slice(&l2_rgba, base_l1_w, [ox - cx, oy - cy, rw, rh]),
                        gpu_ms: 0.0,
                        mip: 0,
                    }
                };
                out.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
                return Ok(out);
            }
            // Carry over crop/mask-invariant semantic caches (features, skin_masks, roi_masks)
            // across face/body warp slider adjustments so geometry settles skip CPU mask rebuild.
            // When only face-local warp sliders changed (non_face_l1_key matches), also carry over
            // body/hand/hair/clothes feature stages without re-running those ONNX models.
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
            let l1_hp = crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &l1_p,
            );
            let base = run_with_renderer_retry(self, &l1_hp, |engine| match view {
                View::Full => engine.export_rgba(&l1_hp),
                View::Preview | View::Comparison => engine.render_rgba(width, height, &l1_hp),
                View::Region { .. } => render_base_region(engine, x, y, width, height, &l1_hp),
            })?;
            self.cancel.check()?;
            let mut carried_stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
            let (carried_features, carried_skin_masks, carried_roi_masks) = match carried {
                Some(mut old) => {
                    if old.non_face_l1_key == non_face_l1_key {
                        for i in 0..COUNT {
                            if is_non_face_feature_stage(i) && old.stages[i].is_some() {
                                carried_stages[i] = old.stages[i].take();
                                if matches!(view, View::Preview | View::Comparison) {
                                    let old_dk = feature_delta_key(&old.geom_key, &strengths, wocan_keep, i);
                                    if let Some(d) = self.retouch.feature_delta_cache.get(&old_dk).cloned() {
                                        self.retouch.insert_feature_delta(
                                            feature_delta_key(&geom_key, &strengths, wocan_keep, i),
                                            d,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    (old.features, old.skin_masks, old.roi_masks)
                }
                None => (None, [None, None], HashMap::new()),
            };
            let entry = Cache {
                key,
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
            match view {
                View::Region { .. } => {
                    if self.retouch.region_caches.len() >= REGION_CACHE_LIMIT {
                        self.retouch.region_caches.remove(0);
                    }
                    self.retouch.region_caches.push(entry);
                }
                _ => {
                    self.retouch.caches[slot] = Some(entry);
                }
            }
        }
        // Lazily initialize semantic feature context ONLY when this cache lacks one.
        if self.retouch.cache_mut(view).unwrap().features.is_none() {
            let feature_context = if any_features {
                Some(features::Context::new(
                    self.doc.analysis.clone().context("局部精修模型需要人像蒙版分析")?,
                    params,
                    canvas,
                )?)
            } else if any_enabled {
                self.doc.analysis
                    .clone()
                    .and_then(|analysis| features::Context::new(analysis, params, canvas).ok())
            } else {
                None
            };
            if let Some(mut context) = feature_context {
                let cache = self.retouch.cache_mut(view).unwrap();
                context.origin = [x, y];
                cache.features = Some(context);
            }
        }
        {
            let cache = self.retouch.cache_mut(view).unwrap();
            let need_all = strengths[StageId::Blemish.index()] != 0.0
                && cache.skin_masks[SkinMaskSlot::AllSkin.index()].is_none();
            let need_face = (strengths[StageId::Textured.index()] != 0.0
                || strengths[StageId::NeutralGray.index()] != 0.0)
                && cache.skin_masks[SkinMaskSlot::FaceSkin.index()].is_none();
            if (need_all || need_face) && cache.features.is_some() {
                let [all_m, face_m] = cache.features.as_ref().unwrap().build_skin_masks(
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
        // Unified lazily-materialized running composite over `EXEC_ORDER` (Option A):
        // handles BOTH TiledFullFrame and RoiPatch stages in arbitrary anatomical order so
        // wrinkles & deoil seamlessly cascade into Textured/NeutralGray smoothing and beyond.
        let mut running_rgb: Option<Vec<f32>> = None;
        let mut running_applied_until: usize = 0;
        for (exec_pos, &i) in EXEC_ORDER.iter().enumerate() {
            let degree = strengths[i];
            let expected_up = feature_upstream_for_view(&strengths, wocan_keep, i, view);
            if degree == 0.0
                || stage_matches(&self.retouch.cache_mut(view).unwrap().stages[i], &expected_up)
                || (interactive && self.retouch.cache_mut(view).unwrap().stages[i].is_some())
            {
                continue;
            }
            let is_tiled = is_tiled_stage(i);
            if !is_tiled && matches!(view, View::Region { .. }) {
                let dkey = feature_delta_key(&geom_key, &strengths, wocan_keep, i);
                if let Some(cached_deltas) = self.retouch.feature_delta_cache.get(&dkey).cloned() {
                    let cache = self.retouch.region_caches.last_mut().unwrap();
                    cache.stages[i] = None;
                    cache.composed_l2 = None;
                    let patches = features::sparse_deltas_from_cached(
                        cache,
                        i,
                        &cached_deltas,
                        &self.cancel,
                    )?;
                    self.cancel.check()?;
                    cache.stages[i] = Some(Stage {
                        upstream: expected_up.to_vec(),
                        data: StageData::Sparse(patches),
                    });
                    continue;
                }
            }
            self.configure_ai_runtime()?;
            let preset = STAGE_SPECS[i].preset;
            if self.retouch.models[i].is_none() {
                let paths = pm_ai::model_paths::resolve_retouch_paths(
                    dir.as_ref().unwrap(),
                    preset.key(),
                );
                self.retouch.models[i] = Some(
                    RetouchEndpointModel::new_accelerated(preset, paths)
                        .with_context(|| format!("load retouch model {}", preset.key()))?,
                );
            }
            self.tools.ai_remove.unload_heavy_models();
            self.retouch.touch_model(i);
            self.notify("render", preset.key(), 0.2 + (exec_pos as f32 / COUNT as f32) * 0.7);
            let model = self.retouch.models[i].as_mut().unwrap();
            let cache = match view {
                View::Region { .. } => self.retouch.region_caches.last_mut().unwrap(),
                _ => self.retouch.caches[slot].as_mut().unwrap(),
            };
            cache.stages[i] = None;
            cache.composed_l2 = None;

            let has_mem_base = ensure_base_rgb_f32(cache);
            let need_running = has_mem_base && (is_tiled || has_active_earlier_dep(i, &strengths));
            let stage_running_rgb: Option<&[f32]> = if need_running {
                if running_rgb.is_none() {
                    running_rgb = Some(cache.base_rgb_f32.as_ref().unwrap().clone());
                    running_applied_until = 0;
                }
                if let Some(buf) = running_rgb.as_mut() {
                    let cw = cache.base.width as usize;
                    for &prev in &EXEC_ORDER[running_applied_until..exec_pos] {
                        if strengths[prev] != 0.0 {
                            apply_single_stage_mem(
                                buf,
                                cw,
                                prev,
                                &mut cache.stages[prev],
                                &mut cache.skin_masks,
                                &strengths,
                                sub,
                                view,
                                !interactive,
                            )?;
                        }
                    }
                    running_applied_until = exec_pos;
                }
                running_rgb.as_deref()
            } else {
                None
            };

            let mut exported_feature_deltas = None;
            let data = if !is_tiled {
                let (patches, cached_512) = features::sparse_deltas(
                    model,
                    cache,
                    i,
                    &strengths,
                    sub,
                    stage_running_rgb,
                    &self.cancel,
                )?;
                if matches!(view, View::Preview | View::Comparison) {
                    exported_feature_deltas = Some(cached_512);
                }
                StageData::Sparse(patches)
            } else {
                let remaining_tiled = EXEC_ORDER[exec_pos + 1..]
                    .iter()
                    .filter(|&&s| is_tiled_stage(s) && strengths[s] != 0.0)
                    .count() as u32;
                let future_halo = HALO * remaining_tiled;
                StageData::Full(match view {
                    View::Preview | View::Comparison => {
                        let source = if let Some(buf) = stage_running_rgb {
                            SourceRgb::new(
                                cache.base.width as usize,
                                cache.base.height as usize,
                                buf.to_vec(),
                            )?
                        } else {
                            stage_input_ordered(
                                &cache.base,
                                &mut cache.stages,
                                &mut cache.skin_masks,
                                &strengths,
                                sub,
                                i,
                                [0, 0, cache.base.width, cache.base.height],
                            )?
                        };
                        Pixels::Memory(model.prepare(&source)?.endpoint().pixels().to_vec())
                    }
                    _ => {
                        let need_rect = match view {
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
                        let feature_rects = if any_features && matches!(view, View::Full) {
                            cache
                                .features
                                .as_ref()
                                .map(|f| f.rects_for_strengths(&strengths))
                                .unwrap_or_default()
                        } else {
                            Vec::new()
                        };
                        tiled_endpoint(
                            model,
                            cache,
                            i,
                            &strengths,
                            sub,
                            stage_running_rgb,
                            need_rect,
                            future_halo,
                            &feature_rects,
                            &self.cancel,
                        )?
                    }
                })
            };
            self.cancel.check()?;
            if let Some(cached_512) = exported_feature_deltas {
                self.retouch.insert_feature_delta(
                    feature_delta_key(&geom_key, &strengths, wocan_keep, i),
                    cached_512,
                );
            }
            let cache = self.retouch.cache_mut(view).unwrap();
            cache.stages[i] = Some(Stage {
                upstream: expected_up.to_vec(),
                data,
            });
        }
        let keep_texture = (params.keep_texture / 100.0).clamp(0.0, 1.0);
        let sub_key = sub.cache_key();
        let keep_tex_q = (keep_texture.clamp(0.0, 1.0) * 1000.0).round() as u32;
        // Fast interactive L3 color-drag path when AI retouch is active:
        // Instead of rendering Halide L3 at 2048px (~47ms) + 3x 11MB clones + 16-tap exp()
        // + downscaling 2048->1024 on CPU, cache a downscaled (base_l1, l2) pair at the
        // requested draft target size (e.g. 1024px) and run Halide L3 + linear transfer
        // directly at draft resolution (~5-8ms total!).
        let draft_l3_target = if interactive && has_l3 && matches!(view, View::Preview) {
            target_extent.filter(|&(tw, th)| tw > 0 && th > 0 && (tw < width || th < height))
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
                    (std::sync::Arc::clone(&d.base_rgba), std::sync::Arc::clone(&d.l2_rgba))
                } else {
                    let (bw, bh, base_full, l2_full) = {
                        let cache = self.retouch.cache_mut(view).unwrap();
                        let l2 = ensure_composed_l2(
                            cache,
                            strengths,
                            sub,
                            keep_texture,
                            view,
                            false,
                        )?;
                        (cache.base.width, cache.base.height, cache.base.rgba.clone(), l2)
                    };
                    let b_small = fit_frame_to(
                        Frame { width: bw, height: bh, rgba: base_full, gpu_ms: 0.0, mip: 0 },
                        tw,
                        th,
                    );
                    let l2_small = fit_frame_to(
                        Frame { width: bw, height: bh, rgba: l2_full, gpu_ms: 0.0, mip: 0 },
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
            let mut l3_p = *params;
            if hyq_active { l3_p.dark_circle = 0.0; }
            if qyg_active { l3_p.deoil = 0.0; }
            if eye_whiten_active { l3_p.eye_red = 0.0; }
            if body_hl_active { l3_p.retouch_body_hlsmooth = 0.0; }
            if body_skin_unify_active { l3_p.body_skin_uniform = 0.0; }
            apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            let l3_hp = crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &l3_p,
            );
            let live_l3 = run_with_renderer_retry(self, &l3_hp, |engine| {
                engine.render_rgba(tw, th, &l3_hp)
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
            out.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            return Ok(out);
        }
        let (cache_origin, base_w, base_h, base_rgba, l2_rgba) = {
            let cache = self.retouch.cache_mut(view).unwrap();
            let l2 = ensure_composed_l2(
                cache,
                strengths,
                sub,
                keep_texture,
                view,
                !interactive,
            )?;
            (
                cache.origin,
                cache.base.width,
                cache.base.height,
                if has_l3 {
                    cache.base.rgba.clone()
                } else {
                    Vec::new()
                },
                l2,
            )
        };
        if has_l3 {
            let mut l3_p = *params;
            if hyq_active {
                l3_p.dark_circle = 0.0;
            }
            if qyg_active {
                l3_p.deoil = 0.0;
            }
            if eye_whiten_active {
                l3_p.eye_red = 0.0;
            }
            if body_hl_active {
                l3_p.retouch_body_hlsmooth = 0.0;
            }
            if body_skin_unify_active {
                l3_p.body_skin_uniform = 0.0;
            }
            apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            let l3_hp = crate::masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &l3_p,
            );
            let live_l3 = run_with_renderer_retry(self, &l3_hp, |engine| match view {
                View::Full => engine.export_rgba(&l3_hp),
                View::Preview | View::Comparison => engine.render_rgba(width, height, &l3_hp),
                View::Region {
                    x: ox,
                    y: oy,
                    width: w,
                    height: h,
                } => render_base_region(engine, ox, oy, w, h, &l3_hp),
            })?;
            self.cancel.check()?;
            let l2_offset = match view {
                View::Region { x: ox, y: oy, .. } => [ox - cache_origin[0], oy - cache_origin[1]],
                _ => [0, 0],
            };
            let mut out = transfer_l3_after_l2_slices(
                &base_rgba,
                base_w,
                base_h,
                &l2_rgba,
                l2_offset,
                live_l3,
                interactive,
            )?;
            out.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(out)
        } else {
            let gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(match view {
                View::Region {
                    x: ox,
                    y: oy,
                    width: w,
                    height: h,
                } => Frame {
                    width: w,
                    height: h,
                    rgba: crop_rgba_slice(&l2_rgba, base_w, [ox - cache_origin[0], oy - cache_origin[1], w, h]),
                    gpu_ms,
                    mip: 0,
                },
                _ => Frame {
                    width: base_w,
                    height: base_h,
                    rgba: l2_rgba,
                    gpu_ms,
                    mip: 0,
                },
            })
        }
    }
}

fn render_base_region(
    engine: &ProductHalideEngine,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    params: &AdjustParams,
) -> Result<Frame> {
    if pm_render_contract::RenderExtent::preview(width, height).is_ok() {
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
