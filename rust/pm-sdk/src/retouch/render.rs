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
        let started = Instant::now();
        self.cancel.check()?;
        let path = self.doc.path.as_ref().context("no photo loaded")?;
        if Some(source_stamp(path)?) != self.doc.source_stamp {
            bail!("source changed since open; reopen before retouch");
        }
        let dir = self.config.retouch_models_dir.clone();
        let strengths = degrees_with_dir(params, dir.as_deref());
        let any_enabled = strengths.iter().any(|&d| d != 0.0);
        let any_features = strengths[3..].iter().any(|&d| d != 0.0);
        let hyq_active = strengths[13] > 0.0;
        let qyg_active = strengths[38] > 0.0;
        let wocan_keep = (params.retouch_wocan_keep / 100.0).clamp(0.0, 1.0);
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
                let tiled = &strengths[..3];
                let layers = tiled.iter().filter(|&&d| d != 0.0).count() as u32;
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
            u8::from(features::shape_warp_active(params)),
            x,
            y,
            width,
            height,
            params.crop
        );
        let has_l3 = recipe_has_l3_grading(recipe, params, hyq_active, qyg_active)?;
        let feature_up_ref = feature_upstream_for_view(&strengths, 3, view);
        let stages_ready = |c: &Cache| {
            strengths.iter().enumerate().all(|(i, &d)| {
                if d == 0.0 {
                    return true;
                }
                if interactive && c.stages[i].is_some() {
                    return true;
                }
                let expected = feature_upstream_for_view(&strengths, i, view);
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
                self.retouch.caches[0]
                    .as_ref()
                    .is_some_and(|c| c.geom_key != geom_key)
                    || self
                        .retouch
                        .region_caches
                        .last()
                        .is_some_and(|c| c.geom_key != geom_key)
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
            if has_l3 {
                apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            }
            let mut live = run_with_renderer_retry(self, &l3_p, |engine| match view {
                View::Region {
                    x: ox,
                    y: oy,
                    width: rw,
                    height: rh,
                } => render_base_region(engine, ox, oy, rw, rh, &l3_p),
                _ => engine.render_rgba(width, height, &l3_p),
            })?;
            live.gpu_ms = started.elapsed().as_secs_f64() * 1000.0;
            return Ok(live);
        }
        // For zoomed Region tiles with feature stages (3..41), prewarm the shared 512x512
        // feature deltas via View::Preview once so region tiles stay tiny and seamless without
        // running multi-megapixel tiled U-Nets across the entire head/body bbox.
        if matches!(view, View::Region { .. }) && any_features {
            let missing_feature_delta = (3..COUNT).any(|i| {
                strengths[i] != 0.0
                    && !self
                        .retouch
                        .feature_delta_cache
                        .contains_key(&feature_delta_key(&geom_key, &strengths, i))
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
                    let l2 = ensure_composed_l2(cache, strengths, wocan_keep, &feature_up_ref, !interactive)?;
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
            let base = run_with_renderer_retry(self, &l1_p, |engine| match view {
                View::Full => engine.export_rgba(&l1_p),
                View::Preview | View::Comparison => engine.render_rgba(width, height, &l1_p),
                View::Region { .. } => render_base_region(engine, x, y, width, height, &l1_p),
            })?;
            self.cancel.check()?;
            let mut carried_stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
            let (carried_features, carried_skin_masks, carried_roi_masks) = match carried {
                Some(mut old) => {
                    if old.non_face_l1_key == non_face_l1_key {
                        for i in 3..COUNT {
                            if is_non_face_feature_stage(i) && old.stages[i].is_some() {
                                carried_stages[i] = old.stages[i].take();
                                if matches!(view, View::Preview | View::Comparison) {
                                    let old_dk = feature_delta_key(&old.geom_key, &strengths, i);
                                    if let Some(d) = self.retouch.feature_delta_cache.get(&old_dk).cloned() {
                                        self.retouch.insert_feature_delta(
                                            feature_delta_key(&geom_key, &strengths, i),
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
                skin_base_rgb: None,
                roi_inputs_upstream: Vec::new(),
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
            let need_all = (strengths[0] != 0.0 || strengths[1] != 0.0) && cache.skin_masks[0].is_none();
            let need_face = strengths[2] != 0.0 && cache.skin_masks[1].is_none();
            if (need_all || need_face) && cache.features.is_some() {
                let [all_m, face_m] = cache.features.as_ref().unwrap().build_skin_masks(
                    cache.base.width,
                    cache.base.height,
                    params.active_face,
                    need_all,
                    need_face,
                )?;
                if need_all {
                    cache.skin_masks[0] = all_m;
                }
                if need_face {
                    cache.skin_masks[1] = face_m;
                }
            }
        }
        for (i, degree) in strengths.into_iter().enumerate() {
            let expected_up = feature_upstream_for_view(&strengths, i, view);
            if degree == 0.0
                || stage_matches(&self.retouch.cache_mut(view).unwrap().stages[i], &expected_up)
                || (interactive && self.retouch.cache_mut(view).unwrap().stages[i].is_some())
            {
                continue;
            }
            if i >= 3 && matches!(view, View::Region { .. }) {
                let dkey = feature_delta_key(&geom_key, &strengths, i);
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
            if self.retouch.models[i].is_none() {
                let paths = pm_ai::model_paths::resolve_retouch_paths(
                    dir.as_ref().unwrap(),
                    PRESETS[i].key(),
                );
                self.retouch.models[i] = Some(
                    RetouchEndpointModel::new_accelerated(PRESETS[i], paths)
                    .with_context(|| format!("load retouch model {}", PRESETS[i].key()))?,
                );
            }
            self.tools.ai_remove.unload_heavy_models();
            self.retouch.touch_model(i);
            self.notify("render", PRESETS[i].key(), 0.2 + (i as f32 / COUNT as f32) * 0.7);
            let model = self.retouch.models[i].as_mut().unwrap();
            let cache = match view {
                View::Region { .. } => self.retouch.region_caches.last_mut().unwrap(),
                _ => self.retouch.caches[slot].as_mut().unwrap(),
            };
            cache.stages[i] = None;
            cache.composed_l2 = None;
            if i < 3 {
                cache.skin_base_rgb = None;
            }
            let mut exported_feature_deltas = None;
            let data = if i >= 3 {
                // Materialize shared `base + stages[0..3]` RGB once before running any feature models!
                ensure_skin_base_rgb(cache, &strengths[..3], !interactive)?;
                if cache.roi_inputs_upstream.as_slice() != &strengths[..3] {
                    cache.roi_inputs.clear();
                    cache.roi_inputs_upstream = strengths[..3].to_vec();
                }
                let (patches, cached_512) =
                    features::sparse_deltas(model, cache, i, &strengths, &self.cancel)?;
                if matches!(view, View::Preview | View::Comparison) {
                    exported_feature_deltas = Some(cached_512);
                }
                StageData::Sparse(patches)
            } else {
                StageData::Full(match view {
                        View::Preview | View::Comparison => {
                            let source = stage_input(
                                &cache.base,
                                &mut cache.stages[..i],
                                &mut cache.skin_masks,
                                &strengths[..i],
                                [0, 0, cache.base.width, cache.base.height],
                            )?;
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
                                    // Reserve HALO only for active downstream whole-image stages.
                                    let remaining = strengths[i + 1..3]
                                        .iter()
                                        .filter(|&&d| d != 0.0)
                                        .count() as u32;
                                    let future_halo = HALO * remaining;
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
                            let future_halo = if i < 2 {
                                let remaining = strengths[i + 1..3]
                                    .iter()
                                    .filter(|&&d| d != 0.0)
                                    .count() as u32;
                                HALO * remaining
                            } else {
                                0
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
                    feature_delta_key(&geom_key, &strengths, i),
                    cached_512,
                );
            }
            let cache = self.retouch.cache_mut(view).unwrap();
            cache.stages[i] = Some(Stage {
                upstream: expected_up.to_vec(),
                data,
            });
        }
        let (cache_origin, base_w, base_h, base_rgba, l2_rgba) = {
            let cache = self.retouch.cache_mut(view).unwrap();
            let l2 = ensure_composed_l2(cache, strengths, wocan_keep, &feature_up_ref, !interactive)?;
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
            apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
            let live_l3 = run_with_renderer_retry(self, &l3_p, |engine| match view {
                View::Full => engine.export_rgba(&l3_p),
                View::Preview | View::Comparison => engine.render_rgba(width, height, &l3_p),
                View::Region {
                    x: ox,
                    y: oy,
                    width: w,
                    height: h,
                } => render_base_region(engine, ox, oy, w, h, &l3_p),
            })?;
            self.cancel.check()?;
            let l2_offset = match view {
                View::Region { x: ox, y: oy, .. } => [ox - cache_origin[0], oy - cache_origin[1]],
                _ => [0, 0],
            };
            let base_frame = Frame {
                width: base_w,
                height: base_h,
                rgba: base_rgba,
                gpu_ms: 0.0,
                mip: 0,
            };
            let mut out = transfer_l3_after_l2(&base_frame, &l2_rgba, l2_offset, live_l3)?;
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
pub(crate) fn fit_frame(frame: Frame, options: PreviewOptions) -> Frame {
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
    if full_preview(frame.width, frame.height, options) {
        return frame;
    }
    let mut scale = (cap_w as f64 / frame.width as f64)
        .min(cap_h as f64 / frame.height as f64)
        .min(1.0);
    let pixels = frame.width as f64 * frame.height as f64 * scale * scale;
    if pixels > pm_render_contract::MAX_PREVIEW_PIXELS as f64 {
        scale *= (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / pixels).sqrt() * 0.999;
    }
    let (w, h) = (
        ((frame.width as f64 * scale).floor() as u32).max(1),
        ((frame.height as f64 * scale).floor() as u32).max(1),
    );
    if (w, h) == (frame.width, frame.height) {
        return frame;
    }
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    let dw = w as usize;
    let dh = h as usize;
    let mut out = vec![0u8; dw * dh * 4];
    let mut x0s = Vec::with_capacity(dw);
    let mut x1s = Vec::with_capacity(dw);
    let mut xws = Vec::with_capacity(dw);
    let max_x = sw.saturating_sub(1);
    for dx in 0..dw {
        let fx = ((dx as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, max_x as f64);
        let ix = fx.floor() as usize;
        x0s.push(ix * 4);
        x1s.push((ix + 1).min(max_x) * 4);
        xws.push(((fx - ix as f64) * 256.0).round() as u32);
    }
    let max_y = sh.saturating_sub(1);
    let src = &frame.rgba;
    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, max_y as f64);
        let iy = fy.floor() as usize;
        let wy = ((fy - iy as f64) * 256.0).round() as u32;
        let iwy = 256 - wy;
        let row0 = iy * sw * 4;
        let row1 = (iy + 1).min(max_y) * sw * 4;
        let dst_row = dy * dw * 4;
        for dx in 0..dw {
            let wx = xws[dx];
            let iwx = 256 - wx;
            let p00 = row0 + x0s[dx];
            let p10 = row0 + x1s[dx];
            let p01 = row1 + x0s[dx];
            let p11 = row1 + x1s[dx];
            let d = dst_row + dx * 4;
            for c in 0..4 {
                let top = src[p00 + c] as u32 * iwx + src[p10 + c] as u32 * wx;
                let bot = src[p01 + c] as u32 * iwx + src[p11 + c] as u32 * wx;
                out[d + c] = ((top * iwy + bot * wy + 32768) >> 16) as u8;
            }
        }
    }
    Frame {
        width: w,
        height: h,
        rgba: out,
        gpu_ms: frame.gpu_ms,
        mip: 0,
    }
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
