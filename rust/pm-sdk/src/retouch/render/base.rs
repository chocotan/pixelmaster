use super::*;
use pm_engine::backend::RegionReader;
use pm_render_contract::{RenderExtent, ViewportRect};

impl Session {
    /// A containing region with complete endpoints can skip base and model production.
    pub(super) fn prepare_retouch_base(&mut self, plan: &RenderPlan<'_>) -> Result<Option<usize>> {
        let StageRequest {
            view, strengths, ..
        } = plan.request;
        let slot = view.slot();
        let RenderPlan {
            l1_p,
            has_l3,
            rect: req_rect,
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
            let operation = self.cancel.operation_stamp();
            self.notify("render", "retouch-base", 0.1);
            if has_l3 {
                let neutral_curves = Recipe::default().curves;
                let empty_local = HashMap::new();
                apply_curves_if_changed(self, &neutral_curves, &empty_local)?;
            }
            let l1_hp = backend_params(self, &l1_p);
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
            // Keep the accepted view and its coverage until the replacement
            // succeeds. No renderer call or pixel-buffer drop holds the cancel lock.
            self.cancel.check_stamp(&operation)?;
            let carried = if matches!(view, View::Region { .. }) {
                self.retouch
                    .region_caches
                    .iter()
                    .rposition(|old| old.mask_key == plan.mask_key)
                    .map(|idx| self.retouch.region_caches.remove(idx))
            } else {
                match self.retouch.caches[slot].take() {
                    Some(old) if old.mask_key != plan.mask_key => {
                        self.retouch.clear_cache_metadata(&old.key);
                        None
                    }
                    other => other,
                }
            };
            let mut carried_stages: [Option<Stage>; COUNT] = std::array::from_fn(|_| None);
            let mut carried_cov: [Option<pm_render_contract::StageCoverage>; COUNT] =
                std::array::from_fn(|_| None);
            let mut carried_delta_pairs: Vec<(
                FeatureDeltaKey,
                Vec<features::CachedFeatureDelta512>,
            )> = Vec::new();
            #[cfg(test)]
            let mut carried_skin_masks = [None, None];
            let (carried_features, carried_roi_masks) = match carried {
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
                            ROI_STAGE_HALO,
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
                            let mut preview = old.stages[i].take().context("missing carried flyaway stage")?;
                            preview.quality = StageQuality::InteractiveApprox;
                            carried_stages[i] = Some(preview);
                            carried_cov[i] = self.retouch.coverage_for(&old.key, i);
                            dirty_domains = dirty_domains.union(dom);
                            continue;
                        }
                        // Any active wrinkle control can become the owner of the
                        // entire joint face correction on the next slider edit.
                        let wrinkle_invariant = old.geom_key == plan.geom_key
                            || !matches!(old.stages[i].as_ref().map(|s| &s.data), Some(StageData::Wrinkles323(_)));
                        let invariant = wrinkle_invariant
                            && i != StageId::FaceTexturedSmooth.index()
                            && i != StageId::HairSmooth.index()
                            && i != StageId::JawlineEnhance.index()
                            && !matches!(old.stages[i].as_ref().map(|s| &s.data), Some(StageData::Teeth(_) | StageData::Glasses(_)))
                            && old.base.width == plan.rect.width
                            && old.base.height == plan.rect.height
                            && (old.geom_key == plan.geom_key
                                || (i != StageId::FaceBlemish.index()
                                    && !registry::uses_blemish_input(i, strengths)))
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
                        #[cfg(test)]
                        {
                            carried_skin_masks = old.skin_masks;
                        }
                        (old.features, old.roi_masks)
                    } else {
                        (None, HashMap::new())
                    }
                }
                None => (None, HashMap::new()),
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
                #[cfg(test)]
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
        let StageRequest {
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
        if any_features && self.retouch.cache(view).context("missing base for portrait masks")?.features.is_none() {
            let mut context = self.retouch_feature_context_with_optical(params, canvas, optical.clone())?;
            context.origin = [x, y];
            self.retouch.cache_mut(view).context("missing base for portrait masks")?.features = Some(context);
        }
        self.bind_retouch_preprocess_with_optical(view, params, canvas, optical)?;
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
    read_base_region(engine, ViewportRect::new(x, y, width, height), None, params)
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
    read_base_region(
        engine,
        ViewportRect::new(x, y, width, height),
        Some([canvas_w, canvas_h]),
        params,
    )
}

pub(super) const DIRECT_REGION_EDGE: u32 = 2560;

/// Native and scaled reads share exactly the same tiling and row layout.
/// Always keep the original display canvas when advancing a tile origin.
pub(super) fn read_base_region(
    reader: &(impl RegionReader + ?Sized),
    rect: ViewportRect,
    canvas: Option<[u32; 2]>,
    params: &AdjustParams,
) -> Result<Frame> {
    const TILE_EDGE: u32 = 1024;
    let ViewportRect { x, y, width, height } = rect;
    if width <= DIRECT_REGION_EDGE
        && height <= DIRECT_REGION_EDGE
        && RenderExtent::preview(width, height).is_ok()
    {
        return reader.read_region(rect, canvas, params);
    }
    let extent = RenderExtent::unchecked(width, height);
    let mut rgba = vec![0; extent.rgba8_bytes()?];
    let mut gpu_ms = 0.0;
    for top in (0..height).step_by(TILE_EDGE as usize) {
        for left in (0..width).step_by(TILE_EDGE as usize) {
            let part = ViewportRect::new(
                x.checked_add(left).context("region tile x overflow")?,
                y.checked_add(top).context("region tile y overflow")?,
                (width - left).min(TILE_EDGE),
                (height - top).min(TILE_EDGE),
            );
            let tile = reader.read_region(part, canvas, params)?;
            gpu_ms += tile.gpu_ms;
            for (row, src) in tile.rgba.chunks_exact(part.width as usize * 4).enumerate() {
                let to = ((top as usize + row) * width as usize + left as usize) * 4;
                rgba[to..to + src.len()].copy_from_slice(src);
            }
        }
    }
    Ok(Frame { width, height, rgba, gpu_ms, mip: 0 })
}
