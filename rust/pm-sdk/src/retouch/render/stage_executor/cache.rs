use super::*;
use crate::retouch::render::plan::FIRST_ACTIVATION_STAGES;
use crate::execution::{ArtifactId, CacheAccess, LookupRequest, MaterialIdentity, MaterialLookup};

pub(super) fn raw_prefix(geometry: &str, upstream: &[f32]) -> u64 {
    let mut hash = features::wrinkle_stage_prefix_hash(geometry, &[]);
    for byte in upstream.iter().flat_map(|v| v.to_bits().to_le_bytes()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// Facade over existing L1/stages, delta, block, partial and requestCache stores.
/// A hit is returned only after binding actual compatible stage data and its coverage.
pub(super) struct StageCache<'a> {
    session: &'a mut Session,
}

// Native-size inputs already retain the strand frequencies the network sees.
// Only reconstruct detail lost by reducing a large image to the working canvas,
// and skip the expensive full-canvas CPU scan on interactive drag drafts.
fn needs_flyaway_guide(frame: &FrameExchange<'_>, stage: &StageExchange) -> bool {
    stage.spec.id == StageId::HairFlyaway
        && !frame.request.interactive
        && matches!(frame.request.view, View::Preview | View::Comparison)
        && frame.request.full != frame.request.canvas
}

impl<'a> StageCache<'a> {
    pub(super) fn new(session: &'a mut Session) -> Self {
        Self { session }
    }

    pub(super) fn resident(&self, view: View) -> Option<&Cache> {
        match view {
            View::Region { .. } => self.session.retouch.region_caches.last(),
            _ => self.session.retouch.caches[view.slot()].as_ref(),
        }
    }

    pub(super) fn output(&self, frame: &FrameExchange<'_>, stage: &StageExchange) -> Option<MaterialIdentity> {
        self.material_at(frame.request.view, stage.index())
    }

    fn material_at(&self, view: View, index: usize) -> Option<MaterialIdentity> {
        let cache = self.resident(view)?;
        let material = cache.stages[index].as_ref()?;
        let format = match &material.data {
            StageData::Full(_) => "fullRgbF32",
            StageData::Textured(_) => "nativeAligned142",
            StageData::Hyq(_) => "nativeHyq194",
            StageData::Qyd(_) => "nativeQyd194DualHeadWocan",
            StageData::QygV21(_) => "nativeQygV21",
            StageData::EyelidV2(_) => "nativeEyelidV2",
            StageData::SkinDbFlat(_) => "nativeSkinDbFlat768",
            StageData::SkinDbStereo(_) => "nativeSkinDbStereo768",
            StageData::SxbV2Fold(_) => "nativeSxbV2Fold",
            StageData::SxbV2Shadow(_) => "nativeSxbV2Shadow",
            StageData::JwV6(_) => "nativeJwV6",
            StageData::Wrinkles323(_) => "nativeWrinkles323",
            StageData::CwV6(_) => "nativeCwV6",
            StageData::ClothesWrinkle(_) => "nativeClothesWrinkle",
            StageData::HairSmooth(_) => "nativeHairSmooth",
            StageData::Jawline(_) => "nativeJawline",
            StageData::Teeth(_) => "nativeTeethStrip",
            StageData::Glasses(_) => "nativeGlassesBand",
            StageData::Sparse(_) => "sparseRgbF32Delta",
            StageData::Gpu512(_) => "roiRgbF32Delta512",
        };
        let descriptor = if cfg!(test) {
            serde_json::json!({"cacheKey": cache.key, "stage": index,
                "upstream": dependency_bits(&material.upstream), "quality": material.quality,
                "origin": cache.origin, "extent": [cache.base.width, cache.base.height],
                "coverage": self.session.retouch.coverage_for(&cache.key, index), "format": format})
        } else {
            serde_json::Value::Null
        };
        Some(MaterialIdentity::Native {
            artifact: Some(ArtifactId(material.gpu_tag)),
            descriptor,
        })
    }

    pub(super) fn trace_inputs(&self, frame: &FrameExchange<'_>, stage: &StageExchange) {
        if !cfg!(test) {
            return;
        }
        let observation = crate::execution::request_observation(self.session);
        if let Some(exchange) = &self.session.materials.active_exchange {
            if let Some(source) = &exchange.materials.source { observation.input(source); }
            if let Some(analysis) = &exchange.materials.analysis { observation.input(analysis); }
        }
        if let Some(cache) = self.resident(frame.request.view) {
            observation.input_identity(MaterialIdentity::Native { artifact: None,
                descriptor: serde_json::json!({"material": "orderedRgbAndMasks", "baseKey": cache.key,
                    "geometryKey": cache.geom_key, "maskKey": cache.mask_key, "origin": cache.origin,
                    "extent": [cache.base.width, cache.base.height]}) });
        }
        for id in stage.spec.earlier_dependencies() {
            if frame.request.strengths[id.index()] != 0.0 {
                if let Some(input) = self.material_at(frame.request.view, id.index()) {
                    observation.input_identity(input);
                }
            }
        }
    }

    fn observe(&self, store: &'static str, key: serde_json::Value, hit: bool, output: Option<MaterialIdentity>) {
        if !cfg!(test) {
            return;
        }
        crate::execution::command_cache(self.session, MaterialLookup {
            request: LookupRequest::Native { store, key },
            access: Some(if hit { CacheAccess::Hit } else { CacheAccess::Produced }), output,
        });
    }

    fn stage_lookup_key(&self, frame: &FrameExchange<'_>, stage: &StageExchange) -> serde_json::Value {
        serde_json::json!({"cacheKey": self.resident(frame.request.view).map(|c| &c.key),
            "slot": frame.request.view.slot(), "stage": stage.index(), "upstream": dependency_bits(&stage.upstream),
            "rect": frame.rect, "halo": frame.halo, "interactive": frame.request.interactive})
    }

    fn hit(&mut self) {
        self.session.diagnostics.timings.stage_hits += 1;
        self.session.diagnostics.detailed.stage_hits += 1;
    }

    pub(super) fn enter(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
    ) -> Result<bool> {
        let i = stage.index();
        let request = &frame.request;
        if frame.filter.is_some_and(|filter| !filter[i]) {
            if matches!(request.view, View::Region { .. })
                && request.strengths[i] != 0.0
                && !stage.spec.id.is_tiled()
            {
                self.proven_noop(frame, stage)?;
            } else {
                self.session.diagnostics.stages.push(stage.record(
                    "Identity",
                    "not_required",
                    "outside_stage_closure",
                    None,
                    false,
                ));
            }
            return Ok(true);
        }
        if request.strengths[i] == 0.0 {
            self.session.diagnostics.stages.push(stage.record(
                "Identity",
                "identity",
                "zero_strength",
                None,
                false,
            ));
            return Ok(true);
        }
        Ok(false)
    }

    fn proven_noop(&mut self, frame: &FrameExchange<'_>, stage: &StageExchange) -> Result<()> {
        let i = stage.index();
        let view = frame.request.view;
        let coverage = StageCoverage::ProvenNoOp {
            valid_rect: frame.rect,
            scope_digest: proven_noop_scope_digest(
                frame.rect,
                frame.halo,
                &stage.upstream,
                frame.geom_key,
                i,
            ),
        };
        let valid = self.resident(view).is_some_and(|cache| {
            stage_matches(&cache.stages[i], &stage.upstream)
                && self.session.retouch.stage_coverage_valid(
                    cache,
                    i,
                    frame.rect,
                    frame.halo,
                    &stage.upstream,
                )
        });
        self.observe("retouch/stages/provenNoOp", self.stage_lookup_key(frame, stage), valid,
            valid.then(|| self.output(frame, stage)).flatten());
        let outcome = if valid {
            stage.access.set(Some(CacheAccess::Hit));
            self.hit();
            "proven_noop_hit"
        } else {
            let need_cascade = self
                .resident(view)
                .and_then(|c| c.stages[i].as_ref())
                .is_some_and(|s| s.upstream != stage.upstream);
            if need_cascade {
                self.invalidate(frame, stage);
            }
            self.publish(
                frame,
                stage,
                stage.upstream.clone(),
                StageData::Sparse(Vec::new()),
                None,
                coverage,
                StageQuality::Exact,
            )?;
            "proven_noop_scoped"
        };
        self.session.diagnostics.detailed.stage_proven_noops += 1;
        self.session.diagnostics.stages.push(stage.record(
            "NoOp",
            outcome,
            "roi_outside_viewport",
            Some(coverage),
            false,
        ));
        Ok(())
    }

    pub(super) fn lookup(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
    ) -> Result<bool> {
        let request = &frame.request;
        let i = stage.index();
        let exact = self
            .resident(request.view)
            .is_some_and(|cache| stage_matches(&cache.stages[i], &stage.upstream));
        let hit = self.resident(request.view).is_some_and(|cache| {
            self.session.retouch.stage_coverage_valid(
                cache,
                i,
                frame.rect,
                frame.halo,
                &stage.upstream,
            ) && (exact
                || (!matches!(
                    stage.spec.id,
                    StageId::FaceTexturedSmooth
                        | StageId::HairSmooth
                        | StageId::JawlineEnhance
                        | StageId::ClothesWrinkle
                        | StageId::EyeBag
                        | StageId::FaceNeutralGrayFlat
                        | StageId::FaceNeutralGrayStereo
                        | StageId::DoubleChinShadow
                )
                    && !(stage.spec.id == StageId::EyeDarkCircles && request.native_hyq())
                    && !(stage.spec.id == StageId::FaceDeoil && request.native_qyg())
                    && !(stage.spec.id == StageId::EyelidEnhance && request.native_eyelid())
                    && !(stage.spec.id == StageId::DoubleChin && request.native_sxb())
                    && !(stage.spec.id == StageId::NeckWrinkles && request.native_jw())
                    && !request.native_wrinkle323(stage.spec.id)
                    && !(stage.spec.id == StageId::LipWrinkles && request.native_cw())
                    && request.interactive
                    && cache.stages[i].as_ref().is_some_and(|s| {
                        !matches!(&s.data, StageData::Teeth(_) | StageData::Glasses(_)) || s.upstream == stage.upstream
                    })))
        });
        if cfg!(test) {
            self.observe("retouch/stages", self.stage_lookup_key(frame, stage), hit,
                hit.then(|| self.output(frame, stage)).flatten());
        }
        if hit {
            stage.access.set(Some(CacheAccess::Hit));
            let coverage = self
                .resident(request.view)
                .and_then(|c| self.session.retouch.coverage_for(&c.key, i));
            self.hit();
            self.session.diagnostics.stages.push(stage.record(
                "Cached",
                if exact {
                    "ram_stage_hit"
                } else {
                    "interactive_stage_approx_hit"
                },
                if exact {
                    "exact_or_warp_carried"
                } else {
                    "interactive_approx_only"
                },
                coverage,
                false,
            ));
            return Ok(true);
        }
        if matches!(
            stage.spec.id,
            StageId::FaceTexturedSmooth
                | StageId::HairSmooth
                | StageId::JawlineEnhance
                | StageId::ClothesWrinkle
                | StageId::EyeBag
                | StageId::FaceNeutralGrayFlat
                | StageId::FaceNeutralGrayStereo
                | StageId::DoubleChinShadow
        ) || (stage.spec.id == StageId::EyeDarkCircles && request.native_hyq())
            || (stage.spec.id == StageId::FaceDeoil && request.native_qyg())
            || (stage.spec.id == StageId::EyelidEnhance && request.native_eyelid())
            || (stage.spec.id == StageId::DoubleChin && request.native_sxb())
            || (stage.spec.id == StageId::NeckWrinkles && request.native_jw())
            || request.native_wrinkle323(stage.spec.id)
            || (stage.spec.id == StageId::LipWrinkles && request.native_cw())
            || matches!(request.view, View::Full)
        {
            return Ok(false);
        }
        if !stage.spec.id.is_tiled() {
            return self.restore_feature(frame, stage);
        }
        if !request.interactive {
            let ram_key = RamTiledStageKey {
                geom_key: frame.geom_key.to_string(),
                slot: request.view.slot(),
                stage: i,
                upstream: dependency_bits(&stage.upstream),
                x: frame.rect.x,
                y: frame.rect.y,
                width: frame.rect.width,
                height: frame.rect.height,
            };
            let resident = self.session.retouch.get_ram_tiled_stage(&ram_key);
            let shared = resident.is_none();
            if let Some(buf) = resident.or_else(|| shared::tiled(self.session, frame, stage)) {
                self.hit();
                self.invalidate(frame, stage);
                self.publish(
                    frame,
                    stage,
                    stage.upstream.clone(),
                    StageData::Full(Pixels::Memory(buf)),
                    None,
                    stage.coverage,
                    StageQuality::Exact,
                )?;
                stage.access.set(Some(CacheAccess::Hit));
                self.session.retouch.touch_model(i);
                self.session.diagnostics.stages.push(stage.record(
                    "Cached",
                    if shared { "shared_tiled_hit" } else { "ram_tiled_hit" },
                    if shared { "exact_canonical_endpoint" } else { "ram_stage_lru" },
                    Some(stage.coverage),
                    false,
                ));
                return Ok(true);
            }
            if let Some(pixels) = self.session.try_load_persistent_tiled_stage(
                request,
                i,
                stage.exec_pos,
                frame.rect.x,
                frame.rect.y,
                frame.geom_key,
                &stage.upstream,
            )? {
                if let Pixels::Memory(buf) = &pixels {
                    self.session.retouch.insert_ram_tiled_stage(ram_key, std::sync::Arc::clone(buf));
                }
                self.hit();
                self.invalidate(frame, stage);
                self.publish(
                    frame,
                    stage,
                    stage.upstream.clone(),
                    StageData::Full(pixels),
                    None,
                    stage.coverage,
                    StageQuality::Exact,
                )?;
                stage.access.set(Some(CacheAccess::Hit));
                self.session.retouch.touch_model(i);
                self.session.diagnostics.stages.push(stage.record(
                    "Cached",
                    "disk_tiled_hit",
                    "request_cache",
                    Some(stage.coverage),
                    false,
                ));
                self.session.cancel.check()?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn restore_feature(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
    ) -> Result<bool> {
        let Some((deltas, quality, origin)) = self.feature_lookup(frame, stage)? else {
            return Ok(false);
        };
        self.hit();
        self.invalidate(frame, stage);
        let gpu = self.use_gpu512(frame, stage, false);
        let (data, hd_batch) = if gpu {
            let cache = self
                .resident(frame.request.view)
                .context("retouch cache missing during delta restore")?;
            let rois = cache
                .features
                .as_ref()
                .map(|c| c.rois(stage.index()))
                .unwrap_or(&[]);
            let full_roi_rects = deltas
                .iter()
                .filter_map(|e| rois.get(e.roi_idx).map(|r| r.rect))
                .collect();
            (
                StageData::Gpu512(Gpu512Batch {
                    full_roi_rects,
                    deltas,
                }),
                None,
            )
        } else {
            let started = Instant::now();
            let cache = self
                .session
                .retouch
                .cache_mut(frame.request.view)
                .context("retouch cache missing during delta restore")?;
            let patches = features::sparse_deltas_from_cached(
                cache,
                stage.index(),
                &deltas,
                &self.session.cancel,
            )?;
            let hd_batch = stage.spec.id.supports_native_hd_roi().then(|| {
                let rois = cache
                    .features
                    .as_ref()
                    .map(|c| c.rois(stage.index()))
                    .unwrap_or(&[]);
                let full_roi_rects = deltas
                    .iter()
                    .filter_map(|e| rois.get(e.roi_idx).map(|r| r.rect))
                    .collect();
                Gpu512Batch {
                    full_roi_rects,
                    deltas,
                }
            });
            self.session.diagnostics.detailed.cpu_resample_ms +=
                started.elapsed().as_secs_f64() * 1000.0;
            (StageData::Sparse(patches), hd_batch)
        };
        self.session.cancel.check()?;
        self.publish(
            frame,
            stage,
            stage.upstream.clone(),
            data,
            hd_batch,
            stage.coverage,
            quality,
        )?;
        stage.access.set(Some(CacheAccess::Hit));
        self.session.diagnostics.stages.push(stage.record(
            "Cached",
            origin,
            if gpu { "roi_512_gpu" } else { "roi_512_cached" },
            Some(stage.coverage),
            false,
        ));
        Ok(true)
    }

    fn feature_material_covers(
        &mut self,
        view: View,
        stage: usize,
        deltas: &[features::CachedFeatureDelta512],
    ) -> Result<bool> {
        let Some(cache) = self.session.retouch.cache_mut(view) else { return Ok(false); };
        let Some(context) = cache.features.as_ref() else { return Ok(false); };
        let rois = context.rois(stage);
        let spec = &STAGE_SPECS[stage];
        let Some(edge) = spec.square_edge() else { return Ok(false); };
        let activation = matches!(view, View::Preview | View::Comparison)
            && FIRST_ACTIVATION_STAGES.contains(&spec.id);
        let multihead = spec.id == StageId::FaceBlemish;
        if deltas.iter().enumerate().any(|(index, entry)| {
            entry.roi_idx >= rois.len()
                || entry.edge == 0
                || (activation && (entry.edge != edge
                    || entry.multihead_masks_512.is_some() != multihead
                    || entry.high_freq_512.is_some() != multihead))
                || deltas[..index].iter().any(|previous| previous.roi_idx == entry.roi_idx)
        }) {
            return Ok(false);
        }
        let [left, top] = cache.origin;
        let right = left.saturating_add(cache.base.width);
        let bottom = top.saturating_add(cache.base.height);
        let missing: Vec<_> = rois.iter().enumerate().filter_map(|(index, roi)| {
            let [rl, rt, rr, rb] = roi.rect;
            (rr > rl && rb > rt && rr > left && rb > top && rl < right && rt < bottom
                && !deltas.iter().any(|entry| entry.roi_idx == index)).then_some(*roi)
        }).collect();
        if missing.is_empty() {
            return Ok(true);
        }
        if !activation || cache.origin != [0, 0]
            || context.origin != cache.origin || context.canvas != (right, bottom)
        {
            return Ok(false);
        }
        for roi in missing {
            self.session.cancel.check()?;
            if roi.rect[2] > right || roi.rect[3] > bottom || !features::empty_preview_roi(cache, roi, edge)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn cached_feature(
        &mut self,
        view: View,
        key: &FeatureDeltaKey,
    ) -> Result<Option<Vec<features::CachedFeatureDelta512>>> {
        let mut hit = self.session.retouch.feature_delta_cache.get(key).map(|d| d.as_ref().clone());
        if let Some(entries) = &hit {
            if !self.feature_material_covers(view, key.stage, entries)? {
                hit = None;
            }
        }
        self.observe_feature(key, hit.as_deref());
        Ok(hit)
    }

    fn feature_lookup(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
    ) -> Result<
        Option<(
            Vec<features::CachedFeatureDelta512>,
            StageQuality,
            &'static str,
        )>,
    > {
        let request = &frame.request;
        let i = stage.index();
        let key = feature_delta_key_sub(
            frame.geom_key,
            request.strengths,
            frame.sub,
            i,
            StageQuality::Exact,
        );
        if let Some(hit) = self.cached_feature(request.view, &key)? {
            return Ok(Some((hit, StageQuality::Exact, "ram_delta_hit")));
        }
        if let Some(hit) = shared::roi(self.session, frame, stage) {
            if self.feature_material_covers(request.view, i, &hit)? {
                let deltas = hit.as_ref().clone();
                self.session.retouch.insert_feature_delta(key.clone(), deltas.clone());
                return Ok(Some((deltas, StageQuality::Exact, "shared_delta_hit")));
            }
        }
        if request.interactive {
            if let Some((selected, hit)) = self.session.retouch.find_interactive_feature_delta(frame.geom_key, i) {
                let covers = self.feature_material_covers(request.view, i, &hit)?;
                self.observe_feature(&selected, covers.then_some(hit.as_slice()));
                if covers {
                    return Ok(Some((hit, StageQuality::InteractiveApprox, "interactive_delta_approx_hit")));
                }
            }
        } else if let Some(hit) =
            self.session.try_load_persistent_feature_delta(request, i, &stage.upstream)?
        {
            if self.feature_material_covers(request.view, i, &hit)? {
                self.session.retouch.insert_feature_delta(key.clone(), hit.clone());
                self.session.insert_cross_scale_delta_if_eligible(frame, stage, &hit);
                return Ok(Some((hit, StageQuality::Exact, "disk_request_cache_hit")));
            }
        }
        if matches!(request.view, View::Region { .. }) {
            let Some(geom) = frame.cross_geom_key.as_deref() else { return Ok(None); };
            let cross = FeatureDeltaKey { geom_key: geom.to_owned(), ..key.clone() };
            if let Some(hit) = self.cached_feature(request.view, &cross)? {
                self.session.retouch.insert_feature_delta(key, hit.clone());
                return Ok(Some((hit, StageQuality::Exact, "preview_cross_scale_hit")));
            }
        }
        Ok(None)
    }

    fn observe_feature(&self, key: &FeatureDeltaKey, deltas: Option<&[features::CachedFeatureDelta512]>) {
        let key_val = serde_json::to_value(key).expect("feature key serialization");
        let output = deltas.map(|deltas| MaterialIdentity::Native {
            artifact: None,
            descriptor: serde_json::json!({
                "featureDeltaKey": key_val.clone(),
                "format": "roiRgbF32Delta",
                "rois": deltas.iter().map(|d| (d.roi_idx, d.edge)).collect::<Vec<_>>(),
            }),
        });
        self.observe("retouch/featureDelta", key_val, deltas.is_some(), output);
    }

    pub(super) fn use_gpu512(
        &self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        miss_in_region: bool,
    ) -> bool {
        // Flyaway reconstruction needs the joint, normalized canonical field.
        !needs_flyaway_guide(frame, stage) && !matches!(frame.request.view, View::Full)
            && self
                .session
                .engine
                .as_deref()
                .is_some_and(|e| e.supports_gpu_retouch_composite())
            && self.resident(frame.request.view).is_some_and(|cache| {
                cache.features.as_ref().is_some_and(|ctx| {
                    features::can_use_gpu512_for_stage(
                        stage.index(),
                        ctx.rois(stage.index()),
                        cache.origin,
                        cache.base.width,
                        cache.base.height,
                        miss_in_region,
                    )
                })
            })
    }

    pub(super) fn invalidate(&mut self, frame: &FrameExchange<'_>, stage: &StageExchange) {
        self.session
            .retouch
            .invalidate_stage_and_downstream(frame.request.view, stage.index());
    }

    fn publish(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        upstream: Vec<f32>,
        data: StageData,
        hd_batch: Option<Gpu512Batch>,
        coverage: StageCoverage,
        quality: StageQuality,
    ) -> Result<()> {
        let cache = self
            .session
            .retouch
            .cache_mut(frame.request.view)
            .context("retouch cache missing during stage commit")?;
        let mut material = Stage::with_quality(upstream, data, quality);
        material.hd_batch = hd_batch;
        if needs_flyaway_guide(frame, stage) {
            if let StageData::Sparse(patches) = &mut material.data {
                material.flyaway_coverage =
                    features::refine_flyaways(cache, patches, &self.session.cancel)?;
            }
        }
        stage.access.set(Some(CacheAccess::Produced));
        cache.stages[stage.index()] = Some(material);
        cache.composed_l2 = None;
        cache.composed_l2_prefix = None;
        let key = cache.key.clone();
        self.session
            .retouch
            .set_coverage(&key, stage.index(), Some(coverage));
        Ok(())
    }

    pub(super) fn commit(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        output: ProcessedStage,
    ) -> Result<()> {
        let hd_batch = if matches!(output.data, StageData::Sparse(_))
            && stage.spec.id.supports_native_hd_roi()
        {
            output.feature_deltas.as_ref().and_then(|deltas| {
                let cache = self.resident(frame.request.view)?;
                let rois = cache.features.as_ref()?.rois(stage.index());
                let full_roi_rects: Vec<[u32; 4]> = deltas
                    .iter()
                    .filter_map(|e| rois.get(e.roi_idx).map(|r| r.rect))
                    .collect();
                (full_roi_rects.len() == deltas.len()).then(|| Gpu512Batch {
                    full_roi_rects,
                    deltas: deltas.clone(),
                })
            })
        } else {
            None
        };
        if let Some(deltas) = output.feature_deltas {
            if !frame.request.interactive {
                self.session.persist_feature_deltas_if_settled(
                    &frame.request,
                    stage.index(),
                    &stage.upstream,
                    &deltas,
                )?;
                self.session.insert_cross_scale_delta_if_eligible(frame, stage, &deltas);
            }
            if !frame.request.interactive
                || matches!(frame.request.view, View::Preview | View::Comparison)
            {
                self.session.retouch.insert_feature_delta(
                    feature_delta_key_sub(
                        frame.geom_key,
                        frame.request.strengths,
                        frame.sub,
                        stage.index(),
                        StageQuality::for_request(frame.request.interactive),
                    ),
                    deltas,
                );
            }
        }
        self.publish(
            frame,
            stage,
            stage.upstream.clone(),
            output.data,
            hd_batch,
            stage.coverage,
            StageQuality::for_request(frame.request.interactive),
        )?;
        self.session.retouch.touch_model(stage.index());
        self.session.diagnostics.stages.push(stage.record(
            &output.provider,
            if output.raw_hit {
                "raw_wrinkle_shared_hit"
            } else {
                "miss_computed"
            },
            if output.fallback {
                "transient_cpu_fallback"
            } else if output.raw_hit {
                "wrinkles_v2_shared"
            } else if output.provider == "Cached" {
                "postprocessed_without_ort"
            } else {
                "ort_executed"
            },
            Some(stage.coverage),
            output.fallback,
        ));
        Ok(())
    }

    pub(super) fn take_partial(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        input: &input::StageInput<'_>,
    ) -> (FeatureDeltaKey, Vec<features::CachedFeatureDelta512>) {
        let mut key = feature_delta_key_sub(
            frame.geom_key,
            frame.request.strengths,
            frame.sub,
            stage.index(),
            StageQuality::for_request(frame.request.interactive),
        );
        key.geom_key = format!(
            "{}:{}:{}:{}:{}",
            frame.geom_key, input.origin[0], input.origin[1], input.extent.0, input.extent.1
        );
        let completed = self
            .session
            .retouch
            .partial_feature_deltas
            .remove(&key)
            .unwrap_or_default();
        (key, completed)
    }

    pub(super) fn retain_partial(
        &mut self,
        key: FeatureDeltaKey,
        completed: Vec<features::CachedFeatureDelta512>,
    ) {
        self.session.retouch.retain_partial_features(key, completed);
    }

    pub(super) fn commit_tiled(
        &mut self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        need_rect: Option<[u32; 4]>,
        pixels: &Pixels,
        blocks: Vec<(TiledBlockKey, Arc<Vec<f32>>)>,
    ) -> Result<()> {
        if !frame.request.interactive {
            if let Pixels::Memory(buf) = pixels {
                if need_rect.is_none() {
                    self.session.retouch.insert_ram_tiled_stage(
                        RamTiledStageKey {
                            geom_key: frame.geom_key.to_string(),
                            slot: frame.request.view.slot(),
                            stage: stage.index(),
                            upstream: dependency_bits(&stage.upstream),
                            x: frame.rect.x,
                            y: frame.rect.y,
                            width: frame.rect.width,
                            height: frame.rect.height,
                        },
                        std::sync::Arc::clone(buf),
                    );
                }
            }
            self.session.persist_tiled_stage_if_settled(
                &frame.request,
                stage.index(),
                need_rect,
                &stage.upstream,
                pixels,
                &blocks,
            )?;
            // TiledBlockKey has no quality dimension; approximate blocks must stay local.
            for (key, block) in blocks {
                self.session.retouch.insert_tiled_block(key, block);
            }
        }
        Ok(())
    }

    pub(super) fn raw_wrinkle_prefix(
        &self,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
    ) -> Option<(u64, bool)> {
        let i = stage.index();
        if !registry::is_wrinkle_v2_stage(i)
            || stage.spec.id.is_tiled()
            || matches!(frame.request.view, View::Full)
        {
            return None;
        }
        let cache = self.resident(frame.request.view);
        let use_cross = if matches!(frame.request.view, View::Region { .. }) {
            !frame.request.interactive
                && frame.cross_geom_key.as_deref().is_some_and(|geom| {
                    let prefix = raw_prefix(geom, &stage.upstream);
                    Session::has_all_raw_wrinkles_for_cache(
                        &self.session.retouch.raw_wrinkles_512,
                        cache,
                        i,
                        prefix,
                    )
                })
        } else {
            !frame.request.interactive
                && frame.request.canvas.0.max(frame.request.canvas.1) >= 1600
                && Session::all_rois_meet_min_side(cache, i, 512)
        };
        let geom = if use_cross {
            frame.cross_geom_key.as_deref().unwrap_or(frame.geom_key)
        } else {
            frame.geom_key
        };
        // Raw model outputs share the same quality boundary as postprocessed deltas.
        let approx_geom;
        let geom = if frame.request.interactive {
            approx_geom = format!("{geom}:interactive_approx");
            approx_geom.as_str()
        } else {
            geom
        };
        let prefix = raw_prefix(geom, &stage.upstream);
        let hit = Session::has_all_raw_wrinkles_for_cache(
            &self.session.retouch.raw_wrinkles_512,
            cache,
            i,
            prefix,
        );
        Some((prefix, hit))
    }
}
