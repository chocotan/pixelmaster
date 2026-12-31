//! Full-canvas preview components; the base cache skips only base/overlay computation.
use crate::*;
use execution::{command_cache, command_completed, command_identity, CacheAccess, CommandStage, StageState, TypedRenderCommand};

impl Session {
    pub(crate) fn base_cache_key(&self, recipe: &Recipe, out_w: u32, out_h: u32, options: PreviewOptions) -> Result<String> {
        self.doc.source_sha256.context("base source identity unavailable")?;
        let dir = self.config.retouch_models_dir.as_deref().filter(|_| self.retouch_enabled(&recipe.params));
        let uses_analysis = dir.is_some() || base_uses_analysis(recipe)
            || self.doc.analysis.as_ref().is_some_and(|a| !a.retouch_patches.is_empty());
        let provenance = self.render_preview_material_identity(&recipe.params, dir, uses_analysis)?;
        let recipe_hash = crate::structured_hash::recipe_hash(recipe)?;
        let has_real_depth = self.doc.source_sha256.is_some_and(|sha| {
            crate::overlays::lens_blur::cached_depth_for_sha(&self.doc.depth_map, sha).is_some()
        });
        let relight_rev = recipe
            .params
            .is_relight_active()
            .then_some((has_real_depth, self.sync.relight_revision));
        let key = crate::structured_hash::fast_digest_32(
            "render/base-preview",
            2,
            &(
                provenance.0,
                recipe_hash,
                out_w,
                out_h,
                options.max_width,
                options.max_height,
                options.neutral_compare,
                self.doc.gingiva.revision(),
                self.doc.hair.cache_key(),
                relight_rev,
                (recipe.params.lens_blur_amount > 0.1).then_some(has_real_depth),
            ),
        )?;
        Ok(format!("{:032x}", u128::from_le_bytes(key[..16].try_into().unwrap())))
    }
}

fn base_uses_analysis(recipe: &Recipe) -> bool {
    let p = &recipe.params;
    !recipe.makeup_face_overrides.is_empty() || portrait_uses_analysis(p)
        || p.is_relight_active()
        || p.portrait_blur > 0.1
        || (p.color_match_strength > 0.0
            && (p.color_match_stats.is_active() || recipe.color_match_ref_path.is_some())
            && p.color_match_skin_protect > 0.0)
        || !recipe.local_curves.is_empty() || p.lt_mask > 0.0
        || p.lt_adjustment_bank.iter().chain(p.lt_hsl_bank.iter()).any(|&v| v != 0.0)
        || p.lt_curve_active.iter().any(|&v| v != 0)
}

impl Session {
    pub(crate) fn export_uses_analysis(&self, recipe: &Recipe) -> bool {
        use pm_render_contract::{LOCAL_ADJUSTMENT_AI_RECORDS as AI, LOCAL_ADJUSTMENT_VALUE_COUNT as CONTROLS};
        let p = &recipe.params;
        self.doc.export_generation.is_some()
            || self.doc.custom_masks_need_analysis.load(Ordering::Acquire)
            || !recipe.makeup_face_overrides.is_empty()
            || portrait_uses_analysis(p)
            || p.is_relight_active()
            || p.portrait_blur > 0.1
            || (p.color_match_strength > 0.0
                && (p.color_match_stats.is_active() || recipe.color_match_ref_path.is_some())
                && p.color_match_skin_protect > 0.0)
            || retouch::enabled_with_dir(p, self.config.retouch_models_dir.as_deref())
            || p.lt_adjustment_bank[..AI * CONTROLS].iter().any(|&v| v != 0.)
            || p.lt_hsl_bank[..AI * pm_engine::PM_LOCAL_ADJUSTMENT_HSL_VALUES].iter().any(|&v| v != 0.)
            || p.lt_curve_active[..AI].iter().any(|&v| v != 0)
            || recipe.local_curves.keys().any(|&id| (id as usize) < AI)
    }
}

// S3/S4/S6 primary controls consume portrait sidecars; passive defaults do not enable them.
pub(crate) fn portrait_uses_analysis(p: &AdjustParams) -> bool {
    p.eyelight_params().is_ok_and(|params| params.active())
        || masks::skin_texture::requested(p) || pipeline::geometry_sidecar_required(p) || overlays::has_active_overlays(p)
        || (p.skin_tone_preset != 0.0 && p.skin_tone_preset_amount != 0.0)
        || (p.teeth_white > 0.0 && (p.teeth_desaturation > 0.0 || p.teeth_brightness > 0.0))
        || [p.skin_smooth, p.neutral_gray_stereoscopic, p.blemish,
            p.dark_circle, p.deoil, p.face_skin_uniform, p.body_skin_uniform,
            p.face_hl_smooth, p.retouch_body_hlsmooth, p.face_moisturize,
            p.body_moisturize, p.skin_whiten, p.skin_ruddy, p.skin_temperature, p.skin_tint,
            p.face_bright, p.skin_translucency, p.eye_bright, p.eye_red, p.silkworm,
            p.stereo_highlight, p.stereo_shadow, p.brow_enhance, p.eye_makeup_enhance,
            p.eye_makeup_sat, p.eye_makeup_luma, p.eye_makeup_stereo, p.lip_enhance,
            p.lip_sat, p.lip_luma, p.lip_stereo].iter().any(|&v| v != 0.0)
}

pub(super) fn cached_base(session: &Session, key: Option<&str>, expected: (u32, u32)) -> Option<(pm_engine::Frame, execution::ArtifactId)> {
    let id = session.sync.base_preview_artifact?;
    let (stored, w, h, rgba) = session.sync.base_preview_cache.as_ref()?;
    let length = (*w as usize).checked_mul(*h as usize)?.checked_mul(4)?;
    (Some(stored.as_str()) == key && (*w, *h) == expected && *w > 0 && *h > 0 && rgba.len() == length)
        .then(|| (pm_engine::Frame { width: *w, height: *h, rgba: rgba.clone(), gpu_ms: 0.0, mip: 0 }, id))
}

pub(super) fn base_lookup(session: &Session, key: Option<&str>, extent: (u32, u32), hit: bool) -> Option<usize> {
    if !cfg!(test) {
        return None;
    }
    key.map(|key| command_cache(session, execution::MaterialLookup {
        request: execution::LookupRequest::Native { store: "render/base-preview", key: serde_json::json!({
            "key": key, "extent": [extent.0, extent.1], "format": "rgba8", "quality": "Exact"}) },
        access: Some(if hit { CacheAccess::Hit } else { CacheAccess::Produced }), output: None,
    }))
}

pub(super) fn base_ready(session: &Session, lookup: Option<usize>, key: Option<&str>, frame: &pm_engine::Frame,
    id: execution::ArtifactId, hit: bool) -> StageState {
    if !cfg!(test) {
        return StageState::Ready {
            access: if hit { CacheAccess::Hit } else { CacheAccess::Produced },
            artifact: id,
            producer: "render/base-and-overlays",
        };
    }
    let observation = execution::request_observation(session);
    let output = execution::MaterialIdentity::Native { artifact: Some(id), descriptor: serde_json::json!({
        "key": key, "extent": [frame.width, frame.height], "format": "rgba8", "boundary": "baseAndOverlays"}) };
    if let Some(index) = lookup { observation.bind_native(index, output); }
    else { observation.output_identity(output); }
    if let Some(exchange) = &session.materials.active_exchange {
        if let Some(source) = &exchange.materials.source { observation.input(source); }
        if let Some(analysis) = &exchange.materials.analysis { observation.input(analysis); }
    }
    StageState::Ready { access: if hit { CacheAccess::Hit } else { CacheAccess::Produced },
        artifact: id, producer: "render/base-and-overlays" }
}

pub(super) struct PreviewCommand {
    options: PreviewOptions,
    interactive: bool,
    skip_histogram: bool,
    started: Instant,
    params: Option<AdjustParams>,
    full_extent: (u32, u32),
    full: bool,
    cache_key: Option<String>,
    base_hit: bool,
    frame_id: Option<execution::ArtifactId>,
    pending_cache: Option<(String, u32, u32, Vec<u8>)>,
    frame: Option<pm_engine::Frame>,
    histogram: (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>),
}
impl PreviewCommand {
    pub(super) fn new(options: PreviewOptions, interactive: bool, skip_histogram: bool, started: Instant) -> Self {
        Self { options, interactive, skip_histogram, started, params: None, full_extent: (0, 0),
            full: false, cache_key: None, base_hit: false, frame_id: None, pending_cache: None, frame: None,
            histogram: (Vec::new(), Vec::new(), Vec::new(), Vec::new()) }
    }
}
impl TypedRenderCommand for PreviewCommand {
    type Output = RenderedFrame;
    fn execute(&mut self, stage: CommandStage, session: &mut Session, recipe: &Recipe) -> Result<StageState> {
        match stage {
            CommandStage::Prepare => {
                let started = Instant::now();
                session.notify("render", "prepare", 0.0);
                let is_unbounded_full = self.options.max_width == 0 && self.options.max_height == 0;
                let skip_gpu_warp = self.interactive
                    && !self.options.neutral_compare
                    && !is_unbounded_full
                    && session.can_use_interactive_warp_base(recipe);
                let params = session.prepare_materialized_recipe_with_warp_upload(
                    recipe,
                    self.options.neutral_compare,
                    !skip_gpu_warp,
                )?;
                let (w, h) = session.engine.as_ref().context("renderer unavailable")?.output_size(&backend_params(
                    session, &session.retouch_native_params(&params)))?;
                self.full_extent = (w, h);
                self.full = retouch::full_preview(w, h, self.options);
                let (tw, th) = retouch::preview_dimensions(w, h, self.options);
                ViewportJob::for_full_canvas(pm_render_contract::RenderExtent::unchecked(w, h),
                    pm_render_contract::RenderExtent::unchecked(tw, th), if self.interactive {
                        RenderFidelity::InteractiveApprox
                    } else { RenderFidelity::ExactSettled }).validate_and_plan()?;
                session.diagnostics.timings.prepare_ms = started.elapsed().as_secs_f64() * 1000.0;
                #[cfg(feature = "wgpu-backend")]
                let can_cache = !session.sync.raw_owned.has_source();
                #[cfg(not(feature = "wgpu-backend"))]
                let can_cache = true;
                #[cfg(feature = "local-retouch")]
                let can_cache = can_cache && session.sxb_candidate.is_none();
                if can_cache && !self.options.neutral_compare && !self.interactive {
                    self.cache_key = Some(session.base_cache_key(recipe, w, h, self.options)?);
                }
                self.params = Some(params);
            }
            CommandStage::Render => {
                let expected = retouch::preview_dimensions(self.full_extent.0, self.full_extent.1, self.options);
                let hit = cached_base(session, self.cache_key.as_deref(), expected);
                let lookup = base_lookup(session, self.cache_key.as_deref(), expected, hit.is_some());
                let (frame, id) = if let Some((frame, id)) = hit {
                    self.base_hit = true;
                    session.diagnostics.timings.cache_status = "base_hit".into();
                    (frame, id)
                } else {
                    let _work = session.admit_raster("preview", [0, 0, expected.0, expected.1], self.interactive)?;
                    let render_base = |session: &mut Session| session.render_base_preview_frame(
                        recipe, self.params.as_ref().unwrap(), self.options,
                        self.full_extent.0, self.full_extent.1, self.full, self.interactive);
                    #[cfg(feature = "local-retouch")]
                    let frame = if session.sxb_candidate.is_some() && !self.options.neutral_compare {
                        let frame = session.render_sxb_candidate(recipe, self.params.as_ref().unwrap())?;
                        retouch::fit_frame_to(frame, expected.0, expected.1)
                    } else { render_base(session)? };
                    #[cfg(not(feature = "local-retouch"))]
                    let frame = render_base(session)?;
                    (frame, execution::next_artifact_id()?)
                };
                let state = base_ready(session, lookup, self.cache_key.as_deref(), &frame, id, self.base_hit);
                self.frame_id = Some(id);
                self.frame = Some(frame);
                return Ok(state);
            }
            CommandStage::Overlays => {
                let started = Instant::now();
                let f = self.frame.as_mut().unwrap();
                if !self.base_hit && !self.options.neutral_compare {
                    overlays::apply_frame_overlays_with_optical_mode(&mut f.rgba, f.width, f.height, 0, 0,
                        self.full_extent.0, self.full_extent.1, self.full_extent.0, self.full_extent.1,
                        session.doc.analysis.as_deref(), self.params.as_ref().unwrap(),
                        session.sync.active_optical_lut.clone(), Some((session, recipe)), true)?;
                }
                if !self.base_hit {
                    if let Some(key) = self.cache_key.take() {
                        self.pending_cache = Some((key, f.width, f.height, f.rgba.clone()));
                    }
                }
                session.diagnostics.timings.cpu_compose_ms += started.elapsed().as_secs_f64() * 1000.0;
                if self.base_hit || self.options.neutral_compare { return Ok(command_identity()); }
            }
            CommandStage::ManualTools => {
                let started = Instant::now();
                if self.options.neutral_compare || !session.tools.is_active() { return Ok(command_identity()); }
                let f = self.frame.as_mut().unwrap();
                session.tools.apply_full(&mut f.rgba, f.width, f.height, !self.interactive);
                session.diagnostics.timings.cpu_compose_ms += started.elapsed().as_secs_f64() * 1000.0;
            }
            CommandStage::Resample => return Ok(command_identity()),
            CommandStage::Histogram => {
                let started = Instant::now();
                let f = self.frame.as_ref().unwrap();
                if !self.skip_histogram {
                    self.histogram = masks::histogram_rgba_bins(&f.rgba, f.width, f.height);
                    if !self.options.neutral_compare {
                        if let Ok((source_digest, recipe_digest, geometry_digest)) = session.histogram_identity_digests(recipe) {
                            let h = GlobalHistogramResult { bins_r: self.histogram.0.clone(), bins_g: self.histogram.1.clone(),
                                bins_b: self.histogram.2.clone(), bins_luma: self.histogram.3.clone(), source_digest,
                                recipe_digest, geometry_digest, mip_level: 0, sample_width: f.width, sample_height: f.height,
                                histogram_ms: started.elapsed().as_secs_f64() * 1000.0 };
                            if !self.interactive { session.histogram_cache = Some(h.clone()); }
                            *session.async_histogram.lock().unwrap_or_else(|p| p.into_inner()) = Some(h);
                        }
                    }
                }
                session.diagnostics.timings.histogram_ms = started.elapsed().as_secs_f64() * 1000.0;
                if self.skip_histogram { return Ok(command_identity()); }
            }
            CommandStage::Publish => {
                if let Some(cache) = self.pending_cache.take() {
                    session.sync.base_preview_cache = Some(cache);
                    session.sync.base_preview_artifact = self.frame_id;
                }
                session.notify("render", "ready", 1.0);
                session.record_request_cache_timings();
                if session.diagnostics.timings.cache_status.is_empty() { session.diagnostics.timings.cache_status = "miss".into(); }
            }
        }
        Ok(command_completed(stage.spec().id))
    }
    fn finish(mut self, session: &mut Session) -> Result<RenderedFrame> {
        let f = self.frame.take().context("preview command produced no pixels")?;
        let mut timings = session.diagnostics.timings.clone();
        timings.total_native_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        Ok(RenderedFrame { width: f.width, height: f.height, rgba: f.rgba, gpu_ms: timings.backend_wall_ms,
            timings, histogram_r: self.histogram.0, histogram_g: self.histogram.1,
            histogram_b: self.histogram.2, histogram_luma: self.histogram.3 })
    }
    fn outcome(frame: &RenderedFrame) -> RenderOutcome {
        RenderOutcome { width: frame.width, height: frame.height, gpu_ms: frame.gpu_ms, total_ms: frame.timings.total_native_ms }
    }
}
