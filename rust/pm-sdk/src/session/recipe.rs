//! Recipe validation and synchronization of DCP, curves, geometry and denoise sidecars.

use crate::*;

impl Session {
    pub fn set_dcp_profile(&mut self, path: Option<&Path>, amount: f32) -> Result<bool> {
        self.set_dcp_profile_with_wb(path, amount, None, None)
    }

    pub(crate) fn set_dcp_profile_with_wb(
        &mut self,
        path: Option<&Path>,
        amount: f32,
        kelvin_override: Option<f32>,
        tint_override: Option<f32>,
    ) -> Result<bool> {
        let _lease = self.cancel.enter(None)?;
        apply_dcp_to_session_with_wb(
            self,
            path.map(|p| p.to_str().context("DCP path must be UTF-8"))
                .transpose()?,
            amount,
            kelvin_override,
            tint_override,
        )
    }

    pub fn selected_dcp_profile(&self) -> Option<PathBuf> {
        self.sync
            .active_dcp_key
            .as_ref()
            .map(|(p, _)| PathBuf::from(p))
    }

    /// Resolve the active optical correction LUT for an explicit `(params, lens_override)` pair,
    /// reusing the cached `active_optical_lut` in O(1) whenever the bake request matches.
    pub(crate) fn resolve_optical_lut_for_recipe_params(
        &self,
        params: &AdjustParams,
        lens_override: Option<&str>,
    ) -> Option<Arc<pm_render_contract::OpticalCorrectionLut>> {
        let req = pm_engine::optical::OpticalBakeRequest::from_adjust_params(
            params,
            lens_override.map(str::to_owned),
        );
        if req.mode == 0 {
            return None;
        }
        if self.sync.last_optical_lut_sig.is_some()
            && self.sync.last_optical_request.as_ref() == Some(&req)
        {
            return self.sync.active_optical_lut.clone();
        }
        let decoded = self.doc.decoded.as_ref()?;
        let resolved = pm_engine::optical::bake_optical_lut_with_source(
            decoded.optical.as_ref(),
            [decoded.width, decoded.height],
            &req,
            Some(&decoded.pixels_f16),
            decoded.is_linear(),
        );
        if resolved.lut.is_identity() {
            None
        } else {
            Some(Arc::new(resolved.lut))
        }
    }

    pub(crate) fn resolve_optical_lut_for_params(
        &self,
        params: &AdjustParams,
    ) -> Option<Arc<pm_render_contract::OpticalCorrectionLut>> {
        let lens_override = self
            .latest_recipe
            .as_deref()
            .and_then(|r| r.lens_profile_override.as_deref())
            .or_else(|| {
                self.sync
                    .last_optical_request
                    .as_ref()
                    .and_then(|r| r.lens_override.as_deref())
            });
        self.resolve_optical_lut_for_recipe_params(params, lens_override)
    }

    pub(crate) fn prepare_recipe(
        &mut self,
        recipe: &Recipe,
        neutral: bool,
    ) -> Result<AdjustParams> {
        let (width, height) = self.doc.source_dimensions()?;
        let context = RenderContext {
            kind: RenderKind::Preview,
            requested_width: width,
            requested_height: height,
            interactive: false,
            neutral,
            retouch_active: !neutral
                && retouch::enabled_with_dir(
                    &recipe.params,
                    self.config.retouch_models_dir.as_deref(),
                ),
        };
        let _materials = self.execute_material_stages(Arc::new(recipe.clone()), context)?;
        self.prepare_materialized_recipe(recipe, neutral)
    }

    pub(crate) fn prepare_materialized_recipe(
        &mut self,
        recipe: &Recipe,
        neutral: bool,
    ) -> Result<AdjustParams> {
        self.prepare_materialized_recipe_with_mode(recipe, neutral, true, true)
    }

    pub(crate) fn prepare_materialized_recipe_for_export(
        &mut self,
        recipe: &Recipe,
        neutral: bool,
    ) -> Result<AdjustParams> {
        self.prepare_materialized_recipe_with_mode(recipe, neutral, true, false)
    }

    pub(crate) fn prepare_materialized_recipe_with_warp_upload(
        &mut self,
        recipe: &Recipe,
        neutral: bool,
        upload_warp_to_gpu: bool,
    ) -> Result<AdjustParams> {
        self.prepare_materialized_recipe_with_mode(recipe, neutral, upload_warp_to_gpu, true)
    }

    pub(crate) fn prepare_materialized_recipe_with_mode(
        &mut self,
        recipe: &Recipe,
        neutral: bool,
        upload_warp_to_gpu: bool,
        allow_async_depth: bool,
    ) -> Result<AdjustParams> {
        self.cancel.check()?;
        recipe.validate()?;
        if self.doc.path.is_none() {
            bail!("no photo loaded");
        }
        pm_render_contract::span_timing::measure("prepare.dcp", "backend.prepare", || {
            let kelvin_ov = (!neutral && recipe.params.kelvin > 0.0).then_some(recipe.params.kelvin);
            let tint_ov = kelvin_ov.map(|_| recipe.params.tint);
            self.set_dcp_profile_with_wb(
                recipe.dcp_profile_path.as_deref(),
                recipe.params.profile_amount,
                kelvin_ov,
                tint_ov,
            )
        })?;
        let curves = if neutral {
            Recipe::default().curves
        } else {
            recipe.curves.clone()
        };
        let local = if neutral {
            HashMap::new()
        } else {
            recipe.local_curves.clone()
        };
        let empty_pro_grading = pm_engine::local_pro_grading::LocalProGradingBank::new();
        let pro_grading = if neutral {
            &empty_pro_grading
        } else {
            &recipe.local_pro_grading
        };
        let self_reference = pm_render_contract::span_timing::measure("prepare.curves", "backend.prepare", || {
            apply_curves_if_changed(self, &curves, &local)?;
            let luts = if neutral {
                crate::lut_inputs::LutInputs::default()
            } else {
                crate::lut_inputs::LutInputs::capture(recipe)?
            };
            sync_grading_inputs(self, pro_grading, luts)?;
            apply_global_lut_path_if_changed(
                self,
                if neutral { None } else { recipe.global_lut_path.as_deref() },
            )?;
            apply_ai_color_match_if_changed(
                self,
                if neutral { None } else { recipe.color_match_ref_path.as_deref() },
                if neutral { 0.0 } else { recipe.params.color_match_strength },
            )
        })?;
        let mut params = if neutral {
            // Optical lens correction sits at S1 as the geometric/optical baseline alongside
            // crop/rotate/zoom so Before/After and split comparison stay pixel-aligned without jumping.
            AdjustParams {
                crop: recipe.params.crop,
                rotate: recipe.params.rotate,
                zoom: recipe.params.zoom,
                lens_profile_mode: recipe.params.lens_profile_mode,
                lens_distortion_amount: recipe.params.lens_distortion_amount,
                lens_tca_amount: recipe.params.lens_tca_amount,
                lens_vignette_amount: recipe.params.lens_vignette_amount,
                lens_auto_crop: recipe.params.lens_auto_crop,
                ..AdjustParams::default()
            }
        } else {
            recipe.params
        };
        // Keep the saved recipe intact. Bypass both transfer modes, including
        // the non-bit-exact sRGB/Lab round trip for an identity LUT.
        if self_reference {
            params.color_match_strength = 0.0;
        }
        if !neutral && self.config.retouch_models_dir.is_some() {
            self.prune_faceless_retouch(&mut params);
        }
        self.doc.last_crop = Some(params.crop);
        if let Ok((sw, sh)) = self.doc.source_dimensions() {
            self.tools.repair.set_render_crop_context([sw, sh], params.crop);
        }
        pm_render_contract::span_timing::measure(
            "prepare.opticalLut",
            "backend.prepare",
            || -> Result<()> {
                let engine = self.engine.as_deref().context("renderer unavailable")?;
                let req = pm_engine::optical::OpticalBakeRequest::from_adjust_params(
                    &params,
                    recipe.lens_profile_override.clone(),
                );
                let unchanged = self.sync.last_optical_lut_sig.is_some()
                    && self.sync.last_optical_request.as_ref() == Some(&req);
                if unchanged {
                    return Ok(());
                }
                let decoded = self.doc.decoded.as_ref();
                let decoded_size = decoded.map_or([1, 1], |d| [d.width, d.height]);
                let resolved = pm_engine::optical::bake_optical_lut_with_source(
                    decoded.and_then(|d| d.optical.as_ref()),
                    decoded_size,
                    &req,
                    decoded.map(|d| d.pixels_f16.as_slice()),
                    decoded.is_some_and(|d| d.is_linear()),
                );
                if resolved.lut.is_identity() {
                    if self.sync.last_optical_lut_sig != Some(0) {
                        engine.set_optical_lut(None)?;
                    }
                    self.sync.last_optical_lut_sig = Some(0);
                    self.sync.active_optical_lut = None;
                } else {
                    let sig = resolved.lut.content_hash();
                    if self.sync.last_optical_lut_sig != Some(sig) {
                        engine.set_optical_lut(Some(&resolved.lut))?;
                    }
                    self.sync.last_optical_lut_sig = Some(sig);
                    self.sync.active_optical_lut = Some(Arc::new(resolved.lut));
                }
                self.sync.last_optical_request = Some(req);
                Ok(())
            },
        )?;
        self.prepare_gingiva(&params)?;
        if !neutral {
            if !recipe.makeup_face_overrides.is_empty() {
                overlays::face_layers(self, recipe)?;
            } else if params.makeup_presets.is_some() {
                overlays::resolve_makeup(&params)?;
            }
            if params.hair_color_preset > 0.0 && params.hair_color_amount > 0.0
                && self.doc.hair.enabled()
                && self.doc.analysis.as_ref().is_some_and(|a| !a.context.faces.is_empty())
            {
                self.doc.hair.background(self.gingiva_snapshot()?.install())?;
            }
        }
        let needs_geometry = !neutral && pipeline::geometry_sidecar_required(&params);
        self.cancel.check()?;
        if let Some(analysis) = self.doc.analysis.clone() {
            let makeup_protect = params.makeup_protect > 0.5;
            let face_changed = (params.active_face - self.sync.last_active_face).abs() > 0.1
                || makeup_protect != self.sync.last_makeup_protect;
            let sig = geometry_sig(&params);
            let engine = self.engine.as_deref().context("renderer unavailable")?;
            if face_changed {
                let decoded = self.doc.decoded.as_deref();
                pm_render_contract::span_timing::measure("prepare.faceMask", "backend.prepare", || -> Result<()> {
                    if pipeline::upload_selected_portrait(
                        engine,
                        &analysis,
                        params.active_face,
                        decoded,
                        makeup_protect,
                    )? {
                        // Replacing the portrait resource also clears the GPU skin bank.
                        self.sync.skin_texture = None;
                    }
                    if let Some(atlas) =
                        masks::build_hlf_atlas(&analysis, params.active_face, decoded, makeup_protect)
                    {
                        engine.set_hlf_data(atlas.width, atlas.height, &atlas.rgba, &atlas.regions, true)?;
                    }
                    Ok(())
                })?;
            }
            let gpu_stale = sig != self.sync.last_geometry_sig;
            let support_stale = sig != self.sync.body_support_sig;
            if upload_warp_to_gpu && gpu_stale {
                self.sync.geometry_body_support = Some(pm_render_contract::span_timing::measure(
                    "prepare.geometry",
                    "backend.prepare",
                    || masks::upload_geometry_anchors(engine, &analysis, &params),
                )?);
                self.sync.last_geometry_sig = sig.clone();
                self.sync.body_support_sig = sig;
                self.sync.gpu_warp_deferred = false;
            } else {
                if !upload_warp_to_gpu && gpu_stale {
                    self.sync.gpu_warp_deferred = true;
                }
                if support_stale {
                    self.sync.geometry_body_support = Some(pm_render_contract::span_timing::measure(
                        "prepare.geometry",
                        "backend.prepare",
                        || masks::ensure_dense_warp_cached_report(&analysis, &params),
                    )?);
                    self.sync.body_support_sig = sig;
                }
            }
            self.sync.last_active_face = params.active_face;
            self.sync.last_makeup_protect = makeup_protect;
        } else {
            self.sync.geometry_body_support = None;
            self.sync.body_support_sig.clear();
            self.sync.gpu_warp_deferred = false;
            if needs_geometry {
                let sig = geometry_sig(&params);
                let engine = self.engine.as_deref().context("renderer unavailable")?;
                if sig != self.sync.last_geometry_sig {
                    engine.set_warp_field(1, 1, &[0.0, 0.0])?;
                    self.sync.last_geometry_sig = sig;
                }
            }
        }
        pm_render_contract::span_timing::measure("prepare.rawDenoise", "backend.prepare", || {
            ensure_denoise_prepared(self, &params)
        })?;
        pm_render_contract::span_timing::measure("prepare.relight", "backend.prepare", || {
            sync_relight_sidecar(self, &params, allow_async_depth)
        })?;
        self.sync_skin_texture(&params)?;
        self.sync.last_params = Some(params);
        Ok(params)
    }
}

fn sync_relight_sidecar(
    session: &mut Session,
    params: &AdjustParams,
    allow_async_depth: bool,
) -> Result<()> {
    if !params.is_relight_active() {
        session.sync.active_relight_anchor = None;
        if session.sync.last_relight_sig.is_some() {
            #[cfg(feature = "wgpu-backend")]
            if uses_wgpu_backend(session) {
                if let Some(engine) = session.engine.as_deref() {
                    engine.set_relight_sidecar(None)?;
                }
            }
            session.sync.last_relight_sig = None;
            session.sync.last_relight_hash = None;
            session.sync.relight_revision = session.sync.relight_revision.wrapping_add(1);
            session.sync.base_preview_cache = None;
            session.sync.base_preview_artifact = None;
        }
        return Ok(());
    }

    let has_real_depth = session.doc.source_sha256.is_some_and(|sha| {
        crate::overlays::lens_blur::cached_depth_for_sha(&session.doc.depth_map, sha).is_some()
    });
    let sig = (
        session.doc.source_sha256,
        has_real_depth,
        session.doc.analysis_install_id,
        params.active_face.to_bits(),
    );
    if session.sync.last_relight_sig == Some(sig) && (has_real_depth || allow_async_depth) {
        return Ok(());
    }

    // Publish the anchor and signature only with a usable sidecar. If analysis
    // is missing, a later installation can retry the same edit.
    let analysis = session.doc.analysis.as_deref();
    let anchor = RelightFaceAnchor::for_render(analysis, params.active_face)?;
    let sidecar = crate::overlays::relight::build_relight_sidecar(
        Some(session),
        analysis,
        params.active_face,
        allow_async_depth,
    );
    sidecar.validate_target(params.active_face)?;
    let sidecar_changed = session.sync.last_relight_hash != Some(sidecar.content_hash);
    #[cfg(feature = "wgpu-backend")]
    if uses_wgpu_backend(session) {
        let engine = session.engine.as_deref().context("renderer unavailable")?;
        engine.set_relight_sidecar(Some(&sidecar.as_input()))?;
    }
    if sidecar_changed {
        session.sync.last_relight_hash = Some(sidecar.content_hash);
        session.sync.relight_revision = session.sync.relight_revision.wrapping_add(1);
        session.sync.base_preview_cache = None;
        session.sync.base_preview_artifact = None;
    }
    // Async depth can finish while filtering/uploading the analytic fallback.
    // Recording the cache state after upload would mark that fallback as real
    // and skip the refresh on the next frame. Keep the input signature.
    session.sync.active_relight_anchor = Some(anchor.anchor);
    session.sync.last_relight_sig = Some(sig);
    Ok(())
}
