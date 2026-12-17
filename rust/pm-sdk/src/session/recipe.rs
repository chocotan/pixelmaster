//! Recipe validation and synchronization of DCP, curves, geometry and denoise sidecars.

use crate::*;

impl Session {
    pub fn set_dcp_profile(&mut self, path: Option<&Path>, amount: f32) -> Result<bool> {
        let _lease = self.cancel.enter(None)?;
        apply_dcp_to_session(
            self,
            path.map(|p| p.to_str().context("DCP path must be UTF-8"))
                .transpose()?,
            amount,
        )
    }

    pub fn selected_dcp_profile(&self) -> Option<PathBuf> {
        self.sync
            .active_dcp_key
            .as_ref()
            .map(|(p, _)| PathBuf::from(p))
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
        self.cancel.check()?;
        recipe.validate()?;
        if self.doc.path.is_none() {
            bail!("no photo loaded");
        }
        pm_render_contract::span_timing::measure("prepare.dcp", "backend.prepare", || {
            self.set_dcp_profile(
                recipe.dcp_profile_path.as_deref(),
                recipe.params.profile_amount,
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
        pm_render_contract::span_timing::measure("prepare.curves", "backend.prepare", || {
            apply_curves_if_changed(self, &curves, &local)
        })?;
        let mut params = if neutral {
            AdjustParams {
                crop: recipe.params.crop,
                rotate: recipe.params.rotate,
                zoom: recipe.params.zoom,
                ..AdjustParams::default()
            }
        } else {
            recipe.params
        };
        if !neutral && self.config.retouch_models_dir.is_some() {
            self.prune_faceless_retouch(&mut params);
        }
        self.doc.last_crop = Some(params.crop);
        let needs_geometry = !neutral && pipeline::geometry_sidecar_required(&params);
        self.cancel.check()?;
        if let Some(analysis) = self.doc.analysis.clone() {
            let face_changed = (params.active_face - self.sync.last_active_face).abs() > 0.1;
            let sig = geometry_sig(&params);
            let engine = self.engine.as_deref().context("renderer unavailable")?;
            if face_changed {
                pm_render_contract::span_timing::measure("prepare.faceMask", "backend.prepare", || -> Result<()> {
                    if let Some((w, h, mask)) =
                        masks::build_portrait_mask_rgba(&analysis, params.active_face)
                    {
                        engine.set_selected_face_mask_rgba(w, h, &mask, params.active_face)?;
                    }
                    Ok(())
                })?;
            }
            if sig != self.sync.last_geometry_sig {
                self.sync.geometry_body_support = Some(pm_render_contract::span_timing::measure(
                    "prepare.geometry",
                    "backend.prepare",
                    || masks::upload_geometry_anchors(engine, &analysis, &params),
                )?);
                self.sync.last_geometry_sig = sig;
            }
            self.sync.last_active_face = params.active_face;
        } else {
            self.sync.geometry_body_support = None;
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
        self.sync.last_params = Some(params);
        Ok(params)
    }
}
