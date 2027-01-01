//! A warp-only drag may reuse an earlier preview. The prepare and render
//! stages must agree on eligibility, but only render can verify the final grid.
use super::*;

pub(super) enum RelativePreview {
    Miss,
    ExactRequired,
    Ready(Frame),
}

impl Session {
    /// Decide whether to defer uploading the full GPU displacement field.
    pub(crate) fn can_use_interactive_warp_base(&self, recipe: &Recipe) -> bool {
        let params = &recipe.params;
        if crate::masks::skin_texture::requested(params)
            || self.retouch.interactive_warp_base.is_none()
        {
            return false;
        }
        let strengths = self.retouch_degrees(params);
        strengths.iter().any(|&v| v > 0.0) && self.warp_candidate(params, &strengths).is_some()
    }

    fn warp_candidate(
        &self,
        params: &AdjustParams,
        strengths: &[f32; COUNT],
    ) -> Option<(&InteractiveWarpBase, &PhotoAnalysis)> {
        let analysis = self.doc.analysis.as_deref()?;
        let base = self.retouch.interactive_warp_base.as_ref()?;
        let previous = base.base_params.as_ref();
        let no_gum_change = |p: &AdjustParams| {
            p.gum_reduce == 0.0 && p.gum_reduce_left == 0.0 && p.gum_reduce_right == 0.0
        };
        let matches = base.model_generation == self.retouch.model_generation
            && base.width > 0
            && base.height > 0
            && &base.strengths == strengths
            && base.sub_key == compose_sub_key(SparseSubParams::from_params(params))
            && base.keep_tex_q == keys::keep_texture_key(params.keep_texture / 100.0)
            && no_gum_change(params)
            && no_gum_change(previous)
            && crate::pipeline::geometry_sig(previous) != crate::pipeline::geometry_sig(params)
            && same_non_liquify_frame_transform(previous, params)
            && self.fast_retouch_models_sig(params, self.config.retouch_models_dir.as_deref())
                == Some(base.model_stamps_sig);
        matches.then_some((base, analysis))
    }

    pub(super) fn non_warp_signature(&self, recipe: &Recipe, params: &AdjustParams) -> Option<u64> {
        crate::structured_hash::structured_hash(&(
            strip_liquify_params(params),
            recipe.dcp_profile_path.as_deref(),
            recipe.lens_profile_override.as_deref(),
            &self.sync.last_curves_sig,
        ))
        .ok()
    }

    pub(super) fn relative_preview(
        &self,
        recipe: &Recipe,
        params: &AdjustParams,
        strengths: &[f32; COUNT],
        canvas: (u32, u32),
        target: (u32, u32),
    ) -> Result<RelativePreview> {
        let Some((base, analysis)) = self.warp_candidate(params, strengths) else {
            return Ok(RelativePreview::Miss);
        };
        if target.0 == 0 || target.1 == 0 {
            return Ok(RelativePreview::Miss);
        }
        let scope = MaterialScope::capture(self, params)?;
        let rect = pm_render_contract::ViewportRect::new(0, 0, canvas.0, canvas.1);
        if base.mask_key != scope.mask(rect, params)
            || self.non_warp_signature(recipe, params) != Some(base.non_warp_l3_sig)
        {
            return Ok(RelativePreview::Miss);
        }
        const GRID_EDGE: u32 = 64;
        let grid = crate::masks::compute_relative_warp_grid_cached_768_with_optical(
            analysis,
            &base.base_params,
            params,
            self.sync.active_optical_lut.clone(),
            GRID_EDGE,
            GRID_EDGE,
        );
        let Ok(grid) = grid else {
            self.cancel.check()?;
            return Ok(RelativePreview::ExactRequired);
        };
        let rgba = crate::masks::warp_rgba8_by_relative_grid(
            &base.rgba,
            base.width,
            base.height,
            &grid,
            GRID_EDGE,
            GRID_EDGE,
        );
        let frame = Frame {
            width: base.width,
            height: base.height,
            rgba,
            gpu_ms: self.diagnostics.timings.backend_wall_ms,
            mip: 0,
        };
        Ok(RelativePreview::Ready(fit_frame_to(
            frame, target.0, target.1,
        )))
    }
}
