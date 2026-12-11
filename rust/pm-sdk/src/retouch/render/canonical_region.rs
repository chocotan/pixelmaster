//! Region is a display of canonical model material over source pixels, never a new NN canvas.
use super::*;

/// Native S3 owns full-canvas statistics; display windows consume its canonical correction.
pub(super) fn display_source_params(mut params: AdjustParams) -> Option<AdjustParams> {
    let controls = [
        &mut params.skin_smooth, &mut params.neutral_gray_stereoscopic, &mut params.skin_glow,
        &mut params.blemish, &mut params.dark_circle, &mut params.deoil, &mut params.skin_texture,
        &mut params.face_skin_uniform, &mut params.body_skin_uniform, &mut params.skin_clarity,
        &mut params.face_hl_smooth, &mut params.retouch_body_hlsmooth,
        &mut params.face_moisturize, &mut params.body_moisturize,
    ];
    if !controls.iter().any(|v| v.abs() > 0.00001) { return None; }
    for value in controls { *value = 0.0; }
    Some(params)
}

impl Session {
    pub(super) fn render_canonical_retouch_region(
        &mut self,
        recipe: &Recipe,
        params: &AdjustParams,
        native_params: AdjustParams,
        interactive: bool,
        full_extent: [u32; 2],
        [x, y, width, height]: [u32; 4],
    ) -> Result<Frame> {
        anyhow::ensure!(
            width > 0 && height > 0
                && x.checked_add(width).is_some_and(|end| end <= full_extent[0])
                && y.checked_add(height).is_some_and(|end| end <= full_extent[1]),
            "retouch display region exceeds full canvas"
        );
        let canonical_extent = preview_extent(full_extent[0], full_extent[1]);
        // The regular Preview path validates upstream/quality/coverage and reuses its GPU composer.
        let canonical = self.render_retouch_models_for_target(
            recipe, params, View::Preview, interactive, Some(canonical_extent),
        )?;
        apply_curves_if_changed(self, &recipe.curves, &recipe.local_curves)?;
        let source_params = display_source_params(native_params).unwrap_or(native_params);
        let hp = backend_params(self, &crate::masks::strip_halide_vertical_stretch_if_pose(
            self.doc.analysis.as_deref(), &source_params,
        ));
        let reference = run_with_renderer_retry(self, &hp, |engine| {
            engine.render_preview_rgba(canonical_extent.0, canonical_extent.1, &hp)
        })?;
        let source = run_with_renderer_retry(self, &hp, |engine| {
            render_base_region(engine, x, y, width, height, &hp)
        })?;
        self.cancel.check()?;
        anyhow::ensure!(
            (reference.width, reference.height) == (canonical.width, canonical.height)
                && (source.width, source.height) == (width, height),
            "retouch region source/reference extent mismatch"
        );
        let mut output = gpu_compose::project_region_residual(
            &reference.rgba, &canonical, source, full_extent, [x, y],
        )?;
        self.cancel.check()?;
        output.gpu_ms = self.render_timings.backend_wall_ms;
        self.render_timings.cache_status = "canonical_region_material".into();
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
