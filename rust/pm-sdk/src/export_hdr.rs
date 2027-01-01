use super::*;

impl Session {
    pub(crate) fn export_hdr(
        &mut self,
        recipe: &Recipe,
        options: ExportOptions,
    ) -> Result<ExportResult> {
        anyhow::ensure!(recipe.params.hdr_enabled, "EXR export requires HDR enabled");
        anyhow::ensure!(
            !retouch::enabled_with_dir(&recipe.params, self.config.retouch_models_dir.as_deref()),
            "HDR export does not yet support active AI retouch composition"
        );
        anyhow::ensure!(
            recipe.makeup_face_overrides.is_empty() && !overlays::has_active_overlays(&recipe.params),
            "HDR export does not yet support active overlays"
        );
        anyhow::ensure!(
            !self.tools.is_active(),
            "HDR export does not yet support active manual tool composition"
        );
        let started = Instant::now();
        self.notify("export", "prepare", 0.05);
        let params = self.prepare_materialized_recipe(recipe, false)?;
        self.cancel.check()?;
        self.notify("export", "render", 0.3);
        let params = masks::without_fixed_stretch(&params);
        #[cfg(feature = "wgpu-backend")]
        if uses_wgpu_backend(self) {
            return self.export_bounded(recipe, &params, options, started);
        }
        let params = self.retouch_native_params(&params);
        let frame =
            run_with_renderer_retry(self, &params, |engine| engine.export_hdr_f32(&params))?;
        self.cancel.check()?;
        self.notify("export", "encode", 0.9);
        self.cancel.check()?;
        let operation = self.cancel.operation_stamp();
        let source_path = self.doc.path.clone();
        let (out_path, bytes_written) = export_file::encode_with_policy(
            &options.path,
            |file| frame.write_exr_to(file),
            |temporary| {
                self.verify_export_inputs(self.export_uses_analysis(recipe))?;
                self.cancel.with_current_operation_commit(&operation, || {
                    export_file::persist_with_policy(
                        &options.path,
                        temporary,
                        source_path.as_deref(),
                        options.overwrite,
                    )
                })
            },
        )?;
        self.notify("export", "ready", 1.0);
        Ok(ExportResult {
            out_path: out_path.display().to_string(),
            width: frame.width,
            height: frame.height,
            ms: started.elapsed().as_secs_f64() * 1000.0,
            bytes_written,
            hdr_color_metadata: Some(frame.color.into()),
        })
    }
}
