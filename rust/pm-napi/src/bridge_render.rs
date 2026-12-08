use super::*;

#[napi]
impl PixelMasterBridge {
    #[napi]
    pub fn render_preview(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        max_width: u32,
        max_height: u32,
        neutral_compare: Option<bool>,
        interactive: Option<bool>,
    ) -> AsyncTask<SessionTask<RenderOutput>> {
        self.with_session(move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                s.selected_dcp_profile(),
            )?;
            Ok(render_output(s.render_preview_with_mode(
                &recipe,
                PreviewOptions {
                    max_width,
                    max_height,
                    neutral_compare: neutral_compare.unwrap_or(false),
                },
                interactive.unwrap_or(false),
            )?))
        })
    }

    #[napi]
    pub fn render_region(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral_compare: Option<bool>,
        interactive: Option<bool>,
    ) -> AsyncTask<SessionTask<RegionOutput>> {
        self.with_session(move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                s.selected_dcp_profile(),
            )?;
            Ok(region_output(s.render_region_with_mode(
                &recipe,
                origin_x,
                origin_y,
                width,
                height,
                neutral_compare.unwrap_or(false),
                interactive.unwrap_or(false),
            )?))
        })
    }

    #[napi]
    pub fn render_recipe(
        &self,
        recipe_json: String,
        options_json: Option<String>,
    ) -> AsyncTask<SessionTask<RenderOutput>> {
        self.with_session(move |s| {
            let recipe = serde_json::from_str(&recipe_json)?;
            let options = options_json
                .as_deref()
                .map(serde_json::from_str)
                .transpose()?
                .unwrap_or_default();
            Ok(render_output(s.render_preview(&recipe, options)?))
        })
    }

    #[napi]
    pub fn render_recipe_region(
        &self,
        recipe_json: String,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral: Option<bool>,
    ) -> AsyncTask<SessionTask<RegionOutput>> {
        self.with_session(move |s| {
            Ok(region_output(s.render_region(
                &serde_json::from_str(&recipe_json)?,
                origin_x,
                origin_y,
                width,
                height,
                neutral.unwrap_or(false),
            )?))
        })
    }

    #[napi]
    pub fn export_recipe(
        &self,
        recipe_json: String,
        options_json: String,
    ) -> AsyncTask<SessionTask<ExportResult>> {
        self.with_session(move |s| {
            convert_dto(s.export(
                &serde_json::from_str(&recipe_json)?,
                serde_json::from_str(&options_json)?,
            )?)
        })
    }

    #[napi]
    pub fn export_photo(
        &self,
        out_path: String,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        format: String,
        quality: u32,
        dcp_profile_path: Option<String>,
    ) -> AsyncTask<SessionTask<ExportResult>> {
        self.with_session(move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                dcp_profile_path.map(PathBuf::from),
            )?;
            convert_dto(s.export(
                &recipe,
                ExportOptions {
                    path: PathBuf::from(out_path),
                    format,
                    quality,
                },
            )?)
        })
    }
}
