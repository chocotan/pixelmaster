use super::*;

#[napi]
impl PixelMasterBridge {
    #[napi]
    pub async fn render_preview(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        max_width: u32,
        max_height: u32,
        neutral_compare: Option<bool>,
        interactive: Option<bool>,
        skip_histogram: Option<bool>,
    ) -> Result<RenderOutput> {
        let analysis_recipe = legacy_recipe(
            &params_json, curves_json.as_deref(), local_curves_json.as_deref(), None,
        ).map_err(dto::sdk_err)?;
        self.with_render_session(Some(if interactive.unwrap_or(false) { 0 } else { 1 }), analysis_recipe, neutral_compare.unwrap_or(false), move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                s.selected_dcp_profile(),
            )?;
            Ok(render_output(s.render_preview_with_flags(
                &recipe,
                PreviewOptions {
                    max_width,
                    max_height,
                    neutral_compare: neutral_compare.unwrap_or(false),
                },
                interactive.unwrap_or(false),
                skip_histogram.unwrap_or(false),
            )?))
        }).await
    }

    #[napi]
    pub async fn render_region(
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
        output_width: Option<u32>,
        output_height: Option<u32>,
    ) -> Result<RegionOutput> {
        let analysis_recipe = legacy_recipe(
            &params_json, curves_json.as_deref(), local_curves_json.as_deref(), None,
        ).map_err(dto::sdk_err)?;
        self.with_render_session(Some(2), analysis_recipe, neutral_compare.unwrap_or(false), move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                s.selected_dcp_profile(),
            )?;
            Ok(region_output(s.render_region_with_options(
                &recipe,
                origin_x,
                origin_y,
                width,
                height,
                output_width,
                output_height,
                neutral_compare.unwrap_or(false),
                interactive.unwrap_or(false),
            )?))
        }).await
    }

    #[napi]
    pub async fn render_viewport(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        output_width: u32,
        output_height: u32,
        neutral_compare: Option<bool>,
        interactive: Option<bool>,
        target_epoch: Option<u32>,
    ) -> Result<RegionOutput> {
        let is_interactive = interactive.unwrap_or(false);
        let neutral = neutral_compare.unwrap_or(false);
        let channel = if is_interactive { 0 } else { 1 };
        let analysis_recipe = legacy_recipe(
            &params_json, curves_json.as_deref(), local_curves_json.as_deref(), None,
        ).map_err(dto::sdk_err)?;
        self.with_render_session(Some(channel), analysis_recipe, neutral, move |s| {
            let preflight_started = std::time::Instant::now();
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                s.selected_dcp_profile(),
            )?;
            let (full_w, full_h) = s.output_size_for_recipe(&recipe, neutral)?;
            let full_extent = pm_render_contract::RenderExtent::unchecked(full_w, full_h);
            let out_extent = pm_render_contract::RenderExtent::unchecked(
                output_width.max(1),
                output_height.max(1),
            );
            let fidelity = if is_interactive {
                pm_render_contract::RenderFidelity::InteractiveApprox
            } else {
                pm_render_contract::RenderFidelity::ExactSettled
            };
            let is_full = origin_x == 0 && origin_y == 0 && width >= full_w && height >= full_h;
            let job = if is_full {
                pm_render_contract::ViewportJob::for_full_canvas(full_extent, out_extent, fidelity)
            } else {
                pm_render_contract::ViewportJob::for_region(
                    full_extent,
                    pm_render_contract::ViewportRect::new(
                        origin_x,
                        origin_y,
                        width.max(1),
                        height.max(1),
                    ),
                    out_extent,
                    0,
                    0,
                    fidelity,
                )
            }
            .with_neutral(neutral);
            let preflight_ms = preflight_started.elapsed().as_secs_f64() * 1000.0;
            let vp = s.render_viewport(&recipe, job, target_epoch.map(u64::from))?;
            let legacy = s.render_timings_snapshot();
            let mut output = dto::viewport_region_output(vp, &legacy);
            if let serde_json::Value::Object(ref mut timings) = output.timings {
                timings.insert("preflightMs".into(), serde_json::json!(preflight_ms));
            }
            Ok(output)
        })
        .await
    }

    #[napi]
    pub async fn render_crop_preview(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        output_width: u32,
        output_height: u32,
        neutral_compare: Option<bool>,
    ) -> Result<RegionOutput> {
        let neutral = neutral_compare.unwrap_or(false);
        let analysis_recipe = legacy_recipe(&params_json, curves_json.as_deref(), local_curves_json.as_deref(), None)
            .map_err(dto::sdk_err)?;
        self.with_render_session(Some(1), analysis_recipe, neutral, move |s| {
            let recipe = legacy_recipe(&params_json, curves_json.as_deref(), local_curves_json.as_deref(), s.selected_dcp_profile())?;
            let frame = s.render_crop_preview(&recipe, output_width, output_height, neutral)?;
            Ok(dto::viewport_region_output(frame, &s.render_timings_snapshot()))
        }).await
    }

    #[napi]
    pub async fn compute_global_histogram(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        _max_edge: Option<u32>,
    ) -> Result<dto::GlobalHistogramDto> {
        let analysis_recipe = legacy_recipe(
            &params_json, curves_json.as_deref(), local_curves_json.as_deref(), None,
        ).map_err(dto::sdk_err)?;
        self.with_render_session(Some(2), analysis_recipe, false, move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                s.selected_dcp_profile(),
            )?;
            Ok(dto::global_histogram_dto(s.compute_global_histogram(&recipe)?))
        })
        .await
    }

    #[napi]
    pub async fn render_recipe(
        &self,
        recipe_json: String,
        options_json: Option<String>,
    ) -> Result<RenderOutput> {
        let recipe: pm_sdk::Recipe = serde_json::from_str(&recipe_json)?;
        let options: PreviewOptions = options_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()?
            .unwrap_or_default();
        self.with_render_session(None, recipe.clone(), options.neutral_compare, move |s| {
            Ok(render_output(s.render_preview(&recipe, options)?))
        }).await
    }

    #[napi]
    pub async fn render_recipe_region(
        &self,
        recipe_json: String,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral: Option<bool>,
    ) -> Result<RegionOutput> {
        let recipe: pm_sdk::Recipe = serde_json::from_str(&recipe_json)?;
        let neutral = neutral.unwrap_or(false);
        self.with_render_session(None, recipe.clone(), neutral, move |s| {
            Ok(region_output(s.render_region(
                &recipe,
                origin_x,
                origin_y,
                width,
                height,
                neutral,
            )?))
        }).await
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
