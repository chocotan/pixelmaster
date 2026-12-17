use super::*;

#[napi(object)]
pub struct LocalOverlayOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
    pub params_json: Option<String>,
}

#[napi]
impl PixelMasterBridge {
    #[napi]
    pub fn get_local_overlay(
        &self,
        mask: u32,
        semantic: u32,
        params_json: Option<String>,
        source_path: Option<String>,
    ) -> AsyncTask<SessionTask<Option<LocalOverlayOutput>>> {
        self.with_session(move |s| {
            let frame = if let Some(raw) = params_json.as_deref() {
                let params = parse_params(raw)?;
                s.local_overlay_for_params(mask, semantic, &params, source_path.as_deref().map(std::path::Path::new))?
            } else {
                s.local_overlay(mask, semantic)?
            };
            Ok(frame.map(|f| LocalOverlayOutput {
                width: f.width, height: f.height, rgba: f.rgba.into(), params_json,
            }))
        })
    }
    #[napi]
    pub fn apply_custom_masks(
        &self,
        document_json: String,
        crop_json: Option<String>,
    ) -> AsyncTask<SessionTask<bool>> {
        self.with_session(move |s| s.apply_custom_masks(&document_json, crop_json.as_deref()))
    }
    #[napi]
    pub fn apply_remove_operation(&self, json: String) -> AsyncTask<SessionTask<u32>> {
        self.with_session(move |s| Ok(s.apply_remove_operation(&json)? as u32))
    }
    #[napi]
    pub fn liquify_command(&self, json: String) -> AsyncTask<SessionTask<String>> {
        self.with_session(move |s| s.liquify_command(&json))
    }
    #[napi]
    pub fn liquify_freeze_overlay(&self, params_json: String, source_path: String) -> AsyncTask<SessionTask<Option<LocalOverlayOutput>>> {
        self.with_session(move |s| {
            // Freeze pixels are already in final output space; validate metadata without warping again.
            parse_params(&params_json)?;
            Ok(s.liquify_freeze_overlay(std::path::Path::new(&source_path))?.map(|f| LocalOverlayOutput {
                width: f.width, height: f.height, rgba: f.rgba.into(), params_json: Some(params_json),
            }))
        })
    }
    #[napi]
    pub fn liquify_warp_grid(
        &self,
        max_edge: Option<u32>,
    ) -> AsyncTask<SessionTask<Option<WarpGridOutput>>> {
        self.with_session(move |s| {
            Ok(s.liquify_warp_grid(max_edge.unwrap_or(128))?
                .map(warp_grid_output))
        })
    }

    #[napi]
    pub async fn compute_warp_grid(
        &self,
        base_params_json: String,
        live_params_json: String,
        grid_w: u32,
        grid_h: u32,
    ) -> Result<Option<WarpGridOutput>> {
        let analysis = self
            .analysis_snapshot
            .read()
            .map_err(|_| napi_err("analysis snapshot lock poisoned"))?
            .clone();
        let Some(analysis) = analysis else {
            return Ok(None);
        };
        tokio::task::spawn_blocking(move || {
            let base_p = parse_params(&base_params_json)?;
            let live_p = parse_params(&live_params_json)?;
            let (width, height, data, support) = compute_warp_grid_for_analysis_with_support(
                &analysis, &base_p, &live_p, grid_w, grid_h,
            )?;
            let mut output = warp_grid_output((width, height, data));
            output.body_support = Some(support.into());
            Ok::<_, anyhow::Error>(Some(output))
        })
        .await
        .map_err(napi_err)?
        .map_err(dto::sdk_err)
    }

    #[napi]
    pub fn repair_command(&self, json: String) -> AsyncTask<SessionTask<String>> {
        self.with_session(move |s| s.repair_command(&json))
    }
    #[napi]
    pub fn ai_remove_command(&self, json: String) -> AsyncTask<SessionTask<String>> {
        self.with_session(move |s| s.ai_remove_command(&json))
    }
    #[napi]
    pub fn auto_straighten(&self, params_json: String) -> AsyncTask<SessionTask<f64>> {
        self.with_session(move |s| {
            s.auto_straighten(&legacy_recipe(
                &params_json,
                None,
                None,
                s.selected_dcp_profile(),
            )?)
        })
    }
    #[napi]
    pub fn auto_perspective(
        &self,
        params_json: String,
        mode: String,
    ) -> AsyncTask<SessionTask<String>> {
        self.with_session(move |s| {
            s.auto_perspective(
                &legacy_recipe(&params_json, None, None, s.selected_dcp_profile())?,
                &mode,
            )
        })
    }
    #[napi]
    pub fn pick_point_color(
        &self,
        nx: f64,
        ny: f64,
        params_json: String,
    ) -> AsyncTask<SessionTask<Vec<f64>>> {
        self.with_session(move |s| {
            s.pick_point_color(
                nx,
                ny,
                &legacy_recipe(&params_json, None, None, s.selected_dcp_profile())?,
            )
        })
    }

    #[napi]
    pub fn get_custom_mask_overlay(
        &self,
        document_json: String,
        slot: u32,
        params_json: String,
        source_path: Option<String>,
    ) -> AsyncTask<SessionTask<Option<LocalOverlayOutput>>> {
        self.with_session(move |s| {
            let params = parse_params(&params_json)?;
            let frame = s.custom_mask_overlay_for_params(
                &document_json,
                slot.min(7) as u8,
                &params,
                source_path.as_deref().map(std::path::Path::new),
            )?;
            Ok(frame.map(|f| LocalOverlayOutput {
                width: f.width,
                height: f.height,
                rgba: f.rgba.into(),
                params_json: Some(params_json),
            }))
        })
    }

    #[napi]
    pub fn pick_custom_mask_sample(
        &self,
        nx: f64,
        ny: f64,
        params_json: String,
    ) -> AsyncTask<SessionTask<Vec<f64>>> {
        self.with_session(move |s| {
            let params = parse_params(&params_json)?;
            let sample = s.pick_custom_mask_sample(nx, ny, &params)?;
            Ok(sample.into_iter().map(f64::from).collect())
        })
    }
}
