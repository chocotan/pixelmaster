use super::*;

#[napi]
impl PixelMasterBridge {
    #[napi]
    pub fn get_local_overlay(
        &self,
        mask: u32,
        semantic: u32,
    ) -> AsyncTask<SessionTask<Option<OverlayOutput>>> {
        self.with_session(move |s| Ok(s.local_overlay(mask, semantic)?.map(overlay_output)))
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
    pub fn liquify_freeze_overlay(&self) -> AsyncTask<SessionTask<Option<OverlayOutput>>> {
        self.with_session(move |s| Ok(s.liquify_freeze_overlay()?.map(overlay_output)))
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
    pub fn liquify_base_frame(&self) -> AsyncTask<SessionTask<Option<OverlayOutput>>> {
        self.with_session(move |s| Ok(s.liquify_base_frame()?.map(overlay_output)))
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
            let grid = compute_warp_grid_for_analysis(&analysis, &base_p, &live_p, grid_w, grid_h)?;
            Ok::<_, anyhow::Error>(Some(warp_grid_output(grid)))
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
}
