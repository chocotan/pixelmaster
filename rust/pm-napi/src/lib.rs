//! Node adaptation only: all image processing is owned by pm-sdk::Session.
#![allow(clippy::too_many_arguments)]

mod dto;
mod project_fs;

pub use dto::{
    AiAnalysisSummary, BackendInfo, DcpProfileDto, ExportResult, LoadedPhotoInfo, OverlayOutput,
    PresetDto, ProjectSummaryDto, RegionOutput, RenderOutput, WarpGridOutput,
};
pub use project_fs::*;

use anyhow::anyhow;
use dto::{
    dto as convert_dto, legacy_recipe, napi_err, overlay_output, parse_params, region_output,
    render_output, warp_grid_output,
};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use pm_sdk::{CancellationToken, ExportOptions, PreviewOptions, SdkConfig, Session};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[napi]
pub struct PixelMasterBridge {
    state: Arc<Mutex<Session>>,
    cancel: CancellationToken,
}

impl PixelMasterBridge {
    async fn with_session<T: Send + 'static>(
        &self,
        op: impl FnOnce(&mut Session) -> anyhow::Result<T> + Send + 'static,
    ) -> Result<T> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || {
            let mut session = state
                .lock()
                .map_err(|_| anyhow!("SDK session lock poisoned"))?;
            op(&mut session)
        })
        .await
        .map_err(napi_err)?
        .map_err(|error| napi_err(format!("{error:#}")))
    }
}

#[napi]
impl PixelMasterBridge {
    #[napi(constructor)]
    pub fn new(config_json: Option<String>) -> Result<Self> {
        let config = match config_json {
            Some(json) => serde_json::from_str::<SdkConfig>(&json).map_err(napi_err)?,
            None => SdkConfig::from_environment(),
        };
        let session = Session::new(config).map_err(napi_err)?;
        let cancel = session.cancellation_token();
        Ok(Self {
            state: Arc::new(Mutex::new(session)),
            cancel,
        })
    }

    #[napi]
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    #[napi]
    pub fn reset_cancellation(&self) {
        self.cancel.reset();
    }

    #[napi]
    pub async fn close(&self) -> Result<bool> {
        self.with_session(|s| {
            s.close();
            Ok(true)
        })
        .await
    }

    #[napi]
    pub async fn capabilities_json(&self) -> Result<String> {
        self.with_session(|s| Ok(serde_json::to_string(&s.capabilities())?))
            .await
    }

    #[napi]
    pub async fn probe_backend(&self) -> Result<BackendInfo> {
        self.with_session(|s| convert_dto(s.probe_backend()?)).await
    }

    #[napi]
    pub async fn load_photo(&self, path: String) -> Result<LoadedPhotoInfo> {
        self.with_session(move |s| convert_dto(s.open(path)?)).await
    }

    #[napi]
    pub async fn analyze_current_photo(&self, force: Option<bool>) -> Result<AiAnalysisSummary> {
        self.with_session(move |s| convert_dto(s.analyze(force.unwrap_or(false))?))
            .await
    }

    #[napi]
    pub async fn set_dcp_profile(&self, path: Option<String>, amount: f64) -> Result<bool> {
        self.with_session(move |s| s.set_dcp_profile(path.as_deref().map(Path::new), amount as f32))
            .await
    }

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
    ) -> Result<RenderOutput> {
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
        .await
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
    ) -> Result<RegionOutput> {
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
        .await
    }

    #[napi]
    pub async fn render_recipe(
        &self,
        recipe_json: String,
        options_json: Option<String>,
    ) -> Result<RenderOutput> {
        self.with_session(move |s| {
            let recipe = serde_json::from_str(&recipe_json)?;
            let options = options_json
                .as_deref()
                .map(serde_json::from_str)
                .transpose()?
                .unwrap_or_default();
            Ok(render_output(s.render_preview(&recipe, options)?))
        })
        .await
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
        .await
    }

    #[napi]
    pub async fn export_recipe(
        &self,
        recipe_json: String,
        options_json: String,
    ) -> Result<ExportResult> {
        self.with_session(move |s| {
            convert_dto(s.export(
                &serde_json::from_str(&recipe_json)?,
                serde_json::from_str(&options_json)?,
            )?)
        })
        .await
    }

    #[napi]
    pub async fn get_local_overlay(
        &self,
        mask: u32,
        semantic: u32,
    ) -> Result<Option<OverlayOutput>> {
        self.with_session(move |s| Ok(s.local_overlay(mask, semantic)?.map(overlay_output)))
            .await
    }

    #[napi]
    pub async fn apply_custom_masks(
        &self,
        document_json: String,
        crop_json: Option<String>,
    ) -> Result<bool> {
        self.with_session(move |s| s.apply_custom_masks(&document_json, crop_json.as_deref()))
            .await
    }

    #[napi]
    pub async fn apply_remove_operation(&self, json: String) -> Result<u32> {
        self.with_session(move |s| Ok(s.apply_remove_operation(&json)? as u32))
            .await
    }

    #[napi]
    pub async fn liquify_command(&self, json: String) -> Result<String> {
        self.with_session(move |s| s.liquify_command(&json)).await
    }

    #[napi]
    pub async fn liquify_freeze_overlay(&self) -> Result<Option<OverlayOutput>> {
        self.with_session(move |s| Ok(s.liquify_freeze_overlay()?.map(overlay_output)))
            .await
    }

    #[napi]
    pub async fn liquify_warp_grid(&self, max_edge: Option<u32>) -> Result<Option<WarpGridOutput>> {
        self.with_session(move |s| {
            Ok(s.liquify_warp_grid(max_edge.unwrap_or(128))?
                .map(warp_grid_output))
        })
        .await
    }

    #[napi]
    pub async fn liquify_base_frame(&self) -> Result<Option<OverlayOutput>> {
        self.with_session(move |s| Ok(s.liquify_base_frame()?.map(overlay_output)))
            .await
    }

    #[napi]
    pub async fn compute_warp_grid(
        &self,
        base_params_json: String,
        live_params_json: String,
        grid_w: u32,
        grid_h: u32,
    ) -> Result<Option<WarpGridOutput>> {
        self.with_session(move |s| {
            let base_p = parse_params(&base_params_json)?;
            let live_p = parse_params(&live_params_json)?;
            Ok(s.compute_warp_grid(&base_p, &live_p, grid_w, grid_h)?
                .map(warp_grid_output))
        })
        .await
    }

    #[napi]
    pub async fn repair_command(&self, json: String) -> Result<String> {
        self.with_session(move |s| s.repair_command(&json)).await
    }

    #[napi]
    pub async fn ai_remove_command(&self, json: String) -> Result<String> {
        self.with_session(move |s| s.ai_remove_command(&json)).await
    }

    #[napi]
    pub async fn auto_straighten(&self, params_json: String) -> Result<f64> {
        self.with_session(move |s| {
            s.auto_straighten(&legacy_recipe(
                &params_json,
                None,
                None,
                s.selected_dcp_profile(),
            )?)
        })
        .await
    }

    #[napi]
    pub async fn auto_perspective(&self, params_json: String, mode: String) -> Result<String> {
        self.with_session(move |s| {
            s.auto_perspective(
                &legacy_recipe(&params_json, None, None, s.selected_dcp_profile())?,
                &mode,
            )
        })
        .await
    }

    #[napi]
    pub async fn pick_point_color(
        &self,
        nx: f64,
        ny: f64,
        params_json: String,
    ) -> Result<Vec<f64>> {
        self.with_session(move |s| {
            s.pick_point_color(
                nx,
                ny,
                &legacy_recipe(&params_json, None, None, s.selected_dcp_profile())?,
            )
        })
        .await
    }

    #[napi]
    pub async fn export_photo(
        &self,
        out_path: String,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        format: String,
        quality: u32,
        dcp_profile_path: Option<String>,
    ) -> Result<ExportResult> {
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
        .await
    }
}
