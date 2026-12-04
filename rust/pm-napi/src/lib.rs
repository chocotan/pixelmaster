//! Node adaptation only: all image processing is owned by pm-sdk::Session.
#![allow(clippy::too_many_arguments)]
use anyhow::anyhow;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use pm_engine::{
    dcp,
    presets::{self, EditPreset},
    project::{list_projects, remove_project, rename_project, PhotoEntry, Project},
    thumbnail,
};
use pm_sdk::{
    AdjustParams, CancellationToken, CurveBank, ExportOptions, PreviewOptions, Recipe, SdkConfig,
    Session,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
fn napi_err<E: std::fmt::Display>(err: E) -> Error {
    Error::from_reason(err.to_string())
}
fn dto<T: serde::de::DeserializeOwned>(v: impl serde::Serialize) -> anyhow::Result<T> {
    Ok(serde_json::from_value(serde_json::to_value(v)?)?)
}
fn parse_params(json: &str) -> anyhow::Result<AdjustParams> {
    if json.trim().is_empty() {
        Ok(AdjustParams::default())
    } else {
        Ok(serde_json::from_str(json)?)
    }
}
fn parse_curves(json: Option<&str>) -> anyhow::Result<CurveBank> {
    match json.filter(|s| !s.trim().is_empty()) {
        Some(s) => Ok(serde_json::from_str(s)?),
        None => Ok(Recipe::default().curves),
    }
}
fn legacy_recipe(
    params: &str,
    curves: Option<&str>,
    local: Option<&str>,
    profile: Option<PathBuf>,
) -> anyhow::Result<Recipe> {
    Ok(Recipe {
        params: parse_params(params)?,
        curves: parse_curves(curves)?,
        local_curves: local
            .filter(|s| !s.trim().is_empty())
            .map(serde_json::from_str)
            .transpose()?
            .unwrap_or_default(),
        dcp_profile_path: profile,
        ..Recipe::default()
    })
}
#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendInfo {
    pub backend: String,
    pub device_name: String,
    pub worker_path: String,
    pub ptx_target: String,
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadedPhotoInfo {
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub camera: String,
    pub camera_make: String,
    pub camera_model: String,
    pub is_raw: bool,
    pub lens: String,
    pub iso: String,
    pub aperture: String,
    pub shutter: String,
    pub focal: String,
    pub exposure_bias: f64,
    pub as_shot_wb: Option<Vec<f64>>,
    /// Analysis restored from the persistent cache for this photo, if any.
    pub ai_analysis: Option<AiAnalysisSummary>,
}

#[napi(object)]
pub struct DcpProfileDto {
    pub id: String,
    pub name: String,
    pub camera_model: String,
    pub path: String,
    pub matched: bool,
    pub dual_illuminant: bool,
    pub has_hue_sat: bool,
    pub has_look_table: bool,
    pub has_tone_curve: bool,
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AiAnalysisSummary {
    pub source_width: u32,
    pub source_height: u32,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub faces_count: u32,
    pub poses_count: u32,
    pub has_masks: bool,
    /// True when no model ran: the result came from the persistent cache.
    pub from_cache: bool,
    pub has_retouch_patches: bool,
    pub warnings: Vec<String>,
}

#[napi(object)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
    pub gpu_ms: f64,
    pub row_stride: u32,
    pub pixel_format: String,
    pub color_space: String,
    pub alpha_mode: String,
    pub hist_r: Vec<u32>,
    pub hist_g: Vec<u32>,
    pub hist_b: Vec<u32>,
    pub hist_luma: Vec<u32>,
}

#[napi(object)]
pub struct RegionOutput {
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub rgba: Buffer,
    pub gpu_ms: f64,
}

#[napi(object)]
pub struct OverlayOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
}

#[napi(object)]
pub struct WarpGridOutput {
    pub width: u32,
    pub height: u32,
    pub data: Buffer,
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportResult {
    pub out_path: String,
    pub width: u32,
    pub height: u32,
    pub ms: f64,
    pub bytes_written: f64,
}

#[napi(object)]
pub struct ProjectSummaryDto {
    pub path: String,
    pub name: String,
    pub photo_count: u32,
    pub cover_path: Option<String>,
}

#[napi(object)]
pub struct PresetDto {
    pub path: String,
    pub name: String,
    pub params_json: String,
    pub curves_json: String,
}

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
fn render_output(f: pm_sdk::RenderedFrame) -> RenderOutput {
    RenderOutput {
        width: f.width,
        height: f.height,
        rgba: Buffer::from(f.rgba),
        gpu_ms: f.gpu_ms,
        row_stride: f.width.saturating_mul(4),
        pixel_format: "rgba8".into(),
        color_space: "srgb".into(),
        alpha_mode: "straight".into(),
        hist_r: f.histogram_r,
        hist_g: f.histogram_g,
        hist_b: f.histogram_b,
        hist_luma: f.histogram_luma,
    }
}
fn region_output(f: pm_sdk::RegionFrame) -> RegionOutput {
    RegionOutput {
        origin_x: f.origin_x,
        origin_y: f.origin_y,
        width: f.width,
        height: f.height,
        full_width: f.full_width,
        full_height: f.full_height,
        rgba: Buffer::from(f.rgba),
        gpu_ms: f.gpu_ms,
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
        self.with_session(|s| dto(s.probe_backend()?)).await
    }
    #[napi]
    pub async fn load_photo(&self, path: String) -> Result<LoadedPhotoInfo> {
        self.with_session(move |s| dto(s.open(path)?)).await
    }
    #[napi]
    pub async fn analyze_current_photo(&self, force: Option<bool>) -> Result<AiAnalysisSummary> {
        self.with_session(move |s| dto(s.analyze(force.unwrap_or(false))?))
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
            dto(s.export(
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
        self.with_session(move |s| {
            Ok(s.local_overlay(mask, semantic)?.map(|f| OverlayOutput {
                width: f.width,
                height: f.height,
                rgba: Buffer::from(f.rgba),
            }))
        })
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
        self.with_session(move |s| {
            Ok(s.liquify_freeze_overlay()?.map(|f| OverlayOutput {
                width: f.width,
                height: f.height,
                rgba: Buffer::from(f.rgba),
            }))
        })
        .await
    }
    #[napi]
    pub async fn liquify_warp_grid(&self, max_edge: Option<u32>) -> Result<Option<WarpGridOutput>> {
        self.with_session(move |s| {
            Ok(s.liquify_warp_grid(max_edge.unwrap_or(128))?
                .map(|(width, height, floats)| {
                    let mut bytes = Vec::with_capacity(floats.len() * 4);
                    for v in floats {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    WarpGridOutput {
                        width,
                        height,
                        data: Buffer::from(bytes),
                    }
                }))
        })
        .await
    }
    #[napi]
    pub async fn liquify_base_frame(&self) -> Result<Option<OverlayOutput>> {
        self.with_session(move |s| {
            Ok(s.liquify_base_frame()?.map(|f| OverlayOutput {
                width: f.width,
                height: f.height,
                rgba: Buffer::from(f.rgba),
            }))
        })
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
            Ok(s.compute_warp_grid(&base_p, &live_p, grid_w, grid_h)?.map(
                |(width, height, floats)| {
                    let mut bytes = Vec::with_capacity(floats.len() * 4);
                    for v in floats {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    WarpGridOutput {
                        width,
                        height,
                        data: Buffer::from(bytes),
                    }
                },
            ))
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
            dto(s.export(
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
#[napi]
pub fn sdk_version() -> String {
    pm_sdk::SDK_VERSION.into()
}
#[napi]
pub fn default_recipe_json() -> Result<String> {
    serde_json::to_string(&Recipe::default()).map_err(napi_err)
}

#[napi]
pub fn default_adjust_params_json() -> Result<String> {
    serde_json::to_string(&AdjustParams::default()).map_err(napi_err)
}

#[napi]
pub async fn read_thumbnail_jpeg(path: String, max_edge: u32) -> Result<Buffer> {
    let bytes = tokio::task::spawn_blocking(move || thumbnail(Path::new(&path), max_edge.max(64)))
        .await
        .map_err(napi_err)?
        .map_err(napi_err)?;
    Ok(Buffer::from(bytes))
}

#[napi]
pub fn list_projects_summary() -> Result<Vec<ProjectSummaryDto>> {
    let items = list_projects().map_err(napi_err)?;
    Ok(items
        .into_iter()
        .map(|p| ProjectSummaryDto {
            path: p.path.display().to_string(),
            name: p.name,
            photo_count: p.photo_count as u32,
            cover_path: p.cover_path.map(|c| c.display().to_string()),
        })
        .collect())
}

#[napi]
pub fn create_project_file(name: String) -> Result<String> {
    let project = Project::create(&name).map_err(napi_err)?;
    let path = project
        .path
        .as_ref()
        .ok_or_else(|| napi_err("created project has no path"))?;
    Ok(path.display().to_string())
}

#[napi]
pub fn load_project_json(path: String) -> Result<String> {
    let project = Project::load(Path::new(&path)).map_err(napi_err)?;
    serde_json::to_string(&project).map_err(napi_err)
}

#[napi]
pub fn save_project_json(path: String, project_json: String) -> Result<bool> {
    let mut project: Project = serde_json::from_str(&project_json).map_err(napi_err)?;
    project.path = Some(PathBuf::from(path));
    project.save().map_err(napi_err)?;
    Ok(true)
}

#[napi]
pub fn append_photos_to_project(path: String, photo_paths: Vec<String>) -> Result<String> {
    let mut project = Project::load(Path::new(&path)).map_err(napi_err)?;
    project.append_photos(photo_paths.into_iter().map(PathBuf::from));
    project.save().map_err(napi_err)?;
    serde_json::to_string(&project).map_err(napi_err)
}

#[napi]
pub fn rename_project_file(path: String, new_name: String) -> Result<String> {
    let updated = rename_project(Path::new(&path), &new_name).map_err(napi_err)?;
    Ok(updated.display().to_string())
}

#[napi]
pub fn delete_project_file(path: String) -> Result<bool> {
    remove_project(Path::new(&path)).map_err(napi_err)?;
    Ok(true)
}

#[napi]
pub fn default_photo_entry_json(path: String) -> Result<String> {
    serde_json::to_string(&PhotoEntry::new(PathBuf::from(path))).map_err(napi_err)
}

#[napi]
pub fn list_presets_all() -> Result<Vec<PresetDto>> {
    let items = presets::list().map_err(napi_err)?;
    Ok(items
        .into_iter()
        .map(|(path, preset)| {
            let params_json = serde_json::to_string(&preset.adjustments).unwrap_or_default();
            let curves_json = serde_json::to_string(&preset.curves).unwrap_or_default();
            PresetDto {
                path: path.display().to_string(),
                name: preset.name,
                params_json,
                curves_json,
            }
        })
        .collect())
}

#[napi]
pub fn save_preset_file(
    name: String,
    params_json: String,
    curves_json: Option<String>,
) -> Result<PresetDto> {
    let params = parse_params(&params_json).map_err(napi_err)?;
    let curves = parse_curves(curves_json.as_deref()).map_err(napi_err)?;
    let preset = EditPreset::capture(name.clone(), params, curves).map_err(napi_err)?;
    let safe_name: String = name
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            other => other,
        })
        .collect();
    let dir = presets::directory();
    fs::create_dir_all(&dir).map_err(napi_err)?;
    let path = dir.join(format!(
        "{}.pmpreset",
        if safe_name.is_empty() {
            "preset"
        } else {
            &safe_name
        }
    ));
    preset.save(&path).map_err(napi_err)?;
    Ok(PresetDto {
        path: path.display().to_string(),
        name: preset.name,
        params_json: serde_json::to_string(&preset.adjustments).map_err(napi_err)?,
        curves_json: serde_json::to_string(&preset.curves).map_err(napi_err)?,
    })
}

#[napi]
pub fn apply_preset_file(preset_path: String, current_params_json: String) -> Result<PresetDto> {
    let current = parse_params(&current_params_json).map_err(napi_err)?;
    let preset = EditPreset::load(Path::new(&preset_path)).map_err(napi_err)?;
    let (next_params, next_curves) = preset.apply(current).map_err(napi_err)?;
    Ok(PresetDto {
        path: preset_path,
        name: preset.name,
        params_json: serde_json::to_string(&next_params).map_err(napi_err)?,
        curves_json: serde_json::to_string(&next_curves).map_err(napi_err)?,
    })
}

#[napi]
pub fn delete_preset_file(preset_path: String) -> Result<bool> {
    fs::remove_file(Path::new(&preset_path)).map_err(napi_err)?;
    Ok(true)
}

fn config_root_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("pixelmaster");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".config").join("pixelmaster");
        }
    }
    std::env::current_dir()
        .unwrap_or_default()
        .join(".pixelmaster")
}

fn default_dcp_dir() -> PathBuf {
    config_root_dir().join("profiles")
}

fn dcp_dirs_config_file() -> PathBuf {
    config_root_dir().join("profile-dirs.json")
}

fn read_extra_dcp_dirs() -> Vec<PathBuf> {
    let cfg = dcp_dirs_config_file();
    let Ok(raw) = fs::read_to_string(&cfg) else {
        return Vec::new();
    };
    let Ok(list) = serde_json::from_str::<Vec<String>>(&raw) else {
        return Vec::new();
    };
    list.into_iter()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .collect()
}

fn write_extra_dcp_dirs(dirs: &[PathBuf]) -> anyhow::Result<()> {
    let cfg = dcp_dirs_config_file();
    if let Some(parent) = cfg.parent() {
        fs::create_dir_all(parent)?;
    }
    let list: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
    fs::write(&cfg, serde_json::to_string_pretty(&list)?)?;
    Ok(())
}

fn all_dcp_search_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![default_dcp_dir()];
    if let Ok(env_dirs) = std::env::var("PM_DCP_DIRS") {
        for part in env_dirs.split(':') {
            if !part.trim().is_empty() {
                dirs.push(PathBuf::from(part.trim()));
            }
        }
    }
    for extra in read_extra_dcp_dirs() {
        if !dirs.contains(&extra) {
            dirs.push(extra);
        }
    }
    dirs
}

#[napi]
pub fn list_dcp_profile_dirs() -> Vec<String> {
    all_dcp_search_dirs()
        .into_iter()
        .map(|p| p.display().to_string())
        .collect()
}

#[napi]
pub fn add_dcp_profile_dir(dir: String) -> Result<Vec<String>> {
    let p = PathBuf::from(dir.trim());
    if !p.is_dir() {
        return Err(napi_err(anyhow!("目录不存在: {}", p.display())));
    }
    let canon = fs::canonicalize(&p).unwrap_or(p);
    let mut extras = read_extra_dcp_dirs();
    if !extras.contains(&canon) && canon != default_dcp_dir() {
        extras.push(canon);
        write_extra_dcp_dirs(&extras).map_err(napi_err)?;
    }
    Ok(list_dcp_profile_dirs())
}

#[napi]
pub fn remove_dcp_profile_dir(dir: String) -> Result<Vec<String>> {
    let target = PathBuf::from(dir.trim());
    let mut extras = read_extra_dcp_dirs();
    extras.retain(|p| p != &target);
    write_extra_dcp_dirs(&extras).map_err(napi_err)?;
    Ok(list_dcp_profile_dirs())
}

#[napi]
pub fn import_dcp_profile_files(paths: Vec<String>) -> Result<Vec<DcpProfileDto>> {
    let dest_dir = default_dcp_dir();
    fs::create_dir_all(&dest_dir).map_err(napi_err)?;
    let mut imported = Vec::new();
    for raw_path in paths {
        let src = PathBuf::from(&raw_path);
        let prof = dcp::load_dcp(&src).map_err(napi_err)?;
        let fname = src
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("profile.dcp");
        let dst = dest_dir.join(fname);
        if fs::canonicalize(&src).ok() != fs::canonicalize(&dst).ok() {
            fs::copy(&src, &dst).map_err(napi_err)?;
        }
        let canon = fs::canonicalize(&dst).unwrap_or(dst);
        let path_str = canon.display().to_string();
        imported.push(DcpProfileDto {
            id: format!("dcp:{path_str}"),
            name: prof.name,
            camera_model: prof.camera_model,
            path: path_str,
            matched: false,
            dual_illuminant: prof.color_matrix[1].is_some() || prof.forward_matrix[1].is_some(),
            has_hue_sat: prof.hue_sat_map[0].is_some(),
            has_look_table: prof.look_table.is_some(),
            has_tone_curve: prof.tone_curve.is_some(),
        });
    }
    Ok(imported)
}

#[napi]
pub fn list_dcp_profiles(
    camera_make: Option<String>,
    camera_model: Option<String>,
) -> Result<Vec<DcpProfileDto>> {
    let dirs = all_dcp_search_dirs();
    let make = camera_make.unwrap_or_default();
    let model = camera_model.unwrap_or_default();
    let items = dcp::scan_dcp_directories(&dirs, &make, &model);
    Ok(items
        .into_iter()
        .map(|it| DcpProfileDto {
            id: it.id,
            name: it.name,
            camera_model: it.camera_model,
            path: it.path,
            matched: it.matched,
            dual_illuminant: it.dual_illuminant,
            has_hue_sat: it.has_hue_sat,
            has_look_table: it.has_look_table,
            has_tone_curve: it.has_tone_curve,
        })
        .collect())
}
