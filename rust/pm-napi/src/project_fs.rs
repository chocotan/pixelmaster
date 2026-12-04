use crate::dto::{
    napi_err, parse_curves, parse_params, DcpProfileDto, PresetDto, ProjectSummaryDto,
};
use anyhow::anyhow;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use pm_engine::{
    dcp,
    presets::{self, EditPreset},
    project::{list_projects, remove_project, rename_project, PhotoEntry, Project},
    thumbnail,
};
use pm_sdk::{AdjustParams, Recipe};
use std::{
    fs,
    path::{Path, PathBuf},
};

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
