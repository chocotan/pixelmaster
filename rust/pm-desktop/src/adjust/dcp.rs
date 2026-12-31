use crate::widgets::{at, button, Look};
use anyhow::{ensure, Context, Result};
use egui::{Id, Ui};
use pm_engine::{dcp, project::PhotoEntry};
use pm_sdk::LoadedPhotoInfo;
use rfd::FileDialog;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Clone)]
enum Scan {
    Running,
    Ready(Arc<[dcp::DcpProfileInfo]>),
    Error(String),
}

#[derive(Clone)]
enum OpenSourceScan {
    Running,
    Ready(Arc<[dcp::DcpProfileInfo]>),
}

fn default_dcp_cache() -> &'static Mutex<HashMap<(String, String), OpenSourceScan>> {
    static CACHE: OnceLock<Mutex<HashMap<(String, String), OpenSourceScan>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn persisted_dirs_config_path() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir).join("pixelmaster").join("dcp_dirs.json"));
    }
    if cfg!(target_os = "windows") {
        if let Some(dir) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(dir).join("pixelmaster").join("dcp_dirs.json"));
        }
    }
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    let base = if cfg!(target_os = "macos") {
        PathBuf::from(home).join("Library").join("Application Support")
    } else {
        PathBuf::from(home).join(".config")
    };
    Some(base.join("pixelmaster").join("dcp_dirs.json"))
}

fn persisted_dcp_dirs() -> &'static Mutex<Vec<PathBuf>> {
    static DIRS: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();
    DIRS.get_or_init(|| {
        let loaded = persisted_dirs_config_path()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice::<Vec<PathBuf>>(&bytes).ok())
            .unwrap_or_default()
            .into_iter()
            .filter(|p| p.is_dir())
            .collect();
        Mutex::new(loaded)
    })
}

fn remember_dcp_dir(dir: &Path) {
    let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let snapshot = {
        let mut guard = persisted_dcp_dirs()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|p| p != &canonical && p.is_dir());
        guard.insert(0, canonical);
        guard.truncate(16);
        guard.clone()
    };
    if let Some(cfg_path) = persisted_dirs_config_path() {
        if let Some(parent) = cfg_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_vec_pretty(&snapshot) {
            let _ = std::fs::write(cfg_path, json);
        }
    }
}

fn poll_open_source_profiles(ui: &Ui, info: &LoadedPhotoInfo) -> Option<Arc<[dcp::DcpProfileInfo]>> {
    let make = info.camera_make.trim();
    let model = info.camera_model.trim();
    if model.is_empty() {
        return None;
    }
    let key = (make.to_owned(), model.to_owned());
    let mut guard = default_dcp_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match guard.get(&key) {
        Some(OpenSourceScan::Ready(profiles)) => return Some(Arc::clone(profiles)),
        Some(OpenSourceScan::Running) => return None,
        None => {
            guard.insert(key.clone(), OpenSourceScan::Running);
        }
    }
    drop(guard);

    let ctx = ui.ctx().clone();
    let make_owned = key.0.clone();
    let model_owned = key.1.clone();
    let worker = std::thread::Builder::new()
        .name("pm-dcp-default".into())
        .spawn(move || {
            let mut profiles = dcp::scan_default_dcp_profiles(&make_owned, &model_owned);
            profiles.retain(|p| p.matched);
            let ready: Arc<[dcp::DcpProfileInfo]> = profiles.into();
            default_dcp_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((make_owned, model_owned), OpenSourceScan::Ready(ready));
            ctx.request_repaint();
        });
    if worker.is_err() {
        default_dcp_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, OpenSourceScan::Ready(Arc::from([])));
    }
    None
}

fn auto_poll_persisted_dirs(ui: &Ui, scan_id: Id, info: &LoadedPhotoInfo) {
    let dirs = persisted_dcp_dirs()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if dirs.is_empty() {
        return;
    }
    let make = info.camera_make.clone();
    let model = info.camera_model.clone();
    let ctx = ui.ctx().clone();
    ui.data_mut(|d| d.insert_temp(scan_id, Scan::Running));
    let worker = std::thread::Builder::new()
        .name("pm-dcp-saved-dirs".into())
        .spawn(move || {
            let mut profiles = dcp::scan_dcp_directories(&dirs, &make, &model);
            profiles.retain(|p| {
                p.matched || model.trim().is_empty() || p.camera_model.trim().is_empty()
            });
            let result = Scan::Ready(profiles.into());
            ctx.data_mut(|d| d.insert_temp(scan_id, result));
            ctx.request_repaint();
        });
    if worker.is_err() {
        ui.data_mut(|d| d.insert_temp(scan_id, Scan::Ready(Arc::from([]))));
    }
}

fn scan(ui: &Ui, id: Id, info: &LoadedPhotoInfo) {
    let Some(dir) = FileDialog::new()
        .set_title(crate::i18n::tr("扫描 DCP 目录"))
        .pick_folder()
    else {
        return;
    };
    let make = info.camera_make.clone();
    let model = info.camera_model.clone();
    let ctx = ui.ctx().clone();
    ui.data_mut(|d| d.insert_temp(id, Scan::Running));
    let worker = std::thread::Builder::new()
        .name("pm-dcp-scan".into())
        .spawn(move || {
            let all_found = dcp::scan_dcp_directories(std::slice::from_ref(&dir), &make, &model);
            if !all_found.is_empty() {
                remember_dcp_dir(&dir);
            }
            let dirs = persisted_dcp_dirs()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let mut profiles = if dirs.len() > 1 {
                dcp::scan_dcp_directories(&dirs, &make, &model)
            } else {
                all_found.clone()
            };
            let result = if all_found.is_empty() {
                Scan::Error(crate::i18n::tr("所选目录中没有可读取的 DCP 文件").into())
            } else {
                profiles.retain(|p| {
                    p.matched || model.trim().is_empty() || p.camera_model.trim().is_empty()
                });
                if profiles.is_empty() {
                    Scan::Error(if crate::i18n::is_en() {
                        format!("Folder remembered, but no DCP matches {model}")
                    } else {
                        format!("目录已记忆，但暂无与 {model} 匹配的 DCP")
                    })
                } else {
                    Scan::Ready(profiles.into())
                }
            };
            ctx.data_mut(|d| d.insert_temp(id, result));
            ctx.request_repaint();
        });
    if let Err(err) = worker {
        ui.data_mut(|d| {
            d.insert_temp(
                id,
                Scan::Error(if crate::i18n::is_en() {
                    format!("Failed to start scan: {err}")
                } else {
                    format!("无法启动扫描：{err}")
                }),
            )
        });
    }
}

fn format_dcp_tags(p: &dcp::DcpProfileInfo) -> String {
    let mut tags = Vec::with_capacity(4);
    if p.triple_illuminant {
        tags.push(crate::i18n::tr("三光源"));
    } else if p.dual_illuminant {
        tags.push(crate::i18n::tr("双光源"));
    }
    if p.has_hue_sat || p.has_look_table {
        tags.push("LUT");
    }
    if p.has_tone_curve {
        tags.push(crate::i18n::tr("曲线"));
    }
    tags.join("·")
}

fn origin_badge(path: &str) -> &'static str {
    match dcp::classify_dcp_origin(Path::new(path)) {
        dcp::DcpSourceOrigin::UserDropIn => crate::i18n::tr("本地"),
        dcp::DcpSourceOrigin::SystemCameraRaw => crate::i18n::tr("系统"),
        dcp::DcpSourceOrigin::OpenSource => crate::i18n::tr("开源"),
    }
}

fn refresh_dcp_discovery(ui: &Ui, scan_id: Id, info: &LoadedPhotoInfo) {
    let key = (
        info.camera_make.trim().to_owned(),
        info.camera_model.trim().to_owned(),
    );
    default_dcp_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&key);
    ui.ctx().data_mut(|d| d.remove::<Scan>(scan_id));
    ui.ctx().request_repaint();
}

fn short_user_dcp_hint() -> String {
    #[cfg(target_os = "windows")]
    {
        "%APPDATA%\\pixelmaster\\dcp\\".to_owned()
    }
    #[cfg(target_os = "macos")]
    {
        "~/Library/Application Support/pixelmaster/dcp/".to_owned()
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        "~/.config/pixelmaster/dcp/".to_owned()
    }
}

fn format_dcp_label(p: &dcp::DcpProfileInfo, suffix: Option<&str>) -> String {
    let caps = format_dcp_tags(p);
    match (suffix, caps.is_empty()) {
        (Some(s), false) => format!("{} · {s} ({caps})", p.name),
        (Some(s), true) => format!("{} · {s}", p.name),
        (None, false) => format!("{} ({caps})", p.name),
        (None, true) => p.name.clone(),
    }
}

fn truncate_display_cols(text: &str, max_cols: usize) -> String {
    let mut cols = 0usize;
    let mut out = String::new();
    for ch in text.chars() {
        let w = if ch.is_ascii() { 1 } else { 2 };
        if cols + w > max_cols {
            out.push('…');
            return out;
        }
        cols += w;
        out.push(ch);
    }
    out
}

fn format_dcp_hover(p: &dcp::DcpProfileInfo) -> String {
    let caps = format_dcp_tags(p);
    let model = if p.camera_model.trim().is_empty() {
        crate::i18n::tr("通用机型")
    } else {
        p.camera_model.trim()
    };
    if caps.is_empty() {
        if crate::i18n::is_en() {
            format!("{}\nCamera: {model}\nPath: {}", p.name, p.path)
        } else {
            format!("{}\n机型：{model}\n路径：{}", p.name, p.path)
        }
    } else if crate::i18n::is_en() {
        format!(
            "{}\nCamera: {model} · Features: {caps}\nPath: {}",
            p.name, p.path
        )
    } else {
        format!(
            "{}\n机型：{model} · 特性：{caps}\n路径：{}",
            p.name, p.path
        )
    }
}

// A scanned file may have changed before selection. Validate before modifying the photo.
fn validated_path<'a>(path: &'a Path, info: &LoadedPhotoInfo) -> Result<&'a str> {
    ensure!(path.is_file(), "{}", crate::i18n::tr("DCP 文件不存在或不可访问"));
    let name = path
        .to_str()
        .context(crate::i18n::tr("DCP 路径不是 UTF-8，无法保存到工程"))?;
    let profile = dcp::load_dcp(path)?;
    ensure!(
        profile.camera_model.trim().is_empty()
            || info.camera_model.trim().is_empty()
            || dcp::camera_model_matches(
                &profile.camera_model,
                &info.camera_make,
                &info.camera_model
            ),
        "{}",
        if crate::i18n::is_en() {
            format!(
                "DCP is for {}, which does not match current camera {}",
                profile.camera_model, info.camera_model
            )
        } else {
            format!(
                "DCP 适用于 {}，与当前相机 {} 不匹配",
                profile.camera_model, info.camera_model
            )
        }
    );
    Ok(name)
}

pub(super) fn picker(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
    presets: &[&str],
) -> bool {
    let scan_id = Id::new(("dcp-scan", &info.camera_make, &info.camera_model));
    let mut catalog = ui.data(|d| d.get_temp::<Scan>(scan_id));
    if catalog.is_none() {
        auto_poll_persisted_dirs(ui, scan_id, info);
        catalog = ui.data(|d| d.get_temp::<Scan>(scan_id));
    }
    // Always keep open-source matched profiles available, even if a manual folder scan errored.
    let open_source = poll_open_source_profiles(ui, info);

    let current = photo.dcp_profile_path();
    let error_id = ui.make_persistent_id(("dcp-error", current));
    let preset = photo.params.profile_id as usize;
    let manual_ready = match &catalog {
        Some(Scan::Ready(profiles)) => Some(profiles.as_ref()),
        _ => None,
    };

    let selected = current
        .and_then(|path| {
            manual_ready
                .and_then(|list| list.iter().find(|p| p.path == path))
                .map(|p| format_dcp_label(p, None))
                .or_else(|| {
                    open_source
                        .as_ref()
                        .and_then(|list| list.iter().find(|p| p.path == path))
                        .map(|p| format_dcp_label(p, Some(origin_badge(&p.path))))
                })
                .or_else(|| Path::new(path).file_name()?.to_str().map(str::to_owned))
        })
        .unwrap_or_else(|| {
            crate::i18n::tr_str(presets.get(preset).copied().unwrap_or_default()).into_owned()
        });

    let mut builtin = None;
    let mut file = None;
    let selected_label = selected.clone();
    let menu = egui::ComboBox::from_id_salt("raw-profile")
        .width(ui.available_width())
        .selected_text(selected)
        .truncate()
        .show_ui(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
            for (i, &name) in presets.iter().enumerate() {
                if ui
                    .selectable_label(current.is_none() && i == preset, crate::i18n::tr_str(name).as_ref())
                    .clicked()
                {
                    builtin = Some(i as f32);
                }
            }
            if let Some(profiles) = manual_ready.filter(|list| !list.is_empty()) {
                ui.separator();
                for p in profiles {
                    let suffix = (!p.matched).then_some(crate::i18n::tr("机型未确认"));
                    let label = format_dcp_label(p, suffix);
                    if ui
                        .selectable_label(current == Some(p.path.as_str()), label)
                        .on_hover_text(format_dcp_hover(p))
                        .clicked()
                    {
                        file = Some(Path::new(&p.path).to_owned());
                    }
                }
            }
            if let Some(open_profiles) = &open_source {
                let mut shown_sep = false;
                for p in open_profiles.iter() {
                    if manual_ready.is_some_and(|list| list.iter().any(|m| m.path == p.path)) {
                        continue;
                    }
                    if !shown_sep {
                        ui.separator();
                        shown_sep = true;
                    }
                    let label = format_dcp_label(p, Some(origin_badge(&p.path)));
                    if ui
                        .selectable_label(current == Some(p.path.as_str()), label)
                        .on_hover_text(format_dcp_hover(p))
                        .clicked()
                    {
                        file = Some(Path::new(&p.path).to_owned());
                    }
                }
            }
        });
    menu.response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::ComboBox,
            ui.is_enabled(),
            selected_label.clone(),
        )
    });
    if let Some(path) = current {
        menu.response.on_hover_text(path);
    }

    let bar = super::widgets::row(ui, 26.);
    let width = (bar.width() - 12.) / 3.;
    let mut action = |i: f32, icon, label, hint, enabled| {
        let rect = at(bar, i * (width + 6.), 0., width, bar.height());
        let look = if enabled { Look::Box } else { Look::Off };
        button(ui, rect, icon, label, hint, look).clicked()
    };
    if action(0., "file-up", "导入 DCP", "选择本机 DCP 文件", true) {
        file = FileDialog::new()
            .set_title(crate::i18n::tr("导入相机配置文件"))
            .add_filter(crate::i18n::tr("DNG 相机配置文件"), &["dcp", "DCP"])
            .pick_file();
    }
    let busy = matches!(catalog, Some(Scan::Running));
    let scan_clicked = action(
        1.,
        "folder-open",
        if busy { "扫描中…" } else { "扫描目录" },
        "扫描并记忆本机目录及其子目录中的 DCP",
        !busy,
    );
    if action(
        2.,
        "x",
        "清除 DCP",
        "移除当前照片的 DCP，恢复内置配置文件",
        current.is_some(),
    ) {
        builtin = Some(0.);
    }
    if scan_clicked {
        scan(ui, scan_id, info);
    }

    // 1-click recommended matched camera DCP shortcut when still on built-in matrix profile 0.
    let recommended = (current.is_none() && photo.params.profile_id == 0.0)
        .then(|| {
            manual_ready
                .and_then(|list| list.iter().find(|p| p.matched))
                .or_else(|| {
                    open_source
                        .as_ref()
                        .and_then(|list| list.iter().find(|p| p.matched))
                })
        })
        .flatten();
    if let Some(rec) = recommended {
        let rec_bar = super::widgets::row(ui, 25.);
        let short_name = truncate_display_cols(&rec.name, 16);
        let rec_label = if crate::i18n::is_en() {
            format!("Apply matched DCP: {short_name}")
        } else {
            format!("应用相机匹配 DCP：{short_name}")
        };
        if button(
            ui,
            rec_bar,
            "sparkles",
            &rec_label,
            &format_dcp_hover(rec),
            Look::Box,
        )
        .clicked()
        {
            file = Some(Path::new(&rec.path).to_owned());
        }
    }

    let selection = match file.as_deref() {
        None => builtin.map(|id| (id, None)),
        Some(path) => match validated_path(path, info) {
            Ok(path) => Some((0., Some(path))),
            Err(err) => {
                ui.data_mut(|d| {
                    d.insert_temp(
                        error_id,
                        if crate::i18n::is_en() {
                            format!("Failed to load DCP: {err:#}")
                        } else {
                            format!("DCP 加载失败：{err:#}")
                        },
                    )
                });
                None
            }
        },
    };
    if let Some((id, path)) = selection {
        ui.data_mut(|d| d.remove::<String>(error_id));
        let changed = photo.set_dcp_profile_path(path) || photo.params.profile_id != id;
        photo.params.profile_id = id;
        return changed;
    }
    if let Some(error) = ui.data(|d| d.get_temp::<String>(error_id)) {
        ui.colored_label(ui.visuals().error_fg_color, error);
    }
    let auto_count = open_source.as_ref().map_or(0, |p| p.len());
    let local_count = open_source.as_ref().map_or(0, |list| {
        list.iter()
            .filter(|p| {
                dcp::classify_dcp_origin(Path::new(&p.path)) != dcp::DcpSourceOrigin::OpenSource
            })
            .count()
    });
    let status_row = super::widgets::row(ui, 22.);
    let refresh_w = if crate::i18n::is_en() { 68. } else { 54. };
    let refresh_rect = at(
        status_row,
        (status_row.width() - refresh_w).max(0.),
        0.,
        refresh_w,
        status_row.height(),
    );
    let status_text = match &catalog {
        Some(Scan::Ready(profiles)) if !profiles.is_empty() => {
            if auto_count > 0 {
                if crate::i18n::is_en() {
                    format!("{} folder · {} auto-matched", profiles.len(), auto_count)
                } else {
                    format!("目录 {} 个 · 自动匹配 {} 个", profiles.len(), auto_count)
                }
            } else if crate::i18n::is_en() {
                format!("Folder DCPs available: {}", profiles.len())
            } else {
                format!("可选目录 DCP：{} 个", profiles.len())
            }
        }
        Some(Scan::Running) => crate::i18n::tr("正在扫描已保存的 DCP 目录…").to_owned(),
        _ => {
            if local_count > 0 {
                if crate::i18n::is_en() {
                    format!("Auto-matched DCPs: {auto_count} ({local_count} local)")
                } else {
                    format!("自动匹配 DCP：{auto_count} 个（本地 {local_count}）")
                }
            } else if auto_count > 0 {
                if crate::i18n::is_en() {
                    format!("Auto-matched DCPs: {auto_count}")
                } else {
                    format!("自动匹配 DCP：{auto_count} 个")
                }
            } else if crate::i18n::is_en() {
                format!("Auto-dir: {}", short_user_dcp_hint())
            } else {
                format!("自动目录：{}", short_user_dcp_hint())
            }
        }
    };
    let palette = super::widgets::Palette::get(ui.ctx());
    let text_clip = egui::Rect::from_min_max(
        status_row.min,
        egui::pos2((refresh_rect.left() - 6.).max(status_row.left()), status_row.bottom()),
    );
    ui.painter().with_clip_rect(text_clip).text(
        status_row.left_center(),
        egui::Align2::LEFT_CENTER,
        status_text,
        egui::FontId::proportional(11.),
        palette.subtle,
    );
    if button(
        ui,
        refresh_rect,
        "rotate-ccw",
        "刷新",
        "刷新本机与自动发现的 DCP 目录",
        Look::Box,
    )
    .clicked()
    {
        refresh_dcp_discovery(ui, scan_id, info);
    }
    if let Some(Scan::Error(error)) = catalog {
        ui.colored_label(ui.visuals().warn_fg_color, error);
    } else if auto_count == 0 && manual_ready.is_none_or(|l| l.is_empty()) {
        let drop_hint = if crate::i18n::is_en() {
            format!(
                "Drop .dcp files in {} or standard CameraRaw / RawTherapee folders and click Refresh.",
                short_user_dcp_hint()
            )
        } else {
            format!(
                "将 .dcp 放入 {} 或 CameraRaw / RawTherapee 标准目录后点击刷新即可自动匹配。",
                short_user_dcp_hint()
            )
        };
        ui.weak(drop_hint);
    }
    false
}
