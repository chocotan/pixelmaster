use crate::widgets::{at, button, Look};
use anyhow::{ensure, Context, Result};
use egui::{Id, Ui};
use pm_engine::{dcp, project::PhotoEntry};
use pm_sdk::LoadedPhotoInfo;
use rfd::FileDialog;
use std::{
    collections::HashMap,
    path::Path,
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

fn scan(ui: &Ui, id: Id, info: &LoadedPhotoInfo) {
    let Some(dir) = FileDialog::new().set_title("扫描 DCP 目录").pick_folder() else {
        return;
    };
    let make = info.camera_make.clone();
    let model = info.camera_model.clone();
    let ctx = ui.ctx().clone();
    ui.data_mut(|d| d.insert_temp(id, Scan::Running));
    let worker = std::thread::Builder::new()
        .name("pm-dcp-scan".into())
        .spawn(move || {
            let mut profiles = dcp::scan_dcp_directories(&[dir], &make, &model);
            let result = if profiles.is_empty() {
                Scan::Error("目录中没有可读取的 DCP 文件".into())
            } else {
                profiles.retain(|p| {
                    p.matched || model.trim().is_empty() || p.camera_model.trim().is_empty()
                });
                if profiles.is_empty() {
                    Scan::Error(format!("没有与 {model} 匹配的 DCP"))
                } else {
                    Scan::Ready(profiles.into())
                }
            };
            ctx.data_mut(|d| d.insert_temp(id, result));
            ctx.request_repaint();
        });
    if let Err(err) = worker {
        ui.data_mut(|d| d.insert_temp(id, Scan::Error(format!("无法启动扫描：{err}"))));
    }
}

// A scanned file may have changed before selection. Validate before modifying the photo.
fn validated_path<'a>(path: &'a Path, info: &LoadedPhotoInfo) -> Result<&'a str> {
    ensure!(path.is_file(), "DCP 文件不存在或不可访问");
    let name = path
        .to_str()
        .context("DCP 路径不是 UTF-8，无法保存到工程")?;
    let profile = dcp::load_dcp(path)?;
    ensure!(
        profile.camera_model.trim().is_empty()
            || info.camera_model.trim().is_empty()
            || dcp::camera_model_matches(
                &profile.camera_model,
                &info.camera_make,
                &info.camera_model
            ),
        "DCP 适用于 {}，与当前相机 {} 不匹配",
        profile.camera_model,
        info.camera_model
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
    let catalog = ui.data(|d| d.get_temp::<Scan>(scan_id));
    let open_source = if catalog.is_none() {
        poll_open_source_profiles(ui, info)
    } else {
        let key = (
            info.camera_make.trim().to_owned(),
            info.camera_model.trim().to_owned(),
        );
        default_dcp_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .and_then(|state| match state {
                OpenSourceScan::Ready(profiles) => Some(Arc::clone(profiles)),
                OpenSourceScan::Running => None,
            })
    };
    let current = photo.dcp_profile_path();
    let error_id = ui.make_persistent_id(("dcp-error", current));
    let preset = photo.params.profile_id as usize;
    let selected = current
        .and_then(|path| {
            open_source
                .as_ref()
                .and_then(|list| list.iter().find(|p| p.path == path))
                .map(|p| format!("{} · 开源", p.name))
                .or_else(|| Path::new(path).file_name()?.to_str().map(str::to_owned))
        })
        .unwrap_or_else(|| presets.get(preset).copied().unwrap_or_default().to_owned());
    let mut builtin = None;
    let mut file = None;
    let menu = egui::ComboBox::from_id_salt("raw-profile")
        .width(ui.available_width())
        .selected_text(selected)
        .truncate()
        .show_ui(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
            for (i, &name) in presets.iter().enumerate() {
                if ui
                    .selectable_label(current.is_none() && i == preset, name)
                    .clicked()
                {
                    builtin = Some(i as f32);
                }
            }
            if let Some(Scan::Ready(profiles)) = &catalog {
                ui.separator();
                for p in profiles.iter() {
                    let label = if p.matched {
                        p.name.clone()
                    } else {
                        format!("{} · 机型未确认", p.name)
                    };
                    if ui
                        .selectable_label(current == Some(p.path.as_str()), label)
                        .on_hover_text(&p.path)
                        .clicked()
                    {
                        file = Some(Path::new(&p.path).to_owned());
                    }
                }
            }
            if let Some(open_profiles) = &open_source {
                let manual = match &catalog {
                    Some(Scan::Ready(profiles)) => Some(profiles.as_ref()),
                    _ => None,
                };
                let mut shown_sep = false;
                for p in open_profiles.iter() {
                    if manual.is_some_and(|list| list.iter().any(|m| m.path == p.path)) {
                        continue;
                    }
                    if !shown_sep {
                        ui.separator();
                        shown_sep = true;
                    }
                    let label = format!("{} · 开源", p.name);
                    if ui
                        .selectable_label(current == Some(p.path.as_str()), label)
                        .on_hover_text(&p.path)
                        .clicked()
                    {
                        file = Some(Path::new(&p.path).to_owned());
                    }
                }
            }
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
            .set_title("导入相机配置文件")
            .add_filter("DNG 相机配置文件", &["dcp", "DCP"])
            .pick_file();
    }
    let busy = matches!(catalog, Some(Scan::Running));
    let scan_clicked = action(
        1.,
        "folder-open",
        if busy { "扫描中…" } else { "扫描目录" },
        "扫描本机目录及其子目录中的 DCP",
        !busy,
    );
    if action(
        2.,
        "x",
        "清除 DCP",
        "移除当前照片的 DCP，不删除文件",
        current.is_some(),
    ) {
        builtin = Some(0.);
    }
    if scan_clicked {
        scan(ui, scan_id, info);
    }

    let selection = match file.as_deref() {
        None => builtin.map(|id| (id, None)),
        Some(path) => match validated_path(path, info) {
            Ok(path) => Some((0., Some(path))),
            Err(err) => {
                ui.data_mut(|d| d.insert_temp(error_id, format!("DCP 加载失败：{err:#}")));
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
    match catalog {
        Some(Scan::Ready(profiles)) => {
            ui.weak(format!("可选 DCP：{} 个", profiles.len()));
        }
        Some(Scan::Error(error)) => {
            ui.colored_label(ui.visuals().warn_fg_color, error);
        }
        None => {
            if let Some(open_profiles) = open_source.as_ref().filter(|p| !p.is_empty()) {
                ui.weak(format!("推荐开源 DCP：{} 个", open_profiles.len()));
            }
        }
        Some(Scan::Running) => (),
    }
    false
}
