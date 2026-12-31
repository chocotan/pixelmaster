use crate::{
    i18n::{is_en, tr},
    widgets::{button, button_with_id, Look},
};
use egui::{vec2, Align2, FontId, Id, Rect, Ui, UiBuilder};
use pm_engine::{
    color_match::ColorMatchStats,
    cube_lut::{
        global_film_catalog, resolve_global_lut, CubeLut3D, FilmLutMeta, LutInputColorSpace,
        CUSTOM_GLOBAL_LUT_ID,
    },
    project::PhotoEntry,
};
use rfd::FileDialog;
use std::path::Path;

use super::{
    slider::ResetSlider,
    widgets::row,
};
use crate::library::widgets::Palette;

const FILM_CAT_ID: &str = "pm-film-sim-category";
const FILM_STATUS_ID: &str = "pm-film-sim-status";
const CM_STATUS_ID: &str = "pm-color-match-status";
const FILM_IMPORT_RX: &str = "pm-film-import-rx";
const FILM_EXPORT_RX: &str = "pm-film-export-rx";
const CM_PICK_RX: &str = "pm-cm-pick-rx";

type SyncRx<T> = std::sync::Arc<std::sync::Mutex<std::sync::mpsc::Receiver<T>>>;

const CATEGORIES: &[(&str, &str)] = &[
    ("all", "全部"),
    ("negative", "负片"),
    ("cinema", "电影"),
    ("slide", "反转"),
    ("camera", "相机"),
    ("bw", "黑白"),
];

fn display_film_name(meta: &FilmLutMeta) -> &str {
    if is_en() {
        &meta.name_en
    } else {
        &meta.name_zh
    }
}

fn display_color_space_label(space: LutInputColorSpace) -> &'static str {
    if is_en() {
        space.label_en()
    } else {
        space.label_zh()
    }
}

pub(super) fn film_modified_count(photo: &PhotoEntry) -> usize {
    let p = &photo.params;
    let active = p.global_lut_id > 0.5 || photo.global_lut_path().is_some();
    let is_custom = p.global_lut_id.round().max(0.0) as u32 == CUSTOM_GLOBAL_LUT_ID;
    usize::from(active)
        + usize::from(active && (p.global_lut_strength - 100.0).abs() > 1e-3)
        + usize::from(active && is_custom && p.global_lut_color_space > 0.5)
}

pub(super) fn color_match_modified_count(p: &pm_engine::AdjustParams) -> usize {
    let active = p.color_match_stats.is_active();
    usize::from(active)
        + usize::from(active && p.color_match_strength.abs() > 1e-3)
        + usize::from(active && (p.color_match_tone - 100.0).abs() > 1e-3)
        + usize::from(active && (p.color_match_color - 100.0).abs() > 1e-3)
        + usize::from(active && (p.color_match_skin_protect - 65.0).abs() > 1e-3)
}

pub(super) fn simulation(ui: &mut Ui, photo: &mut PhotoEntry) -> bool {
    let mut changed = false;
    let palette = Palette::get(ui.ctx());
    ui.spacing_mut().item_spacing.y = 8.0;

    let catalog = match global_film_catalog() {
        Ok(cat) => Some(cat),
        Err(_) => None,
    };

    let cat_id = Id::new(FILM_CAT_ID);
    let mut active_cat: String = ui
        .ctx()
        .data(|d| d.get_temp::<String>(cat_id))
        .unwrap_or_else(|| "all".to_owned());

    // Category filter bar (2 balanced rows of 3 pills so ZH & EN labels never clip)
    let gap = 4.0;
    for chunk in CATEGORIES.chunks(3) {
        let chip_row = row(ui, 24.0);
        let cols = chunk.len() as f32;
        let chip_w = ((chip_row.width() - gap * (cols - 1.0)) / cols).max(48.0);
        for (idx, &(slug, zh_label)) in chunk.iter().enumerate() {
            let rect = Rect::from_min_size(
                egui::pos2(chip_row.left() + idx as f32 * (chip_w + gap), chip_row.top()),
                vec2(chip_w, chip_row.height()),
            );
            let selected = active_cat == slug;
            let resp = button_with_id(
                ui,
                ui.id().with(("film-cat", slug)),
                rect,
                "",
                zh_label,
                "",
                if selected { Look::Active } else { Look::Box },
            );
            if resp.clicked() && !selected {
                active_cat = slug.to_owned();
                ui.ctx().data_mut(|d| d.insert_temp(cat_id, active_cat.clone()));
            }
        }
    }

    let current_id = photo.params.global_lut_id.round().max(0.0) as u32;
    let filtered: Vec<&FilmLutMeta> = catalog
        .as_ref()
        .map(|cat| {
            cat.entries
                .iter()
                .filter(|e| active_cat == "all" || e.category == active_cat)
                .collect()
        })
        .unwrap_or_default();

    let selected_label = if current_id == 0 {
        tr("原片色彩 (无)").to_owned()
    } else if current_id == CUSTOM_GLOBAL_LUT_ID {
        let name = photo
            .global_lut_path()
            .and_then(|p| Path::new(p).file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("Custom.cube");
        format!("{} · {name}", tr("自定义 LUT"))
    } else if let Some(meta) = catalog.as_ref().and_then(|c| c.meta_by_id(current_id)) {
        display_film_name(meta).to_owned()
    } else {
        format!("LUT #{current_id}")
    };

    // Selector row with Prev / ComboBox / Next
    let sel_row = row(ui, 30.0);
    let nav_w = 28.0;
    let nav_gap = 4.0;
    let combo_w = (sel_row.width() - nav_w * 2.0 - nav_gap * 2.0).max(100.0);
    let combo_rect = Rect::from_min_size(sel_row.min, vec2(combo_w, 30.0));
    let prev_rect = Rect::from_min_size(
        egui::pos2(combo_rect.right() + nav_gap, sel_row.top()),
        vec2(nav_w, 30.0),
    );
    let next_rect = Rect::from_min_size(
        egui::pos2(prev_rect.right() + nav_gap, sel_row.top()),
        vec2(nav_w, 30.0),
    );

    let mut child = ui.new_child(UiBuilder::new().max_rect(combo_rect));
    child.spacing_mut().interact_size.y = 30.0;
    egui::ComboBox::from_id_salt("film-sim-lut-combo")
        .width(combo_rect.width())
        .selected_text(selected_label)
        .truncate()
        .show_ui(&mut child, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
            if ui
                .selectable_label(current_id == 0, tr("原片色彩 (无)"))
                .clicked()
            {
                if current_id != 0 {
                    photo.params.global_lut_id = 0.0;
                    changed = true;
                }
            }
            if let Some(custom_path) = photo.global_lut_path().map(str::to_owned) {
                let name = Path::new(&custom_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("Custom.cube");
                let label = format!("{} · {name}", tr("自定义 LUT"));
                if ui
                    .selectable_label(current_id == CUSTOM_GLOBAL_LUT_ID, label)
                    .clicked()
                {
                    if current_id != CUSTOM_GLOBAL_LUT_ID {
                        photo.params.global_lut_id = CUSTOM_GLOBAL_LUT_ID as f32;
                        if photo.params.global_lut_strength <= 0.0 {
                            photo.params.global_lut_strength = 100.0;
                        }
                        changed = true;
                    }
                }
            }
            if !filtered.is_empty() {
                ui.separator();
            }
            for meta in &filtered {
                if ui
                    .selectable_label(current_id == meta.id, display_film_name(meta))
                    .clicked()
                {
                    if current_id != meta.id {
                        photo.params.global_lut_id = meta.id as f32;
                        if photo.params.global_lut_strength <= 0.0 {
                            photo.params.global_lut_strength = 100.0;
                        }
                        changed = true;
                    }
                }
            }
        });

    let can_cycle = !filtered.is_empty();
    let prev_resp = button_with_id(
        ui,
        ui.id().with("film-prev"),
        prev_rect,
        "chevron-left",
        "",
        "上一个胶片模拟",
        Look::Box,
    );
    let next_resp = button_with_id(
        ui,
        ui.id().with("film-next"),
        next_rect,
        "chevron-right",
        "",
        "下一个胶片模拟",
        Look::Box,
    );
    if can_cycle && (prev_resp.clicked() || next_resp.clicked()) {
        let cur_pos = filtered.iter().position(|m| m.id == current_id);
        let next_idx = if next_resp.clicked() {
            match cur_pos {
                Some(i) => (i + 1) % filtered.len(),
                None => 0,
            }
        } else {
            match cur_pos {
                Some(0) | None => filtered.len() - 1,
                Some(i) => i - 1,
            }
        };
        photo.params.global_lut_id = filtered[next_idx].id as f32;
        if photo.params.global_lut_strength <= 0.0 {
            photo.params.global_lut_strength = 100.0;
        }
        changed = true;
    }

    if photo.params.global_lut_id > 0.5 {
        changed |= ResetSlider {
            unit: "%",
            ..Default::default()
        }
        .show(
            ui,
            "模拟强度",
            &mut photo.params.global_lut_strength,
            0.0..=100.0,
            100.0,
            0,
        );
    }

    // Input color space selector for external custom `.cube` / HaldCLUT PNG files.
    if current_id == CUSTOM_GLOBAL_LUT_ID {
        let cur_space = LutInputColorSpace::from_f32(photo.params.global_lut_color_space);
        let cs_row = row(ui, 30.0);
        let label_w = if is_en() { 82.0 } else { 78.0 };
        ui.painter().text(
            cs_row.left_center(),
            Align2::LEFT_CENTER,
            tr("输入色彩空间"),
            FontId::proportional(12.0),
            palette.secondary,
        );
        let cs_combo_rect = Rect::from_min_size(
            egui::pos2(cs_row.left() + label_w, cs_row.top()),
            vec2((cs_row.width() - label_w).max(110.0), 30.0),
        );
        let mut cs_child = ui.new_child(UiBuilder::new().max_rect(cs_combo_rect));
        cs_child.spacing_mut().interact_size.y = 30.0;
        egui::ComboBox::from_id_salt("film-sim-lut-colorspace")
            .width(cs_combo_rect.width())
            .selected_text(display_color_space_label(cur_space))
            .truncate()
            .show_ui(&mut cs_child, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
                for space in LutInputColorSpace::ALL {
                    if ui
                        .selectable_label(cur_space == space, display_color_space_label(space))
                        .clicked()
                        && cur_space != space
                    {
                        photo.params.global_lut_color_space = space.as_f32();
                        changed = true;
                    }
                }
            });
    }

    // Import / Export LUT buttons (supports `.cube` 3D LUT and HaldCLUT `.png`)
    let btn_row = row(ui, 28.0);
    let btn_gap = 6.0;
    let half_w = (btn_row.width() - btn_gap) * 0.5;
    let import_rect = Rect::from_min_size(btn_row.min, vec2(half_w, 28.0));
    let export_rect = Rect::from_min_size(
        egui::pos2(import_rect.right() + btn_gap, btn_row.top()),
        vec2(half_w, 28.0),
    );
    let status_id = Id::new(FILM_STATUS_ID);

    if let Some(rx_arc) = ui.ctx().data(|d| d.get_temp::<SyncRx<Result<(String, String), String>>>(Id::new(FILM_IMPORT_RX))) {
        let mut done = false;
        if let Ok(rx) = rx_arc.lock() {
            match rx.try_recv() {
                Ok(Ok((path_str, _))) => {
                    let _ = photo.set_global_lut_path(Some(&path_str));
                    photo.params.global_lut_id = CUSTOM_GLOBAL_LUT_ID as f32;
                    if photo.params.global_lut_strength <= 0.0 {
                        photo.params.global_lut_strength = 100.0;
                    }
                    changed = true;
                    ui.ctx().data_mut(|d| d.remove::<(bool, String)>(status_id));
                    done = true;
                }
                Ok(Err(err)) => {
                    if !err.is_empty() {
                        ui.ctx().data_mut(|d| d.insert_temp(status_id, (true, err)));
                    }
                    done = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(40));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => done = true,
            }
        }
        if done {
            ui.ctx().data_mut(|d| d.remove::<SyncRx<Result<(String, String), String>>>(Id::new(FILM_IMPORT_RX)));
        }
    }

    if let Some(rx_arc) = ui.ctx().data(|d| d.get_temp::<SyncRx<Result<(), String>>>(Id::new(FILM_EXPORT_RX))) {
        let mut done = false;
        if let Ok(rx) = rx_arc.lock() {
            match rx.try_recv() {
                Ok(Ok(())) => {
                    ui.ctx().data_mut(|d| d.insert_temp(status_id, (false, tr("已导出 .cube LUT").to_owned())));
                    done = true;
                }
                Ok(Err(err)) => {
                    if !err.is_empty() {
                        ui.ctx().data_mut(|d| d.insert_temp(status_id, (true, err)));
                    }
                    done = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(40));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => done = true,
            }
        }
        if done {
            ui.ctx().data_mut(|d| d.remove::<SyncRx<Result<(), String>>>(Id::new(FILM_EXPORT_RX)));
        }
    }

    if button(
        ui,
        import_rect,
        "folder-open",
        "导入 LUT",
        "载入外部 3D LUT (.cube) 或 HaldCLUT (.png) 文件用于全局调色",
        Look::Box,
    )
    .clicked()
        && ui.ctx().data(|d| d.get_temp::<SyncRx<Result<(String, String), String>>>(Id::new(FILM_IMPORT_RX))).is_none()
    {
        let (tx, rx) = std::sync::mpsc::channel();
        let ctx = ui.ctx().clone();
        ui.ctx().data_mut(|d| {
            d.insert_temp(Id::new(FILM_IMPORT_RX), std::sync::Arc::new(std::sync::Mutex::new(rx)));
        });
        std::thread::Builder::new()
            .name("pm-lut-import".into())
            .spawn(move || {
                let res = if let Some(path) = FileDialog::new()
                    .set_title(tr("导入 3D LUT (.cube / HaldCLUT PNG)"))
                    .add_filter(
                        tr("3D LUT (.cube / HaldCLUT .png)"),
                        &["cube", "CUBE", "png", "PNG"],
                    )
                    .add_filter("3D LUT (.cube)", &["cube", "CUBE"])
                    .add_filter("HaldCLUT (.png)", &["png", "PNG"])
                    .pick_file()
                {
                    match CubeLut3D::from_file(&path) {
                        Ok(_) => match path.to_str() {
                            Some(s) => Ok((s.to_owned(), String::new())),
                            None => Err(tr("LUT 路径包含无效字符").to_owned()),
                        },
                        Err(err) => Err(format!("{err:#}")),
                    }
                } else {
                    Err(String::new())
                };
                let _ = tx.send(res);
                ctx.request_repaint();
            })
            .ok();
    }

    let has_active_lut = photo.params.global_lut_id > 0.5;
    let export_clicked = ui
        .add_enabled_ui(has_active_lut, |ui| {
            button(
                ui,
                export_rect,
                "download",
                "导出 .cube",
                "按当前模拟强度烘焙并导出为标准 33³ .cube 3D LUT 文件",
                Look::Box,
            )
            .clicked()
        })
        .inner;
    if export_clicked
        && ui.ctx().data(|d| d.get_temp::<SyncRx<Result<(), String>>>(Id::new(FILM_EXPORT_RX))).is_none()
    {
        let lut_id = photo.params.global_lut_id.round().max(0.0) as u32;
        let strength = (photo.params.global_lut_strength / 100.0).clamp(0.0, 1.0);
        let pct = photo.params.global_lut_strength.round() as u32;
        let space = if lut_id == CUSTOM_GLOBAL_LUT_ID {
            LutInputColorSpace::from_f32(photo.params.global_lut_color_space)
        } else {
            LutInputColorSpace::Srgb
        };
        let default_name = catalog
            .as_ref()
            .and_then(|c| c.meta_by_id(lut_id))
            .map(|m| format!("{}_{pct}pct.cube", m.slug))
            .unwrap_or_else(|| format!("pixelmaster_lut_{pct}pct.cube"));
        let custom_lut = photo.global_lut_path().map(std::path::PathBuf::from);
        let (tx, rx) = std::sync::mpsc::channel();
        let ctx = ui.ctx().clone();
        ui.ctx().data_mut(|d| {
            d.insert_temp(Id::new(FILM_EXPORT_RX), std::sync::Arc::new(std::sync::Mutex::new(rx)));
        });
        std::thread::Builder::new()
            .name("pm-lut-export".into())
            .spawn(move || {
                let res = if let Some(dst) = FileDialog::new()
                    .set_title(tr("导出烘焙 3D LUT (.cube)"))
                    .set_file_name(&default_name)
                    .add_filter("3D LUT (.cube)", &["cube"])
                    .save_file()
                {
                    resolve_global_lut(lut_id, custom_lut.as_deref())
                        .and_then(|opt| {
                            let lut = opt.ok_or_else(|| anyhow::anyhow!("no active global LUT"))?;
                            let title = format!("{} ({pct}%)", lut.title);
                            let out_edge = if space == LutInputColorSpace::Srgb {
                                lut.size
                            } else {
                                33
                            };
                            let baked = lut.baked_srgb_with_strength(space, strength, out_edge, Some(&title))?;
                            let content = baked.to_cube_string_with_comments(&[
                                "Generated by PixelMaster Studio (6-tetrahedra sRGB 3D LUT)",
                                "Spectral film base: Spectral Film LUT (MIT License)",
                            ]);
                            std::fs::write(&dst, content)?;
                            Ok(())
                        })
                        .map_err(|e| format!("{e:#}"))
                } else {
                    Err(String::new())
                };
                let _ = tx.send(res);
                ctx.request_repaint();
            })
            .ok();
    }

    if catalog.is_none() {
        let msg_rect = row(ui, 18.0);
        ui.painter().text(
            msg_rect.left_center(),
            Align2::LEFT_CENTER,
            tr("未检测到内置胶片包 (assets/luts)，可导入 .cube / HaldCLUT PNG"),
            FontId::proportional(11.0),
            palette.subtle,
        );
    } else if let Some((is_err, msg)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(status_id)) {
        let color = if is_err { palette.danger } else { palette.subtle };
        ui.colored_label(color, msg);
    }

    changed
}

pub(super) fn color_match(ui: &mut Ui, photo: &mut PhotoEntry) -> bool {
    let mut changed = false;
    let palette = Palette::get(ui.ctx());
    let status_id = Id::new(CM_STATUS_ID);
    ui.spacing_mut().item_spacing.y = 8.0;

    let active = photo.params.color_match_stats.is_active() || photo.color_match_ref_path().is_some();
    let btn_row = row(ui, 28.0);
    let pick_rect = if active {
        let gap = 6.0;
        let clear_w = 76.0;
        Rect::from_min_size(btn_row.min, vec2((btn_row.width() - clear_w - gap).max(90.0), 28.0))
    } else {
        btn_row
    };

    if let Some(rx_arc) = ui.ctx().data(|d| d.get_temp::<SyncRx<Result<(ColorMatchStats, String), String>>>(Id::new(CM_PICK_RX))) {
        let mut done = false;
        if let Ok(rx) = rx_arc.lock() {
            match rx.try_recv() {
                Ok(Ok((stats, path_str))) => {
                    photo.params.color_match_stats = stats;
                    photo.set_color_match_ref_path(Some(&path_str));
                    if photo.params.color_match_strength <= 1e-3 {
                        photo.params.color_match_strength = 75.0;
                    }
                    changed = true;
                    ui.ctx().data_mut(|d| d.remove::<(bool, String)>(status_id));
                    done = true;
                }
                Ok(Err(err)) => {
                    if !err.is_empty() {
                        ui.ctx().data_mut(|d| d.insert_temp(status_id, (true, err)));
                    }
                    done = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(40));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => done = true,
            }
        }
        if done {
            ui.ctx().data_mut(|d| d.remove::<SyncRx<Result<(ColorMatchStats, String), String>>>(Id::new(CM_PICK_RX)));
        }
    }

    if button(
        ui,
        pick_rect,
        "pipette",
        "选择参考图…",
        "从任意参考照片提取空间 AI 追色 LUT 与 200B Lab 分布",
        if active { Look::Active } else { Look::Box },
    )
    .clicked()
        && ui.ctx().data(|d| d.get_temp::<SyncRx<Result<(ColorMatchStats, String), String>>>(Id::new(CM_PICK_RX))).is_none()
    {
        let (tx, rx) = std::sync::mpsc::channel();
        let ctx = ui.ctx().clone();
        ui.ctx().data_mut(|d| {
            d.insert_temp(Id::new(CM_PICK_RX), std::sync::Arc::new(std::sync::Mutex::new(rx)));
        });
        std::thread::Builder::new()
            .name("pm-color-match-pick".into())
            .spawn(move || {
                let picked = FileDialog::new()
                    .set_title(tr("选择追色参考图"))
                    .add_filter(
                        tr("照片和 RAW 文件"),
                        &[
                            "jpg", "jpeg", "png", "tif", "tiff", "webp", "arw", "cr2", "cr3", "nef", "dng",
                            "raf", "orf", "rw2",
                        ],
                    )
                    .pick_file();
                let res = if let Some(path) = picked {
                    match ColorMatchStats::from_image_file(&path) {
                        Ok(stats) => Ok((stats, path.to_string_lossy().into_owned())),
                        Err(err) => Err(format!("{err:#}")),
                    }
                } else {
                    Err(String::new())
                };
                let _ = tx.send(res);
                ctx.request_repaint();
            })
            .ok();
    }

    if active {
        let clear_rect = Rect::from_min_size(
            egui::pos2(pick_rect.right() + 6.0, btn_row.top()),
            vec2((btn_row.right() - pick_rect.right() - 6.0).max(60.0), 28.0),
        );
        if button_with_id(
            ui,
            ui.id().with("cm-clear"),
            clear_rect,
            "",
            "清除",
            "清除参考图追色统计",
            Look::Box,
        )
        .clicked()
        {
            photo.params.color_match_stats = ColorMatchStats::default();
            photo.set_color_match_ref_path(None);
            photo.params.color_match_strength = 0.0;
            photo.params.color_match_tone = 100.0;
            photo.params.color_match_color = 100.0;
            changed = true;
            ui.ctx()
                .data_mut(|d| d.remove::<(bool, String)>(status_id));
        }

        let s = photo.params.color_match_stats;
        let badge = row(ui, 24.0);
        ui.painter().rect(
            badge,
            crate::style::R_XS,
            palette.chip_bg,
            if palette.light {
                egui::Stroke::new(1.0_f32, palette.line_subtle)
            } else {
                egui::Stroke::NONE
            },
            egui::StrokeKind::Inside,
        );
        let summary = if photo.color_match_ref_path().is_some() {
            format!(
                "AI 空间追色 · Lab L* {:.0}–{:.0} · a* {:+.1} · b* {:+.1}",
                s.l_quantiles[0], s.l_quantiles[6], s.a_mean, s.b_mean
            )
        } else {
            format!(
                "Lab L* {:.0}–{:.0} · a* {:+.1} · b* {:+.1}",
                s.l_quantiles[0], s.l_quantiles[6], s.a_mean, s.b_mean
            )
        };
        ui.painter().text(
            badge.left_center() + vec2(8.0, 0.0),
            Align2::LEFT_CENTER,
            summary,
            FontId::monospace(11.0),
            palette.secondary,
        );

        changed |= ResetSlider {
            unit: "%",
            ..Default::default()
        }
        .show(
            ui,
            "追色强度",
            &mut photo.params.color_match_strength,
            0.0..=100.0,
            0.0,
            0,
        );

        changed |= ResetSlider {
            unit: "%",
            ..Default::default()
        }
        .show(
            ui,
            "影调迁移",
            &mut photo.params.color_match_tone,
            0.0..=200.0,
            100.0,
            0,
        );

        changed |= ResetSlider {
            unit: "%",
            ..Default::default()
        }
        .show(
            ui,
            "色彩迁移",
            &mut photo.params.color_match_color,
            0.0..=200.0,
            100.0,
            0,
        );

        changed |= ResetSlider {
            unit: "%",
            ..Default::default()
        }
        .show(
            ui,
            "肤色保护",
            &mut photo.params.color_match_skin_protect,
            0.0..=100.0,
            65.0,
            0,
        );
    } else {
        ui.weak(tr("仅提取 200B Lab 分布统计，不保留参考图原像素；默认开启 65% AI 肤色保护"));
    }

    if let Some((is_err, msg)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(status_id)) {
        let color = if is_err { palette.danger } else { palette.subtle };
        ui.colored_label(color, msg);
    }

    changed
}
