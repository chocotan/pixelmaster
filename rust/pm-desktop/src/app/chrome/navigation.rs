use super::{Desktop, Leave};
use crate::{
    i18n::{self, is_en, tr, tr_str, Lang},
    icons,
    library::{
        self,
        widgets::{truncate, Palette},
    },
    style::{self, COMMAND_KEY},
    widgets::at,
};
use egui::{vec2, Align2, FontId, Rect, Sense, Ui};

fn tabs_width() -> f32 {
    if is_en() { 148. } else { 132. }
}

fn tabs_left(r: Rect) -> f32 {
    let w = tabs_width();
    ((r.width() - w) * 0.5).min(r.width() - super::ACTIONS_WIDTH - 12. - w)
}

impl Desktop {
    pub(super) fn project_menu(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        let retouch = !self.workspace.gallery;
        let end = tabs_left(r) - 10.;
        let title = self
            .doc
            .as_ref()
            .and_then(|d| d.project.path.as_ref())
            .and_then(|p| p.file_stem())
            .unwrap_or_default()
            .to_string_lossy();
        let title = if title.starts_with("照片 · ") || (retouch && title.is_empty()) {
            tr("本地修图")
        } else {
            title.as_ref()
        };
        let font = FontId::proportional(13.5);
        let text_w = ui
            .painter()
            .layout_no_wrap(title.to_owned(), font.clone(), p.text)
            .size()
            .x
            .ceil();
        let dirty = self.dirty() || self.has_tool_draft();
        let width = (text_w + 30. + if dirty { 8. } else { 0. })
            .min((end - 48.).max(72.))
            .min(188.);
        let menu = super::top_button(r, 44., width);
        let resp = ui
            .interact(menu, ui.id().with("project"), Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(if dirty {
                if is_en() {
                    format!("Project Menu · {title} (Unsaved changes · {COMMAND_KEY}+S to save)")
                } else {
                    format!("项目菜单 · {title}（有未保存更改 · {COMMAND_KEY}+S 保存）")
                }
            } else {
                format!("{} · {title}", tr("项目菜单"))
            });
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), tr("项目菜单"))
        });
        if resp.hovered() || resp.has_focus() {
            ui.painter().rect_filled(menu, style::R_SM, p.hover);
        }
        let text_right = menu.right() - 20. - if dirty { 8. } else { 0. };
        truncate(
            ui,
            menu.with_min_x(menu.left() + 8.).with_max_x(text_right),
            title,
            font,
            p.text,
        );
        if dirty {
            ui.painter()
                .circle_filled(egui::pos2(text_right + 4., menu.center().y), 2.5, p.accent);
        }
        icons::paint(
            ui.painter(),
            Rect::from_center_size(egui::pos2(menu.right() - 10., menu.center().y), vec2(12., 12.)),
            "chevron-down",
            p.subtle,
        );
        let id = ui.id().with("project-menu");
        if resp.clicked() {
            self.library.refresh();
            ui.memory_mut(|m| m.toggle_popup(id));
        }
        if retouch {
            let start = menu.right() - r.left() + 4.;
            let room = (end - start).max(0.);
            if room >= 48. {
                let info = super::top_button(r, start, room.min(360.));
                self.photo_status(ui, info, p);
            }
        }
        egui::popup::popup_below_widget(
            ui,
            id,
            &resp,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| {
                p.popup(ui);
                self.project_menu_items(ui);
            },
        );
    }

    fn photo_status(&self, ui: &Ui, r: Rect, p: Palette) {
        let Some(photo) = self.photo() else {
            return;
        };
        let name = photo.path.file_name().unwrap_or_default().to_string_lossy();
        let dims = self
            .editor
            .canvas
            .size
            .map(|s| (s.width, s.height))
            .or_else(|| self.editor.info.as_ref().map(|i| (i.width, i.height)));
        let latency = self.editor.info.as_ref().map(|_| {
            let ms = self.editor.sdk_ms.max(0.0);
            if ms >= 1000.0 {
                format!("{:.2} s", ms / 1000.0)
            } else {
                format!("{ms:.1} ms")
            }
        });

        let mut summary = name.to_string();
        if let Some((w, h)) = dims {
            summary.push_str(&format!(" · {w}×{h}"));
        }
        if let Some(lat) = &latency {
            summary.push_str(&format!(" · {lat}"));
        }

        ui.painter().text(
            egui::pos2(r.left() + 4., r.center().y),
            Align2::LEFT_CENTER,
            "·",
            FontId::proportional(13.),
            p.muted,
        );
        let file = r.with_min_x(r.left() + 14.);
        truncate(ui, file, &summary, FontId::proportional(12.), p.secondary);

        let mut tip = photo.path.display().to_string();
        if let Some((w, h)) = dims {
            tip.push_str(&format!("\n{w} × {h} px"));
        }
        if self.editor.info.is_some() {
            let shown_ms = self.editor.sdk_ms.max(0.0);
            if self.editor.last_e2e_ms > 0.0 {
                if is_en() {
                    tip.push_str(&format!(
                        "\nSDK render: {shown_ms:.1} ms · E2E display: {:.1} ms",
                        self.editor.last_e2e_ms
                    ));
                } else {
                    tip.push_str(&format!(
                        "\nSDK 推理/渲染：{shown_ms:.1} ms · 端到端到屏：{:.1} ms",
                        self.editor.last_e2e_ms
                    ));
                }
            } else if is_en() {
                tip.push_str(&format!("\nSDK render: {shown_ms:.1} ms"));
            } else {
                tip.push_str(&format!("\nSDK 渲染耗时：{shown_ms:.1} ms"));
            }
        }
        ui.interact(file, ui.id().with("current-file"), Sense::hover())
            .on_hover_text(tip);
    }

    fn project_menu_items(&mut self, ui: &mut Ui) {
        let p = Palette::get(ui.ctx());
        ui.set_min_width(228.);
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);

        let status_r = ui
            .allocate_exact_size(vec2(ui.available_width(), 22.), Sense::hover())
            .1;
        ui.painter().text(
            status_r.rect.left_center() + vec2(12., 0.),
            Align2::LEFT_CENTER,
            if self.dirty() || self.has_tool_draft() {
                tr("项目有未保存的更改")
            } else {
                tr("项目已保存")
            },
            FontId::proportional(11.),
            p.subtle,
        );
        menu_divider(ui, p);

        if menu_row(ui, p, true, "保存项目", Some("Ctrl + S")) {
            self.save(ui.ctx());
        }
        if menu_row(ui, p, true, "导入图片…", Some("Ctrl + O")) {
            self.command(ui.ctx(), library::Command::PickFiles);
        }
        if menu_row(ui, p, true, "导入文件夹…", None) {
            self.command(ui.ctx(), library::Command::PickFolder);
        }
        let rescan_dirs: Vec<std::path::PathBuf> = self
            .doc
            .as_ref()
            .map(|doc| {
                let mut seen = std::collections::HashSet::new();
                doc.project
                    .photos
                    .iter()
                    .filter_map(|p| p.path.parent().map(std::path::Path::to_path_buf))
                    .filter(|d| d.is_dir() && seen.insert(d.clone()))
                    .collect()
            })
            .unwrap_or_default();
        if menu_row(ui, p, !rescan_dirs.is_empty(), "增量补扫目录", None) {
            self.command(ui.ctx(), library::Command::RescanFolders(rescan_dirs));
            ui.close_menu();
        }
        menu_divider(ui, p);

        let has_photo = self.photo().is_some();
        if menu_row(ui, p, has_photo, "导出照片…", Some("Ctrl + E")) {
            if self.export.busy() || self.finish_exclusive_activity(true) {
                self.export.open = true;
            } else {
                self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
            }
        }
        if menu_row(ui, p, has_photo, "快速导出", Some("Ctrl + Shift + E")) {
            if self.finish_exclusive_activity(true) {
                self.quick_export(ui.ctx());
            } else {
                self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
            }
        }
        if menu_row(ui, p, has_photo, "复制参数", Some("Ctrl + Shift + C")) {
            self.copy_settings();
        }
        let has_copied = self.workspace.copied.is_some();
        if menu_row(ui, p, has_photo && has_copied, "粘贴参数", Some("Ctrl + Shift + V")) {
            if self.finish_exclusive_activity(true) {
                self.paste_settings();
            } else {
                self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再粘贴参数"));
            }
        }
        let can_sync = self
            .doc
            .as_ref()
            .is_some_and(|d| d.project.photos.len() > 1)
            && self.editor.info.is_some()
            && !self.editor.activity.is_composing();
        if menu_row(ui, p, can_sync, "同步设置", Some("Ctrl + Shift + S"))
            && self.finish_exclusive_activity(true)
        {
            self.workspace.open_sync();
        }
        menu_divider(ui, p);

        if menu_row(ui, p, has_photo, "照片和处理信息…", None) {
            self.workspace.details = true;
        }
        if menu_row(ui, p, true, "诊断日志…", None) {
            self.workspace.diagnostics.open_and_refresh();
            ui.close_menu();
        }
        let prep_label = self.workspace.preparation.label();
        if menu_row_raw(ui, p, has_photo, &prep_label, None) {
            self.prepare_project(ui.ctx());
        }
        let proj_path = self.doc.as_ref().and_then(|d| d.project.path.clone());
        let missing_info = self.doc.as_ref().map(|d| d.initial_missing.clone());
        if let Some(path) = proj_path.filter(|_| self.save_op.is_none() && self.file_op.is_none()) {
            let mut hint_dir = missing_info.and_then(|(n, d)| (n > 0).then_some(d).flatten());
            if hint_dir.is_none() {
                hint_dir = path.parent().map(std::path::Path::to_path_buf);
            }
            if menu_row(ui, p, true, "重命名当前项目…", None) {
                let stem = path
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                ui.ctx().data_mut(|d| {
                    d.insert_temp(
                        egui::Id::new("pm-editor-rename-project"),
                        (path.clone(), stem, false),
                    );
                });
                ui.close_menu();
            }
            if menu_row(ui, p, true, "重新链接缺失原图…", None) {
                if let Ok(meta) = std::fs::symlink_metadata(&path) {
                    if let Ok(stamp) = library::FileStamp::new(&meta) {
                        self.command(ui.ctx(), library::Command::Relink(path.clone(), hint_dir, stamp));
                    }
                }
            }
        }
        menu_divider(ui, p);

        let lang_label = match i18n::current_lang() {
            Lang::Zh => "语言：中文  →  English",
            Lang::En => "Language: English  →  中文",
        };
        if menu_row_raw(ui, p, true, lang_label, None) {
            i18n::toggle_lang();
            ui.ctx().request_repaint();
        }
        menu_divider(ui, p);

        let current = self.doc.as_ref().and_then(|doc| doc.project.path.as_ref());
        let mut next = None;
        egui::ScrollArea::vertical()
            .max_height(200.)
            .show(ui, |ui| {
                for path in self.library.projects() {
                    let name = path.file_stem().unwrap_or_default().to_string_lossy();
                    let selected = current == Some(path);
                    if project_list_row(ui, p, name.as_ref(), &path.display().to_string(), selected)
                        && !selected
                    {
                        next = Some(path.clone());
                    }
                }
            });
        if let Some(path) = next {
            self.request_leave(ui.ctx(), Leave::Project(path));
        }
        menu_divider(ui, p);
        if menu_row(ui, p, true, "项目库…", None) {
            self.request_leave(ui.ctx(), Leave::Library);
        }
    }

    pub(in crate::app) fn rename_project_modal(&mut self, ctx: &egui::Context) {
        let id = egui::Id::new("pm-editor-rename-project");
        let Some((path, mut next_name, mut focused)) =
            ctx.data_mut(|d| d.get_temp::<(std::path::PathBuf, String, bool)>(id))
        else {
            return;
        };
        let p = Palette::get(ctx);
        let mut close = false;
        let mut submit = false;
        let modal = p.dialog(egui::Id::new("editor-rename-project-dlg")).show(ctx, |ui| {
            ui.set_width(340.);
            ui.spacing_mut().item_spacing = vec2(8., 8.);
            ui.heading(tr("重命名项目"));
            let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 32.), Sense::hover());
            let resp = p.input(ui, rect, egui::Id::new("editor-rename-input"), &mut next_name, "新项目名称", false);
            if !focused {
                resp.request_focus();
                focused = true;
            }
            let valid = !next_name.trim().is_empty();
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && valid {
                submit = true;
            }
            let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 32.), Sense::hover());
            let ok_r = bar.with_min_x(bar.right() - 88.);
            let cancel_r = bar.with_min_x(ok_r.left() - 80.).with_max_x(ok_r.left() - 8.);
            if p.button(ui, cancel_r, "取消", false, 6, true).clicked() {
                close = true;
            }
            if p.button(ui, ok_r, "确认", true, 6, valid).clicked() && valid {
                submit = true;
            }
        });
        if submit {
            let trimmed = next_name.trim().to_owned();
            if self.dirty() {
                self.notify(tr("请先按 Ctrl+S 保存当前更改后再重命名项目"));
            } else if let Ok(meta) = std::fs::symlink_metadata(&path) {
                if let Ok(stamp) = library::FileStamp::new(&meta) {
                    self.command(ctx, library::Command::Rename(path, trimmed, stamp));
                }
            }
            ctx.data_mut(|d| d.remove::<(std::path::PathBuf, String, bool)>(id));
        } else if close || modal.should_close() {
            ctx.data_mut(|d| d.remove::<(std::path::PathBuf, String, bool)>(id));
        } else {
            ctx.data_mut(|d| d.insert_temp(id, (path, next_name, focused)));
        }
    }

    pub(super) fn workspace_tabs(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        let height = 30.;
        let tabs = at(
            r,
            tabs_left(r),
            (r.height() - height) * 0.5,
            tabs_width(),
            height,
        );
        let mut active = if self.workspace.gallery { 0 } else { 1 };
        if p.segmented(
            ui,
            tabs,
            ui.id().with("workspace-tabs"),
            &["图库", "精修"],
            &mut active,
        ) {
            let gallery = active == 0;
            if self.finish_exclusive_activity(true) {
                if !gallery {
                    let doc = self.doc.as_ref().unwrap();
                    if let Some(index) = self.strip.edit_target(doc, self.editor.index) {
                        if index != self.editor.index {
                            self.select(index);
                        }
                    } else if !doc.project.photos.is_empty() {
                        self.error = Some(tr("当前筛选没有照片，请先更改图库筛选条件").into());
                        return;
                    }
                }
                self.workspace.gallery = gallery;
                self.strip.reveal = true;
            }
        }
    }
}

fn menu_divider(ui: &mut Ui, p: Palette) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 7.), Sense::hover());
    ui.painter().line_segment(
        [
            egui::pos2(rect.left() + 8., rect.center().y),
            egui::pos2(rect.right() - 8., rect.center().y),
        ],
        (1.0, p.line_subtle),
    );
}

fn menu_row(
    ui: &mut Ui,
    p: Palette,
    enabled: bool,
    label: &str,
    shortcut: Option<&str>,
) -> bool {
    menu_row_raw(ui, p, enabled, tr_str(label).as_ref(), shortcut)
}

fn menu_row_raw(
    ui: &mut Ui,
    p: Palette,
    enabled: bool,
    label: &str,
    shortcut: Option<&str>,
) -> bool {
    let width = ui.available_width().max(220.);
    let (rect, resp) = ui.allocate_exact_size(
        vec2(width, 28.),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, label));
    if enabled && resp.hovered() {
        ui.painter()
            .rect_filled(rect.shrink2(vec2(4., 1.)), style::R_XS, p.hover);
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let fg = if enabled { p.text } else { p.muted };
    let sc_fg = if enabled { p.subtle } else { p.muted };
    ui.painter().text(
        rect.left_center() + vec2(12., 0.),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(12.5),
        fg,
    );
    if let Some(sc) = shortcut {
        let sc = sc.replace("Ctrl", COMMAND_KEY);
        ui.painter().text(
            rect.right_center() - vec2(12., 0.),
            Align2::RIGHT_CENTER,
            sc,
            FontId::proportional(11.),
            sc_fg,
        );
    }
    enabled && resp.clicked()
}

fn project_list_row(
    ui: &mut Ui,
    p: Palette,
    name: &str,
    full_path: &str,
    selected: bool,
) -> bool {
    let width = ui.available_width().max(220.);
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 26.), Sense::click());
    let bg_rect = rect.shrink2(vec2(4., 1.));
    if selected {
        ui.painter().rect_filled(bg_rect, style::R_XS, p.selected);
    } else if resp.hovered() {
        ui.painter().rect_filled(bg_rect, style::R_XS, p.hover);
    }
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    if selected {
        icons::paint(
            ui.painter(),
            Rect::from_center_size(rect.left_center() + vec2(16., 0.), vec2(12., 12.)),
            "check",
            p.accent,
        );
    }
    let text_rect = rect.with_min_x(rect.left() + 28.).with_max_x(rect.right() - 10.);
    truncate(
        ui,
        text_rect,
        name,
        if selected {
            style::medium_font(ui.ctx(), 12.)
        } else {
            FontId::proportional(12.)
        },
        if selected { p.accent } else { p.text },
    );
    resp.on_hover_text(full_path).clicked()
}
