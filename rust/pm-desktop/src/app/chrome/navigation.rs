use super::{Desktop, Leave};
use crate::{
    i18n::{self, is_en, tr, Lang},
    icons,
    library::{
        self,
        widgets::{truncate, Palette},
    },
    style::{shortcut_label, COMMAND_KEY},
    widgets::{at, button, Look},
};
use egui::{vec2, FontId, Rect, Ui};

const TABS_WIDTH: f32 = 132.;

fn tabs_left(r: Rect) -> f32 {
    ((r.width() - TABS_WIDTH) * 0.5).min(r.width() - super::ACTIONS_WIDTH - 12. - TABS_WIDTH)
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
            .interact(menu, ui.id().with("project"), egui::Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text(if dirty {
                if is_en() {
                    format!("Project Menu · {title} (Unsaved changes · {COMMAND_KEY}+S to save)")
                } else {
                    format!("项目菜单 · {title}（有未保存更改 · {COMMAND_KEY}+S 保存）")
                }
            } else if is_en() {
                format!("Project Menu · {title}")
            } else {
                format!("项目菜单 · {title}")
            });
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), tr("项目菜单"))
        });
        if resp.hovered() || resp.has_focus() {
            ui.painter().rect_filled(menu, 6, p.hover);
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
                let info = super::top_button(r, start, room.min(260.));
                self.photo_status(ui, info, p);
            }
        }
        egui::popup::popup_below_widget(
            ui,
            id,
            &resp,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| self.project_menu_items(ui),
        );
    }

    fn photo_status(&self, ui: &Ui, r: Rect, p: Palette) {
        if let Some(photo) = self.photo() {
            let name = photo.path.file_name().unwrap_or_default().to_string_lossy();
            let font = FontId::monospace(12.);
            ui.painter().text(
                egui::pos2(r.left() + 4., r.center().y),
                egui::Align2::LEFT_CENTER,
                "·",
                FontId::proportional(13.),
                p.muted,
            );
            let file = r.with_min_x(r.left() + 16.);
            truncate(ui, file, &name, font, p.subtle);
            ui.interact(file, ui.id().with("current-file"), egui::Sense::hover())
                .on_hover_text(name.as_ref());
        }
    }

    fn project_menu_items(&mut self, ui: &mut Ui) {
        ui.set_min_width(196.);
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        ui.weak(if self.dirty() || self.has_tool_draft() {
            tr("项目有未保存的更改")
        } else {
            tr("项目已保存")
        });
        if ui.button(shortcut_label("保存项目    Ctrl + S")).clicked() {
            self.save(ui.ctx());
        }
        if ui.button(shortcut_label("导入图片…    Ctrl + O")).clicked() {
            self.command(ui.ctx(), library::Command::PickFiles);
        }
        if ui.button(tr("导入文件夹…")).clicked() {
            self.command(ui.ctx(), library::Command::PickFolder);
        }
        let has_photo = self.photo().is_some();
        if ui
            .add_enabled(has_photo, egui::Button::new(shortcut_label("导出照片…    Ctrl + E")))
            .clicked()
        {
            if self.export.busy() || self.finish_exclusive_activity(true) {
                self.export.open = true;
            } else {
                self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
            }
        }
        if ui
            .add_enabled(
                has_photo,
                egui::Button::new(shortcut_label("快速导出    Ctrl + Shift + E")),
            )
            .clicked()
        {
            if self.finish_exclusive_activity(true) {
                self.quick_export(ui.ctx());
            } else {
                self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
            }
        }
        if ui
            .add_enabled(has_photo, egui::Button::new(shortcut_label("复制参数    Ctrl + Shift + C")))
            .clicked()
        {
            self.copy_settings();
        }
        let has_copied = self.workspace.copied.is_some();
        if ui
            .add_enabled(
                has_photo && has_copied,
                egui::Button::new(shortcut_label("粘贴参数    Ctrl + Shift + V")),
            )
            .clicked()
        {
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
        if ui
            .add_enabled(can_sync, egui::Button::new(shortcut_label("同步配置    Ctrl + Shift + S")))
            .clicked()
            && self.finish_exclusive_activity(true)
        {
            self.workspace.open_sync();
        }
        if ui
            .add_enabled(has_photo, egui::Button::new(tr("照片和处理信息…")))
            .clicked()
        {
            self.workspace.details = true;
        }
        if ui.button(tr("诊断日志…")).clicked() {
            self.workspace.diagnostics.open_and_refresh();
            ui.close_menu();
        }
        let prep_label = self.workspace.preparation.label();
        if ui
            .add_enabled(has_photo, egui::Button::new(prep_label))
            .clicked()
        {
            self.prepare_project(ui.ctx());
        }
        let proj_path = self.doc.as_ref().and_then(|d| d.project.path.clone());
        let missing_info = self.doc.as_ref().map(|d| d.initial_missing.clone());
        if let Some(path) = proj_path.filter(|_| self.save_op.is_none() && self.file_op.is_none()) {
            let mut hint_dir = missing_info.and_then(|(n, d)| (n > 0).then_some(d).flatten());
            if hint_dir.is_none() {
                hint_dir = path.parent().map(std::path::Path::to_path_buf);
            }
            if ui.button(tr("重命名当前项目…")).clicked() {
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
            if ui.button(tr("重新链接缺失原图…")).clicked() {
                if let Ok(meta) = std::fs::symlink_metadata(&path) {
                    if let Ok(stamp) = library::FileStamp::new(&meta) {
                        self.command(ui.ctx(), library::Command::Relink(path.clone(), hint_dir, stamp));
                    }
                }
            }
        }
        ui.separator();
        let lang_label = match i18n::current_lang() {
            Lang::Zh => "语言：中文  →  English",
            Lang::En => "Language: English  →  中文",
        };
        if ui.button(lang_label).clicked() {
            i18n::toggle_lang();
            ui.ctx().request_repaint();
        }
        ui.separator();
        let current = self.doc.as_ref().and_then(|doc| doc.project.path.as_ref());
        let mut next = None;
        egui::ScrollArea::vertical()
            .max_height(220.)
            .show(ui, |ui| {
                for path in self.library.projects() {
                    let name = path.file_stem().unwrap_or_default().to_string_lossy();
                    let selected = current == Some(path);
                    if ui
                        .add(egui::SelectableLabel::new(selected, name.as_ref()))
                        .on_hover_text(path.display().to_string())
                        .clicked()
                        && !selected
                    {
                        next = Some(path.clone());
                    }
                }
            });
        if let Some(path) = next {
            self.request_leave(ui.ctx(), Leave::Project(path));
        }
        if ui.button(tr("项目库…")).clicked() {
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
            let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 32.), egui::Sense::hover());
            let resp = p.input(ui, rect, egui::Id::new("editor-rename-input"), &mut next_name, "新项目名称", false);
            if !focused {
                resp.request_focus();
                focused = true;
            }
            let valid = !next_name.trim().is_empty();
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) && valid {
                submit = true;
            }
            let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 32.), egui::Sense::hover());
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
            TABS_WIDTH,
            height,
        );
        let trough = if p.light {
            p.inset
        } else {
            egui::Color32::from_rgb(0x12, 0x12, 0x14)
        };
        ui.painter().rect_filled(tabs, 7, trough);
        let seg_w = (TABS_WIDTH - 6.) * 0.5;
        for (idx, label) in ["图库", "精修"].iter().enumerate() {
            let gallery = idx == 0;
            let active = self.workspace.gallery == gallery;
            if button(
                ui,
                at(tabs, 3. + idx as f32 * seg_w, 3., seg_w, height - 6.),
                "",
                label,
                label,
                if active { Look::Segment } else { Look::Flat },
            )
            .clicked()
                && !active
                && self.finish_exclusive_activity(true)
            {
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
