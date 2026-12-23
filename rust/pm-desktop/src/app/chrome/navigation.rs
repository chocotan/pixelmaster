use super::{Desktop, Leave};
use crate::{
    icons,
    library::{
        self,
        widgets::{text, truncate, Palette},
    },
    widgets::{at, button, card, line, Look},
};
use egui::{vec2, FontId, Rect, Ui};

const TABS_WIDTH: f32 = 204.;

fn tabs_left(r: Rect) -> f32 {
    ((r.width() - TABS_WIDTH) * 0.5).min(r.width() - super::ACTIONS_WIDTH - 8. - TABS_WIDTH)
}

impl Desktop {
    pub(super) fn project_menu(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        let retouch = r.height() <= super::TOP_BAR;
        let divider = r.left_center() + vec2(113., 0.);
        line(ui, divider - vec2(0., 10.), divider + vec2(0., 10.));
        let end = tabs_left(r) - 8.;
        let compact = retouch && end < 600.;
        let stacked = if retouch {
            false
        } else {
            let after_import = 124. + 192. + 12. + 86. + 12.;
            let inline = end - after_import >= 360.;
            let status = if inline {
                at(r, after_import, 12., end - after_import, 36.)
            } else {
                at(r, 124., 36., end - 124., 23.)
            };
            self.show_feedback(ui, status) && !inline
        };
        let title = self
            .doc
            .as_ref()
            .and_then(|d| d.project.path.as_ref())
            .and_then(|p| p.file_stem())
            .unwrap_or_default()
            .to_string_lossy();
        let title = if title.starts_with("照片 · ") || (retouch && title.is_empty()) {
            "本地修图"
        } else {
            title.as_ref()
        };
        let width =
            (title.chars().count() as f32 * 14. + 60.).min(if compact { 116. } else { 192. });
        let menu = at(
            r,
            124.,
            if stacked {
                0.
            } else {
                (r.height() - 36.) * 0.5
            },
            width,
            36.,
        );
        let resp = ui
            .interact(menu, ui.id().with("project"), egui::Sense::click())
            .on_hover_text(if retouch {
                format!("切换工程项目 · {title}")
            } else {
                "切换工程项目".into()
            });
        if resp.hovered() || resp.has_focus() {
            ui.painter().rect_filled(menu, 6, p.hover);
        }
        icons::paint(ui.painter(), at(menu, 8., 10., 16., 16.), "folder", p.text);
        truncate(
            ui,
            menu.with_min_x(menu.left() + 31.)
                .with_max_x(menu.right() - 22.),
            title,
            FontId::proportional(14.),
            p.text,
        );
        icons::paint(
            ui.painter(),
            at(menu, width - 20., 11., 14., 14.),
            "chevron-down",
            p.text,
        );
        let id = ui.id().with("project-menu");
        if resp.clicked() {
            self.library.refresh();
            ui.memory_mut(|m| m.toggle_popup(id));
        }
        let import_rect = if retouch {
            let import_width = if compact { 32. } else { 76. };
            let start = menu.right() - r.left() + 8.;
            let room = end - start - import_width - 8.;
            let info_width = room.min(310.);
            let feedback_start = tabs_left(r) + TABS_WIDTH + 12.;
            let feedback_width = r.width() - super::ACTIONS_WIDTH - 12. - feedback_start;
            let info = super::top_button(r, start, info_width);
            // On narrow windows transient messages share the filename slot.
            let show_info = if feedback_width >= 200. {
                self.show_feedback(ui, super::top_button(r, feedback_start, feedback_width));
                true
            } else {
                !self.show_feedback(ui, info)
            };
            if show_info {
                self.photo_status(ui, info, p);
            }
            super::top_button(r, start + info_width + 8., import_width)
        } else {
            at(menu, width + 12., 1., 86., 34.)
        };
        let import = button(
            ui,
            import_rect,
            "image-plus",
            if compact { "" } else { "导入" },
            "导入照片  Ctrl + O",
            if self.file_op.is_none() {
                Look::Box
            } else {
                Look::Off
            },
        );
        if import.clicked() {
            self.open_paths(ui.ctx(), library::pick_files());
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
        let mut status = r.left_center();
        if let Some(photo) = self.photo() {
            let name = photo.path.file_name().unwrap_or_default().to_string_lossy();
            let font = FontId::proportional(14.);
            let width = ui
                .painter()
                .layout_no_wrap(name.to_string(), font.clone(), p.text)
                .size()
                .x
                .ceil();
            let file = at(r, 22., 0., width.min((r.width() - 76.).max(0.)), r.height());
            icons::paint(
                ui.painter(),
                at(r, 0., 7., 16., 16.),
                "file-text",
                p.secondary,
            );
            truncate(ui, file, &name, font, p.text);
            ui.interact(file, ui.id().with("current-file"), egui::Sense::hover())
                .on_hover_text(name.as_ref());
            status = file.right_center() + vec2(12., 0.);
        }
        let dirty = self.dirty();
        text(
            ui,
            status,
            if dirty { "未保存" } else { "已保存" },
            12.,
            if dirty { p.accent } else { p.subtle },
        );
    }

    fn project_menu_items(&mut self, ui: &mut Ui) {
        ui.set_min_width(168.);
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        if ui.button("保存项目    Ctrl + S").clicked() {
            self.save(ui.ctx());
        }
        if ui.button("导入图片…").clicked() {
            self.open_paths(ui.ctx(), library::pick_files());
        }
        if ui.button("导入文件夹…").clicked() {
            self.open_paths(ui.ctx(), library::pick_folder());
        }
        let can_sync = self
            .doc
            .as_ref()
            .is_some_and(|d| d.project.photos.len() > 1)
            && self.file_op.is_none()
            && self.editor.info.is_some()
            && !self.editor.is_modal_busy()
            && !self.editor.activity.is_composing();
        if ui
            .add_enabled(can_sync, egui::Button::new("同步配置    Ctrl + Shift + S"))
            .clicked()
            && self.finish_exclusive_activity(true)
        {
            self.workspace.open_sync();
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
        if ui.button("项目库…").clicked() {
            self.request_leave(ui.ctx(), Leave::Library);
        }
    }

    pub(super) fn workspace_tabs(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        let height = if r.height() <= super::TOP_BAR {
            34.
        } else {
            40.
        };
        let tabs = at(
            r,
            tabs_left(r),
            (r.height() - height) * 0.5,
            TABS_WIDTH,
            height,
        );
        card(ui, tabs, p.raised, 10);
        for (idx, label) in ["图库", "精修"].iter().enumerate() {
            let gallery = idx == 0;
            let active = self.workspace.gallery == gallery;
            if button(
                ui,
                at(tabs, 3. + idx as f32 * 99., 3., 99., height - 6.),
                if gallery {
                    "grid-2x2"
                } else {
                    "sliders-horizontal"
                },
                label,
                label,
                if active { Look::Segment } else { Look::Flat },
            )
            .clicked()
                && !active
                && !self.editor.is_modal_busy()
                && self.finish_exclusive_activity(true)
            {
                if !gallery {
                    let doc = self.doc.as_ref().unwrap();
                    if let Some(index) = self.strip.edit_target(doc, self.editor.index) {
                        if index != self.editor.index {
                            self.select(index);
                        }
                    } else if !doc.project.photos.is_empty() {
                        self.error = Some("当前筛选没有照片，请先更改图库筛选条件".into());
                        return;
                    }
                }
                self.workspace.gallery = gallery;
                self.strip.reveal = true;
            }
        }
    }
}
