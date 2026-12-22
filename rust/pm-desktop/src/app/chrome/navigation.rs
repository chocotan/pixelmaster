use super::{Desktop, Leave};
use crate::{
    icons,
    library::{
        self,
        widgets::{truncate, Palette},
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
        line(ui, r.min + vec2(113., 20.), r.min + vec2(113., 40.));
        let end = tabs_left(r) - 8.;
        let after_import = 124. + 192. + 12. + 86. + 12.;
        let inline = end - after_import >= 360.;
        let status = if inline {
            at(r, after_import, 12., end - after_import, 36.)
        } else {
            at(r, 124., 36., end - 124., 23.)
        };
        let stacked = self.show_feedback(ui, status) && !inline;
        let title = self
            .doc
            .as_ref()
            .and_then(|d| d.project.path.as_ref())
            .and_then(|p| p.file_stem())
            .unwrap_or_default()
            .to_string_lossy();
        let title = if title.starts_with("照片 · ") {
            "本地修图"
        } else {
            title.as_ref()
        };
        let width = (title.chars().count() as f32 * 14. + 60.).min(192.);
        let menu = at(r, 124., if stacked { 0. } else { 12. }, width, 36.);
        let resp = ui
            .interact(menu, ui.id().with("project"), egui::Sense::click())
            .on_hover_text("切换工程项目");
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
        let import = button(
            ui,
            at(menu, width + 12., 1., 86., 34.),
            "image-plus",
            "导入",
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
        let tabs = at(r, tabs_left(r), 10., TABS_WIDTH, 40.);
        card(ui, tabs, p.raised, 10);
        for (idx, label) in ["图库", "精修"].iter().enumerate() {
            let gallery = idx == 0;
            let active = self.workspace.gallery == gallery;
            if button(
                ui,
                at(tabs, 3. + idx as f32 * 99., 3., 99., 34.),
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
