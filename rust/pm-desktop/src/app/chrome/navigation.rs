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

impl Desktop {
    pub(super) fn project_menu(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        line(ui, r.min + vec2(54., 16.), r.min + vec2(54., 32.));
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
        let width = (title.chars().count() as f32 * 12. + 32.).min(158.);
        let menu = at(r, 68., 8., width, 32.);
        let resp = ui
            .interact(menu, ui.id().with("project"), egui::Sense::click())
            .on_hover_text("切换工程项目");
        truncate(
            ui,
            menu.shrink2(vec2(6., 0.)).with_max_x(menu.right() - 18.),
            title,
            FontId::proportional(12.),
            p.text,
        );
        icons::paint(
            ui.painter(),
            at(menu, width - 17., 9., 14., 14.),
            "chevron-down",
            p.text,
        );
        let id = ui.id().with("project-menu");
        if resp.clicked() {
            self.library.refresh();
            ui.memory_mut(|m| m.toggle_popup(id));
        }
        if let Some(photo) = self.photo() {
            let name = photo.path.file_name().unwrap_or_default().to_string_lossy();
            truncate(
                ui,
                at(r, menu.right() + 3., 8., 165., 32.),
                &format!("·  {name}{}", if self.dirty() { "  *" } else { "" }),
                FontId::proportional(12.),
                p.subtle,
            );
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
        const WIDTH: f32 = 134.;
        let right_limit = r.width() - super::ACTIONS_WIDTH - 8.;
        let tabs = at(
            r,
            ((r.width() - WIDTH) * 0.5).min(right_limit - WIDTH),
            7.,
            WIDTH,
            34.,
        );
        card(ui, tabs, p.base, 6);
        for (idx, label) in ["图库", "精修"].iter().enumerate() {
            let gallery = idx == 0;
            let active = self.workspace.gallery == gallery;
            if button(
                ui,
                at(tabs, 3. + idx as f32 * 64., 3., 64., 28.),
                "",
                label,
                label,
                if active { Look::Active } else { Look::Flat },
            )
            .clicked()
                && !self.editor.is_modal_busy()
                && self.finish_exclusive_activity(true)
            {
                self.workspace.gallery = gallery;
                self.strip.reveal = true;
            }
        }
    }
}
