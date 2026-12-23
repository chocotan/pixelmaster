use super::Desktop;
use crate::{
    library::widgets::Palette,
    widgets::{button, line, Look},
};
use egui::{vec2, Rect, Ui};
use pm_engine::project::history::HistoryAction;

fn right(r: Rect, x: f32, width: f32) -> Rect {
    super::top_button(r, r.width() - x, width)
}

impl Desktop {
    pub(super) fn export_button(&mut self, ui: &mut Ui, r: Rect, enabled: bool) {
        if button(
            ui,
            right(r, 100., 80.),
            "download",
            "导出",
            "导出照片  Ctrl + E",
            if self.photo().is_some() && enabled {
                Look::Primary
            } else {
                Look::Off
            },
        )
        .clicked()
            && !self.editor.is_modal_busy()
            && self.finish_exclusive_activity(true)
        {
            self.export.open = true;
        }
    }

    pub(super) fn view_actions(&mut self, ui: &mut Ui, r: Rect, p: Palette, enabled: bool) {
        for x in [186., 341.] {
            let center = r.right_center() - vec2(x, 0.);
            line(ui, center - vec2(0., 10.), center + vec2(0., 10.));
        }
        let prep = &self.workspace.preparation;
        let running = prep.running();
        if crate::widgets::button_with_id(
            ui,
            ui.id().with("project-preparation"),
            right(r, 336., 36.),
            "hard-drive",
            "",
            &prep.label(),
            if running {
                Look::Active
            } else if enabled && self.photo().is_some() {
                Look::Flat
            } else {
                Look::Off
            },
        )
        .clicked()
        {
            self.prepare_project(ui.ctx());
        }
        let save = button(
            ui,
            right(r, 228., 36.),
            "save",
            "",
            "保存项目  Ctrl + S",
            if enabled { Look::Flat } else { Look::Off },
        );
        if self.dirty() {
            ui.painter()
                .circle_filled(save.rect.right_top() + vec2(-6., 6.), 3., p.accent);
        }
        if save.clicked() {
            self.save(ui.ctx());
        }
        if button(
            ui,
            right(r, 180., 70.),
            if p.light { "moon" } else { "sun" },
            if p.light { "暗色" } else { "亮色" },
            "切换主题",
            Look::Flat,
        )
        .clicked()
        {
            p.toggle(ui.ctx());
        }
        if button(
            ui,
            right(r, 300., 36.),
            "file-text",
            "",
            "照片和处理信息",
            Look::Flat,
        )
        .clicked()
        {
            self.workspace.details = true;
        }
        let progress = button(
            ui,
            right(r, 264., 36.),
            "list-checks",
            "",
            "项目准备和导出进度",
            if self.workspace.progress {
                Look::Active
            } else {
                Look::Flat
            },
        );
        if progress.clicked() {
            self.workspace.progress = !self.workspace.progress;
        }
        if self.export.busy() || self.file_op.is_some() || self.workspace.preparation.running() {
            ui.painter()
                .circle_filled(progress.rect.right_top() + vec2(-4., 5.), 3., p.accent);
        }
    }

    pub(super) fn history_actions(&mut self, ui: &mut Ui, r: Rect, ready: bool) {
        let can_undo = ready && self.photo().is_some_and(|photo| photo.history.can_undo());
        if button(
            ui,
            right(r, super::ACTIONS_WIDTH, 32.),
            "undo-2",
            "",
            "撤销  Ctrl + Z",
            if can_undo { Look::Flat } else { Look::Off },
        )
        .clicked()
            && self.finish_exclusive_activity(true)
        {
            self.history(HistoryAction::Undo);
        }
        let can_redo = ready && self.photo().is_some_and(|photo| photo.history.can_redo());
        if button(
            ui,
            right(r, 406., 32.),
            "redo-2",
            "",
            "重做  Ctrl + Shift + Z",
            if can_redo { Look::Flat } else { Look::Off },
        )
        .clicked()
            && self.finish_exclusive_activity(true)
        {
            self.history(HistoryAction::Redo);
        }
        let history = button(
            ui,
            right(r, 374., 26.),
            "chevron-down",
            "",
            "撤销 / 重做 / 历史记录",
            Look::Flat,
        );
        let id = history.id.with("history");
        if history.clicked() {
            ui.memory_mut(|m| m.toggle_popup(id));
        }
        egui::popup::popup_below_widget(
            ui,
            id,
            &history,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| self.history_menu_items(ui, ready, can_undo),
        );
    }

    fn history_menu_items(&mut self, ui: &mut Ui, ready: bool, can_undo: bool) {
        ui.set_min_width(184.);
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        if history_menu_row(ui, can_undo, "撤销", Some("Ctrl + Z"))
            && self.finish_exclusive_activity(true)
        {
            self.history(HistoryAction::Undo);
        }
        let can_redo = ready && self.photo().is_some_and(|p| p.history.can_redo());
        if history_menu_row(ui, can_redo, "重做", Some("Ctrl + Shift + Z"))
            && self.finish_exclusive_activity(true)
        {
            self.history(HistoryAction::Redo);
        }
        ui.separator();
        if history_menu_row(ui, self.photo().is_some(), "历史记录", None)
            && self.finish_exclusive_activity(true)
        {
            self.workspace.inspector = crate::app::workspace::InspectorTab::History;
            self.workspace.folded = false;
            self.workspace.gallery = false;
        }
        if history_menu_row(ui, ready, "重置全局调整", None) && self.finish_exclusive_activity(true)
        {
            self.reset_global();
        }
    }
}

fn history_menu_row(ui: &mut Ui, enabled: bool, label: &str, shortcut: Option<&str>) -> bool {
    let width = ui.available_width().max(184.);
    let (rect, response) = ui.allocate_exact_size(
        vec2(width, 28.),
        if enabled {
            egui::Sense::click()
        } else {
            egui::Sense::hover()
        },
    );
    if enabled && response.hovered() {
        ui.painter()
            .rect_filled(rect, 4., ui.visuals().widgets.hovered.weak_bg_fill);
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let p = Palette::get(ui.ctx());
    let text_color = if enabled { p.text } else { p.muted };
    let shortcut_color = if enabled { p.subtle } else { p.muted };
    ui.painter().text(
        rect.left_center() + vec2(8., 0.),
        egui::Align2::LEFT_CENTER,
        label,
        egui::FontId::proportional(12.),
        text_color,
    );
    if let Some(shortcut) = shortcut {
        ui.painter().text(
            rect.right_center() - vec2(8., 0.),
            egui::Align2::RIGHT_CENTER,
            shortcut,
            egui::FontId::proportional(11.),
            shortcut_color,
        );
    }
    enabled && response.clicked()
}
