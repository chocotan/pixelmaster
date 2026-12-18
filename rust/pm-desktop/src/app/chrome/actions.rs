use super::Desktop;
use crate::{
    library::widgets::Palette,
    widgets::{at, button, Look},
};
use egui::{vec2, Rect, Ui};
use pm_engine::project::history::HistoryAction;

fn right(r: Rect, x: f32, width: f32) -> Rect {
    at(r, r.width() - x, 8., width, 32.)
}

impl Desktop {
    pub(super) fn export_button(&mut self, ui: &mut Ui, r: Rect, enabled: bool) {
        if button(
            ui,
            right(r, 86., 74.),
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

    pub(super) fn prepare_and_sync(&mut self, ui: &mut Ui, r: Rect, enabled: bool, ready: bool) {
        let prep = &self.workspace.preparation;
        let running = prep.running();
        if (self.photo().is_some() || running)
            && crate::widgets::button_with_id(
                ui,
                ui.id().with("project-preparation"),
                right(r, 188., 94.),
                "",
                &prep.label(),
                if running {
                    "取消项目准备"
                } else {
                    "准备原片、缩略图和人物识别缓存"
                },
                if running {
                    Look::Active
                } else if enabled {
                    Look::Box
                } else {
                    Look::Off
                },
            )
            .clicked()
            && !self.editor.is_modal_busy()
        {
            self.prepare_project(ui.ctx());
        }
        let can_sync = ready
            && self
                .doc
                .as_ref()
                .is_some_and(|d| d.project.photos.len() > 1);
        if button(
            ui,
            right(r, 288., 92.),
            "copy-check",
            "同步配置",
            "同步全局调整到其他照片",
            if can_sync { Look::Box } else { Look::Off },
        )
        .clicked()
            && !self.editor.is_modal_busy()
            && self.finish_exclusive_activity(true)
        {
            self.workspace.sync = true;
        }
    }

    pub(super) fn view_actions(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        if button(
            ui,
            right(r, 328., 32.),
            if p.light { "moon" } else { "sun" },
            "",
            "切换主题",
            Look::Box,
        )
        .clicked()
        {
            p.toggle(ui.ctx());
        }
        if button(
            ui,
            right(r, 368., 32.),
            "file-text",
            "",
            "照片和处理信息",
            Look::Box,
        )
        .clicked()
        {
            self.workspace.details = true;
        }
        let progress = button(
            ui,
            right(r, 444., 68.),
            "list-checks",
            "进度",
            "项目准备和导出进度",
            Look::Box,
        );
        if progress.clicked() {
            self.workspace.progress = !self.workspace.progress;
        }
        if self.export.busy() || self.file_op.is_some() || self.workspace.preparation.running() {
            ui.painter().circle_filled(
                progress.rect.right_top() + vec2(-4., 5.),
                3.,
                crate::style::ACCENT,
            );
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
        {
            self.history(HistoryAction::Undo);
        }
        let history = button(
            ui,
            right(r, 478., 26.),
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
        if history_menu_row(ui, can_undo, "撤销", Some("Ctrl + Z")) {
            self.history(HistoryAction::Undo);
        }
        let can_redo = ready && self.photo().is_some_and(|p| p.history.can_redo());
        if history_menu_row(ui, can_redo, "重做", Some("Ctrl + Shift + Z")) {
            self.history(HistoryAction::Redo);
        }
        ui.separator();
        if history_menu_row(ui, true, "历史记录", None) && self.finish_exclusive_activity(true) {
            self.workspace.inspector = crate::app::workspace::InspectorTab::History;
            self.workspace.folded = false;
            self.workspace.gallery = false;
        }
        if history_menu_row(ui, ready, "重置全局调整", None) {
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
    let text_color = if enabled {
        ui.visuals().text_color()
    } else {
        crate::style::MUTED.gamma_multiply(0.55)
    };
    let shortcut_color = if enabled {
        crate::style::MUTED
    } else {
        crate::style::MUTED.gamma_multiply(0.45)
    };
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
