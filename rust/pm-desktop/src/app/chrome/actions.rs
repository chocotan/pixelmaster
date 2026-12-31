use super::Desktop;
use crate::{
    i18n::{is_en, tr, tr_str},
    library::widgets::Palette,
    style::{self, COMMAND_KEY},
    widgets::{button, button_with_id, line, Look},
};
use egui::{vec2, Rect, StrokeKind, Ui};
use pm_engine::project::history::HistoryAction;

fn right(r: Rect, x: f32, width: f32) -> Rect {
    super::top_button(r, r.width() - x, width)
}

impl Desktop {
    pub(super) fn export_button(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        let has_photo = self.photo().is_some();
        let progress = self.export.progress_label();
        let failed = if progress.is_none() {
            self.export.last_failed_count()
        } else {
            0
        };
        let selected = self.strip.selected.len();
        let (hint, look) = if let Some((badge, frac)) = &progress {
            (
                if is_en() {
                    format!("Exporting {badge} ({:.0}%)  Ctrl + E", frac * 100.)
                } else {
                    format!("后台导出中 {badge} ({:.0}%)  Ctrl + E", frac * 100.)
                },
                Look::Primary,
            )
        } else if failed > 0 && has_photo {
            (
                if is_en() {
                    format!("{failed} failed in last export  Ctrl + E")
                } else {
                    format!("上次导出有 {failed} 张失败  Ctrl + E")
                },
                Look::Primary,
            )
        } else if selected > 1 && has_photo {
            (
                if is_en() {
                    format!("Export {selected} selected photos  Ctrl + E")
                } else {
                    format!("导出已选 {selected} 张照片  Ctrl + E")
                },
                Look::Primary,
            )
        } else {
            (
                tr("导出照片  Ctrl + E").into(),
                if has_photo { Look::Primary } else { Look::Off },
            )
        };
        let width = 78.;
        let rect = right(r, 12. + width, width);
        let resp = button_with_id(
            ui,
            ui.id().with("top-export"),
            rect,
            "download",
            "导出",
            &hint,
            look,
        );
        if let Some((_, frac)) = progress {
            let bar = Rect::from_min_max(
                egui::pos2(rect.left() + 4., rect.bottom() - 3.),
                egui::pos2(
                    rect.left() + 4. + (rect.width() - 8.) * frac.clamp(0.05, 1.),
                    rect.bottom() - 1.,
                ),
            );
            ui.painter()
                .rect_filled(bar, 1, egui::Color32::from_white_alpha(220));
        } else if failed > 0 && has_photo {
            ui.painter()
                .rect_stroke(rect, 6, (1., p.danger), StrokeKind::Inside);
        }
        if resp.clicked() {
            if self.export.busy() || failed > 0 {
                self.export.open = true;
            } else if self.finish_exclusive_activity(true) {
                self.export.open = true;
            } else {
                self.notify(tr("请先完成当前工具操作"));
            }
        }
    }

    pub(super) fn view_actions(&mut self, ui: &mut Ui, r: Rect, p: Palette) {
        let divider = r.right_center() - vec2(174., 0.);
        line(ui, divider - vec2(0., 8.), divider + vec2(0., 8.));

        // Theme switcher (icon-only, crisp hover)
        if button_with_id(
            ui,
            ui.id().with("top-theme"),
            right(r, 130., 30.),
            if p.light { "moon" } else { "sun" },
            "",
            if p.light {
                "切换到暗色主题"
            } else {
                "切换到亮色主题"
            },
            Look::Flat,
        )
        .clicked()
        {
            p.toggle(ui.ctx());
        }

        // Unified Task Center icon (with animated progress bar & unread dot)
        let running_tasks = self.running_task_count();
        let unread_tasks = self.workspace.tasks.unread_count();
        let task_hint = if running_tasks > 0 {
            if is_en() {
                format!("Tasks · {running_tasks} running")
            } else {
                format!("任务中心 · {running_tasks} 项进行中")
            }
        } else if unread_tasks > 0 {
            if is_en() {
                format!("Tasks · {unread_tasks} new")
            } else {
                format!("任务中心 · {unread_tasks} 项新动态")
            }
        } else {
            tr("任务中心").into()
        };
        let progress = button_with_id(
            ui,
            ui.id().with("top-task-center"),
            right(r, 164., 30.),
            "list-checks",
            "",
            &task_hint,
            if self.workspace.tasks.open {
                Look::Active
            } else {
                Look::Flat
            },
        );
        self.workspace.tasks.anchor = Some(progress.rect);
        if progress.clicked() {
            self.workspace.tasks.toggle();
        }
        if running_tasks > 0 {
            let t = (ui.input(|i| i.time) as f32 * 1.1).fract();
            let bar_w = progress.rect.width() - 10.;
            let seg = bar_w * 0.42;
            let x0 = progress.rect.left() + 5. + (bar_w - seg) * t;
            ui.painter().rect_filled(
                Rect::from_min_size(egui::pos2(x0, progress.rect.bottom() - 3.), vec2(seg, 2.)),
                1.,
                p.accent,
            );
            ui.painter()
                .circle_filled(progress.rect.right_top() + vec2(-5., 5.), 3., p.accent);
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(60));
        } else if unread_tasks > 0 {
            ui.painter()
                .circle_filled(progress.rect.right_top() + vec2(-5., 5.), 3., p.accent);
        }
    }

    pub(super) fn history_actions(&mut self, ui: &mut Ui, r: Rect, ready: bool) {
        let undo_step = self.photo().and_then(|photo| {
            let steps = photo.history.steps();
            let cursor = photo.history.cursor();
            (cursor > 0).then(|| steps.get(cursor).map(|s| s.label.clone())).flatten()
        });
        let redo_step = self.photo().and_then(|photo| {
            let steps = photo.history.steps();
            let cursor = photo.history.cursor();
            steps.get(cursor + 1).map(|s| s.label.clone())
        });
        let can_undo = ready && undo_step.is_some();
        let undo_hint = undo_step.as_deref().map_or_else(
            || tr("撤销  Ctrl + Z").into(),
            |s| {
                if is_en() {
                    format!("Undo \"{}\"  Ctrl + Z", tr_str(s))
                } else {
                    format!("撤销「{s}」  Ctrl + Z")
                }
            },
        );
        if button_with_id(
            ui,
            ui.id().with("top-undo"),
            right(r, 266., 30.),
            "undo-2",
            "",
            &undo_hint,
            if can_undo { Look::Flat } else { Look::FlatOff },
        )
        .clicked()
        {
            self.history(HistoryAction::Undo);
        }
        let can_redo = ready && redo_step.is_some();
        let redo_hint = redo_step.as_deref().map_or_else(
            || tr("重做  Ctrl + Shift + Z").into(),
            |s| {
                if is_en() {
                    format!("Redo \"{}\"  Ctrl + Shift + Z", tr_str(s))
                } else {
                    format!("重做「{s}」  Ctrl + Shift + Z")
                }
            },
        );
        if button_with_id(
            ui,
            ui.id().with("top-redo"),
            right(r, 234., 30.),
            "redo-2",
            "",
            &redo_hint,
            if can_redo { Look::Flat } else { Look::FlatOff },
        )
        .clicked()
        {
            self.history(HistoryAction::Redo);
        }
        let history = button(
            ui,
            right(r, 202., 22.),
            "chevron-down",
            "",
            "撤销 / 重做 / 历史记录",
            Look::Flat,
        );
        let id = history.id.with("history");
        if history.clicked() {
            ui.memory_mut(|m| m.toggle_popup(id));
        }
        let p = Palette::get(ui.ctx());
        egui::popup::popup_below_widget(
            ui,
            id,
            &history,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| {
                p.popup(ui);
                self.history_menu_items(ui, ready, can_undo);
            },
        );
    }

    fn history_menu_items(&mut self, ui: &mut Ui, ready: bool, can_undo: bool) {
        ui.set_min_width(196.);
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
        if history_menu_row(ui, can_undo, "撤销", Some("Ctrl + Z")) {
            self.history(HistoryAction::Undo);
        }
        let can_redo = ready && self.photo().is_some_and(|p| p.history.can_redo());
        if history_menu_row(ui, can_redo, "重做", Some("Ctrl + Shift + Z")) {
            self.history(HistoryAction::Redo);
        }
        let p = Palette::get(ui.ctx());
        let (sep_r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 7.), egui::Sense::hover());
        ui.painter().line_segment(
            [
                egui::pos2(sep_r.left() + 8., sep_r.center().y),
                egui::pos2(sep_r.right() - 8., sep_r.center().y),
            ],
            (1.0, p.line_subtle),
        );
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
    let width = ui.available_width().max(196.);
    let (rect, response) = ui.allocate_exact_size(
        vec2(width, 28.),
        if enabled {
            egui::Sense::click()
        } else {
            egui::Sense::hover()
        },
    );
    let p = Palette::get(ui.ctx());
    if enabled && response.hovered() {
        ui.painter()
            .rect_filled(rect.shrink2(vec2(4., 1.)), style::R_XS, p.hover);
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    let text_color = if enabled { p.text } else { p.muted };
    let shortcut_color = if enabled { p.subtle } else { p.muted };
    ui.painter().text(
        rect.left_center() + vec2(12., 0.),
        egui::Align2::LEFT_CENTER,
        tr_str(label).as_ref(),
        egui::FontId::proportional(12.5),
        text_color,
    );
    if let Some(shortcut) = shortcut {
        let sc = shortcut.replace("Ctrl", COMMAND_KEY);
        ui.painter().text(
            rect.right_center() - vec2(12., 0.),
            egui::Align2::RIGHT_CENTER,
            sc,
            egui::FontId::proportional(11.),
            shortcut_color,
        );
    }
    enabled && response.clicked()
}
