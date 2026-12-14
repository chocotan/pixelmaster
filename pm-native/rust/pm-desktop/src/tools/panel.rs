mod liquify;
mod repair;
mod widgets;

use super::{Action, HistoryAction, Tool, Tools};
use egui::{Key, Ui};
use widgets::{button, cells, Kind};

impl Tools {
    pub fn panel(&mut self, ui: &mut Ui, tool: Tool) -> Option<Action> {
        self.history_request = None;
        let action = ui
            .push_id(tool, |ui| {
                ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
                (tool.spec().panel)(self, ui, tool)
            })
            .inner;
        // Escape can clear egui focus before the next pass reaches the slider.
        self.editing_text = editing_text(ui);
        action
    }

    pub fn shortcuts(&mut self, ui: &Ui, tool: Tool) -> Option<bool> {
        // Workspace skips canvas input while panning or viewing the original.
        if self.drag.is_some()
            && (!ui.is_enabled()
                || ui.input(|i| !i.focused || i.key_down(Key::Space) || i.key_down(Key::Backslash)))
        {
            self.drag = None;
        }
        if !ui.is_enabled()
            || self.editing_text
            || editing_text(ui)
            || ui.memory(|m| m.any_popup_open() || m.top_modal_layer().is_some())
        {
            return None;
        }
        let focused = ui.ctx().wants_keyboard_input();
        ui.input(|i| {
            if !i.focused || i.modifiers.command || i.modifiers.alt || i.modifiers.ctrl {
                return None;
            }
            if !focused && !i.modifiers.shift {
                let pressed = |key| {
                    i.events.iter().any(|e| matches!(e,
                    egui::Event::Key { key: k, pressed: true, repeat: false, .. } if *k == key
                ))
                };
                if pressed(Key::Escape) && (self.drag.is_some() || self.picking) {
                    self.drag = None;
                    self.picking = false;
                    self.message = "";
                    return None;
                }
                if !i.pointer.any_down() && self.drag.is_none() {
                    if pressed(Key::Escape) {
                        return Some(tool != Tool::Liquify);
                    }
                    if tool == Tool::Liquify && pressed(Key::Enter) {
                        return Some(true);
                    }
                }
            }
            let dir = |left, right| i.num_presses(right) as f32 - i.num_presses(left) as f32;
            let brackets = dir(Key::OpenBracket, Key::CloseBracket);
            let shift = i.modifiers.shift;
            if tool == Tool::Liquify {
                let pressure = dir(Key::OpenCurlyBracket, Key::CloseCurlyBracket)
                    + if shift { brackets } else { 0. };
                self.pressure = (self.pressure + 5. * pressure).clamp(1., 100.);
                if !shift {
                    self.size = (self.size + 6. * brackets).clamp(5., 240.);
                }
            } else if !shift {
                let step = if self.repair_size <= 12. {
                    1.
                } else if self.repair_size <= 30. {
                    2.
                } else {
                    5.
                };
                self.repair_size = (self.repair_size + step * brackets).clamp(1., 180.);
            }
            None
        })
    }

    pub fn history_row(&mut self, ui: &mut Ui, tool: Tool, enabled: bool) -> bool {
        let liquify = tool == Tool::Liquify;
        let [undo, redo, reset] = if liquify {
            cells(ui, 22.67, 4.)
        } else {
            cells(ui, 26.67, 6.)
        };
        if button(ui, undo, "撤销", Kind::History, self.can_undo)
            .on_hover_text("撤销 (Ctrl+Z)")
            .clicked()
        {
            self.history_request = Some(HistoryAction::Undo);
        }
        if button(ui, redo, "重做", Kind::History, self.can_redo)
            .on_hover_text("重做 (Ctrl+Shift+Z)")
            .clicked()
        {
            self.history_request = Some(HistoryAction::Redo);
        }
        if liquify {
            button(ui, reset, "重置", Kind::History, enabled).clicked()
        } else {
            button(ui, reset, "清空", Kind::History, enabled)
                .on_hover_text("清空全部修复与图章笔画")
                .clicked()
        }
    }
}

fn editing_text(ui: &Ui) -> bool {
    ui.memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some())
}
