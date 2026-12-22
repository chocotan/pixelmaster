mod liquify;
mod repair;
mod widgets;

use super::{Action, Tool, Tools};
use egui::{Key, Ui};

impl Tools {
    pub fn stamp_status(&self) -> &'static str {
        if self.picking {
            "正在取样"
        } else if self.stamp.source.is_some() {
            "已取样"
        } else {
            "等待取样"
        }
    }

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
            self.cancel_stroke();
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
                    self.cancel_stroke();
                    return None;
                }
                if !i.pointer.any_down() && self.drag.is_none() {
                    if pressed(Key::Escape) {
                        return Some(false);
                    }
                    if pressed(Key::Enter) {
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

    pub fn stroke_active(&self) -> bool {
        self.drag.is_some()
    }

    pub fn can_reset_liquify(&self) -> bool {
        self.liquify.is_active() || self.mask.is_some() || self.pin_edges
    }
}

fn editing_text(ui: &Ui) -> bool {
    ui.memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some())
}
