use crate::shortcuts::CommandId as Cmd;
mod liquify;
mod repair;
mod widgets;

use super::{Action, Tool, ToolDecision, Tools};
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

    pub fn panel(
        &mut self,
        ui: &mut Ui,
        tool: Tool,
        busy: bool,
        tool_pending: bool,
    ) -> Option<Action> {
        self.history_request = None;
        let action = ui
            .push_id(tool, |ui| {
                ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
                (tool.spec().panel)(self, ui, tool, busy, tool_pending)
            })
            .inner;
        // Escape can clear egui focus before the next pass reaches the slider.
        self.editing_text = crate::widgets::editing_text(ui.ctx());
        action
    }

    pub(crate) fn shortcuts(&mut self, ui: &Ui, tool: Tool) -> Option<ToolDecision> {
        // Workspace skips canvas input while panning or viewing the original.
        if self.drag.is_some()
            && (!ui.is_enabled()
                || ui.input(|i| !i.focused || i.key_down(Key::Space) || i.key_down(Cmd::CompareOriginal.key())))
        {
            self.cancel_stroke();
        }
        if !ui.is_enabled()
            || self.editing_text
            || crate::widgets::editing_text(ui.ctx())
            || ui.memory(|m| m.any_popup_open() || m.top_modal_layer().is_some())
        {
            return None;
        }
        let outcome = ui.input(|i| {
            if !i.focused || i.modifiers.command || i.modifiers.alt || i.modifiers.ctrl {
                return None;
            }
            if !i.modifiers.shift {
                let pressed = |key| {
                    i.events.iter().any(|e| matches!(e,
                    egui::Event::Key { key: k, pressed: true, repeat: false, .. } if *k == key
                ))
                };
                if pressed(Cmd::ToolCancel.key()) && (self.drag.is_some() || self.picking) {
                    self.cancel_stroke();
                    return Some((Cmd::ToolCancel.key(), None));
                }
                if !i.pointer.any_down() && self.drag.is_none() {
                    if pressed(Cmd::ToolCancel.key()) {
                        return Some((Cmd::ToolCancel.key(), Some(ToolDecision::Discard)));
                    }
                    if pressed(Cmd::ToolApply.key()) {
                        return Some((Cmd::ToolApply.key(), Some(ToolDecision::Apply)));
                    }
                }
            }
            let dir = |left, right| i.num_presses(right) as f32 - i.num_presses(left) as f32;
            let brackets = dir(Cmd::BrushSmaller.key(), Cmd::BrushLarger.key());
            let shift = i.modifiers.shift;
            if tool == Tool::Liquify {
                let pressure = dir(Key::OpenCurlyBracket, Key::CloseCurlyBracket)
                    + if shift { dir(Cmd::LessPressure.key(), Cmd::MorePressure.key()) } else { 0. };
                self.pressure = (self.pressure + 5. * pressure).clamp(1., 100.);
                if !shift && brackets != 0. {
                    let step = (self.size * 0.12).clamp(2.0, 120.0);
                    self.size = (self.size + step * brackets).clamp(10., self.liquify_max_size());
                }
            } else if !shift && brackets != 0. {
                let step = (self.repair_size * 0.12).clamp(1.0, 20.0);
                self.repair_size = (self.repair_size + step * brackets).clamp(1., 250.);
            }
            None
        });
        if let Some((key, result)) = outcome {
            ui.ctx()
                .input_mut(|i| i.consume_key(egui::Modifiers::NONE, key));
            return result;
        }
        None
    }

    pub fn stroke_active(&self) -> bool {
        self.drag.is_some()
    }

    pub fn can_reset_liquify(&self) -> bool {
        self.liquify.is_active() || self.mask.is_some() || self.pin_edges
    }
}
