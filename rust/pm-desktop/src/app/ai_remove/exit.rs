use super::*;
use crate::{
    layout::{INSET, PANEL_FOOTER},
    library::widgets::Palette,
    widgets::{button, line, Look},
};
use egui::{vec2, Align2, FontId, Rect, Ui};

impl Desktop {
    pub(in crate::app) const TOOL_FOOTER: f32 = PANEL_FOOTER + 44.;

    pub(in crate::app) fn dismiss_tool_exit(&mut self) {
        self.workspace.tool_exit = false;
        self.workspace.tool_discard = false;
    }

    fn has_tool_edits(&self) -> bool {
        let Some(photo) = self.photo() else {
            return false;
        };
        match &self.editor.activity {
            Activity::Adjust => false,
            Activity::Compose(draft) => draft.changed(&photo.params),
            Activity::Manual { tool, before } => {
                let key = if *tool == Tool::Liquify {
                    "manualLiquify"
                } else {
                    tools::REPAIR_KEY
                };
                photo.tool_state[key] != before[key]
            }
            Activity::AiRemove { before } => {
                photo.tool_state[tools::REPAIR_KEY] != before[tools::REPAIR_KEY]
            }
        }
    }

    // Navigation never resolves a draft on the user's behalf. The caller retries after a decision.
    pub(in crate::app) fn finish_exclusive_activity(&mut self, accept: bool) -> bool {
        if self.editor.is_modal_busy()
            || self.editor.tools.stroke_active()
            || self.editor.ai_remove.gesture_active()
        {
            return false;
        }
        if self.editor.activity.is_ai_removing() && self.editor.ai_remove.has_selection()
            || self.has_tool_edits()
        {
            self.workspace.focus_mode = false;
            self.workspace.folded = false;
            self.workspace.tool_exit = true;
            self.workspace.tool_discard = false;
            return false;
        }
        // An untouched composition may have normalized its default aspect on entry.
        self.complete_tool(accept && !self.editor.activity.is_composing())
    }

    pub(in crate::app) fn request_tool_exit(&mut self) {
        if self.workspace.tool_exit {
            self.dismiss_tool_exit();
        } else {
            self.finish_exclusive_activity(false);
        }
    }

    pub(in crate::app) fn complete_tool(&mut self, accept: bool) -> bool {
        if self.editor.is_modal_busy()
            || self.editor.tools.stroke_active()
            || self.editor.ai_remove.gesture_active()
        {
            return false;
        }
        if accept && self.workspace.tool_discard {
            self.dismiss_tool_exit();
            return false;
        }
        self.dismiss_tool_exit();
        match &self.editor.activity {
            Activity::Adjust => true,
            Activity::Compose(_) => self.finish_crop(accept),
            Activity::Manual { .. } => {
                self.finish_manual(accept);
                true
            }
            Activity::AiRemove { .. } => self.finish_ai_remove(accept),
        }
    }

    pub(in crate::app) fn apply_tool(&mut self, ctx: &egui::Context) {
        if self.workspace.tool_discard {
            self.dismiss_tool_exit();
            return;
        }
        if self.editor.is_modal_busy() {
            return;
        }
        if self.editor.activity.is_ai_removing() && self.editor.ai_remove.has_selection() {
            if self.editor.ai_remove.replay_paused() {
                self.dismiss_tool_exit();
                self.editor.ai_remove.resume_replay();
            } else if let Some(spec) = self.editor.ai_remove.erase_selection() {
                self.dismiss_tool_exit();
                self.submit_ai_remove(ctx, spec);
            }
        } else {
            self.complete_tool(true);
        }
        ctx.request_repaint();
    }

    pub(in crate::app) fn tool_footer(&mut self, ui: &mut Ui) {
        let r = ui.max_rect();
        let area = r.with_min_y(r.bottom() - Self::TOOL_FOOTER);
        let busy = self.editor.is_modal_busy();
        let ai = self.editor.activity.is_ai_removing();
        let selection = ai && self.editor.ai_remove.has_selection();
        let paused = ai && self.editor.ai_remove.replay_paused();
        let primary = if busy || (selection && !paused && !self.editor.ai_remove.can_erase()) {
            Look::Off
        } else if ai && !selection && self.editor.ai_remove.ai_patch_count == 0 {
            Look::Box
        } else {
            Look::Primary
        };
        let label = if selection {
            self.editor.ai_remove.erase_label()
        } else {
            "应用"
        };
        let bar = area
            .with_min_y(r.bottom() - PANEL_FOOTER)
            .shrink2(vec2(INSET, 14.));
        let upper = area.with_max_y(bar.top() - 14.);
        line(ui, area.left_top(), area.right_top());
        if self.workspace.tool_exit && !busy {
            let p = Palette::get(ui.ctx());
            let confirm = self.workspace.tool_discard;
            let message = match (selection, confirm) {
                (true, false) if paused => "选区恢复已暂停，是否重新恢复？",
                (true, false) => "选区尚未处理，是否开始消除？",
                (true, true) => "确定放弃选区？已完成的消除会保留。",
                (false, false) => "本次修改尚未应用，请先选择。",
                (false, true) => "确定放弃本次工具修改？",
            };
            ui.painter().rect_filled(upper.shrink(1.), 0, p.selected);
            ui.painter().text(
                upper.left_center() + vec2(INSET, 0.),
                Align2::LEFT_CENTER,
                message,
                FontId::proportional(14.),
                p.text,
            );
            if confirm {
                let [back, discard] = cells(bar);
                if button(
                    ui,
                    back,
                    "",
                    "返回编辑",
                    "返回并保留当前修改",
                    Look::Primary,
                )
                .clicked()
                {
                    self.dismiss_tool_exit();
                } else if button(ui, discard, "", "确认放弃", message, Look::Box).clicked() {
                    if selection {
                        self.dismiss_tool_exit();
                        self.editor.ai_remove.discard_selection();
                        self.worker.reset_ai_remove_photo();
                        if self.has_tool_edits() {
                            self.workspace.tool_exit = true;
                        }
                    } else {
                        self.complete_tool(false);
                    }
                }
            } else {
                let [stay, discard, apply] = cells(bar);
                if button(
                    ui,
                    stay,
                    "",
                    "继续编辑",
                    "保留当前修改并继续编辑 (Esc)",
                    Look::Box,
                )
                .clicked()
                {
                    self.dismiss_tool_exit();
                } else if button(
                    ui,
                    discard,
                    "",
                    if selection {
                        "放弃选区"
                    } else {
                        "放弃修改"
                    },
                    "确认前仍可返回编辑",
                    Look::Box,
                )
                .clicked()
                {
                    self.workspace.tool_discard = true;
                } else if button(ui, apply, "", label, "执行当前操作 (Enter)", primary).clicked()
                {
                    self.apply_tool(ui.ctx());
                }
            }
            return;
        }
        line(ui, upper.left_bottom(), upper.right_bottom());
        let [cancel, apply] = cells(bar);
        if busy {
            let label = if ai {
                self.editor.ai_remove.busy_label().unwrap_or("处理中…")
            } else {
                "处理中…"
            };
            button(ui, apply, "", label, "", Look::Off);
            if self.editor.tool_pending {
                button(ui, cancel, "", "取消", "正在提交笔触", Look::Off);
            } else if button(
                ui,
                cancel,
                "",
                "取消任务",
                "停止当前操作并保留编辑 (Esc)",
                Look::Box,
            )
            .clicked()
            {
                if ai {
                    self.handle_ai_remove_event(ui.ctx(), PanelEvent::CancelTask);
                } else {
                    self.cancel_crop_or_gesture();
                }
            }
        } else {
            if button(ui, cancel, "", "取消", "取消本次工具编辑 (Esc)", Look::Box).clicked()
            {
                self.request_tool_exit();
                return;
            }
            let hint = if paused {
                "重新恢复上次选区 (Enter)"
            } else if selection {
                "按当前选区执行消除 (Enter)"
            } else {
                "应用并关闭工具 (Enter)"
            };
            if button(ui, apply, "", label, hint, primary).clicked() {
                self.apply_tool(ui.ctx());
                return;
            }
        }
        let [undo, redo, reset] = cells(upper.shrink2(vec2(INSET, 7.)));
        let (can_undo, can_redo, can_reset, reset_label, reset_hint) =
            if let Activity::Compose(draft) = &self.editor.activity {
                let (undo, redo) = draft.history_available();
                (undo, redo, true, "重置", "重置构图")
            } else {
                let Some(photo) = self.photo() else { return };
                let (enabled, name, hint) = if ai {
                    (
                        self.editor.ai_remove.ai_patch_count > 0,
                        "清空消除",
                        "仅清空 AI 消除，保留图章与修复",
                    )
                } else if self.editor.activity.manual() == Some(Tool::Liquify) {
                    (
                        self.editor.tools.can_reset_liquify(),
                        "重置",
                        "重置液化、冻结区域和固定边缘",
                    )
                } else {
                    (
                        self.editor.tools.repair_count > 0,
                        "清空",
                        "清空全部图章、修复和 AI 消除记录",
                    )
                };
                (
                    photo.history.can_undo(),
                    photo.history.can_redo(),
                    enabled,
                    name,
                    hint,
                )
            };
        let look = |enabled| {
            if enabled && !busy && !selection {
                Look::Box
            } else {
                Look::Off
            }
        };
        let undo = button(ui, undo, "undo-2", "撤销", "撤销", look(can_undo)).clicked();
        let redo = button(ui, redo, "redo-2", "重做", "重做", look(can_redo)).clicked();
        let reset = button(
            ui,
            reset,
            if reset_label == "重置" {
                "rotate-ccw"
            } else {
                "trash-2"
            },
            reset_label,
            reset_hint,
            look(can_reset),
        )
        .clicked();
        if !undo && !redo && !reset {
            return;
        }
        if self.editor.activity.is_composing() {
            self.edit_crop_history(undo, redo);
        } else if undo || redo {
            self.history(if undo {
                HistoryAction::Undo
            } else {
                HistoryAction::Redo
            });
        } else if ai {
            let mut spec =
                SubmitSpec::new(pm_sdk::AiRemoveRequest::ClearAiPatches, "清空 AI 消除…");
            spec.history_label = Some("清空 AI 消除");
            self.submit_ai_remove(ui.ctx(), spec);
        } else {
            self.tool(if self.editor.activity.manual() == Some(Tool::Liquify) {
                tools::Action::Reset
            } else {
                tools::Action::ClearRepair
            });
        }
    }
}

fn cells<const N: usize>(r: Rect) -> [Rect; N] {
    let step = (r.width() + 6.) / N as f32;
    std::array::from_fn(|i| {
        r.with_min_x(r.left() + step * i as f32)
            .with_max_x(r.left() + step * (i + 1) as f32 - 6.)
    })
}
