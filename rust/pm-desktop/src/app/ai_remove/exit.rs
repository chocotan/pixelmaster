use crate::shortcuts::CommandId as Cmd;
use super::*;
use crate::{
    i18n::tr,
    layout::{INSET, PANEL_FOOTER},
    library::widgets::Palette,
    widgets::{line, Btn, Look},
};
use egui::{vec2, Align2, FontId, Rect, Ui};

impl Desktop {
    pub(in crate::app) fn tool_footer_height(&self) -> f32 {
        let manual = self.editor.activity.manual().is_some();
        if self.workspace.tool_exit && !manual && !self.editor.is_modal_busy() {
            PANEL_FOOTER + 40.
        } else {
            PANEL_FOOTER
        }
    }

    pub(in crate::app) fn apply_tool(&mut self, ctx: &egui::Context) {
        if self.editor.activity.manual().is_some() {
            self.close_tool(ToolDecision::Apply);
            ctx.request_repaint();
            return;
        }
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
            self.complete_tool(ToolDecision::Apply);
        }
        ctx.request_repaint();
    }

    pub(in crate::app) fn tool_footer(&mut self, ui: &mut Ui) {
        let r = ui.max_rect();
        let footer_h = self.tool_footer_height();
        let area = r.with_min_y(r.bottom() - footer_h);
        let ai = self.editor.activity.is_ai_removing();
        let manual = self.editor.activity.manual();
        let manual_exit = manual.and_then(|_| self.editor.tools.pending_exit());
        let manual_visibly_busy = manual.is_some()
            && (self.editor.tools.is_visibly_busy(self.editor.tool_pending)
                || manual_exit.is_some());
        let busy = if ai {
            self.editor.ai_remove.is_heavy_busy()
        } else {
            self.editor.is_visual_modal_busy()
        };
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
        } else if let Some(exit) = manual_exit {
            match exit {
                tools::PendingManualExit::Apply => "正在应用…",
                tools::PendingManualExit::SwitchTool(_) => "正在切换…",
                tools::PendingManualExit::Cancel => "应用",
            }
        } else if manual_visibly_busy {
            self.editor
                .tools
                .pending_status(self.editor.tool_pending)
                .unwrap_or("处理中…")
        } else {
            "应用"
        };
        let bar = area
            .with_min_y(r.bottom() - PANEL_FOOTER)
            .shrink2(vec2(INSET, 7.));
        let upper = area.with_max_y(bar.top() - 7.);
        line(ui, area.left_top(), area.right_top());
        if self.workspace.tool_exit && manual.is_none() && !self.editor.is_modal_busy() {
            let p = Palette::get(ui.ctx());
            let message = if selection {
                if paused {
                    "选区恢复已暂停，是否重新恢复？"
                } else {
                    "选区尚未处理，是否开始消除？"
                }
            } else {
                "本次修改尚未应用，请先选择。"
            };
            ui.painter().rect_filled(upper.shrink(1.), 0, p.selected);
            ui.painter().text(
                upper.left_center() + vec2(INSET, 0.),
                Align2::LEFT_CENTER,
                tr(message),
                FontId::proportional(13.),
                p.text,
            );
            let [stay, discard, apply] = cells(bar);
            if Btn::new("继续编辑")
                .id(ui.id().with("tool-exit-stay"))
                .show(ui, stay, Look::Box)
                .clicked()
            {
                self.dismiss_tool_exit();
                ui.ctx().request_repaint();
            } else if Btn::new(if selection {
                "放弃选区"
            } else {
                "放弃修改"
            })
            .id(ui.id().with("tool-exit-discard"))
            .hint(if selection {
                "放弃当前选区，保留已完成的消除"
            } else {
                "放弃本次修改并关闭工具"
            })
            .show(ui, discard, Look::Box)
            .clicked()
            {
                if selection {
                    self.dismiss_tool_exit();
                    self.editor.ai_remove.discard_selection();
                    self.worker.reset_ai_remove_photo();
                    if self.has_tool_edits() {
                        self.workspace.tool_exit = true;
                    }
                } else {
                    self.complete_tool(ToolDecision::Discard);
                }
                ui.ctx().request_repaint();
            } else if Btn::new(label)
                .id(ui.id().with("tool-exit-apply"))
                .show(ui, apply, primary)
                .clicked()
            {
                self.apply_tool(ui.ctx());
            }
            return;
        }
        let gap = 6.;
        let reset_w = if selection {
            86.
        } else if crate::i18n::is_en() {
            78.
        } else {
            74.
        };
        let cancel_w = if busy { 84. } else { 74. };
        let reset_rect = bar.with_max_x(bar.left() + reset_w);
        let cancel_rect = Rect::from_min_max(
            egui::pos2(reset_rect.right() + gap, bar.top()),
            egui::pos2(reset_rect.right() + gap + cancel_w, bar.bottom()),
        );
        let apply_rect = bar.with_min_x(cancel_rect.right() + gap);

        let mask_editing = ai && selection;
        let (can_reset, reset_label, reset_hint) = if self.editor.activity.is_composing() {
            (true, "重置", "重置构图")
        } else if mask_editing {
            (
                self.editor.ai_remove.has_selection(),
                "清空选区",
                "一键清空当前未消除的选区",
            )
        } else if ai {
            (
                self.editor.ai_remove.ai_patch_count > 0,
                "清空消除",
                "仅清空 AI 消除，保留图章与修复",
            )
        } else if manual == Some(Tool::Liquify) {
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
        let row_busy = busy || manual_visibly_busy;
        let reset_look = if can_reset && !row_busy && (!selection || mask_editing) {
            Look::Box
        } else {
            Look::Off
        };
        let reset_icon = if reset_label == "重置" {
            "rotate-ccw"
        } else if reset_label == "清空选区" {
            "x-circle"
        } else {
            "trash-2"
        };
        if Btn::new(reset_label)
            .leading(reset_icon)
            .id(ui.id().with("tool-footer-reset"))
            .hint(reset_hint)
            .show(ui, reset_rect, reset_look)
            .clicked()
        {
            if self.editor.activity.is_composing() {
                self.edit_crop_history(false, false);
            } else if mask_editing {
                self.handle_ai_remove_event(ui.ctx(), crate::ai_remove::PanelEvent::ClearSelection);
            } else if ai {
                let mut spec =
                    SubmitSpec::new(pm_sdk::AiRemoveRequest::ClearAiPatches, "清空 AI 消除…");
                spec.history_label = Some("清空 AI 消除");
                self.submit_ai_remove(ui.ctx(), spec);
            } else {
                self.tool(if manual == Some(Tool::Liquify) {
                    tools::Action::Reset
                } else {
                    tools::Action::ClearRepair
                });
            }
            return;
        }

        if busy {
            let busy_lbl = if ai {
                self.editor.ai_remove.busy_label().unwrap_or("处理中…")
            } else {
                "处理中…"
            };
            Btn::new(busy_lbl)
                .id(ui.id().with("tool-footer-apply"))
                .show(ui, apply_rect, Look::Off);
            if Btn::new("取消任务")
                .id(ui.id().with("tool-footer-cancel"))
                .hint(&Cmd::ToolCancel.hint(tr("停止当前操作并保留编辑")))
                .show(ui, cancel_rect, Look::Box)
                .clicked()
            {
                if ai {
                    self.handle_ai_remove_event(ui.ctx(), PanelEvent::CancelTask);
                } else {
                    self.cancel_crop_or_gesture();
                }
                ui.ctx().request_repaint();
            }
        } else {
            let cancel_label = if matches!(manual_exit, Some(tools::PendingManualExit::Cancel)) {
                "正在取消…"
            } else {
                "取消"
            };
            let cancel_hint = if manual.is_some() {
                tr("放弃本次修改并关闭工具")
            } else {
                tr("取消")
            };
            let cancel_look = if matches!(manual_exit, Some(tools::PendingManualExit::Cancel)) {
                Look::Active
            } else {
                Look::Box
            };
            if Btn::new(cancel_label)
                .id(ui.id().with("tool-footer-cancel"))
                .hint(&Cmd::ToolCancel.hint(cancel_hint))
                .show(ui, cancel_rect, cancel_look)
                .clicked()
            {
                self.request_tool_exit();
                ui.ctx().request_repaint();
                return;
            }
            let hint = if paused {
                tr("恢复上次选区")
            } else if selection {
                tr("按当前选区执行消除")
            } else {
                tr("应用")
            };
            if Btn::new(label)
                .id(ui.id().with("tool-footer-apply"))
                .hint(&Cmd::ToolApply.hint(hint))
                .show(ui, apply_rect, primary)
                .clicked()
            {
                self.apply_tool(ui.ctx());
            }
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
