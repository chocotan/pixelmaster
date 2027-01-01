use super::*;

enum ManualClose {
    Closed,
    Drawing,
    Queued,
}

impl Desktop {
    pub(super) fn activate_tool(&mut self, tool: Tool) {
        if self.editor.is_visual_modal_busy() {
            return;
        }
        if let Some(current) = self.editor.activity.manual() {
            if current == tool {
                self.close_tool(ToolDecision::Apply);
                return;
            }
            if self.editor.tool_pending {
                self.editor
                    .tools
                    .queue_exit(tools::PendingManualExit::SwitchTool(tool));
                return;
            }
            // Manual strokes are already recorded in photo.history; switch in 1 click.
            self.finish_manual(ToolDecision::Apply);
            self.enter_manual_tool(tool);
            return;
        }
        if self.editor.tool_pending || !self.settle_activity() {
            return;
        }
        self.enter_manual_tool(tool);
    }

    fn enter_manual_tool(&mut self, tool: Tool) {
        self.commit(None);
        let Some(photo) = self.photo() else { return };
        let before = photo.tool_state.clone();
        self.workspace.last_manual_tool = tool;
        self.workspace.open_tool_panel();
        self.dismiss_tool_exit();
        self.editor.activity = Activity::Manual { tool, before };
        self.editor.tools.reset_interaction();
        self.editor.canvas.split = false;
        self.editor.picking_color = false;
        self.editor.color_sample = None;
    }

    /// An explicit button/key already has its own feedback. A navigation attempt
    /// also needs to tell the caller whether it can continue immediately.
    pub(super) fn close_tool(&mut self, decision: ToolDecision) {
        if self.editor.activity.manual().is_some() {
            self.close_manual(decision);
        } else if decision == ToolDecision::Apply {
            self.complete_tool(decision);
        } else {
            self.request_tool_exit();
        }
    }

    pub(super) fn leave_manual(&mut self, decision: ToolDecision) -> bool {
        let message = match self.close_manual(decision) {
            ManualClose::Closed => return true,
            ManualClose::Drawing => crate::i18n::tr("请先完成当前笔触"),
            ManualClose::Queued => match decision {
                ToolDecision::Apply => crate::i18n::tr("正在提交上一笔，完成后自动关闭"),
                ToolDecision::Discard => crate::i18n::tr("正在取消当前修改…"),
            },
        };
        self.notify(message);
        false
    }

    fn close_manual(&mut self, decision: ToolDecision) -> ManualClose {
        if self.editor.tools.stroke_active() {
            if decision == ToolDecision::Apply {
                return ManualClose::Drawing;
            }
            self.editor.tools.cancel_stroke();
        }
        if self.editor.tool_pending {
            self.editor.tools.queue_exit(match decision {
                ToolDecision::Apply => tools::PendingManualExit::Apply,
                ToolDecision::Discard => tools::PendingManualExit::Cancel,
            });
            return ManualClose::Queued;
        }
        self.finish_manual(decision);
        ManualClose::Closed
    }

    pub(super) fn finish_manual(&mut self, decision: ToolDecision) {
        if self.editor.tool_pending || self.editor.activity.manual().is_none() {
            return;
        }
        let Activity::Manual { tool, before } = std::mem::take(&mut self.editor.activity) else {
            return;
        };
        self.dismiss_tool_exit();
        self.workspace.folded = self.workspace.folded_before_tool;
        self.editor.tools.reset_interaction();
        self.editor.liquify_base_requested = None;
        self.editor.liquify_commit_until_edit = None;
        self.editor.canvas.set_live_liquify(None);
        self.display.clear_live_liquify();
        if decision == ToolDecision::Discard {
            let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
            if tool.cancel(&mut photo.tool_state, before) {
                self.editor.gesture = true;
                self.editor.edit += 1;
                self.editor.sync_tools = true;
                self.editor.restore_tools = true;
                let history_label = format!("取消{}修改", tool.label());
                self.commit(Some(&history_label));
                self.notify(if crate::i18n::is_en() {
                    format!(
                        "Canceled {} edits · {} to restore",
                        crate::i18n::tr(tool.label()), crate::shortcuts::CommandId::Undo.label()
                    )
                } else {
                    format!("已取消{}修改 · {} 可恢复", tool.label(), crate::shortcuts::CommandId::Undo.label())
                });
            }
        }
    }

    pub(super) fn tool(&mut self, action: tools::Action) {
        if self.editor.restore_tools || self.editor.info.is_none() {
            return;
        }
        if self.editor.tool_pending {
            // Queue rapid back-to-back Liquify strokes seamlessly while the previous stroke persists.
            if let tools::Action::Dabs { dabs } = action {
                self.editor.tools.queue_liquify_dabs(dabs);
                self.editor.liquify_commit_until_edit = Some(self.editor.edit + 2);
            }
            return;
        }
        self.dismiss_tool_exit();
        self.editor.tools.clear_pending_exit();
        self.commit(None);
        let Some(photo) = self.photo() else { return };
        let photo = Box::new(render::snapshot(photo, true));
        // Abort stale in-flight preview renders so Command::Tool runs without head-of-line delay.
        if !self.editor.tools.local_masks_pending {
            self.editor.cancel_preview(&self.worker);
        }
        let committing_liquify_dabs = matches!(action, tools::Action::Dabs { .. });
        let needs_sync = !matches!(
            action,
            tools::Action::Dabs { .. } | tools::Action::SetPinEdges { .. }
        ) && self.editor.activity.manual().is_some_and(Tool::needs_sync);
        let tool_kind = if committing_liquify_dabs {
            "liquify_stroke"
        } else {
            "manual_tool"
        };
        crate::trace::ui_trigger(tool_kind, format!("source={}", self.editor.source), "");
        self.editor.tools.begin_pending(&action);
        let cmd = render::Command::Tool {
            source: self.editor.source,
            photo,
            action,
        };
        match self.worker.submit(cmd) {
            Ok(()) => {
                self.editor.tool_pending = true;
                self.editor.tool_pending_needs_sync = needs_sync;
                if committing_liquify_dabs {
                    self.editor.liquify_commit_until_edit = Some(self.editor.edit + 1);
                }
            }
            Err(e) => {
                self.editor.tools.clear_pending();
                self.error = Some(e.to_string());
            }
        }
    }

    pub(super) fn finish_stroke(&mut self, result: Result<serde_json::Value>) {
        self.editor.tool_pending = false;
        let needs_sync = std::mem::take(&mut self.editor.tool_pending_needs_sync);
        self.editor.tools.clear_pending();
        let pending_exit = self.editor.tools.take_pending_exit();
        let Some(tool) = self.editor.activity.manual() else {
            self.editor.tools.clear_queued_liquify_dabs();
            return;
        };
        if matches!(pending_exit, Some(tools::PendingManualExit::Cancel)) {
            self.editor.tools.clear_queued_liquify_dabs();
            let prev_edit = self.editor.edit;
            self.finish_manual(ToolDecision::Discard);
            // The worker session already mutated for this in-flight command; force clean restore.
            self.editor.restore_tools = true;
            self.editor.sync_tools = true;
            if self.editor.edit == prev_edit {
                self.editor.edit += 1;
                self.notify(if crate::i18n::is_en() {
                    format!("Canceled {} edits", crate::i18n::tr(tool.label()))
                } else {
                    format!("已取消{}修改", tool.label())
                });
            }
            return;
        }
        match result {
            Ok(state) => {
                let Some(photo) = self
                    .doc
                    .as_mut()
                    .and_then(|d| d.project.photos.get_mut(self.editor.index))
                else {
                    self.editor.tools.clear_queued_liquify_dabs();
                    return;
                };
                // Between restores each successful repair command adds one stroke or clears all.
                if matches!(tool, Tool::Repair | Tool::Stamp) {
                    self.editor.tools.repair_count = if state["manualRepair"].is_string() {
                        self.editor.tools.repair_count + 1
                    } else {
                        0
                    };
                }
                photo.tool_state = state;
                self.editor.sync_tools = needs_sync;
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.commit(Some(tool.label()));
                // Flush any rapid back-to-back Liquify dabs accumulated while the prior stroke committed.
                let queued = self.editor.tools.take_queued_liquify_dabs();
                if !queued.is_empty() && tool == Tool::Liquify {
                    self.tool(tools::Action::Dabs { dabs: queued });
                    if let Some(exit) = pending_exit {
                        if self.editor.tool_pending {
                            self.editor.tools.queue_exit(exit);
                        } else {
                            self.finish_pending_exit(exit);
                        }
                    }
                    return;
                }
            }
            Err(e) => {
                self.editor.tools.clear_queued_liquify_dabs();
                self.editor.liquify_commit_until_edit = None;
                self.editor.restore_tools = true;
                self.editor.sync_tools = true;
                self.error = Some(if crate::i18n::is_en() {
                    format!("{} not applied · {e:#}", crate::i18n::tr(tool.label()))
                } else {
                    format!("{}未应用 · {e:#}", tool.label())
                });
            }
        }
        if let Some(exit) = pending_exit {
            self.finish_pending_exit(exit);
        }
    }

    fn finish_pending_exit(&mut self, exit: tools::PendingManualExit) {
        match exit {
            tools::PendingManualExit::Apply => self.finish_manual(ToolDecision::Apply),
            tools::PendingManualExit::SwitchTool(next) => {
                self.finish_manual(ToolDecision::Apply);
                self.enter_manual_tool(next);
            }
            // A cancellation is handled before installing the worker result.
            tools::PendingManualExit::Cancel => (),
        }
    }
}
