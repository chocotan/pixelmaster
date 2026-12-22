use super::*;

impl Desktop {
    pub(super) fn activate_tool(&mut self, tool: Tool) {
        if self.editor.is_modal_busy() {
            return;
        }
        let closing = self.editor.activity.manual() == Some(tool);
        if !self.finish_exclusive_activity(true) || closing {
            return;
        }
        self.commit(None);
        let Some(photo) = self.photo() else { return };
        let before = photo.tool_state.clone();
        self.workspace.open_tool_panel();
        self.editor.activity = Activity::Manual { tool, before };
        self.editor.tools.reset_interaction();
        self.editor.canvas.split = false;
        self.editor.picking_color = false;
        self.editor.color_sample = None;
    }

    pub(super) fn close_tool(&mut self, accept: bool) {
        if accept {
            self.complete_tool(true);
        } else {
            self.request_tool_exit();
        }
    }

    pub(super) fn finish_manual(&mut self, accept: bool) {
        if self.editor.tool_pending || self.editor.activity.manual().is_none() {
            return;
        }
        let Activity::Manual { tool, before } = std::mem::take(&mut self.editor.activity) else {
            return;
        };
        self.workspace.folded = self.workspace.folded_before_tool;
        self.editor.tools.reset_interaction();
        self.editor.liquify_base_requested = None;
        self.editor.liquify_commit_until_edit = None;
        self.editor.canvas.set_live_liquify(None);
        self.display.clear_live_liquify();
        if !accept {
            let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
            if tool.cancel(&mut photo.tool_state, before) {
                self.editor.gesture = true;
                self.editor.edit += 1;
                self.editor.sync_tools = true;
                self.editor.restore_tools = true;
                self.commit(Some("取消工具修改"));
            }
        }
    }

    pub(super) fn tool(&mut self, action: tools::Action) {
        if self.editor.tool_pending || self.editor.restore_tools || self.editor.info.is_none() {
            return;
        }
        self.dismiss_tool_exit();
        self.commit(None);
        let Some(photo) = self.photo() else { return };
        let committing_liquify_dabs = matches!(action, tools::Action::Dabs { .. });
        let cmd = render::Command::Tool {
            source: self.editor.source,
            photo: Box::new(render::snapshot(photo, true)),
            action,
        };
        match self.worker.submit(cmd) {
            Ok(()) => {
                self.editor.tool_pending = true;
                self.editor.tool_pending_since = Some(Instant::now());
                if committing_liquify_dabs {
                    self.editor.liquify_commit_until_edit = Some(self.editor.edit + 1);
                }
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    pub(super) fn finish_stroke(&mut self, result: Result<serde_json::Value>) {
        self.editor.tool_pending = false;
        self.editor.tool_pending_since = None;
        let Some(tool) = self.editor.activity.manual() else {
            return;
        };
        match result {
            Ok(state) => {
                let Some(photo) = self
                    .doc
                    .as_mut()
                    .and_then(|d| d.project.photos.get_mut(self.editor.index))
                else {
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
                self.editor.sync_tools = tool.needs_sync();
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.commit(Some(tool.label()));
            }
            Err(e) => {
                self.editor.liquify_commit_until_edit = None;
                self.editor.restore_tools = true;
                self.editor.sync_tools = true;
                self.error = Some(format!("{}未应用 · {e:#}", tool.label()));
            }
        }
    }
}
