//! Desktop orchestration for `Activity::AiRemove` (lock-free AI Object & Passerby Removal).

mod exit;

use super::*;
use crate::{
    ai_remove::{PanelEvent, SubmitSpec},
    i18n::{is_en, tr},
};
use pm_sdk::CancellationToken;

impl Desktop {
    pub(super) fn toggle_ai_remove(&mut self) {
        if self.editor.activity.is_ai_removing() {
            self.finish_exclusive_activity(true);
            return;
        }
        if self.editor.is_modal_busy()
            || self.editor.restore_tools
            || self.workspace.gallery
            || self.editor.info.is_none()
        {
            return;
        }
        if !self.finish_exclusive_activity(true) {
            return;
        }
        self.commit(None);
        let Some(photo) = self.photo().cloned() else {
            return;
        };
        let before = photo.tool_state.clone();
        self.workspace.open_tool_panel();
        let e = &mut self.editor;
        e.picking_color = false;
        e.color_sample = None;
        e.before = false;
        e.before_key = false;
        e.canvas.original = false;
        e.canvas.split = false;
        e.activity = Activity::AiRemove { before };
        e.ai_remove.on_enter(&self.worker, &photo);
        self.error = None;
    }

    fn finish_ai_remove(&mut self, accept: bool) -> bool {
        if !self.editor.activity.is_ai_removing() {
            return true;
        }
        if accept && self.editor.ai_remove.is_busy() {
            self.error = Some(tr("AI 消除正在处理中，请稍候或先点击「取消任务」").into());
            return false;
        }
        self.editor.ai_remove.cancel_active_silent();
        let Activity::AiRemove { before } = std::mem::take(&mut self.editor.activity) else {
            return true;
        };
        self.workspace.folded = self.workspace.folded_before_tool;
        self.editor.ai_remove.clear_selection();
        self.editor.ai_remove.erase_back = false;
        self.editor.before = false;
        self.editor.before_key = false;
        self.editor.canvas.original = false;
        self.editor.canvas.split = false;
        self.worker.reset_ai_remove_photo();
        self.worker.unload_ai_remove_models();

        if !accept {
            if let Some(photo) = self
                .doc
                .as_mut()
                .and_then(|d| d.project.photos.get_mut(self.editor.index))
            {
                if tools::cancel_repair_state(&mut photo.tool_state, before) {
                    self.editor.gesture = true;
                    self.editor.edit += 1;
                    self.editor.sync_tools = true;
                    self.editor.restore_tools = true;
                    self.commit(Some("取消 AI 消除"));
                }
            }
        }
        true
    }

    pub(super) fn poll_ai_remove(&mut self, ctx: &egui::Context) {
        if !self.editor.activity.is_ai_removing() {
            return;
        }
        self.editor.ai_remove.poll_availability();
        // Restoring the photo changes the SDK repair revision, even with the inspector hidden.
        if !self.editor.restore_tools && self.editor.info.is_some() && !self.editor.tool_pending {
            if let Some(spec) = self.editor.ai_remove.next_mask_edit() {
                self.submit_ai_remove(ctx, spec);
            } else if let Some(spec) = self.editor.ai_remove.next_queued_spec() {
                self.submit_ai_remove(ctx, spec);
            }
        }
    }

    pub(super) fn ai_remove_panel(&mut self, ui: &mut egui::Ui) {
        let analysis_ready = self.editor.analysis_rev > 0
            || self
                .editor
                .info
                .as_ref()
                .is_some_and(|i| i.ai_analysis.is_some());
        self.editor.ai_remove.analysis_ready = analysis_ready;
        self.editor.ai_remove.analysis_pending = self.editor.tools.local_masks_pending;
        let footer_h = self.tool_footer_height();
        if let Some(ev) = self.editor.ai_remove.panel(ui, footer_h) {
            self.handle_ai_remove_event(ui.ctx(), ev);
        }
        if self.editor.activity.is_ai_removing() {
            self.tool_footer(ui);
        }
    }

    pub(super) fn handle_ai_remove_event(&mut self, ctx: &egui::Context, event: PanelEvent) {
        match event {
            PanelEvent::Submit(spec) => {
                self.dismiss_tool_exit();
                self.submit_ai_remove(ctx, spec);
            }
            PanelEvent::CancelTask => {
                if self.editor.ai_remove.cancel_active() {
                    self.worker.reset_ai_remove_photo();
                    self.editor.restore_tools = true;
                }
                ctx.request_repaint();
            }
            PanelEvent::RecheckModels => {
                self.editor.ai_remove.recheck_models(&self.worker);
            }
            PanelEvent::RequestAnalysis => {
                if !self.editor.tools.local_masks_pending {
                    let interest = CancellationToken::default();
                    if let Err(err) = self.worker.analyze(self.editor.source, false, interest) {
                        self.error = Some(if is_en() {
                            format!("Failed to start portrait subject detection · {err:#}")
                        } else {
                            format!("无法启动人像主体识别 · {err:#}")
                        });
                    } else {
                        self.editor.tools.local_masks_pending = true;
                        self.editor.ai_remove.analysis_pending = true;
                    }
                }
            }
            PanelEvent::Apply => self.apply_tool(ctx),
            PanelEvent::RequestClose => {
                self.request_tool_exit();
                ctx.request_repaint();
            }
            PanelEvent::Compare => self.editor.before = true,
            PanelEvent::Reprocess => {
                if self.editor.ai_remove.can_reprocess() {
                    let edits = self.editor.ai_remove.take_last_mask();
                    let previous = self.editor.edit;
                    self.history(HistoryAction::Undo);
                    if previous != self.editor.edit {
                        self.dismiss_tool_exit();
                        self.editor.ai_remove.restore_mask(edits);
                        ctx.request_repaint();
                    }
                }
            }
            PanelEvent::ClearSelection => {
                self.dismiss_tool_exit();
                let spec = self.editor.ai_remove.clear_current_selection_spec();
                self.submit_ai_remove(ctx, spec);
                ctx.request_repaint();
            }
            PanelEvent::ClearPasserbyBrush => {
                self.dismiss_tool_exit();
                let spec = self.editor.ai_remove.clear_passerby_brush_spec();
                self.submit_ai_remove(ctx, spec);
                ctx.request_repaint();
            }
            PanelEvent::UndoMask => {
                self.dismiss_tool_exit();
                if let Some(spec) = self.editor.ai_remove.undo_mask_edit() {
                    self.submit_ai_remove(ctx, spec);
                }
                ctx.request_repaint();
            }
            PanelEvent::RedoMask => {
                self.dismiss_tool_exit();
                if let Some(spec) = self.editor.ai_remove.redo_mask_edit() {
                    self.submit_ai_remove(ctx, spec);
                }
                ctx.request_repaint();
            }
        }
    }

    pub(super) fn submit_ai_remove(&mut self, ctx: &egui::Context, spec: SubmitSpec) {
        if self.editor.info.is_none()
            || self.editor.tool_pending
            || !self.editor.activity.is_ai_removing()
        {
            return;
        }
        // Queue rapid consecutive brush strokes or follow-up actions instead of dropping them!
        if self.editor.ai_remove.task_running() {
            if !self.editor.ai_remove.is_heavy_busy() {
                self.editor.ai_remove.enqueue_spec(spec);
                ctx.request_repaint();
            }
            return;
        }
        self.commit(None);
        let Some(photo) = self.photo() else {
            return;
        };
        let restore_tools = self.editor.restore_tools;
        let snapshot = render::snapshot(photo, restore_tools);
        let (seq, cancel) = self.editor.ai_remove.begin_task(&spec);
        crate::trace::ui_trigger(
            "ai_remove",
            format!("seq={seq}"),
            format!("source={}", self.editor.source),
        );
        match self.worker.submit_ai_remove(
            self.editor.source,
            seq,
            Box::new(snapshot),
            restore_tools,
            spec.request,
            cancel,
        ) {
            Ok(()) => {
                self.error = None;
                ctx.request_repaint();
            }
            Err(err) => {
                if self.editor.ai_remove.cancel_active() {
                    self.worker.reset_ai_remove_photo();
                }
                self.error = Some(err.to_string());
            }
        }
    }

    pub(super) fn finish_ai_remove_event(
        &mut self,
        ctx: &egui::Context,
        seq: u64,
        result: Result<render::AiRemoveDelivery>,
    ) {
        let effect = self.editor.ai_remove.apply_delivery(ctx, seq, result);
        if let Some(err) = effect.error {
            if self.editor.ai_remove.replay_paused() {
                self.worker.reset_ai_remove_photo();
            }
            self.error = Some(err);
        }
        if let Some((tool_state, label)) = effect.commit_repair {
            if let Some(photo) = self
                .doc
                .as_mut()
                .and_then(|d| d.project.photos.get_mut(self.editor.index))
            {
                // The worker's render snapshot can omit unrelated tools, including manualLiquify.
                tools::cancel_repair_state(&mut photo.tool_state, tool_state);
                self.editor.tools.repair_count = self.editor.ai_remove.repair_count;
                self.editor.restore_tools = false;
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.error = None;
                self.commit(Some(label));
                if !self.photo().is_some_and(|photo| {
                    let history = &photo.history;
                    history.can_undo()
                        && history.steps().get(history.cursor()).is_some_and(|step| {
                            step.label == label
                                && step.snapshot.tool_state[tools::REPAIR_KEY]
                                    == photo.tool_state[tools::REPAIR_KEY]
                        })
                }) {
                    self.editor.ai_remove.take_last_mask();
                }
            }
        }
        if let Some(follow_up) = effect.follow_up {
            self.submit_ai_remove(ctx, follow_up);
        } else if let Some(next) = self.editor.ai_remove.next_mask_edit() {
            self.submit_ai_remove(ctx, next);
        } else if let Some(queued) = self.editor.ai_remove.next_queued_spec() {
            self.submit_ai_remove(ctx, queued);
        }
        ctx.request_repaint();
    }
}
