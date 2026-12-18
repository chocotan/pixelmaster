//! Desktop orchestration for `Activity::AiRemove` (lock-free AI Object & Passerby Removal).

use super::*;
use crate::ai_remove::{PanelEvent, SubmitSpec};
use pm_sdk::CancellationToken;

impl Desktop {
    pub(super) fn toggle_ai_remove(&mut self) {
        if self.editor.activity.is_ai_removing() {
            self.finish_ai_remove(true);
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
        self.workspace.folded = false;
        let e = &mut self.editor;
        e.picking_color = false;
        e.color_sample = None;
        e.before = false;
        e.canvas.original = false;
        e.canvas.split = false;
        e.activity = Activity::AiRemove { before };
        e.ai_remove.on_enter(&self.worker, &photo);
        self.error = None;
    }

    pub(super) fn finish_ai_remove(&mut self, accept: bool) -> bool {
        if !self.editor.activity.is_ai_removing() {
            return true;
        }
        if accept && self.editor.ai_remove.is_busy() {
            self.error = Some("AI 消除正在推理中，请等待完成或先点击「取消任务」".into());
            return false;
        }
        self.editor.ai_remove.cancel_active_silent();
        let Activity::AiRemove { before } = std::mem::take(&mut self.editor.activity) else {
            return true;
        };
        self.editor.ai_remove.overlay = None;
        self.editor.ai_remove.points.clear();
        self.editor.ai_remove.box_norm = None;
        self.editor.ai_remove.has_mask = false;
        self.editor.ai_remove.erase_back = false;
        self.editor.ai_remove.passerby_edit_mask = false;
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

    /// Close any exclusive modal activity (`Compose`, `Manual`, `AiRemove`) cleanly.
    pub(super) fn finish_exclusive_activity(&mut self, accept: bool) -> bool {
        match &self.editor.activity {
            Activity::Adjust => true,
            Activity::Compose(_) => self.finish_crop(accept),
            Activity::Manual { .. } => {
                if self.editor.tool_pending {
                    false
                } else {
                    self.close_tool(accept);
                    true
                }
            }
            Activity::AiRemove { .. } => self.finish_ai_remove(accept),
        }
    }

    pub(super) fn ai_remove_panel(&mut self, ctx: &egui::Context) {
        self.editor.ai_remove.poll_availability();
        let analysis_ready = self.editor.analysis_rev > 0
            || self
                .editor
                .info
                .as_ref()
                .is_some_and(|i| i.ai_analysis.is_some());
        self.editor.ai_remove.analysis_ready = analysis_ready;
        self.editor.ai_remove.analysis_pending = self.editor.tools.local_masks_pending;
        let (can_undo, can_redo) = self
            .photo()
            .map(|p| (p.history.can_undo(), p.history.can_redo()))
            .unwrap_or((false, false));
        self.editor.ai_remove.can_undo = can_undo;
        self.editor.ai_remove.can_redo = can_redo;
        let modal = self.leave.is_some()
            || self.export.open
            || self.workspace.sync
            || self.workspace.remove.is_some()
            || self.workspace.preset_name.is_some();

        let p = crate::library::widgets::Palette::get(ctx);
        let mut event = None;
        egui::SidePanel::right("inspector")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_width(crate::layout::INSPECTOR)
            .resizable(false)
            .show(ctx, |ui| {
                if self.editor.info.is_none() || modal {
                    ui.disable();
                }
                if let Some(sc) = self.editor.ai_remove.shortcuts(ui) {
                    event = Some(sc);
                }
                if let Some(ev) = self.editor.ai_remove.panel(ui) {
                    event = Some(ev);
                }
            });
        if let Some(ev) = event {
            self.handle_ai_remove_event(ctx, ev);
        }
    }

    pub(super) fn handle_ai_remove_event(&mut self, ctx: &egui::Context, event: PanelEvent) {
        match event {
            PanelEvent::Submit(spec) => self.submit_ai_remove(ctx, spec),
            PanelEvent::CancelTask => {
                self.editor.ai_remove.cancel_active();
                ctx.request_repaint();
            }
            PanelEvent::RecheckModels => {
                self.editor.ai_remove.recheck_models(&self.worker);
            }
            PanelEvent::RequestAnalysis => {
                if !self.editor.tools.local_masks_pending {
                    let interest = CancellationToken::default();
                    if let Err(err) = self.worker.analyze(self.editor.source, false, interest) {
                        self.error = Some(format!("无法启动人像主体识别 · {err:#}"));
                    } else {
                        self.editor.tools.local_masks_pending = true;
                        self.editor.ai_remove.analysis_pending = true;
                    }
                }
            }
            PanelEvent::History(action) => self.history(action),
            PanelEvent::Close(accept) => {
                self.finish_ai_remove(accept);
                ctx.request_repaint();
            }
        }
    }

    pub(super) fn submit_ai_remove(&mut self, ctx: &egui::Context, spec: SubmitSpec) {
        if self.editor.info.is_none() || self.editor.tool_pending {
            return;
        }
        self.commit(None);
        let Some(photo) = self.photo() else {
            return;
        };
        let restore_tools = self.editor.restore_tools;
        let snapshot = render::snapshot(photo, restore_tools);
        let (seq, cancel) = self.editor.ai_remove.begin_task(&spec);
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
                self.editor.ai_remove.cancel_active_silent();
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
            self.error = Some(err);
        }
        if let Some((tool_state, label)) = effect.commit_repair {
            if let Some(photo) = self
                .doc
                .as_mut()
                .and_then(|d| d.project.photos.get_mut(self.editor.index))
            {
                photo.tool_state = tool_state;
                self.editor.tools.repair_count = self.editor.ai_remove.repair_count;
                self.editor.restore_tools = false;
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.error = None;
                self.commit(Some(label));
            }
        }
        if let Some(follow_up) = effect.follow_up {
            self.submit_ai_remove(ctx, follow_up);
        }
        ctx.request_repaint();
    }
}
