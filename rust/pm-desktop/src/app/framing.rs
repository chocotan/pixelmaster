use super::{Activity, Desktop, HistoryAction};
use crate::composition::{Action, Composition};
use pm_engine::crop::SourceSize;

impl Desktop {
    // Completion belongs to the session even while the inspector is folded.
    pub(super) fn poll_composition(&mut self, ctx: &egui::Context) {
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return;
        };
        let previous = draft.lens();
        draft.poll();
        draft.track_draft(ctx);
        if previous != draft.lens() {
            e.edit += 1;
            e.failed = None;
        }
    }

    pub(super) fn crop_history(&mut self, action: HistoryAction) {
        if !matches!(action, HistoryAction::Undo | HistoryAction::Redo) {
            return;
        }
        self.edit_crop_history(
            matches!(action, HistoryAction::Undo),
            matches!(action, HistoryAction::Redo),
        );
    }

    pub(super) fn edit_crop_history(&mut self, undo: bool, redo: bool) {
        let Activity::Compose(draft) = &mut self.editor.activity else {
            return;
        };
        let previous = draft.lens();
        draft.edit_history(undo, redo);
        if previous != draft.lens() {
            self.editor.edit += 1;
            self.editor.failed = None;
        }
        self.dismiss_tool_exit();
    }

    pub(super) fn cancel_crop_or_gesture(&mut self) {
        let Activity::Compose(draft) = &mut self.editor.activity else {
            return;
        };
        let previous = draft.lens();
        if draft.cancel_transient() {
            if previous != draft.lens() {
                self.editor.edit += 1;
                self.editor.failed = None;
            }
        } else {
            self.request_tool_exit();
        }
    }

    pub(super) fn toggle_crop(&mut self) {
        if self.editor.activity.is_composing() {
            self.finish_exclusive_activity(true);
            return;
        }
        if self.editor.is_modal_busy() || self.editor.restore_tools || self.workspace.gallery {
            return;
        }
        let Some(info) = self.editor.info.as_ref() else {
            return;
        };
        let source = SourceSize {
            width: info.width,
            height: info.height,
        };
        if !self.finish_exclusive_activity(true) {
            return;
        }
        self.commit(None);
        let Some(photo) = self.photo() else {
            return;
        };
        let params = photo.params;
        self.workspace.open_tool_panel();
        let e = &mut self.editor;
        e.picking_color = false;
        e.color_sample = None;
        e.before = false;
        e.activity = Activity::Compose(Box::new(Composition::new(params, source)));
        e.canvas.fit();
        e.canvas.original = false;
        e.canvas.split = false;
        // A previously cropped image or zoom tile cannot serve as the full working area.
        if params.crop != Default::default()
            || e.canvas
                .displayed
                .is_none_or(|t| t.region.is_some() || t.original || t.split)
        {
            e.canvas = Default::default();
            e.edit += 1;
            e.restore_tools = true;
        }
        e.failed = None;
        e.changed_at = None;
    }

    pub(super) fn finish_crop(&mut self, accept: bool) -> bool {
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return true;
        };
        let start = std::time::Instant::now();
        let photo = &mut self.doc.as_mut().unwrap().project.photos[e.index];
        if accept && !draft.apply(photo) {
            return false;
        }
        e.activity = Activity::Adjust;
        self.workspace.tool_exit = false;
        self.workspace.tool_discard = false;
        self.workspace.folded = self.workspace.folded_before_tool;
        e.canvas.fit();
        e.edit += 1;
        // An empty tool stack needs no snapshot replay. The direct renderer uses
        // the new crop dimensions and can present in this same window frame.
        let manual = !photo.tool_state["manualLiquify"].is_null()
            || !photo.tool_state["manualRepair"].is_null();
        e.restore_tools |= manual;
        e.sync_tools |= manual;
        e.failed = None;
        e.changed_at = Some(start);
        if let Some(info) = &e.info {
            let source = SourceSize {
                width: info.width,
                height: info.height,
            };
            let reused = e.canvas.confirm_crop(photo.params.crop, source);
            e.overlay_fingerprint = None;
            e.overlay_cache.clear();
            e.overlay_requested = None;
            e.masks.invalidate_projection();
            if let Some(size) = e.canvas.size {
                e.tools.set_size(size.width, size.height);
            }
            if self.display.trace {
                eprintln!("[crop] source={} edit={} accept={accept} reused={reused} manual={manual} prepare_ms={:.3}", e.source, e.edit, start.elapsed().as_secs_f64()*1000.);
            }
        }
        e.gesture = accept;
        self.commit(Some("构图调整"));
        true
    }

    pub(super) fn composition_panel(&mut self, ui: &mut egui::Ui) {
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return;
        };
        let previous = draft.lens();
        let choice = draft.panel(ui, Self::TOOL_FOOTER);
        if previous != draft.lens() {
            e.edit += 1;
            e.failed = None;
        }
        match choice {
            Some(Action::Auto(mode)) => {
                let photo = &self.doc.as_ref().unwrap().project.photos[e.index];
                draft.estimate(mode, &self.worker, e.source, photo);
            }
            Some(Action::Cancel) => self.request_tool_exit(),
            None => (),
        }
        if self.editor.activity.is_composing() {
            self.tool_footer(ui);
        }
    }
}
