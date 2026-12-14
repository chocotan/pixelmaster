use super::{Activity, Desktop};
use crate::composition::{Action, Composition};
use pm_engine::crop::SourceSize;

impl Desktop {
    pub(super) fn crop_busy(&self) -> bool {
        matches!(&self.editor.activity, Activity::Compose(draft) if draft.busy())
    }

    // Completion belongs to the session even while the inspector is folded.
    pub(super) fn poll_composition(&mut self) {
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return;
        };
        let previous = draft.lens();
        draft.poll();
        if previous != draft.lens() {
            e.edit += 1;
            e.failed = None;
        }
    }

    pub(super) fn toggle_crop(&mut self) {
        if self.editor.activity.is_composing() {
            self.finish_crop(true);
            return;
        }
        if self.editor.tool_pending || self.editor.restore_tools || self.workspace.gallery {
            return;
        }
        let Some(info) = self.editor.info.as_ref() else {
            return;
        };
        let source = SourceSize {
            width: info.width,
            height: info.height,
        };
        self.commit(None);
        self.close_tool(true);
        let Some(photo) = self.photo() else {
            return;
        };
        let params = photo.params;
        self.workspace.history = false;
        self.workspace.folded = false;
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
        let photo = &mut self.doc.as_mut().unwrap().project.photos[e.index];
        if accept && !draft.apply(photo) {
            return false;
        }
        e.activity = Activity::Adjust;
        e.canvas.fit();
        e.edit += 1;
        e.restore_tools = true;
        e.sync_tools = true;
        e.failed = None;
        e.changed_at = None;
        e.gesture = accept;
        self.commit(Some("构图调整"));
        true
    }

    pub(super) fn composition_panel(&mut self, ctx: &egui::Context) {
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return;
        };
        let previous = draft.lens();
        let choice = egui::SidePanel::right("inspector")
            .frame(egui::Frame::NONE.fill(ctx.style().visuals.panel_fill))
            .exact_width(crate::layout::INSPECTOR)
            .resizable(false)
            .show(ctx, |ui| draft.panel(ui))
            .inner;
        if previous != draft.lens() {
            e.edit += 1;
            e.failed = None;
        }
        match choice {
            Some(Action::Auto(mode)) => {
                let photo = &self.doc.as_ref().unwrap().project.photos[e.index];
                draft.estimate(mode, &self.worker, e.source, photo);
            }
            Some(action) => {
                self.finish_crop(action == Action::Confirm);
            }
            None => (),
        }
    }
}
