use super::{Activity, Desktop, HistoryAction};
use crate::composition::{Action, Composition};
use pm_engine::{crop::SourceSize, project::PhotoEntry};

fn has_manual_tools(photo: &PhotoEntry) -> bool {
    !photo.tool_state["manualLiquify"].is_null() || !photo.tool_state["manualRepair"].is_null()
}

impl Desktop {
    // Completion belongs to the session even while the inspector is folded.
    pub(super) fn poll_composition(&mut self, ctx: &egui::Context) {
        if ctx
            .data_mut(|d| d.remove_temp::<bool>(egui::Id::new("pm-open-composition")))
            .unwrap_or(false)
        {
            if !self.editor.activity.is_composing() {
                self.toggle_crop();
            }
            return;
        }
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return;
        };
        let previous = draft.lens();
        draft.poll();
        draft.track_draft(ctx);
        let current = draft.lens();
        if previous != current {
            draft.rendered_lens = current;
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
        let current = draft.lens();
        if previous != current {
            draft.rendered_lens = current;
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
            let current = draft.lens();
            if previous != current {
                draft.rendered_lens = current;
                self.editor.edit += 1;
                self.editor.failed = None;
            }
        } else if self.workspace.tool_exit {
            // Second Esc while the exit prompt is already up confirms discarding the crop draft
            // instead of toggling `tool_exit` in an endless cancel/dismiss loop.
            self.complete_tool(false);
        } else {
            self.request_tool_exit();
        }
    }

    pub(super) fn toggle_crop(&mut self) {
        if self.editor.activity.is_composing() {
            self.finish_exclusive_activity(true);
            return;
        }
        if self.editor.is_modal_busy() || self.workspace.gallery {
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
        let cropped = params.crop != Default::default();
        let restore = cropped && has_manual_tools(photo);
        self.workspace.open_tool_panel();
        let e = &mut self.editor;
        e.picking_color = false;
        e.color_sample = None;
        e.before = false;
        let mut draft = Box::new(Composition::new(params, source));
        let rewound = cropped
            || e.restore_tools
            || e.canvas
                .displayed
                .is_none_or(|t| t.region.is_some() || t.original || t.split);
        draft.canvas_rewound = rewound;
        e.activity = Activity::Compose(draft);
        e.canvas.fit();
        e.canvas.original = false;
        e.canvas.split = false;
        // Rebuild the full workspace before showing a draft with pending manual layers.
        if rewound {
            e.canvas = Default::default();
            e.edit += 1;
            // A view change alone does not change the manual layers' coordinate space.
            e.restore_tools |= restore;
        }
        e.failed = None;
        e.changed_at = None;
    }

    pub(super) fn finish_crop(&mut self, accept: bool) -> bool {
        let source = self.editor.info.as_ref().map(|info| SourceSize {
            width: info.width,
            height: info.height,
        });
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return true;
        };
        let start = std::time::Instant::now();
        let photo = &mut self.doc.as_mut().unwrap().project.photos[e.index];
        let params_changed = accept && draft.changed(&photo.params);
        if accept && !draft.apply(photo) {
            return false;
        }
        let canvas_rewound = draft.canvas_rewound;
        let rendered_lens = draft.rendered_lens;
        let target_lens = source.map_or(
            [
                photo.params.keystone_v,
                photo.params.keystone_h,
                photo.params.distortion,
            ],
            |src| Composition::oriented_lens_for(&photo.params, src),
        );
        let lens_matches_canvas = rendered_lens == target_lens;
        e.activity = Activity::Adjust;
        self.workspace.tool_exit = false;
        self.workspace.tool_discard = false;
        self.workspace.folded = self.workspace.folded_before_tool;

        // Clean Cancel or untouched Apply when the canvas texture was never rewound or lens-mutated:
        // preserve zoom/pan, high-res tiles, and comparison cache with 0 ms overhead and 0 history noise.
        if !params_changed && !canvas_rewound && lens_matches_canvas {
            return true;
        }

        e.canvas.fit();
        e.edit += 1;
        // The draft uses the full source. A quick confirmation may still owe its replay.
        let manual = has_manual_tools(photo);
        e.restore_tools |= manual && photo.params.crop != Default::default();
        e.sync_tools |= manual && params_changed;
        e.failed = None;
        e.changed_at = params_changed.then_some(start);
        if let Some(source) = source {
            let reused = if lens_matches_canvas {
                e.canvas.confirm_crop(photo.params.crop, source)
            } else {
                // Draft changed keystone/distortion and was cancelled: drop stale preview texture
                // instead of linearly UV-cropping an un-cancelled keystone/distortion frame.
                e.canvas = Default::default();
                e.canvas.fit();
                false
            };
            e.overlay_fingerprint = None;
            e.overlay_cache.clear();
            e.overlay_requested = None;
            e.masks.invalidate_projection();
            if let Some(size) = e.canvas.size {
                e.tools.set_size(size.width, size.height);
            }
            if self.display.trace {
                eprintln!("[crop] source={} edit={} accept={accept} changed={params_changed} reused={reused} manual={manual} prepare_ms={:.3}", e.source, e.edit, start.elapsed().as_secs_f64()*1000.);
            }
        }
        e.gesture = params_changed;
        if params_changed {
            self.commit(Some("构图调整"));
        }
        true
    }

    pub(super) fn composition_panel(&mut self, ui: &mut egui::Ui) {
        let footer_h = self.tool_footer_height();
        let e = &mut self.editor;
        let Activity::Compose(draft) = &mut e.activity else {
            return;
        };
        let previous = draft.lens();
        let choice = draft.panel(ui, footer_h);
        let current = draft.lens();
        if previous != current {
            draft.rendered_lens = current;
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
