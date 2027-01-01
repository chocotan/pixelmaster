//! The projected baseline and the committed snapshot restored on pointer exit.
use super::{
    AdjustParams, CurveBank, Desktop, EditPreset, HoverPreview, InspectorTab, PhotoEntry,
    PresetUiState,
};
use std::{path::Path, time::Instant};

impl PresetUiState {
    /// Consecutive auditions replace the previous preset. A manual edit starts
    /// a new baseline. Preview and click share this decision.
    pub(super) fn audition_base(
        &self,
        path: &Path,
        params: &AdjustParams,
        curves: &CurveBank,
    ) -> (AdjustParams, CurveBank) {
        if let Some(active) = self
            .active
            .as_ref()
            .filter(|a| a.matches(path, params, curves))
        {
            return (active.base_params, active.base_curves.clone());
        }
        (*params, curves.clone())
    }

    fn start_hover(
        &mut self,
        source: u64,
        photo: &PhotoEntry,
        id: &str,
    ) -> Option<(AdjustParams, CurveBank)> {
        match &mut self.hover {
            Some(h) if h.source == source && h.photo_path == photo.path => {
                h.seen_this_frame = true;
                if h.hovered_id == id {
                    return None;
                }
                h.hovered_id = id.to_owned();
            }
            slot => {
                // Preserve the committed photo for pointer exit and undo, even
                // when the projection itself uses an earlier audition baseline.
                *slot = Some(HoverPreview {
                    source,
                    photo_path: photo.path.clone(),
                    hovered_id: id.to_owned(),
                    saved_params: photo.params,
                    saved_curves: photo.curves.clone(),
                    seen_this_frame: true,
                });
            }
        }
        let saved = self.hover.as_ref()?;
        Some(self.audition_base(&saved.photo_path, &saved.saved_params, &saved.saved_curves))
    }
}

impl Desktop {
    pub(super) fn restore_hover_preview_if_needed(&mut self, ctx: &egui::Context, force: bool) {
        let handle = PresetUiState::handle(ctx);
        let to_restore = {
            let Ok(mut st) = handle.lock() else { return };
            let should_restore = st.hover.as_ref().is_some_and(|h| {
                force
                    || !h.seen_this_frame
                    || self.workspace.inspector != InspectorTab::Presets
                    || self.workspace.folded
                    || self.dialog_open()
                    || self.editor.source != h.source
                    || self.photo().is_none_or(|p| p.path != h.photo_path)
            });
            if should_restore {
                st.hover.take()
            } else {
                if let Some(h) = st.hover.as_mut() {
                    h.seen_this_frame = false;
                }
                None
            }
        };
        if let Some(snap) = to_restore {
            self.workspace.hover_preview_active = false;
            if let Some(doc) = self.doc.as_mut() {
                if let Some(photo) = doc.project.photos.get_mut(self.editor.index) {
                    if photo.path == snap.photo_path {
                        photo.params = snap.saved_params;
                        photo.curves = snap.saved_curves;
                        self.editor.edit += 1;
                        self.editor.changed_at = Some(Instant::now());
                        ctx.request_repaint();
                    }
                }
            }
        }
    }

    pub(super) fn preview_preset_hover(
        &mut self,
        ctx: &egui::Context,
        id: &str,
        preset: &EditPreset,
    ) {
        if self.dialog_open()
            || self.editor.is_modal_busy()
            || self.editor.gesture
            || !self.editor.activity.is_adjust()
            || ctx.input(|i| i.pointer.primary_down())
            || ctx.memory(|m| m.top_modal_layer().is_some() || m.any_popup_open())
        {
            return;
        }
        let is_raw = self.photo_is_raw();
        let Some(photo) = self.photo() else { return };
        let handle = PresetUiState::handle(ctx);
        let Some((base_params, base_curves)) = handle
            .lock()
            .ok()
            .and_then(|mut st| st.start_hover(self.editor.source, photo, id))
        else {
            return;
        };
        if let Ok((params, curves)) =
            super::apply::project_preset(preset, photo, (base_params, &base_curves), is_raw, 100.0)
        {
            if let Some(photo) = self
                .doc
                .as_mut()
                .and_then(|d| d.project.photos.get_mut(self.editor.index))
            {
                self.workspace.hover_preview_active = true;
                photo.params = params;
                photo.curves = curves;
                self.editor.edit += 1;
                self.editor.changed_at = Some(Instant::now());
                ctx.request_repaint();
            }
        }
    }
}
