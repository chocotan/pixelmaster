use super::*;
use crate::{
    layout::CanvasControls,
    widgets::{button, Look},
};
use egui::Key;
use pm_engine::presets::EditPreset;
use std::path::PathBuf;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum SyncScope {
    #[default]
    Selected,
    Following,
    All,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum InspectorTab {
    #[default]
    Adjust,
    Beauty,
    History,
}

#[derive(Default)]
pub(super) struct Workspace {
    pub gallery: bool,
    pub(super) inspector: InspectorTab,
    pub folded: bool,
    pub progress: bool,
    pub(super) preparation: super::preparation::Preparation,
    pub details: bool,
    pub sync: bool,
    pub(super) sync_scope: SyncScope,
    pub(super) skip_global: bool,
    pub(super) skip_curves: bool,
    pub remove: Option<usize>,
    pub preset_name: Option<String>,
    pub(super) presets: Option<Vec<(PathBuf, EditPreset)>>,
    pub(super) delete_preset: Option<PathBuf>,
}

impl Desktop {
    pub(super) fn workspace(&mut self, ctx: &egui::Context) {
        if std::mem::take(&mut self.editor.sync_tools) {
            let photo = &self.doc.as_ref().unwrap().project.photos[self.editor.index];
            if let Err(err) = self.editor.tools.sync_photo(ctx, photo) {
                self.error = Some(format!("无法恢复工具状态 · {err:#}"));
            }
            self.editor.ai_remove.sync_photo(photo);
        }
        if let Some(bins) = self
            .display
            .histogram(ctx, self.editor.canvas.displayed, false)
        {
            self.editor.canvas.histogram.update(bins);
        }
        self.inspector(ctx);
        if let Activity::Compose(draft) = &mut self.editor.activity {
            let confirmed = egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(ctx.style().visuals.extreme_bg_color))
                .show(ctx, |ui| self.editor.canvas.composition(ui, draft))
                .inner;
            if confirmed {
                self.finish_crop(true);
            }
            return;
        }
        if let Some(tool) = self.editor.activity.manual() {
            self.manual_panel(ctx, tool);
            if self.editor.activity.manual() != Some(tool) {
                ctx.request_repaint();
            }
        }
        if self.workspace.inspector != InspectorTab::Adjust
            || self.editor.adjustment != Adjustment::Global
            || self.editor.activity.manual().is_some()
            || ctx.input(|i| i.key_pressed(Key::Escape))
        {
            self.editor.picking_color = false;
        }
        self.poll_color();
        if self.editor.gesture
            && !self.editor.masks.dragging()
            && !ctx.input(|i| i.pointer.primary_down())
        {
            self.editor.changed_at.get_or_insert_with(Instant::now);
            self.commit(None);
        }
        self.draw_canvas(ctx);
    }

    fn poll_color(&mut self) {
        if let Some((edit, pick)) = self.editor.color_sample.take() {
            if edit == self.editor.edit {
                match pick.result() {
                    Ok(None) => self.editor.color_sample = Some((edit, pick)),
                    Ok(Some([hue, chroma, lum])) => {
                        let p = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index]
                            .params;
                        if let Some(slot) = p.point_colors.get_mut(p.point_count as usize) {
                            *slot = pm_engine::point_color::PointColor {
                                hue,
                                chroma,
                                lum,
                                ..Default::default()
                            };
                            p.point_count += 1.;
                            self.editor.edit += 1;
                            self.editor.gesture = true;
                            self.commit(Some("点颜色取样"));
                        }
                    }
                    Err(err) => self.error = Some(format!("取色失败 · {err:#}")),
                }
            }
        }
    }

    fn draw_canvas(&mut self, ctx: &egui::Context) {
        let mut action = None;
        let mut ai_event = None;
        let mut open = None;
        let mut presets = false;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(ctx.style().visuals.extreme_bg_color))
            .show(ctx, |ui| {
                let viewport = ui.max_rect();
                let manual = self.editor.activity.manual();
                let ai_removing = self.editor.activity.is_ai_removing();
                let controls = CanvasControls::new(viewport, self.editor.activity.is_adjust());
                let space = !ctx.wants_keyboard_input() && ctx.input(|i| i.key_down(Key::Space));
                let local_pan = self.editor.adjustment == Adjustment::Local
                    && !self.editor.masks.captures_canvas_drag();
                let allow_pan = (manual.is_none()
                    && !ai_removing
                    && !self.editor.picking_color
                    && (self.editor.adjustment == Adjustment::Global || local_pan))
                    || self.editor.before
                    || self.editor.canvas.original
                    || space;
                let view = self.editor.canvas.interact(ui, allow_pan);
                // Let the worker report obsolete edits instead of restoring a cached texture.
                let can_reuse_edit = self.photo().is_some_and(|p| p.params.retouch_foot_veins == 0.0);
                if can_reuse_edit || self.editor.target().original {
                    self.restore_comparison();
                    self.direct_preview();
                }
                if let Some(bins) = self.display.histogram(
                    ctx,
                    self.editor.canvas.displayed,
                    self.presented.is_some(),
                ) {
                    self.editor.canvas.histogram.update(bins);
                }
                self.sync_overlay();
                let mut liquify_key = None;
                let mut live_liquify_bound = false;
                let mut live_liquify_ready = false;
                if manual == Some(Tool::Liquify) && can_reuse_edit {
                    liquify_key = self.sync_liquify_base();
                    if let Some(key) = liquify_key {
                        live_liquify_ready = self.display.has_any_liquify_base(&key);
                        let want_live = (self.editor.tools.liquify_dragging()
                            || self.editor.liquify_commit_until_edit.is_some())
                            && !self.editor.tools.comparing
                            && !self.editor.before
                            && !self.editor.canvas.original
                            && !self.editor.canvas.split;
                        let live = want_live
                            .then(|| self.display.prepare_live_liquify(&key))
                            .flatten();
                        live_liquify_bound = live.is_some();
                        self.editor.canvas.set_live_liquify(live);
                    } else {
                        self.editor.canvas.set_live_liquify(None);
                    }
                } else {
                    self.editor.canvas.set_live_liquify(None);
                }
                let active = self.editor.canvas.paint(ui, view);
                if let Some(tools) = controls.tools {
                    open = super::properties::tool_switch(ui, tools, None);
                }
                if let Some(presets_rect) = controls.presets {
                    if button(
                        ui,
                        presets_rect,
                        "",
                        "预设    ···    ‹",
                        "展开预设面板",
                        Look::Float,
                    )
                    .clicked()
                    {
                        presets = true;
                    }
                }
                self.editor
                    .canvas
                    .toolbar(ui, &controls, self.editor.before);
                if let Some((response, painter, rect, panning)) = active {
                    let e = &mut self.editor;
                    let photo = &mut self.doc.as_mut().unwrap().project.photos[e.index];
                    let pointer = ui.input(|i| i.pointer.interact_pos());
                    let over_controls = pointer.is_some_and(|p| controls.contains(p));
                    let busy = e.tool_pending || e.restore_tools;
                    let local_guides = manual.is_none()
                        && !ai_removing
                        && e.adjustment == Adjustment::Local
                        && e.masks.handles_canvas()
                        && !space
                        && !e.before
                        && !e.canvas.original;
                    if ai_removing {
                        let hide_overlay = e.before || e.canvas.original || e.canvas.split;
                        let allow_interact = !allow_pan
                            && !panning
                            && !e.canvas.split
                            && e.failed.is_none()
                            && !busy;
                        ai_event = e.ai_remove.canvas(
                            &response,
                            &painter,
                            rect,
                            hide_overlay,
                            allow_interact,
                        );
                    } else if let Some(tool) = manual {
                        // A captured stroke still needs its release when the pointer crosses
                        // a floating control. Only a press inside the image can start one.
                        if allow_pan || panning || e.canvas.split || e.failed.is_some() {
                            e.tools.cancel_stroke();
                        } else {
                            action = e.tools.canvas(
                                &response,
                                &painter,
                                rect,
                                tool,
                                busy,
                                live_liquify_ready,
                            );
                        }
                        if tool == Tool::Liquify
                            && (live_liquify_bound || e.tools.liquify_dragging())
                        {
                            if let Some(key) = liquify_key {
                                self.display
                                    .dispatch_live_liquify(&key, e.tools.liquify_state());
                            }
                        }
                    } else if (!allow_pan || local_guides)
                        && !panning
                        && !e.canvas.split
                        && e.failed.is_none()
                        && !busy
                        && (!over_controls || response.dragged() || response.drag_stopped())
                    {
                        e.handle_canvas(
                            &response,
                            &painter,
                            rect,
                            photo,
                            &self.worker,
                            &mut self.error,
                        );
                    }
                } else {
                    if manual.is_some() {
                        self.editor.tools.cancel_stroke();
                    }
                    if ai_removing {
                        self.editor.ai_remove.cancel_gesture();
                    }
                }
            });
        if self.editor.gesture && !ctx.input(|i| i.pointer.primary_down()) {
            self.commit(None);
        }
        if let Some(ev) = ai_event {
            self.handle_ai_remove_event(ctx, ev);
        }
        if let Some(tool) = open {
            self.activate_tool(tool);
            ctx.request_repaint();
        }
        if let Some(action) = action {
            self.tool(action);
        }
        if presets {
            self.reload_presets();
        }
    }

    fn sync_liquify_base(&mut self) -> Option<crate::display::LiquifyBaseKey> {
        let size = self.editor.canvas.size?;
        self.editor.tools.set_size(size.width, size.height);
        let target = self.editor.target();
        let photo = self
            .doc
            .as_ref()
            .and_then(|d| d.project.photos.get(self.editor.index))?
            .clone();
        let base_fingerprint = self.editor.liquify_base_fingerprint(&photo);
        let key = crate::display::LiquifyBaseKey {
            source: target.source,
            base_fingerprint,
            region: target.region,
            size,
        };
        if self.display.has_liquify_base(&key) {
            return Some(key);
        }
        let photo_unwarped = !self.editor.tools.liquify_dragging()
            && self.editor.liquify_commit_until_edit.is_none()
            && !self.editor.tools.liquify_has_active_warp();
        // Fast Path A: when no manual liquify is active yet, the currently displayed frame IS the
        // exact pre-liquify base image (0 ms copy/upload, zero worker roundtrip).
        if photo_unwarped {
            if key.region.is_some() {
                let ov_key = crate::display::LiquifyBaseKey {
                    region: None,
                    ..key
                };
                if !self.display.has_liquify_base(&ov_key) {
                    if self.editor.canvas.has_direct_for(target.source, self.editor.edit, None) {
                        let _ = self.display.copy_direct_liquify_base(ov_key);
                    } else if let Some(img) =
                        self.editor.canvas.base_pixels_for(target.source, self.editor.edit, None)
                    {
                        self.display.upload_liquify_base(ov_key, &img);
                    }
                }
            }
            if self
                .editor
                .canvas
                .has_direct_for(target.source, self.editor.edit, key.region)
                && self.display.copy_direct_liquify_base(key)
            {
                return Some(key);
            }
            if let Some(img) = self.editor.canvas.base_pixels_for(
                target.source,
                self.editor.edit,
                key.region,
            ) {
                self.display.upload_liquify_base(key, &img);
                return Some(key);
            }
        }
        // Fast Path B: direct GPU pre-warp render (< 1 ms) when the display pipeline can grade directly.
        if !self.display.fallback_only
            && key.region.is_none()
            && self.editor.analysis_rev == 0
            && !crate::beauty::is_active(&photo.params)
            && !self.editor.tool_pending
            && !self.editor.restore_tools
            && self.editor.info.is_some()
        {
            if self
                .display
                .capture_direct_liquify_base(&self.worker, &photo, key, target.edge)
                .unwrap_or(false)
            {
                return Some(key);
            }
        }
        // Background Path C: fetch exact pre-liquify base via worker's cached comparison path.
        if self.editor.liquify_base_requested != Some(key)
            && !self.editor.tool_pending
            && !self.editor.restore_tools
            && self.editor.info.is_some()
        {
            let base_target = render::Target {
                original: false,
                liquify_compare: true,
                split: false,
                interactive: false,
                ..target
            };
            let cmd = render::Command::LiquifyBase {
                key,
                target: base_target,
                photo: Box::new(render::snapshot(&photo, false)),
            };
            if self.worker.submit(cmd).is_ok() {
                self.editor.liquify_base_requested = Some(key);
            }
        }
        Some(key)
    }
}

impl PhotoSession {
    fn handle_canvas(
        &mut self,
        response: &egui::Response,
        painter: &egui::Painter,
        rect: egui::Rect,
        photo: &mut PhotoEntry,
        worker: &Worker,
        error: &mut Option<String>,
    ) {
        match self.adjustment {
            Adjustment::Local => {
                if let Some(info) = &self.info {
                    let size = pm_engine::crop::SourceSize {
                        width: info.width,
                        height: info.height,
                    };
                    if self
                        .masks
                        .canvas(response, painter, rect, photo, size, worker)
                    {
                        self.edit += 1;
                        self.gesture = true;
                        response.ctx.request_repaint();
                    }
                }
            }
            Adjustment::Global if self.picking_color => {
                if response.hovered() {
                    response.ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                if let Some(pos) = response
                    .interact_pointer_pos()
                    .filter(|p| response.clicked() && rect.contains(*p))
                {
                    match worker.sample(photo, (pos - rect.min) / rect.size(), false) {
                        Ok(pick) => self.color_sample = Some((self.edit, pick)),
                        Err(err) => *error = Some(err.to_string()),
                    }
                    self.picking_color = false;
                }
            }
            _ => (),
        }
    }
}
