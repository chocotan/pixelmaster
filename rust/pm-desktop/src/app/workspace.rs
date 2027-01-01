use super::*;
use crate::adjust::{ColorPickTarget, PendingColorSample};
use crate::i18n::{is_en, tr};
use egui::Key;
use pm_engine::presets::EditPreset;
use std::path::PathBuf;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum InspectorTab {
    #[default]
    Adjust,
    Beauty,
    Presets,
    History,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SyncGroups {
    pub white_balance: bool,
    pub color: bool,
    pub tone: bool,
    pub curves: bool,
    pub global: bool,
    pub local_masks: bool,
    pub beauty_skin: bool,
    pub beauty_makeup: bool,
    pub beauty_reshape: bool,
}

impl SyncGroups {
    pub(super) fn any(self) -> bool {
        self.white_balance
            || self.color
            || self.tone
            || self.curves
            || self.global
            || self.local_masks
            || self.beauty_skin
            || self.beauty_makeup
            || self.beauty_reshape
    }

    pub(super) fn all() -> Self {
        Self {
            white_balance: true,
            color: true,
            tone: true,
            curves: true,
            global: true,
            local_masks: true,
            beauty_skin: true,
            beauty_makeup: true,
            beauty_reshape: true,
        }
    }

    pub(super) fn summary_labels(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.white_balance {
            out.push(tr("白平衡"));
        }
        if self.color {
            out.push(tr("颜色"));
        }
        if self.tone {
            out.push(tr("影调"));
        }
        if self.curves {
            out.push(tr("曲线"));
        }
        if self.global {
            out.push(tr("细节与特效"));
        }
        if self.local_masks {
            out.push(tr("局部蒙版"));
        }
        if self.beauty_skin {
            out.push(tr("人像美肤"));
        }
        if self.beauty_makeup {
            out.push(tr("妆容与发色"));
        }
        if self.beauty_reshape {
            out.push(tr("面部与美体塑形"));
        }
        out
    }
}

#[derive(Clone)]
pub(super) struct CopiedSettings {
    pub source_is_raw: bool,
    pub params: pm_engine::AdjustParams,
    pub curves: pm_engine::project::CurveBank,
    pub local_curves: std::collections::HashMap<u8, pm_engine::project::CurveBank>,
    pub local_pro_grading: pm_engine::local_pro_grading::LocalProGradingBank,
    pub global_lut_path: Option<String>,
    pub color_match_ref_path: Option<String>,
    pub local_masks: serde_json::Value,
    pub mask_mode: pm_engine::project::MaskSyncMode,
    pub groups: SyncGroups,
    pub summary: String,
}

#[derive(Clone)]
pub(super) struct BatchUndo {
    pub id: u64,
    pub label: String,
    /// `(photo_index, expected_history_cursor)` for every photo modified by the last batch op.
    pub entries: Vec<(usize, usize)>,
}

pub(super) struct Workspace {
    pub gallery: bool,
    pub(super) inspector: InspectorTab,
    pub folded: bool,
    pub(super) last_manual_tool: Tool,
    pub(super) tool_exit: bool,
    pub(super) tool_discard: bool,
    pub(super) folded_before_tool: bool,
    pub(super) tasks: super::feedback::TaskCenter,
    pub(super) preparation: super::preparation::Preparation,
    pub details: bool,
    pub sync: bool,
    pub(super) sync_initialized: bool,
    pub(super) sync_scope: crate::filmstrip::BatchScope,
    pub(super) sync_hidden: bool,
    pub(super) sync_groups: SyncGroups,
    pub(super) sync_mask_mode: pm_engine::project::MaskSyncMode,
    pub(super) copied: Option<CopiedSettings>,
    pub(super) last_batch_undo: Option<BatchUndo>,
    pub remove: Option<usize>,
    pub preset_name: Option<String>,
    pub(super) presets: Option<Vec<(PathBuf, EditPreset)>>,
    pub(super) delete_preset: Option<PathBuf>,
    pub shortcuts_help: bool,
    pub diagnostics: crate::diagnostics::DiagnosticsModalState,
    pub(super) deferred_commit_at: Option<Instant>,
    pub(super) hover_preview_active: bool,
    pub(super) prev_tab_before_presets: Option<InspectorTab>,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            gallery: false,
            inspector: InspectorTab::default(),
            folded: false,
            last_manual_tool: Tool::Liquify,
            tool_exit: false,
            tool_discard: false,
            folded_before_tool: false,
            tasks: Default::default(),
            preparation: Default::default(),
            details: false,
            sync: false,
            sync_initialized: false,
            sync_scope: Default::default(),
            sync_hidden: false,
            sync_groups: Default::default(),
            sync_mask_mode: Default::default(),
            copied: None,
            last_batch_undo: None,
            remove: None,
            preset_name: None,
            presets: None,
            delete_preset: None,
            shortcuts_help: false,
            diagnostics: Default::default(),
            deferred_commit_at: None,
            hover_preview_active: false,
            prev_tab_before_presets: None,
        }
    }
}

impl Workspace {
    pub(super) fn open_sync(&mut self) {
        self.sync_initialized = false;
        self.sync_scope = Default::default();
        self.sync_hidden = false;
        self.sync = true;
    }

    pub(super) fn open_tool_panel(&mut self) {
        self.folded_before_tool = self.folded;
        self.folded = false;
    }
}

impl Desktop {
    pub(super) fn dialog_open(&self) -> bool {
        self.leave.is_some()
            || self.export.open
            || self.workspace.sync
            || self.workspace.remove.is_some()
            || self.workspace.preset_name.is_some()
            || self.workspace.delete_preset.is_some()
            || self.workspace.shortcuts_help
            || self.workspace.diagnostics.open
    }

    pub(crate) fn accepts_settings_shortcuts(&self, ctx: &egui::Context) -> bool {
        self.photo().is_some()
            && !self.dialog_open()
            && !self.editor.masks.dragging()
            && !crate::widgets::editing_text(ctx)
            && !ctx.memory(|m| m.any_popup_open() || m.top_modal_layer().is_some())
    }

    pub(super) fn tool_panel_enabled(&self) -> bool {
        self.editor.info.is_some() && !self.dialog_open()
    }

    pub(super) fn tool_shortcuts(&mut self, ui: &egui::Ui) {
        if !self.tool_panel_enabled() {
            return;
        }
        if let Some(tool) = self.editor.activity.manual() {
            if let Some(accept) = self.editor.tools.shortcuts(ui, tool) {
                self.close_tool(accept);
                ui.ctx().request_repaint();
            }
        } else if self.editor.activity.is_ai_removing() {
            if let Some(event) = self.editor.ai_remove.shortcuts(ui) {
                self.handle_ai_remove_event(ui.ctx(), event);
            }
        }
    }

    pub(super) fn workspace(&mut self, ctx: &egui::Context) {
        if std::mem::take(&mut self.editor.sync_tools) {
            let photo = &self.doc.as_ref().unwrap().project.photos[self.editor.index];
            if let Err(err) = self.editor.tools.sync_photo(ctx, photo) {
                self.error = Some(if is_en() {
                    format!("Failed to restore tool state · {err:#}")
                } else {
                    format!("无法恢复工具状态 · {err:#}")
                });
            }
            self.editor.ai_remove.sync_photo(photo);
        }
        if let Some(bins) = self
            .display
            .histogram(ctx, self.editor.canvas.displayed, self.editor.gesture)
        {
            self.editor.canvas.histogram.update(bins);
        }
        self.bottom(ctx);
        self.inspector(ctx);
        if let Activity::Compose(draft) = &mut self.editor.activity {
            let confirmed = egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(ctx.style().visuals.extreme_bg_color))
                .show(ctx, |ui| self.editor.canvas.composition(ui, draft))
                .inner;
            // Guided upright solves on pointer release in the canvas, after
            // the inspector has already checked the lens sliders for changes.
            let lens = draft.lens();
            if draft.rendered_lens != lens {
                draft.rendered_lens = lens;
                self.editor.edit += 1;
                self.editor.failed = None;
                ctx.request_repaint();
            }
            if confirmed {
                self.apply_tool(ctx);
            }
            return;
        }
        if self.workspace.inspector != InspectorTab::Adjust
            || self.editor.adjustment != Adjustment::Global
            || self.editor.activity.manual().is_some()
            || (!crate::widgets::editing_text(ctx) && ctx.input(|i| i.key_pressed(Key::Escape)))
        {
            self.editor.picking_color = false;
            self.editor.color_sample = None;
        }
        self.poll_color();
        self.maybe_commit_gesture(ctx);
        self.draw_canvas(ctx);
    }

    pub(super) fn maybe_commit_gesture(&mut self, ctx: &egui::Context) {
        if !self.editor.gesture || self.editor.masks.dragging() {
            return;
        }
        if ctx.input(|i| i.pointer.primary_down()) {
            self.workspace.deferred_commit_at = None;
            return;
        }
        let defer = ctx.data_mut(|d| {
            let id = egui::Id::new("slider-defer-commit");
            let v = d.get_temp::<Instant>(id);
            if v.is_some() {
                d.remove::<Instant>(id);
            }
            v
        });
        let now = Instant::now();
        if defer.is_some() {
            let until = now + Duration::from_millis(380);
            self.workspace.deferred_commit_at = Some(until);
            ctx.request_repaint_after(Duration::from_millis(390));
            return;
        }
        if let Some(until) = self.workspace.deferred_commit_at {
            if now < until {
                ctx.request_repaint_after(until - now + Duration::from_millis(8));
                return;
            }
            self.workspace.deferred_commit_at = None;
        }
        self.editor.changed_at.get_or_insert_with(Instant::now);
        self.commit(None);
    }

    fn poll_color(&mut self) {
        if let Some((edit, rx)) = self.editor.depth_sample.take() {
            if edit == self.editor.edit {
                match rx.try_recv() {
                    Err(mpsc::TryRecvError::Empty) => self.editor.depth_sample = Some((edit, rx)),
                    Ok(Ok(depth)) => {
                        let p = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index]
                            .params;
                        p.lens_blur_focus = (depth.clamp(0.0, 1.0) * 100.0).round() / 100.0;
                        if p.lens_blur_amount <= 0.1 {
                            p.lens_blur_amount = 35.0;
                        }
                        self.editor.edit += 1;
                        self.editor.gesture = true;
                        self.commit(Some("镜头虚化对焦"));
                        self.notify(tr("已更新虚化对焦深度"));
                    }
                    Ok(Err(err)) => {
                        self.error = Some(if is_en() {
                            format!("Depth focus pick failed · {err:#}")
                        } else {
                            format!("虚化对焦拾取失败 · {err:#}")
                        });
                    }
                    Err(mpsc::TryRecvError::Disconnected) => {}
                }
            }
        }
        if self.editor.color_sample.is_none() {
            return;
        }
        let Some(info) = &self.editor.info else {
            self.editor.color_sample = None;
            return;
        };
        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
        match PendingColorSample::poll(
            &mut self.editor.color_sample,
            self.editor.edit,
            info,
            &mut photo.params,
        ) {
            Ok(Some(label)) => {
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.commit(Some(label));
            }
            Ok(None) => {}
            Err(err) => {
                self.error = Some(if is_en() {
                    format!("Color sample failed · {err:#}")
                } else {
                    format!("取色失败 · {err:#}")
                });
            }
        }
    }

    fn draw_canvas(&mut self, ctx: &egui::Context) {
        let mut action = None;
        let mut ai_event = None;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(ctx.style().visuals.extreme_bg_color))
            .show(ctx, |ui| {
                if self.workspace.folded {
                    self.tool_shortcuts(ui);
                }
                let manual = self.editor.activity.manual();
                let ai_removing = self.editor.activity.is_ai_removing();
                let space =
                    !crate::widgets::editing_text(ctx) && ctx.input(|i| i.key_down(Key::Space));
                let local_pan = self.editor.adjustment == Adjustment::Local
                    && !self.editor.masks.captures_canvas_drag();
                let allow_pan = (manual.is_none()
                    && !ai_removing
                    && !self.editor.picking_color
                    && (self.editor.adjustment == Adjustment::Global || local_pan))
                    || self.editor.before
                    || self.editor.canvas.original
                    || space;
                let can_zoom = self.editor.canvas.size.is_some()
                    && !self.editor.ai_preview_pending
                    && self
                        .editor
                        .canvas
                        .displayed
                        .is_some_and(|t| t.source == self.editor.source);
                let view = self.editor.canvas.interact(ui, allow_pan, can_zoom);
                let has_photo = self.photo().is_some();
                if has_photo || self.editor.target().original {
                    self.restore_comparison();
                    self.direct_preview();
                }
                if let Some(bins) = self.display.histogram(
                    ctx,
                    self.editor.canvas.displayed,
                    self.presented.is_some(),
                ) {
                    crate::adjust::publish_live_histogram_bins(ctx, std::sync::Arc::new(*bins));
                    self.editor.canvas.histogram.update(bins);
                }
                self.sync_overlay();
                let mut liquify_key = None;
                let mut live_liquify_bound = false;
                let mut live_liquify_ready = false;
                if manual == Some(Tool::Liquify) && has_photo {
                    liquify_key = self.sync_liquify_base();
                    if let Some(key) = liquify_key {
                        live_liquify_ready = self.display.has_any_liquify_base(&key);
                        // Bind LiveLiquify proactively whenever the base is resident so Frame 0
                        // of Stroke #1 warps with 0-frame lag and zero texture-swap flicker.
                        let want_live = live_liquify_ready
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
                let active = self
                    .editor
                    .canvas
                    .paint(ui, view, self.editor.ai_preview_pending);
                self.editor.sync_pending_live();
                if let Some((response, painter, rect, panning)) = active {
                    let e = &mut self.editor;
                    let photo = &mut self.doc.as_mut().unwrap().project.photos[e.index];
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
                        // A captured stroke must still receive releases outside the viewport.
                        if allow_pan || panning || e.canvas.split || e.failed.is_some() {
                            e.tools.cancel_stroke();
                        } else {
                            action = e.tools.canvas(
                                &response,
                                &painter,
                                rect,
                                tool,
                                busy,
                                e.restore_tools,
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
        self.maybe_commit_gesture(ctx);
        if let Some(ev) = ai_event {
            self.handle_ai_remove_event(ctx, ev);
        }
        if let Some(action) = action {
            self.tool(action);
        }
    }

    fn sync_liquify_base(&mut self) -> Option<crate::display::LiquifyBaseKey> {
        let size = self.editor.canvas.size?;
        self.editor.tools.set_size(size.width, size.height);
        if !self.display.supports_live_liquify() {
            return None;
        }
        let target = self.editor.target();
        let photo = self
            .doc
            .as_ref()
            .and_then(|d| d.project.photos.get(self.editor.index))?;
        let base_fingerprint = self.editor.liquify_base_fingerprint(photo);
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
                    if self
                        .editor
                        .canvas
                        .has_direct_for(target.source, self.editor.edit, None)
                    {
                        let _ = self.display.copy_direct_liquify_base(ov_key);
                    } else if let Some(img) =
                        self.editor
                            .canvas
                            .base_pixels_for(target.source, self.editor.edit, None)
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
            if let Some(img) =
                self.editor
                    .canvas
                    .base_pixels_for(target.source, self.editor.edit, key.region)
            {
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
                .capture_direct_liquify_base(&self.worker, photo, key, target.edge)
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
                photo: Box::new(render::snapshot(photo, false)),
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
                    if self.masks.canvas(
                        response,
                        painter,
                        rect,
                        photo,
                        size,
                        worker,
                        self.edit,
                        self.overlay_rev,
                    ) {
                        self.edit += 1;
                        self.gesture = true;
                        response.ctx.request_repaint();
                    }
                }
            }
            Adjustment::Global if self.picking_color => {
                let visible = rect.intersect(painter.clip_rect());
                if response
                    .hover_pos()
                    .is_some_and(|pos| visible.contains(pos))
                {
                    response.ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                if let Some(pos) = response
                    .interact_pointer_pos()
                    .filter(|p| response.clicked() && visible.contains(*p))
                {
                    let uv = (pos - rect.min) / rect.size();
                    let target = crate::adjust::color_pick_target(&response.ctx);
                    if target == ColorPickTarget::LensBlurFocus {
                        match worker.sample_depth(photo, uv) {
                            Ok(rx) => self.depth_sample = Some((self.edit, rx)),
                            Err(err) => *error = Some(err.to_string()),
                        }
                    } else {
                        match PendingColorSample::begin(target, self.edit, |linear| {
                            worker.sample(photo, uv, linear)
                        }) {
                            Ok(pick) => self.color_sample = Some(pick),
                            Err(err) => *error = Some(err.to_string()),
                        }
                    }
                    crate::adjust::set_color_pick_target(&response.ctx, ColorPickTarget::PointColor);
                    self.picking_color = false;
                }
            }
            _ => (),
        }
    }
}
