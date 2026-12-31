use super::*;
use crate::{
    filmstrip::Flag,
    i18n::{is_en, tr},
};
use egui::{Button, Key};

fn pressed_once(ctx: &egui::Context, key: Key) -> bool {
    ctx.input_mut(|input| {
        let pressed = input.events.iter().any(|e| {
            matches!(e,
            egui::Event::Key { key: k, pressed: true, repeat: false, modifiers, .. }
                if *k == key && modifiers.is_none())
        });
        pressed && input.consume_key(egui::Modifiers::NONE, key)
    })
}

impl Desktop {
    pub(crate) fn interrupt_input(&mut self) {
        let e = &mut self.editor;
        e.before = false;
        e.before_key = false;
        e.canvas.original = false;
        e.tools.cancel_stroke();
        e.ai_remove.cancel_gesture();
        e.masks.cancel();
        // Preserve any edits already applied by a slider or a mask handle.
        self.commit(None);
    }

    pub(crate) fn poll_background(&mut self) -> bool {
        if let Some(message) = self.workspace.preparation.poll() {
            let can_retry = self.workspace.preparation.can_retry();
            self.workspace.tasks.push_prepare(message, can_retry);
        }
        let exporting = self.export.busy();
        self.export.poll();
        if exporting && !self.export.busy() {
            let finished = self.export.last_finished();
            self.workspace.tasks.push_export(finished);
        }
        self.export.busy() || self.workspace.preparation.running()
    }

    pub fn update(&mut self, ctx: &egui::Context) {
        // Clear orphaned popup IDs left behind when switching tabs/photos hides the popup's anchor area.
        ctx.memory_mut(|m| {
            if m.any_popup_open()
                && !m.everything_is_visible()
                && !m
                    .areas()
                    .visible_layer_ids()
                    .into_iter()
                    .any(|layer| m.is_popup_open(layer.id))
            {
                m.close_popup();
            }
        });
        self.poll_files(ctx);
        self.poll_worker(ctx);
        self.poll_ai_remove(ctx);
        self.poll_composition(ctx);
        self.poll_background();
        if ctx.input(|i| i.viewport().close_requested())
            && (self.dirty()
                || !self.editor.activity.is_adjust()
                || self.file_op.is_some()
                || self.save_op.is_some()
                || self.export.busy())
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.request_leave(ctx, Leave::Quit);
        }
        if !self.dirty() && self.file_op.is_none() && self.save_op.is_none() {
            if let Some(leave) = self.leave.take() {
                self.finish_leave(ctx, leave);
            }
        }
        // AI Remove also sets `before` for one frame. Only carry a keyboard hold.
        let held = std::mem::take(&mut self.editor.before_key) && self.editor.before;
        self.editor.before = false;
        let mut shortcuts_after_canvas = false;
        if !self.dialog_open() {
            let paths: Vec<_> = ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .filter_map(|f| f.path.clone())
                    .collect()
            });
            if !paths.is_empty() {
                self.open_paths(ctx, paths);
            }
            if self.doc.is_some() && !self.dialog_open() {
                if self.editor.masks.dragging() {
                    shortcuts_after_canvas = !ctx.input(|i| i.pointer.primary_down());
                } else {
                    self.shortcuts(ctx, held);
                }
            }
        }
        if let Some(error) = &self.save_error {
            let mut dismiss = false;
            egui::TopBottomPanel::top("save-error").show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                    dismiss = ui.button(tr("关闭提示")).clicked();
                });
            });
            if dismiss {
                self.save_error = None;
            }
        }
        if self.error.is_some() {
            egui::TopBottomPanel::top("alert").show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        self.error.as_deref().unwrap_or_default(),
                    );
                    if self.editor.failed.is_some() && ui.button(tr("重试预览")).clicked() {
                        self.editor.failed = None;
                        self.error = None;
                    }
                    if self.editor.failed.is_some()
                        && self.photo().is_some_and(|p| p.dcp_profile_path().is_some())
                        && ui.button(tr("清除 DCP")).clicked()
                        && self.finish_exclusive_activity(true)
                    {
                        self.commit(None);
                        let photo =
                            &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
                        photo.set_dcp_profile_path(None);
                        photo.params.profile_id = 0.;
                        photo.params.profile_amount = 100.;
                        self.editor.failed = None;
                        self.editor.edit += 1;
                        self.editor.gesture = true;
                        self.commit(Some("清除 DCP"));
                        self.error = None;
                    }
                    if ui.button(tr("关闭提示")).clicked() {
                        self.error = None;
                    }
                });
            });
        }
        if self.doc.is_none() {
            let block_library = self.file_op.is_some() && !self.file_op_quiet;
            let cmd = egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| {
                    ui.add_enabled_ui(!block_library, |ui| self.library.show(ui))
                        .inner
                })
                .inner;
            if let Some(cmd) = cmd {
                self.command(ctx, cmd);
            }
            self.drag_drop_overlay(ctx);
            return;
        }
        if self.workspace.tool_exit {
            self.workspace.folded = false;
        }
        self.top_bar(ctx);
        if self.doc.is_none() {
            return;
        }
        if self.workspace.gallery {
            self.editor.close_beauty(ctx);
            self.gallery(ctx);
        } else if self.photo().is_some() {
            if self.dialog_open() {
                self.editor.before = false;
                self.editor.before_key = false;
            }
            self.workspace(ctx);
            let space_pan = !crate::widgets::editing_text(ctx) && ctx.input(|i| i.key_down(Key::Space));
            let show_relight_gizmo = !self.workspace.gallery
                && !self.dialog_open()
                && self.workspace.inspector == super::workspace::InspectorTab::Beauty
                && self.editor.activity.is_adjust()
                && !space_pan
                && !self.editor.before
                && !self.editor.canvas.original
                && !self.editor.canvas.split
                && !self.editor.tool_pending
                && !self.editor.restore_tools
                && !self.editor.is_modal_busy()
                && crate::beauty::relight::gizmo_visible(ctx);
            if show_relight_gizmo {
                if let (Some(photo_rect), Some(doc)) = (
                    self.editor.canvas.last_photo_screen_rect(),
                    self.doc.as_mut(),
                ) {
                    let info_anchor = self
                        .editor
                        .info
                        .as_ref()
                        .and_then(|info| info.ai_analysis.as_ref())
                        .and_then(|a| a.active_relight_anchor);
                    let source_size = self.editor.info.as_ref().map(|info| {
                        pm_engine::crop::SourceSize {
                            width: info.width,
                            height: info.height,
                        }
                    });
                    if let Some(photo) = doc.project.photos.get_mut(self.editor.index) {
                        if photo.params.is_relight_active() {
                            let bounds = self
                                .editor
                                .canvas
                                .last_canvas_bounds()
                                .unwrap_or(photo_rect);
                            if let Some(label) = crate::beauty::relight::canvas_gizmo(
                                ctx,
                                photo_rect,
                                bounds,
                                &mut photo.params,
                                info_anchor,
                                source_size,
                            ) {
                                self.editor.beauty_edit = Some(label);
                                self.editor.changed_at = Some(Instant::now());
                                self.editor.edit += 1;
                                self.editor.gesture = true;
                                self.error = None;
                                self.maybe_commit_gesture(ctx);
                                self.direct_preview();
                                ctx.request_repaint();
                            }
                        } else {
                            crate::beauty::relight::clear_gizmo_capture(ctx);
                        }
                    } else {
                        crate::beauty::relight::clear_gizmo_capture(ctx);
                    }
                } else {
                    crate::beauty::relight::clear_gizmo_capture(ctx);
                }
            } else {
                crate::beauty::relight::clear_gizmo_capture(ctx);
            }
            if shortcuts_after_canvas && !self.editor.masks.dragging() {
                self.shortcuts(ctx, false);
            }
            self.schedule(ctx);
        } else {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.33);
                    ui.heading(tr("把照片或文件夹拖到这里"));
                    ui.weak(tr("支持 RAW、JPEG、PNG、TIFF 和 WebP，保留原片"));
                    ui.add_space(10.);
                    ui.horizontal(|ui| {
                        let width = ui.available_width();
                        ui.add_space(((width - 216.) * 0.5).max(0.));
                        if ui
                            .add_enabled(self.file_op.is_none(), Button::new(tr("导入照片…")))
                            .clicked()
                        {
                            self.command(ctx, Command::PickFiles);
                        }
                        if ui
                            .add_enabled(self.file_op.is_none(), Button::new(tr("导入文件夹…")))
                            .clicked()
                        {
                            self.command(ctx, Command::PickFolder);
                        }
                    });
                });
            });
        }
        self.dialogs(ctx);
        if let Some(doc) = &self.doc {
            // Export runs in an isolated worker session and validates each photo independently,
            // so only block while an interactive modal tool operation is in progress.
            self.export.show(
                ctx,
                &mut self.strip,
                doc,
                self.editor.index,
                !self.editor.is_modal_busy(),
            );
        }
        if let Some(leave) = self.leave.clone() {
            let p = library::widgets::Palette::get(ctx);
            let modal = p.dialog(egui::Id::new("leave")).show(ctx, |ui| {
                ui.set_width(360.);
                ui.spacing_mut().item_spacing = egui::vec2(8., 10.);
                ui.heading(tr("保存项目更改？"));
                ui.label(tr("原片始终保留。不保存将放弃上次保存后的所有编辑。"));
                if self.save_op.is_some() {
                    ui.horizontal(|ui| {
                        ui.add(egui::Spinner::new().size(14.));
                        ui.label(tr("正在保存…"));
                    });
                    return;
                }
                let (bar, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 34.),
                    egui::Sense::hover(),
                );
                let save_rect = bar.with_min_x(bar.right() - if is_en() { 126. } else { 108. });
                let discard_rect = bar
                    .with_min_x(save_rect.left() - if is_en() { 96. } else { 90. })
                    .with_max_x(save_rect.left() - 8.);
                let cancel_rect = bar
                    .with_min_x(discard_rect.left() - 80.)
                    .with_max_x(discard_rect.left() - 8.);
                if p.button(ui, cancel_rect, "取消", false, 6, true).clicked() {
                    self.leave = None;
                }
                if p.button(ui, discard_rect, "不保存", false, 6, true).clicked() {
                    self.finish_leave(ctx, leave);
                }
                if p.button(ui, save_rect, "保存并继续", true, 6, true).clicked() {
                    self.save(ctx);
                }
            });
            if modal.should_close() && self.save_op.is_none() {
                self.leave = None;
            }
        }
        self.rename_project_modal(ctx);
        self.toast_overlay(ctx);
        self.drag_drop_overlay(ctx);
    }

    fn toast_overlay(&mut self, ctx: &egui::Context) {
        if self.notice.is_empty() {
            self.notice_until = None;
            return;
        }
        let Some(until) = self.notice_until else {
            return;
        };
        let now = Instant::now();
        if now >= until {
            self.notice.clear();
            self.notice_until = None;
            return;
        }
        ctx.request_repaint_after(until - now + Duration::from_millis(16));
        let screen = ctx.screen_rect();
        let bottom_inset = if self.workspace.gallery {
            18.
        } else if self.strip.collapsed {
            crate::layout::STRIP_COLLAPSED + 14.
        } else {
            crate::layout::STRIP_HEIGHT.min(screen.height() * 0.25) + 14.
        };
        let p = library::widgets::Palette::get(ctx);
        let msg = self.notice.clone();
        egui::Area::new(egui::Id::new("pm-toast-overlay"))
            .order(egui::Order::Foreground)
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0., -bottom_inset))
            .show(ctx, |ui| {
                let frame = egui::Frame::NONE
                    .fill(p.overlay_bg)
                    .stroke(egui::Stroke::new(1_f32, p.overlay_border))
                    .corner_radius(crate::style::R_MD)
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 6],
                        blur: 16,
                        spread: 0,
                        color: egui::Color32::from_black_alpha(if p.light { 24 } else { 64 }),
                    })
                    .inner_margin(egui::Margin::symmetric(14, 8));
                let resp = frame
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (dot_r, _) = ui.allocate_exact_size(
                                egui::vec2(8., 16.),
                                egui::Sense::hover(),
                            );
                            ui.painter().circle_filled(dot_r.center(), 3., p.accent);
                            ui.label(
                                egui::RichText::new(&msg)
                                    .color(p.text)
                                    .size(12.5),
                            );
                        });
                    })
                    .response;
                if resp.interact(egui::Sense::click()).clicked() {
                    self.notice.clear();
                    self.notice_until = None;
                }
            });
    }

    fn drag_drop_overlay(&self, ctx: &egui::Context) {
        if self.dialog_open() {
            return;
        }
        let hovered = ctx.input(|i| i.raw.hovered_files.len());
        if hovered == 0 {
            return;
        }
        let screen = ctx.screen_rect();
        let p = library::widgets::Palette::get(ctx);
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("drag-drop-overlay"),
        ));
        painter.rect_filled(screen, 0, egui::Color32::from_black_alpha(150));
        let card = egui::Rect::from_center_size(screen.center(), egui::vec2(420., 148.));
        painter.rect(
            card,
            12,
            p.panel,
            (2., p.accent),
            egui::StrokeKind::Inside,
        );
        crate::icons::paint(
            &painter,
            egui::Rect::from_center_size(card.center() - egui::vec2(0., 28.), egui::vec2(34., 34.)),
            "image-plus",
            p.accent,
        );
        let title = if self.doc.is_some() {
            if is_en() {
                format!("Drop to import {hovered} item(s) into current project")
            } else {
                format!("松开鼠标导入 {hovered} 项到当前项目")
            }
        } else if is_en() {
            format!("Drop to open or import {hovered} item(s)")
        } else {
            format!("松开鼠标打开或导入 {hovered} 项")
        };
        painter.text(
            card.center() + egui::vec2(0., 12.),
            egui::Align2::CENTER_CENTER,
            title,
            egui::FontId::proportional(16.),
            p.text,
        );
        painter.text(
            card.center() + egui::vec2(0., 38.),
            egui::Align2::CENTER_CENTER,
            tr("支持 RAW、JPEG、PNG、TIFF、WebP、文件夹及 .pmn 工程"),
            egui::FontId::proportional(12.),
            p.subtle,
        );
    }
}

impl Desktop {
    fn shortcuts(&mut self, ctx: &egui::Context, held: bool) {
        if self.dialog_open() || ctx.memory(|m| m.top_modal_layer().is_some()) {
            return;
        }
        let editing_text = crate::widgets::editing_text(ctx);
        let blocked = editing_text || ctx.memory(|m| m.any_popup_open());
        self.editor.before_key = !self.workspace.gallery
            && !self.editor.activity.is_composing()
            && !self.editor.is_modal_busy()
            && ctx.input(|i| {
                if !i.focused || !i.key_down(Key::Backslash) {
                    return false;
                }
                let pressed = i.events.iter().any(|e| {
                    matches!(
                        e,
                        egui::Event::Key {
                            key: Key::Backslash,
                            pressed: true,
                            repeat: false,
                            ..
                        }
                    )
                });
                if pressed { !blocked } else { held }
            });
        let prev_before = self.editor.before;
        self.editor.before = self.editor.before_key;
        if self.editor.before != prev_before {
            self.editor.changed_at = Some(Instant::now());
            crate::trace::ui_trigger(
                "compare",
                if self.editor.before {
                    "original_key_on"
                } else {
                    "original_key_off"
                },
                format!("edit={}", self.editor.edit),
            );
        }
        if blocked {
            return;
        }
        let cmd = egui::Modifiers::COMMAND;
        let consume = |modifiers, key| ctx.input_mut(|i| i.consume_key(modifiers, key));
        if !self.workspace.gallery
            && !self.workspace.folded
            && self.workspace.inspector == super::workspace::InspectorTab::Adjust
            && self.editor.adjustment == Adjustment::Local
            && matches!(self.editor.activity, Activity::Adjust)
            && !self.editor.before
            && !self.editor.canvas.original
            && !self.editor.canvas.split
            && !self.editor.masks.dragging()
            && !self.editor.tool_pending
            && self.editor.masks.has_selected_component()
            && consume(egui::Modifiers::NONE, Key::Delete)
        {
            self.commit(None);
            let e = &mut self.editor;
            if let Some(photo) = self
                .doc
                .as_mut()
                .and_then(|doc| doc.project.photos.get_mut(e.index))
            {
                match e.masks.delete_selected_component(photo) {
                    Ok(true) => {
                        e.edit += 1;
                        e.changed_at = Some(Instant::now());
                        e.gesture = true;
                        e.failed = None;
                        self.commit(Some("删除蒙版组件"));
                        ctx.request_repaint();
                    }
                    Ok(false) => (),
                    Err(error) => {
                        self.error = Some(if is_en() {
                            format!("Failed to delete mask component · {error:#}")
                        } else {
                            format!("删除蒙版组件失败 · {error:#}")
                        });
                    }
                }
            }
            return;
        }
        if consume(egui::Modifiers::NONE, Key::Questionmark)
            || consume(egui::Modifiers::SHIFT, Key::Questionmark)
            || consume(egui::Modifiers::SHIFT, Key::Slash)
            || consume(egui::Modifiers::NONE, Key::F1)
        {
            self.workspace.shortcuts_help = true;
            return;
        }
        if !self.workspace.gallery && !self.workspace.tool_exit && pressed_once(ctx, Key::Tab) {
            self.workspace.folded = !self.workspace.folded;
            if self.workspace.folded {
                ctx.memory_mut(|m| m.close_popup());
            }
            return;
        }
        if !self.workspace.gallery
            && !self.editor.activity.is_composing()
            && !self.editor.is_modal_busy()
            && self.photo().is_some()
            && pressed_once(ctx, Key::Y)
        {
            self.editor.canvas.split = !self.editor.canvas.split;
            self.editor.changed_at = Some(Instant::now());
            crate::trace::ui_trigger(
                "compare",
                if self.editor.canvas.split {
                    "split_key_on"
                } else {
                    "split_key_off"
                },
                format!("edit={}", self.editor.edit),
            );
            return;
        }
        if !self.workspace.gallery && !editing_text && pressed_once(ctx, Key::C) {
            self.toggle_crop();
            return;
        }
        if self.editor.activity.is_composing() {
            if !editing_text && pressed_once(ctx, Key::Escape) {
                self.cancel_crop_or_gesture();
                return;
            }
            if !editing_text && pressed_once(ctx, Key::Enter) {
                self.apply_tool(ctx);
                return;
            }
        }
        if consume(cmd | egui::Modifiers::SHIFT, Key::C) && self.photo().is_some() {
            self.copy_settings();
            return;
        }
        if consume(cmd | egui::Modifiers::SHIFT, Key::V)
            && self.photo().is_some()
            && self.finish_exclusive_activity(true)
        {
            self.paste_settings();
            return;
        }
        if consume(cmd | egui::Modifiers::SHIFT, Key::S) {
            if self
                .doc
                .as_ref()
                .is_some_and(|d| d.project.photos.len() > 1)
            {
                if self.finish_exclusive_activity(true) {
                    self.workspace.open_sync();
                } else {
                    self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再同步"));
                }
            }
        } else if consume(cmd, Key::S) {
            self.workspace.deferred_commit_at = None;
            if !ctx.input(|i| i.pointer.primary_down()) {
                self.commit(None);
            }
            self.save(ctx);
        }
        if consume(cmd | egui::Modifiers::SHIFT, Key::Z) || consume(cmd, Key::Y) {
            self.workspace.deferred_commit_at = None;
            self.history(HistoryAction::Redo);
        } else if consume(cmd, Key::Z) {
            self.workspace.deferred_commit_at = None;
            let batch_undo_matches = self.workspace.last_batch_undo.as_ref().is_some_and(|undo| {
                self.photo().is_some_and(|p| {
                    undo.entries
                        .iter()
                        .any(|&(idx, cur)| idx == self.editor.index && p.history.cursor() == cur)
                })
            });
            if batch_undo_matches {
                self.undo_last_batch_sync();
            } else {
                self.history(HistoryAction::Undo);
            }
        }
        if consume(cmd | egui::Modifiers::SHIFT, Key::E) && self.photo().is_some() {
            if self.finish_exclusive_activity(true) {
                self.quick_export(ctx);
            } else {
                self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
            }
        } else if consume(cmd, Key::E) && self.photo().is_some() {
            if self.export.busy() || self.export.last_failed_count() > 0 {
                self.export.open = true;
            } else if self.finish_exclusive_activity(true) {
                self.export.open = true;
            } else {
                self.notify(tr("当前工具有未应用的修改，请先「应用」或「放弃」后再导出"));
            }
        }
        if consume(cmd, Key::A) && self.editor.activity.is_adjust() {
            if let Some(doc) = self.doc.as_ref() {
                let n = self.strip.select_all_visible(doc);
                if n > 0 {
                    self.notify(if is_en() {
                        format!("Selected all {n} visible photos")
                    } else {
                        format!("已全选 {n} 张可见照片")
                    });
                }
            }
            return;
        }
        if !self.workspace.gallery && !self.editor.activity.is_composing() {
            if !editing_text && pressed_once(ctx, Key::Z) {
                self.editor.canvas.toggle_100_zoom(ctx.pointer_latest_pos());
                return;
            }
            if consume(cmd, Key::Num0) {
                self.editor.canvas.fit();
            } else if consume(cmd, Key::Num1) {
                self.editor.canvas.actual_size();
            } else if consume(cmd, Key::Num2) {
                self.editor.canvas.set_zoom(2.0);
            } else if consume(cmd, Key::Plus) || consume(cmd, Key::Equals) {
                self.editor.canvas.step_zoom(1.25);
            } else if consume(cmd, Key::Minus) {
                self.editor.canvas.step_zoom(0.8);
            }
        }
        if consume(cmd, Key::O) {
            self.command(ctx, Command::PickFiles);
        }
        if ctx.wants_keyboard_input() {
            return;
        }
        if !self.workspace.gallery
            && self.workspace.inspector == super::workspace::InspectorTab::Beauty
            && self.editor.activity.is_adjust()
            && self.photo().is_some_and(|p| p.params.is_relight_active())
            && pressed_once(ctx, Key::H)
        {
            crate::beauty::relight::toggle_gizmo(ctx);
            ctx.request_repaint();
            return;
        }
        if self.editor.activity.is_adjust() && self.photo().is_some() {
            if self.strip.selected.len() > 1
                && !self.editor.picking_color
                && pressed_once(ctx, Key::Escape)
            {
                self.strip.clear_multi_selection(self.editor.index);
                self.notify(tr("已取消多选"));
                return;
            }
            if !self.workspace.gallery
                && pressed_once(ctx, Key::G)
                && self.finish_exclusive_activity(true)
            {
                self.workspace.gallery = true;
                return;
            }
            if self.workspace.gallery
                && (pressed_once(ctx, Key::Enter)
                    || pressed_once(ctx, Key::D)
                    || pressed_once(ctx, Key::Space))
            {
                self.workspace.gallery = false;
                self.strip.reveal = true;
                return;
            }
            // Culling hotkeys: 1-5 stars, 0 clear rating, P Picked, X Rejected, U Pending.
            let rating_key = [
                (Key::Num0, 0u8),
                (Key::Num1, 1),
                (Key::Num2, 2),
                (Key::Num3, 3),
                (Key::Num4, 4),
                (Key::Num5, 5),
            ]
            .into_iter()
            .find_map(|(k, r)| pressed_once(ctx, k).then_some(r));
            if let Some(star) = rating_key {
                let active = self.editor.index;
                let mut notice_msg: Option<String> = None;
                let mut advance_to: Option<usize> = None;
                if let Some(doc) = self.doc.as_mut() {
                    let targets = self.strip.action_targets(active, doc.project.photos.len());
                    let next = if star == 0 || targets.iter().all(|&i| doc.rating(i) == star) {
                        0
                    } else {
                        star
                    };
                    let changed = self.strip.set_rating_many(doc, &targets, next);
                    if changed > 0 {
                        self.modified += 1;
                        notice_msg = Some(if next == 0 {
                            if targets.len() > 1 {
                                if is_en() {
                                    format!("Cleared rating on {changed} photo(s)")
                                } else {
                                    format!("已清除 {changed} 张照片的评分")
                                }
                            } else {
                                tr("已清除评分").into()
                            }
                        } else if targets.len() > 1 {
                            if is_en() {
                                format!("Rated {changed} photo(s) {next}★")
                            } else {
                                format!("已将 {changed} 张照片评为 {next} 星")
                            }
                        } else if is_en() {
                            format!("Rated {next}★")
                        } else {
                            format!("已评为 {next} 星")
                        });
                    }
                    if self.strip.auto_advance && targets.len() == 1 {
                        advance_to = self.strip.adjacent(doc, active, true);
                    }
                }
                if let Some(msg) = notice_msg {
                    self.notify(msg);
                }
                if let Some(next_idx) = advance_to {
                    self.select(next_idx);
                }
                return;
            }
            let flag_key = [
                (Key::P, Flag::Picked),
                (Key::X, Flag::Rejected),
                (Key::U, Flag::Pending),
            ]
            .into_iter()
            .find_map(|(k, f)| pressed_once(ctx, k).then_some(f));
            if let Some(flag) = flag_key {
                let active = self.editor.index;
                let mut notice_msg: Option<String> = None;
                let mut advance_to: Option<usize> = None;
                if let Some(doc) = self.doc.as_mut() {
                    let targets = self.strip.action_targets(active, doc.project.photos.len());
                    let changed = self.strip.set_flag_many(doc, &targets, flag);
                    if changed > 0 {
                        self.modified += 1;
                        let flag_label = tr(flag.label());
                        notice_msg = Some(if targets.len() > 1 {
                            if is_en() {
                                format!("Flagged {changed} photo(s) as {flag_label}")
                            } else {
                                format!("已将 {changed} 张照片标记为「{flag_label}」")
                            }
                        } else if is_en() {
                            format!("Flagged as {flag_label}")
                        } else {
                            format!("已标记为「{flag_label}」")
                        });
                    }
                    if self.strip.auto_advance && targets.len() == 1 {
                        advance_to = self.strip.adjacent(doc, active, true);
                    }
                }
                if let Some(msg) = notice_msg {
                    self.notify(msg);
                }
                if let Some(next_idx) = advance_to {
                    self.select(next_idx);
                }
                return;
            }
        }
        if self.workspace.gallery {
            let down = consume(egui::Modifiers::NONE, Key::ArrowDown);
            if down || consume(egui::Modifiers::NONE, Key::ArrowUp) {
                if let Some(index) = self
                    .doc
                    .as_ref()
                    .and_then(|doc| self.strip.vertical_adjacent(doc, self.editor.index, down))
                {
                    self.select(index);
                }
                return;
            }
        }
        let next = consume(egui::Modifiers::NONE, Key::ArrowRight);
        if next || consume(egui::Modifiers::NONE, Key::ArrowLeft) {
            if let Some(index) = self
                .doc
                .as_ref()
                .and_then(|doc| self.strip.adjacent(doc, self.editor.index, next))
            {
                self.select(index);
            }
        }
    }
}
