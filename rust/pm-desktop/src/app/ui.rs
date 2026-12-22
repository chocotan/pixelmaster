use super::*;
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
    pub(crate) fn focus_shortcut(&mut self, ctx: &egui::Context, repeat: bool) -> bool {
        if self.workspace.gallery
            || self.photo().is_none()
            || self.workspace.tool_exit
            || (!self.workspace.focus_mode && self.editor.info.is_none())
            || self.dialog_open()
            || self.workspace.progress
            || self.workspace.details
            || ctx.memory(|m| {
                m.focused().is_some() || m.any_popup_open() || m.top_modal_layer().is_some()
            })
            || ctx.input(|i| !i.focused)
        {
            return false;
        }
        // Do not move the viewport or start keyboard traversal in the middle of a stroke.
        if !repeat
            && !ctx.input(|i| i.pointer.any_down())
            && !self.editor.tools.stroke_active()
            && !self.editor.ai_remove.gesture_active()
            && !self.editor.masks.dragging()
        {
            self.workspace.focus_mode = !self.workspace.focus_mode;
        }
        true
    }

    fn focus_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("focus-bar")
            .exact_height(38.)
            .show(ctx, |ui| {
                self.tool_shortcuts(ui);
                ui.horizontal_centered(|ui| {
                    let exit = ui.button("退出专注  Tab");
                    if exit.clicked() {
                        exit.surrender_focus();
                        self.workspace.focus_mode = false;
                        ctx.request_repaint();
                    }
                    if ui.button("进度").clicked() {
                        self.workspace.progress = !self.workspace.progress;
                    }
                    if self.show_feedback(ui, ui.available_rect_before_wrap()) {
                        return;
                    }
                    if let Some(name) = self.photo().and_then(|p| p.path.file_name()) {
                        ui.add(egui::Label::new(name.to_string_lossy()).truncate());
                    }
                });
            });
    }

    pub(crate) fn interrupt_input(&mut self) {
        let e = &mut self.editor;
        e.before = false;
        e.canvas.original = false;
        e.tools.cancel_stroke();
        e.ai_remove.cancel_gesture();
        e.masks.cancel();
        // Preserve any edits already applied by a slider or a mask handle.
        self.commit(None);
    }

    pub(crate) fn poll_background(&mut self) -> bool {
        if let Some(message) = self.workspace.preparation.poll() {
            self.notify(message);
        }
        let exporting = self.export.busy();
        self.export.poll();
        if exporting && !self.export.busy() {
            self.notify_export();
        }
        self.export.busy() || self.workspace.preparation.running()
    }

    pub fn update(&mut self, ctx: &egui::Context) {
        self.poll_files();
        self.poll_worker(ctx);
        self.poll_ai_remove(ctx);
        self.poll_composition(ctx);
        self.poll_background();
        if ctx.input(|i| i.viewport().close_requested())
            && (self.dirty()
                || !self.editor.activity.is_adjust()
                || self.file_op.is_some()
                || self.export.busy())
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.request_leave(ctx, Leave::Quit);
        }
        if !self.dirty() && self.file_op.is_none() {
            if let Some(leave) = self.leave.take() {
                self.finish_leave(ctx, leave);
            }
        }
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
                    self.shortcuts(ctx);
                }
            }
        }
        if self.error.is_some() {
            egui::TopBottomPanel::top("alert").show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        ui.visuals().error_fg_color,
                        self.error.as_deref().unwrap_or_default(),
                    );
                    if self.editor.failed.is_some() && ui.button("重试预览").clicked() {
                        self.editor.failed = None;
                        self.error = None;
                    }
                    if self.editor.failed.is_some()
                        && self.photo().is_some_and(|p| p.dcp_profile_path().is_some())
                        && ui.button("清除 DCP").clicked()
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
                    if ui.button("关闭提示").clicked() {
                        self.error = None;
                    }
                });
            });
        }
        if self.doc.is_none() {
            let cmd = egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(ctx, |ui| {
                    ui.add_enabled_ui(self.file_op.is_none(), |ui| self.library.show(ui))
                        .inner
                })
                .inner;
            if let Some(cmd) = cmd {
                self.command(ctx, cmd);
            }
            return;
        }
        if self.workspace.tool_exit {
            self.workspace.folded = false;
        }
        if self.workspace.gallery || self.photo().is_none() || self.workspace.tool_exit {
            self.workspace.focus_mode = false;
        }
        if self.workspace.focus_mode {
            self.focus_bar(ctx);
        } else {
            self.top_bar(ctx);
        }
        if self.doc.is_none() {
            return;
        }
        if self.workspace.gallery {
            self.editor.close_beauty(ctx);
            self.gallery(ctx);
        } else if self.photo().is_some() {
            self.workspace(ctx);
            if shortcuts_after_canvas && !self.editor.masks.dragging() {
                self.shortcuts(ctx);
            }
            self.schedule(ctx);
        } else {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.33);
                    ui.heading("把照片或文件夹拖到这里");
                    ui.weak("支持 RAW、JPEG、PNG、TIFF 和 WebP，保留原片");
                    if ui
                        .add_enabled(self.file_op.is_none(), Button::new("导入照片…"))
                        .clicked()
                    {
                        self.open_paths(ctx, library::pick_files());
                    }
                });
            });
        }
        self.dialogs(ctx);
        if let Some(doc) = &self.doc {
            self.export.show(
                ctx,
                &mut self.strip,
                doc,
                self.editor.index,
                !self.editor.is_modal_busy()
                    && (self.workspace.gallery || self.editor.info.is_some())
                    && self.editor.failed.is_none(),
            );
        }
        if let Some(leave) = self.leave.clone() {
            let p = library::widgets::Palette::get(ctx);
            p.dialog(egui::Id::new("leave")).show(ctx, |ui| {
                ui.heading("保存项目更改？");
                ui.label("原片始终保留。不保存将放弃上次保存后的所有编辑。");
                if self.file_op.is_some() {
                    ui.label("正在保存…");
                    return;
                }
                ui.horizontal(|ui| {
                    if ui.button("取消").clicked() {
                        self.leave = None;
                    }
                    if ui.button("不保存").clicked() {
                        self.finish_leave(ctx, leave);
                    }
                    if ui.button("保存并继续").clicked() {
                        self.save(ctx);
                    }
                });
            });
        }
    }
}

impl Desktop {
    fn shortcuts(&mut self, ctx: &egui::Context) {
        let editing_text = ctx
            .memory(|m| m.focused())
            .is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some());
        if editing_text || ctx.memory(|m| m.any_popup_open() || m.top_modal_layer().is_some()) {
            return;
        }
        self.editor.before = !self.editor.activity.is_composing()
            && ctx.input(|i| i.focused && i.key_down(Key::Backslash));
        let cmd = egui::Modifiers::COMMAND;
        let consume = |modifiers, key| ctx.input_mut(|i| i.consume_key(modifiers, key));
        if !self.workspace.gallery
            && !self.workspace.folded
            && !self.workspace.focus_mode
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
                    Err(error) => self.error = Some(format!("删除蒙版组件失败 · {error:#}")),
                }
            }
            return;
        }
        if !self.workspace.gallery && pressed_once(ctx, Key::C) {
            self.toggle_crop();
            return;
        }
        if self.editor.activity.is_composing() {
            if pressed_once(ctx, Key::Escape) {
                self.cancel_crop_or_gesture();
                return;
            }
            if !ctx.wants_keyboard_input() && pressed_once(ctx, Key::Enter) {
                self.apply_tool(ctx);
                return;
            }
        }
        if consume(cmd | egui::Modifiers::SHIFT, Key::S) {
            if self
                .doc
                .as_ref()
                .is_some_and(|d| d.project.photos.len() > 1)
                && !self.editor.is_modal_busy()
                && self.finish_exclusive_activity(true)
            {
                self.workspace.open_sync();
            }
        } else if consume(cmd, Key::S) {
            self.save(ctx);
        }
        if consume(cmd | egui::Modifiers::SHIFT, Key::Z) || consume(cmd, Key::Y) {
            self.history(HistoryAction::Redo);
        } else if consume(cmd, Key::Z) {
            self.history(HistoryAction::Undo);
        }
        if consume(cmd, Key::E)
            && self.photo().is_some()
            && !self.editor.is_modal_busy()
            && self.finish_exclusive_activity(true)
        {
            self.export.open = true;
        }
        if !self.workspace.gallery && !self.editor.activity.is_composing() {
            if consume(cmd, Key::Num0) {
                self.editor.canvas.fit();
            } else if consume(cmd, Key::Num1) {
                self.editor.canvas.actual_size();
            } else if consume(cmd, Key::Plus) || consume(cmd, Key::Equals) {
                self.editor.canvas.step_zoom(1.25);
            } else if consume(cmd, Key::Minus) {
                self.editor.canvas.step_zoom(0.8);
            }
        }
        if consume(cmd, Key::O) {
            self.open_paths(ctx, library::pick_files());
        }
        if ctx.wants_keyboard_input() {
            return;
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
