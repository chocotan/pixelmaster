use super::{
    options::{default_directory, ResizeMode, Scope, FORMATS},
    BatchView, Export,
};
use crate::{
    i18n::{is_en, tr},
    library::widgets::*,
    style,
    widgets::{button, Look},
};
use egui::{self, vec2, Align2, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Ui};
use pm_engine::project::Project;
use std::{path::Path, time::Instant};

const DIALOG_W: f32 = 540.;
const CONTENT_W: f32 = DIALOG_W - 32.;
const LABEL_W: f32 = 92.;
const CTRL_W: f32 = CONTENT_W - LABEL_W;

fn hairline(ui: &Ui, p: Palette, x: f32, y: f32) {
    ui.painter()
        .hline(x..=x + CONTENT_W, y, (1., p.line_subtle));
}

impl Export {
    pub(super) fn dialog(
        &mut self,
        ui: &mut Ui,
        p: Palette,
        project: &Project,
        index: usize,
        enabled: bool,
        batch: &BatchView<'_>,
    ) -> bool {
        let photo = &project.photos[index].path;
        let o = ui.min_rect().min;
        let mut close = self.header(ui, p, o);
        let mut count = 0usize;
        let mut hdr_ok = true;

        let was_editing_text = ui
            .ctx()
            .memory(|m| m.focused())
            .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some());

        let scroll_top = o + vec2(0., 46.);
        let max_scroll_h = (ui.ctx().screen_rect().height() - 168.).clamp(260., 760.);
        let scroll_rect = Rect::from_min_size(scroll_top, vec2(DIALOG_W, max_scroll_h));
        let mut body_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("export-dialog-body-box")
                .max_rect(scroll_rect),
        );
        let scroll_out = egui::ScrollArea::vertical()
            .id_salt("export-dialog-scroll")
            .max_height(max_scroll_h)
            .auto_shrink([false, true])
            .show(&mut body_ui, |ui| {
                let start = ui.min_rect().min;
                let mut pos = start + vec2(16., 14.);

                pos.y += self.destination(ui, p, pos, photo);
                pos.y += 14.;
                hairline(ui, p, pos.x, pos.y);
                pos.y += 14.;

                let (range_h, range_count) = self.ranges(ui, p, pos, batch);
                count = range_count;
                pos.y += range_h;
                pos.y += 14.;
                hairline(ui, p, pos.x, pos.y);
                pos.y += 14.;

                pos.y += self.format_and_naming(ui, p, pos, photo);
                pos.y += 14.;
                hairline(ui, p, pos.x, pos.y);
                pos.y += 14.;

                let resize_h = self.resize_section(ui, p, pos);
                if resize_h > 0. {
                    pos.y += resize_h;
                    pos.y += 14.;
                    hairline(ui, p, pos.x, pos.y);
                    pos.y += 14.;
                }

                pos.y += self.metadata_and_watermark(ui, p, pos);

                if self.prefs.format == "exr" {
                    let blocker = batch
                        .indices(self.scope, self.include_hidden)
                        .find_map(|i| super::hdr_export_blocker(&project.photos[i]));
                    hdr_ok = blocker.is_none();
                    let hint = blocker
                        .unwrap_or_else(|| tr("按所选照片当前的 HDR 设置导出；不会修改调色参数。"));
                    let color = if hdr_ok { p.text } else { p.warning };
                    pos.y += 10.;
                    let galley = ui.painter().layout(
                        hint.into(),
                        FontId::proportional(12.),
                        color,
                        CONTENT_W,
                    );
                    let height = galley.size().y;
                    ui.painter().galley(pos, galley, color);
                    pos.y += height;
                }
                if self.busy() || !self.message.is_empty() || !self.failed_items.is_empty() {
                    pos.y += 12.;
                    pos.y += self.status(ui, p, pos);
                }
                let dir_empty = self.prefs.custom && self.prefs.dir.trim().is_empty();
                let warning = if count == 0 {
                    Some((batch.empty_reason(self.scope), p.warning))
                } else if dir_empty {
                    Some((tr("请选择目标文件夹"), p.subtle))
                } else if !self.prefs.valid_directory() {
                    Some((tr("保存路径无效"), p.warning))
                } else if !self.prefs.valid_suffix() {
                    Some((tr("文件名后缀无效"), p.warning))
                } else if !enabled && !self.busy() {
                    Some((tr("请先完成当前工具操作"), p.warning))
                } else {
                    self.prefs_error.as_deref().map(|e| (e, p.warning))
                };
                if let Some((msg, color)) = warning {
                    let line = rect(pos, 0., 8., CONTENT_W, 18.);
                    truncate(ui, line, msg, FontId::proportional(11.5), color);
                    ui.interact(line, ui.id().with("导出提示"), Sense::hover())
                        .on_hover_text(msg);
                    pos.y += 26.;
                }
                let body_h = (pos.y - start.y + 14.).max(120.);
                ui.allocate_space(vec2(DIALOG_W, body_h));
                body_h
            });
        let used_scroll_h = scroll_out.inner.min(max_scroll_h);
        let ready = enabled
            && count > 0
            && hdr_ok
            && self.submitted.is_none()
            && self.prefs.valid_directory()
            && self.prefs.valid_suffix()
            && !self.run.as_ref().is_some_and(|r| r.cancel.is_cancelled());
        let footer = Rect::from_min_size(o + vec2(0., 46. + used_scroll_h), vec2(DIALOG_W, 56.));
        ui.set_min_size(vec2(DIALOG_W, footer.bottom() - o.y));
        let (dismiss, mut submit) = self.footer(ui, p, footer, photo, count, ready);
        // Let Enter trigger export immediately (Ctrl+E -> Enter) when not typing in an input or popup.
        let editing_text = ui
            .ctx()
            .memory(|m| m.focused())
            .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some());
        if ready
            && !was_editing_text
            && !editing_text
            && !ui.memory(|m| m.any_popup_open())
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Enter))
        {
            submit = true;
        }
        close |= dismiss;
        if submit && ready {
            match self.start(ui.ctx(), project, batch) {
                Ok(()) => close = true,
                Err(e) => {
                    self.message = if is_en() {
                        format!("Failed to start export · {e:#}")
                    } else {
                        format!("无法开始导出 · {e:#}")
                    };
                }
            }
        }
        close
    }

    fn header(&self, ui: &Ui, p: Palette, o: Pos2) -> bool {
        let title = ui.painter().text(
            o + vec2(16., 23.),
            Align2::LEFT_CENTER,
            tr("导出"),
            style::medium_font(ui.ctx(), 16.),
            p.text,
        );
        if let Some(run) = &self.run {
            let remaining = run.total.saturating_sub(run.finished);
            let badge = ui.painter().layout_no_wrap(
                if is_en() {
                    format!("Exporting · {remaining} left")
                } else {
                    format!("导出中 · 剩余 {remaining} 张")
                },
                FontId::proportional(11.),
                p.accent,
            );
            let r = rect(title.right_center(), 10., -11., badge.size().x + 16., 22.);
            ui.painter().rect_filled(r, style::R_SM, p.selected);
            ui.painter()
                .galley(r.center() - badge.size() / 2., badge, p.accent);
        }
        ui.painter()
            .hline(o.x..=o.x + DIALOG_W, o.y + 45.5, (1., p.line_subtle));
        p.icon_button(
            ui,
            rect(o, DIALOG_W - 38., 10., 26., 26.),
            "x",
            "关闭  Esc",
        )
        .clicked()
    }

    fn destination(&mut self, ui: &mut Ui, p: Palette, o: Pos2, photo: &Path) -> f32 {
        text(ui, o + vec2(0., 15.), "保存位置", 12.5, p.secondary);
        let mut dest_idx = usize::from(self.prefs.custom);
        let seg_r = rect(o, LABEL_W, 0., CTRL_W, 30.);
        let prev_custom = self.prefs.custom;
        let mut focus_custom_dir = false;
        if p.segmented(
            ui,
            seg_r,
            ui.id().with("export-dest-mode"),
            &["原图子目录", "指定目录"],
            &mut dest_idx,
        ) {
            self.prefs.custom = dest_idx == 1;
            if self.prefs.custom && !prev_custom {
                focus_custom_dir = true;
            }
        }

        let parent = photo.parent().unwrap_or(Path::new("."));
        let default_dir = default_directory(photo);
        let default = default_dir.display().to_string();
        if self.prefs.custom {
            text(ui, o + vec2(0., 53.), "目标目录", 12., p.muted);
            let trimmed = self.prefs.dir.trim();
            let custom_exists = if trimmed.is_empty() {
                false
            } else if let Some((cached_dir, checked_at, cached)) = &self.dir_exists_cache {
                if cached_dir == trimmed
                    && checked_at.elapsed() < std::time::Duration::from_millis(500)
                {
                    *cached
                } else {
                    let exists = Path::new(trimmed).is_dir();
                    self.dir_exists_cache = Some((trimmed.to_owned(), Instant::now(), exists));
                    exists
                }
            } else {
                let exists = Path::new(trimmed).is_dir();
                self.dir_exists_cache = Some((trimmed.to_owned(), Instant::now(), exists));
                exists
            };
            let open_w = if custom_exists { 34. } else { 0. };
            let browse_w = if is_en() { 82. } else { 70. };
            let input_w = CTRL_W - (browse_w + 6.) - open_w;
            let dir_resp = p.input(
                ui,
                rect(o, LABEL_W, 38., input_w, 30.),
                ui.id().with("指定目录输入"),
                &mut self.prefs.dir,
                &default,
                true,
            );
            if focus_custom_dir {
                dir_resp.request_focus();
            }
            let browse_r = rect(o, LABEL_W + input_w + 6., 38., browse_w, 30.);
            if button(ui, browse_r, "folder", "浏览", "", Look::Box).clicked() {
                let start = if custom_exists {
                    Path::new(self.prefs.dir.trim())
                } else {
                    parent
                };
                if let Some(path) = rfd::FileDialog::new().set_directory(start).pick_folder() {
                    if let Some(dir) = path.to_str() {
                        self.prefs.dir = dir.to_owned();
                    } else {
                        self.prefs.dir.clear();
                        self.message = tr("目录名称无法表示，请重命名或选择其他目录").into();
                    }
                }
            }
            if custom_exists {
                let open_rect = rect(o, CONTENT_W - 26., 40., 26., 26.);
                if p.icon_button(ui, open_rect, "folder-open", "打开所选导出目录")
                    .clicked()
                {
                    if let Err(e) = open_folder(Path::new(self.prefs.dir.trim())) {
                        self.message = if is_en() {
                            format!("Failed to open folder · {e}")
                        } else {
                            format!("无法打开目录 · {e}")
                        };
                    }
                }
            }
            68.
        } else {
            text(ui, o + vec2(0., 47.), "默认路径", 12., p.muted);
            let path_rect = rect(o, LABEL_W, 38., CTRL_W - 34., 18.);
            truncate(ui, path_rect, &default, FontId::monospace(11.5), p.text);
            ui.interact(path_rect, ui.id().with("默认目录"), Sense::hover())
                .on_hover_text(&default);
            let before = text(
                ui,
                o + vec2(LABEL_W, 64.),
                "自动保存在每张照片所在文件夹的 ",
                11.,
                p.subtle,
            );
            let sub = ui.painter().text(
                before.right_center(),
                Align2::LEFT_CENTER,
                "pixelmaster_export",
                FontId::monospace(11.),
                p.secondary,
            );
            text(ui, sub.right_center(), " 子目录中", 11., p.subtle);
            let export_exists = default_dir.is_dir();
            let (target_dir, tip) = if export_exists {
                (default_dir.as_path(), "打开导出子目录 pixelmaster_export")
            } else {
                (parent, "导出子目录尚未创建，点击打开原图所在目录")
            };
            if p.icon_button(
                ui,
                rect(o, CONTENT_W - 26., 40., 26., 26.),
                "folder-open",
                tip,
            )
            .clicked()
            {
                if let Err(e) = open_folder(target_dir) {
                    self.message = if is_en() {
                        format!("Failed to open folder · {e}")
                    } else {
                        format!("无法打开目录 · {e}")
                    };
                }
            }
            74.
        }
    }

    fn ranges(&mut self, ui: &mut Ui, p: Palette, o: Pos2, batch: &BatchView<'_>) -> (f32, usize) {
        text(ui, o + vec2(0., 9.), "导出范围", 12.5, p.secondary);
        let summary = batch.selection_label();
        let stats = rect(o, LABEL_W, 0., CTRL_W - 124., 18.);
        truncate(ui, stats, &summary, FontId::proportional(12.), p.secondary);
        ui.interact(stats, ui.id().with("已选统计"), Sense::hover())
            .on_hover_text(&summary);

        let gap = 6.;
        let cell_w = (CTRL_W - gap * 3.) / 4.;
        for (i, scope) in Scope::SCOPES.into_iter().enumerate() {
            let (count, hidden) = batch.counts(scope);
            let enabled = count > 0;
            let title = scope.label();
            let r = rect(
                o,
                LABEL_W + (i % 4) as f32 * (cell_w + gap),
                26. + (i / 4) as f32 * 36.,
                cell_w,
                30.,
            );
            let label = format!("{title} ({count})");
            let response = p
                .option_pill(ui, r, &label, self.scope == scope, enabled)
                .on_hover_text(if enabled {
                    if hidden > 0 {
                        if is_en() {
                            format!("{} visible · {hidden} hidden", count - hidden)
                        } else {
                            format!("可见 {} 张 · 隐藏 {hidden} 张", count - hidden)
                        }
                    } else if is_en() {
                        format!("{count} photo(s)")
                    } else {
                        format!("共 {count} 张照片")
                    }
                } else {
                    batch.empty_reason(scope).to_owned()
                });
            if enabled && response.clicked() && self.scope != scope {
                self.scope = scope;
                self.include_hidden = false;
            }
        }
        let (total, hidden) = batch.counts(self.scope);
        let mut h = 92.;
        if hidden > 0 {
            let chk_label = if is_en() {
                format!("Include {hidden} hidden")
            } else {
                format!("包含 {hidden} 张隐藏照片")
            };
            p.checkbox(
                ui,
                rect(o, LABEL_W, 98., CTRL_W, 24.),
                ui.id().with("export-hidden"),
                &mut self.include_hidden,
                &chk_label,
                true,
            );
            h = 122.;
        } else {
            self.include_hidden = false;
        }
        let visible = total - hidden;
        let count = if self.include_hidden { total } else { visible };
        let summary_text = if hidden > 0 {
            if is_en() {
                format!("{visible} visible · Exporting {count}")
            } else {
                format!("可见 {visible} 张 · 最终导出 {count} 张")
            }
        } else if is_en() {
            format!("Exporting {count}")
        } else {
            format!("最终导出 {count} 张")
        };
        ui.painter().text(
            o + vec2(CONTENT_W, 9.),
            Align2::RIGHT_CENTER,
            summary_text,
            style::medium_font(ui.ctx(), 12.),
            p.text,
        );
        (h, count)
    }

    fn format_and_naming(
        &mut self,
        ui: &mut Ui,
        p: Palette,
        o: Pos2,
        photo: &Path,
    ) -> f32 {
        text(ui, o + vec2(0., 15.), "文件格式", 12.5, p.secondary);
        let fmt_w = 220.;
        let r = rect(o, LABEL_W, 0., fmt_w, 30.);
        let select = target(ui, r, "文件格式", true);
        let stroke = if select.hovered() {
            Stroke::new(1.0_f32, p.strong)
        } else if p.light {
            Stroke::new(1.0_f32, p.line)
        } else {
            Stroke::NONE
        };
        ui.painter()
            .rect(r, style::R_SM, p.inset, stroke, StrokeKind::Inside);
        let label = FORMATS
            .iter()
            .find(|(key, _)| *key == self.prefs.format)
            .unwrap()
            .1;
        text(ui, r.left_center() + vec2(12., 0.), label, 12.5, p.text);
        icon(
            ui,
            r.right_center() - vec2(12., 0.),
            "chevron-down",
            14.,
            p.secondary,
        );
        let popup = select.id.with("formats");
        if select.clicked() {
            ui.memory_mut(|m| m.toggle_popup(popup));
        }
        p.popup(ui);
        egui::popup_below_widget(
            ui,
            popup,
            &select,
            egui::popup::PopupCloseBehavior::CloseOnClick,
            |ui| {
                ui.spacing_mut().item_spacing.y = 0.;
                for (key, label) in FORMATS {
                    let (r, _) = ui.allocate_exact_size(vec2(fmt_w - 2., 28.), Sense::hover());
                    let option = target(ui, r, label, true);
                    let active = key == self.prefs.format;
                    if option.hovered() {
                        ui.painter().rect_filled(r, style::R_XS, p.hover);
                    } else if active {
                        ui.painter().rect_filled(r, style::R_XS, p.selected);
                    }
                    text(
                        ui,
                        r.left_center() + vec2(12., 0.),
                        label,
                        12.5,
                        if active { p.accent } else { p.text },
                    );
                    if option.clicked() {
                        self.prefs.format = key.into();
                    }
                }
            },
        );

        let next_y = if self.prefs.format == "exr" {
            text(ui, o + vec2(0., 52.), "HDR 要求", 12.5, p.secondary);
            let hint_rect = rect(o, LABEL_W, 38., CTRL_W, 28.);
            ui.painter()
                .rect_filled(hint_rect, style::R_SM, p.chip_bg);
            truncate(
                ui,
                rect(hint_rect.min, 10., 6., CTRL_W - 20., 16.),
                tr("需开启「影调 → HDR 高动态范围」"),
                FontId::proportional(11.5),
                p.gold,
            );
            ui.interact(hint_rect, ui.id().with("exr-hdr-hint"), Sense::hover())
                .on_hover_text(tr(
                    "OpenEXR 32-bit 浮点导出需要目标照片在「调整 → 影调 → HDR 高动态范围」中启用 HDR；未启用的照片导出时会报错。",
                ));
            74.
        } else {
            let is_jpg = self.prefs.format == "jpg";
            text(
                ui,
                o + vec2(0., 49.),
                "JPEG 品质",
                12.5,
                if is_jpg { p.secondary } else { p.muted },
            );
            let slider_rect = rect(o, LABEL_W, 38., CTRL_W, 40.);
            let mut q_ui = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("export-jpeg-quality")
                    .max_rect(slider_rect),
            );
            if !is_jpg {
                q_ui.disable();
            }
            let mut q = self.prefs.quality as f32;
            if crate::adjust::slider(&mut q_ui, "", &mut q, 50.0..=100.0, 95.0, 0) {
                self.prefs.quality = q.round().clamp(50.0, 100.0) as u32;
            }
            86.
        };

        text(ui, o + vec2(0., next_y + 14.), "文件名后缀", 12.5, p.secondary);
        p.input(
            ui,
            rect(o, LABEL_W, next_y, CTRL_W, 28.),
            ui.id().with("文件名后缀输入"),
            &mut self.prefs.suffix,
            "可选，如 _精修 或 _web",
            false,
        );
        if self.prefs.suffix.contains(['/', '\\']) {
            self.prefs.suffix.retain(|c| c != '/' && c != '\\');
        }
        let preview = self.prefs.filename_preview(photo);
        let readout = if is_en() {
            format!("Output: {preview}")
        } else {
            format!("输出示例：{preview}")
        };
        let preview_rect = rect(o, LABEL_W, next_y + 32., CTRL_W, 16.);
        truncate(ui, preview_rect, &readout, FontId::monospace(11.), p.subtle);
        let preview_resp = ui
            .interact(preview_rect, ui.id().with("命名预览"), Sense::hover())
            .on_hover_text(readout.clone());
        preview_resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Label, true, readout.clone())
        });

        let ow_y = next_y + 56.;
        text(ui, o + vec2(0., ow_y + 15.), "重名处理", 12.5, p.secondary);
        let mut ow_idx = usize::from(self.prefs.overwrite);
        let ow_rect = rect(o, LABEL_W, ow_y, CTRL_W, 30.);
        if p.segmented(
            ui,
            ow_rect,
            ui.id().with("export-overwrite"),
            &["自动递增防覆盖", "覆盖同名成片"],
            &mut ow_idx,
        ) {
            self.prefs.overwrite = ow_idx == 1;
            if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                eprintln!("[export-ui] overwrite={}", self.prefs.overwrite);
            }
        }
        ow_y + 30.
    }

    fn resize_section(&mut self, ui: &mut Ui, p: Palette, o: Pos2) -> f32 {
        if self.prefs.format == "exr" {
            self.prefs.resize = ResizeMode::Original;
            return 0.;
        }
        let is_jpg = self.prefs.format == "jpg";

        text(ui, o + vec2(0., 15.), "输出尺寸", 12.5, p.secondary);
        let is_custom =
            matches!(self.prefs.resize, ResizeMode::LongEdge(v) if v != 2048 && v != 3840);
        let mut rx = LABEL_W;
        for (label, mode, pw) in [
            ("原图尺寸", ResizeMode::Original, 76.),
            ("2048 px", ResizeMode::LongEdge(2048), 72.),
            ("3840 px (4K)", ResizeMode::LongEdge(3840), 92.),
        ] {
            let pr = rect(o, rx, 0., pw, 30.);
            if p.option_pill(ui, pr, label, self.prefs.resize == mode, true)
                .clicked()
            {
                self.prefs.resize = mode;
            }
            rx += pw + 6.;
        }
        let custom_r = rect(o, rx, 0., 64., 30.);
        if p.option_pill(ui, custom_r, "自定义", is_custom, true)
            .clicked()
            && !is_custom
        {
            self.prefs.resize = ResizeMode::LongEdge(2560);
        }
        rx += 70.;
        if is_custom {
            if let ResizeMode::LongEdge(v) = &mut self.prefs.resize {
                let dv_rect = rect(o, rx, 2., (CONTENT_W - rx).max(76.), 26.);
                let mut dv_ui = ui.new_child(
                    egui::UiBuilder::new()
                        .id_salt("export-resize-custom-val")
                        .max_rect(dv_rect)
                        .layout(egui::Layout::left_to_right(egui::Align::Center)),
                );
                dv_ui.add(
                    egui::DragValue::new(v)
                        .range(256..=16384)
                        .speed(16.0)
                        .suffix(" px"),
                );
            }
        }

        text(ui, o + vec2(0., 53.), "色彩空间", 12.5, p.secondary);
        let cs_gap = 6.;
        let cs_w = (CTRL_W - cs_gap * 2.) / 3.;
        for (i, space) in pm_engine::ExportColorSpace::ALL.into_iter().enumerate() {
            let pr = rect(o, LABEL_W + i as f32 * (cs_w + cs_gap), 38., cs_w, 30.);
            if p.option_pill(ui, pr, space.label(), self.prefs.color_space == space, true)
                .clicked()
            {
                self.prefs.color_space = space;
            }
        }

        if is_jpg {
            text(ui, o + vec2(0., 89.), "体积上限", 12.5, p.secondary);
            let mut capped = self.prefs.max_file_size_kb.is_some();
            if p.checkbox(
                ui,
                rect(o, LABEL_W, 76., 184., 26.),
                ui.id().with("export-max-kb"),
                &mut capped,
                "限制 JPEG 文件大小",
                true,
            )
            .changed()
            {
                self.prefs.max_file_size_kb = capped.then_some(2048);
            }
            if let Some(kb) = &mut self.prefs.max_file_size_kb {
                let kb_rect = rect(o, LABEL_W + 190., 76., 110., 26.);
                let mut kb_ui = ui.new_child(
                    egui::UiBuilder::new()
                        .id_salt("export-max-kb-val")
                        .max_rect(kb_rect)
                        .layout(egui::Layout::left_to_right(egui::Align::Center)),
                );
                kb_ui.add(
                    egui::DragValue::new(kb)
                        .range(64..=51200)
                        .speed(32.0)
                        .suffix(" KB"),
                );
            }
            102.
        } else {
            68.
        }
    }

    fn metadata_and_watermark(&mut self, ui: &mut Ui, p: Palette, o: Pos2) -> f32 {
        if self.prefs.format == "exr" {
            text(ui, o + vec2(0., 10.), "元数据", 12.5, p.secondary);
            truncate(
                ui,
                rect(o, LABEL_W, 2., CTRL_W, 18.),
                tr("OpenEXR 仅写入线性 HDR 色彩元数据，不含相机 EXIF 或 GPS 位置。"),
                FontId::proportional(11.5),
                p.subtle,
            );
            return 22.;
        }

        text(ui, o + vec2(0., 13.), "元数据与隐私", 12.5, p.secondary);
        let prev_meta = self.prefs.include_metadata;
        let prev_gps = self.prefs.strip_gps;
        p.checkbox(
            ui,
            rect(o, LABEL_W, 0., 200., 26.),
            ui.id().with("export-include-metadata"),
            &mut self.prefs.include_metadata,
            "保留拍摄元数据 (EXIF)",
            true,
        )
        .on_hover_text(tr(
            "保留机身、镜头、光圈快门与 ISO 信息；始终自动剥离精修前的旧 IFD1 缩略图。",
        ));
        p.checkbox(
            ui,
            rect(o, LABEL_W + 208., 0., 208., 26.),
            ui.id().with("export-strip-gps"),
            &mut self.prefs.strip_gps,
            "移除 GPS 位置信息",
            self.prefs.include_metadata,
        )
        .on_hover_text(tr(
            "移除 EXIF 中的 GPS 经纬度与海拔标签，同时完整保留相机、镜头与曝光参数。",
        ));
        if self.prefs.include_metadata != prev_meta || self.prefs.strip_gps != prev_gps {
            if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                eprintln!(
                    "[export-ui] include_metadata={} strip_gps={}",
                    self.prefs.include_metadata, self.prefs.strip_gps
                );
            }
            crate::trace::ui_trigger(
                "export_option",
                "metadata_privacy",
                format!(
                    "include_metadata={} strip_gps={}",
                    self.prefs.include_metadata, self.prefs.strip_gps
                ),
            );
        }

        let hint = if !self.prefs.include_metadata {
            tr("已剥离全部 EXIF、GPS 与嵌入缩略图（仅保留色彩配置文件）。")
        } else if self.prefs.strip_gps {
            tr("隐私保护已开启：保留拍摄参数，彻底移除 GPS 与精修前旧缩略图。")
        } else {
            tr("保留相机 EXIF 并自动清除旧缩略图；公开发布建议勾选移除 GPS。")
        };
        let hint_color = if !self.prefs.include_metadata || self.prefs.strip_gps {
            p.success
        } else {
            p.subtle
        };
        truncate(
            ui,
            rect(o, LABEL_W, 28., CTRL_W, 16.),
            hint,
            FontId::proportional(11.),
            hint_color,
        );

        let border_y = 54.;
        text(ui, o + vec2(0., border_y + 15.), "画框边距", 12.5, p.secondary);
        let mut bx = LABEL_W;
        for (label, pct, pw) in [
            ("无画框", 0.0f32, 66.),
            ("2%", 2.0, 48.),
            ("4%", 4.0, 48.),
            ("6%", 6.0, 48.),
        ] {
            let pr = rect(o, bx, border_y, pw, 30.);
            if p.option_pill(
                ui,
                pr,
                label,
                (self.prefs.border_width_pct - pct).abs() < 0.1,
                true,
            )
            .clicked()
            {
                self.prefs.border_width_pct = pct;
            }
            bx += pw + 6.;
        }
        if self.prefs.border_width_pct > 0.01 {
            bx += 8.;
            let is_white = self.prefs.border_color_rgb[0] > 128;
            if p.option_pill(ui, rect(o, bx, border_y, 58., 30.), "白框", is_white, true)
                .clicked()
            {
                self.prefs.border_color_rgb = [255, 255, 255];
            }
            if p.option_pill(
                ui,
                rect(o, bx + 64., border_y, 58., 30.),
                "黑框",
                !is_white,
                true,
            )
            .clicked()
            {
                self.prefs.border_color_rgb = [20, 20, 22];
            }
        }

        let wm_y = border_y + 38.;
        text(ui, o + vec2(0., wm_y + 13.), "导出水印", 12.5, p.secondary);
        p.checkbox(
            ui,
            rect(o, LABEL_W, wm_y, CTRL_W, 26.),
            ui.id().with("export-watermark-toggle"),
            &mut self.prefs.watermark_enabled,
            "添加文字 / 图片水印",
            true,
        );

        if self.prefs.watermark_enabled {
            let pos_y = wm_y + 32.;
            text(ui, o + vec2(0., pos_y + 14.), "水印位置", 12., p.muted);
            let anchors = [
                ("右下", pm_sdk::WatermarkPosition::BottomRight),
                ("左下", pm_sdk::WatermarkPosition::BottomLeft),
                ("居中", pm_sdk::WatermarkPosition::Center),
                ("左上", pm_sdk::WatermarkPosition::TopLeft),
                ("右上", pm_sdk::WatermarkPosition::TopRight),
            ];
            let anchor_w = 58.;
            for (i, (lbl, pos)) in anchors.into_iter().enumerate() {
                let pr = rect(o, LABEL_W + i as f32 * (anchor_w + 6.), pos_y, anchor_w, 28.);
                if p.option_pill(ui, pr, lbl, self.prefs.watermark_position == pos, true)
                    .clicked()
                {
                    self.prefs.watermark_position = pos;
                }
            }

            let detail_y = pos_y + 36.;
            text(ui, o + vec2(0., detail_y + 14.), "水印内容", 12., p.muted);
            let has_logo = self.prefs.watermark_image_path.is_some();
            let clear_w = if has_logo { 54. } else { 0. };
            let logo_w = if has_logo { 86. } else { 86. };
            let op_w = 60.;
            let input_w = CTRL_W - op_w - 6. - logo_w - 6. - if has_logo { clear_w + 6. } else { 0. };
            p.input(
                ui,
                rect(o, LABEL_W, detail_y, input_w, 28.),
                ui.id().with("export-watermark-text"),
                &mut self.prefs.watermark_text,
                "输入版权或摄影师签名…",
                false,
            );
            let op_rect = rect(o, LABEL_W + input_w + 6., detail_y + 1., op_w, 26.);
            let mut op_ui = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("export-watermark-opacity")
                    .max_rect(op_rect)
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            let mut pct = (self.prefs.watermark_opacity * 100.0).round();
            if op_ui
                .add(
                    egui::DragValue::new(&mut pct)
                        .range(15.0..=100.0)
                        .speed(1.0)
                        .suffix("%"),
                )
                .changed()
            {
                self.prefs.watermark_opacity = (pct / 100.0).clamp(0.15, 1.0);
            }
            let logo_x = LABEL_W + input_w + 6. + op_w + 6.;
            let logo_lbl = if has_logo { "更换Logo" } else { "图片水印" };
            if button(
                ui,
                rect(o, logo_x, detail_y, logo_w, 28.),
                "image",
                logo_lbl,
                "",
                Look::Box,
            )
            .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Image", &["png", "webp", "PNG", "WEBP"])
                    .pick_file()
                {
                    self.prefs.watermark_image_path = Some(path.display().to_string());
                }
            }
            if has_logo {
                let clear_x = logo_x + logo_w + 6.;
                if button(
                    ui,
                    rect(o, clear_x, detail_y, clear_w, 28.),
                    "",
                    "清除",
                    "清除图片水印",
                    Look::Box,
                )
                .clicked()
                {
                    self.prefs.watermark_image_path = None;
                }
            }
            detail_y + 28.
        } else {
            wm_y + 26.
        }
    }

    fn status(&mut self, ui: &mut Ui, p: Palette, pos: Pos2) -> f32 {
        let has_failures = !self.busy() && !self.failed_items.is_empty();
        let error_list_h = if has_failures {
            (self.failed_items.len() as f32 * 22.).clamp(28., 78.) + 10.
        } else {
            0.
        };
        let height = if self.busy() {
            86.
        } else if has_failures {
            64. + error_list_h
        } else {
            62.
        };
        let r = rect(pos, 0., 0., CONTENT_W, height);
        let border = if has_failures { p.danger } else { p.line_subtle };
        ui.painter()
            .rect(r, style::R_MD, p.stage, (1., border), StrokeKind::Inside);

        if let Some(run) = &self.run {
            let overall = run.overall_progress();
            let headline = if run.cancel.is_cancelled() {
                if is_en() {
                    format!("Cancelling · {}", run.summary())
                } else {
                    format!("正在取消 · {}", run.summary())
                }
            } else if is_en() {
                format!(
                    "Progress {}/{} ({} failed)",
                    run.finished, run.total, run.failed
                )
            } else {
                format!(
                    "总进度 {}/{} 张（失败 {}）",
                    run.finished, run.total, run.failed
                )
            };
            let cancel_w = if is_en() { 76. } else { 63. };
            let label = rect(pos, 11., 9., CONTENT_W - cancel_w - 78., 18.);
            truncate(ui, label, &headline, FontId::proportional(12.), p.text);
            let percent = format!("{:.0}%", overall * 100.);
            ui.painter().text(
                pos + vec2(CONTENT_W - cancel_w - 19., 18.),
                Align2::RIGHT_CENTER,
                percent,
                FontId::monospace(12.),
                p.accent,
            );
            let cancelling = run.cancel.is_cancelled();
            let cancel = rect(pos, CONTENT_W - cancel_w - 11., 7., cancel_w, 22.);
            if p.button(
                ui,
                cancel,
                if cancelling { "取消中…" } else { "取消导出" },
                false,
                style::R_XS,
                !cancelling,
            )
            .clicked()
            {
                run.cancel.cancel();
                if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                    eprintln!(
                        "[export] cancel total={} finished={}",
                        run.total, run.finished
                    );
                }
            }
            let bar_w = CONTENT_W - 22.;
            ui.painter()
                .rect_filled(rect(pos, 11., 33., bar_w, 6.), 3, p.raised);
            ui.painter().rect_filled(
                rect(pos, 11., 33., bar_w * overall.max(0.03), 6.),
                3,
                p.accent,
            );
            let current = if !run.name.is_empty() {
                if is_en() {
                    format!(
                        "Current ({}/{}): {} · {} {:.0}%",
                        (run.finished + 1).min(run.total),
                        run.total,
                        run.name,
                        tr(run.stage),
                        run.progress * 100.
                    )
                } else {
                    format!(
                        "当前 ({}/{}): {} · {} {:.0}%",
                        (run.finished + 1).min(run.total),
                        run.total,
                        run.name,
                        run.stage,
                        run.progress * 100.
                    )
                }
            } else {
                tr("准备队列中…").into()
            };
            let cur_rect = rect(pos, 11., 45., CONTENT_W - 22., 16.);
            truncate(ui, cur_rect, &current, FontId::proportional(11.), p.secondary);
            ui.interact(cur_rect, ui.id().with("当前导出"), Sense::hover())
                .on_hover_text(current);
        } else {
            let (glyph, tint) = if has_failures {
                ("circle-alert", p.danger)
            } else if self.last_cancelled {
                ("circle-x", p.warning)
            } else {
                ("circle-check", p.success)
            };
            icon(ui, pos + vec2(20., 18.), glyph, 14., tint);
            let label = rect(pos, 32., 9., CONTENT_W - 44., 18.);
            truncate(ui, label, &self.message, FontId::proportional(12.), p.text);
            ui.interact(label, ui.id().with("导出结果"), Sense::hover())
                .on_hover_text(&self.message);
        }

        if has_failures {
            let list_rect = rect(pos, 11., 32., CONTENT_W - 22., error_list_h - 6.);
            ui.painter().rect_filled(list_rect, style::R_XS, p.base);
            let mut list_ui = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("export-failures")
                    .max_rect(list_rect.shrink(4.)),
            );
            egui::ScrollArea::vertical()
                .id_salt("export-failures-scroll")
                .auto_shrink([false, false])
                .show(&mut list_ui, |ui| {
                    for item in &self.failed_items {
                        let line = format!("{} — {}", item.name, item.error);
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&line).size(11.).color(p.danger),
                            )
                            .truncate(),
                        )
                        .on_hover_text(line);
                    }
                });
        }

        let footer_y = r.bottom() - 28.;
        let mut right_edge = r.right() - 10.;
        if !self.output_dirs.is_empty() {
            let w = if self.output_dirs.len() > 1 { 150. } else { 112. };
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_size(
                Pos2::new(right_edge - w, footer_y - 2.),
                vec2(w, 24.),
            )));
            self.output_button(&mut child);
            right_edge -= w + 6.;
        }
        if has_failures {
            let retry_w = if is_en() { 86. } else { 78. };
            let retry_rect = Rect::from_min_size(
                Pos2::new(right_edge - retry_w, footer_y - 1.),
                vec2(retry_w, 22.),
            );
            if p.button(ui, retry_rect, "重试失败", true, style::R_XS, true)
                .clicked()
            {
                if let Err(e) = self.retry_failed(ui.ctx()) {
                    self.message = if is_en() {
                        format!("Retry failed · {e:#}")
                    } else {
                        format!("重试失败 · {e:#}")
                    };
                }
            }
            right_edge -= retry_w + 6.;
            let copy_w = if is_en() { 84. } else { 68. };
            let copy_rect = Rect::from_min_size(
                Pos2::new(right_edge - copy_w, footer_y - 1.),
                vec2(copy_w, 22.),
            );
            let copy_label = if self.copied_errors_at.is_some() {
                "已复制 ✓"
            } else {
                "复制错误"
            };
            if p.button(ui, copy_rect, copy_label, false, style::R_XS, true)
                .clicked()
            {
                let text = self
                    .failed_items
                    .iter()
                    .map(|f| format!("{}\t{}", f.path.display(), f.error))
                    .collect::<Vec<_>>()
                    .join("\n");
                ui.ctx().copy_text(text);
                self.copied_errors_at = Some(Instant::now());
            }
        }
        height
    }

    fn footer(
        &self,
        ui: &Ui,
        p: Palette,
        r: Rect,
        photo: &Path,
        count: usize,
        ready: bool,
    ) -> (bool, bool) {
        let corners = egui::CornerRadius {
            nw: 0,
            ne: 0,
            sw: style::R_LG,
            se: style::R_LG,
        };
        ui.painter().rect_filled(r, corners, p.inset);
        ui.painter()
            .hline(r.x_range(), r.top() + 0.5, (1., p.line_subtle));
        let summary = if is_en() {
            format!("{count} photo(s)")
        } else {
            format!("共 {count} 张")
        };
        let summary_rect = text(
            ui,
            r.left_center() + vec2(16., 0.),
            &summary,
            12.,
            p.secondary,
        );
        ui.interact(summary_rect, ui.id().with("位置提示"), Sense::hover())
            .on_hover_text(if is_en() {
                format!("Output folder: {}", self.prefs.directory(photo).display())
            } else {
                format!("输出路径：{}", self.prefs.directory(photo).display())
            });
        let (back, submit) = if self.busy() {
            ("关闭", "加入队列")
        } else {
            ("取消", "开始导出")
        };
        let width = if is_en() { 104. } else { 92. };
        let action = rect(r.right_top(), -16. - width, 13., width, 30.);
        let w = if is_en() { 70. } else { 64. };
        let cancel = rect(action.min, -8. - w, 0., w, 30.);
        let close = p.button(ui, cancel, back, false, style::R_SM, true).clicked();
        let submit_resp = p
            .button(ui, action, submit, true, style::R_SM, ready)
            .on_hover_text(if is_en() {
                format!("Export {count} photo(s)  Enter")
            } else {
                format!("导出 {count} 张照片  Enter")
            });
        (close, submit_resp.clicked())
    }
}

pub(super) fn open_folder(path: &Path) -> std::io::Result<()> {
    let tool = if cfg!(target_os = "windows") {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let mut child = std::process::Command::new(tool)
        .arg(path.canonicalize()?)
        .spawn()?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}
