use super::{
    options::{default_directory, ResizeMode, Scope, FORMATS},
    BatchView, Export,
};
use crate::{
    i18n::{is_en, tr, tr_fmt, tr_photos},
    library::widgets::*,
    style,
    widgets::{Btn, Look},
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

        let was_editing_text = crate::widgets::editing_text(ui.ctx());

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
                    if let Some(blocker) = batch
                        .indices(self.scope, self.include_hidden)
                        .find_map(|i| super::hdr_export_blocker(&project.photos[i]))
                    {
                        hdr_ok = false;
                        pos.y += 10.;
                        let galley = ui.painter().layout(
                            blocker.into(),
                            FontId::proportional(12.),
                            p.warning,
                            CONTENT_W,
                        );
                        let height = galley.size().y;
                        ui.painter().galley(pos, galley, p.warning);
                        pos.y += height;
                    }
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
                    truncated_label(ui, ui.id().with("导出提示"), line, msg, FontId::proportional(11.5), color);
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
        let editing_text = crate::widgets::editing_text(ui.ctx());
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
                    self.message = format!("{} · {e:#}", tr("无法开始导出"));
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
                tr_fmt("导出中 · 剩余 {remaining} 张", &[("remaining", &remaining)]),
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
            "关闭",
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
            if Btn::new("浏览")
                .leading("folder")
                .show(ui, browse_r, Look::Box)
                .clicked()
            {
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
                        self.message = format!("{} · {e}", tr("无法打开目录"));
                    }
                }
            }
            68.
        } else {
            text(ui, o + vec2(0., 53.), "默认路径", 12., p.muted);
            let path_rect = rect(o, LABEL_W, 44., CTRL_W - 34., 18.);
            truncated_label(ui, ui.id().with("默认目录"), path_rect, &default, FontId::monospace(11.5), p.text);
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
                    self.message = format!("{} · {e}", tr("无法打开目录"));
                }
            }
            66.
        }
    }

    fn ranges(&mut self, ui: &mut Ui, p: Palette, o: Pos2, batch: &BatchView<'_>) -> (f32, usize) {
        text(ui, o + vec2(0., 9.), "导出范围", 12.5, p.secondary);
        let summary = batch.selection_label();
        let stats = rect(o, LABEL_W, 0., CTRL_W - 124., 18.);
        truncated_label(ui, ui.id().with("已选统计"), stats, &summary, FontId::proportional(12.), p.secondary);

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
            let response = p.option_pill(ui, r, &label, self.scope == scope, enabled);
            if !enabled {
                response.on_hover_text(batch.empty_reason(scope));
                continue;
            }
            let response = if hidden > 0 {
                response.on_hover_text(tr_fmt(
                    "可见 {visible} 张 · 隐藏 {hidden} 张",
                    &[("visible", &(count - hidden)), ("hidden", &hidden)],
                ))
            } else {
                response
            };
            if response.clicked() && self.scope != scope {
                self.scope = scope;
                self.include_hidden = false;
            }
        }
        let (total, hidden) = batch.counts(self.scope);
        let mut h = 92.;
        if hidden > 0 {
            let chk_label = tr_fmt("包含 {hidden} 张隐藏照片", &[("hidden", &hidden)]);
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
            tr_fmt(
                "可见 {visible} 张 · 最终导出 {count} 张",
                &[("visible", &visible), ("count", &count)],
            )
        } else {
            tr_fmt("最终导出 {count} 张", &[("count", &count)])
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
            38.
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
        let readout = format!("{}{preview}", tr("输出示例："));
        let preview_rect = rect(o, LABEL_W, next_y + 32., CTRL_W, 16.);
        truncated_label(
            ui,
            ui.id().with("命名预览"),
            preview_rect,
            &readout,
            FontId::monospace(11.),
            p.subtle,
        );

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
            truncated_label(
                ui,
                ui.id().with("导出色彩信息"),
                rect(o, LABEL_W, 2., CTRL_W, 18.),
                tr("仅保留 HDR 色彩信息，不含 EXIF 或 GPS。"),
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
        );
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

        let border_y = if self.prefs.include_metadata && !self.prefs.strip_gps {
            truncated_label(
                ui,
                ui.id().with("导出位置风险"),
                rect(o, LABEL_W, 28., CTRL_W, 16.),
                tr("原图中的 GPS 位置可能随照片导出。"),
                FontId::proportional(11.),
                p.warning,
            );
            54.
        } else {
            36.
        };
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
            if Btn::new(logo_lbl)
                .leading("image")
                .show(ui, rect(o, logo_x, detail_y, logo_w, 28.), Look::Box)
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
                if Btn::new("清除")
                    .show(ui, rect(o, clear_x, detail_y, clear_w, 28.), Look::Box)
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
                format!("{} · {}", tr("正在取消"), run.summary())
            } else {
                tr_fmt(
                    "总进度 {finished}/{total} 张（失败 {failed}）",
                    &[("finished", &run.finished), ("total", &run.total), ("failed", &run.failed)],
                )
            };
            let cancel_w = if is_en() { 76. } else { 63. };
            let label = rect(pos, 11., 9., CONTENT_W - cancel_w - 78., 18.);
            truncated_label(ui, ui.id().with("总进度"), label, &headline, FontId::proportional(12.), p.text);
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
                tr_fmt(
                    "当前 ({index}/{total}): {name} · {stage} {progress}%",
                    &[
                        ("index", &(run.finished + 1).min(run.total)),
                        ("total", &run.total),
                        ("name", &run.name),
                        ("stage", &tr(run.stage)),
                        ("progress", &format_args!("{:.0}", run.progress * 100.)),
                    ],
                )
            } else {
                tr("准备队列中…").into()
            };
            let cur_rect = rect(pos, 11., 45., CONTENT_W - 22., 16.);
            truncated_label(ui, ui.id().with("当前导出"), cur_rect, &current, FontId::proportional(11.), p.secondary);
        } else {
            let (glyph, tint) = if has_failures || self.last_end == super::ExportEnd::Interrupted {
                ("circle-alert", p.danger)
            } else if self.last_end == super::ExportEnd::Cancelled {
                ("circle-x", p.warning)
            } else {
                ("circle-check", p.success)
            };
            icon(ui, pos + vec2(20., 18.), glyph, 14., tint);
            let label = rect(pos, 32., 9., CONTENT_W - 44., 18.);
            truncated_label(ui, ui.id().with("导出结果"), label, &self.message, FontId::proportional(12.), p.text);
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
                                egui::RichText::new(line).size(11.).color(p.danger),
                            )
                            .truncate(),
                        );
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
                    self.message = format!("{} · {e:#}", tr("重试失败"));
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
        let summary = tr_photos(count);
        let summary_rect = text(
            ui,
            r.left_center() + vec2(16., 0.),
            &summary,
            12.,
            p.secondary,
        );
        ui.interact(summary_rect, ui.id().with("位置提示"), Sense::hover())
            .on_hover_text(format!("{}{}", tr("输出路径："), self.prefs.directory(photo).display()));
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
        let submit_resp = p.button(ui, action, submit, true, style::R_SM, ready);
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
