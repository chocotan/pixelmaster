use super::{
    options::{default_directory, ResizeMode, Scope, FORMATS},
    BatchView, Export,
};
use crate::{
    i18n::{is_en, tr},
    library::widgets::*,
};
use egui::{self, vec2, Align2, FontId, Key, Pos2, Rect, Sense, StrokeKind, Ui};
use pm_engine::project::Project;
use std::{path::Path, time::Instant};

const DIALOG_W: f32 = 504.;
const CONTENT_W: f32 = DIALOG_W - 32.;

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
        let mut pos = o + vec2(16., 60.);
        self.destination(ui, p, pos, photo);
        pos.y += if self.prefs.custom { 76. } else { 94. };
        let count = self.ranges(ui, p, pos, batch);
        pos.y += 124.;
        self.format(ui, p, pos);
        pos.y += 58.;
        self.naming(ui, p, pos, photo);
        pos.y += 60.;
        pos.y += self.metadata_privacy(ui, p, pos);
        pos.y += self.resize_section(ui, p, pos);

        let mut hdr_ok = true;
        if self.prefs.format == "exr" {
            let blocker = batch
                .indices(self.scope, self.include_hidden)
                .find_map(|i| super::hdr_export_blocker(&project.photos[i]));
            hdr_ok = blocker.is_none();
            let hint = blocker
                .unwrap_or_else(|| tr("按所选照片当前的 HDR 设置导出；不会修改调色参数。"));
            let color = if hdr_ok { p.text } else { p.warning };
            pos.y += 8.;
            let galley = ui
                .painter()
                .layout(hint.into(), FontId::proportional(12.), color, CONTENT_W);
            let height = galley.size().y;
            ui.painter().galley(pos, galley, color);
            pos.y += height;
        }
        if self.busy() || !self.message.is_empty() || !self.failed_items.is_empty() {
            pos.y += 10.;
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
            let line = rect(pos, 0., 6., CONTENT_W, 18.);
            truncate(ui, line, msg, FontId::proportional(11.), color);
            ui.interact(line, ui.id().with("导出提示"), Sense::hover())
                .on_hover_text(msg);
            pos.y += 24.;
        }
        let ready = enabled
            && count > 0
            && hdr_ok
            && self.submitted.is_none()
            && self.prefs.valid_directory()
            && self.prefs.valid_suffix()
            && !self.run.as_ref().is_some_and(|r| r.cancel.is_cancelled());
        let footer = rect(pos, -16., 14., DIALOG_W, 56.);
        ui.set_min_size(vec2(DIALOG_W, footer.bottom() - o.y));
        let (dismiss, mut submit) = self.footer(ui, p, footer, photo, count, ready);
        // Let Enter trigger export immediately (Ctrl+E -> Enter) when not typing in an input or popup.
        let editing_text = ui
            .ctx()
            .memory(|m| m.focused())
            .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some());
        if ready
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
        let title = text(ui, o + vec2(16., 22.), "导出", 16., p.text);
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
            ui.painter().rect_filled(r, 6, p.selected);
            ui.painter()
                .galley(r.center() - badge.size() / 2., badge, p.accent);
        }
        ui.painter()
            .hline(o.x..=o.x + DIALOG_W, o.y + 44.5, (1., p.line));
        p.icon_button(
            ui,
            rect(o, DIALOG_W - 38., 9., 26., 26.),
            "x",
            "关闭  Esc",
        )
        .clicked()
    }

    fn destination(&mut self, ui: &mut Ui, p: Palette, o: Pos2, photo: &Path) {
        text(ui, o + vec2(0., 12.), "保存位置", 12., p.secondary);
        let switch_w = if is_en() { 196. } else { 168. };
        let switch = rect(o, CONTENT_W - switch_w, 0., switch_w, 24.);
        ui.painter()
            .rect(switch, 6, p.base, (1., p.line), StrokeKind::Inside);
        let (sub_w, cus_w) = if is_en() { (86., 102.) } else { (88., 72.) };
        for (custom, label, r) in [
            (false, "原图子目录", rect(switch.min, 3., 3., sub_w, 18.)),
            (true, "指定目录", rect(switch.min, 5. + sub_w, 3., cus_w, 18.)),
        ] {
            let response = target(ui, r, label, true);
            if response.clicked() {
                self.prefs.custom = custom;
            }
            let active = self.prefs.custom == custom;
            if active {
                ui.painter().rect_filled(r, 4, p.panel);
            }
            ui.painter().text(
                r.center(),
                Align2::CENTER_CENTER,
                tr(label),
                FontId::proportional(11.),
                if active {
                    p.accent
                } else if response.hovered() {
                    p.text
                } else {
                    p.subtle
                },
            );
        }
        let parent = photo.parent().unwrap_or(Path::new("."));
        let default_dir = default_directory(photo);
        let default = default_dir.display().to_string();
        if self.prefs.custom {
            let trimmed = self.prefs.dir.trim();
            let custom_exists = if trimmed.is_empty() {
                false
            } else if let Some((cached_dir, checked_at, cached)) = &self.dir_exists_cache {
                if cached_dir == trimmed && checked_at.elapsed() < std::time::Duration::from_millis(500) {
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
            let browse_w = if is_en() { 78. } else { 64. };
            let input_w = CONTENT_W - (browse_w + 6.) - open_w;
            p.input(
                ui,
                rect(o, 0., 32., input_w, 30.),
                ui.id().with("指定目录输入"),
                &mut self.prefs.dir,
                &default,
                true,
            );
            let r = rect(o, input_w + 6., 32., browse_w, 30.);
            let browse = target(ui, r, "浏览", true);
            ui.painter().rect(
                r,
                4,
                if browse.hovered() { p.hover } else { p.raised },
                (1., p.strong),
                StrokeKind::Inside,
            );
            icon(ui, r.left_center() + vec2(16., 0.), "folder", 14., p.gold);
            text(ui, r.left_center() + vec2(27., 0.), "浏览", 12., p.text);
            if browse.clicked() {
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
                let open_rect = rect(o, CONTENT_W - 28., 34., 26., 26.);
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
        } else {
            let r = rect(o, 0., 32., CONTENT_W, 49.);
            ui.painter()
                .rect(r, 4, p.base, (1., p.line), StrokeKind::Inside);
            let path = rect(r.min, 11., 8., CONTENT_W - 56., 16.);
            truncate(ui, path, &default, FontId::monospace(11.), p.text);
            ui.interact(path, ui.id().with("默认目录"), Sense::hover())
                .on_hover_text(default);
            let before = text(
                ui,
                r.min + vec2(11., 32.),
                "自动保存在每张照片所在文件夹的 ",
                10.,
                p.subtle,
            );
            let sub = ui.painter().text(
                before.right_center(),
                Align2::LEFT_CENTER,
                "pixelmaster_export",
                FontId::monospace(10.),
                p.subtle,
            );
            text(ui, sub.right_center(), " 子目录中", 10., p.subtle);
            let export_exists = default_dir.is_dir();
            let (target_dir, tip) = if export_exists {
                (default_dir.as_path(), "打开导出子目录 pixelmaster_export")
            } else {
                (parent, "导出子目录尚未创建，点击打开原图所在目录")
            };
            if p.icon_button(
                ui,
                rect(r.min, CONTENT_W - 37., 11.5, 26., 26.),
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
        }
    }

    fn ranges(&mut self, ui: &mut Ui, p: Palette, o: Pos2, batch: &BatchView<'_>) -> usize {
        text(ui, o + vec2(0., 8.), "导出范围", 12., p.secondary);
        let summary = batch.selection_label();
        let stats = rect(o, 70., -1., CONTENT_W - 70., 18.);
        truncate(ui, stats, &summary, FontId::proportional(12.), p.secondary);
        ui.interact(stats, ui.id().with("已选统计"), Sense::hover())
            .on_hover_text(summary);
        let gap = 6.;
        let cell_w = (CONTENT_W - gap * 3.) / 4.;
        for (i, scope) in Scope::SCOPES.into_iter().enumerate() {
            let (count, hidden) = batch.counts(scope);
            let enabled = count > 0;
            let title = scope.label();
            let r = rect(
                o,
                (i % 4) as f32 * (cell_w + gap),
                22. + (i / 4) as f32 * 34.,
                cell_w,
                30.,
            );
            let label = format!("{title} ({count})");
            let response = target(ui, r, &label, enabled).on_hover_text(if enabled {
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
            let (bg, border, fg) = if self.scope == scope {
                (p.selected, p.accent, p.accent)
            } else {
                (
                    if response.hovered() && enabled {
                        p.raised
                    } else {
                        p.inset
                    },
                    p.line,
                    p.secondary,
                )
            };
            let mut painter = ui.painter().clone();
            if !enabled {
                painter.set_opacity(0.35);
            }
            painter.rect(r, 4, bg, (1., border), StrokeKind::Inside);
            painter.text(
                r.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(12.),
                fg,
            );
        }
        let (total, hidden) = batch.counts(self.scope);
        if hidden > 0 {
            // The dialog sizes itself from the footer. Keep this row off its layout cursor.
            let mut row = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt("export-hidden")
                    .max_rect(rect(o, 0., 91., 210., 24.))
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            row.checkbox(
                &mut self.include_hidden,
                if is_en() {
                    format!("Include {hidden} hidden")
                } else {
                    format!("包含 {hidden} 张隐藏照片")
                },
            );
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
            o + vec2(CONTENT_W, 103.),
            Align2::RIGHT_CENTER,
            summary_text,
            FontId::proportional(12.),
            p.text,
        );
        count
    }

    fn format(&mut self, ui: &mut Ui, p: Palette, o: Pos2) {
        let half = (CONTENT_W - 12.) * 0.5;
        text(ui, o + vec2(0., 8.), "文件格式", 12., p.secondary);
        let r = rect(o, 0., 20., half, 30.);
        let select = target(ui, r, "文件格式", true);
        ui.painter()
            .rect(r, 4, p.base, (1., p.line), StrokeKind::Inside);
        let label = FORMATS
            .iter()
            .find(|(key, _)| *key == self.prefs.format)
            .unwrap()
            .1;
        text(ui, r.left_center() + vec2(12., 0.), label, 12., p.text);
        icon(
            ui,
            r.right_center() - vec2(10., 0.),
            "chevron-down",
            14.,
            p.text,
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
                    let (r, _) = ui.allocate_exact_size(vec2(half - 2., 26.), Sense::hover());
                    let option = target(ui, r, label, true);
                    if option.hovered() || key == self.prefs.format {
                        ui.painter().rect_filled(r, 2, p.hover);
                    }
                    text(ui, r.left_center() + vec2(12., 0.), label, 12., p.text);
                    if option.clicked() {
                        self.prefs.format = key.into();
                    }
                }
            },
        );
        if self.prefs.format == "exr" {
            text(ui, o + vec2(half + 12., 8.), "HDR 导出要求", 12., p.secondary);
            let hint_rect = rect(o, half + 12., 20., half, 30.);
            ui.painter()
                .rect(hint_rect, 4, p.inset, (1., p.line), StrokeKind::Inside);
            truncate(
                ui,
                rect(hint_rect.min, 8., 7., half - 16., 16.),
                tr("需开启「影调 → HDR 高动态范围」"),
                FontId::proportional(11.),
                p.gold,
            );
            ui.interact(hint_rect, ui.id().with("exr-hdr-hint"), Sense::hover())
                .on_hover_text(tr(
                    "OpenEXR 32-bit 浮点导出需要目标照片在「调整 → 影调 → HDR 高动态范围」中启用 HDR；未启用的照片导出时会报错。",
                ));
        } else {
            let quality = &mut self.prefs.quality;
            text(
                ui,
                o + vec2(half + 12., 8.),
                &if is_en() {
                    format!("JPEG Quality ({quality}%)")
                } else {
                    format!("JPEG 品质 ({quality}%)")
                },
                12.,
                if self.prefs.format == "jpg" {
                    p.secondary
                } else {
                    p.muted
                },
            );
            slider(
                ui,
                p,
                rect(o, half + 12., 22., half, 24.),
                quality,
                self.prefs.format == "jpg",
            );
        }
    }

    fn naming(&mut self, ui: &mut Ui, p: Palette, o: Pos2, photo: &Path) {
        let half = (CONTENT_W - 12.) * 0.5;
        text(ui, o + vec2(0., 8.), "文件名后缀", 12., p.secondary);
        let preview = self.prefs.filename_preview(photo);
        let preview_rect = rect(o, if is_en() { 92. } else { 70. }, 0., half - if is_en() { 92. } else { 70. }, 16.);
        truncate(
            ui,
            preview_rect,
            &preview,
            FontId::monospace(10.),
            p.subtle,
        );
        ui.interact(preview_rect, ui.id().with("命名预览"), Sense::hover())
            .on_hover_text(if is_en() {
                format!("Sample output filename: {preview}")
            } else {
                format!("示例输出文件名：{preview}")
            });
        p.input(
            ui,
            rect(o, 0., 22., half, 28.),
            ui.id().with("文件名后缀输入"),
            &mut self.prefs.suffix,
            "可选，如 _精修 或 _web",
            false,
        );

        let right_x = half + 12.;
        text(ui, o + vec2(right_x, 8.), "重名处理", 12., p.secondary);
        let switch = rect(o, right_x, 22., half, 28.);
        ui.painter()
            .rect(switch, 6, p.base, (1., p.line), StrokeKind::Inside);
        let seg_w = (half - 6.) * 0.5;
        for (overwrite, label, tip, idx) in [
            (
                false,
                "自动递增防覆盖",
                "遇到同名文件时自动追加 _1、_2 编号，原子发布绝不覆盖已有成片或原图",
                0,
            ),
            (
                true,
                "覆盖同名成片",
                "直接替换输出目录中的同名导出文件（绝不覆盖原图）",
                1,
            ),
        ] {
            let r = rect(switch.min, 3. + idx as f32 * seg_w, 3., seg_w, 22.);
            let resp = target(ui, r, label, true).on_hover_text(tr(tip));
            if resp.clicked() {
                self.prefs.overwrite = overwrite;
                if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
                    eprintln!("[export-ui] overwrite={}", self.prefs.overwrite);
                }
            }
            let active = self.prefs.overwrite == overwrite;
            if active {
                ui.painter().rect_filled(r, 4, p.panel);
            }
            ui.painter().text(
                r.center(),
                Align2::CENTER_CENTER,
                tr(label),
                FontId::proportional(11.),
                if active {
                    p.accent
                } else if resp.hovered() {
                    p.text
                } else {
                    p.subtle
                },
            );
        }
    }

    fn metadata_privacy(&mut self, ui: &mut Ui, p: Palette, o: Pos2) -> f32 {
        let is_exr = self.prefs.format == "exr";
        let card_h = if is_exr { 44. } else { 78. };
        let r = rect(o, 0., 2., CONTENT_W, card_h);
        ui.painter()
            .rect(r, 6, p.base, (1., p.line), StrokeKind::Inside);

        if is_exr {
            text(
                ui,
                r.min + vec2(10., 14.),
                "元数据与隐私",
                12.,
                p.secondary,
            );
            truncate(
                ui,
                rect(r.min, 10., 24., CONTENT_W - 20., 16.),
                tr("OpenEXR 仅写入线性 HDR 色彩元数据，不含相机 EXIF 或 GPS 位置。"),
                FontId::proportional(10.5),
                p.subtle,
            );
            return card_h + 6.;
        }

        text(
            ui,
            r.min + vec2(10., 13.),
            "元数据与隐私",
            11.5,
            p.secondary,
        );
        let badge = if !self.prefs.include_metadata {
            tr("已剥离全部 EXIF")
        } else if self.prefs.strip_gps {
            tr("已保护隐私 · 移除 GPS 与旧缩略图")
        } else {
            tr("保留相机 EXIF · 自动移除旧缩略图")
        };
        let badge_color = if !self.prefs.include_metadata || self.prefs.strip_gps {
            p.success
        } else {
            p.subtle
        };
        ui.painter().text(
            r.right_top() + vec2(-10., 13.),
            Align2::RIGHT_CENTER,
            badge,
            FontId::proportional(10.5),
            badge_color,
        );

        let row_rect = rect(r.min, 10., 25., CONTENT_W - 20., 24.);
        let mut row_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("export-metadata-privacy")
                .max_rect(row_rect)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        row_ui.spacing_mut().item_spacing.x = 14.;
        let prev_meta = self.prefs.include_metadata;
        let prev_gps = self.prefs.strip_gps;
        row_ui
            .checkbox(
                &mut self.prefs.include_metadata,
                egui::RichText::new(tr("保留拍摄元数据 (EXIF)")).size(12.),
            )
            .on_hover_text(tr(
                "保留机身、镜头、光圈快门与 ISO 信息；始终自动剥离精修前的旧 IFD1 缩略图。",
            ));
        row_ui
            .add_enabled(
                self.prefs.include_metadata,
                egui::Checkbox::new(
                    &mut self.prefs.strip_gps,
                    egui::RichText::new(tr("移除 GPS 位置信息")).size(12.),
                ),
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
            tr("导出成片将不含任何 EXIF、GPS 或嵌入缩略图（仅保留 sRGB 色彩配置文件）。")
        } else if self.prefs.strip_gps {
            tr("隐私保护已开启：保留拍摄参数，彻底移除 GPS 位置与精修前旧缩略图。")
        } else {
            tr("提示：若公开发布照片，建议勾选「移除 GPS 位置信息」；旧缩略图已自动清除。")
        };
        truncate(
            ui,
            rect(r.min, 10., 54., CONTENT_W - 20., 16.),
            hint,
            FontId::proportional(10.5),
            p.subtle,
        );
        card_h + 6.
    }

    fn resize_section(&mut self, ui: &mut Ui, p: Palette, o: Pos2) -> f32 {
        if self.prefs.format == "exr" {
            self.prefs.resize = ResizeMode::Original;
            return 0.;
        }
        let r = rect(o, 0., 2., CONTENT_W, 40.);
        ui.painter()
            .rect(r, 6, p.base, (1., p.line), StrokeKind::Inside);
        text(ui, r.min + vec2(10., 20.), "输出尺寸", 12., p.secondary);
        let row_rect = rect(r.min, 84., 8., CONTENT_W - 94., 24.);
        let mut row_ui = ui.new_child(
            egui::UiBuilder::new()
                .id_salt("export-resize-mode")
                .max_rect(row_rect)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        row_ui.spacing_mut().item_spacing.x = 6.;
        for (label, mode) in [
            (tr("原图尺寸"), ResizeMode::Original),
            ("2048 px", ResizeMode::LongEdge(2048)),
            ("3840 px (4K)", ResizeMode::LongEdge(3840)),
        ] {
            if row_ui.selectable_label(self.prefs.resize == mode, label).clicked() {
                self.prefs.resize = mode;
            }
        }
        let is_custom =
            matches!(self.prefs.resize, ResizeMode::LongEdge(v) if v != 2048 && v != 3840);
        let custom_label = if let ResizeMode::LongEdge(v) = self.prefs.resize {
            if is_custom {
                format!("{v} px")
            } else {
                tr("自定义").into()
            }
        } else {
            tr("自定义").into()
        };
        if row_ui.selectable_label(is_custom, custom_label).clicked() && !is_custom {
            self.prefs.resize = ResizeMode::LongEdge(2560);
        }
        if let ResizeMode::LongEdge(v) = &mut self.prefs.resize {
            row_ui.add(
                egui::DragValue::new(v)
                    .range(256..=16384)
                    .speed(16.0)
                    .suffix(" px"),
            );
        }
        46.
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
        let border = if has_failures { p.danger } else { p.line };
        ui.painter()
            .rect(r, 8, p.stage, (1., border), StrokeKind::Inside);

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
                4,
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
            ui.painter()
                .rect_filled(list_rect, 4, p.base);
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
            if p.button(ui, retry_rect, "重试失败", true, 4, true).clicked() {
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
            if p.button(ui, copy_rect, copy_label, false, 4, true).clicked() {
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
            sw: 11,
            se: 11,
        };
        ui.painter().rect_filled(r, corners, p.inset);
        ui.painter().hline(r.x_range(), r.top() + 0.5, (1., p.line));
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
        let action = rect(r.right_top(), -16. - width, 14., width, 28.);
        let w = if is_en() { 70. } else { 64. };
        let cancel = rect(action.min, -8. - w, -1., w, 30.);
        let close = p.button(ui, cancel, back, false, 4, true).clicked();
        ui.painter()
            .rect_stroke(cancel, 4, (1., p.strong), StrokeKind::Inside);
        let submit_resp = p
            .button(ui, action, submit, true, 4, ready)
            .on_hover_text(if is_en() {
                format!("Export {count} photo(s)  Enter")
            } else {
                format!("导出 {count} 张照片  Enter")
            });
        (close, submit_resp.clicked())
    }
}

fn slider(ui: &Ui, p: Palette, r: Rect, quality: &mut u32, enabled: bool) {
    let id = ui.id().with("JPEG 品质");
    let slider = ui.interact(
        r,
        id,
        if enabled {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        },
    );
    let start = r.left() + 8.;
    let span = r.width() - 16.;
    if enabled {
        if slider.double_clicked() {
            *quality = 95;
        } else if let Some(pos) = slider.interact_pointer_pos() {
            *quality = 50 + (((pos.x - start) / span).clamp(0., 1.) * 50.).round() as u32;
            slider.request_focus();
        }
        if slider.has_focus() {
            ui.input_mut(|i| {
                if i.consume_key(egui::Modifiers::NONE, Key::ArrowLeft) {
                    *quality = (*quality - 1).max(50);
                }
                if i.consume_key(egui::Modifiers::NONE, Key::ArrowRight) {
                    *quality = (*quality + 1).min(100);
                }
            });
        }
    }
    slider.widget_info(|| egui::WidgetInfo::slider(enabled, *quality as f64, tr("JPEG 品质")));
    let y = r.center().y.floor();
    let track = Rect::from_center_size(egui::pos2(r.center().x, y), vec2(span, 1.8));
    let end = start + (*quality - 50) as f32 / 50. * span;
    let rail = if p.light {
        egui::Color32::from_rgb(0xDC, 0xDD, 0xE2)
    } else {
        egui::Color32::from_rgb(0x32, 0x32, 0x37)
    };
    let ink = if !enabled {
        p.muted
    } else if p.light {
        egui::Color32::from_rgb(0x18, 0x18, 0x1B)
    } else {
        egui::Color32::from_rgb(0xF2, 0xF2, 0xF4)
    };
    let active = enabled && (slider.hovered() || slider.dragged() || slider.has_focus());
    ui.painter().rect_filled(track, 1., rail);
    ui.painter().rect_filled(track.with_max_x(end), 1., ink);
    let thumb = egui::pos2(end, y);
    if slider.has_focus() && enabled {
        ui.painter().circle_stroke(thumb, 8.0, (1.5, p.accent));
    } else if active {
        let halo = if p.light {
            egui::Color32::from_rgba_premultiplied(24, 24, 27, 18)
        } else {
            egui::Color32::from_rgba_premultiplied(36, 36, 40, 38)
        };
        ui.painter().circle_filled(thumb, 7.5, halo);
    }
    let radius = if active { 5.0 } else { 4.5 };
    ui.painter().circle(thumb, radius, p.panel, (1.5, ink));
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
