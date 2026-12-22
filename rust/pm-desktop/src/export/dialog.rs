use super::{
    options::{default_directory, Scope, FORMATS},
    BatchView, Export,
};
use crate::library::widgets::*;
use egui::{self, vec2, Align2, FontId, Key, Pos2, Rect, Sense, StrokeKind, Ui};
use pm_engine::project::Project;
use std::path::Path;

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
        let mut pos = o + vec2(16., 61.);
        self.destination(ui, p, pos, photo);
        pos.y += if self.prefs.custom { 76. } else { 95. };
        let count = self.ranges(ui, p, pos, batch);
        pos.y += 124.;
        self.format(ui, p, pos);
        pos.y += 52.;

        let mut hdr_ok = true;
        if self.prefs.format == "exr" {
            hdr_ok = batch.indices(self.scope, self.include_hidden).all(|i| {
                let photo = &project.photos[i];
                photo.params.hdr_enabled && (0.0..=5.0).contains(&photo.params.hdr_max_ev)
            });
            let hint = if hdr_ok {
                "按所选照片当前的 HDR 设置导出；不会修改调色参数。"
            } else {
                "EXR 需要启用 HDR，最大曝光范围须为 0–5 EV。请在调色面板开启 HDR，或选择 JPEG / PNG / TIFF。"
            };
            pos.y += 14.;
            let galley = ui
                .painter()
                .layout(hint.into(), FontId::proportional(12.), p.text, 446.);
            let height = galley.size().y;
            ui.painter().galley(pos, galley, p.text);
            pos.y += height;
        }
        if self.busy() || !self.message.is_empty() {
            pos.y += 14.;
            pos.y += self.status(ui, p, pos);
        }
        let warning = if count == 0 {
            Some(batch.empty_reason(self.scope))
        } else if !self.prefs.valid_directory() {
            Some("请指定有效目录，路径不能为空或含控制字符")
        } else if !enabled && !self.busy() {
            Some("照片未就绪或编辑尚未完成，暂时无法提交导出")
        } else {
            self.prefs_error.as_deref()
        };
        if let Some(warning) = warning {
            let line = rect(pos, 0., 8., 446., 18.);
            truncate(ui, line, warning, FontId::proportional(11.), p.warning);
            ui.interact(line, ui.id().with("导出提示"), Sense::hover())
                .on_hover_text(warning);
            pos.y += 26.;
        }
        let ready = enabled
            && count > 0
            && hdr_ok
            && self.submitted.is_none()
            && self.prefs.valid_directory()
            && !self.run.as_ref().is_some_and(|r| r.cancel.is_cancelled());
        let footer = rect(pos, -16., 16., 478., 55.);
        ui.set_min_size(vec2(478., footer.bottom() - o.y));
        let (dismiss, submit) = self.footer(ui, p, footer, photo, count, ready);
        close |= dismiss;
        if submit && ready {
            if let Err(e) = self.start(ui.ctx(), project, batch) {
                self.message = format!("无法开始导出 · {e:#}");
            }
        }
        close
    }

    fn header(&self, ui: &Ui, p: Palette, o: Pos2) -> bool {
        let title = text(ui, o + vec2(16., 22.), "导出全分辨率成片", 16., p.text);
        if let Some(run) = &self.run {
            let badge = ui.painter().layout_no_wrap(
                format!("后台队列运行中 ({})", run.total - run.finished),
                FontId::proportional(12.),
                p.accent,
            );
            let r = rect(title.right_center(), 10., -11., badge.size().x + 16., 22.);
            ui.painter().rect_filled(r, 6, p.selected);
            ui.painter()
                .galley(r.center() - badge.size() / 2., badge, p.accent);
        }
        ui.painter()
            .hline(o.x..=o.x + 478., o.y + 44.5, (1., p.line));
        let x = p.icon_button(
            ui,
            rect(o, 446., 14., 16., 16.),
            "x",
            "隐藏窗口（不中断后台导出）",
        );
        if !self.visible {
            x.request_focus();
        }
        x.clicked()
    }

    fn destination(&mut self, ui: &mut Ui, p: Palette, o: Pos2, photo: &Path) {
        text(ui, o + vec2(0., 12.), "保存位置", 12., p.secondary);
        let switch = rect(o, 257., 0., 189., 24.);
        ui.painter()
            .rect(switch, 6, p.base, (1., p.line), StrokeKind::Inside);
        for (custom, label, r) in [
            (false, "原图子目录（默认）", rect(o, 260., 3., 119., 18.)),
            (true, "指定目录", rect(o, 379., 3., 64., 18.)),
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
                label,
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
        let default = default_directory(photo).display().to_string();
        if self.prefs.custom {
            p.input(
                ui,
                rect(o, 0., 32., 376., 30.),
                ui.id().with("指定目录输入"),
                &mut self.prefs.dir,
                &default,
                true,
            );
            let r = rect(o, 382., 32., 64., 30.);
            let browse = target(ui, r, "浏览", true);
            ui.painter().rect(
                r,
                4,
                if browse.hovered() { p.hover } else { p.raised },
                (1., p.strong),
                StrokeKind::Inside,
            );
            icon(ui, r.left_center() + vec2(18., 0.), "folder", 14., p.gold);
            text(ui, r.left_center() + vec2(29., 0.), "浏览", 12., p.text);
            if browse.clicked() {
                let start = if self.prefs.valid_directory() {
                    Path::new(&self.prefs.dir)
                } else {
                    parent
                };
                if let Some(path) = rfd::FileDialog::new().set_directory(start).pick_folder() {
                    if let Some(dir) = path.to_str() {
                        self.prefs.dir = dir.to_owned();
                    } else {
                        self.prefs.dir.clear();
                        self.message = "目录名称无法表示，请重命名或选择其他目录".into();
                    }
                }
            }
        } else {
            let r = rect(o, 0., 32., 446., 49.);
            ui.painter()
                .rect(r, 4, p.base, (1., p.line), StrokeKind::Inside);
            let path = rect(r.min, 11., 8., 390., 16.);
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
            if p.icon_button(
                ui,
                rect(r.min, 409., 11.5, 26., 26.),
                "folder-open",
                "打开原图所在目录",
            )
            .clicked()
            {
                if let Err(e) = open_folder(parent) {
                    self.message = format!("无法打开原图所在目录 · {e}");
                }
            }
        }
    }

    fn ranges(&mut self, ui: &mut Ui, p: Palette, o: Pos2, batch: &BatchView<'_>) -> usize {
        text(ui, o + vec2(0., 8.), "导出范围", 12., p.secondary);
        let summary = batch.selection_label();
        let stats = rect(o, 70., -1., 376., 18.);
        truncate(ui, stats, &summary, FontId::proportional(12.), p.secondary);
        ui.interact(stats, ui.id().with("已选统计"), Sense::hover())
            .on_hover_text(summary);
        for (i, scope) in Scope::SCOPES.into_iter().enumerate() {
            let (count, hidden) = batch.counts(scope);
            let enabled = count > 0;
            let title = scope.label();
            let r = rect(
                o,
                (i % 3) as f32 * (452. / 3.),
                22. + (i / 3) as f32 * 34.,
                434. / 3.,
                30.,
            );
            let label = format!("{title} ({count})");
            let response = target(ui, r, &label, enabled).on_hover_text(if enabled {
                format!("可见 {} 张 · 隐藏 {hidden} 张", count - hidden)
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
                format!("包含 {hidden} 张隐藏照片"),
            );
        } else {
            self.include_hidden = false;
        }
        let visible = total - hidden;
        let count = if self.include_hidden { total } else { visible };
        ui.painter().text(
            o + vec2(446., 103.),
            Align2::RIGHT_CENTER,
            format!("可见 {visible} 张 · 最终导出 {count} 张"),
            FontId::proportional(12.),
            p.text,
        );
        count
    }

    fn format(&mut self, ui: &mut Ui, p: Palette, o: Pos2) {
        text(ui, o + vec2(0., 8.), "文件格式", 12., p.secondary);
        let r = rect(o, 0., 20., 217., 32.);
        let select = target(ui, r, "文件格式", true);
        ui.painter()
            .rect(r, 4, p.base, (1., p.line), StrokeKind::Inside);
        let label = FORMATS
            .iter()
            .find(|(key, _)| *key == self.prefs.format)
            .unwrap()
            .1;
        text(ui, r.left_center() + vec2(13., 0.), label, 12., p.text);
        icon(
            ui,
            r.right_center() - vec2(9., 0.),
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
                    let (r, _) = ui.allocate_exact_size(vec2(215., 26.), Sense::hover());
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
        let quality = &mut self.prefs.quality;
        text(
            ui,
            o + vec2(229., 8.),
            &format!("JPEG 品质 ({quality}%)"),
            12.,
            p.secondary,
        );
        slider(
            ui,
            p,
            rect(o, 229., 22., 217., 24.),
            quality,
            self.prefs.format == "jpg",
        );
    }

    fn status(&mut self, ui: &mut Ui, p: Palette, pos: Pos2) -> f32 {
        let height = if self.busy() { 70. } else { 58. };
        let r = rect(pos, 0., 0., 446., height);
        ui.painter()
            .rect(r, 8, p.stage, (1., p.line), StrokeKind::Inside);
        let mut label = rect(pos, 11., 9., 424., 18.);
        let mut message = self.message.clone();
        if let Some(run) = &self.run {
            label.max.x -= 110.;
            if run.cancel.is_cancelled() {
                message = format!("正在取消 · {}", run.summary());
            } else if !run.name.is_empty() {
                message = format!(
                    "{}/{} · {} · {}",
                    run.finished + 1,
                    run.total,
                    run.stage,
                    run.name
                );
            }
            let percent = format!("{:.0}%", run.progress * 100.);
            ui.painter().text(
                pos + vec2(368., 18.),
                Align2::RIGHT_CENTER,
                percent,
                FontId::monospace(12.),
                p.accent,
            );
            let cancel = rect(pos, 376., 7., 59., 22.);
            if p.button(ui, cancel, "取消导出", false, 4, !run.cancel.is_cancelled())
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
            ui.painter()
                .rect_filled(rect(pos, 11., 32., 424., 6.), 3, p.raised);
            ui.painter().rect_filled(
                rect(pos, 11., 32., 424. * run.progress.max(0.04), 6.),
                3,
                p.accent,
            );
        }
        truncate(ui, label, &message, FontId::proportional(11.), p.text);
        ui.interact(label, ui.id().with("进度"), Sense::hover())
            .on_hover_text(message);
        icon(
            ui,
            r.left_bottom() + vec2(17., -18.),
            "layers",
            12.,
            p.subtle,
        );
        let hint = if let Some(run) = &self.run {
            format!(
                "已导出 {} 张，失败 {} 张 · 转入后台后可继续修图",
                run.finished - run.failed,
                run.failed
            )
        } else {
            "悬停查看完整路径或错误详情".into()
        };
        let mut line = rect(r.left_bottom(), 27., -27., 408., 18.);
        if !self.output_dirs.is_empty() {
            line.max.x -= 165.;
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect(
                r.right_bottom(),
                -165.,
                -29.,
                154.,
                25.,
            )));
            self.output_button(&mut child);
        }
        truncate(ui, line, &hint, FontId::proportional(11.), p.subtle);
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
        let hint = text(
            ui,
            r.left_center() + vec2(16., 0.),
            "不阻塞当前修图 · 自动防重名",
            10.,
            p.subtle,
        );
        ui.interact(hint, ui.id().with("位置提示"), Sense::hover())
            .on_hover_text(self.prefs.directory(photo).display().to_string());
        let (back, submit) = if self.busy() {
            ("转入后台继续", format!("追加至后台队列 ({count})"))
        } else {
            ("取消", format!("开始导出 ({count})"))
        };
        let width =
            if self.busy() { 136. } else { 100. } + 7. * (count.to_string().len() - 1) as f32;
        let action = rect(r.right_top(), -16. - width, 14., width, 28.);
        let w = if self.busy() { 98. } else { 50. };
        let cancel = rect(action.min, -8. - w, -1., w, 30.);
        let close = p.button(ui, cancel, back, false, 4, true).clicked();
        ui.painter()
            .rect_stroke(cancel, 4, (1., p.strong), StrokeKind::Inside);
        (
            close,
            p.button(ui, action, &submit, true, 4, ready).clicked(),
        )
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
    slider.widget_info(|| egui::WidgetInfo::slider(enabled, *quality as f64, "JPEG 品质"));
    let track = r.shrink2(vec2(8., 11.));
    let end = start + (*quality - 50) as f32 / 50. * span;
    let color = if enabled { p.accent } else { p.muted };
    ui.painter().rect_filled(track, 1, p.strong);
    ui.painter().rect_filled(track.with_max_x(end), 1, color);
    let radius = if enabled && (slider.hovered() || slider.has_focus()) {
        6.
    } else {
        5.
    };
    ui.painter()
        .circle(egui::pos2(end, r.center().y), radius, p.panel, (1.5, color));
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
