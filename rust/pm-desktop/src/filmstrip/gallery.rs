use super::{
    controls::{import, menu},
    Action, Document, Filmstrip, Filter, Sort,
};
use crate::{
    i18n::{is_en, pick, tr},
    icons::paint,
    library::widgets::{target, text, Palette},
    style,
    widgets::{at, button, Look},
};
use egui::{vec2, AboveOrBelow, Align2, FontId, Rect, ScrollArea, StrokeKind, Ui, UiBuilder};
use std::{collections::HashSet, path::PathBuf};

impl Filmstrip {
    pub fn gallery(
        &mut self,
        ui: &mut Ui,
        doc: &mut Document,
        active: usize,
        exported: &HashSet<PathBuf>,
    ) -> Option<Action> {
        let (p, poll_action) = self.prepare(ui, doc, active);
        let bounds = ui.available_rect_before_wrap();
        ui.advance_cursor_after_rect(bounds);
        let ui = &mut ui.new_child(UiBuilder::new().id_salt("gallery").max_rect(bounds));
        ui.set_clip_rect(ui.clip_rect().intersect(bounds));
        ui.painter().rect_filled(bounds, 0, p.stage);
        let cols = match bounds.width() as usize {
            1280.. => 6,
            1024.. => 5,
            768.. => 4,
            640.. => 3,
            _ => 2,
        };
        self.gallery_cols = cols;
        let width = (bounds.width() - 48.).clamp(0., 1280.);
        let x = (bounds.width() - width) * 0.5;
        let multi = self.selected.len() > 1;
        let base_header_h = if width < if is_en() { 1100. } else { 1010. } {
            92.
        } else {
            48.
        };
        let cull_bar_h = if self.culling.has_bar() { 44. } else { 0. };
        let header_h = base_header_h + cull_bar_h + if multi { 42. } else { 0. };
        let header = at(bounds, x, 20., width, header_h);
        let mut action = self
            .gallery_controls(ui, at(bounds, x, 20., width, base_header_h), p, doc)
            .or(poll_action);
        let hidden = self.hidden_selected(doc);
        let n = self.view.visible.len();
        let total = doc.project.photos.len();
        let title_rect = ui.painter().text(
            header.min + vec2(0., 12.),
            Align2::LEFT_CENTER,
            tr("图库"),
            style::medium_font(ui.ctx(), 18.),
            p.text,
        );
        let stats = if is_en() {
            if hidden > 0 {
                format!(
                    "{} selected ({hidden} hidden)  ·  {n} / {total}",
                    self.selected.len()
                )
            } else if self.selected.len() > 1 {
                format!("{} selected  ·  {n} / {total}", self.selected.len())
            } else {
                format!("Showing {n} / {total}")
            }
        } else if hidden > 0 {
            format!(
                "已选 {} 张，含 {hidden} 张已隐藏  ·  显示 {n} / {total} 张",
                self.selected.len()
            )
        } else if self.selected.len() > 1 {
            format!("已选 {} 张  ·  显示 {n} / {total} 张", self.selected.len())
        } else {
            format!("显示 {n} / {total} 张")
        };
        let stats_rect = text(
            ui,
            egui::pos2(title_rect.right() + 14., header.min.y + 13.),
            &stats,
            13.,
            p.subtle,
        );
        if n > 1 && self.selected.len() < n {
            let sel_w = if is_en() { 72. } else { 64. };
            let sel_all = Rect::from_min_size(
                egui::pos2(stats_rect.right() + 10., header.min.y + 3.),
                vec2(sel_w, 22.),
            );
            let resp = target(ui, sel_all, "全选", true).on_hover_text(if is_en() {
                format!("Select all {n} visible photos")
            } else {
                format!("全选当前可见的 {n} 张照片")
            });
            if resp.hovered() {
                ui.painter().rect_filled(sel_all, 4, p.hover);
            }
            ui.painter().text(
                sel_all.center(),
                Align2::CENTER_CENTER,
                tr("全选"),
                FontId::proportional(12.),
                p.accent,
            );
            if resp.clicked() {
                self.select_all_visible(doc);
            }
        }
        text(
            ui,
            header.min + vec2(0., 40.),
            "双击照片进入精修，按住 Ctrl 或 Shift 多选，右键可批量操作",
            13.,
            p.muted,
        );
        if self.culling.has_bar() {
            let cull_bar = at(bounds, x, 20. + base_header_h + 6., width, 36.);
            action = self.ai_culling_bar(ui, cull_bar, p, doc).or(action);
        }
        if multi {
            let bar = at(bounds, x, 20. + base_header_h + cull_bar_h + 6., width, 34.);
            ui.painter().rect(
                bar,
                style::R_MD,
                p.panel,
                (1., p.selected_border),
                StrokeKind::Inside,
            );
            let count = self.selected.len();
            let left_text = text(
                ui,
                bar.left_center() + vec2(12., 0.),
                &if is_en() {
                    format!("{count} photo(s) selected")
                } else {
                    format!("已选中 {count} 张照片")
                },
                13.,
                p.accent,
            );
            let mut bx = left_text.right() + 16.;
            let export_w = if is_en() { 84. } else { 78. };
            if button(
                ui,
                Rect::from_min_size(egui::pos2(bx, bar.top() + 4.), vec2(export_w, 26.)),
                "download",
                "导出",
                &if is_en() {
                    format!("Export {count} selected photo(s)  Ctrl + E")
                } else {
                    format!("导出已选 {count} 张照片  Ctrl + E")
                },
                Look::Active,
            )
            .clicked()
            {
                action = Some(Action::Export);
            }
            bx += export_w + 8.;
            if total > 1 {
                let sync_w = if is_en() { 116. } else { 94. };
                if button(
                    ui,
                    Rect::from_min_size(egui::pos2(bx, bar.top() + 4.), vec2(sync_w, 26.)),
                    "copy-check",
                    "同步设置",
                    "将当前照片参数同步到所选照片  Ctrl + Shift + S",
                    Look::Box,
                )
                .clicked()
                {
                    action = Some(Action::Sync);
                }
                bx += sync_w + 8.;
            }
            let rm_w = if is_en() { 86. } else { 78. };
            if button(
                ui,
                Rect::from_min_size(egui::pos2(bx, bar.top() + 4.), vec2(rm_w, 26.)),
                "trash-2",
                "移除",
                &if is_en() {
                    format!("Remove {count} selected photo(s) from project (originals stay on disk)")
                } else {
                    format!("从项目移除已选 {count} 张照片（保留磁盘原图）")
                },
                Look::Box,
            )
            .clicked()
            {
                let targets = self.selected.clone();
                self.request_remove_many(targets);
            }
            let clear_w = if is_en() { 96. } else { 76. };
            let clear_rect = Rect::from_min_size(
                egui::pos2(bar.right() - clear_w - 8., bar.top() + 4.),
                vec2(clear_w, 26.),
            );
            if button(
                ui,
                clear_rect,
                "x",
                "取消多选",
                "取消多选，仅保留当前照片",
                Look::Flat,
            )
            .clicked()
            {
                self.clear_multi_selection(active);
            }
        }
        let grid = bounds.with_min_y(header.bottom() + 16.);
        let mut grid_ui = ui.new_child(UiBuilder::new().max_rect(grid));
        grid_ui.set_clip_rect(grid.intersect(ui.clip_rect()));
        ScrollArea::vertical()
            .id_salt("project-gallery")
            .auto_shrink([false, false])
            .show_viewport(&mut grid_ui, |ui, view| {
                let top = 4.;
                if n == 0 {
                    let r = at(ui.min_rect(), x, top, width, 262.);
                    ui.set_min_height(top + r.height() + 24.);
                    ui.painter().rect_filled(r, 12, p.inset);
                    let edge = r.shrink(0.5);
                    let path = [
                        edge.left_top(),
                        edge.right_top(),
                        edge.right_bottom(),
                        edge.left_bottom(),
                        edge.left_top(),
                    ];
                    ui.painter().extend(egui::Shape::dashed_line(
                        &path,
                        egui::Stroke::new(1_f32, p.line),
                        3.,
                        3.,
                    ));
                    crate::icons::paint(
                        ui.painter(),
                        Rect::from_center_size(r.center() - vec2(0., 22.), vec2(40., 40.)),
                        "image",
                        p.muted.gamma_multiply(0.5),
                    );
                    let label = tr(if doc.project.photos.is_empty() {
                        "暂无照片"
                    } else {
                        "当前筛选无匹配照片"
                    });
                    ui.painter().text(
                        r.center() + vec2(0., 16.),
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(13.),
                        p.muted,
                    );
                    if !doc.project.photos.is_empty() && self.is_filtered() {
                        let reset_r = Rect::from_center_size(
                            r.center() + vec2(0., 54.),
                            vec2(128., 30.),
                        );
                        if button(
                            ui,
                            reset_r,
                            "rotate-ccw",
                            "显示全部照片",
                            "清除筛选条件",
                            Look::Box,
                        )
                        .clicked()
                        {
                            self.reset_filter();
                        }
                    }
                    return;
                }
                const GAP: f32 = 14.;
                let pitch = (width + GAP) / cols as f32;
                let height = ((pitch - GAP - 4.) * 0.75).round() + 59.;
                let rows = n.div_ceil(cols);
                ui.set_min_height(top + rows as f32 * (height + GAP) - GAP + 24.);
                if std::mem::take(&mut self.reveal) {
                    if let Some(pos) = self.view.position(active) {
                        let y = top + (pos / cols) as f32 * (height + GAP);
                        ui.scroll_to_rect(at(ui.min_rect(), x, y, width, height), None);
                    }
                }
                // show_viewport reports coordinates relative to the scrolled content.
                let start = ((view.top() - top) / (height + GAP)).floor().max(0.) as usize;
                let end = ((view.bottom() - top) / (height + GAP)).ceil().max(0.) as usize;
                for row in start..end.min(rows) {
                    for pos in row * cols..((row + 1) * cols).min(n) {
                        let left = (pos % cols) as f32 * pitch;
                        let r = at(
                            ui.min_rect(),
                            x + left.round(),
                            top + row as f32 * (height + GAP),
                            (left + pitch).round() - left.round() - GAP,
                            height,
                        );
                        action = self
                            .tile(ui, r, doc, active, pos, true, exported)
                            .or(action.take());
                    }
                }
            });
        self.batch_remove_modal(ui.ctx(), doc).or(action)
    }

    fn gallery_controls(
        &mut self,
        ui: &mut Ui,
        header: Rect,
        p: Palette,
        doc: &Document,
    ) -> Option<Action> {
        let filter_widths: [f32; 8] = if is_en() {
            [30., 46., 38., 38., 46., 38., 64., 48.]
        } else {
            [38., 49., 38., 38., 48., 38., 38., 38.]
        };
        let filters_w: f32 = 27. + filter_widths.iter().sum::<f32>() + 4. * 8.;
        let sort_w = if is_en() { 114. } else { 109. };
        let multi_photo = doc.project.photos.len() > 1;
        let auto_w = if multi_photo {
            if is_en() { 88. } else { 78. }
        } else {
            0.
        };
        let auto_gap = if multi_photo { 8. } else { 0. };
        let cull_w = if is_en() { 84. } else { 92. };
        let import_w = if is_en() { 104. } else { 96. };
        let total_w = filters_w + 8. + sort_w + auto_gap + auto_w + 8. + cull_w + 8. + import_w;
        let row = at(
            header,
            (header.width() - total_w).max(0.),
            header.height() - 36.,
            total_w,
            32.,
        );
        let filters = at(row, 0., 0., filters_w, 32.);
        ui.painter().rect(
            filters,
            style::R_SM,
            p.panel,
            (1., p.line_subtle),
            StrokeKind::Inside,
        );
        paint(
            ui.painter(),
            at(filters, 9., 9., 14., 14.),
            "filter",
            p.subtle,
        );
        let mut x = 27.;
        for (f, w) in Filter::ALL.into_iter().zip(filter_widths) {
            let r = at(filters, x, 3., w, 26.);
            let hit = target(ui, r, f.label(), true);
            if hit.clicked() {
                self.view.filter = f;
                self.reveal = true;
            }
            let selected_filter = self.view.filter == f;
            let color = if selected_filter {
                ui.painter().rect(
                    r,
                    style::R_XS,
                    p.chip_selected_bg,
                    (1., p.chip_selected_border),
                    StrokeKind::Inside,
                );
                if p.light { p.accent_hover } else { p.text }
            } else if hit.hovered() {
                ui.painter().rect_filled(r, style::R_XS, p.hover);
                p.text
            } else {
                p.secondary
            };
            let font_size = if is_en() { 12. } else { 13. };
            ui.painter().text(
                r.center(),
                Align2::CENTER_CENTER,
                f.label(),
                if selected_filter {
                    style::medium_font(ui.ctx(), font_size)
                } else {
                    FontId::proportional(font_size)
                },
                color,
            );
            x += w + 4.;
        }
        let sort_x = filters_w + 8.;
        let sort = at(row, sort_x, 0., sort_w, 32.);
        let response = target(ui, sort, "排序方式", true);
        ui.painter().rect(
            sort,
            style::R_SM,
            p.panel,
            (1., p.line_subtle),
            StrokeKind::Inside,
        );
        paint(
            ui.painter(),
            at(sort, 9., 10., 12., 12.),
            "arrow-up-down",
            p.subtle,
        );
        let labels = ["按文件名", "按导入顺序", "按评分"];
        let current = labels[self.view.sort as usize];
        text(ui, sort.left_center() + vec2(26., 0.), current, 12., p.text);
        paint(
            ui.painter(),
            at(sort, sort_w - 25., 8., 16., 16.),
            "chevron-down",
            p.text,
        );
        if let Some(i) = menu(ui, p, response, AboveOrBelow::Below, &labels, Some(current)) {
            self.view.sort = Sort::ALL[i];
            self.reveal = true;
        }

        let mut next_x = sort_x + sort_w + 8.;
        if multi_photo {
            let auto_rect = at(row, next_x, 0., auto_w, 32.);
            let resp = p
                .option_pill(ui, auto_rect, "自动下张", self.auto_advance, true)
                .on_hover_text(tr(
                    "评星 (1-5) 或标旗 (P/X/U) 后自动跳转到下一张照片",
                ));
            if resp.clicked() {
                self.auto_advance = !self.auto_advance;
            }
            next_x += auto_w + 8.;
        }

        let cull_x = next_x;
        let cull_rect = at(row, cull_x, 0., cull_w, 32.);
        let cull_running = self.culling.is_running();
        let cull_look = if cull_running || self.culling.has_results() {
            Look::Active
        } else {
            Look::Box
        };
        let cull_label = if cull_running {
            pick("停止选片", "Stop AI")
        } else {
            pick("AI 选片", "AI Cull")
        };
        let cull_tip = pick(
            "离线 AI 智能选片：检测闭眼、眼部对焦锐度与连拍分组精选",
            "Offline AI Smart Culling: closed-eye detection, eye focus sharpness & burst best picks",
        );
        if button(ui, cull_rect, "sparkles", cull_label, cull_tip, cull_look).clicked() {
            self.culling.start(ui.ctx(), doc);
        }

        let import_x = cull_x + cull_w + 8.;
        let import_rect = at(row, import_x, 0., import_w, 32.);
        let import_btn = button(
            ui,
            import_rect,
            "",
            "",
            "导入图片或文件夹",
            Look::Box,
        );
        let import_label = tr("导入");
        let import_galley = ui.painter().layout_no_wrap(
            import_label.to_owned(),
            FontId::proportional(13.5),
            p.text,
        );
        let import_span = 14. + 5. + import_galley.size().x + 4. + 13.;
        let ix = import_rect.center().x - import_span * 0.5;
        let iy = import_rect.center().y;
        paint(
            ui.painter(),
            Rect::from_center_size(egui::pos2(ix + 7., iy), vec2(14., 14.)),
            "plus",
            p.text,
        );
        ui.painter().galley(
            egui::pos2(ix + 19., iy - import_galley.size().y * 0.5),
            import_galley,
            p.text,
        );
        paint(
            ui.painter(),
            Rect::from_center_size(
                egui::pos2(ix + import_span - 6.5, iy),
                vec2(13., 13.),
            ),
            "chevron-down",
            p.secondary,
        );
        if let Some(i) = menu(
            ui,
            p,
            import_btn,
            AboveOrBelow::Below,
            &["导入图片", "导入文件夹"],
            None,
        ) {
            import(i == 1)
        } else {
            None
        }
    }
}
