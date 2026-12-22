use super::{
    controls::{import, menu},
    Action, Document, Filmstrip, Filter, Sort,
};
use crate::{
    icons::paint,
    library::widgets::{target, text, Palette},
    widgets::{at, button, Look},
};
use egui::{vec2, AboveOrBelow, Align2, FontId, Rect, ScrollArea, StrokeKind, Ui, UiBuilder};

impl Filmstrip {
    pub fn gallery(&mut self, ui: &mut Ui, doc: &mut Document, active: usize) -> Option<Action> {
        let p = self.prepare(ui, doc, active);
        let bounds = ui.available_rect_before_wrap();
        ui.advance_cursor_after_rect(bounds);
        let ui = &mut ui.new_child(UiBuilder::new().id_salt("gallery").max_rect(bounds));
        ui.set_clip_rect(ui.clip_rect().intersect(bounds));
        ui.painter().rect_filled(bounds, 0, p.base);
        let cols = match bounds.width() as usize {
            1280.. => 6,
            1024.. => 5,
            768.. => 4,
            640.. => 3,
            _ => 2,
        };
        let width = (bounds.width() - 48.).clamp(0., 1280.);
        let x = (bounds.width() - width) * 0.5;
        let header = at(bounds, x, 20., width, if width < 984. { 92. } else { 48. });
        let mut action = self.gallery_controls(ui, header, p);
        let hidden = self.hidden_selected(doc);
        let n = self.view.visible.len();
        text(ui, header.min + vec2(0., 12.), "图库", 22., p.text);
        text(
            ui,
            header.min + vec2(64., 13.),
            &format!(
                "已选 {} 张，含 {hidden} 张已隐藏  ·  显示 {n} / {} 张",
                self.selected.len(),
                doc.project.photos.len()
            ),
            13.,
            p.subtle,
        );
        text(
            ui,
            header.min + vec2(0., 40.),
            "双击照片进入精修，按住 Ctrl 或 Shift 多选",
            13.,
            p.muted,
        );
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
                        Rect::from_center_size(r.center() - vec2(0., 14.), vec2(40., 40.)),
                        "image",
                        p.muted.gamma_multiply(0.5),
                    );
                    let label = if doc.project.photos.is_empty() {
                        "当前图库为空，请点击右上角导入图片或文件夹"
                    } else {
                        "当前筛选条件下无匹配照片"
                    };
                    ui.painter().text(
                        r.center() + vec2(0., 26.),
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(12.),
                        p.muted,
                    );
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
                        action = self.tile(ui, r, doc, active, pos, true).or(action.take());
                    }
                }
            });
        action
    }

    fn gallery_controls(&mut self, ui: &mut Ui, header: Rect, p: Palette) -> Option<Action> {
        let row = at(
            header,
            (header.width() - 582.).max(0.),
            header.height() - 36.,
            582.,
            32.,
        );
        let filters = at(row, 0., 0., 247., 32.);
        ui.painter()
            .rect(filters, 6, p.panel, (1., p.line), StrokeKind::Inside);
        paint(
            ui.painter(),
            at(filters, 9., 9., 14., 14.),
            "filter",
            p.subtle,
        );
        let mut x = 27.;
        for f in Filter::ALL {
            let w = if f == Filter::Starred { 49. } else { 38. };
            let r = at(filters, x, 3., w, 26.);
            let hit = target(ui, r, f.label(), true);
            if hit.clicked() {
                self.view.filter = f;
                self.reveal = true;
            }
            let color = if self.view.filter == f {
                ui.painter().rect_filled(r, 4, p.selected);
                p.accent
            } else if hit.hovered() {
                p.text
            } else {
                p.secondary
            };
            ui.painter().text(
                r.center(),
                Align2::CENTER_CENTER,
                f.label(),
                FontId::proportional(13.),
                color,
            );
            x += w + 4.;
        }
        let sort = at(row, 255., 0., 109., 32.);
        let response = target(ui, sort, "排序方式", true);
        ui.painter()
            .rect(sort, 6, p.panel, (1., p.line), StrokeKind::Inside);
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
            at(sort, 84., 8., 16., 16.),
            "chevron-down",
            p.text,
        );
        if let Some(i) = menu(ui, p, response, AboveOrBelow::Below, &labels, Some(current)) {
            self.view.sort = Sort::ALL[i];
            self.reveal = true;
        }

        let folder = at(row, 372., 0., 106., 32.);
        let open = button(ui, folder, "folder-open", "导入文件夹", "", Look::Box);
        let files = button(
            ui,
            at(row, 486., 0., 96., 32.),
            "image-plus",
            "导入图片",
            "",
            Look::Primary,
        );
        if open.clicked() || files.clicked() {
            import(open.clicked())
        } else {
            None
        }
    }
}
