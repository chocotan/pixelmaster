use super::{
    controls::{import, menu},
    Action, Document, Filmstrip, Filter, Sort,
};
use crate::{
    icons::paint,
    library::widgets::{target, text, Palette, ACCENT},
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
        let mut action = None;
        ScrollArea::vertical()
            .id_salt("project-gallery")
            .auto_shrink([false, false])
            .show_viewport(ui, |ui, view| {
                let width = (ui.available_width() - 48.).clamp(0., 1280.);
                let x = (ui.available_width() - width) * 0.5;
                let header = at(
                    ui.min_rect(),
                    x,
                    24.,
                    width,
                    if width >= 910. { 39. } else { 83. },
                );
                action = self.gallery_controls(ui, header, p);
                self.grid.refresh(doc);
                let n = self.grid.visible.len();
                let title = format!(
                    "图库视图（显示 {n} / 共 {} 张照片）",
                    doc.project.photos.len()
                );
                text(ui, header.min + vec2(0., 10.), &title, 14., p.text);
                text(
                    ui,
                    header.min + vec2(0., 30.),
                    "单击选中，Ctrl/Shift 多选，双击照片卡片立即进入精修工作台",
                    11.,
                    p.muted,
                );
                let top = header.bottom() + 20. - ui.min_rect().top();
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
                let start = ((view.top() - top) / (height + GAP)).floor() as usize;
                let end = ((view.bottom() - top) / (height + GAP)).ceil() as usize;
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
        let filters = at(row, 0., 3., 247., 27.);
        ui.painter()
            .rect(filters, 6, p.panel, (1., p.line), StrokeKind::Inside);
        paint(
            ui.painter(),
            at(filters, 9., 7., 12., 12.),
            "filter",
            p.subtle,
        );
        let mut x = 27.;
        for f in Filter::ALL {
            let w = if f == Filter::Starred { 49. } else { 38. };
            let r = at(filters, x, 3., w, 21.);
            let hit = target(ui, r, f.label(), true);
            if hit.clicked() {
                self.grid.filter = f;
            }
            let color = if self.grid.filter == f {
                ui.painter().rect_filled(r, 4, ACCENT.gamma_multiply(0.1));
                ACCENT
            } else if hit.hovered() {
                p.text
            } else {
                p.secondary
            };
            ui.painter().text(
                r.center(),
                Align2::CENTER_CENTER,
                f.label(),
                FontId::proportional(11.),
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
        let current = labels[self.grid.sort as usize];
        text(ui, sort.left_center() + vec2(29., 0.), current, 11., p.text);
        paint(
            ui.painter(),
            at(sort, 84., 8., 16., 16.),
            "chevron-down",
            p.text,
        );
        if let Some(i) = menu(ui, p, response, AboveOrBelow::Below, &labels, Some(current)) {
            self.grid.sort = Sort::ALL[i];
        }

        let folder = at(row, 372., 0., 106., 32.);
        let open = target(ui, folder, "导入文件夹", true);
        ui.painter().rect(
            folder,
            6,
            if open.hovered() { p.hover } else { p.raised },
            (1., p.line),
            StrokeKind::Inside,
        );
        paint(
            ui.painter(),
            at(folder, 13., 9., 14., 14.),
            "folder-open",
            p.gold,
        );
        text(
            ui,
            folder.left_center() + vec2(33., 0.),
            "导入文件夹",
            12.,
            p.text,
        );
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
