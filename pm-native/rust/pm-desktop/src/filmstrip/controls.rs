use super::{Action, Document, Filmstrip, Filter, Flag, Sort};
use crate::{
    icons::paint,
    library::{
        pick_files, pick_folder,
        widgets::{target, text, truncate, Palette, ACCENT},
    },
    widgets::at,
};
use egui::{self, pos2, vec2, AboveOrBelow, Align2, FontId, Rect, Response, StrokeKind, Ui};
use pm_render_contract::RenderExtent;

pub(super) fn import(folder: bool) -> Option<Action> {
    let paths = if folder { pick_folder() } else { pick_files() };
    (!paths.is_empty()).then_some(Action::Import(paths))
}

pub(super) fn menu(
    ui: &mut Ui,
    p: Palette,
    mut anchor: Response,
    side: AboveOrBelow,
    labels: &[&str],
    current: Option<&str>,
) -> Option<usize> {
    let id = anchor.id.with("menu");
    if anchor.clicked() {
        ui.memory_mut(|m| m.toggle_popup(id));
    }
    if !ui.memory(|m| m.is_popup_open(id)) {
        return None;
    }
    let importing = current.is_none();
    if importing {
        ui.painter()
            .rect_stroke(anchor.rect, 4, (1., ACCENT), StrokeKind::Inside);
    }
    let below = matches!(side, AboveOrBelow::Below);
    let width = if importing {
        144.
    } else if below {
        anchor.rect.width()
    } else {
        96.
    };
    anchor.rect = anchor.rect.expand2(vec2(0., 4.));
    p.popup(ui);
    ui.style_mut().visuals.menu_corner_radius =
        egui::CornerRadius::same(if importing { 8 } else { 4 });
    egui::popup::popup_above_or_below_widget(
        ui,
        id,
        &anchor,
        side,
        egui::popup::PopupCloseBehavior::CloseOnClick,
        |ui| {
            let h = if importing { 32. } else { 24.5 };
            ui.set_width(width - 2.);
            ui.set_min_height(h * labels.len() as f32);
            let mut result = None;
            for (i, &label) in labels.iter().enumerate() {
                let row = at(ui.min_rect(), 0., i as f32 * h, width - 2., h);
                let response = target(ui, row, label, true);
                if response.hovered() {
                    ui.painter().rect_filled(row, 0, p.hover);
                }
                if importing {
                    let (name, color) = if i == 0 {
                        ("image-plus", ACCENT)
                    } else {
                        ("folder-open", p.gold)
                    };
                    paint(ui.painter(), at(row, 12., 9., 14., 14.), name, color);
                }
                let color = if current == Some(label) {
                    ACCENT
                } else {
                    p.text
                };
                let x = if importing { 34. } else { 10. };
                text(
                    ui,
                    row.left_center() + vec2(x, 0.),
                    label,
                    if importing { 12. } else { 11. },
                    color,
                );
                if response.clicked() {
                    result = Some(i);
                }
            }
            result
        },
    )
    .flatten()
}

fn pill(ui: &Ui, p: Palette, r: Rect, icon: &str, label: &str) -> Response {
    let title = match icon {
        "filter" => "筛选照片",
        "arrow-up-down" => "排序方式",
        _ => label,
    };
    let response = target(ui, r, title, true);
    let bg = if response.hovered() {
        p.hover
    } else {
        p.raised
    };
    ui.painter()
        .rect(r, 4, bg, (1., p.strong), StrokeKind::Inside);
    if icon == "plus" {
        paint(ui.painter(), at(r, 6., 4., 16., 16.), icon, p.text);
        response.on_hover_text(label)
    } else {
        paint(ui.painter(), at(r, 11., 5., 14., 14.), icon, p.subtle);
        text(ui, r.left_center() + vec2(31., 0.), label, 11., p.text);
        response
    }
}

impl Filmstrip {
    pub(super) fn stars(
        &mut self,
        ui: &Ui,
        p: Palette,
        doc: &mut Document,
        index: usize,
        r: Rect,
    ) -> Option<Action> {
        let enabled = index < doc.project.photos.len();
        let rating = doc.rating(index);
        let mut action = None;
        for star in 1..=5 {
            let b = at(r, (star - 1) as f32 * 20., 0., 18., 18.);
            let label = format!("评分 {star} 星");
            let hit = target(ui, b, &label, enabled).on_hover_text(label);
            let size = if enabled && hit.hovered() { 15.4 } else { 14. };
            let color = if star <= rating {
                // The shared Lucide sprite only contains the outline.
                let point = |i: i32| {
                    let a = i as f32 * std::f32::consts::PI / 5.;
                    let radius = if i % 2 == 0 { 0.42 } else { 0.225 };
                    b.center() + vec2(a.sin(), -a.cos()) * (size * radius)
                };
                for i in (0..10).step_by(2) {
                    ui.painter().add(egui::Shape::convex_polygon(
                        vec![b.center(), point(i - 1), point(i), point(i + 1)],
                        crate::style::GOLD,
                        egui::Stroke::NONE,
                    ));
                }
                p.gold
            } else if enabled {
                p.muted
            } else {
                p.muted.gamma_multiply(0.3)
            };
            paint(
                ui.painter(),
                Rect::from_center_size(b.center(), vec2(size, size)),
                "star",
                color,
            );
            if enabled && hit.clicked() {
                doc.set_rating(index, if rating == star { 0 } else { star });
                if doc.rating(index) != rating {
                    self.invalidate_views(|filter, sort| {
                        filter == Filter::Starred || sort == Sort::Rating
                    });
                    ui.ctx().request_repaint();
                    action = Some(Action::Changed);
                }
            }
        }
        action
    }

    pub(super) fn toolbar(
        &mut self,
        ui: &mut Ui,
        area: Rect,
        p: Palette,
        doc: &mut Document,
        active: usize,
        size: Option<RenderExtent>,
    ) -> Option<Action> {
        let mut action = None;
        let plus = pill(
            ui,
            p,
            at(area, 12., 7., 28., 24.),
            "plus",
            "添加图片或文件夹",
        );
        if let Some(i) = menu(
            ui,
            p,
            plus,
            AboveOrBelow::Above,
            &["导入图片", "导入文件夹"],
            None,
        ) {
            action = import(i == 1);
        }

        let filter = self.strip.filter.label();
        let filter_rect = at(
            area,
            46.,
            7.,
            42. + filter.chars().count() as f32 * 11.,
            24.,
        );
        let response = pill(ui, p, filter_rect, "filter", filter);
        if let Some(i) = menu(
            ui,
            p,
            response,
            AboveOrBelow::Above,
            &Filter::ALL.map(Filter::label),
            Some(filter),
        ) {
            self.strip.filter = Filter::ALL[i];
        }
        let sort = self.strip.sort.label();
        let sort_rect = at(
            filter_rect,
            filter_rect.width() + 6.,
            0.,
            42. + sort.chars().count() as f32 * 11.,
            24.,
        );
        let response = pill(ui, p, sort_rect, "arrow-up-down", sort);
        if let Some(i) = menu(
            ui,
            p,
            response,
            AboveOrBelow::Above,
            &Sort::ALL.map(Sort::label),
            Some(sort),
        ) {
            self.strip.sort = Sort::ALL[i];
        }
        let count = format!(
            "已选 {} 张 / 总数{}张",
            self.selected.len(),
            doc.project.photos.len()
        );
        let left = text(
            ui,
            sort_rect.right_center() + vec2(10., 0.),
            &count,
            11.,
            p.subtle,
        )
        .right();
        let left = if doc.project.photos.len() > 1 && area.width() >= 930. {
            let sync = at(area, left - area.left() + 8., 7., 90., 24.);
            if pill(ui, p, sync, "copy-check", "同步配置").clicked() {
                action = Some(Action::Sync);
            }
            sync.right()
        } else {
            left
        };
        let collapse = at(area, area.width() - 36., 7., 24., 24.);
        let (glyph, title) = if self.collapsed {
            ("chevron-up", "展开底部缩略图栏")
        } else {
            ("chevron-down", "收起底部缩略图栏")
        };
        let toggle = target(ui, collapse, title, true).on_hover_text(title);
        if toggle.hovered() {
            ui.painter().rect_filled(collapse, 4, p.raised);
        }
        paint(
            ui.painter(),
            collapse.shrink(4.),
            glyph,
            if toggle.hovered() { p.text } else { p.subtle },
        );
        if toggle.clicked() {
            self.collapsed = !self.collapsed;
            ui.ctx().request_repaint();
        }

        let mut right = collapse.left();
        if let Some(photo) = doc.project.photos.get(active) {
            let group = at(collapse, -126., 1., 118., 22.);
            ui.painter()
                .rect(group, 4, p.inset, (1., p.line), StrokeKind::Inside);
            let name = photo.path.file_name().unwrap_or_default().to_string_lossy();
            let font = FontId::proportional(11.);
            let width = ui
                .painter()
                .layout_no_wrap(name.to_string(), font.clone(), p.secondary)
                .size()
                .x
                .min(150.);
            let file = at(group, -width - 8., 0., width, 22.);
            truncate(ui, file, &name, font, p.secondary);
            ui.interact(file, ui.id().with("file"), egui::Sense::hover())
                .on_hover_text(name.as_ref());
            right = file.left();
            if let Some(s) = size.filter(|_| area.width() >= 1280.) {
                let mut info = format!("{}×{}", s.width, s.height);
                if let Some(iso) = photo
                    .path
                    .to_str()
                    .and_then(|k| doc.project.meta.get(k))
                    .and_then(|m| m.get("iso"))
                {
                    if let Some(value) = iso.as_str().filter(|s| !s.is_empty()) {
                        info.push_str(&format!(" · ISO {value}"));
                    } else if let Some(value) = iso.as_u64().filter(|&v| v > 0) {
                        info.push_str(&format!(" · ISO {value}"));
                    }
                }
                right = ui
                    .painter()
                    .text(
                        file.left_center() - vec2(8., 0.),
                        Align2::RIGHT_CENTER,
                        info,
                        FontId::monospace(10.),
                        p.muted,
                    )
                    .left();
            }
            let flag = Flag::get(doc, active);
            for (i, f) in Flag::ALL.into_iter().enumerate() {
                let r = at(group, 3. + i as f32 * 38., 3., 36., 16.);
                let hit = target(ui, r, f.label(), true);
                let color = if flag == f {
                    ui.painter().rect_filled(r, 4, p.hover);
                    f.color(p)
                } else if hit.hovered() {
                    p.text
                } else {
                    p.muted
                };
                ui.painter().text(
                    r.center(),
                    Align2::CENTER_CENTER,
                    f.label(),
                    FontId::proportional(10.),
                    color,
                );
                if hit.clicked() {
                    action = self.set_flag(doc, active, f).or(action);
                    ui.ctx().request_repaint();
                }
            }
        }
        let center = pos2(((left + right) * 0.5).round(), collapse.center().y);
        self.stars(
            ui,
            p,
            doc,
            active,
            Rect::from_center_size(center, vec2(98., 18.)),
        )
        .or(action)
    }
}
