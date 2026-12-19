//! Person selector, search box, adjusted-only filter toolbar, and filtered control view.
use super::{
    availability::AvailabilityContext,
    schema::{
        all_controls, Control, FACE_RESHAPE_TABS, SECTIONS_BOTTOM, SECTIONS_TOP, SYMMETRY_CONTROL,
    },
    widgets::{chip_button, control_with_children, pill_visuals},
};
use crate::library::widgets::Palette;
use egui::{vec2, Align2, CursorIcon, FontId, Sense, Stroke, StrokeKind, Ui};
use pm_engine::AdjustParams;
use std::{collections::HashMap, sync::OnceLock};

fn lower_cached_control_label(c: &'static Control) -> &'static str {
    static LABELS: OnceLock<HashMap<&'static str, String>> = OnceLock::new();
    let map = LABELS.get_or_init(|| {
        let mut m = HashMap::new();
        for ctrl in all_controls() {
            m.entry(ctrl.label)
                .or_insert_with(|| ctrl.label.to_lowercase());
        }
        m
    });
    map.get(c.label).map(String::as_str).unwrap_or(c.label)
}

#[derive(Default)]
pub(super) struct FilterState {
    query: String,
    adjusted_only: bool,
}

impl FilterState {
    pub(super) fn filter_term(&self) -> Option<String> {
        let term = self.query.trim().to_lowercase();
        (!term.is_empty() || self.adjusted_only).then_some(term)
    }

    pub(super) fn toolbar(
        &mut self,
        ui: &mut Ui,
        faces_count: u32,
        selectable_faces: &[u32],
        p: &mut AdjustParams,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let palette = Palette::get(ui.ctx());
        ui.add_space(6.);

        // Person chips: 全部人物 / 人物 #1..#N
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4., 4.);
            let active = p.active_face.round() as i32;
            let all_label = if faces_count > 0 {
                format!("全部人物 ({faces_count})")
            } else {
                "全部人物".into()
            };
            if chip_button(ui, &all_label, active < 0, None) && !comparing && active >= 0 {
                p.active_face = -1.;
                changed = Some("切换人物");
            }
            for &idx in selectable_faces {
                let label = format!("人物 #{}", idx + 1);
                let idx_i32 = idx as i32;
                if chip_button(ui, &label, active == idx_i32, None) && !comparing && active != idx_i32
                {
                    p.active_face = idx as f32;
                    changed = Some("切换人物");
                }
            }
        });

        ui.add_space(6.);
        // Search box + 已调整 filter button
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(4., 0.);
            let filter_w = 54.;
            let search_w = (ui.available_width() - filter_w - 4.).max(80.);
            ui.add_sized(
                vec2(search_w, 24.),
                egui::TextEdit::singleline(&mut self.query)
                    .hint_text("搜索人像功能")
                    .font(FontId::proportional(11.)),
            );
            let btn_rect = ui.allocate_space(vec2(filter_w, 24.)).1;
            let active = self.adjusted_only;
            let resp = ui
                .interact(btn_rect, ui.id().with("adjusted-filter"), Sense::click())
                .on_hover_cursor(CursorIcon::PointingHand);
            if resp.clicked() {
                self.adjusted_only = !self.adjusted_only;
            }
            let (fill, border, fg) = pill_visuals(palette, active, resp.hovered(), ui.is_enabled());
            ui.painter()
                .rect(btn_rect, 4, fill, Stroke::new(1_f32, border), StrokeKind::Inside);
            ui.painter().text(
                btn_rect.center(),
                Align2::CENTER_CENTER,
                "已调整",
                FontId::proportional(11.),
                fg,
            );
        });
        ui.add_space(6.);
        let divider = ui.allocate_space(vec2(ui.available_width(), 1.)).1;
        ui.painter()
            .rect_filled(divider.expand2(vec2(12., 0.)), 0, palette.line);
        changed
    }

    fn matches_control(
        &self,
        c: &'static Control,
        group_matches: bool,
        p: &AdjustParams,
        term: &str,
    ) -> bool {
        let modified = c.is_modified(p) || c.children.iter().any(|child| child.is_modified(p));
        if self.adjusted_only && !modified {
            return false;
        }
        if term.is_empty() || group_matches {
            return true;
        }
        lower_cached_control_label(c).contains(term)
            || c.children
                .iter()
                .any(|child| lower_cached_control_label(child).contains(term))
    }

    pub(super) fn filtered_controls(
        &self,
        ui: &mut Ui,
        avail: AvailabilityContext<'_>,
        p: &mut AdjustParams,
        comparing: bool,
        term: &str,
    ) -> Option<&'static str> {
        let mut changed = None;
        let mut any = false;
        let palette = Palette::get(ui.ctx());

        let mut render_group = |title: &str, controls: &'static [Control]| {
            let group_matches = !term.is_empty() && title.to_lowercase().contains(term);
            if !controls
                .iter()
                .any(|c| self.matches_control(c, group_matches, p, term))
            {
                return;
            }
            any = true;
            let rect = ui.allocate_space(vec2(ui.available_width(), 24.)).1;
            ui.painter().text(
                rect.left_center(),
                Align2::LEFT_CENTER,
                title,
                FontId::proportional(11.),
                palette.subtle,
            );
            if let Some(label) = super::widgets::skin_texture_presets(ui, avail, controls, p, comparing) {
                changed = Some(label);
            }
            for c in controls {
                if !self.matches_control(c, group_matches, p, term) {
                    continue;
                }
                let auto_expand = c.children.iter().any(|child| {
                    (!term.is_empty() && lower_cached_control_label(child).contains(term))
                        || (self.adjusted_only && child.is_modified(p))
                });
                if let Some(label) = control_with_children(ui, avail, c, p, comparing, auto_expand)
                {
                    changed = Some(label);
                }
            }
        };

        for section in SECTIONS_TOP {
            for &(sub, controls) in section.groups {
                if sub.is_empty() {
                    render_group(section.title, controls);
                } else {
                    let title = format!("{} · {sub}", section.title);
                    render_group(&title, controls);
                }
            }
        }
        for tab in FACE_RESHAPE_TABS {
            let title = format!("面部重塑 · {}", tab.label);
            render_group(&title, tab.controls);
        }
        render_group("面部重塑", std::slice::from_ref(&SYMMETRY_CONTROL));
        for section in SECTIONS_BOTTOM {
            for &(sub, controls) in section.groups {
                if sub.is_empty() {
                    render_group(section.title, controls);
                } else {
                    let title = format!("{} · {sub}", section.title);
                    render_group(&title, controls);
                }
            }
        }

        if !any {
            ui.add_space(16.);
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new(if !term.is_empty() {
                        "没有匹配的功能"
                    } else {
                        "当前照片还没有人像调整"
                    })
                    .size(11.)
                    .color(palette.subtle),
                );
            });
        }
        changed
    }
}
