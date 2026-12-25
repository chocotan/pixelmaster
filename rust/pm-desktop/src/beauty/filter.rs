//! Person selector, search box, adjusted-only filter toolbar, and filtered control view.
use super::{
    availability::AvailabilityContext,
    schema::{
        all_controls, Control, FACE_RESHAPE_TABS, SECTIONS_BOTTOM, SECTIONS_TOP, SYMMETRY_CONTROL,
    },
    widgets::{chip_button, control_with_children, pill_visuals},
};
use crate::{
    i18n::{is_en, tr, tr_str},
    library::widgets::Palette,
};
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

fn control_label_matches(c: &'static Control, term: &str) -> bool {
    lower_cached_control_label(c).contains(term) || tr(c.label).to_lowercase().contains(term)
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
        _faces_count: u32,
        selectable_faces: &[u32],
        face_avatars: &[(u32, egui::TextureId)],
        p: &mut AdjustParams,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let palette = Palette::get(ui.ctx());
        ui.add_space(4.);

        // Person chips: 全部人物 / 人物 1..N (with crisp circular face avatar thumbnails)
        let active = p.active_face.round() as i32;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6., 4.);
            if chip_button(ui, "全部人物", active < 0, None) && !comparing && active >= 0 {
                p.active_face = -1.;
                changed = Some("切换人物");
            }
            for &idx in selectable_faces {
                let label = format!("人物 {}", idx + 1);
                let idx_i32 = idx as i32;
                let avatar = face_avatars
                    .iter()
                    .find_map(|&(face_idx, tex)| (face_idx == idx).then_some(tex));
                if person_avatar_chip(ui, &label, active == idx_i32, avatar)
                    && !comparing
                    && active != idx_i32
                {
                    p.active_face = idx as f32;
                    changed = Some("切换人物");
                }
            }
        });
        if active >= 0 {
            ui.add_space(4.);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(6., 0.);
                ui.label(
                    egui::RichText::new(if is_en() {
                        format!("Editing Person {} only", active + 1)
                    } else {
                        format!("当前仅作用于 人物 {}", active + 1)
                    })
                        .size(11.)
                        .color(palette.accent),
                );
                if chip_button(ui, "切回全部", false, None) && !comparing {
                    p.active_face = -1.;
                    changed = Some("切换人物");
                }
            });
        }

        ui.add_space(6.);
        // Borderless recessed search input (with magnifying glass + inline clear) + 已调整 filter pill
        let modified_total = all_controls().filter(|c| c.is_modified(p)).count();
        let filter_label = if modified_total > 0 {
            if is_en() {
                format!("Edited {modified_total}")
            } else {
                format!("已调整 {modified_total}")
            }
        } else {
            tr("已调整").to_owned()
        };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(6., 0.);
            let filter_w = if is_en() {
                if modified_total > 0 { 72. } else { 56. }
            } else if modified_total > 0 {
                66.
            } else {
                52.
            };
            let search_w = (ui.available_width() - filter_w - 6.).max(88.);
            let search_rect = ui.allocate_space(vec2(search_w, 28.)).1;
            ui.painter().rect_filled(search_rect, 6, palette.inset);
            crate::icons::paint(
                ui.painter(),
                egui::Rect::from_center_size(
                    search_rect.left_center() + vec2(13., 0.),
                    vec2(13., 13.),
                ),
                "search",
                palette.muted,
            );
            let clear_w = if self.query.is_empty() { 4. } else { 22. };
            let input_rect = search_rect
                .with_min_x(search_rect.left() + 24.)
                .with_max_x(search_rect.right() - clear_w);
            let mut input_ui = ui.new_child(egui::UiBuilder::new().max_rect(input_rect));
            let search_resp = input_ui.add(
                egui::TextEdit::singleline(&mut self.query)
                    .frame(false)
                    .min_size(input_rect.size())
                    .desired_width(f32::INFINITY)
                    .vertical_align(egui::Align::Center)
                    .text_color(palette.text)
                    .hint_text(
                        egui::RichText::new(tr("搜索美颜项目…"))
                            .color(palette.muted)
                            .size(12.),
                    )
                    .font(FontId::proportional(12.)),
            );
            if search_resp.has_focus() {
                ui.painter().rect_stroke(
                    search_rect,
                    6,
                    (1., palette.accent),
                    StrokeKind::Inside,
                );
                if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
                    self.query.clear();
                    ui.memory_mut(|m| m.surrender_focus(search_resp.id));
                }
            }
            if !self.query.is_empty() {
                let clear_rect = egui::Rect::from_center_size(
                    search_rect.right_center() - vec2(11., 0.),
                    vec2(18., 18.),
                );
                let clear = ui
                    .interact(clear_rect, ui.id().with("search-clear"), Sense::click())
                    .on_hover_cursor(CursorIcon::PointingHand)
                    .on_hover_text(tr("清空搜索 (Esc)"));
                crate::icons::paint(
                    ui.painter(),
                    clear_rect.shrink(3.),
                    "x",
                    if clear.hovered() {
                        palette.text
                    } else {
                        palette.subtle
                    },
                );
                if clear.clicked() {
                    self.query.clear();
                }
            }
            let btn_rect = ui.allocate_space(vec2(filter_w, 28.)).1;
            let active = self.adjusted_only;
            let resp = ui
                .interact(btn_rect, ui.id().with("adjusted-filter"), Sense::click())
                .on_hover_cursor(CursorIcon::PointingHand)
                .on_hover_text(tr("仅显示当前照片已调整的人像功能"));
            if resp.clicked() {
                self.adjusted_only = !self.adjusted_only;
            }
            let (fill, border, fg) = pill_visuals(palette, active, resp.hovered(), ui.is_enabled());
            ui.painter()
                .rect(btn_rect, 6, fill, Stroke::new(1_f32, border), StrokeKind::Inside);
            ui.painter().text(
                btn_rect.center(),
                Align2::CENTER_CENTER,
                filter_label,
                FontId::proportional(11.5),
                fg,
            );
        });
        ui.add_space(8.);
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
        control_label_matches(c, term)
            || c.children
                .iter()
                .any(|child| control_label_matches(child, term))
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

        let mut render_group = |section: &str, sub: &str, controls: &'static [Control]| {
            let display_title = if sub.is_empty() {
                tr_str(section).into_owned()
            } else {
                format!("{} · {}", tr_str(section), tr_str(sub))
            };
            let group_matches = !term.is_empty()
                && (section.to_lowercase().contains(term)
                    || (!sub.is_empty() && sub.to_lowercase().contains(term))
                    || display_title.to_lowercase().contains(term));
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
                display_title,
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
                    (!term.is_empty() && control_label_matches(child, term))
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
                render_group(section.title, sub, controls);
            }
        }
        for tab in FACE_RESHAPE_TABS {
            render_group("面部重塑", tab.label, tab.controls);
        }
        render_group("面部重塑", "", std::slice::from_ref(&SYMMETRY_CONTROL));
        for section in SECTIONS_BOTTOM {
            for &(sub, controls) in section.groups {
                render_group(section.title, sub, controls);
            }
        }

        if !any {
            ui.add_space(16.);
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new(tr(if !term.is_empty() {
                        "没有匹配的功能"
                    } else {
                        "当前照片还没有人像调整"
                    }))
                    .size(11.)
                    .color(palette.subtle),
                );
            });
        }
        changed
    }
}

fn person_avatar_chip(
    ui: &mut Ui,
    text: &str,
    active: bool,
    avatar: Option<egui::TextureId>,
) -> bool {
    let Some(tex_id) = avatar else {
        return chip_button(ui, text, active, None);
    };
    let display = tr_str(text);
    let palette = Palette::get(ui.ctx());
    let font = FontId::proportional(12.);
    let galley = ui
        .painter()
        .layout_no_wrap(display.as_ref().to_owned(), font.clone(), palette.text);
    let height = 26.;
    let width = galley.size().x + 32.;
    let rect = ui.allocate_space(vec2(width, height)).1;
    let resp = ui
        .interact(rect, ui.id().with(("person-chip", text)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let (fill, border, fg) = pill_visuals(palette, active, resp.hovered(), ui.is_enabled());
    ui.painter()
        .rect(rect, 6, fill, Stroke::new(1_f32, border), StrokeKind::Inside);
    let avatar_rect = egui::Rect::from_center_size(rect.left_center() + vec2(13., 0.), vec2(18., 18.));
    egui::Image::new((tex_id, avatar_rect.size()))
        .corner_radius(9)
        .paint_at(ui, avatar_rect);
    ui.painter().circle_stroke(
        avatar_rect.center(),
        9.,
        Stroke::new(1.0_f32, if active { palette.accent } else { palette.strong }),
    );
    ui.painter().text(
        rect.left_center() + vec2(26., 0.),
        Align2::LEFT_CENTER,
        display.as_ref(),
        font,
        fg,
    );
    resp.clicked()
}
