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
    drag_pinned: Vec<&'static str>,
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
        face_roles: &[pm_sdk::PersonRolePrediction],
        p: &mut AdjustParams,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let palette = Palette::get(ui.ctx());
        let en = is_en();
        ui.add_space(4.);

        // Smart Role-Aware Beauty protection toggle + Role group filter tabs (全部 / 女士 / 男士 / 儿童 / 长辈)
        let smart_on = p.role_beauty_enabled > 0.5;
        let policy = pm_sdk::RoleBeautyPolicy::new(
            smart_on,
            p.active_role_filter,
            p.face_role_overrides,
        );
        let mut role_counts = [0u32; 4];
        for &idx in selectable_faces {
            let pred = face_roles.get(idx as usize).copied();
            let eff = policy.resolve_role(idx as usize, pred);
            role_counts[eff.index()] += 1;
        }

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(5., 4.);
            let toggle_text = if en { "Role-Aware Beauty" } else { "智能分组美颜" };
            let toggle_tip = if en {
                "Auto-adapt beauty strength per detected role:\n• Female: 100% portrait beauty & contour\n• Male: natural matte skin, restrained smoothing & contour, 0 makeup\n• Child: preserves natural pores/texture, 0 face-slim & makeup\n• Elder: gentle 35% wrinkle attenuation preserving natural character"
            } else {
                "按自动识别的人物角色自动匹配美颜保护强度：\n• 女士：100% 完整人像美颜与轮廓修饰\n• 男士：清爽控油，克制磨皮与轮廓，零妆容\n• 儿童：保留真实毛孔质感，零瘦脸零妆容\n• 长辈：柔和淡纹（35%），保留自然神态不假面"
            };
            if role_toggle_pill(ui, toggle_text, smart_on, toggle_tip) && !comparing {
                p.role_beauty_enabled = if smart_on { 0.0 } else { 1.0 };
                crate::trace::ui_trigger(
                    "role_beauty_toggle",
                    toggle_text,
                    if p.role_beauty_enabled > 0.5 { "on" } else { "off" },
                );
                changed = Some("智能分组美颜");
            }
            if !selectable_faces.is_empty() {
                let all_role_label = if en { "All Roles" } else { "全角色" };
                let filter_all = p.active_role_filter == 0 && p.active_face < 0.0;
                if role_filter_pill(ui, all_role_label, filter_all, None) && !comparing {
                    if p.active_role_filter != 0 || p.active_face >= 0.0 {
                        p.active_role_filter = 0;
                        p.active_face = -1.0;
                        crate::trace::ui_trigger("role_tab", "all", "0");
                        changed = Some("切换人物角色分组");
                    }
                }
                for role in pm_sdk::PersonRole::ALL {
                    let count = role_counts[role.index()];
                    let code = role.to_code();
                    let label = if count > 0 {
                        format!(
                            "{} {}",
                            if en { role.label_en() } else { role.label_zh() },
                            count
                        )
                    } else if en {
                        role.label_en().to_owned()
                    } else {
                        role.label_zh().to_owned()
                    };
                    let selected = p.active_role_filter == code && p.active_face < 0.0;
                    if role_filter_pill(ui, &label, selected, Some(role_badge_color(role)))
                        && !comparing
                    {
                        p.active_role_filter = if p.active_role_filter == code { 0 } else { code };
                        p.active_face = -1.0;
                        crate::trace::ui_trigger("role_tab", role.label_en(), &p.active_role_filter.to_string());
                        changed = Some("切换人物角色分组");
                    }
                }
            }
        });
        ui.add_space(5.);

        // Person chips: 全部人物 / 人物 1..N (with crisp circular face avatar thumbnails + role badges)
        let active = p.active_face.round() as i32;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6., 4.);
            if chip_button(ui, "全部人物", active < 0 && p.active_role_filter == 0, None)
                && !comparing
                && (active >= 0 || p.active_role_filter != 0)
            {
                p.active_face = -1.;
                p.active_role_filter = 0;
                changed = Some("切换人物");
            }
            for &idx in selectable_faces {
                let idx_usize = idx as usize;
                let idx_i32 = idx as i32;
                let pred = face_roles.get(idx_usize).copied();
                let eff_role = policy.resolve_role(idx_usize, pred);
                let manual_code = p.face_role_overrides.get(idx_usize).copied().unwrap_or(0);
                let is_manual = manual_code != 0;
                let label = if en {
                    format!("P{}", idx + 1)
                } else {
                    format!("人物 {}", idx + 1)
                };
                let avatar = face_avatars
                    .iter()
                    .find_map(|&(face_idx, tex)| (face_idx == idx).then_some(tex));
                let badge = if en {
                    if is_manual {
                        format!("{}*", eff_role.short_en())
                    } else {
                        eff_role.short_en().to_owned()
                    }
                } else if is_manual {
                    format!("{}*", eff_role.short_zh())
                } else {
                    eff_role.short_zh().to_owned()
                };
                let tip = format_face_role_tooltip(idx, eff_role, pred, is_manual, en);
                let (clicked, ctx_override) = person_avatar_chip_with_role(
                    ui,
                    &label,
                    active == idx_i32,
                    avatar,
                    &badge,
                    role_badge_color(eff_role),
                    &tip,
                    manual_code,
                    en,
                );
                if let Some(new_code) = ctx_override {
                    if !comparing && idx_usize < p.face_role_overrides.len() && p.face_role_overrides[idx_usize] != new_code {
                        p.face_role_overrides[idx_usize] = new_code;
                        crate::trace::ui_trigger(
                            "face_role_override",
                            &format!("face_{idx}"),
                            &new_code.to_string(),
                        );
                        changed = Some("修改人物角色");
                    }
                }
                if clicked && !comparing && active != idx_i32 {
                    p.active_face = idx as f32;
                    p.active_role_filter = 0;
                    crate::trace::ui_trigger("person_select", &label, &idx.to_string());
                    changed = Some("切换人物");
                }
            }
        });
        if active >= 0 {
            let active_u = active as usize;
            let pred = face_roles.get(active_u).copied();
            let eff_role = policy.resolve_role(active_u, pred);
            let manual_code = p.face_role_overrides.get(active_u).copied().unwrap_or(0);
            ui.add_space(4.);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(5., 3.);
                ui.label(
                    egui::RichText::new(if en {
                        format!("Person {} ({}):", active + 1, eff_role.label_en())
                    } else {
                        format!("人物 {}（{}）：", active + 1, eff_role.label_zh())
                    })
                        .size(11.)
                        .color(palette.accent),
                );
                let auto_lbl = if en { "Auto" } else { "自动" };
                if role_filter_pill(ui, auto_lbl, manual_code == 0, None)
                    && !comparing
                    && active_u < p.face_role_overrides.len()
                    && manual_code != 0
                {
                    p.face_role_overrides[active_u] = 0;
                    crate::trace::ui_trigger("face_role_override", &format!("face_{active_u}"), "0");
                    changed = Some("修改人物角色");
                }
                for role in pm_sdk::PersonRole::ALL {
                    let code = role.to_code();
                    let r_lbl = if en { role.label_en() } else { role.label_zh() };
                    if role_filter_pill(ui, r_lbl, manual_code == code, Some(role_badge_color(role)))
                        && !comparing
                        && active_u < p.face_role_overrides.len()
                        && manual_code != code
                    {
                        p.face_role_overrides[active_u] = code;
                        crate::trace::ui_trigger(
                            "face_role_override",
                            &format!("face_{active_u}"),
                            &code.to_string(),
                        );
                        changed = Some("修改人物角色");
                    }
                }
                if chip_button(ui, "切回全部", false, None) && !comparing {
                    p.active_face = -1.;
                    changed = Some("切换人物");
                }
            });
        } else if let Some(target_role) = pm_sdk::PersonRole::from_code(p.active_role_filter) {
            ui.add_space(4.);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(6., 0.);
                ui.label(
                    egui::RichText::new(if en {
                        format!("Targeting {} group only", target_role.label_en())
                    } else {
                        format!("当前仅作用于「{}」分组", target_role.label_zh())
                    })
                    .size(11.)
                    .color(role_badge_color(target_role)),
                );
                if chip_button(ui, "切回全部", false, None) && !comparing {
                    p.active_role_filter = 0;
                    changed = Some("切换人物角色分组");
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
        pointer_down: bool,
    ) -> bool {
        let modified = c.is_modified(p) || c.children.iter().any(|child| child.is_modified(p));
        let pinned = pointer_down && self.drag_pinned.contains(&c.label);
        if self.adjusted_only && !modified && !pinned {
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
        &mut self,
        ui: &mut Ui,
        avail: AvailabilityContext<'_>,
        p: &mut AdjustParams,
        comparing: bool,
        term: &str,
    ) -> Option<&'static str> {
        let mut changed = None;
        let mut any = false;
        let palette = Palette::get(ui.ctx());
        let pointer_down = ui.input(|i| i.pointer.any_down());
        if !self.adjusted_only || !pointer_down {
            self.drag_pinned.clear();
        }
        let mut shown_labels: Vec<&'static str> = Vec::new();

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
                .any(|c| self.matches_control(c, group_matches, p, term, pointer_down))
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
            if let Some(label) = super::widgets::skin_texture_presets(
                ui,
                avail,
                controls,
                p,
                comparing,
                Some(rect),
            ) {
                changed = Some(label);
            }
            for c in controls {
                if !self.matches_control(c, group_matches, p, term, pointer_down) {
                    continue;
                }
                if self.adjusted_only {
                    shown_labels.push(c.label);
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
        if self.adjusted_only {
            for label in shown_labels {
                if !self.drag_pinned.contains(&label) {
                    self.drag_pinned.push(label);
                }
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

fn role_badge_color(role: pm_sdk::PersonRole) -> egui::Color32 {
    match role {
        pm_sdk::PersonRole::Female => egui::Color32::from_rgb(0xE8, 0x3E, 0x6B),
        pm_sdk::PersonRole::Male => egui::Color32::from_rgb(0x42, 0x99, 0xE1),
        pm_sdk::PersonRole::Child => egui::Color32::from_rgb(0x48, 0xBB, 0x78),
        pm_sdk::PersonRole::Elder => egui::Color32::from_rgb(0xEC, 0xB3, 0x4B),
    }
}

fn format_face_role_tooltip(
    idx: u32,
    eff_role: pm_sdk::PersonRole,
    pred: Option<pm_sdk::PersonRolePrediction>,
    is_manual: bool,
    en: bool,
) -> String {
    let source = if is_manual {
        if en { "Manual override" } else { "手动指定" }
    } else if let Some(p) = pred.filter(|p| p.is_predicted()) {
        return if en {
            format!(
                "Person {} · {} ({:.0}% · ~{:.0} yrs)\nClick to edit only this person · Right-click to override role",
                idx + 1,
                eff_role.label_en(),
                p.confidence * 100.0,
                p.age_years
            )
        } else {
            format!(
                "人物 {} · {}（置信度 {:.0}% · 约 {:.0} 岁）\n左键仅编辑此人 · 右键可手动修改角色",
                idx + 1,
                eff_role.label_zh(),
                p.confidence * 100.0,
                p.age_years
            )
        };
    } else if en {
        "Default role"
    } else {
        "默认角色"
    };
    if en {
        format!(
            "Person {} · {} ({source})\nClick to edit only this person · Right-click to override role",
            idx + 1,
            eff_role.label_en()
        )
    } else {
        format!(
            "人物 {} · {}（{source}）\n左键仅编辑此人 · 右键可手动修改角色",
            idx + 1,
            eff_role.label_zh()
        )
    }
}

fn role_toggle_pill(ui: &mut Ui, text: &str, active: bool, tooltip: &str) -> bool {
    let palette = Palette::get(ui.ctx());
    let font = FontId::proportional(11.5);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font.clone(), palette.text);
    let height = 24.;
    let width = galley.size().x + 26.;
    let rect = ui.allocate_space(vec2(width, height)).1;
    let resp = ui
        .interact(rect, ui.id().with(("role-toggle", text)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(tooltip);
    let (fill, border, fg) = pill_visuals(palette, active, resp.hovered(), ui.is_enabled());
    ui.painter()
        .rect(rect, 6, fill, Stroke::new(1_f32, border), StrokeKind::Inside);
    let dot_color = if active { palette.accent } else { palette.subtle };
    ui.painter()
        .circle_filled(rect.left_center() + vec2(10., 0.), 3.5, dot_color);
    ui.painter().text(
        rect.left_center() + vec2(18., 0.),
        Align2::LEFT_CENTER,
        text,
        font,
        fg,
    );
    resp.clicked()
}

fn role_filter_pill(
    ui: &mut Ui,
    text: &str,
    active: bool,
    dot_color: Option<egui::Color32>,
) -> bool {
    let palette = Palette::get(ui.ctx());
    let font = FontId::proportional(11.);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font.clone(), palette.text);
    let height = 22.;
    let pad = if dot_color.is_some() { 20. } else { 14. };
    let rect = ui.allocate_space(vec2(galley.size().x + pad, height)).1;
    let resp = ui
        .interact(rect, ui.id().with(("role-filter", text)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let (fill, border, fg) = pill_visuals(palette, active, resp.hovered(), ui.is_enabled());
    let border = if active {
        dot_color.unwrap_or(palette.accent)
    } else {
        border
    };
    ui.painter()
        .rect(rect, 5, fill, Stroke::new(1_f32, border), StrokeKind::Inside);
    if let Some(dot) = dot_color {
        ui.painter()
            .circle_filled(rect.left_center() + vec2(8., 0.), 3., dot);
        ui.painter().text(
            rect.left_center() + vec2(14., 0.),
            Align2::LEFT_CENTER,
            text,
            font,
            fg,
        );
    } else {
        ui.painter()
            .text(rect.center(), Align2::CENTER_CENTER, text, font, fg);
    }
    resp.clicked()
}

#[allow(clippy::too_many_arguments)]
fn person_avatar_chip_with_role(
    ui: &mut Ui,
    text: &str,
    active: bool,
    avatar: Option<egui::TextureId>,
    role_badge: &str,
    badge_color: egui::Color32,
    tooltip: &str,
    current_override: u8,
    en: bool,
) -> (bool, Option<u8>) {
    let palette = Palette::get(ui.ctx());
    let font = FontId::proportional(11.5);
    let badge_font = FontId::proportional(10.);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font.clone(), palette.text);
    let badge_galley = ui
        .painter()
        .layout_no_wrap(role_badge.to_owned(), badge_font.clone(), badge_color);
    let height = 26.;
    let badge_w = badge_galley.size().x + 8.;
    let left_pad = if avatar.is_some() { 26. } else { 9. };
    let width = left_pad + galley.size().x + 5. + badge_w + 6.;
    let rect = ui.allocate_space(vec2(width, height)).1;
    let resp = ui
        .interact(rect, ui.id().with(("person-chip", text)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(tooltip);
    let (fill, border, fg) = pill_visuals(palette, active, resp.hovered(), ui.is_enabled());
    ui.painter()
        .rect(rect, 6, fill, Stroke::new(1_f32, border), StrokeKind::Inside);
    if let Some(tex_id) = avatar {
        let avatar_rect =
            egui::Rect::from_center_size(rect.left_center() + vec2(13., 0.), vec2(18., 18.));
        egui::Image::new((tex_id, avatar_rect.size()))
            .corner_radius(9)
            .paint_at(ui, avatar_rect);
        ui.painter().circle_stroke(
            avatar_rect.center(),
            9.,
            Stroke::new(1.0_f32, if active { palette.accent } else { badge_color }),
        );
    }
    ui.painter().text(
        rect.left_center() + vec2(left_pad, 0.),
        Align2::LEFT_CENTER,
        text,
        font,
        fg,
    );
    let badge_rect = egui::Rect::from_min_size(
        egui::pos2(rect.right() - badge_w - 5., rect.center().y - 8.),
        vec2(badge_w, 16.),
    );
    let badge_bg = egui::Color32::from_rgba_unmultiplied(
        badge_color.r(),
        badge_color.g(),
        badge_color.b(),
        34,
    );
    ui.painter().rect(
        badge_rect,
        4,
        badge_bg,
        Stroke::new(0.75_f32, badge_color),
        StrokeKind::Inside,
    );
    ui.painter().text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        role_badge,
        badge_font,
        badge_color,
    );

    let mut chosen_override = None;
    resp.context_menu(|ui| {
        ui.label(
            egui::RichText::new(if en { "Override Person Role" } else { "手动指定人物角色" })
                .size(11.)
                .color(palette.subtle),
        );
        ui.separator();
        let auto_lbl = if en { "Auto (AI)" } else { "自动识别 (AI)" };
        if ui.selectable_label(current_override == 0, auto_lbl).clicked() {
            chosen_override = Some(0);
            ui.close_menu();
        }
        for role in pm_sdk::PersonRole::ALL {
            let code = role.to_code();
            let lbl = if en { role.label_en() } else { role.label_zh() };
            if ui.selectable_label(current_override == code, lbl).clicked() {
                chosen_override = Some(code);
                ui.close_menu();
            }
        }
    });
    (resp.clicked(), chosen_override)
}
