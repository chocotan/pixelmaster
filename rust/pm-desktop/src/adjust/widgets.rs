use crate::{
    i18n::{is_en, tr_str},
    icons::paint,
    style,
    widgets::{animate_bool, animated_body},
};
use egui::{self, vec2, Align2, Color32, CursorIcon, FontId, Id, Rect, Sense, Stroke, Ui};
use pm_engine::{
    project::{CurveBank, PhotoEntry},
    AdjustParams,
};
use std::path::{Path, PathBuf};

pub(super) const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

pub(super) use crate::library::widgets::Palette;

const ACTIVE_BYPASS_ID: &str = "pm-active-section-bypass";
const BYPASS_PREVIEW_DELTA_ID: &str = "pm-bypass-preview-delta";

#[derive(Clone)]
pub(crate) struct BypassSnapshot {
    pub photo_path: PathBuf,
    pub section: String,
    pub count: usize,
    pub params_only: bool,
    pub params: AdjustParams,
    pub curves: CurveBank,
    pub dcp_profile_path: Option<String>,
    pub global_lut_path: Option<String>,
    pub color_match_ref_path: Option<String>,
    pub lens_profile_override: Option<String>,
}

impl BypassSnapshot {
    fn from_photo(photo: &PhotoEntry, section: &str, count: usize) -> Self {
        Self {
            photo_path: photo.path.clone(),
            section: section.to_owned(),
            count,
            params_only: false,
            params: photo.params,
            curves: photo.curves.clone(),
            dcp_profile_path: photo.dcp_profile_path().map(str::to_owned),
            global_lut_path: photo.global_lut_path().map(str::to_owned),
            color_match_ref_path: photo.color_match_ref_path().map(str::to_owned),
            lens_profile_override: photo.lens_profile_override().map(str::to_owned),
        }
    }

    fn from_params(photo_path: &Path, params: &AdjustParams, section: &str, count: usize) -> Self {
        Self {
            photo_path: photo_path.to_path_buf(),
            section: section.to_owned(),
            count,
            params_only: true,
            params: *params,
            curves: Default::default(),
            dcp_profile_path: None,
            global_lut_path: None,
            color_match_ref_path: None,
            lens_profile_override: None,
        }
    }

    fn restore_into(self, photo: &mut PhotoEntry) {
        photo.params = self.params;
        if !self.params_only {
            photo.curves = self.curves;
            let _ = photo.set_dcp_profile_path(self.dcp_profile_path.as_deref());
            let _ = photo.set_global_lut_path(self.global_lut_path.as_deref());
            let _ = photo.set_color_match_ref_path(self.color_match_ref_path.as_deref());
            let _ = photo.set_lens_profile_override(self.lens_profile_override.as_deref());
        }
    }
}

pub(crate) fn set_bypass_preview_delta(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(Id::new(BYPASS_PREVIEW_DELTA_ID), true));
}

pub(crate) fn take_bypass_preview_delta(ctx: &egui::Context) -> bool {
    ctx.data_mut(|d| d.remove_temp::<bool>(Id::new(BYPASS_PREVIEW_DELTA_ID)))
        .unwrap_or(false)
}

/// Restores any active hold-to-bypass stash if pointer was released outside the section,
/// a dialog opened, or the user switched photos/tabs. Keeps Undo/Redo & Export 100% unpolluted.
pub(crate) fn flush_orphaned_bypass(
    ctx: &egui::Context,
    photos: Option<&mut [PhotoEntry]>,
    active_photo_path: Option<&Path>,
    force: bool,
    edit_counter: &mut u64,
) {
    let Some(snap) = ctx.data(|d| d.get_temp::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID))) else {
        return;
    };
    let pointer_down = ctx.input(|i| i.pointer.primary_down());
    let photo_changed = active_photo_path.is_some_and(|p| p != snap.photo_path);
    if !force && pointer_down && !photo_changed {
        return;
    }
    ctx.data_mut(|d| d.remove::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID)));
    if let Some(photos) = photos {
        if let Some(target) = photos.iter_mut().find(|p| p.path == snap.photo_path) {
            snap.restore_into(target);
            *edit_counter += 1;
            ctx.request_repaint();
        }
    }
}

pub(super) fn row(ui: &mut Ui, height: f32) -> Rect {
    ui.allocate_space(vec2(ui.available_width(), height)).1
}

pub(super) fn box_fill(ui: &Ui, rect: Rect, fill: Color32, border: Color32) {
    ui.painter().rect(
        rect,
        4,
        fill,
        Stroke::new(1.0_f32, border),
        egui::StrokeKind::Inside,
    );
}

pub(super) fn button(ui: &Ui, rect: Rect, id: Id, name: &str) -> egui::Response {
    button_enabled(ui, rect, id, name, true)
}

pub(super) fn button_enabled(
    ui: &Ui,
    rect: Rect,
    id: Id,
    name: &str,
    enabled: bool,
) -> egui::Response {
    let r = ui.interact(
        rect,
        id,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let r = if enabled {
        r.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        r
    };
    r.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled && ui.is_enabled(), name)
    });
    if r.has_focus() {
        ui.painter().rect_stroke(
            rect.expand(1.),
            4,
            (1.5, Palette::get(ui.ctx()).accent),
            egui::StrokeKind::Outside,
        );
    }
    r
}

pub(super) fn reset_button(ui: &Ui, rect: Rect, id: Id, label: &str, dim: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let name = if is_en() {
        format!("Reset {}", tr_str(label))
    } else {
        format!("重置{label}")
    };
    let r = button(ui, rect, id, &name).on_hover_text(name);
    let hover = if r.has_focus() {
        1.
    } else {
        animate_bool(ui.ctx(), id.with("hover"), r.hovered(), 0.1)
    };
    let base = if dim {
        palette.muted
    } else {
        palette.secondary
    };
    let color = base.lerp_to_gamma(palette.accent, hover);
    let padding = if rect.width() > 16. { 4. } else { 2. };
    paint(ui.painter(), rect.shrink(padding), "rotate-ccw", color);
    if r.clicked() {
        crate::trace::ui_trigger("reset", label, "");
        true
    } else {
        false
    }
}

pub(crate) fn divider(ui: &mut Ui, bleed: f32) {
    let rect = row(ui, 1.).expand2(vec2(bleed, 0.));
    let palette = Palette::get(ui.ctx());
    ui.painter().rect_filled(rect, 0, palette.line_subtle);
}

pub(crate) fn disclosure(ui: &mut Ui, label: &str, default_open: bool) -> bool {
    let id = ui.make_persistent_id(label);
    let rect = row(ui, 32.);
    let palette = Palette::get(ui.ctx());
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(default_open);
    let display_label = tr_str(label);
    let r = button(ui, rect, id, display_label.as_ref());
    if r.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    let color = if r.has_focus() {
        palette.accent
    } else {
        let hover = animate_bool(ui.ctx(), id.with("hover"), r.hovered(), 0.1);
        palette.text.lerp_to_gamma(palette.accent, hover)
    };
    let icon_rect = Rect::from_center_size(rect.left_center() + vec2(7., 0.), vec2(13., 13.));
    let icon = if open { "chevron-down" } else { "chevron-right" };
    paint(ui.painter(), icon_rect, icon, palette.subtle);
    ui.painter().text(
        rect.left_center() + vec2(21., 0.),
        Align2::LEFT_CENTER,
        display_label.as_ref(),
        style::medium_font(ui.ctx(), 12.5),
        color,
    );
    open
}

pub(crate) fn section_with_count(
    ui: &mut Ui,
    title: &str,
    default_open: bool,
    count: usize,
    body: impl FnOnce(&mut Ui),
) -> bool {
    section_header_impl(ui, title, default_open, count, false, false, |_| {}, body).0
}

pub(crate) fn section_with_bypass(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    title: &str,
    default_open: bool,
    count: usize,
    apply_baseline: impl FnOnce(&mut PhotoEntry),
    body: impl FnOnce(&mut Ui, &mut PhotoEntry),
) -> bool {
    let ctx = ui.ctx().clone();
    let active_snap = ctx.data(|d| d.get_temp::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID)));
    let is_bypassed = active_snap
        .as_ref()
        .is_some_and(|s| s.photo_path == photo.path && s.section == title);
    let shown_count = if is_bypassed {
        active_snap.as_ref().map_or(count, |s| s.count)
    } else {
        count
    };

    let mut holding = false;
    let (reset, _) = section_header_impl(
        ui,
        title,
        default_open,
        shown_count,
        true,
        is_bypassed,
        |eye_down| holding = eye_down,
        |ui| body(ui, photo),
    );

    if holding && !is_bypassed && count > 0 {
        let snap = BypassSnapshot::from_photo(photo, title, count);
        ctx.data_mut(|d| d.insert_temp(Id::new(ACTIVE_BYPASS_ID), snap));
        apply_baseline(photo);
        set_bypass_preview_delta(&ctx);
    } else if !holding && is_bypassed {
        let snap = ctx.data(|d| d.get_temp::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID)));
        ctx.data_mut(|d| d.remove::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID)));
        if let Some(snap) = snap {
            snap.restore_into(photo);
            set_bypass_preview_delta(&ctx);
        }
    }

    reset && !is_bypassed
}

pub(crate) fn section_with_bypass_params(
    ui: &mut Ui,
    photo_path: &Path,
    p: &mut AdjustParams,
    title: &str,
    default_open: bool,
    count: usize,
    apply_baseline: impl FnOnce(&mut AdjustParams),
    body: impl FnOnce(&mut Ui, &mut AdjustParams),
) -> bool {
    let ctx = ui.ctx().clone();
    let active_snap = ctx.data(|d| d.get_temp::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID)));
    let is_bypassed = active_snap
        .as_ref()
        .is_some_and(|s| s.photo_path == photo_path && s.section == title);
    let shown_count = if is_bypassed {
        active_snap.as_ref().map_or(count, |s| s.count)
    } else {
        count
    };

    let mut holding = false;
    let (reset, _) = section_header_impl(
        ui,
        title,
        default_open,
        shown_count,
        true,
        is_bypassed,
        |eye_down| holding = eye_down,
        |ui| body(ui, p),
    );

    if holding && !is_bypassed && count > 0 {
        let snap = BypassSnapshot::from_params(photo_path, p, title, count);
        ctx.data_mut(|d| d.insert_temp(Id::new(ACTIVE_BYPASS_ID), snap));
        apply_baseline(p);
        set_bypass_preview_delta(&ctx);
    } else if !holding && is_bypassed {
        let snap = ctx.data(|d| d.get_temp::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID)));
        ctx.data_mut(|d| d.remove::<BypassSnapshot>(Id::new(ACTIVE_BYPASS_ID)));
        if let Some(snap) = snap {
            *p = snap.params;
            set_bypass_preview_delta(&ctx);
        }
    }

    reset && !is_bypassed
}

fn section_header_impl(
    ui: &mut Ui,
    title: &str,
    default_open: bool,
    count: usize,
    allow_bypass: bool,
    is_bypassed: bool,
    on_eye_state: impl FnOnce(bool),
    body: impl FnOnce(&mut Ui),
) -> (bool, bool) {
    ui.push_id(title, |ui| {
        let id = ui.id();
        let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(default_open);
        let rect = row(ui, 34.);
        let full = rect.expand2(vec2(6., 0.));
        let show_actions = count > 0 || is_bypassed;
        let reset_rect =
            Rect::from_center_size(rect.right_center() - vec2(10., 0.), vec2(22., 22.));
        let eye_rect = Rect::from_center_size(
            reset_rect.left_center() - vec2(13., 0.),
            vec2(22., 22.),
        );
        let toggle_rect = if !show_actions {
            full
        } else if allow_bypass {
            full.with_max_x(eye_rect.left() - 2.)
        } else {
            full.with_max_x(reset_rect.left())
        };
        let display_title = tr_str(title);
        let header = button(ui, toggle_rect, id.with("toggle"), display_title.as_ref());
        if header.clicked() {
            open = !open;
            ui.data_mut(|d| d.insert_temp(id, open));
        }
        let palette = Palette::get(ui.ctx());
        let painter = ui.painter().clone();
        let hot = ui.is_enabled() && (ui.rect_contains_pointer(full) || header.has_focus());
        let hover = animate_bool(ui.ctx(), header.id.with("hover"), hot, 0.1);
        if hover > 0. {
            painter.rect_filled(
                full,
                style::R_SM,
                Color32::TRANSPARENT.lerp_to_gamma(
                    if palette.light {
                        palette.inset
                    } else {
                        palette.raised
                    },
                    hover * 0.65,
                ),
            );
        }
        let icon_rect = Rect::from_center_size(rect.left_center() + vec2(7., 0.), vec2(13., 13.));
        let icon = if open { "chevron-down" } else { "chevron-right" };
        paint(&painter, icon_rect, icon, palette.subtle);
        painter.text(
            rect.left_center() + vec2(21., 0.),
            Align2::LEFT_CENTER,
            display_title.as_ref(),
            style::medium_font(ui.ctx(), 13.),
            palette.text,
        );

        let mut eye_down = false;
        let reset = if show_actions {
            let anchor_left = if allow_bypass {
                let eye_tip = if is_en() {
                    "Hold to bypass section (release to restore)"
                } else {
                    "按住暂隐该模块效果（松开自动恢复）"
                };
                let eye_resp = ui
                    .interact(
                        eye_rect,
                        id.with("bypass-eye"),
                        if ui.is_enabled() {
                            Sense::click_and_drag()
                        } else {
                            Sense::hover()
                        },
                    )
                    .on_hover_cursor(CursorIcon::PointingHand)
                    .on_hover_text(eye_tip);
                eye_down = ui.is_enabled()
                    && eye_resp.is_pointer_button_down_on()
                    && ui.input(|i| i.pointer.primary_down());
                let eye_color = if is_bypassed || eye_down {
                    palette.accent
                } else if eye_resp.hovered() || eye_resp.has_focus() {
                    palette.text
                } else {
                    palette.secondary
                };
                if is_bypassed || eye_resp.hovered() {
                    painter.rect_filled(
                        eye_rect,
                        style::R_XS,
                        if is_bypassed {
                            palette.chip_selected_bg
                        } else {
                            palette.hover
                        },
                    );
                }
                paint(
                    &painter,
                    eye_rect.shrink(4.),
                    if is_bypassed { "eye-off" } else { "eye" },
                    eye_color,
                );
                eye_rect.left_center()
            } else {
                reset_rect.left_center()
            };

            if count > 0 {
                let text = painter.layout_no_wrap(
                    count.to_string(),
                    FontId::monospace(10.5),
                    if is_bypassed {
                        palette.muted
                    } else {
                        palette.accent
                    },
                );
                let badge_w = (text.size().x + 9.).max(16.);
                let badge = Rect::from_center_size(
                    anchor_left - vec2(badge_w * 0.5 + 4., 0.),
                    vec2(badge_w, 15.),
                );
                painter.rect_filled(
                    badge,
                    7,
                    if is_bypassed {
                        palette.chip_bg
                    } else {
                        palette.chip_selected_bg
                    },
                );
                painter.galley(
                    badge.center() - text.size() * 0.5,
                    text,
                    if is_bypassed {
                        palette.muted
                    } else {
                        palette.accent
                    },
                );
            }

            if !is_bypassed && count > 0 {
                reset_button(ui, reset_rect, id.with("reset"), title, false)
            } else {
                false
            }
        } else {
            false
        };
        on_eye_state(eye_down);

        let _ = animated_body(ui, id.with("body"), open, |ui| {
            ui.add_space(2.);
            ui.spacing_mut().item_spacing = vec2(4., 3.);
            body(ui);
            ui.add_space(8.);
        });
        divider(ui, 0.);
        (reset, eye_down)
    })
    .inner
}

pub(crate) fn switch(ui: &mut Ui, label: &str, checked: &mut bool, hint: Option<&str>) -> bool {
    let palette = Palette::get(ui.ctx());
    let rect = row(ui, 30.);
    let id = ui.make_persistent_id(label);
    let toggle = Rect::from_center_size(rect.right_center() - vec2(16., 0.), vec2(32., 18.));
    let r = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    if r.clicked() {
        *checked = !*checked;
    }
    let display_label = tr_str(label);
    r.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Checkbox,
            ui.is_enabled(),
            *checked,
            display_label.as_ref(),
        )
    });
    let painter = ui.painter();
    let enabled = ui.is_enabled();
    let title = painter.text(
        rect.left_center(),
        Align2::LEFT_CENTER,
        display_label.as_ref(),
        FontId::proportional(12.5),
        if enabled {
            palette.secondary
        } else {
            palette.muted
        },
    );
    if let Some(hint) = hint {
        let icon = Rect::from_center_size(title.right_center() + vec2(10., 0.), vec2(13., 13.));
        let hover = ui
            .interact(icon, id.with("info"), Sense::hover())
            .on_hover_text(tr_str(hint).as_ref());
        paint(
            painter,
            icon,
            "info",
            if hover.hovered() {
                palette.secondary
            } else {
                palette.muted
            },
        );
    }
    let t = animate_bool(ui.ctx(), id, *checked, 0.12);
    let off_bg = if palette.light {
        Color32::from_rgb(0xD6, 0xD7, 0xDD)
    } else {
        Color32::from_rgb(0x30, 0x30, 0x36)
    };
    let fill = off_bg.lerp_to_gamma(palette.accent, t * if enabled { 1. } else { 0.35 });
    painter.rect_filled(toggle, 9, fill);
    if r.has_focus() {
        painter.rect_stroke(
            toggle.expand(2.),
            10,
            (1.5, palette.accent),
            egui::StrokeKind::Outside,
        );
    }
    painter.circle_filled(
        toggle.left_center() + vec2(9. + 14. * t, 0.),
        7.,
        if enabled {
            Color32::WHITE
        } else {
            palette.muted
        },
    );
    if r.clicked() {
        crate::trace::ui_trigger("switch", label, if *checked { "on" } else { "off" });
        true
    } else {
        false
    }
}

pub(crate) fn select(ui: &mut Ui, label: &str, value: &mut f32, names: &[&str]) -> bool {
    let id = ui.make_persistent_id(label);
    let palette = Palette::get(ui.ctx());
    let rect = if label.is_empty() {
        row(ui, 30.)
    } else {
        let line = row(ui, 32.);
        ui.painter().text(
            line.left_center(),
            Align2::LEFT_CENTER,
            tr_str(label).as_ref(),
            FontId::proportional(12.5),
            palette.secondary,
        );
        line.with_min_x(line.right() - 114.).shrink2(vec2(0., 3.))
    };
    let selected = names
        .get(value.round() as usize)
        .copied()
        .unwrap_or_default();
    let selected_t = tr_str(selected);
    let r = button(ui, rect, id, selected_t.as_ref());
    let popup = id.with("menu");
    if r.clicked() {
        ui.memory_mut(|m| m.toggle_popup(popup));
    }
    let active = ui.memory(|m| m.is_popup_open(popup));
    let hover = animate_bool(ui.ctx(), id.with("hover"), r.hovered(), 0.1);
    let fill = palette.chip_bg.lerp_to_gamma(palette.hover, hover);
    let stroke = if active || r.has_focus() {
        Stroke::new(1.5_f32, palette.accent)
    } else if palette.light {
        Stroke::new(
            1.0_f32,
            if r.hovered() {
                palette.strong
            } else {
                palette.line_subtle
            },
        )
    } else {
        Stroke::NONE
    };
    ui.painter().rect(
        rect,
        style::R_SM,
        fill,
        stroke,
        egui::StrokeKind::Inside,
    );
    let font = FontId::proportional(12.5);
    let text_clip = rect.with_max_x((rect.right() - 22.).max(rect.left()));
    ui.painter().with_clip_rect(text_clip).text(
        rect.left_center() + vec2(9., 0.),
        Align2::LEFT_CENTER,
        selected_t.as_ref(),
        font.clone(),
        palette.text,
    );
    paint(
        ui.painter(),
        Rect::from_center_size(rect.right_center() - vec2(11., 0.), vec2(12., 12.)),
        "chevron-down",
        palette.secondary,
    );
    let mut changed = false;
    egui::popup_below_widget(
        ui,
        popup,
        &r,
        egui::PopupCloseBehavior::CloseOnClick,
        |ui| {
            palette.popup(ui);
            let max_label_w = names
                .iter()
                .map(|&name| {
                    ui.painter()
                        .layout_no_wrap(tr_str(name).into_owned(), font.clone(), palette.text)
                        .size()
                        .x
                })
                .fold(0.0_f32, f32::max);
            ui.set_min_width(rect.width().max(max_label_w + 36.0).max(120.));
            ui.spacing_mut().item_spacing = vec2(0., 2.);
            for (i, &name) in names.iter().enumerate() {
                let is_sel = (value.round() as usize) == i;
                let row_text = tr_str(name);
                let (row_r, row_resp) =
                    ui.allocate_exact_size(vec2(ui.available_width(), 26.), Sense::click());
                let row_resp = row_resp.on_hover_cursor(CursorIcon::PointingHand);
                if is_sel {
                    ui.painter()
                        .rect_filled(row_r, style::R_XS, palette.chip_selected_bg);
                } else if row_resp.hovered() {
                    ui.painter().rect_filled(row_r, style::R_XS, palette.hover);
                }
                ui.painter().text(
                    row_r.left_center() + vec2(8., 0.),
                    Align2::LEFT_CENTER,
                    row_text.as_ref(),
                    if is_sel {
                        style::medium_font(ui.ctx(), 12.5)
                    } else {
                        font.clone()
                    },
                    if is_sel && palette.light {
                        palette.accent_hover
                    } else {
                        palette.text
                    },
                );
                if is_sel {
                    paint(
                        ui.painter(),
                        Rect::from_center_size(
                            row_r.right_center() - vec2(12., 0.),
                            vec2(12., 12.),
                        ),
                        "check",
                        palette.accent,
                    );
                }
                if row_resp.clicked() {
                    if !is_sel {
                        *value = i as f32;
                        changed = true;
                    }
                    ui.memory_mut(|m| m.close_popup());
                }
            }
        },
    );
    if changed {
        let picked = names
            .get(value.round() as usize)
            .copied()
            .unwrap_or_default();
        crate::trace::ui_trigger("select", label, picked);
    }
    changed
}
