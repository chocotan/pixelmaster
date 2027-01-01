//! 项目库、精修、图库和导出共用的颜色、控件和弹层。
use crate::{
    i18n::{is_en, tr_str},
    icons, style,
};
use egui::{
    self, vec2, Align2, Color32, FontId, Id, Pos2, Rect, Response, Sense, Stroke, StrokeKind, Ui,
};

#[derive(Clone, Copy)]
pub(crate) struct Palette {
    pub light: bool,
    pub stage: Color32,
    pub base: Color32,
    pub inset: Color32,
    pub panel: Color32,
    pub raised: Color32,
    pub hover: Color32,
    pub pressed: Color32,
    pub line: Color32,
    pub line_subtle: Color32,
    pub strong: Color32,
    pub text: Color32,
    pub secondary: Color32,
    pub subtle: Color32,
    pub muted: Color32,
    pub gold: Color32,
    pub success: Color32,
    pub warning: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    pub on_accent: Color32,
    pub selected: Color32,
    pub selected_border: Color32,
    pub overlay_bg: Color32,
    pub overlay_border: Color32,
    pub danger: Color32,
    pub gallery_well: Color32,
    pub photo_active_border: Color32,
    pub histogram_well: Color32,
    pub chip_bg: Color32,
    pub chip_selected_bg: Color32,
    pub chip_selected_border: Color32,
}

impl Palette {
    pub fn get(ctx: &egui::Context) -> Self {
        Self::for_theme(ctx.style().visuals.dark_mode)
    }

    pub fn for_theme(dark: bool) -> Self {
        let light = !dark;
        let color = |dark_hex: u32, bright_hex: u32| {
            let [_, r, g, b] = if light { bright_hex } else { dark_hex }.to_be_bytes();
            Color32::from_rgb(r, g, b)
        };
        // Optical Darkroom (Dark) & Daylight Studio (Light) dual-theme hierarchy.
        // Exact pre-blended RGB / premultiplied RGBA avoids linear-space alpha gamma-lift.
        Self {
            light,
            stage: if light {
                Color32::from_rgb(0xE4, 0xE6, 0xEC)
            } else {
                style::CANVAS
            },
            base: color(0x131316, 0xECEEF3),
            inset: color(0x101013, 0xE5E7EE),
            panel: if light {
                Color32::from_rgb(0xF7, 0xF8, 0xFA)
            } else {
                style::PANEL
            },
            raised: color(0x222227, 0xFFFFFF),
            hover: color(0x2A2A31, 0xEAECEF),
            pressed: color(0x1C1C21, 0xDCE0E8),
            line: if light {
                Color32::from_rgb(0xD5, 0xD8, 0xE2)
            } else {
                style::LINE
            },
            line_subtle: color(0x202026, 0xDFE2EA),
            strong: color(0x383842, 0xB8BECB),
            text: color(0xF2F2F5, 0x18181B),
            secondary: color(0xA8A8B3, 0x4B4E57),
            subtle: color(0x7C7C87, 0x6E727D),
            muted: color(0x565660, 0x9498A3),
            gold: if light {
                Color32::from_rgb(0xB7, 0x79, 0x1F)
            } else {
                style::GOLD
            },
            success: color(0x34D399, 0x15803D),
            warning: color(0xF59E0B, 0xB45309),
            accent: if light {
                Color32::from_rgb(0x25, 0x63, 0xEB)
            } else {
                style::ACCENT
            },
            accent_hover: color(0x5294FF, 0x1D4ED8),
            on_accent: Color32::WHITE,
            selected: color(0x2B2B33, 0xE4EDFF),
            selected_border: color(0x3E3E4A, 0x93B8FA),
            overlay_bg: if light {
                Color32::from_rgba_premultiplied(248, 249, 251, 244)
            } else {
                Color32::from_rgba_premultiplied(20, 20, 24, 236)
            },
            overlay_border: color(0x2C2C34, 0xD5D9E4),
            danger: color(0xEF4444, 0xDC2626),
            gallery_well: color(0x222227, 0xD8DBE3),
            photo_active_border: color(0xE4E4E7, 0x18181B),
            histogram_well: color(0x101013, 0x18181C),
            chip_bg: color(0x1F1F25, 0xECEEF4),
            chip_selected_bg: color(0x1E2B42, 0xE2ECFF),
            chip_selected_border: color(0x3B63A8, 0x7CA7F8),
        }
    }

    pub fn toggle(self, ctx: &egui::Context) {
        style::theme(ctx, self.light);
        if let Err(err) = style::save_theme(self.light) {
            if is_en() {
                eprintln!("Failed to save theme preference; theme may not persist on next launch: {err}");
            } else {
                eprintln!("无法保存主题偏好，下次启动可能无法恢复当前主题：{err}");
            }
        }
        ctx.request_repaint();
    }

    pub fn modal(self, id: Id) -> egui::Modal {
        self.modal_with_margin(id, 0)
    }

    pub fn dialog(self, id: Id) -> egui::Modal {
        self.modal_with_margin(id, 16)
    }

    fn modal_with_margin(self, id: Id, margin: i8) -> egui::Modal {
        egui::Modal::new(id)
            .backdrop_color(Color32::from_black_alpha(if self.light { 96 } else { 172 }))
            .frame(
                egui::Frame::new()
                    .inner_margin(margin)
                    .fill(self.panel)
                    .stroke((1., self.line))
                    .corner_radius(style::R_LG)
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 18],
                        blur: 40,
                        spread: 0,
                        color: Color32::from_black_alpha(if self.light { 44 } else { 112 }),
                    }),
            )
    }

    pub fn popup(self, ui: &mut Ui) {
        let style = ui.style_mut();
        style.spacing.menu_margin = egui::Margin::symmetric(0, 4);
        style.visuals.window_fill = self.panel;
        style.visuals.window_stroke = (1., self.line).into();
        style.visuals.menu_corner_radius = style::R_MD.into();
    }

    #[track_caller]
    pub fn button(
        self,
        ui: &Ui,
        r: Rect,
        label: &str,
        primary: bool,
        radius: u8,
        enabled: bool,
    ) -> Response {
        let active = enabled && ui.is_enabled();
        let id = crate::widgets::scoped_button_id(ui, None);
        let response = target_with_id(ui, id, r, label, active);
        let hot = response.hovered() && active;
        let down = response.is_pointer_button_down_on() && active;
        let (bg, hot_bg, fg, stroke_color) = if !active {
            let bg = if self.light {
                Color32::from_rgb(0xEC, 0xED, 0xF0)
            } else {
                Color32::from_rgb(0x20, 0x20, 0x25)
            };
            let fg = if !ui.is_enabled() {
                self.text
            } else {
                self.muted
            };
            let border = if self.light {
                Some(self.line_subtle)
            } else {
                None
            };
            (bg, bg, fg, border)
        } else if primary {
            (self.accent, self.accent_hover, self.on_accent, None)
        } else {
            let border = if self.light {
                Some(self.line_subtle)
            } else {
                None
            };
            (self.raised, self.hover, self.text, border)
        };
        let hover = if active {
            crate::widgets::animate_bool(ui.ctx(), response.id.with("hover"), hot, 0.1)
        } else {
            0.
        };
        let mut fill = bg.lerp_to_gamma(hot_bg, hover);
        if down {
            fill = fill.lerp_to_gamma(self.pressed, if primary { 0.25 } else { 0.85 });
        }
        let painter = ui.painter();
        if let Some(border) = stroke_color {
            painter.rect(r, radius, fill, (1., border), StrokeKind::Inside);
        } else {
            painter.rect_filled(r, radius, fill);
        }
        if active && primary {
            let r_px = f32::from(radius);
            if r.width() > 2.0 * r_px {
                painter.line_segment(
                    [
                        egui::pos2(r.left() + r_px, r.top() + 0.5),
                        egui::pos2(r.right() - r_px, r.top() + 0.5),
                    ],
                    (1.0, Color32::from_white_alpha(38)),
                );
            }
        }
        let display_label = tr_str(label);
        let font_size = crate::widgets::button_metrics(r.height()).0;
        let font = if primary {
            style::medium_font(ui.ctx(), font_size)
        } else {
            FontId::proportional(font_size)
        };
        painter.text(
            r.center(),
            Align2::CENTER_CENTER,
            display_label.as_ref(),
            font,
            fg,
        );
        if active && response.clicked() {
            crate::trace::ui_trigger("button", label, if primary { "primary" } else { "secondary" });
        }
        response
    }

    #[track_caller]
    pub fn icon_button(self, ui: &Ui, r: Rect, name: &str, title: &str) -> Response {
        let title_t = tr_str(title);
        let id = crate::widgets::scoped_button_id(ui, None);
        let response = target_with_id(ui, id, r, title, ui.is_enabled()).on_hover_text(title_t.as_ref());
        let active = ui.is_enabled();
        let hot = active && response.hovered();
        let (bg, hot_bg) = if r.width() == 26. {
            (self.raised, self.hover)
        } else if r.width() > 16. {
            (Color32::TRANSPARENT, self.raised)
        } else {
            (Color32::TRANSPARENT, Color32::TRANSPARENT)
        };
        let hover = crate::widgets::animate_bool(ui.ctx(), response.id.with("hover"), hot, 0.1);
        let disabled_bg = if r.width() == 26. {
            if self.light {
                Color32::from_rgb(0xEC, 0xED, 0xF0)
            } else {
                Color32::from_rgb(0x20, 0x20, 0x23)
            }
        } else {
            Color32::TRANSPARENT
        };
        ui.painter().rect_filled(
            r,
            4,
            if active {
                bg.lerp_to_gamma(hot_bg, hover)
            } else {
                disabled_bg
            },
        );
        let (color, hot_color) = match name {
            "check" => (self.success, self.success),
            "trash-2" => (self.secondary, self.danger),
            "x" => (self.subtle, self.text),
            _ => (self.secondary, self.text),
        };
        let color = color.lerp_to_gamma(hot_color, hover);
        let color = if active { color } else { self.text };
        icon(
            ui,
            r.center(),
            name,
            crate::widgets::button_metrics(r.height()).1,
            color,
        );
        if active && response.clicked() {
            crate::trace::ui_trigger("icon_button", title, name);
        }
        response
    }

    pub fn input(
        self,
        ui: &mut Ui,
        r: Rect,
        id: Id,
        value: &mut String,
        hint: &str,
        mono: bool,
    ) -> Response {
        let (radius, padding) = if mono {
            (style::R_SM, 11)
        } else if r.height() == 36. {
            (style::R_MD, 13)
        } else {
            (style::R_SM, 9)
        };
        ui.painter().rect_filled(
            r,
            radius,
            if ui.is_enabled() {
                self.inset
            } else {
                self.raised
            },
        );
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
        child.spacing_mut().interact_size.y = r.height();
        let size = crate::widgets::button_metrics(r.height()).0;
        let edit = egui::TextEdit::singleline(value)
            .id(id)
            .frame(false)
            .margin(egui::Margin::symmetric(padding, 0))
            .min_size(r.size())
            .desired_width(f32::INFINITY)
            .vertical_align(egui::Align::Center)
            .font(if mono {
                FontId::monospace(size)
            } else {
                FontId::proportional(size)
            })
            .text_color(if ui.is_enabled() {
                self.text
            } else {
                self.muted
            })
            .hint_text(
                egui::RichText::new(tr_str(hint).as_ref())
                    .color(self.muted)
                    .size(size),
            );
        let response = child.add(edit);
        if response.has_focus() {
            ui.painter()
                .rect_stroke(r, radius, (1.5, self.accent), StrokeKind::Inside);
        } else if response.hovered() && ui.is_enabled() {
            ui.painter()
                .rect_stroke(r, radius, (1., self.strong), StrokeKind::Inside);
        } else if self.light {
            ui.painter()
                .rect_stroke(r, radius, (1., self.line), StrokeKind::Inside);
        }
        response
    }

    pub fn checkbox(
        self,
        ui: &Ui,
        r: Rect,
        id: Id,
        checked: &mut bool,
        label: &str,
        enabled: bool,
    ) -> Response {
        let active = enabled && ui.is_enabled();
        let response = ui.interact(
            r,
            id,
            if active {
                Sense::click()
            } else {
                Sense::hover()
            },
        );
        let display = tr_str(label);
        response.widget_info(|| {
            egui::WidgetInfo::selected(
                egui::WidgetType::Checkbox,
                active,
                *checked,
                display.as_ref(),
            )
        });
        if active && response.clicked() {
            *checked = !*checked;
            crate::trace::ui_trigger("checkbox", label, if *checked { "on" } else { "off" });
        }
        let box_rect = Rect::from_center_size(
            egui::pos2(r.left() + 7.5, r.center().y),
            vec2(15., 15.),
        );
        let painter = ui.painter();
        if *checked {
            let fill = if !active {
                if !ui.is_enabled() {
                    self.accent
                } else {
                    self.muted
                }
            } else if response.hovered() {
                self.accent_hover
            } else {
                self.accent
            };
            painter.rect_filled(box_rect, style::R_XS, fill);
            let pts = [
                egui::pos2(box_rect.left() + 3.5, box_rect.center().y + 0.3),
                egui::pos2(box_rect.center().x - 1.0, box_rect.bottom() - 4.0),
                egui::pos2(box_rect.right() - 3.2, box_rect.top() + 4.2),
            ];
            painter.line_segment([pts[0], pts[1]], (1.75, self.on_accent));
            painter.line_segment([pts[1], pts[2]], (1.75, self.on_accent));
        } else {
            let fill = if !active {
                self.raised
            } else if response.hovered() {
                self.hover
            } else {
                self.inset
            };
            let stroke = Stroke::new(
                1_f32,
                if active && response.hovered() {
                    self.accent
                } else {
                    self.strong
                },
            );
            painter.rect(box_rect, style::R_XS, fill, stroke, StrokeKind::Inside);
        }
        if response.has_focus() {
            painter.rect_stroke(
                box_rect.expand(1.5),
                style::R_XS,
                (1.5, self.accent),
                StrokeKind::Outside,
            );
        }
        if !display.is_empty() {
            let fg = if !ui.is_enabled() || active {
                self.text
            } else {
                self.muted
            };
            painter.text(
                egui::pos2(box_rect.right() + 7.0, r.center().y),
                Align2::LEFT_CENTER,
                display.as_ref(),
                FontId::proportional(crate::widgets::button_metrics(r.height()).0),
                fg,
            );
        }
        if active {
            response.on_hover_cursor(egui::CursorIcon::PointingHand)
        } else {
            response
        }
    }

    pub fn option_pill(
        self,
        ui: &Ui,
        r: Rect,
        label: &str,
        selected: bool,
        enabled: bool,
    ) -> Response {
        let active = enabled && ui.is_enabled();
        let response = target(ui, r, label, active);
        let hot = active && response.hovered();
        let down = active && response.is_pointer_button_down_on();
        let fill = if !active {
            self.chip_bg
        } else if selected {
            if hot {
                self.chip_selected_bg.lerp_to_gamma(self.hover, 0.2)
            } else {
                self.chip_selected_bg
            }
        } else if down {
            self.pressed
        } else if hot {
            self.hover
        } else {
            self.chip_bg
        };
        let stroke = if selected {
            Stroke::new(1_f32, self.chip_selected_border)
        } else if self.light {
            Stroke::new(1_f32, self.line_subtle)
        } else {
            Stroke::NONE
        };
        ui.painter()
            .rect(r, style::R_SM, fill, stroke, StrokeKind::Inside);
        let display_label = tr_str(label);
        let font_size = crate::widgets::button_metrics(r.height()).0;
        let font = if selected {
            style::medium_font(ui.ctx(), font_size)
        } else {
            FontId::proportional(font_size)
        };
        let fg = if !active {
            if !ui.is_enabled() {
                self.text
            } else {
                self.muted
            }
        } else if selected {
            if self.light {
                self.accent_hover
            } else {
                self.text
            }
        } else if hot {
            self.text
        } else {
            self.secondary
        };
        ui.painter().text(
            r.center(),
            Align2::CENTER_CENTER,
            display_label.as_ref(),
            font,
            fg,
        );
        if active && response.clicked() {
            crate::trace::ui_trigger(
                "option_pill",
                label,
                if selected { "selected" } else { "unselected" },
            );
        }
        response
    }

    pub fn segmented(
        self,
        ui: &Ui,
        r: Rect,
        id: Id,
        labels: &[&str],
        active: &mut usize,
    ) -> bool {
        if labels.is_empty() {
            return false;
        }
        let trough_stroke = if self.light {
            Stroke::new(1_f32, self.line_subtle)
        } else {
            Stroke::NONE
        };
        ui.painter()
            .rect(r, style::R_SM, self.inset, trough_stroke, StrokeKind::Inside);
        let inner = r.shrink(2.0);
        let seg_w = (inner.width() / labels.len() as f32).max(0.0);
        let thumb_radius = style::R_XS;
        let enabled = ui.is_enabled();
        let mut changed = false;
        for (i, &label) in labels.iter().enumerate() {
            let right = if i + 1 == labels.len() {
                inner.right()
            } else {
                inner.left() + (i + 1) as f32 * seg_w
            };
            let seg_rect = Rect::from_min_max(
                egui::pos2(inner.left() + i as f32 * seg_w, inner.top()),
                egui::pos2(right, inner.bottom()),
            );
            let mut resp = ui.interact(
                seg_rect,
                id.with(i),
                if enabled {
                    Sense::click()
                } else {
                    Sense::hover()
                },
            );
            let display = tr_str(label);
            let is_active = *active == i;
            resp.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::WidgetType::Button,
                    enabled,
                    is_active,
                    display.as_ref(),
                )
            });
            if is_active {
                let (thumb_fill, thumb_stroke) = if self.light {
                    (Color32::WHITE, Stroke::new(1_f32, self.line_subtle))
                } else {
                    (Color32::from_rgb(0x2E, 0x2E, 0x36), Stroke::NONE)
                };
                ui.painter().rect(
                    seg_rect,
                    thumb_radius,
                    thumb_fill,
                    thumb_stroke,
                    StrokeKind::Inside,
                );
            } else if enabled && resp.hovered() {
                ui.painter()
                    .rect_filled(seg_rect, thumb_radius, self.hover.gamma_multiply(0.5));
            }
            if resp.has_focus() {
                ui.painter().rect_stroke(
                    seg_rect,
                    thumb_radius,
                    (1.5, self.accent),
                    StrokeKind::Inside,
                );
            }
            let font_size = crate::widgets::button_metrics(seg_rect.height()).0;
            let font = if is_active {
                style::medium_font(ui.ctx(), font_size)
            } else {
                FontId::proportional(font_size)
            };
            let fg = if !enabled || is_active || resp.hovered() {
                self.text
            } else {
                self.secondary
            };
            ui.painter().text(
                seg_rect.center(),
                Align2::CENTER_CENTER,
                display.as_ref(),
                font,
                fg,
            );
            if enabled {
                resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                if resp.clicked() && *active != i {
                    *active = i;
                    changed = true;
                    crate::trace::ui_trigger("segmented", label, "select");
                }
            }
        }
        changed
    }
}

pub(crate) fn rect(origin: Pos2, x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(origin + vec2(x, y), vec2(w, h))
}

pub(crate) fn target(ui: &Ui, r: Rect, label: &str, enabled: bool) -> Response {
    target_with_id(ui, ui.id().with(label), r, label, enabled)
}

fn target_with_id(ui: &Ui, id: Id, r: Rect, label: &str, enabled: bool) -> Response {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let response = ui.interact(r, id, sense);
    let display = tr_str(label);
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Button,
            enabled && ui.is_enabled(),
            display.as_ref(),
        )
    });
    if response.has_focus() {
        ui.painter().rect_stroke(
            r.expand(1.),
            4,
            (1.5, Palette::get(ui.ctx()).accent),
            StrokeKind::Outside,
        );
    }
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

pub(crate) fn icon(ui: &Ui, center: Pos2, name: &str, size: f32, color: Color32) {
    icons::paint(
        ui.painter(),
        Rect::from_center_size(center, vec2(size, size)),
        name,
        color,
    );
}

pub(crate) fn text(ui: &Ui, at: Pos2, label: &str, size: f32, color: Color32) -> Rect {
    ui.painter().text(
        at,
        Align2::LEFT_CENTER,
        tr_str(label).as_ref(),
        FontId::proportional(size),
        color,
    )
}

/// Paint a single line and report whether it was shortened. Composite controls
/// can attach the full text to their existing response when needed.
pub(crate) fn truncate(ui: &Ui, r: Rect, label: &str, font: FontId, color: Color32) -> bool {
    let mut job = egui::text::LayoutJob::simple_singleline(label.into(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(r.width().max(0.));
    let galley = ui.painter().layout_job(job);
    let elided = galley.elided;
    ui.painter_at(r).galley(
        r.left_center() - vec2(0., galley.size().y / 2.),
        galley,
        color,
    );
    elided
}

/// A standalone label exposes its full text to assistive technology even if
/// the rendered line fits. Match egui's Label::truncate tooltip behavior.
pub(crate) fn truncated_label(
    ui: &Ui,
    id: Id,
    r: Rect,
    label: &str,
    font: FontId,
    color: Color32,
) {
    let elided = truncate(ui, r, label, font, color);
    let response = ui.interact(r, id, Sense::hover());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Label, ui.is_enabled(), label));
    if elided {
        response.on_hover_text(label);
    }
}
