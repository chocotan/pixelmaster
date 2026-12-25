//! 项目库、精修、图库和导出共用的颜色、控件和弹层。
use crate::{
    i18n::{is_en, tr_str},
    icons, style,
};
use egui::{self, vec2, Align2, Color32, FontId, Id, Pos2, Rect, Response, Sense, StrokeKind, Ui};

#[derive(Clone, Copy)]
pub(crate) struct Palette {
    pub light: bool,
    pub stage: Color32,
    pub base: Color32,
    pub inset: Color32,
    pub panel: Color32,
    pub raised: Color32,
    pub hover: Color32,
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
        // Pure neutral charcoal 4-tier darkroom hierarchy (Dark) & crisp neutral studio (Light)
        // with Option A Crimson accent (#E83E6B / #E13260). Exact pre-blended RGB / premultiplied
        // RGBA avoids linear-space alpha gamma-lift on subtle hairlines and dark glass pills.
        Self {
            light,
            stage: if light {
                Color32::from_rgb(0xF4, 0xF4, 0xF6)
            } else {
                style::CANVAS
            },
            base: color(0x18181A, 0xFAFAFB),
            inset: color(0x141416, 0xECEDF0),
            panel: if light { Color32::WHITE } else { style::PANEL },
            raised: color(0x232326, 0xF2F3F6),
            hover: color(0x2B2B2F, 0xE6E7EC),
            line: if light {
                Color32::from_rgb(0xDD, 0xDF, 0xE5)
            } else {
                style::LINE
            },
            line_subtle: color(0x242428, 0xE4E5E9),
            strong: color(0x3A3A40, 0xCACDD6),
            text: color(0xF2F2F4, 0x18181B),
            secondary: color(0xB8B8BE, 0x4E5058),
            subtle: color(0x84848C, 0x70737C),
            muted: color(0x5C5C64, 0x9497A0),
            gold: if light {
                Color32::from_rgb(0xB7, 0x79, 0x1F)
            } else {
                style::GOLD
            },
            success: color(0x34D399, 0x15803D),
            warning: color(0xF59E0B, 0xB45309),
            accent: color(0xE83E6B, 0xE13260),
            accent_hover: color(0xF2517B, 0xCC2652),
            on_accent: Color32::WHITE,
            selected: color(0x2A1920, 0xFDF0F4),
            selected_border: color(0x7A2943, 0xEFA4B8),
            overlay_bg: if light {
                Color32::from_rgba_premultiplied(245, 245, 247, 242)
            } else {
                Color32::from_rgba_premultiplied(24, 24, 27, 232)
            },
            overlay_border: color(0x29292E, 0xE2E3E8),
            danger: color(0xF87171, 0xDC2626),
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
                    .corner_radius(10)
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
        style.visuals.menu_corner_radius = 8.into();
    }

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
        let response = target(ui, r, label, active);
        let hot = response.hovered() && active;
        let (bg, hot_bg, fg, stroke_color) = if !active {
            let bg = if self.light {
                Color32::from_rgb(0xEC, 0xED, 0xF0)
            } else {
                Color32::from_rgb(0x20, 0x20, 0x23)
            };
            let fg = if !ui.is_enabled() {
                self.text
            } else if self.light {
                Color32::from_rgb(0x8A, 0x8C, 0x94)
            } else {
                Color32::from_rgb(0x6E, 0x6E, 0x76)
            };
            let border = if self.light {
                Color32::from_rgb(0xDF, 0xE0, 0xE5)
            } else {
                Color32::from_rgb(0x2C, 0x2C, 0x30)
            };
            (bg, bg, fg, Some(border))
        } else if primary {
            (self.accent, self.accent_hover, self.on_accent, None)
        } else {
            (self.raised, self.hover, self.text, None)
        };
        let hover = if active {
            crate::widgets::animate_bool(ui.ctx(), response.id.with("hover"), hot, 0.1)
        } else {
            0.
        };
        let painter = ui.painter();
        if let Some(border) = stroke_color {
            painter.rect(
                r,
                radius,
                bg.lerp_to_gamma(hot_bg, hover),
                (1., border),
                StrokeKind::Inside,
            );
        } else {
            painter.rect_filled(r, radius, bg.lerp_to_gamma(hot_bg, hover));
        }
        let display_label = tr_str(label);
        painter.text(
            r.center(),
            Align2::CENTER_CENTER,
            display_label.as_ref(),
            FontId::proportional(crate::widgets::button_metrics(r.height()).0),
            fg,
        );
        if active && response.clicked() {
            crate::trace::ui_trigger("button", label, if primary { "primary" } else { "secondary" });
        }
        response
    }

    pub fn icon_button(self, ui: &Ui, r: Rect, name: &str, title: &str) -> Response {
        let title_t = tr_str(title);
        let response = target(ui, r, title, ui.is_enabled()).on_hover_text(title_t.as_ref());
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
            (6, 11)
        } else if r.height() == 36. {
            (8, 13)
        } else {
            (6, 9)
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
                .rect_stroke(r, radius, (1., self.accent), StrokeKind::Inside);
        } else if response.hovered() {
            ui.painter()
                .rect_stroke(r, radius, (1., self.strong), StrokeKind::Inside);
        }
        response
    }
}

pub(crate) fn rect(origin: Pos2, x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(origin + vec2(x, y), vec2(w, h))
}

pub(crate) fn target(ui: &Ui, r: Rect, label: &str, enabled: bool) -> Response {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let response = ui.interact(r, ui.id().with(label), sense);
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

pub(crate) fn truncate(ui: &Ui, r: Rect, label: &str, font: FontId, color: Color32) {
    let mut job = egui::text::LayoutJob::simple_singleline(label.into(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(r.width().max(0.));
    let galley = ui.painter().layout_job(job);
    ui.painter_at(r).galley(
        r.left_center() - vec2(0., galley.size().y / 2.),
        galley,
        color,
    );
}
