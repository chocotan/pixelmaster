//! 项目库、精修、图库和导出共用的颜色、控件和弹层。
use crate::{icons, style};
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
    pub danger: Color32,
}

impl Palette {
    pub fn get(ctx: &egui::Context) -> Self {
        let light = !ctx.style().visuals.dark_mode;
        let color = |dark: u32, bright: u32| {
            let [_, r, g, b] = if light { bright } else { dark }.to_be_bytes();
            Color32::from_rgb(r, g, b)
        };
        Self {
            light,
            stage: if light {
                Color32::from_rgb(232, 233, 234)
            } else {
                style::CANVAS
            },
            base: color(0x171819, 0xf3f4f5),
            inset: color(0x1b1c1e, 0xf7f8f9),
            panel: if light { Color32::WHITE } else { style::PANEL },
            raised: color(0x2b2d30, 0xeff0f1),
            hover: color(0x383b3f, 0xe4e6e8),
            line: if light {
                Color32::from_rgb(229, 230, 231)
            } else {
                style::LINE
            },
            strong: color(0x54585e, 0xd2d6da),
            text: color(0xf2f3f4, 0x191c20),
            secondary: color(0xc9cdd1, 0x373d44),
            subtle: color(0xb2b7bd, 0x555d68),
            muted: color(0xa3a9b0, 0x626a74),
            gold: if light {
                Color32::from_rgb(130, 87, 9)
            } else {
                style::GOLD
            },
            success: color(0x72d6a2, 0x18734a),
            warning: color(0xf3c37b, 0x925005),
            accent: color(0xe3c58a, 0x825709),
            accent_hover: color(0xf0d7a5, 0x704906),
            on_accent: color(0x241e14, 0xffffff),
            selected: color(0x433927, 0xfaf3e4),
            danger: color(0xff9292, 0xb42332),
        }
    }

    pub fn toggle(self, ctx: &egui::Context) {
        style::theme(ctx, self.light);
        if let Err(err) = style::save_theme(self.light) {
            eprintln!("无法保存主题偏好，下次启动可能无法恢复当前主题：{err}");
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
            .backdrop_color(Color32::from_black_alpha(179))
            .frame(
                egui::Frame::new()
                    .inner_margin(margin)
                    .fill(self.panel)
                    .stroke((1., self.strong))
                    .corner_radius(12)
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 20],
                        blur: 44,
                        spread: 0,
                        color: Color32::from_black_alpha(64),
                    }),
            )
    }

    pub fn popup(self, ui: &mut Ui) {
        let style = ui.style_mut();
        style.spacing.menu_margin = egui::Margin::symmetric(0, 4);
        style.visuals.window_fill = self.raised;
        style.visuals.window_stroke = (1., self.strong).into();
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
        let (bg, hot_bg, fg) = if !active {
            let bg = self.raised;
            (bg, bg, self.muted)
        } else if primary {
            (self.accent, self.accent_hover, self.on_accent)
        } else {
            (self.raised, self.hover, self.text)
        };
        let hover = if active {
            crate::widgets::animate_bool(ui.ctx(), response.id.with("hover"), hot, 0.1)
        } else {
            0.
        };
        let painter = ui.painter();
        painter.rect_filled(r, radius, bg.lerp_to_gamma(hot_bg, hover));
        painter.text(
            r.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(crate::widgets::button_metrics(r.height()).0),
            fg,
        );
        response
    }

    pub fn icon_button(self, ui: &Ui, r: Rect, name: &str, title: &str) -> Response {
        let response = target(ui, r, title, ui.is_enabled()).on_hover_text(title);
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
        ui.painter().rect_filled(
            r,
            4,
            if active {
                bg.lerp_to_gamma(hot_bg, hover)
            } else {
                self.raised
            },
        );
        let (color, hot_color) = match name {
            "check" => (self.success, self.success),
            "trash-2" => (self.secondary, self.danger),
            "x" => (self.subtle, self.text),
            _ => (self.secondary, self.text),
        };
        let color = color.lerp_to_gamma(hot_color, hover);
        let color = if active { color } else { self.muted };
        icon(
            ui,
            r.center(),
            name,
            crate::widgets::button_metrics(r.height()).1,
            color,
        );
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
            (4, 11)
        } else if r.height() == 36. {
            (8, 13)
        } else {
            (4, 9)
        };
        ui.painter().rect_filled(
            r,
            radius,
            if ui.is_enabled() {
                self.base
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
            .hint_text(egui::RichText::new(hint).color(self.muted).size(size));
        let response = child.add(edit);
        let border = if response.has_focus() {
            self.accent
        } else if response.hovered() {
            self.strong
        } else {
            self.line
        };
        ui.painter()
            .rect_stroke(r, radius, (1., border), StrokeKind::Inside);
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
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled && ui.is_enabled(), label)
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
        label,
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
