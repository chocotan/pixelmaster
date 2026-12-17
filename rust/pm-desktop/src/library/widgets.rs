//! ProjectHome 和 BatchExportModal 共用的颜色、控件和弹层。
use crate::{icons, style};
use egui::{self, vec2, Align2, Color32, FontId, Id, Pos2, Rect, Response, Sense, StrokeKind, Ui};

pub(crate) use crate::style::ACCENT;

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
    pub accent_hover: Color32,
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
            stage: color(0x121214, 0xe6e6ec),
            base: color(0x111113, 0xebebf1),
            inset: color(0x141416, 0xf4f4f8),
            panel: if light { Color32::WHITE } else { style::PANEL },
            raised: color(0x222228, 0xededf3),
            hover: color(0x2c2c34, 0xe1e1eb),
            line: if light {
                Color32::from_rgb(220, 220, 229)
            } else {
                style::LINE
            },
            strong: color(0x32323a, 0xc8c8d6),
            text: color(0xececef, 0x181820),
            secondary: color(0xb4b4c0, 0x484858),
            subtle: color(0x8e8e98, 0x646476),
            muted: if light {
                Color32::from_rgb(124, 124, 144)
            } else {
                style::MUTED
            },
            gold: color(0xe5a93b, 0xb87c14),
            success: color(0x4ec978, 0x1f9d55),
            warning: color(0xf5b0c0, 0xb81843),
            accent_hover: color(0xff3b6b, 0xd8204f),
        }
    }

    pub fn toggle(self, ctx: &egui::Context) {
        style::theme(ctx, self.light);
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
        let response = target(ui, r, label, enabled);
        let hot = response.hovered() && enabled;
        let (bg, fg) = match (primary, hot) {
            (true, true) => (self.accent_hover, Color32::WHITE),
            (true, false) => (ACCENT, Color32::WHITE),
            (false, true) => (self.hover, self.text),
            (false, false) => (self.raised, self.text),
        };
        let mut painter = ui.painter().clone();
        if !enabled {
            painter.set_opacity(0.4);
        }
        painter.rect_filled(r, radius, bg);
        painter.text(
            r.center(),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(if r.height() < 24. { 11. } else { 12. }),
            fg,
        );
        response
    }

    pub fn icon_button(self, ui: &Ui, r: Rect, name: &str, title: &str) -> Response {
        let response = target(ui, r, title, true).on_hover_text(title);
        let hot = response.hovered();
        let bg = if r.width() == 26. {
            if hot {
                self.hover
            } else {
                self.raised
            }
        } else if hot && r.width() > 16. {
            self.raised
        } else {
            Color32::TRANSPARENT
        };
        ui.painter().rect_filled(r, 4, bg);
        let color = match name {
            "check" => self.success,
            "trash-2" if hot => ACCENT,
            _ if hot => self.text,
            "x" => self.subtle,
            _ => self.secondary,
        };
        icon(
            ui,
            r.center(),
            name,
            if r.width() == 24. || r.width() == 16. {
                16.
            } else {
                14.
            },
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
        ui.painter().rect_filled(r, radius, self.base);
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(r));
        child.spacing_mut().interact_size.y = r.height();
        let edit = egui::TextEdit::singleline(value)
            .id(id)
            .frame(false)
            .margin(egui::Margin::symmetric(padding, 0))
            .min_size(r.size())
            .desired_width(f32::INFINITY)
            .vertical_align(egui::Align::Center)
            .font(if mono {
                FontId::monospace(12.)
            } else {
                FontId::proportional(12.)
            })
            .text_color(self.text)
            .hint_text(egui::RichText::new(hint).color(self.muted).size(12.));
        let response = child.add(edit);
        let border = if response.has_focus() || r.height() == 28. {
            ACCENT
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
            (1.5, ui.visuals().text_color()),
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
