//! Direct canvas painter overlay for AI Removal masks, SAM 2 prompt markers,
//! in-flight brush previews, and clickable Passerby bounding boxes.

use super::{AiRemove, ObjectTool, SubMode};
use crate::{i18n::tr, style::ACCENT};
use egui::{pos2, vec2, Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, StrokeKind};

const HERO_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
const NEGATIVE_RED: Color32 = Color32::from_rgb(239, 68, 68);

impl AiRemove {
    pub(super) fn paint_overlay(&self, painter: &Painter, rect: Rect) {
        if self.show_overlay {
            if let Some(tex) = &self.overlay {
                painter.image(
                    tex.id(),
                    rect,
                    Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
            for preview in &self.inflight_previews {
                preview.paint(painter);
            }
        }

        if self.erase_back {
            return;
        }

        match self.mode {
            SubMode::Object if self.object_tool == ObjectTool::Select => {
                if let Some([x0, y0, x1, y1]) = self.box_norm {
                    let b = Rect::from_min_max(
                        rect.lerp_inside(vec2(x0, y0)),
                        rect.lerp_inside(vec2(x1, y1)),
                    );
                    painter.rect_stroke(b, 2.0, Stroke::new(1.5_f32, ACCENT), StrokeKind::Inside);
                }
                for pt in &self.points {
                    let center = rect.lerp_inside(vec2(pt.x, pt.y));
                    let fill = if pt.positive { HERO_GREEN } else { NEGATIVE_RED };
                    painter.circle_filled(center, 6.5, Color32::from_black_alpha(150));
                    painter.circle_filled(center, 5.2, fill);
                    painter.circle_stroke(center, 5.2, Stroke::new(1.5_f32, Color32::WHITE));
                    let sign = if pt.positive { "+" } else { "−" };
                    painter.text(
                        center,
                        Align2::CENTER_CENTER,
                        sign,
                        FontId::proportional(10.0),
                        Color32::WHITE,
                    );
                }
            }
            SubMode::Passerby if self.passerby_scanned && !self.passerby_applied => {
                // Soften candidate outlines while painting so manual brush strokes stay clearly legible.
                let opacity = if self.passerby_edit_mask { 0.50 } else { 1.0 };
                for person in &self.candidates {
                    let b = Rect::from_min_max(
                        rect.lerp_inside(vec2(person.bbox_norm[0], person.bbox_norm[1])),
                        rect.lerp_inside(vec2(person.bbox_norm[2], person.bbox_norm[3])),
                    );
                    let selected = self.selected_ids.contains(&person.id);
                    let hovered =
                        !self.passerby_edit_mask && self.gesture.hovered_person_id == Some(person.id);
                    let base_color = if selected { ACCENT } else { HERO_GREEN };
                    let color = base_color.gamma_multiply(opacity);
                    let width: f32 = if hovered { 2.5 } else if self.passerby_edit_mask { 1.2 } else { 1.6 };
                    let fill_alpha = if hovered {
                        0.14
                    } else if self.passerby_edit_mask {
                        0.02
                    } else {
                        0.05
                    };
                    painter.rect(
                        b,
                        3.0,
                        base_color.gamma_multiply(fill_alpha),
                        Stroke::new(width, color),
                        StrokeKind::Inside,
                    );
                    let tag = format!(
                        "#{} {}",
                        person.id + 1,
                        tr(if selected { "祛除" } else { "保护" })
                    );
                    let text_color = Color32::WHITE.gamma_multiply(opacity);
                    let galley =
                        painter.layout_no_wrap(tag, FontId::proportional(10.0), text_color);
                    let pill_size = galley.size() + vec2(10.0, 4.0);
                    let pill_pos = pos2(
                        b.left().clamp(rect.left(), (rect.right() - pill_size.x).max(rect.left())),
                        (b.top() - pill_size.y - 2.0)
                            .max(rect.top() + 2.0)
                            .min((rect.bottom() - pill_size.y).max(rect.top())),
                    );
                    let pill = Rect::from_min_size(pill_pos, pill_size);
                    painter.rect_filled(pill, 4.0, color);
                    painter.galley(pill.min + vec2(5.0, 2.0), galley, text_color);
                }
            }
            _ => {}
        }
    }
}
