use std::ops::RangeInclusive;

use super::widgets::*;
use egui::{
    self, emath::GuiRounding, pos2, vec2, Align2, CursorIcon, FontId, Key, Rect, Sense, Ui,
};

pub fn slider(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    default: f32,
    digits: usize,
) -> bool {
    let unit = match label {
        "曝光" | "最大曝光范围" => " EV",
        "压力" | "速率" | "硬度" | "不透明度" | "预览不透明度" | "蒙版不透明度" | "亮度下限"
        | "亮度上限" | "颜色容差" | "羽化" | "密度" => "%",
        _ => "",
    };
    ResetSlider {
        unit,
        ..Default::default()
    }
    .show(ui, label, value, range, default, digits)
}

// Original comparison is read-only, not a change in feature availability.
pub(crate) fn beauty_slider(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    default: f32,
    read_only: bool,
    details_rect: Option<&mut Rect>,
) -> bool {
    beauty_slider_colored(
        ui,
        label,
        value,
        range,
        default,
        &[],
        read_only,
        details_rect,
    )
}

pub(crate) fn beauty_slider_colored(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    default: f32,
    colors: &[u32],
    read_only: bool,
    details_rect: Option<&mut Rect>,
) -> bool {
    ResetSlider {
        colors,
        read_only,
        details_rect,
        ..Default::default()
    }
    .show(ui, label, value, range, default, 0)
}

pub(crate) fn skin_texture_slider(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    read_only: bool,
    modified: bool,
    reset: &mut bool,
) -> bool {
    ResetSlider {
        read_only,
        page_step: Some(10.),
        reset_state: Some((modified, reset)),
        ..Default::default()
    }
    .show(ui, label, value, range, 0., 0)
}

#[derive(Default)]
pub(super) struct ResetSlider<'a> {
    pub colors: &'a [u32],
    pub unit: &'a str,
    pub as_shot: Option<f32>,
    pub step: Option<f32>,
    pub page_step: Option<f32>,
    pub reset_state: Option<(bool, &'a mut bool)>,
    pub read_only: bool,
    pub details_rect: Option<&'a mut Rect>,
}

#[derive(Clone, Copy)]
struct DragState {
    start: f32,
    anchor: f32,
    pointer_x: f32,
    fine: bool,
    cancelled: bool,
}

impl ResetSlider<'_> {
    pub(super) fn show(
        self,
        ui: &mut Ui,
        label: &str,
        value: &mut f32,
        range: RangeInclusive<f32>,
        default: f32,
        digits: usize,
    ) -> bool {
        let (min, max) = (*range.start(), *range.end());
        let scale = 10_f32.powi(digits as i32);
        let step = self.step.unwrap_or(1. / scale);
        // Zero is the engine's unmodified RAW white balance, not the displayed kelvin.
        let display = |v| {
            if v == 0. {
                self.as_shot.unwrap_or(v)
            } else {
                v
            }
        };
        let pos = |v: f32| ((v - min) / (max - min).max(1e-6)).clamp(0., 1.);
        let modified = self.reset_state.as_ref().map_or_else(
            || (*value - default).abs() > (0.25 / scale).max(1e-4),
            |state| state.0,
        );
        // Keep the reset slot and the track fixed across edits, including zero crossings.
        let (id, rect) = ui.allocate_space(vec2(ui.available_width(), 38.));
        let editor = id.with("input");
        let editing =
            !self.read_only && ui.memory(|m| m.has_focus(editor) || m.had_focus_last_frame(editor));
        let top = rect.with_max_y(rect.top() + 20.);
        let track = rect.with_min_y(top.bottom()).with_max_y(rect.bottom() - 2.);
        let sense = if self.read_only {
            Sense::hover()
        } else {
            Sense::click_and_drag()
        };
        let bar = ui.interact(track, id.with("bar"), sense);
        let bar = if self.read_only {
            bar.on_hover_text("原图对比中，参数只读")
        } else {
            bar.on_hover_cursor(CursorIcon::PointingHand).on_hover_text(
                "点击轨道或拖动调整；Shift 精细拖动；方向键步进；点击数值输入；双击复位",
            )
        };
        bar.widget_info(|| {
            egui::WidgetInfo::slider(
                !self.read_only && ui.is_enabled(),
                display(*value) as f64,
                label,
            )
        });

        let mut next = *value;
        if label == "曝光"
            && !self.read_only
            && ui.is_enabled()
            && ui.is_rect_visible(track)
            && !ui.ctx().wants_keyboard_input()
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::E))
        {
            bar.request_focus();
        }
        let thumb_span = (rect.width() - 10.).max(1.);
        let snap = |v: f32| (min + ((v - min) / step).round() * step).clamp(min, max);
        if !self.read_only
            && (bar.is_pointer_button_down_on() || bar.clicked() || bar.drag_stopped())
        {
            let previous = ui.data(|d| d.get_temp::<DragState>(bar.id));
            if ui.input(|i| i.key_pressed(Key::Escape)) {
                let mut state = previous.unwrap_or(DragState {
                    start: *value,
                    anchor: display(*value),
                    pointer_x: 0.,
                    fine: false,
                    cancelled: false,
                });
                next = state.start;
                state.cancelled = true;
                ui.data_mut(|d| d.insert_temp(bar.id, state));
            } else if let Some(pointer) = ui.input(crate::widgets::gesture_position) {
                let fine = ui.input(|i| i.modifiers.shift);
                let mut state = previous.unwrap_or(DragState {
                    start: *value,
                    anchor: display(*value),
                    pointer_x: pointer.x,
                    fine,
                    cancelled: false,
                });
                if state.cancelled {
                    // Keep the cancelled gesture inert until pointer-up.
                } else if previous.is_some() {
                    if fine != state.fine {
                        // Re-anchor before changing speed so pressing Shift never jumps.
                        state.anchor = display(*value);
                        state.pointer_x = pointer.x;
                        state.fine = fine;
                    } else {
                        // Use unsmoothed subpixel pointer coordinates for precise trackpads.
                        let speed = if state.fine { 0.1 } else { 1. };
                        next = snap(
                            state.anchor
                                + (pointer.x - state.pointer_x) * (max - min) / thumb_span * speed,
                        );
                    }
                } else {
                    let x = pointer.x - rect.left() - 5.;
                    let on_thumb = (x - pos(display(*value)) * thumb_span).abs() <= 5.;
                    if !on_thumb {
                        next = snap(min + (max - min) * (x / thumb_span).clamp(0., 1.));
                        state.anchor = next;
                    }
                }
                ui.data_mut(|d| d.insert_temp(bar.id, state));
            }
            if bar.clicked() || bar.drag_started() {
                bar.request_focus();
            }
        }
        if !bar.is_pointer_button_down_on() {
            ui.data_mut(|d| d.remove::<DragState>(bar.id));
        }
        if !self.read_only && bar.has_focus() {
            ui.memory_mut(|m| {
                m.set_focus_lock_filter(
                    bar.id,
                    egui::EventFilter {
                        horizontal_arrows: true,
                        vertical_arrows: true,
                        ..Default::default()
                    },
                )
            });
            ui.input_mut(|i| {
                let page = self.page_step.unwrap_or((max - min) * 0.1).max(step);
                // One frame can contain several steps, including a direction change.
                i.events.retain(|event| {
                    let egui::Event::Key {
                        key,
                        pressed: true,
                        modifiers,
                        ..
                    } = event
                    else {
                        return true;
                    };
                    if !modifiers.matches_logically(egui::Modifiers::NONE) {
                        return true;
                    }
                    let current = display(next);
                    let v = match key {
                        Key::Home => min,
                        Key::End => max,
                        Key::ArrowLeft | Key::ArrowDown => current - step,
                        Key::ArrowRight | Key::ArrowUp => current + step,
                        Key::PageUp => current + page,
                        Key::PageDown => current - page,
                        _ => return true,
                    };
                    next = ((v * scale).round() / scale).clamp(min, max);
                    false
                });
            });
        }

        let palette = Palette::get(ui.ctx());
        let hovered = ui.is_enabled() && (ui.rect_contains_pointer(rect) || bar.dragged());
        let strong_text = modified;
        let formatted = format!(
            "{:.*}",
            digits,
            (display(next) * scale).round() / scale + 0.
        );
        let number = format!("{formatted}{}", self.unit);
        let font = FontId::monospace(12.);
        let field = top.with_min_x(top.right() - 68.);
        let reset_rect =
            Rect::from_center_size(field.left_center() - vec2(12., 0.), vec2(20., 20.));
        let label_font = FontId::proportional(13.);
        let mut title = top.with_max_x(reset_rect.left());
        if let Some(details) = self.details_rect {
            let text_width = ui
                .painter()
                .layout_no_wrap(label.to_owned(), label_font.clone(), palette.text)
                .size()
                .x;
            let x = (title.left() + text_width + 2.).min(title.right() - 20.);
            title = title.with_max_x(x);
            *details = Rect::from_center_size(title.right_center() + vec2(10., 0.), vec2(20., 20.));
        }
        let label_response = button_enabled(ui, title, id.with("label"), label, !self.read_only)
            .on_hover_text("双击滑块或名称重置为默认值");
        let mut reset = bar.double_clicked() || label_response.double_clicked();
        if modified && ui.is_enabled() && !self.read_only {
            reset |= reset_button(ui, reset_rect, id.with("reset"), label, !hovered);
        }
        if editing {
            let mut draft = ui
                .data_mut(|d| d.remove_temp::<String>(editor))
                .unwrap_or_default();
            box_fill(ui, field, palette.panel, palette.accent);
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(field));
            let input = child.add(
                egui::TextEdit::singleline(&mut draft)
                    .id(editor)
                    .font(font)
                    .text_color(palette.text)
                    .frame(false)
                    .margin(egui::Margin::symmetric(4, 0))
                    .min_size(field.size())
                    .horizontal_align(egui::Align::RIGHT)
                    .vertical_align(egui::Align::Center),
            );
            reset |= input.double_clicked();
            if input.has_focus() && !reset {
                ui.data_mut(|d| d.insert_temp(editor, draft));
            } else if ui.is_enabled() && !ui.input(|i| i.key_pressed(Key::Escape)) {
                let text = draft.trim().trim_end_matches(self.unit).trim();
                if let Ok(v) = text.parse::<f32>() {
                    // Merely opening the editor must not quantize an imported value.
                    if v.is_finite() && v != (display(*value) * scale).round() / scale {
                        next = ((v * scale).round() / scale).clamp(min, max);
                    }
                }
            }
        } else {
            ui.skip_ahead_auto_ids(1); // Keep following sliders stable while the input child is visible.
            let readout = button_enabled(ui, field, id.with("number"), &number, !self.read_only);
            let number_hot = !self.read_only && (readout.hovered() || readout.has_focus());
            if number_hot {
                ui.painter().rect_filled(field, 4, palette.raised);
            }
            ui.painter().text(
                field.right_center() - vec2(2., 0.),
                Align2::RIGHT_CENTER,
                number,
                font,
                if !ui.is_enabled() {
                    palette.muted
                } else if strong_text || number_hot {
                    palette.text
                } else {
                    palette.subtle
                },
            );
            reset |= readout.double_clicked();
            if !self.read_only && readout.clicked() && !reset {
                use egui::text::{CCursor, CCursorRange};
                let mut state = egui::text_edit::TextEditState::default();
                state.cursor.set_char_range(Some(CCursorRange::two(
                    CCursor::new(0),
                    CCursor::new(formatted.len()),
                )));
                state.store(ui.ctx(), editor);
                ui.data_mut(|d| d.insert_temp(editor, formatted));
                ui.memory_mut(|m| m.request_focus(editor));
            }
        }
        if reset && !self.read_only {
            if let Some((modified, requested)) = self.reset_state {
                *requested = modified && ui.is_enabled();
                // The caller clears this channel's override, even when the displayed value is zero.
                next = *value;
            } else {
                next = default;
            }
            ui.memory_mut(|m| m.surrender_focus(editor));
        }
        if ui.is_rect_visible(rect) {
            ui.painter().with_clip_rect(title).text(
                top.left_center(),
                Align2::LEFT_CENTER,
                label,
                label_font,
                if !ui.is_enabled() {
                    palette.muted
                } else if hovered || strong_text {
                    palette.text
                } else {
                    palette.secondary
                },
            );
            draw_track(
                ui,
                track,
                pos(display(next)),
                pos(0.),
                self.colors,
                bar.hovered() || bar.dragged() || bar.has_focus(),
                modified,
            );
        }
        if self.read_only || !ui.is_enabled() || !next.is_finite() || next == *value {
            return false;
        }
        let changed_at = std::time::Instant::now();
        // The workspace commits pointer-down changes together on release.
        *value = next;
        ui.data_mut(|d| d.insert_temp(egui::Id::new("parameter-change"), changed_at));
        true
    }
}

fn draw_track(
    ui: &Ui,
    rect: Rect,
    t: f32,
    zero: f32,
    colors: &[u32],
    active: bool,
    modified: bool,
) {
    let palette = Palette::get(ui.ctx());
    let painter = ui.painter();
    let y = rect.center().y.floor();
    let line = Rect::from_center_size(pos2(rect.center().x, y), vec2(rect.width(), 2.));
    let x = |t| rect.left() + t * rect.width();
    if colors.len() >= 2 {
        let mut mesh = egui::Mesh::default();
        for (i, &color) in colors.iter().enumerate() {
            let x = x(i as f32 / (colors.len() - 1) as f32);
            mesh.colored_vertex(pos2(x, line.top()), rgb(color));
            mesh.colored_vertex(pos2(x, line.bottom()), rgb(color));
            if i > 0 {
                let n = i as u32 * 2;
                mesh.add_triangle(n - 2, n - 1, n);
                mesh.add_triangle(n, n - 1, n + 1);
            }
        }
        painter.add(mesh);
    } else {
        painter.rect_filled(line, 1, palette.strong);
        if t != zero {
            painter.rect_filled(
                line.with_min_x(x(t.min(zero))).with_max_x(x(t.max(zero))),
                0,
                palette.accent,
            );
        }
    }
    let thumb = pos2(rect.left() + 5. + t * (rect.width() - 10.), y)
        .round_to_pixels(painter.pixels_per_point());
    let rim = if active || modified || (colors.is_empty() && t != zero) {
        palette.accent
    } else {
        palette.subtle
    };
    if active {
        painter.circle_filled(thumb, 8., palette.accent.gamma_multiply(0.22));
    }
    painter.circle(
        thumb,
        if active { 5.5 } else { 4.5 },
        palette.panel,
        (1.4, rim),
    );
}
