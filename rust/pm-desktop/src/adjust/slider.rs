use std::ops::RangeInclusive;

use super::widgets::*;
use crate::{
    i18n::{tr, tr_str},
    style,
};
use egui::{
    self, emath::GuiRounding, pos2, vec2, Align2, Color32, CursorIcon, FontId, Key, Rect, Sense, Ui,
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
        | "亮度上限" | "颜色容差" | "羽化" | "密度" | "预设强度" => "%",
        _ => "",
    };
    ResetSlider {
        unit,
        ..Default::default()
    }
    .show(ui, label, value, range, default, digits)
}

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
        // High-density 29px slider row: 16px top label/readout row + 13px track row.
        let (id, rect) = ui.allocate_space(vec2(ui.available_width(), 29.));
        let editor = id.with("input");
        let editing =
            !self.read_only && ui.memory(|m| m.has_focus(editor) || m.had_focus_last_frame(editor));
        let top = rect.with_max_y(rect.top() + 16.);
        let track = rect.with_min_y(top.bottom()).with_max_y(rect.bottom());
        let sense = if self.read_only {
            Sense::hover()
        } else {
            Sense::click_and_drag()
        };
        let display_label = tr_str(label);
        let (base_label, polarity_hint) = display_label
            .split_once(" · ")
            .map_or((display_label.as_ref(), None), |(base, hint)| (base, Some(hint)));
        let bar = ui.interact(track, id.with("bar"), sense);
        let bar = if self.read_only {
            bar.on_hover_text(tr("正在应用工具更改，请稍候"))
        } else {
            let bar = bar.on_hover_cursor(CursorIcon::PointingHand);
            if let Some(hint) = polarity_hint {
                bar.on_hover_text(hint)
            } else {
                bar
            }
        };
        bar.widget_info(|| {
            egui::WidgetInfo::slider(
                !self.read_only && ui.is_enabled(),
                display(*value) as f64,
                display_label.as_ref(),
            )
        });

        let mut next = *value;
        let mut defer_commit = false;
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
                    let on_thumb = (x - pos(display(*value)) * thumb_span).abs() <= 5.5;
                    if !on_thumb {
                        next = snap(min + (max - min) * (x / thumb_span).clamp(0., 1.));
                        state.anchor = next;
                        // Defer commit briefly on an instant track click so a double-click reset
                        // coalesces cleanly without recording a stray intermediate undo step.
                        if !bar.is_pointer_button_down_on() {
                            defer_commit = true;
                        }
                    }
                }
                ui.data_mut(|d| d.insert_temp(bar.id, state));
            }
        }
        if !bar.is_pointer_button_down_on() {
            ui.data_mut(|d| d.remove::<DragState>(bar.id));
        }
        if !self.read_only && bar.has_focus() && ui.is_rect_visible(track) {
            if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Escape)) {
                ui.memory_mut(|m| m.surrender_focus(bar.id));
            } else {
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
                let before_keys = next;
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
                if next != before_keys {
                    defer_commit = true;
                }
            }
        }

        let palette = Palette::get(ui.ctx());
        let field = top.with_min_x(top.right() - 64.);
        let reset_rect =
            Rect::from_center_size(field.left_center() - vec2(10., 0.), vec2(16., 16.));
        let label_font = if modified {
            style::medium_font(ui.ctx(), 12.)
        } else {
            FontId::proportional(12.)
        };
        let hint_font = FontId::proportional(10.);
        let mut title = top.with_max_x(reset_rect.left());
        let base_width = ui
            .painter()
            .layout_no_wrap(base_label.to_owned(), label_font.clone(), palette.text)
            .size()
            .x;
        let hint_width = polarity_hint.map_or(0., |hint| {
            4. + ui
                .painter()
                .layout_no_wrap(hint.to_owned(), hint_font.clone(), palette.muted)
                .size()
                .x
        });
        if let Some(details) = self.details_rect {
            let text_width = base_width + hint_width;
            let x = (title.left() + text_width + 2.).min(title.right() - 18.);
            title = title.with_max_x(x);
            *details = Rect::from_center_size(title.right_center() + vec2(9., 0.), vec2(16., 16.));
        }
        let label_response = button_enabled(ui, title, id.with("label"), base_label, !self.read_only);
        let label_response = if let Some(hint) = polarity_hint {
            label_response.on_hover_text(format!("{base_label} · {hint}"))
        } else {
            label_response
        };

        let mut reset = bar.double_clicked() || label_response.double_clicked();
        let mut scrubbing = false;
        let readout_font = FontId::monospace(11.5);

        if editing {
            let formatted = format!(
                "{:.*}",
                digits,
                (display(next) * scale).round() / scale + 0.
            );
            let mut draft = ui
                .data_mut(|d| d.remove_temp::<String>(editor))
                .unwrap_or(formatted);
            box_fill(ui, field, palette.panel, palette.accent);
            let mut child = ui.new_child(egui::UiBuilder::new().max_rect(field));
            let input = child.add(
                egui::TextEdit::singleline(&mut draft)
                    .id(editor)
                    .font(readout_font.clone())
                    .text_color(palette.text)
                    .frame(false)
                    .margin(egui::Margin::symmetric(3, 0))
                    .min_size(field.size())
                    .horizontal_align(egui::Align::RIGHT)
                    .vertical_align(egui::Align::Center),
            );
            let escaped = ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Escape));
            if escaped {
                ui.memory_mut(|m| m.surrender_focus(editor));
            } else if input.has_focus() && !reset {
                ui.data_mut(|d| d.insert_temp(editor, draft));
            } else if ui.is_enabled() {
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
            let readout = ui.interact(
                field,
                id.with("number"),
                if self.read_only {
                    Sense::hover()
                } else {
                    Sense::click_and_drag()
                },
            );
            let readout = if self.read_only {
                readout
            } else {
                readout.on_hover_cursor(CursorIcon::ResizeHorizontal)
            };
            readout.widget_info(|| {
                egui::WidgetInfo::labeled(
                    egui::WidgetType::DragValue,
                    !self.read_only && ui.is_enabled(),
                    base_label,
                )
            });

            // Horizontal drag scrubbing on the numeric readout.
            if !self.read_only && (readout.drag_started() || readout.dragged() || readout.drag_stopped()) {
                let prev_scrub = ui.data(|d| d.get_temp::<DragState>(readout.id));
                if ui.input(|i| i.key_pressed(Key::Escape)) {
                    let mut state = prev_scrub.unwrap_or(DragState {
                        start: *value,
                        anchor: display(*value),
                        pointer_x: 0.,
                        fine: false,
                        cancelled: false,
                    });
                    next = state.start;
                    state.cancelled = true;
                    ui.data_mut(|d| d.insert_temp(readout.id, state));
                } else if let Some(pointer) = ui.input(crate::widgets::gesture_position) {
                    let fine = ui.input(|i| i.modifiers.shift);
                    let mut state = prev_scrub.unwrap_or(DragState {
                        start: *value,
                        anchor: display(*value),
                        pointer_x: pointer.x,
                        fine,
                        cancelled: false,
                    });
                    if !state.cancelled && prev_scrub.is_some() {
                        if fine != state.fine {
                            state.anchor = display(*value);
                            state.pointer_x = pointer.x;
                            state.fine = fine;
                        } else {
                            let speed = if state.fine { 0.1 } else { 1.0 };
                            next = snap(
                                state.anchor
                                    + (pointer.x - state.pointer_x) * (max - min) / 160.0 * speed,
                            );
                        }
                    }
                    scrubbing = true;
                    ui.data_mut(|d| d.insert_temp(readout.id, state));
                }
            }
            if !readout.is_pointer_button_down_on() {
                ui.data_mut(|d| d.remove::<DragState>(readout.id));
            }

            let formatted = format!(
                "{:.*}",
                digits,
                (display(next) * scale).round() / scale + 0.
            );
            let number = format!("{formatted}{}", self.unit);
            let number_hot =
                !self.read_only && (readout.hovered() || readout.has_focus() || scrubbing);
            if number_hot {
                ui.painter().rect_filled(field, style::R_XS, palette.raised);
            }
            ui.painter().text(
                field.right_center() - vec2(2., 0.),
                Align2::RIGHT_CENTER,
                number,
                readout_font,
                if !ui.is_enabled() {
                    palette.muted
                } else if modified || number_hot {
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

        let hovered = ui.is_enabled() && (ui.rect_contains_pointer(rect) || bar.dragged() || scrubbing);
        if modified && ui.is_enabled() && !self.read_only {
            reset |= reset_button(ui, reset_rect, id.with("reset"), label, !hovered);
        }

        if reset && !self.read_only {
            defer_commit = false;
            ui.data_mut(|d| d.remove::<std::time::Instant>(egui::Id::new("slider-defer-commit")));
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
            let painter = ui.painter().with_clip_rect(title);
            painter.text(
                top.left_center(),
                Align2::LEFT_CENTER,
                base_label,
                label_font,
                if !ui.is_enabled() {
                    palette.muted
                } else if modified || hovered {
                    palette.text
                } else {
                    palette.secondary
                },
            );
            if let Some(hint) = polarity_hint {
                let hint_x = top.left() + base_width + 4.;
                if hint_x + 12. < title.right() {
                    painter.text(
                        pos2(hint_x, top.center().y + 0.5),
                        Align2::LEFT_CENTER,
                        hint,
                        hint_font,
                        if !ui.is_enabled() {
                            palette.muted.gamma_multiply(0.75)
                        } else if hovered || bar.dragged() {
                            palette.subtle
                        } else {
                            palette.muted
                        },
                    );
                }
            }
            draw_track(
                ui,
                track,
                pos(display(next)),
                pos(0.),
                self.colors,
                bar.hovered() || bar.dragged() || bar.has_focus() || scrubbing,
                bar.has_focus(),
                modified,
            );
        }
        if self.read_only || !ui.is_enabled() || !next.is_finite() || next == *value {
            return false;
        }
        let changed_at = std::time::Instant::now();
        crate::trace::ui_slider(label, next, reset);
        // The workspace commits pointer-down changes together on release, and coalesces
        // keyboard nudges / quick track clicks via `slider-defer-commit`.
        *value = next;
        ui.data_mut(|d| {
            d.insert_temp(egui::Id::new("parameter-change"), changed_at);
            if defer_commit {
                d.insert_temp(egui::Id::new("slider-defer-commit"), changed_at);
            } else {
                d.remove::<std::time::Instant>(egui::Id::new("slider-defer-commit"));
            }
        });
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
    focused: bool,
    modified: bool,
) {
    let palette = Palette::get(ui.ctx());
    let painter = ui.painter();
    let y = rect.center().y.floor();
    let span = (rect.width() - 10.).max(1.);
    let x_pos = |u: f32| rect.left() + 5. + u * span;
    let line = Rect::from_center_size(pos2(rect.center().x, y), vec2(rect.width(), 2.0));
    let has_center_zero = (0.05..0.95).contains(&zero);

    let rail_color = if palette.light {
        Color32::from_rgb(0xD4, 0xD7, 0xE0)
    } else {
        Color32::from_rgb(0x2C, 0x2C, 0x33)
    };
    let active_bar_color = if palette.light {
        Color32::from_rgb(0x27, 0x27, 0x2A)
    } else {
        Color32::from_rgb(0xE2, 0xE4, 0xEC)
    };
    let tick_color = if palette.light {
        Color32::from_rgb(0x9E, 0xA2, 0xAE)
    } else {
        Color32::from_rgb(0x52, 0x52, 0x5B)
    };

    if colors.len() >= 2 {
        let mut mesh = egui::Mesh::default();
        for (i, &color) in colors.iter().enumerate() {
            let cx = rect.left() + (i as f32 / (colors.len() - 1) as f32) * rect.width();
            mesh.colored_vertex(pos2(cx, line.top()), rgb(color));
            mesh.colored_vertex(pos2(cx, line.bottom()), rgb(color));
            if i > 0 {
                let n = i as u32 * 2;
                mesh.add_triangle(n - 2, n - 1, n);
                mesh.add_triangle(n, n - 1, n + 1);
            }
        }
        painter.add(mesh);
        if has_center_zero {
            let zx = x_pos(zero).round();
            painter.vline(zx, (y - 3.0)..=(y + 3.0), (1.0, tick_color));
        }
    } else {
        painter.rect_filled(line, 1., rail_color);
        if has_center_zero {
            let zx = x_pos(zero).round();
            painter.vline(
                zx,
                (y - 3.0)..=(y + 3.0),
                (1.0, if active { active_bar_color } else { tick_color }),
            );
        }
        if (t - zero).abs() > 1e-4 {
            let x0 = x_pos(t.min(zero));
            let x1 = x_pos(t.max(zero));
            painter.rect_filled(
                line.with_min_x(x0).with_max_x(x1),
                1.,
                active_bar_color,
            );
        }
    }

    let thumb = pos2(x_pos(t), y).round_to_pixels(painter.pixels_per_point());
    let engaged = active || modified;
    let radius = if engaged { 5.2 } else { 4.5 };
    let thumb_fill = if engaged {
        if palette.light {
            Color32::from_rgb(0x18, 0x18, 0x1B)
        } else {
            Color32::from_rgb(0xF8, 0xF8, 0xFA)
        }
    } else if palette.light {
        Color32::from_rgb(0x71, 0x71, 0x7A)
    } else {
        Color32::from_rgb(0x8E, 0x8E, 0x98)
    };
    let rim = if palette.light {
        Color32::WHITE
    } else {
        Color32::from_rgb(0x12, 0x12, 0x15)
    };
    if focused {
        painter.circle_stroke(thumb, 8.2, (1.5, palette.accent));
    } else if active {
        let halo = if palette.light {
            Color32::from_rgba_premultiplied(24, 24, 27, 18)
        } else {
            Color32::from_rgba_premultiplied(248, 248, 250, 22)
        };
        painter.circle_filled(thumb, 7.5, halo);
    }
    painter.circle(thumb, radius, thumb_fill, (1.0, rim));
}
