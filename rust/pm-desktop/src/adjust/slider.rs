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
    pub id_salt: Option<&'a str>,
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
    down_x: f32,
    fine: bool,
    cancelled: bool,
    moved: bool,
    pending_click_value: Option<f32>,
}

#[derive(Clone, Copy)]
struct PendingTrackClick {
    value: f32,
    commit_at: std::time::Instant,
}

const DOUBLE_CLICK_DISAMBIGUATION_MS: u64 = 240;
const TRACK_DRAG_THRESHOLD_PX: f32 = 2.5;
const THUMB_HIT_RADIUS_PX: f32 = 8.0;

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
        // Persistent ID derived from `ui.id()` + label/salt so conditional sibling widgets never drop drag focus.
        let (_, rect) = ui.allocate_space(vec2(ui.available_width(), 29.));
        let id = ui.make_persistent_id(self.id_salt.unwrap_or(label));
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
        let pending_click_id = bar.id.with("pending-track-click");
        if !self.read_only {
            if let Some(pending) = ui.data(|d| d.get_temp::<PendingTrackClick>(pending_click_id)) {
                if bar.is_pointer_button_down_on() || bar.double_clicked() {
                    // A second click arrived within the double-click window; discard the first
                    // track click so double-clicking to reset never triggers an intermediate edit.
                    ui.data_mut(|d| d.remove::<PendingTrackClick>(pending_click_id));
                } else {
                    let now = std::time::Instant::now();
                    if now >= pending.commit_at {
                        ui.data_mut(|d| d.remove::<PendingTrackClick>(pending_click_id));
                        next = pending.value;
                        defer_commit = true;
                    } else {
                        ui.ctx()
                            .request_repaint_after(pending.commit_at.saturating_duration_since(now));
                    }
                }
            }
        }
        if !self.read_only
            && (bar.is_pointer_button_down_on() || bar.clicked() || bar.drag_stopped())
        {
            let previous = ui.data(|d| d.get_temp::<DragState>(bar.id));
            if ui.input(|i| i.key_pressed(Key::Escape)) {
                let mut state = previous.unwrap_or(DragState {
                    start: *value,
                    anchor: display(*value),
                    pointer_x: 0.,
                    down_x: 0.,
                    fine: false,
                    cancelled: false,
                    moved: true,
                    pending_click_value: None,
                });
                next = state.start;
                state.cancelled = true;
                state.pending_click_value = None;
                ui.data_mut(|d| d.insert_temp(bar.id, state));
            } else if let Some(pointer) = ui.input(crate::widgets::gesture_position) {
                let fine = ui.input(|i| i.modifiers.shift);
                let mut state = previous.unwrap_or(DragState {
                    start: *value,
                    anchor: display(*value),
                    pointer_x: pointer.x,
                    down_x: pointer.x,
                    fine,
                    cancelled: false,
                    moved: true,
                    pending_click_value: None,
                });
                if state.cancelled {
                    // Keep the cancelled gesture inert until pointer-up.
                } else if previous.is_some() {
                    if !state.moved {
                        if (pointer.x - state.down_x).abs() >= TRACK_DRAG_THRESHOLD_PX {
                            state.moved = true;
                            state.pending_click_value = None;
                            let speed = if fine { 0.1 } else { 1. };
                            state.fine = fine;
                            next = snap(
                                state.anchor
                                    + (pointer.x - state.pointer_x) * (max - min) / thumb_span
                                        * speed,
                            );
                        }
                    } else if fine != state.fine {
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
                    let on_thumb =
                        (x - pos(display(*value)) * thumb_span).abs() <= THUMB_HIT_RADIUS_PX;
                    if !on_thumb {
                        let clicked_val = snap(min + (max - min) * (x / thumb_span).clamp(0., 1.));
                        state.anchor = clicked_val;
                        state.moved = false;
                        state.pending_click_value = Some(clicked_val);
                    }
                }
                if !bar.is_pointer_button_down_on() {
                    if let Some(clicked_val) = state.pending_click_value.take() {
                        if !state.cancelled && !state.moved && !bar.double_clicked() {
                            let wait =
                                std::time::Duration::from_millis(DOUBLE_CLICK_DISAMBIGUATION_MS);
                            ui.data_mut(|d| {
                                d.insert_temp(
                                    pending_click_id,
                                    PendingTrackClick {
                                        value: clicked_val,
                                        commit_at: std::time::Instant::now() + wait,
                                    },
                                )
                            });
                            ui.ctx().request_repaint_after(wait);
                        }
                    }
                } else {
                    ui.data_mut(|d| d.insert_temp(bar.id, state));
                }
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
                        down_x: 0.,
                        fine: false,
                        cancelled: false,
                        moved: true,
                        pending_click_value: None,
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
                        down_x: pointer.x,
                        fine,
                        cancelled: false,
                        moved: true,
                        pending_click_value: None,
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
            ui.data_mut(|d| {
                d.remove::<PendingTrackClick>(pending_click_id);
                d.remove::<std::time::Instant>(egui::Id::new("slider-defer-commit"));
            });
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

fn track_line_rect(rect: Rect, y: f32) -> Rect {
    let left = rect.left() + 5.;
    let right = (rect.right() - 5.).max(left + 1.);
    Rect::from_min_max(pos2(left, y - 0.9), pos2(right, y + 0.9))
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
    let line = track_line_rect(rect, y);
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
            let cx = x_pos(i as f32 / (colors.len() - 1) as f32);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn pointer_input(pos: egui::Pos2, pressed_transition: Option<bool>) -> egui::RawInput {
        let mut events = vec![egui::Event::PointerMoved(pos)];
        if let Some(pressed) = pressed_transition {
            events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
        }
        egui::RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(320., 400.))),
            events,
            ..Default::default()
        }
    }

    #[test]
    fn reset_slider_keeps_bar_id_and_drag_focus_across_conditional_siblings() {
        let ctx = egui::Context::default();
        crate::icons::install(&ctx);
        let mut value = 0.0_f32;
        let mut captured_ids = Vec::new();
        let mut track_center = pos2(0., 0.);

        let run_frame = |ctx: &egui::Context,
                         raw: egui::RawInput,
                         value: &mut f32,
                         captured_ids: &mut Vec<egui::Id>,
                         track_center: &mut egui::Pos2| {
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    // Simulate a conditional header spinner / sibling reset button before `push_id`
                    // that appears whenever the value becomes non-default.
                    if value.abs() > 1e-4 {
                        let _ = ui.button("Conditional Header Reset");
                    }
                    ui.push_id("tone-section", |ui| {
                        // Also insert a conditional positional widget inside the same scope.
                        if value.abs() > 1e-4 {
                            let id = ui.next_auto_id();
                            ui.skip_ahead_auto_ids(1);
                            let _ = ui.interact(
                                Rect::from_min_size(pos2(0., 0.), vec2(10., 10.)),
                                id,
                                Sense::click(),
                            );
                        }
                        let before_top = ui.cursor().top();
                        let bar_id = ui.make_persistent_id("曝光").with("bar");
                        captured_ids.push(bar_id);
                        slider(ui, "曝光", value, -5.0..=5.0, 0.0, 2);
                        let rect = Rect::from_min_size(
                            pos2(ui.min_rect().left(), before_top + 21.),
                            vec2(ui.min_rect().width(), 17.),
                        );
                        *track_center = rect.center();
                    });
                });
            });
        };

        // Frame 0: initial layout at default 0.0 (no conditional siblings).
        run_frame(
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(320., 400.))),
                ..Default::default()
            },
            &mut value,
            &mut captured_ids,
            &mut track_center,
        );
        assert_eq!(value, 0.0);

        // Frame 1: press on thumb at center, then drag right -> value becomes positive, triggering siblings next frame.
        let p1 = pos2(track_center.x, track_center.y);
        run_frame(
            &ctx,
            pointer_input(p1, Some(true)),
            &mut value,
            &mut captured_ids,
            &mut track_center,
        );
        let p1b = pos2(track_center.x + 25., track_center.y);
        run_frame(
            &ctx,
            pointer_input(p1b, None),
            &mut value,
            &mut captured_ids,
            &mut track_center,
        );
        assert!(value > 0.0, "expected positive value after drag, got {value}");
        let after_press = value;
        assert!(ctx.data(|d| d.get_temp::<DragState>(captured_ids[0]).is_some()));

        // Frame 2: conditional siblings are now inserted! Drag further right -> DragState & bar.id stay intact.
        let p2 = pos2(track_center.x + 65., track_center.y);
        run_frame(
            &ctx,
            pointer_input(p2, None),
            &mut value,
            &mut captured_ids,
            &mut track_center,
        );
        assert_eq!(captured_ids[0], *captured_ids.last().unwrap());
        assert!(
            value > after_press,
            "drag focus lost after conditional sibling appeared: {after_press} -> {value}"
        );
        assert!(ctx.data(|d| d.get_temp::<DragState>(captured_ids[0]).is_some()));

        // Frame 3: drag back to 0.0 (default) so conditional siblings disappear on next frame.
        let p3 = pos2(track_center.x, track_center.y);
        run_frame(
            &ctx,
            pointer_input(p3, None),
            &mut value,
            &mut captured_ids,
            &mut track_center,
        );

        // Frame 4: drag further left into negative values -> must keep DragState seamlessly!
        let p4 = pos2(track_center.x - 50., track_center.y);
        run_frame(
            &ctx,
            pointer_input(p4, None),
            &mut value,
            &mut captured_ids,
            &mut track_center,
        );
        assert_eq!(captured_ids[0], *captured_ids.last().unwrap());
        assert!(
            value < -0.5,
            "drag focus lost crossing default back to negative: got {value}"
        );
        assert!(ctx.data(|d| d.get_temp::<DragState>(captured_ids[0]).is_some()));
    }

    #[test]
    fn reset_slider_id_salt_preserves_drag_when_label_toggles() {
        let ctx = egui::Context::default();
        crate::icons::install(&ctx);
        let mut kelvin = 0.0_f32;
        let mut bar_id = egui::Id::NULL;
        let mut track_center = pos2(0., 0.);

        let run_frame = |ctx: &egui::Context,
                         raw: egui::RawInput,
                         kelvin: &mut f32,
                         bar_id: &mut egui::Id,
                         track_center: &mut egui::Pos2| {
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let before_top = ui.cursor().top();
                    let label = if *kelvin > 0. {
                        "色温 (RAW)"
                    } else {
                        "色温 (按拍摄)"
                    };
                    *bar_id = ui.make_persistent_id("raw-kelvin").with("bar");
                    ResetSlider {
                        id_salt: Some("raw-kelvin"),
                        unit: "K",
                        as_shot: Some(5500.),
                        step: Some(50.),
                        ..Default::default()
                    }
                    .show(ui, label, kelvin, 2000.0..=12500.0, 0., 0);
                    let rect = Rect::from_min_size(
                        pos2(ui.min_rect().left(), before_top + 21.),
                        vec2(ui.min_rect().width(), 17.),
                    );
                    *track_center = rect.center();
                });
            });
        };

        // Frame 0: layout at kelvin = 0.0 ("色温 (按拍摄)")
        run_frame(
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(320., 200.))),
                ..Default::default()
            },
            &mut kelvin,
            &mut bar_id,
            &mut track_center,
        );
        let id0 = bar_id;

        // Frame 1: press right of center and start dragging -> kelvin > 0, label flips to "色温 (RAW)" on next frame
        let p1 = pos2(track_center.x + 30., track_center.y);
        run_frame(
            &ctx,
            pointer_input(p1, Some(true)),
            &mut kelvin,
            &mut bar_id,
            &mut track_center,
        );
        let p1b = pos2(track_center.x + 36., track_center.y);
        run_frame(
            &ctx,
            pointer_input(p1b, None),
            &mut kelvin,
            &mut bar_id,
            &mut track_center,
        );
        assert!(kelvin > 5500., "expected kelvin > 5500, got {kelvin}");
        let k1 = kelvin;

        // Frame 2: drag further right with toggled label -> must keep drag focus and advance kelvin
        let p2 = pos2(track_center.x + 80., track_center.y);
        run_frame(
            &ctx,
            pointer_input(p2, None),
            &mut kelvin,
            &mut bar_id,
            &mut track_center,
        );
        assert_eq!(id0, bar_id);
        assert!(kelvin > k1, "kelvin drag dropped after label toggle: {k1} -> {kelvin}");
        assert!(ctx.data(|d| d.get_temp::<DragState>(id0).is_some()));
    }

    #[test]
    fn double_click_off_thumb_resets_without_triggering_intermediate_value() {
        let ctx = egui::Context::default();
        crate::icons::install(&ctx);
        let mut value = 60.0_f32;
        let mut track_center = pos2(0., 0.);
        let mut history = Vec::new();

        let run = |ctx: &egui::Context,
                   mut raw: egui::RawInput,
                   t: f64,
                   value: &mut f32,
                   track_center: &mut egui::Pos2,
                   history: &mut Vec<f32>| {
            raw.time = Some(t);
            let _ = ctx.run(raw, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let before_top = ui.cursor().top();
                    if beauty_slider(ui, "磨皮", value, 0.0..=100.0, 0.0, false, None) {
                        history.push(*value);
                    }
                    let rect = Rect::from_min_size(
                        pos2(ui.min_rect().left(), before_top + 21.),
                        vec2(ui.min_rect().width(), 17.),
                    );
                    *track_center = rect.center();
                });
            });
        };

        run(
            &ctx,
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(320., 200.))),
                ..Default::default()
            },
            0.0,
            &mut value,
            &mut track_center,
            &mut history,
        );
        // Double-click far from the 60% thumb (at ~25% of track).
        let click_pos = pos2(track_center.x - 70., track_center.y);
        run(&ctx, pointer_input(click_pos, Some(true)), 0.05, &mut value, &mut track_center, &mut history);
        run(&ctx, pointer_input(click_pos, Some(false)), 0.09, &mut value, &mut track_center, &mut history);
        assert_eq!(value, 60.0, "click #1 must not mutate value immediately");
        assert!(history.is_empty(), "click #1 must not emit an intermediate beauty edit");

        run(&ctx, pointer_input(click_pos, Some(true)), 0.14, &mut value, &mut track_center, &mut history);
        run(&ctx, pointer_input(click_pos, Some(false)), 0.18, &mut value, &mut track_center, &mut history);
        assert_eq!(value, 0.0, "double-click must reset straight to default 0.0");
        assert_eq!(history, vec![0.0], "only the final reset (0.0) should be emitted");
    }

    #[test]
    fn track_line_aligns_flush_with_zero_and_max_thumb_positions() {
        let rect = Rect::from_min_size(pos2(20., 40.), vec2(210., 17.));
        let span = (rect.width() - 10.).max(1.);
        let x0 = rect.left() + 5.;
        let x1 = x0 + span;
        let line = track_line_rect(rect, rect.center().y.floor());
        assert!((line.left() - x0).abs() < 1e-4, "left rail must start flush at t=0");
        assert!((line.right() - x1).abs() < 1e-4, "right rail must end flush at t=1");
    }
}
