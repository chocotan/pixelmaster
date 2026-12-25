//! Strategy-based canvas pointer & keyboard interaction for AI Object & Passerby Removal.

use super::{AiRemove, ObjectTool, PanelEvent, PasserbyTool, SubMode, SubmitSpec};
use crate::{stroke_preview::LiveStroke, style::ACCENT};
use egui::{Align2, Color32, CursorIcon, FontId, Key, Painter, Pos2, Rect, Response, Vec2};
use pm_sdk::{AiRemoveEngine, AiRemoveRequest, MaskTarget, Sam2Point};

const CLICK_DRAG_THRESHOLD_PX: f32 = 4.0;
const BRUSH_RADIUS_NORM_MIN: f32 = 0.0015;
const BRUSH_RADIUS_NORM_MAX: f32 = 0.35;
const PROTECT_GREEN: [u8; 3] = [52, 211, 153];
const ERASE_BACK_CYAN: [u8; 3] = [56, 189, 248];
const ACCENT_RGB: [u8; 3] = [238, 43, 91];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InteractionMode {
    SmartSelect,
    MaskBrush { target: MaskTarget, add: bool },
    PasserbyPick,
    EraseBack,
}

pub(super) struct BrushDrag {
    pub points: Vec<[f32; 2]>,
    pub norm_radius: f32,
    pub alt: bool,
    pub preview: LiveStroke,
    pub feather: f32,
}

pub(super) struct BoxDrag {
    pub origin_pos: Pos2,
    pub origin_uv: Vec2,
    pub current_pos: Pos2,
    pub current_uv: Vec2,
    pub alt: bool,
    pub shift: bool,
}

#[derive(Default)]
pub(super) struct GestureState {
    pub brush: Option<BrushDrag>,
    pub box_drag: Option<BoxDrag>,
    pub hovered_person_id: Option<usize>,
}

impl GestureState {
    pub fn cancel(&mut self) {
        self.brush = None;
        self.box_drag = None;
    }

    pub fn active(&self) -> bool {
        self.brush.is_some() || self.box_drag.is_some()
    }
}

impl AiRemove {
    pub(super) fn interaction_mode(&self) -> InteractionMode {
        if self.erase_back {
            return InteractionMode::EraseBack;
        }
        match self.mode {
            SubMode::Object => match self.object_tool {
                ObjectTool::Select => InteractionMode::SmartSelect,
                ObjectTool::Brush => InteractionMode::MaskBrush {
                    target: MaskTarget::Object,
                    add: true,
                },
                ObjectTool::Eraser => InteractionMode::MaskBrush {
                    target: MaskTarget::Object,
                    add: false,
                },
            },
            SubMode::Passerby => match self.passerby_tool() {
                PasserbyTool::Pick => InteractionMode::PasserbyPick,
                PasserbyTool::Brush => InteractionMode::MaskBrush {
                    target: MaskTarget::Passerby,
                    add: true,
                },
                PasserbyTool::Protect => InteractionMode::MaskBrush {
                    target: MaskTarget::Passerby,
                    add: false,
                },
            },
        }
    }

    pub fn shortcuts(&mut self, ui: &egui::Ui) -> Option<PanelEvent> {
        if self.gesture.active()
            && (!ui.is_enabled()
                || ui.input(|i| !i.focused || i.key_down(Key::Space) || i.key_down(Key::Backslash)))
        {
            self.gesture.cancel();
        }
        if !ui.is_enabled()
            || self.editing_text
            || editing_text(ui)
            || ui.memory(|m| m.any_popup_open() || m.top_modal_layer().is_some())
        {
            return None;
        }
        let mut event = None;
        ui.input(|i| {
            if !i.focused || i.modifiers.command || i.modifiers.alt || i.modifiers.ctrl {
                return;
            }
            if !i.modifiers.shift {
                let pressed = |key| i.events.iter().any(|e| {
                    matches!(e, egui::Event::Key { key: k, pressed: true, repeat: false, .. } if *k == key)
                });
                if pressed(Key::Escape) {
                    if self.is_heavy_busy() {
                        event = Some(PanelEvent::CancelTask);
                    } else if self.gesture.active() {
                        self.cancel_gesture();
                    } else if self.erase_back {
                        self.erase_back = false;
                    } else if self.mode == SubMode::Passerby
                        && self.passerby_edit_mask
                        && !self.candidates.is_empty()
                        && !self.has_selection()
                    {
                        self.passerby_edit_mask = false;
                    } else {
                        event = Some(PanelEvent::RequestClose);
                    }
                    return;
                }
                if pressed(Key::Enter)
                    && !i.pointer.any_down()
                    && !self.gesture.active()
                    && !self.is_heavy_busy()
                {
                    event = Some(PanelEvent::Apply);
                    return;
                }
            }
            let delta =
                i.num_presses(Key::CloseBracket) as f32 - i.num_presses(Key::OpenBracket) as f32;
            if delta != 0.0 && !i.modifiers.shift {
                let target = if self.erase_back {
                    &mut self.erase_back_size
                } else {
                    &mut self.brush_size
                };
                let step = (*target * 0.12).clamp(1.0, 20.0);
                *target = (*target + step * delta).clamp(4.0, 250.0);
            }
        });
        event
    }

    pub fn canvas(
        &mut self,
        response: &Response,
        painter: &Painter,
        rect: Rect,
        hide_overlay: bool,
        allow_interact: bool,
    ) -> Option<PanelEvent> {
        let visible = painter
            .clip_rect()
            .intersect(rect)
            .intersect(response.interact_rect);
        if !visible.is_positive() || !rect.is_finite() {
            self.gesture.cancel();
            return None;
        }
        let painter = painter.with_clip_rect(visible);

        // Always render overlay & guides even when busy or hovering controls (hidden only in before/original/split).
        if !hide_overlay {
            self.paint_overlay(&painter, rect);
        }

        if self.replay_paused() || !allow_interact || !response.enabled() {
            self.gesture.cancel();
            return None;
        }

        let mode = self.interaction_mode();
        match mode {
            InteractionMode::SmartSelect => {
                self.interact_smart_select(response, &painter, rect, visible)
            }
            InteractionMode::MaskBrush { target, add } => self.interact_brush(
                response,
                &painter,
                rect,
                visible,
                BrushKind::Mask { target, add },
            ),
            InteractionMode::EraseBack => {
                self.interact_brush(response, &painter, rect, visible, BrushKind::EraseBack)
            }
            InteractionMode::PasserbyPick => {
                self.interact_passerby_pick(response, &painter, rect, visible)
            }
        }
    }

    fn interact_smart_select(
        &mut self,
        response: &Response,
        painter: &Painter,
        rect: Rect,
        visible: Rect,
    ) -> Option<PanelEvent> {
        let sam2_ok = self.availability().is_none_or(|a| a.sam2_ready());
        let ctx = &response.ctx;
        let uv = |p: Pos2| ((p - rect.min) / rect.size()).clamp(Vec2::ZERO, Vec2::splat(1.0));
        let over_image = ctx.rect_contains_pointer(response.layer_id, visible);

        let (left_press, right_press, left_released, left_down, alt_mod, shift_mod, press_origin, pos, hover) =
            ctx.input(|i| {
                let mut lp = None;
                let mut rp = None;
                for ev in &i.events {
                    if let egui::Event::PointerButton {
                        button,
                        pressed: true,
                        pos,
                        modifiers,
                    } = ev
                    {
                        match button {
                            egui::PointerButton::Primary => {
                                lp = Some((*pos, modifiers.alt, modifiers.shift))
                            }
                            egui::PointerButton::Secondary => rp = Some(*pos),
                            _ => {}
                        }
                    }
                }
                (
                    lp,
                    rp,
                    i.pointer.primary_released(),
                    i.pointer.primary_down(),
                    i.modifiers.alt,
                    i.modifiers.shift,
                    i.pointer.press_origin(),
                    crate::widgets::gesture_position(i),
                    i.pointer.hover_pos(),
                )
            });

        if hover.is_some_and(|p| visible.contains(p) && over_image) {
            ctx.set_cursor_icon(if self.is_heavy_busy() {
                CursorIcon::Wait
            } else if sam2_ok {
                CursorIcon::Crosshair
            } else {
                CursorIcon::NotAllowed
            });
        }

        if self.is_heavy_busy() || !sam2_ok {
            self.gesture.box_drag = None;
            return None;
        }

        let primary_hit = |p: Pos2| {
            visible.contains(p)
                && (ctx.layer_id_at(p) == Some(response.layer_id)
                    || response.is_pointer_button_down_on()
                    || response.clicked_by(egui::PointerButton::Primary)
                    || response.drag_started_by(egui::PointerButton::Primary))
        };
        let secondary_hit = |p: Pos2| {
            visible.contains(p)
                && (ctx.layer_id_at(p) == Some(response.layer_id) || response.secondary_clicked())
        };

        if let Some(rp) = right_press
            .filter(|p| secondary_hit(*p))
            .or_else(|| {
                response
                    .secondary_clicked()
                    .then(|| response.interact_pointer_pos())
                    .flatten()
                    .filter(|p| visible.contains(*p))
            })
        {
            if self.object_multi_part {
                self.status_note =
                    "当前为多区域累加选区，请切换到「减去橡皮」精准擦除不需要的范围".into();
                return None;
            }
            let p = uv(rp);
            self.points.push(Sam2Point {
                x: p.x,
                y: p.y,
                positive: false,
            });
            ctx.request_repaint();
            return Some(PanelEvent::Submit(self.build_segment_spec(false)));
        }

        if let Some((origin, alt, shift)) = left_press.filter(|(p, _, _)| primary_hit(*p)) {
            let origin_uv = uv(origin);
            self.gesture.box_drag = Some(BoxDrag {
                origin_pos: origin,
                origin_uv,
                current_pos: origin,
                current_uv: origin_uv,
                alt,
                shift,
            });
        } else if self.gesture.box_drag.is_none()
            && response.drag_started_by(egui::PointerButton::Primary)
        {
            if let Some(origin) = press_origin
                .or_else(|| response.interact_pointer_pos())
                .filter(|p| visible.contains(*p))
            {
                let origin_uv = uv(origin);
                self.gesture.box_drag = Some(BoxDrag {
                    origin_pos: origin,
                    origin_uv,
                    current_pos: pos.map(|p| rect.clamp(p)).unwrap_or(origin),
                    current_uv: pos.map(|p| uv(rect.clamp(p))).unwrap_or(origin_uv),
                    alt: alt_mod,
                    shift: shift_mod,
                });
            }
        }

        if let Some(drag) = &mut self.gesture.box_drag {
            if let Some(p) = pos {
                let clamped = rect.clamp(p);
                drag.current_pos = clamped;
                drag.current_uv = uv(clamped);
            }
            let completed = left_released || response.clicked_by(egui::PointerButton::Primary);
            if !left_down && !completed {
                self.gesture.box_drag = None;
                return None;
            }
            if drag.origin_pos.distance(drag.current_pos) >= CLICK_DRAG_THRESHOLD_PX {
                let drag_rect = Rect::from_two_pos(drag.origin_pos, drag.current_pos);
                painter.rect(
                    drag_rect,
                    2.0,
                    ACCENT.gamma_multiply(0.12),
                    (1.5, ACCENT),
                    egui::StrokeKind::Inside,
                );
            }
            if completed {
                let done = self.gesture.box_drag.take().unwrap();
                let is_box = done.origin_pos.distance(done.current_pos) >= CLICK_DRAG_THRESHOLD_PX;
                if is_box {
                    let additive = self.has_mask
                        && (self.object_additive_select
                            || self.object_has_brush_edits
                            || self.object_multi_part
                            || done.shift
                            || self.box_norm.is_some()
                            || !self.points.is_empty());
                    let x0 = done.origin_uv.x.min(done.current_uv.x);
                    let y0 = done.origin_uv.y.min(done.current_uv.y);
                    let x1 = done.origin_uv.x.max(done.current_uv.x);
                    let y1 = done.origin_uv.y.max(done.current_uv.y);
                    self.points.clear();
                    self.box_norm = Some([x0, y0, x1, y1]);
                    ctx.request_repaint();
                    return Some(PanelEvent::Submit(self.build_segment_spec(additive)));
                }
                return self.submit_smart_point(ctx, done.origin_uv, done.alt, done.shift);
            }
        } else if response.clicked_by(egui::PointerButton::Primary) {
            if let Some(p) = response
                .interact_pointer_pos()
                .or(pos)
                .filter(|p| visible.contains(*p))
            {
                return self.submit_smart_point(ctx, uv(p), alt_mod, shift_mod);
            }
        }
        None
    }

    fn submit_smart_point(
        &mut self,
        ctx: &egui::Context,
        origin_uv: Vec2,
        alt: bool,
        shift: bool,
    ) -> Option<PanelEvent> {
        let additive = if alt {
            if self.object_multi_part {
                self.status_note =
                    "当前为多区域累加选区，请切换到「减去橡皮」精准擦除不需要的范围".into();
                return None;
            }
            false
        } else {
            self.has_mask
                && (self.object_additive_select
                    || self.object_has_brush_edits
                    || self.object_multi_part
                    || shift)
        };
        if additive {
            self.points.clear();
            self.box_norm = None;
        }
        self.points.push(Sam2Point {
            x: origin_uv.x,
            y: origin_uv.y,
            positive: !alt,
        });
        ctx.request_repaint();
        Some(PanelEvent::Submit(self.build_segment_spec(additive)))
    }

    fn interact_brush(
        &mut self,
        response: &Response,
        painter: &Painter,
        rect: Rect,
        visible: Rect,
        kind: BrushKind,
    ) -> Option<PanelEvent> {
        let ctx = &response.ctx;
        let uv = |p: Pos2| ((p - rect.min) / rect.size()).clamp(Vec2::ZERO, Vec2::splat(1.0));
        let over_image = ctx.rect_contains_pointer(response.layer_id, visible);

        let (press, released, down, alt, pos, hover) = ctx.input(|i| {
            let press = i.events.iter().find_map(|ev| match ev {
                egui::Event::PointerButton {
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    pos,
                    modifiers,
                } => Some((*pos, modifiers.alt)),
                _ => None,
            });
            (
                press,
                i.pointer.primary_released(),
                i.pointer.primary_down(),
                i.modifiers.alt,
                crate::widgets::gesture_position(i),
                i.pointer.hover_pos(),
            )
        });

        let active_alt = press.map_or(alt, |(_, a)| a);
        let short = rect.size().min_elem().max(1.0);
        let (image_size, feather, color_rgb, ring_color, max_alpha, sign) = match kind {
            BrushKind::Mask { add, .. } => {
                let eff_add = if active_alt { !add } else { add };
                let rgb = if eff_add { ACCENT_RGB } else { PROTECT_GREEN };
                (
                    self.brush_size,
                    0.15,
                    rgb,
                    Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
                    110.0,
                    if eff_add { "+" } else { "−" },
                )
            }
            BrushKind::EraseBack => {
                let rgb = if active_alt {
                    ACCENT_RGB
                } else {
                    ERASE_BACK_CYAN
                };
                (
                    self.erase_back_size,
                    0.85 * (self.erase_back_feather / 100.0),
                    rgb,
                    Color32::from_rgb(rgb[0], rgb[1], rgb[2]),
                    95.0 * (self.erase_back_opacity / 100.0),
                    if active_alt { "+" } else { "↺" },
                )
            }
        };
        // Image-space normalized radius: scales 1:1 with viewport zoom (matching Liquify & Masks).
        let norm_radius =
            ((image_size * 0.5) / 1000.0).clamp(BRUSH_RADIUS_NORM_MIN, BRUSH_RADIUS_NORM_MAX);
        // Keep cursor & live preview ring 1:1 with the SDK's clamped normalized radius.
        let screen_radius = (norm_radius * short).max(2.0);

        let blocked = self.is_heavy_busy();
        if blocked || (self.gesture.brush.is_some() && !down && !released) {
            self.gesture.brush = None;
        }

        if !blocked {
            let start_press = press
                .filter(|(p, _)| {
                    visible.contains(*p)
                        && (ctx.layer_id_at(*p) == Some(response.layer_id)
                            || response.is_pointer_button_down_on()
                            || response.drag_started_by(egui::PointerButton::Primary)
                            || response.clicked_by(egui::PointerButton::Primary))
                })
                .or_else(|| {
                    (self.gesture.brush.is_none()
                        && (response.drag_started_by(egui::PointerButton::Primary)
                            || response.clicked_by(egui::PointerButton::Primary)))
                    .then(|| {
                        response
                            .interact_pointer_pos()
                            .or(pos)
                            .filter(|p| visible.contains(*p))
                            .map(|p| (p, alt))
                    })
                    .flatten()
                });
            if let Some((origin, press_alt)) = start_press {
                let start = uv(origin);
                let drag = BrushDrag {
                    points: vec![start.into()],
                    norm_radius,
                    alt: press_alt,
                    preview: LiveStroke::tinted(
                        ctx,
                        visible,
                        origin,
                        screen_radius,
                        feather,
                        color_rgb,
                        max_alpha,
                    ),
                    feather,
                };
                self.gesture.brush = Some(drag);
            }
        }

        if let Some(drag) = &mut self.gesture.brush {
            if let Some(p) = pos {
                // Clamp to image bounds so fast edge strokes paint cleanly right up to the border.
                let clamped = rect.clamp(p);
                let next_uv = uv(clamped);
                let last = drag.points.last().map(Vec2::from).unwrap_or(next_uv);
                let dist = ((next_uv - last) * rect.size()).length();
                let step = (screen_radius * 0.15).max(1.0);
                if dist >= step || (released && dist > 0.0) {
                    drag.preview.stamp_segment(
                        rect.lerp_inside(last),
                        rect.lerp_inside(next_uv),
                        screen_radius,
                        drag.feather,
                    );
                    drag.points.push(next_uv.into());
                }
            }
            drag.preview.paint(painter);
        }

        if let Some(p) = hover.filter(|p| visible.contains(*p) && over_image) {
            ctx.set_cursor_icon(if blocked {
                CursorIcon::Wait
            } else {
                CursorIcon::None
            });
            painter.circle_stroke(
                p,
                screen_radius + 1.0,
                (1.2, Color32::from_black_alpha(170)),
            );
            painter.circle_stroke(p, screen_radius, (1.4, ring_color));
            if screen_radius >= 7.0 {
                let font = FontId::proportional((screen_radius * 0.65).clamp(9.0, 14.0));
                painter.text(
                    p + Vec2::new(0.8, 0.8),
                    Align2::CENTER_CENTER,
                    sign,
                    font.clone(),
                    Color32::from_black_alpha(180),
                );
                painter.text(p, Align2::CENTER_CENTER, sign, font, ring_color);
            }
            if matches!(kind, BrushKind::EraseBack) && self.erase_back_feather > 5.0 {
                let inner = screen_radius * (1.0 - 0.8 * self.erase_back_feather / 100.0);
                if inner > 2.5 {
                    painter.circle_stroke(p, inner, (1.0, ring_color.gamma_multiply(0.55)));
                }
            }
        }

        if released {
            if let Some(done) = self.gesture.brush.take() {
                ctx.request_repaint();
                return match kind {
                    BrushKind::Mask { target, add } => {
                        let eff_add = if done.alt { !add } else { add };
                        let mut spec = SubmitSpec::new(
                            AiRemoveRequest::BrushMaskStroke {
                                target,
                                points: done.points,
                                radius: done.norm_radius,
                                add: eff_add,
                                dilate_px: match target {
                                    MaskTarget::Object => self.dilate_px.round() as u32,
                                    MaskTarget::Passerby => self.passerby_dilate_px.round() as u32,
                                },
                                candidate_ids: self.selected_ids.clone(),
                                subject_protect: self.effective_protect_mode(),
                                outer_edge_optimize: self.protect_outer_edge,
                            },
                            "更新涂抹选区…",
                        );
                        if target == MaskTarget::Object
                            && eff_add
                            && self.auto_erase_after_stroke
                            && (self.engine == AiRemoveEngine::Fast
                                || self.availability().is_none_or(|a| a.deep_ready()))
                        {
                            spec.auto_erase_after = true;
                        } else {
                            // Keep live stroke painted until the authoritative SDK overlay arrives (zero flicker).
                            self.push_inflight_preview(done.preview);
                        }
                        Some(PanelEvent::Submit(spec))
                    }
                    BrushKind::EraseBack => {
                        let mut spec = SubmitSpec::new(
                            AiRemoveRequest::EraseBackStroke {
                                points: done.points,
                                radius: done.norm_radius,
                                feather: self.erase_back_feather / 100.0,
                                opacity: self.erase_back_opacity / 100.0,
                                restore: done.alt,
                            },
                            if done.alt {
                                "恢复消除区域…"
                            } else {
                                "擦回原图…"
                            },
                        );
                        spec.history_label = Some(if done.alt {
                            "恢复 AI 消除"
                        } else {
                            "AI 消除擦回原图"
                        });
                        Some(PanelEvent::Submit(spec))
                    }
                };
            }
        }
        None
    }

    fn interact_passerby_pick(
        &mut self,
        response: &Response,
        _painter: &Painter,
        rect: Rect,
        visible: Rect,
    ) -> Option<PanelEvent> {
        let ctx = &response.ctx;
        let over_image = ctx.rect_contains_pointer(response.layer_id, visible);
        let hover = ctx.input(|i| i.pointer.hover_pos());
        let uv = |p: Pos2| (p - rect.min) / rect.size();

        let hit_id = hover
            .filter(|p| visible.contains(*p) && over_image)
            .and_then(|p| self.hit_test_candidate(uv(p)));
        self.gesture.hovered_person_id = hit_id;

        if hit_id.is_some() {
            ctx.set_cursor_icon(if self.is_heavy_busy() {
                CursorIcon::Wait
            } else {
                CursorIcon::PointingHand
            });
        }

        if self.is_heavy_busy() {
            return None;
        }
        if response.clicked_by(egui::PointerButton::Primary) {
            if let Some(pos) = response
                .interact_pointer_pos()
                .filter(|p| visible.contains(*p))
            {
                if let Some(id) = self.hit_test_candidate(uv(pos)) {
                    self.toggle_candidate(id);
                    ctx.request_repaint();
                    return self.build_preview_spec().map(PanelEvent::Submit);
                }
            }
        }
        None
    }

    fn hit_test_candidate(&self, uv: Vec2) -> Option<usize> {
        self.candidates
            .iter()
            .filter(|c| {
                uv.x >= c.bbox_norm[0]
                    && uv.x <= c.bbox_norm[2]
                    && uv.y >= c.bbox_norm[1]
                    && uv.y <= c.bbox_norm[3]
            })
            .min_by(|a, b| {
                let area_a = (a.bbox_norm[2] - a.bbox_norm[0]).max(0.0)
                    * (a.bbox_norm[3] - a.bbox_norm[1]).max(0.0);
                let area_b = (b.bbox_norm[2] - b.bbox_norm[0]).max(0.0)
                    * (b.bbox_norm[3] - b.bbox_norm[1]).max(0.0);
                area_a.total_cmp(&area_b)
            })
            .map(|c| c.id)
    }

    pub(super) fn toggle_candidate(&mut self, id: usize) {
        if let Some(pos) = self.selected_ids.iter().position(|&x| x == id) {
            self.selected_ids.remove(pos);
        } else {
            self.selected_ids.push(id);
        }
    }

    fn build_segment_spec(&self, additive: bool) -> SubmitSpec {
        SubmitSpec::new(
            AiRemoveRequest::SegmentObject {
                points: self.points.clone(),
                box_norm: self.box_norm,
                dilate_px: self.dilate_px.round() as u32,
                subject_protect: self.effective_protect_mode(),
                outer_edge_optimize: self.protect_outer_edge,
                additive,
            },
            if additive {
                "SAM 2 累加选物中…"
            } else {
                "SAM 2 智能选物中…"
            },
        )
    }
}

#[derive(Clone, Copy)]
enum BrushKind {
    Mask { target: MaskTarget, add: bool },
    EraseBack,
}

fn editing_text(ui: &egui::Ui) -> bool {
    ui.memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ui.ctx(), id).is_some())
}
