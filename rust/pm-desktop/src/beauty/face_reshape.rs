//! Facial reshape section: preset grid, single-row 6-tab anatomical strip, symmetry switch, and section reset.
use super::{
    availability::AvailabilityContext,
    presets::{apply_facial_preset, infer_facial_preset, matches_facial_preset, FACIAL_PRESETS},
    schema::{face_reshape_fields, FACE_RESHAPE_TABS, SYMMETRY_CONTROL},
    widgets::{control_with_children, swatch_cell},
};
use crate::{
    adjust,
    i18n::{is_en, tr},
    library::widgets::Palette,
};
use egui::{pos2, vec2, Align2, CursorIcon, FontId, Key, Rect, Sense, StrokeKind, Ui};
use pm_engine::AdjustParams;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

pub(super) struct FaceReshapeState {
    sub_tab: usize,
    preset_id: usize,
    preset_strength: f32,
    preset_modified: bool,
    tracked_photo: Option<PathBuf>,
    per_photo: HashMap<PathBuf, (usize, f32, bool)>,
}

impl FaceReshapeState {
    pub(super) fn new() -> Self {
        Self {
            sub_tab: 0,
            preset_id: 0,
            preset_strength: 50.,
            preset_modified: false,
            tracked_photo: None,
            per_photo: HashMap::new(),
        }
    }

    pub(super) fn reset_preset(&mut self) {
        self.preset_id = 0;
        self.preset_strength = 50.;
        self.preset_modified = false;
        self.save_tracked();
    }

    fn save_tracked(&mut self) {
        if let Some(path) = &self.tracked_photo {
            if self.preset_id == 0 {
                self.per_photo.remove(path);
            } else {
                self.per_photo.insert(
                    path.clone(),
                    (self.preset_id, self.preset_strength, self.preset_modified),
                );
            }
        }
    }

    /// Restore per-photo preset tracking on photo switch; only run `infer_facial_preset`
    /// when this photo has no explicitly tracked preset state yet.
    pub(super) fn on_photo_change(&mut self, path: &Path, p: &AdjustParams) {
        self.save_tracked();
        self.tracked_photo = Some(path.to_path_buf());
        if let Some(&(id, strength, modified)) = self.per_photo.get(path) {
            self.preset_id = id;
            self.preset_strength = strength;
            self.preset_modified = modified;
            self.sync_preset(p, false);
        } else if let Some((id, strength)) = infer_facial_preset(p) {
            self.preset_id = id;
            self.preset_strength = strength;
            self.preset_modified = false;
            self.save_tracked();
        } else {
            self.preset_id = 0;
            self.preset_strength = 50.;
            self.preset_modified = false;
        }
    }

    /// Keep the active preset selected as `· 已微调` when the user tweaks individual reshape
    /// sliders underneath (zero layout shift!). Only return to `无` when every face-reshape
    /// parameter has been reset to neutral outside an active pointer drag and not by dragging
    /// `预设程度` to 0.
    pub(super) fn sync_preset(&mut self, p: &AdjustParams, pointer_down: bool) {
        if self.preset_id == 0 {
            self.preset_modified = false;
            return;
        }
        let all_neutral = face_reshape_fields().all(|c| !c.is_modified(p));
        if all_neutral {
            if pointer_down || (self.preset_strength <= 0.01 && !self.preset_modified) {
                return;
            }
            self.reset_preset();
            return;
        }
        self.preset_modified = !matches_facial_preset(p, self.preset_id, self.preset_strength);
        self.save_tracked();
    }

    pub(super) fn render(
        &mut self,
        ui: &mut Ui,
        avail: AvailabilityContext<'_>,
        p: &mut AdjustParams,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let count = face_reshape_fields().filter(|c| c.is_modified(p)).count();
        let reset = adjust::section_with_count(ui, "面部重塑", false, count, |ui| {
            let palette = Palette::get(ui.ctx());
            if let Some(label) = self.render_preset_grid(ui, palette, avail, p, comparing) {
                changed = Some(label);
            }

            ui.add_space(6.);
            let div = ui.allocate_space(vec2(ui.available_width(), 1.)).1;
            ui.painter().rect_filled(div, 0, palette.line_subtle);
            ui.add_space(4.);

            self.render_sub_tabs(ui, palette, p);
            ui.add_space(6.);

            // Active sub-tab controls
            let tab_idx = self.sub_tab.min(FACE_RESHAPE_TABS.len() - 1);
            let active_tab = &FACE_RESHAPE_TABS[tab_idx];
            for c in active_tab.controls {
                if let Some(label) = control_with_children(ui, avail, c, p, comparing, false) {
                    changed = Some(label);
                }
            }

            if let Some(note) = related_section_note(active_tab.label) {
                ui.add_space(2.);
                ui.label(
                    egui::RichText::new(tr(note))
                        .size(11.)
                        .color(palette.muted),
                );
            }

            // Bottom symmetry switch
            ui.add_space(6.);
            let div2 = ui.allocate_space(vec2(ui.available_width(), 1.)).1;
            ui.painter().rect_filled(div2, 0, palette.line_subtle);
            ui.add_space(4.);
            if let Some(label) =
                control_with_children(ui, avail, &SYMMETRY_CONTROL, p, comparing, false)
            {
                changed = Some(label);
            }
        });
        if reset && (count != 0 || self.preset_id != 0) && !comparing {
            self.reset_preset();
            for c in face_reshape_fields() {
                c.reset(p);
            }
            changed = Some("面部重塑");
        }
        changed
    }

    fn render_preset_grid(
        &mut self,
        ui: &mut Ui,
        palette: Palette,
        avail: AvailabilityContext<'_>,
        p: &mut AdjustParams,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let has_faces = avail.faces_count > 0;
        // Facial preset selector (0..7)
        let header = ui.allocate_space(vec2(ui.available_width(), 22.)).1;
        ui.painter().text(
            header.left_center(),
            Align2::LEFT_CENTER,
            tr("脸型预设"),
            FontId::proportional(12.),
            palette.secondary,
        );
        let preset_label = FACIAL_PRESETS
            .iter()
            .find(|fp| fp.id == self.preset_id)
            .map_or("无", |fp| fp.label);
        let mut status_right = header.right();
        if self.preset_id > 0 && self.preset_modified && !comparing {
            let btn_w = if is_en() { 60. } else { 54. };
            let btn_rect = Rect::from_min_size(
                pos2(header.right() - btn_w, header.center().y - 9.5),
                vec2(btn_w, 19.),
            );
            let resp = ui
                .interact(btn_rect, ui.id().with("restore-facial-preset"), Sense::click())
                .on_hover_cursor(CursorIcon::PointingHand)
                .on_hover_text(if is_en() {
                    format!("Restore original \"{}\" settings", tr(preset_label))
                } else {
                    format!("恢复「{preset_label}」原始参数")
                });
            resp.widget_info(|| {
                egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), tr("恢复预设"))
            });
            let fill = if resp.hovered() {
                palette.hover
            } else {
                palette.raised
            };
            ui.painter().rect(
                btn_rect,
                4,
                fill,
                (1., if resp.hovered() { palette.accent } else { palette.line }),
                StrokeKind::Inside,
            );
            ui.painter().text(
                btn_rect.center(),
                Align2::CENTER_CENTER,
                tr("恢复预设"),
                FontId::proportional(10.5),
                if resp.hovered() {
                    palette.accent
                } else {
                    palette.text
                },
            );
            if resp.clicked() {
                crate::trace::ui_trigger("button", "恢复预设", preset_label);
                self.preset_modified = false;
                apply_facial_preset(p, self.preset_id, self.preset_strength);
                self.save_tracked();
                changed = Some("恢复脸型预设");
            }
            status_right = btn_rect.left() - 6.;
        }
        let status_text = if self.preset_id > 0 && self.preset_modified {
            if is_en() {
                format!("{} · Tweaked", tr(preset_label))
            } else {
                format!("{preset_label} · 已微调")
            }
        } else {
            tr(preset_label).to_owned()
        };
        let status_color = if self.preset_id > 0 {
            palette.accent
        } else {
            palette.muted
        };
        ui.painter().text(
            pos2(status_right, header.center().y),
            Align2::RIGHT_CENTER,
            status_text,
            FontId::proportional(11.),
            status_color,
        );
        if avail.analysis_settled && !has_faces {
            ui.add_space(2.);
            ui.label(
                egui::RichText::new(tr("当前照片未检测到人脸，面部重塑暂不可用"))
                    .size(11.)
                    .color(palette.muted),
            );
        }
        ui.add_space(4.);
        let grid_enabled = has_faces && !comparing;
        ui.add_enabled_ui(grid_enabled, |ui| {
            let cols = 4;
            let gap = 4.;
            let cell_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
            for row in FACIAL_PRESETS.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = vec2(gap, 0.);
                    for preset in row {
                        let active = self.preset_id == preset.id;
                        let rect = ui.allocate_space(vec2(cell_w, 26.)).1;
                        if swatch_cell(ui, rect, preset.label, None, active) {
                            let next_id = if active && preset.id != 0 { 0 } else { preset.id };
                            self.preset_id = next_id;
                            self.preset_modified = false;
                            if next_id == 0 {
                                self.preset_strength = 50.;
                            }
                            apply_facial_preset(p, next_id, self.preset_strength);
                            self.save_tracked();
                            changed = Some("脸型预设");
                        }
                    }
                });
                ui.add_space(4.);
            }
        });
        if self.preset_id > 0 {
            ui.add_enabled_ui(has_faces, |ui| {
                if adjust::beauty_slider(
                    ui,
                    "预设程度",
                    &mut self.preset_strength,
                    0.0..=100.,
                    50.,
                    comparing,
                    None,
                ) {
                    self.preset_modified = false;
                    apply_facial_preset(p, self.preset_id, self.preset_strength);
                    self.save_tracked();
                    changed = Some("脸型预设");
                }
            });
        }
        changed
    }

    fn render_sub_tabs(&mut self, ui: &mut Ui, palette: Palette, p: &AdjustParams) {
        // Single-row 6-tab strip with non-color bottom underline indicator & per-tab modified counts.
        let n = FACE_RESHAPE_TABS.len();
        let avail_w = ui.available_width().max(180.);
        let strip_h = 28.;
        let strip_rect = ui.allocate_space(vec2(avail_w, strip_h)).1;
        // Weight slightly wider for 4-char "3D塑颜" so all 6 tabs stay on one clean row without wrapping.
        let weights: Vec<f32> = FACE_RESHAPE_TABS
            .iter()
            .map(|t| {
                if is_en() {
                    (tr(t.label).len() as f32).max(3.2)
                } else if t.label.chars().count() >= 4 {
                    1.32
                } else {
                    0.94
                }
            })
            .collect();
        let total_w: f32 = weights.iter().sum();

        ui.painter().hline(
            strip_rect.x_range(),
            strip_rect.bottom() - 0.5,
            (1.0, palette.line_subtle),
        );

        let mut x = strip_rect.left();
        for (idx, (tab, &w_ratio)) in FACE_RESHAPE_TABS.iter().zip(&weights).enumerate() {
            let tab_w = if idx + 1 == n {
                (strip_rect.right() - x).max(20.)
            } else {
                avail_w * (w_ratio / total_w)
            };
            let rect = Rect::from_min_size(pos2(x, strip_rect.top()), vec2(tab_w, strip_h));
            x = rect.right();

            let active = self.sub_tab == idx;
            let mod_count = tab
                .controls
                .iter()
                .filter(|c| c.is_modified(p) || c.children.iter().any(|ch| ch.is_modified(p)))
                .count();
            let tab_display = tr(tab.label);
            let tooltip = if mod_count > 0 {
                if is_en() {
                    format!("{tab_display} ({mod_count} edited)")
                } else {
                    format!("{}（已调整 {mod_count} 项）", tab.label)
                }
            } else {
                tab_display.to_owned()
            };
            let resp = ui
                .interact(rect, ui.id().with(("reshape-tab", idx)), Sense::click())
                .on_hover_cursor(CursorIcon::PointingHand)
                .on_hover_text(tooltip);
            resp.widget_info(|| {
                egui::WidgetInfo::selected(
                    egui::WidgetType::Button,
                    ui.is_enabled(),
                    active,
                    tab_display,
                )
            });
            if resp.clicked() {
                self.sub_tab = idx;
            }
            if resp.has_focus() {
                if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::ArrowRight)) {
                    self.sub_tab = (idx + 1) % n;
                } else if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::ArrowLeft)) {
                    self.sub_tab = (idx + n - 1) % n;
                }
            }
            if resp.hovered() && !active {
                ui.painter().rect_filled(
                    rect.shrink2(vec2(1., 2.)),
                    4,
                    palette.raised.gamma_multiply(0.6),
                );
            }
            if resp.has_focus() {
                ui.painter().rect_stroke(
                    rect.shrink(1.),
                    4,
                    (1.5, palette.accent),
                    StrokeKind::Inside,
                );
            }
            let fg = if active {
                palette.text
            } else if resp.hovered() {
                palette.text.gamma_multiply(0.9)
            } else {
                palette.secondary
            };
            ui.painter().text(
                pos2(rect.center().x, rect.center().y - 1.),
                Align2::CENTER_CENTER,
                tab_display,
                FontId::proportional(11.5),
                fg,
            );
            if mod_count > 0 {
                ui.painter().circle_filled(
                    pos2(rect.right() - 4.5, rect.top() + 5.5),
                    2.5,
                    palette.accent,
                );
            }
            if active {
                let bar = Rect::from_min_max(
                    pos2(rect.left() + 4., rect.bottom() - 2.5),
                    pos2(rect.right() - 4., rect.bottom()),
                );
                ui.painter().rect_filled(bar, 1, palette.accent);
            }
        }
    }
}

fn related_section_note(tab_label: &str) -> Option<&'static str> {
    match tab_label {
        "脸型" => Some("关联调整：小头与瘦脖子在「全身美型」，颅顶增高在「头发调整」"),
        "眼睛" => Some("关联调整：眼睛对称与眼神光在「眼睛增强」"),
        "嘴巴" => Some("关联调整：微笑嘴角在「表情管理」，露龈调整在「牙齿美化」"),
        _ => None,
    }
}
