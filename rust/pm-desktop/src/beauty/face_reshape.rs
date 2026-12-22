//! Facial reshape section: preset grid, 5 anatomical sub-tabs, symmetry switch, and section reset.
use super::{
    availability::AvailabilityContext,
    presets::{apply_facial_preset, matches_facial_preset, FACIAL_PRESETS},
    schema::{face_reshape_fields, FACE_RESHAPE_TABS, SYMMETRY_CONTROL},
    widgets::{control_with_children, pill_visuals, swatch_cell},
};
use crate::{adjust, library::widgets::Palette};
use egui::{vec2, Align2, CursorIcon, FontId, Sense, Stroke, StrokeKind, Ui};
use pm_engine::AdjustParams;

pub(super) struct FaceReshapeState {
    sub_tab: usize,
    preset_id: usize,
    preset_strength: f32,
}

impl FaceReshapeState {
    pub(super) fn new() -> Self {
        Self {
            sub_tab: 0,
            preset_id: 0,
            preset_strength: 100.,
        }
    }

    pub(super) fn reset_preset(&mut self) {
        self.preset_id = 0;
        self.preset_strength = 100.;
    }

    /// Detect Undo/Redo or manual edits that diverged from the active facial preset.
    pub(super) fn sync_preset(&mut self, p: &AdjustParams) {
        if self.preset_id != 0 && !matches_facial_preset(p, self.preset_id, self.preset_strength) {
            self.reset_preset();
        }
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
            if let Some(label) =
                self.render_preset_grid(ui, palette, avail.faces_count > 0, p, comparing)
            {
                changed = Some(label);
            }

            ui.add_space(6.);
            let div = ui.allocate_space(vec2(ui.available_width(), 1.)).1;
            ui.painter().rect_filled(div, 0, palette.line);
            ui.add_space(6.);

            self.render_sub_tabs(ui, palette, p);
            ui.add_space(4.);

            // Active sub-tab controls
            let active_tab = &FACE_RESHAPE_TABS[self.sub_tab.min(FACE_RESHAPE_TABS.len() - 1)];
            for c in active_tab.controls {
                if let Some(label) = control_with_children(ui, avail, c, p, comparing, false) {
                    changed = Some(label);
                }
            }

            // Bottom symmetry switch
            ui.add_space(4.);
            let div2 = ui.allocate_space(vec2(ui.available_width(), 1.)).1;
            ui.painter().rect_filled(div2, 0, palette.line);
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
        has_faces: bool,
        p: &mut AdjustParams,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        // Facial preset selector (0..7)
        let header = ui.allocate_space(vec2(ui.available_width(), 20.)).1;
        ui.painter().text(
            header.left_center(),
            Align2::LEFT_CENTER,
            "脸型预设",
            FontId::proportional(11.),
            palette.subtle,
        );
        let preset_label = FACIAL_PRESETS
            .iter()
            .find(|fp| fp.id == self.preset_id)
            .map_or("无", |fp| fp.label);
        ui.painter().text(
            header.right_center(),
            Align2::RIGHT_CENTER,
            preset_label,
            FontId::proportional(10.),
            palette.muted,
        );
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
                        let rect = ui.allocate_space(vec2(cell_w, 22.)).1;
                        if swatch_cell(ui, rect, preset.label, None, active) {
                            self.preset_id = preset.id;
                            if preset.id == 0 {
                                self.preset_strength = 100.;
                            }
                            apply_facial_preset(p, preset.id, self.preset_strength);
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
                    100.,
                    comparing,
                    None,
                ) {
                    apply_facial_preset(p, self.preset_id, self.preset_strength);
                    changed = Some("脸型预设");
                }
            });
        }
        changed
    }

    fn render_sub_tabs(&mut self, ui: &mut Ui, palette: Palette, p: &AdjustParams) {
        // 6 sub-tabs arranged 4 per row: 脸型 / 3D塑颜 / 眉毛 / 眼睛, then 鼻子 / 嘴巴
        let cols = 4;
        let gap = 4.;
        let tab_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
        for (row_idx, chunk) in FACE_RESHAPE_TABS.chunks(cols).enumerate() {
            if row_idx > 0 {
                ui.add_space(4.);
            }
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(gap, 0.);
                for (col_idx, tab) in chunk.iter().enumerate() {
                    let idx = row_idx * cols + col_idx;
                    let active = self.sub_tab == idx;
                    let tab_modified = tab.controls.iter().any(|c| {
                        c.is_modified(p) || c.children.iter().any(|child| child.is_modified(p))
                    });
                    let rect = ui.allocate_space(vec2(tab_w, 24.)).1;
                    let resp = ui
                        .interact(rect, ui.id().with(("reshape-tab", idx)), Sense::click())
                        .on_hover_cursor(CursorIcon::PointingHand);
                    if resp.clicked() {
                        self.sub_tab = idx;
                    }
                    let (fill, border, fg) =
                        pill_visuals(palette, active, resp.hovered(), ui.is_enabled());
                    ui.painter().rect(
                        rect,
                        4,
                        fill,
                        Stroke::new(1_f32, border),
                        StrokeKind::Inside,
                    );
                    ui.painter().text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        tab.label,
                        FontId::proportional(11.),
                        fg,
                    );
                    if tab_modified {
                        ui.painter().circle_filled(
                            rect.right_top() + vec2(-4., 4.),
                            2.,
                            palette.accent,
                        );
                    }
                }
            });
        }
    }
}
