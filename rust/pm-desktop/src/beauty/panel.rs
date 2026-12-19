//! Portrait beauty panel state and frame-level UI orchestration.
use super::{
    availability::{sanitize_panel_active_face, AvailabilityContext, Checks},
    face_reshape::FaceReshapeState,
    filter::FilterState,
    schema::{Section, SECTIONS_BOTTOM, SECTIONS_TOP},
    status::{render_status, PortraitStatus},
    widgets::control_with_children,
};
use crate::{adjust, library::widgets::Palette, masks::Masks, render::Worker};
use egui::{vec2, Align2, FontId, Rect, Ui};
use pm_engine::{project::PhotoEntry, AdjustParams};
use std::path::PathBuf;

pub struct Panel {
    checks: Checks,
    status: PortraitStatus,
    face_reshape: FaceReshapeState,
    filter: FilterState,
    last_photo: PathBuf,
}

impl Panel {
    pub fn new(worker: &Worker) -> Self {
        Self {
            checks: Checks::start(worker),
            status: PortraitStatus::default(),
            face_reshape: FaceReshapeState::new(),
            filter: FilterState::default(),
            last_photo: PathBuf::new(),
        }
    }

    pub fn recheck(&mut self, worker: &Worker) {
        if self.checks.recheck(worker) {
            self.status.ready = false;
        }
    }

    /// Keep the status outside the scroll area, at the same height as Adjust's tabs.
    pub fn status(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        masks: &mut Masks,
        loaded: bool,
        failed: bool,
        worker: &Worker,
    ) {
        render_status(
            ui,
            rect,
            &mut self.checks,
            &mut self.status,
            masks,
            loaded,
            failed,
            worker,
        );
    }

    pub fn controls(
        &mut self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        comparing: bool,
    ) -> Option<&'static str> {
        if self.last_photo != photo.path {
            self.last_photo = photo.path.clone();
            self.face_reshape.reset_preset();
        }
        let mut changed = None;
        let p = &mut photo.params;
        if sanitize_panel_active_face(
            p,
            self.status.ready,
            &self.status.selectable_faces,
            comparing,
        ) {
            changed = Some("切换人物");
        }
        self.face_reshape.sync_preset(p);

        ui.push_id(("beauty", &photo.path), |ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::ZERO;

            // Person selector + search & adjusted filter bar
            if let Some(label) = self.filter.toolbar(
                ui,
                self.status.faces_count,
                &self.status.selectable_faces,
                p,
                comparing,
            ) {
                changed = Some(label);
            }

            if let Some(term) = self.filter.filter_term() {
                let avail = self.availability();
                if let Some(label) = self.filter.filtered_controls(ui, avail, p, comparing, &term) {
                    changed = Some(label);
                }
                return;
            }

            // 1. 祛除瑕疵 & 2. 皮肤调整
            for section in SECTIONS_TOP {
                if let Some(label) = self.render_section(ui, section, p, comparing) {
                    changed = Some(label);
                }
            }

            // 3. 面部重塑 (脸型预设 + 6 分区 Tab + 对称液化)
            let avail = AvailabilityContext {
                checks: &self.checks,
                ready: self.status.ready,
                faces_count: self.status.faces_count,
            };
            if let Some(label) = self.face_reshape.render(ui, avail, p, comparing) {
                changed = Some(label);
            }

            // 4. 表情管理 · 5. 牙齿美化 · 6. 眼睛增强 · 7. 妆容调整 · 8. 头发调整 · 9. 手部美化 · 10. 脚部美化 · 11. 全身美型 · 12. 服装调整
            for section in SECTIONS_BOTTOM {
                if let Some(label) = self.render_section(ui, section, p, comparing) {
                    changed = Some(label);
                }
            }
        });
        changed
    }

    fn availability(&self) -> AvailabilityContext<'_> {
        AvailabilityContext {
            checks: &self.checks,
            ready: self.status.ready,
            faces_count: self.status.faces_count,
        }
    }

    fn render_section(
        &self,
        ui: &mut Ui,
        section: &'static Section,
        p: &mut AdjustParams,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let avail = self.availability();
        let count = section.fields().filter(|c| c.is_modified(p)).count();
        let reset = adjust::section_with_count(ui, section.title, section.default_open, count, |ui| {
            for &(title, controls) in section.groups {
                if !title.is_empty() {
                    let rect = ui.allocate_space(vec2(ui.available_width(), 24.)).1;
                    ui.painter().text(
                        rect.left_center(),
                        Align2::LEFT_CENTER,
                        title,
                        FontId::proportional(11.),
                        Palette::get(ui.ctx()).subtle,
                    );
                }
                if let Some(label) = super::widgets::skin_texture_presets(ui, avail, controls, p, comparing) {
                    changed = Some(label);
                }
                for c in controls {
                    if let Some(label) = control_with_children(ui, avail, c, p, comparing, false) {
                        changed = Some(label);
                    }
                }
            }
        });
        if reset && count != 0 && !comparing {
            for c in section.fields() {
                c.reset(p);
            }
            changed = Some(section.title);
        }
        changed
    }
}
