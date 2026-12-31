//! Portrait beauty panel state and frame-level UI orchestration.
use super::{
    availability::{sanitize_panel_active_face, AvailabilityContext, Checks},
    face_reshape::FaceReshapeState,
    filter::FilterState,
    schema::{Section, NEUTRAL_GRAY_GROUP, SECTIONS_BOTTOM, SECTIONS_TOP},
    status::{render_status, PortraitStatus},
    widgets::control_with_children,
};
use crate::{adjust, i18n::tr, library::widgets::Palette, masks::Masks, render::Worker};
use egui::{vec2, Align2, FontId, Rect, Ui};
use pm_engine::{project::PhotoEntry, AdjustParams};
use std::path::PathBuf;

pub struct Panel {
    checks: Checks,
    status: PortraitStatus,
    face_reshape: FaceReshapeState,
    filter: FilterState,
    face_avatars: Vec<(u32, egui::TextureId)>,
    last_photo: PathBuf,
}

impl Panel {
    pub fn new(worker: &Worker) -> Self {
        Self {
            checks: Checks::start(worker),
            status: PortraitStatus::default(),
            face_reshape: FaceReshapeState::new(),
            filter: FilterState::default(),
            face_avatars: Vec::new(),
            last_photo: PathBuf::new(),
        }
    }

    pub fn is_modified(p: &AdjustParams) -> bool {
        super::schema::all_controls().any(|c| c.is_modified(p))
            || p.active_face >= 0.
            || p.role_beauty_enabled > 0.5
            || p.active_role_filter != 0
            || p.face_role_overrides.iter().any(|&c| c != 0)
            || p.skin_texture_overrides.iter().any(Option::is_some)
            || p.is_relight_active()
    }

    pub fn reset_all(p: &mut AdjustParams) -> bool {
        let mut changed = false;
        if p.active_face != -1. {
            p.active_face = -1.;
            changed = true;
        }
        if p.role_beauty_enabled > 0.5 {
            p.role_beauty_enabled = 0.;
            changed = true;
        }
        if p.active_role_filter != 0 {
            p.active_role_filter = 0;
            changed = true;
        }
        if p.face_role_overrides.iter().any(|&c| c != 0) {
            p.face_role_overrides = [0; 16];
            changed = true;
        }
        if p.skin_texture_overrides.iter().any(Option::is_some) {
            p.skin_texture_overrides.fill(None);
            changed = true;
        }
        if p.is_relight_active() || p.relight_enabled {
            p.reset_relight();
            changed = true;
        }
        for c in super::schema::all_controls() {
            if c.is_modified(p) {
                c.reset(p);
                changed = true;
            }
        }
        changed
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.status.ready
    }

    pub(crate) fn analysis_settled(&self) -> bool {
        self.status.analysis_settled
    }

    pub(crate) fn faces_count(&self) -> u32 {
        self.status.faces_count
    }

    pub fn recheck(&mut self, worker: &Worker) {
        if self.checks.recheck(worker) {
            self.status.ready = false;
        }
    }

    /// Poll analysis & model checks; returns true only when an inline status banner is rendered.
    pub fn status(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        masks: &mut Masks,
        loaded: bool,
        failed: bool,
        worker: &Worker,
    ) -> bool {
        let shown = render_status(
            ui,
            rect,
            &mut self.checks,
            &mut self.status,
            masks,
            loaded,
            failed,
            worker,
        );
        self.face_avatars.clear();
        for &face_idx in &self.status.selectable_faces {
            if let Some(tex) = masks.face_preview(face_idx) {
                self.face_avatars.push((face_idx, tex));
            }
        }
        shown
    }

    /// Sticky top bar inside the Beauty tab (person avatar switcher + borderless search bar),
    /// kept pinned outside the vertical `ScrollArea` so scrolled sliders never bleed under the header.
    pub fn sticky_toolbar(
        &mut self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        comparing: bool,
    ) -> Option<&'static str> {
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
        ui.push_id(("beauty-toolbar", &photo.path), |ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
            if let Some(label) = self.filter.toolbar(
                ui,
                self.status.faces_count,
                &self.status.selectable_faces,
                &self.face_avatars,
                &self.status.face_roles,
                p,
                comparing,
            ) {
                changed = Some(label);
            }
        });
        changed
    }

    pub fn controls(
        &mut self,
        ui: &mut Ui,
        photo: &mut PhotoEntry,
        comparing: bool,
    ) -> Option<&'static str> {
        if self.last_photo != photo.path {
            self.last_photo = photo.path.clone();
            self.face_reshape.on_photo_change(&photo.path, &photo.params);
        }
        let mut changed = None;
        let p = &mut photo.params;
        let pointer_down = ui.input(|i| i.pointer.any_down());
        self.face_reshape.sync_preset(p, pointer_down);

        ui.push_id(("beauty", &photo.path.clone()), |ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::ZERO;
            ui.add_space(4.);

            if let Some(term) = self.filter.filter_term() {
                let avail = AvailabilityContext {
                    checks: &self.checks,
                    ready: self.status.ready,
                    analysis_settled: self.status.analysis_settled,
                    faces_count: self.status.faces_count,
                };
                if let Some(label) =
                    self.filter
                        .filtered_controls(ui, avail, &mut photo.params, comparing, &term)
                {
                    changed = Some(label);
                }
                return;
            }

            // 1. 祛除瑕疵 & 2. 皮肤调整
            for section in SECTIONS_TOP {
                if let Some(label) = self.render_section(ui, section, photo, comparing) {
                    changed = Some(label);
                }
            }

            // 3. 面部重塑 (脸型预设 + 6 分区 Tab + 对称液化)
            let avail = AvailabilityContext {
                checks: &self.checks,
                ready: self.status.ready,
                analysis_settled: self.status.analysis_settled,
                faces_count: self.status.faces_count,
            };
            if let Some(label) = self.face_reshape.render(ui, avail, &mut photo.params, comparing) {
                changed = Some(label);
            }

            // 3.5 3D 人像打光
            if let Some(label) =
                super::relight::render_section(ui, &photo.path, &mut photo.params, comparing)
            {
                changed = Some(label);
            }

            // 4. 表情管理 · 5. 牙齿美化 · 6. 眼睛增强 · 7. 妆容调整 · 8. 头发调整 · 9. 手部美化 · 10. 脚部美化 · 11. 全身美型 · 12. 服装调整
            for section in SECTIONS_BOTTOM {
                if let Some(label) = self.render_section(ui, section, photo, comparing) {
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
            analysis_settled: self.status.analysis_settled,
            faces_count: self.status.faces_count,
        }
    }

    fn render_section(
        &self,
        ui: &mut Ui,
        section: &'static Section,
        photo: &mut PhotoEntry,
        comparing: bool,
    ) -> Option<&'static str> {
        let mut changed = None;
        let avail = self.availability();
        let count = section.fields().filter(|c| c.is_modified(&photo.params)).count();
        let photo_path = photo.path.clone();
        let p = &mut photo.params;
        let reset = adjust::section_with_bypass_params(
            ui,
            &photo_path,
            p,
            section.title,
            section.default_open,
            count,
            |p| {
                for c in section.fields() {
                    c.reset(p);
                }
            },
            |ui, p| {
                for &(title, controls) in section.groups {
                    let neutral_gray = title == NEUTRAL_GRAY_GROUP;
                    let header_rect = (!title.is_empty()).then(|| {
                        let rect = ui.allocate_space(vec2(ui.available_width(), 24.)).1;
                        ui.painter().text(
                            rect.left_center(),
                            Align2::LEFT_CENTER,
                            tr(title),
                            FontId::proportional(11.),
                            Palette::get(ui.ctx()).subtle,
                        );
                        rect
                    });
                    if let Some(label) = super::widgets::skin_texture_presets(
                        ui,
                        avail,
                        controls,
                        p,
                        comparing,
                        header_rect,
                    ) {
                        changed = Some(label);
                    }
                    for c in controls {
                        let show_details =
                            neutral_gray && c.children.iter().any(|child| child.is_modified(p));
                        if let Some(label) =
                            control_with_children(ui, avail, c, p, comparing, show_details)
                        {
                            changed = Some(label);
                        }
                    }
                }
            },
        );
        if reset && count != 0 && !comparing {
            for c in section.fields() {
                c.reset(p);
            }
            changed = Some(section.title);
        }
        changed
    }
}
