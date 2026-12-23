mod actions;
mod navigation;

use super::{Desktop, Leave};
use crate::{
    filmstrip::Action,
    layout::{GALLERY_TOP_BAR, STRIP_COLLAPSED, STRIP_HEIGHT, TOP_BAR},
    library::widgets::Palette,
    widgets::{at, button, line, Look},
};
use egui::{pos2, Rect, Ui};

const ACTIONS_WIDTH: f32 = 440.;

fn top_button(r: Rect, x: f32, width: f32) -> Rect {
    let h = if r.height() <= TOP_BAR { 30. } else { 36. };
    at(r, x, (r.height() - h) * 0.5, width, h)
}

impl Desktop {
    pub(super) fn top_bar(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        egui::TopBottomPanel::top("top")
            .frame(egui::Frame::NONE.fill(p.panel))
            .exact_height(if self.workspace.gallery {
                GALLERY_TOP_BAR
            } else {
                TOP_BAR
            })
            .show(ctx, |ui| {
                let r = ui.max_rect();
                line(
                    ui,
                    pos2(r.left(), r.bottom() - 0.5),
                    pos2(r.right(), r.bottom() - 0.5),
                );
                let enabled = self.file_op.is_none() && !self.editor.is_visual_modal_busy();
                if button(
                    ui,
                    top_button(r, 12., 90.),
                    "house",
                    "项目库",
                    "返回项目管理",
                    if enabled { Look::Flat } else { Look::Off },
                )
                .clicked()
                    && !self.editor.is_modal_busy()
                {
                    self.request_leave(ctx, Leave::Library);
                    return;
                }
                self.project_menu(ui, r, p);
                if self.doc.is_none() {
                    return;
                }
                self.workspace_tabs(ui, r, p);
                self.export_button(ui, r, enabled);

                let ready =
                    self.photo().is_some() && enabled && !self.editor.activity.is_composing();
                self.view_actions(ui, r, p, enabled);
                self.history_actions(ui, r, ready);
            });
    }

    pub(super) fn bottom(&mut self, ctx: &egui::Context) {
        let height = if self.strip.collapsed {
            STRIP_COLLAPSED
        } else {
            STRIP_HEIGHT
        };
        egui::TopBottomPanel::bottom("strip")
            .frame(egui::Frame::NONE.fill(ctx.style().visuals.panel_fill))
            .exact_height(height)
            .show(ctx, |ui| self.photos_ui(ui, false));
    }
    pub(super) fn gallery(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Palette::get(ctx).base))
            .show(ctx, |ui| self.photos_ui(ui, true));
    }
    fn photos_ui(&mut self, ui: &mut Ui, gallery: bool) {
        if self.strip.cache.is_none() {
            self.strip.cache = self.worker.cache_handle();
        }
        let busy = self.editor.is_modal_busy();
        let visual_busy = self.editor.is_visual_modal_busy();
        let doc = self.doc.as_mut().unwrap();
        if visual_busy {
            ui.disable();
        }
        let action = if gallery {
            self.strip.gallery(ui, doc, self.editor.index)
        } else {
            self.strip
                .show(ui, doc, self.editor.index, self.editor.canvas.size)
        };
        match action {
            // Ratings and flags have already changed the document before delayed dimming.
            Some(Action::Changed) => self.modified += 1,
            _ if busy => (),
            Some(Action::Open(i)) => {
                if self.finish_exclusive_activity(true) {
                    self.workspace.gallery = false;
                    if self.editor.index != i {
                        self.select(i);
                    }
                }
            }
            Some(Action::Select(i)) if self.editor.index != i => self.select(i),
            Some(Action::Import(paths)) => self.open_paths(ui.ctx(), paths),
            Some(Action::Sync) if self.finish_exclusive_activity(true) => {
                self.workspace.open_sync()
            }
            Some(Action::Remove(i)) if self.finish_exclusive_activity(true) => {
                self.workspace.remove = Some(i)
            }
            _ => (),
        }
    }
}
