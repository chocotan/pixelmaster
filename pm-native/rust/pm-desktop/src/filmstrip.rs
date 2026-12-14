mod controls;
mod gallery;
mod index;
mod selection;
mod tiles;

use crate::{
    library::{
        widgets::{text, Palette},
        Document,
    },
    widgets::at,
};
use egui::{vec2, ScrollArea, Ui, UiBuilder};
use index::{Filter, Flag, Sort, View};
use pm_render_contract::RenderExtent;
use std::path::PathBuf;

pub const THUMB_EDGE: u32 = 384;

pub enum Action {
    Select(usize),
    Open(usize),
    Import(Vec<PathBuf>),
    Changed,
    Sync,
    Remove(usize),
}

#[derive(Default)]
pub struct Filmstrip {
    pub cache: Option<pm_sdk::BackgroundCacheHandle>,
    pub reveal: bool,
    // Sorted, unique project indices shared by both views and export.
    pub selected: Vec<usize>,
    pub collapsed: bool,
    strip: View,
    grid: View,
    thumbs: tiles::Thumbnails,
    photo_count: usize,
    removing: Option<usize>,
}

impl Filmstrip {
    fn prepare(&mut self, ui: &Ui, doc: &Document, active: usize) -> Palette {
        self.thumbs.poll(ui.ctx());
        let len = doc.project.photos.len();
        // The owner resets Filmstrip on project changes. Invalidate even the hidden view on resize.
        if self.photo_count != len {
            self.invalidate_views(|_, _| true);
        }
        self.sync_selection(active, len);
        self.photo_count = len;
        Palette::get(ui.ctx())
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        doc: &mut Document,
        active: usize,
        size: Option<RenderExtent>,
    ) -> Option<Action> {
        let p = self.prepare(ui, doc, active);
        let area = ui.available_rect_before_wrap();
        ui.advance_cursor_after_rect(area);
        let mut bar = ui.new_child(UiBuilder::new().id_salt("filmstrip").max_rect(area));
        bar.set_clip_rect(bar.clip_rect().intersect(area));
        let w = area.width();
        bar.painter().rect_filled(area, 0, p.panel);
        for y in [0., 36.] {
            bar.painter().rect_filled(at(area, 0., y, w, 1.), 0, p.line);
        }
        let mut action = self.toolbar(&mut bar, area, p, doc, active, size);
        if self.collapsed || area.height() <= 37. {
            return action;
        }

        self.strip.refresh(doc);
        let viewport = at(area, 0., 37., w, 82.);
        let n = self.strip.visible.len();
        if n == 0 {
            let label = if doc.project.photos.is_empty() {
                "暂无照片，点击左侧「+」按钮导入图片或文件夹"
            } else {
                "当前筛选条件下无匹配照片"
            };
            text(
                &bar,
                viewport.left_center() + vec2(12., 0.),
                label,
                12.,
                p.muted,
            );
            return action;
        }
        let mut row = bar.new_child(UiBuilder::new().max_rect(viewport));
        row.set_clip_rect(row.clip_rect().intersect(viewport));
        if row.rect_contains_pointer(viewport) {
            row.input_mut(|i| {
                let d = &mut i.smooth_scroll_delta;
                if d.y.abs() > d.x.abs() {
                    d.x = d.y;
                    d.y = 0.;
                }
            });
        }
        const STEP: f32 = 72.;
        let width = n as f32 * STEP + 16.;
        let mut scroll = ScrollArea::horizontal()
            .id_salt("photos")
            .auto_shrink([false, false]);
        if std::mem::take(&mut self.reveal) {
            if let Some(pos) = self.strip.visible.iter().position(|&i| i == active) {
                let offset = pos as f32 * STEP + 44. - w * 0.5;
                scroll = scroll.horizontal_scroll_offset(offset.clamp(0., (width - w).max(0.)));
            }
        }
        scroll.show_viewport(&mut row, |ui, view| {
            ui.set_min_size(vec2(width, 82.));
            let start = ((view.left() - 12.) / STEP).floor() as usize;
            let end = ((view.right() - 12.) / STEP).ceil() as usize;
            for pos in start..end.min(n) {
                let r = at(ui.min_rect(), 12. + STEP * pos as f32, 9., 64., 64.);
                action = self.tile(ui, r, doc, active, pos, false).or(action.take());
            }
        });
        action
    }
}
