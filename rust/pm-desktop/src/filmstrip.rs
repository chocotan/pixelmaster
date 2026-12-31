mod batch;
mod controls;
mod culling;
mod gallery;
mod index;
mod selection;
mod tiles;

use crate::{
    i18n::{is_en, tr},
    library::{
        widgets::{text, Palette},
        Document,
    },
    widgets::{at, button, Look},
};
pub use batch::{BatchScope, BatchView};
use egui::{vec2, Key, ScrollArea, Ui, UiBuilder};
pub use index::Flag;
use index::{Filter, Sort, View};
use std::{collections::HashSet, path::PathBuf};

pub const THUMB_EDGE: u32 = 384;

const TOOLBAR_HEIGHT: f32 = crate::layout::STRIP_COLLAPSED;
const TILE_WIDTH: f32 = 94.;
const TILE_HEIGHT: f32 = 64.;
const TILE_STEP: f32 = TILE_WIDTH + 8.;

pub enum Action {
    Select(usize),
    Open(usize),
    PickFiles,
    PickFolder,
    Changed,
    ChangedNotice(String),
    CopySettings,
    PasteSettings,
    Sync,
    AiCull,
    Export,
    QuickExport,
    Remove(usize),
    RemoveMany(Vec<usize>),
    Reveal(PathBuf),
}

#[derive(Default)]
pub struct Filmstrip {
    pub cache: Option<pm_sdk::BackgroundCacheHandle>,
    pub reveal: bool,
    pub auto_advance: bool,
    // Sorted, unique project indices shared by gallery, filmstrip and export.
    pub selected: Vec<usize>,
    pub collapsed: bool,
    view: View,
    culling: culling::CullingState,
    thumbs: tiles::Thumbnails,
    photo_count: usize,
    removing: Option<usize>,
    anchor: Option<usize>,
    gallery_cols: usize,
    confirm_remove_many: Option<Vec<usize>>,
}

impl Filmstrip {
    pub fn is_culling_running(&self) -> bool {
        self.culling.is_running()
    }

    pub(crate) fn culling_has_results(&self) -> bool {
        self.culling.has_results()
    }

    pub(crate) fn visible_count(&self) -> usize {
        self.view.visible.len()
    }

    pub(crate) fn culling_counts_summary(&self, doc: &Document) -> (usize, usize, usize, usize) {
        let c = self.culling.counts(doc);
        (c.analyzed, c.best_picks, c.closed_eyes, c.blurry)
    }

    pub fn start_ai_culling(&mut self, ctx: &egui::Context, doc: &Document) {
        self.culling.start(ctx, doc);
    }

    fn prepare(&mut self, ui: &Ui, doc: &mut Document, active: usize) -> (Palette, Option<Action>) {
        self.thumbs.poll(ui.ctx());
        let cull_action = self.culling.poll(ui.ctx(), doc);
        let len = doc.project.photos.len();
        if self.photo_count != len {
            self.invalidate_view(|_, _| true);
        }
        self.sync_selection(active, len);
        self.photo_count = len;
        (Palette::get(ui.ctx()), cull_action)
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        doc: &mut Document,
        active: usize,
        canvas: &mut crate::canvas::Canvas,
        exported: &HashSet<PathBuf>,
    ) -> Option<Action> {
        let (p, poll_action) = self.prepare(ui, doc, active);
        let area = ui.available_rect_before_wrap();
        ui.advance_cursor_after_rect(area);
        let mut bar = ui.new_child(UiBuilder::new().id_salt("filmstrip").max_rect(area));
        bar.set_clip_rect(bar.clip_rect().intersect(area));
        let w = area.width();
        bar.painter().rect_filled(area, 0, p.base);
        for y in [0., TOOLBAR_HEIGHT - 1.] {
            bar.painter()
                .rect_filled(at(area, 0., y, w, 1.), 0, p.line_subtle);
        }
        let toolbar = at(area, 0., 0., w, TOOLBAR_HEIGHT.min(area.height()));
        let mut action = self
            .toolbar(&mut bar, toolbar, p, doc, active, canvas)
            .or(poll_action);
        if self.collapsed || area.height() <= TOOLBAR_HEIGHT {
            return self.batch_remove_modal(ui.ctx(), doc).or(action);
        }

        self.view.refresh(doc, &self.culling);
        let viewport = at(area, 0., TOOLBAR_HEIGHT, w, area.height() - TOOLBAR_HEIGHT);
        let n = self.view.visible.len();
        if n == 0 {
            let empty_project = doc.project.photos.is_empty();
            let label = if empty_project {
                "暂无照片"
            } else {
                "当前筛选无匹配照片"
            };
            let text_rect = text(
                &bar,
                viewport.left_center() + vec2(12., 0.),
                label,
                12.,
                p.muted,
            );
            if !empty_project && self.is_filtered() {
                let reset_rect = egui::Rect::from_min_size(
                    egui::pos2(text_rect.right() + 12., viewport.center().y - 12.),
                    vec2(96., 24.),
                );
                if button(&mut bar, reset_rect, "rotate-ccw", "显示全部", "清除筛选条件", Look::Box)
                    .clicked()
                {
                    self.reset_filter();
                }
            }
            return self.batch_remove_modal(ui.ctx(), doc).or(action);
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
        let width = n as f32 * TILE_STEP + 24.;
        let mut scroll = ScrollArea::horizontal()
            .id_salt("photos")
            .auto_shrink([false, false]);
        if std::mem::take(&mut self.reveal) {
            if let Some(pos) = self.view.position(active) {
                let center = 12. + pos as f32 * TILE_STEP + TILE_WIDTH * 0.5;
                let offset = center - w * 0.5;
                scroll = scroll.horizontal_scroll_offset(offset.clamp(0., (width - w).max(0.)));
            }
        }
        scroll.show_viewport(&mut row, |ui, view| {
            ui.set_min_size(vec2(width, viewport.height()));
            let start = ((view.left() - 12.) / TILE_STEP).floor().max(0.) as usize;
            let end = ((view.right() - 12.) / TILE_STEP).ceil().max(0.) as usize;
            for pos in start..end.min(n) {
                let r = at(
                    ui.min_rect(),
                    12. + TILE_STEP * pos as f32,
                    (viewport.height() - TILE_HEIGHT) * 0.5,
                    TILE_WIDTH,
                    TILE_HEIGHT,
                );
                action = self
                    .tile(ui, r, doc, active, pos, false, exported)
                    .or(action.take());
            }
        });
        self.thumbs
            .prefetch(ui.ctx(), doc, &self.view.visible, active, self.cache.as_ref());
        self.batch_remove_modal(ui.ctx(), doc).or(action)
    }

    pub(super) fn request_remove_many(&mut self, indices: Vec<usize>) {
        if indices.len() == 1 {
            return;
        }
        if !indices.is_empty() {
            self.confirm_remove_many = Some(indices);
        }
    }

    pub(super) fn batch_remove_modal(
        &mut self,
        ctx: &egui::Context,
        doc: &Document,
    ) -> Option<Action> {
        let indices = self.confirm_remove_many.clone()?;
        let valid: Vec<usize> = indices
            .into_iter()
            .filter(|&i| i < doc.project.photos.len())
            .collect();
        if valid.is_empty() {
            self.confirm_remove_many = None;
            return None;
        }
        let p = Palette::get(ctx);
        let mut confirmed = false;
        let mut cancelled = false;
        let modal = p
            .dialog(egui::Id::new("remove-many-photos"))
            .show(ctx, |ui| {
                ui.set_width(360.);
                ui.heading(if is_en() {
                    format!("Remove {} selected photo(s) from project?", valid.len())
                } else {
                    format!("从项目移除选中的 {} 张照片？", valid.len())
                });
                ui.label(tr(
                    "只移除项目中的照片及编辑记录，磁盘上的原始文件始终保留。",
                ));
                ui.add_space(4.);
                for &i in valid.iter().take(3) {
                    let name = doc.project.photos[i]
                        .path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy();
                    ui.colored_label(p.subtle, format!("• {name}"));
                }
                if valid.len() > 3 {
                    ui.colored_label(
                        p.subtle,
                        if is_en() {
                            format!("… and {} more", valid.len() - 3)
                        } else {
                            format!("… 另 {} 张", valid.len() - 3)
                        },
                    );
                }
                ui.add_space(8.);
                ui.horizontal(|ui| {
                    if ui.button(tr("取消")).clicked() {
                        cancelled = true;
                    }
                    if ui
                        .button(egui::RichText::new(tr("确认移除")).color(p.danger))
                        .clicked()
                    {
                        confirmed = true;
                    }
                });
                if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, Key::Enter)) {
                    confirmed = true;
                }
            });
        if cancelled || modal.should_close() {
            self.confirm_remove_many = None;
            None
        } else if confirmed {
            self.confirm_remove_many = None;
            Some(Action::RemoveMany(valid))
        } else {
            None
        }
    }
}
