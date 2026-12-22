use super::{Action, Document, Filmstrip, Flag};
use crate::{
    icons::paint,
    library::widgets::{target, truncate, Palette},
    widgets::at,
};
use egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Rect, StrokeKind, Ui, UiBuilder,
};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::mpsc,
};

type Thumb = Result<egui::ColorImage, String>;

#[derive(Default)]
pub(super) struct Thumbnails {
    images: HashMap<PathBuf, (u64, Result<egui::TextureHandle, String>)>,
    pending: Option<(PathBuf, mpsc::Receiver<Thumb>)>,
    clock: u64,
}

fn thumbnail(
    path: &Path,
    cache: Option<pm_sdk::BackgroundCacheHandle>,
) -> anyhow::Result<egui::ColorImage> {
    let raw = if let Some(cache) = cache {
        cache.read_thumbnail_cached(path, super::THUMB_EDGE)?
    } else {
        pm_engine::decode::thumbnail(path, super::THUMB_EDGE)?
    };
    let rgb = image::load_from_memory(&raw)?.into_rgb8();
    Ok(egui::ColorImage::from_rgb(
        [rgb.width() as usize, rgb.height() as usize],
        &rgb,
    ))
}

impl Thumbnails {
    pub(super) fn poll(&mut self, ctx: &egui::Context) {
        let Some((path, rx)) = &self.pending else {
            return;
        };
        let image = match rx.try_recv() {
            Ok(image) => image,
            Err(mpsc::TryRecvError::Disconnected) => Err("缩略图加载中断".into()),
            Err(mpsc::TryRecvError::Empty) => return,
        };
        if self.images.len() >= 128 {
            let cutoff = self.clock.saturating_sub(96);
            self.images.retain(|_, (used, _)| *used >= cutoff);
        }
        let texture =
            image.map(|image| ctx.load_texture("thumb", image, egui::TextureOptions::LINEAR));
        self.images.insert(path.clone(), (self.clock, texture));
        self.pending = None;
        ctx.request_repaint();
    }

    fn get(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        cache: Option<&pm_sdk::BackgroundCacheHandle>,
    ) -> Option<Result<&egui::TextureHandle, &str>> {
        self.clock += 1;
        if let Some((used, result)) = self.images.get_mut(path) {
            *used = self.clock;
            return Some(result.as_ref().map_err(String::as_str));
        }
        if self.pending.is_none() {
            let ctx = ctx.clone();
            let path = path.to_owned();
            let cache = cache.cloned();
            let (tx, rx) = mpsc::channel();
            self.pending = Some((path.clone(), rx));
            std::thread::spawn(move || {
                let _ = tx.send(thumbnail(&path, cache).map_err(|e| e.to_string()));
                ctx.request_repaint();
            });
        }
        None
    }
}

impl Filmstrip {
    pub fn cached_thumbnail(&self, path: &Path) -> Option<egui::load::SizedTexture> {
        let (_, texture) = self.thumbs.images.get(path)?;
        texture
            .as_ref()
            .ok()
            .map(egui::load::SizedTexture::from_handle)
    }

    pub(super) fn tile(
        &mut self,
        ui: &mut Ui,
        r: Rect,
        doc: &mut Document,
        active: usize,
        pos: usize,
        grid: bool,
    ) -> Option<Action> {
        let p = Palette::get(ui.ctx());
        let index = self.view.visible[pos];
        let photo = &doc.project.photos[index];
        let name = photo.path.file_name().unwrap_or_default().to_string_lossy();
        let ui = &ui.new_child(UiBuilder::new().id_salt(("photo", grid, index)).max_rect(r));
        let current = index == active;
        let selected = !current && self.selected.binary_search(&index).is_ok();
        let hot = ui.rect_contains_pointer(r);
        let body = target(ui, r, &name, true);
        let border = if current || selected {
            p.accent
        } else if hot {
            p.strong
        } else if grid {
            p.line
        } else {
            p.base
        };
        let radius = if grid { 8 } else { 4 };
        let painter = ui.painter();
        painter.rect(
            r,
            radius,
            if selected { p.selected } else { p.panel },
            (if current { 2. } else { 1. }, border),
            StrokeKind::Inside,
        );
        let mut image = r.shrink(2.);
        if grid {
            image.max.y = r.bottom() - 57.;
        }
        let corners = if grid {
            CornerRadius {
                nw: 6,
                ne: 6,
                sw: 0,
                se: 0,
            }
        } else {
            CornerRadius::same(2)
        };
        let thumb = self.thumbs.get(ui.ctx(), &photo.path, self.cache.as_ref());
        if let Some(Ok(tex)) = thumb {
            let scale = (image.size() / tex.size_vec2()).min_elem();
            let fitted = Rect::from_center_size(image.center(), tex.size_vec2() * scale);
            painter.rect_filled(image, corners, p.stage);
            painter.add(
                egui::epaint::RectShape::filled(fitted, corners, Color32::WHITE)
                    .with_texture(tex.id(), Rect::from_min_max(pos2(0., 0.), pos2(1., 1.))),
            );
        } else {
            painter.rect_filled(image, corners, p.base);
            let s = if grid { 24. } else { 20. };
            paint(
                painter,
                Rect::from_center_size(image.center(), vec2(s, s)),
                "image",
                p.muted,
            );
        }
        let badge_text = (pos + 1).to_string();
        let badge_w = badge_text.len() as f32 * 6. + if grid { 12. } else { 8. };
        let badge = if grid {
            at(image, 6., 6., badge_w, 19.)
        } else {
            at(image, 2., image.height() - 14., badge_w, 12.)
        };
        painter.rect_filled(
            badge,
            4,
            Color32::from_black_alpha(if grid { 179 } else { 153 }),
        );
        painter.text(
            badge.center(),
            Align2::CENTER_CENTER,
            badge_text,
            FontId::monospace(10.),
            Color32::WHITE,
        );
        if selected {
            let center = if grid {
                image.left_bottom() + vec2(14., -14.)
            } else {
                image.min + vec2(10., 10.)
            };
            painter.circle_filled(center, 8., p.accent);
            paint(
                painter,
                Rect::from_center_size(center, vec2(10., 10.)),
                "check",
                p.on_accent,
            );
        }
        if !grid
            && ["manualLiquify", "manualRepair"]
                .iter()
                .any(|&key| photo.tool_state.get(key).is_some_and(|v| !v.is_null()))
        {
            painter.circle_filled(image.right_bottom() - vec2(7., 7.), 3., p.gold);
        }
        let (inset, size, glyph, hint) = if grid {
            (6., 24., "trash-2", "移除")
        } else {
            (2., 20., "x", "移除照片")
        };
        let close = at(image, image.width() - size - inset, inset, size, size);
        let remove = target(ui, close, hint, true).on_hover_text(hint);
        if hot || remove.has_focus() {
            let bg = if remove.hovered() {
                p.danger
            } else {
                Color32::from_black_alpha(if grid { 191 } else { 204 })
            };
            painter.circle_filled(close.center(), size / 2., bg);
            paint(
                painter,
                Rect::from_center_size(close.center(), vec2(12., 12.)),
                glyph,
                if remove.hovered() {
                    p.on_accent
                } else {
                    Color32::WHITE
                },
            );
        }
        if remove.clicked() {
            return Some(Action::Remove(index));
        }
        if let Some(Err(message)) = thumb {
            body.clone().on_hover_text(message);
        } else if !grid {
            body.clone()
                .on_hover_text(format!("{name}（Ctrl/Shift 点击多选）"));
        }
        if grid {
            let file = at(r, 10., image.height() + 10., r.width() - 20., 17.);
            truncate(ui, file, &name, FontId::proportional(13.), p.text);
            if ui.rect_contains_pointer(file) {
                body.clone().on_hover_text(name.as_ref());
            }
            let rating = at(r, 10., r.height() - 28., 98., 18.);
            let changed = self.stars(ui, p, doc, index, rating);
            let flag = Flag::get(doc, index);
            let label = at(r, r.width() - 42., r.height() - 29., 32., 19.);
            let title = "点击切换入选 / 淘汰 / 待定";
            let cycle = target(ui, label, title, true).on_hover_text(title);
            if cycle.hovered() {
                painter.rect_filled(label, 4, p.hover);
            }
            painter.text(
                label.center(),
                Align2::CENTER_CENTER,
                flag.label(),
                FontId::proportional(10.),
                flag.color(p),
            );
            if cycle.clicked() {
                let next = match flag {
                    Flag::Pending => Flag::Picked,
                    Flag::Picked => Flag::Rejected,
                    Flag::Rejected => Flag::Pending,
                };
                ui.ctx().request_repaint();
                return self.set_flag(doc, index, next);
            }
            if changed.is_some() {
                return changed;
            }
        }
        if body.clicked() {
            self.select(ui, active, pos, grid && body.double_clicked())
        } else {
            None
        }
    }
}
