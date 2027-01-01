use super::{Action, Document, Filmstrip, Flag};
use crate::{
    i18n::{is_en, tr},
    icons::paint,
    library::widgets::{target, truncate, Palette},
    style,
    widgets::at,
};
use egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Rect, Stroke, StrokeKind, Ui,
    UiBuilder,
};
use pm_engine::project::PhotoEntry;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc,
    },
};

type Thumb = Result<egui::ColorImage, String>;

const MAX_CONCURRENT_DECODES: usize = 4;
const MAX_THUMB_QUEUE: usize = 64;
const MAX_THUMB_CACHE: usize = 1024;
const TARGET_THUMB_CACHE: usize = 896;

type ThumbJob = (
    u64,
    PathBuf,
    Option<pm_sdk::BackgroundCacheHandle>,
    mpsc::Sender<Thumb>,
    egui::Context,
);

struct ThumbPool {
    generation: Arc<AtomicU64>,
    queue: Arc<(
        std::sync::Mutex<std::collections::VecDeque<ThumbJob>>,
        std::sync::Condvar,
    )>,
}

impl ThumbPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<ThumbPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let generation = Arc::new(AtomicU64::new(1));
            let queue = Arc::new((
                std::sync::Mutex::new(std::collections::VecDeque::<ThumbJob>::with_capacity(
                    MAX_THUMB_QUEUE,
                )),
                std::sync::Condvar::new(),
            ));
            for i in 0..MAX_CONCURRENT_DECODES {
                let q = Arc::clone(&queue);
                let g = Arc::clone(&generation);
                let _ = std::thread::Builder::new()
                    .name(format!("pm-thumb-{i}"))
                    .spawn(move || loop {
                        let job = {
                            let mut guard = q.0.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(job) = guard.pop_back() {
                                    break job;
                                }
                                guard = q.1.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let (job_gen, path, cache, tx, ctx) = job;
                        if g.load(Ordering::Acquire) != job_gen {
                            continue;
                        }
                        let _ = tx.send(thumbnail(&path, cache).map_err(|e| e.to_string()));
                        ctx.request_repaint();
                    });
            }
            ThumbPool { generation, queue }
        })
    }

    fn next_generation(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn enqueue(&self, job: ThumbJob) {
        let mut guard = self.queue.0.lock().unwrap_or_else(|e| e.into_inner());
        while guard.len() >= MAX_THUMB_QUEUE {
            if let Some((_, _, _, old_tx, _)) = guard.pop_front() {
                drop(old_tx);
            }
        }
        guard.push_back(job);
        self.queue.1.notify_one();
    }
}

pub(super) struct Thumbnails {
    generation: u64,
    images: HashMap<PathBuf, (u64, Result<egui::TextureHandle, String>)>,
    pending: HashMap<PathBuf, mpsc::Receiver<Thumb>>,
    frame_clock: u64,
}

impl Default for Thumbnails {
    fn default() -> Self {
        Self {
            generation: ThumbPool::global().next_generation(),
            images: HashMap::new(),
            pending: HashMap::new(),
            frame_clock: 0,
        }
    }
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

/// Fast O(1) edit indicator covering global adjustments, curves, beauty, masks, crop, and manual tools.
pub(super) fn is_photo_edited(photo: &PhotoEntry) -> bool {
    if photo.history.cursor() > 0 {
        return true;
    }
    if crate::beauty::is_active(&photo.params)
        || photo.params.crop != Default::default()
        || !photo.local_curves.is_empty()
        || crate::masks::Masks::layer_count(photo) > 0
        || photo.dcp_profile_path().is_some()
        || photo.global_lut_path().is_some()
        || photo.lens_profile_override().is_some()
    {
        return true;
    }
    if photo
        .tool_state
        .as_object()
        .is_some_and(|m| m.values().any(|v| !v.is_null()))
    {
        return true;
    }
    if photo
        .curves
        .iter()
        .any(|c| c.len() != 2 || c[0] != (0., 0.) || c[1] != (1., 1.))
    {
        return true;
    }
    let p = &photo.params;
    p.exposure != 0.
        || p.creative_look_id > 0.5
        || p.global_lut_id > 0.5
        || ((p.color_match_stats.is_active() || photo.color_match_ref_path().is_some())
            && p.color_match_strength > 0.)
        || p.contrast != 0.
        || p.saturation != 0.
        || p.vibrance != 0.
        || p.temperature != 0.
        || p.tint != 0.
        || p.highlights != 0.
        || p.shadows != 0.
        || p.whites != 0.
        || p.blacks != 0.
        || p.clarity != 0.
        || p.dehaze != 0.
        || p.bw_enabled != 0.
        || p.profile_id != 0.
        || p.is_relight_active()
}

impl Thumbnails {
    pub(super) fn poll(&mut self, ctx: &egui::Context) {
        self.frame_clock = self.frame_clock.saturating_add(1);
        if self.pending.is_empty() {
            return;
        }
        let mut finished = Vec::new();
        for (path, rx) in &self.pending {
            match rx.try_recv() {
                Ok(image) => finished.push((path.clone(), image)),
                Err(mpsc::TryRecvError::Disconnected) => {
                    finished.push((path.clone(), Err("__evicted__".into())));
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }
        if finished.is_empty() {
            return;
        }
        for (path, image) in finished {
            self.pending.remove(&path);
            if let Err(ref msg) = image {
                if msg == "__evicted__" {
                    continue;
                }
            }
            let texture =
                image.map(|img| ctx.load_texture("thumb", img, egui::TextureOptions::LINEAR));
            self.images.insert(path, (self.frame_clock, texture));
        }
        if self.images.len() > MAX_THUMB_CACHE {
            let mut ages: Vec<(u64, PathBuf)> = self
                .images
                .iter()
                .map(|(path, (used, _))| (*used, path.clone()))
                .collect();
            ages.sort_unstable_by_key(|(used, _)| *used);
            let remove = self.images.len().saturating_sub(TARGET_THUMB_CACHE);
            for (_, path) in ages.into_iter().take(remove) {
                self.images.remove(&path);
            }
        }
        ctx.request_repaint();
    }

    fn enqueue(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        cache: Option<&pm_sdk::BackgroundCacheHandle>,
    ) {
        if self.images.contains_key(path) || self.pending.contains_key(path) {
            return;
        }
        let (tx, rx) = mpsc::channel();
        ThumbPool::global().enqueue((
            self.generation,
            path.to_owned(),
            cache.cloned(),
            tx,
            ctx.clone(),
        ));
        self.pending.insert(path.to_owned(), rx);
    }

    pub(super) fn prefetch(
        &mut self,
        ctx: &egui::Context,
        doc: &Document,
        visible: &[usize],
        active: usize,
        cache: Option<&pm_sdk::BackgroundCacheHandle>,
    ) {
        let Some(pos) = visible.iter().position(|&i| i == active) else {
            return;
        };
        for offset in [1isize, -1, 2, -2] {
            if let Some(target_pos) = pos.checked_add_signed(offset) {
                if let Some(&idx) = visible.get(target_pos) {
                    if let Some(photo) = doc.project.photos.get(idx) {
                        self.enqueue(ctx, &photo.path, cache);
                    }
                }
            }
        }
    }

    fn get(
        &mut self,
        ctx: &egui::Context,
        path: &Path,
        cache: Option<&pm_sdk::BackgroundCacheHandle>,
    ) -> Option<Result<&egui::TextureHandle, &str>> {
        if self.images.contains_key(path) {
            let (used, result) = self.images.get_mut(path).unwrap();
            *used = self.frame_clock;
            return Some(result.as_ref().map_err(String::as_str));
        }
        self.enqueue(ctx, path, cache);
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

    pub fn cached_thumbnail_texture(&self, path: &Path) -> Option<egui::TextureHandle> {
        let (_, texture) = self.thumbs.images.get(path)?;
        texture.as_ref().ok().cloned()
    }

    pub(super) fn tile(
        &mut self,
        ui: &mut Ui,
        r: Rect,
        doc: &mut Document,
        active: usize,
        pos: usize,
        grid: bool,
        exported: &HashSet<PathBuf>,
    ) -> Option<Action> {
        let p = Palette::get(ui.ctx());
        let index = self.view.visible[pos];
        let photo = &doc.project.photos[index];
        let photo_path = photo.path.clone();
        let name = photo_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let stacked_raw_jpeg = self.view.is_stacked_raw(index);
        let burst_stack = self.view.burst_stacks.get(&index).copied();
        let edited = is_photo_edited(photo);
        let is_exported = exported.contains(&photo_path);
        let flag = Flag::get(doc, index);
        let rating = doc.rating(index);
        let ui = &ui.new_child(UiBuilder::new().id_salt(("photo", grid, index)).max_rect(r));
        let current = index == active;
        let selected = !current && self.selected.binary_search(&index).is_ok();
        let hot = ui.rect_contains_pointer(r);
        let hit_rect = if grid {
            Rect::from_min_max(r.min, egui::pos2(r.max.x, r.bottom() - 32.))
        } else {
            r
        };
        let body = target(ui, hit_rect, &name, true);
        let stroke = if current {
            Stroke::new(2.0_f32, p.photo_active_border)
        } else if selected {
            Stroke::new(1.5_f32, p.accent)
        } else if hot {
            Stroke::new(1.0_f32, p.strong)
        } else if p.light || grid {
            Stroke::new(1.0_f32, p.line_subtle)
        } else {
            Stroke::NONE
        };
        let radius = if grid { style::R_MD } else { style::R_XS };
        let painter = ui.painter();
        painter.rect(
            r,
            radius,
            if selected {
                p.selected
            } else if grid {
                p.panel
            } else {
                p.stage
            },
            stroke,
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
        let thumb = self.thumbs.get(ui.ctx(), &photo_path, self.cache.as_ref());
        if let Some(Ok(tex)) = thumb {
            let scale = (image.size() / tex.size_vec2()).min_elem();
            let fitted = Rect::from_center_size(image.center(), tex.size_vec2() * scale);
            painter.rect_filled(image, corners, p.gallery_well);
            painter.add(
                egui::epaint::RectShape::filled(fitted, corners, Color32::WHITE)
                    .with_texture(tex.id(), Rect::from_min_max(pos2(0., 0.), pos2(1., 1.))),
            );
        } else {
            painter.rect_filled(image, corners, p.gallery_well);
            let s = if grid { 24. } else { 20. };
            paint(
                painter,
                Rect::from_center_size(image.center(), vec2(s, s)),
                "image",
                p.muted,
            );
        }
        if flag == Flag::Rejected {
            painter.rect_filled(image, corners, Color32::from_black_alpha(107));
        }
        let glass_bg = Color32::from_rgba_unmultiplied(16, 16, 20, 192);
        let badge_text = (pos + 1).to_string();
        let badge_w = badge_text.len() as f32 * 6. + if grid { 12. } else { 8. };
        let badge = if grid {
            at(image, 6., 6., badge_w, 19.)
        } else {
            at(image, 2., image.height() - 14., badge_w, 12.)
        };
        painter.rect_filled(badge, style::R_XS, glass_bg);
        painter.text(
            badge.center(),
            Align2::CENTER_CENTER,
            badge_text,
            FontId::monospace(10.),
            Color32::from_rgb(240, 240, 245),
        );
        if grid {
            let mut pill_x = badge.right() + 4.;
            if stacked_raw_jpeg {
                let rj = Rect::from_min_size(pos2(pill_x, badge.top()), vec2(44., 19.));
                painter.rect_filled(rj, style::R_XS, glass_bg);
                painter.text(
                    rj.center(),
                    Align2::CENTER_CENTER,
                    "RAW+J",
                    FontId::monospace(9.5),
                    Color32::from_rgb(147, 197, 253),
                );
                pill_x = rj.right() + 4.;
            }
            if edited {
                let ep = Rect::from_min_size(
                    pos2(pill_x, badge.top()),
                    vec2(if is_en() { 40. } else { 32. }, 19.),
                );
                painter.rect_filled(ep, style::R_XS, glass_bg);
                painter.text(
                    ep.center(),
                    Align2::CENTER_CENTER,
                    tr("已修"),
                    FontId::proportional(10.),
                    Color32::from_rgb(228, 196, 128),
                );
                pill_x = ep.right() + 4.;
            }
            if is_exported {
                let xp = Rect::from_min_size(
                    pos2(pill_x, badge.top()),
                    vec2(if is_en() { 52. } else { 42. }, 19.),
                );
                painter.rect_filled(xp, style::R_XS, glass_bg);
                painter.text(
                    xp.center(),
                    Align2::CENTER_CENTER,
                    tr("已导出"),
                    FontId::proportional(10.),
                    Color32::from_rgb(167, 243, 208),
                );
            }
        } else {
            // Compact filmstrip rating pill next to index number.
            if rating > 0 {
                let star_r = Rect::from_min_size(pos2(badge.right() + 2., badge.top()), vec2(22., 12.));
                painter.rect_filled(star_r, style::R_XS, glass_bg);
                painter.text(
                    star_r.center(),
                    Align2::CENTER_CENTER,
                    format!("★{rating}"),
                    FontId::proportional(9.),
                    Color32::from_rgb(228, 196, 128),
                );
            }
            // Bottom-right status dots: exported (green check) + edited (gold dot).
            let mut dot_x = image.right() - 7.;
            if is_exported {
                let center = pos2(dot_x, image.bottom() - 7.);
                painter.circle_filled(center, 5.5, p.success);
                paint(
                    painter,
                    Rect::from_center_size(center, vec2(8., 8.)),
                    "check",
                    p.on_accent,
                );
                dot_x -= 12.;
            }
            if edited {
                painter.circle_filled(pos2(dot_x, image.bottom() - 7.), 3.2, p.gold);
            }
        }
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
        } else if !grid && flag != Flag::Pending {
            let center = image.min + vec2(8., 8.);
            painter.circle_filled(center, 4., flag.color(p));
        }
        let (inset, size, glyph, hint) = if grid {
            (6., 24., "trash-2", "移除")
        } else {
            (2., 20., "x", "移除照片")
        };
        let close = at(image, image.width() - size - inset, inset, size, size);
        let remove = target(ui, close, hint, true).on_hover_text(tr(hint));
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
        let cull_res = self.culling.get(&photo_path);
        if let Some(res) = cull_res {
            if grid {
                super::culling::paint_grid_culling_badges(ui, image, p, res, selected);
            } else {
                super::culling::paint_strip_culling_indicator(ui, image, p, res);
            }
        }
        if let Some(Err(message)) = thumb {
            body.clone().on_hover_text(message);
        } else if !grid {
            let mut tip = name.clone();
            if edited {
                tip.push_str(if is_en() { " · Edited" } else { " · 已修" });
            }
            if is_exported {
                tip.push_str(if is_en() { " · Exported" } else { " · 已导出" });
            }
            if flag != Flag::Pending {
                tip.push_str(&format!(" · {}", flag.label()));
            }
            if let Some(res) = cull_res {
                tip.push('\n');
                tip.push_str(&super::culling::culling_tooltip_summary(res));
            }
            body.clone().on_hover_text(tip);
        } else if let Some(res) = cull_res {
            body.clone()
                .on_hover_text(format!("{name}\n{}", super::culling::culling_tooltip_summary(res)));
        }

        let mut context_action = None;
        if body.secondary_clicked() && self.selected.binary_search(&index).is_err() {
            self.selected.clear();
            self.selected.push(index);
            self.anchor = Some(index);
            self.view.hidden_selected = None;
            context_action = Some(Action::Select(index));
        }
        body.context_menu(|ui| {
            ui.set_min_width(if is_en() { 210. } else { 176. });
            let total_photos = doc.project.photos.len();
            let in_selection = self.selected.binary_search(&index).is_ok();
            let multi_count = if in_selection && self.selected.len() > 1 {
                self.selected.len()
            } else {
                1
            };
            let export_label = if multi_count > 1 {
                if is_en() {
                    format!("Export Selected ({multi_count})…")
                } else {
                    format!("导出已选 ({multi_count} 张)…")
                }
            } else {
                tr("导出此照片…").into()
            };
            if ui.button(export_label).clicked() {
                context_action = Some(Action::Export);
                ui.close_menu();
            }
            let quick_label = if multi_count > 1 {
                if is_en() {
                    format!("Quick Export Selected ({multi_count})")
                } else {
                    format!("快速导出已选 ({multi_count} 张)")
                }
            } else {
                tr("快速导出（沿用上次设置）").into()
            };
            if ui.button(quick_label).clicked() {
                context_action = Some(Action::QuickExport);
                ui.close_menu();
            }
            if ui.button(tr("复制参数    Ctrl + Shift + C")).clicked() {
                context_action = Some(Action::CopySettings);
                ui.close_menu();
            }
            let paste_label = if multi_count > 1 {
                if is_en() {
                    format!("Paste Settings to {multi_count} Photos    Ctrl + Shift + V")
                } else {
                    format!("粘贴参数到已选 ({multi_count} 张)    Ctrl + Shift + V")
                }
            } else {
                tr("粘贴参数    Ctrl + Shift + V").into()
            };
            if ui.button(paste_label).clicked() {
                context_action = Some(Action::PasteSettings);
                ui.close_menu();
            }
            if total_photos > 1 && ui.button(tr("同步设置…    Ctrl + Shift + S")).clicked() {
                context_action = Some(Action::Sync);
                ui.close_menu();
            }
            ui.separator();
            let targets: Vec<usize> = if multi_count > 1 {
                self.selected.clone()
            } else {
                vec![index]
            };
            for f in Flag::ALL {
                let label = if multi_count > 1 {
                    if is_en() {
                        format!("Mark as {} ({multi_count})", f.label())
                    } else {
                        format!("标记为「{}」({multi_count} 张)", f.label())
                    }
                } else if is_en() {
                    format!("Mark as {}", f.label())
                } else {
                    format!("标记为「{}」", f.label())
                };
                if ui.button(label).clicked() {
                    let changed = self.set_flag_many(doc, &targets, f);
                    if changed > 0 {
                        context_action = Some(if multi_count > 1 {
                            Action::ChangedNotice(if is_en() {
                                format!("Marked {changed} photo(s) as {}", f.label())
                            } else {
                                format!("已将 {changed} 张照片标记为「{}」", f.label())
                            })
                        } else {
                            Action::Changed
                        });
                    }
                    ui.close_menu();
                }
            }
            ui.menu_button(tr("设置评分"), |ui| {
                for star in 0..=5u8 {
                    let text = if star == 0 {
                        tr("清除评分").to_owned()
                    } else {
                        "★".repeat(star as usize)
                    };
                    if ui.button(text).clicked() {
                        let changed = self.set_rating_many(doc, &targets, star);
                        if changed > 0 {
                            context_action = Some(if multi_count > 1 {
                                Action::ChangedNotice(if star == 0 {
                                    if is_en() {
                                        format!("Cleared ratings on {changed} photo(s)")
                                    } else {
                                        format!("已清除 {changed} 张照片的评分")
                                    }
                                } else if is_en() {
                                    format!("Rated {changed} photo(s) {star} star(s)")
                                } else {
                                    format!("已将 {changed} 张照片评为 {star} 星")
                                })
                            } else {
                                Action::Changed
                            });
                        }
                        ui.close_menu();
                    }
                }
            });
            ui.separator();
            if ui.button(tr("在文件管理器中显示原图")).clicked() {
                context_action = Some(Action::Reveal(photo_path.clone()));
                ui.close_menu();
            }
            let rm_label = if multi_count > 1 {
                if is_en() {
                    format!("Remove {multi_count} Selected Photos…")
                } else {
                    format!("批量移除已选 ({multi_count} 张)…")
                }
            } else {
                tr("从项目移除此照片…").into()
            };
            if ui
                .button(egui::RichText::new(rm_label).color(p.danger))
                .clicked()
            {
                if multi_count > 1 {
                    self.request_remove_many(targets);
                } else {
                    context_action = Some(Action::Remove(index));
                }
                ui.close_menu();
            }
        });
        if context_action.is_some() {
            return context_action;
        }

        if grid {
            let file = at(r, 10., image.height() + 10., r.width() - 20., 17.);
            truncate(ui, file, &name, FontId::proportional(13.), p.text);
            if ui.rect_contains_pointer(file) {
                body.clone().on_hover_text(name.as_str());
            }
            let rating_rect = at(r, 10., r.height() - 28., 98., 18.);
            let changed = if rating > 0 || hot || ui.rect_contains_pointer(rating_rect) {
                self.stars(ui, p, doc, index, rating_rect, false)
            } else {
                None
            };
            let label_w = if is_en() { 48. } else { 32. };
            let label = at(r, r.width() - label_w - 10., r.height() - 29., label_w, 19.);
            let title = "点击切换入选 / 淘汰 / 待定";
            let cycle = target(ui, label, title, true).on_hover_text(tr(title));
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
        if let Some((gid, gsize, expanded)) = burst_stack {
            let label = if expanded {
                if is_en() {
                    format!("−Burst ×{gsize}")
                } else {
                    format!("收起 ×{gsize}")
                }
            } else if is_en() {
                format!("Burst ×{gsize}")
            } else {
                format!("连拍 ×{gsize}")
            };
            let bw = label.chars().count() as f32 * if grid { 7.5 } else { 6.5 } + 10.;
            let br = if grid {
                Rect::from_min_size(pos2(image.right() - bw - 34., badge.top()), vec2(bw, 19.))
            } else {
                Rect::from_min_size(pos2(badge.right() + 3., badge.top()), vec2(bw, 13.))
            };
            let burst_resp = target(ui, br, &label, true).on_hover_text(tr(
                "点击展开或折叠该连拍组",
            ));
            painter.rect_filled(
                br,
                style::R_XS,
                if burst_resp.hovered() {
                    p.accent
                } else {
                    glass_bg
                },
            );
            painter.text(
                br.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(if grid { 10. } else { 9. }),
                if burst_resp.hovered() {
                    p.on_accent
                } else {
                    Color32::from_rgb(228, 196, 128)
                },
            );
            if burst_resp.clicked() {
                self.culling.toggle_burst_group_expanded(gid);
                ui.ctx().request_repaint();
                return None;
            }
        }
        if body.clicked() && !remove.hovered() {
            self.select(ui, active, pos, grid && body.double_clicked())
        } else {
            None
        }
    }
}
