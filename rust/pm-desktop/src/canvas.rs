use crate::shortcuts::CommandId as Cmd;
mod histogram;
pub(crate) use histogram::HistogramBins;

use crate::{
    library::widgets::Palette,
    render::{Frame, Target},
};
use egui::{self, Color32, Pos2, Rect, Sense, TextureHandle, TextureOptions, Vec2};
use pm_render_contract::RenderExtent;
use pm_sdk::ViewportRect;
use std::time::{Duration, Instant};

const UV: Rect = Rect {
    min: Pos2::ZERO,
    max: Pos2::new(1., 1.),
};
const VIEW_SETTLE: Duration = Duration::from_millis(90);
const ZOOM_HISTORY_BYTES: usize = 96 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
struct OverviewMeta {
    source: u64,
    edit: u64,
    size: RenderExtent,
    original: bool,
    liquify_compare: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct KeptView {
    pub scale: f32,
    pub center_uv: [f32; 2],
}

pub struct CanvasView {
    viewport: Rect,
    bounds: Rect,
    response: egui::Response,
    panning: bool,
    split_hover: bool,
}

#[derive(Default)]
pub struct Canvas {
    pub displayed: Option<Target>,
    pub size: Option<RenderExtent>,
    // Thumbnail/fast-preview extent shown before the first authoritative frame lands.
    // Never written to `size` so zoom/pan and direct GPU tiles never use proxy coordinates.
    proxy_size: Option<RenderExtent>,
    // Comparison never overwrites the edited GPU texture or its zoom tile.
    // Keep just one matching neutral view and the identity of the edited one.
    original_view: Option<(Target, TextureHandle)>,
    edited_view: Option<Target>,
    direct: Option<egui::TextureId>,
    direct_tile: Option<egui::TextureId>,
    overview: Option<TextureHandle>,
    overview_source: Option<u64>,
    overview_extent: Option<RenderExtent>,
    overview_meta: Option<OverviewMeta>,
    overview_pixels: Option<(OverviewMeta, std::sync::Arc<egui::ColorImage>)>,
    settled_overview: Option<Target>,
    zoom_history: Vec<(Target, TextureHandle)>,
    // The current uncropped texture can show the confirmed crop immediately while
    // the worker rebuilds geometry-dependent materials. It is never an export input.
    crop_preview: Option<(pm_engine::crop::CropFrame, pm_engine::crop::SourceSize)>,
    tile: Option<TextureHandle>,
    tile_target: Option<Target>,
    tile_pixels: Option<(Target, std::sync::Arc<egui::ColorImage>)>,
    live_liquify: Option<(egui::TextureId, Option<ViewportRect>)>,
    overlay: Option<TextureHandle>,
    area: Vec2,
    dpi: f32,
    pan: Vec2,
    last_viewport_center: Option<Pos2>,
    zoom: Option<f32>,
    scale: f32,
    view_motion: Option<Instant>,
    panning: bool,
    pub keep_view_on_switch: bool,
    pending_kept_view: Option<KeptView>,
    pub original: bool,
    pub split: bool,
    split_at: Option<f32>,
    neutral: Option<TextureHandle>,
    last_photo_rect: Option<Rect>,
    last_canvas_bounds: Option<Rect>,
    pub histogram: histogram::Histogram,
}

fn upload(ctx: &egui::Context, texture: &mut Option<TextureHandle>, pixels: egui::ColorImage) {
    if let Some(texture) = texture {
        texture.set(pixels, TextureOptions::LINEAR);
    } else {
        *texture = Some(ctx.load_texture("photo", pixels, TextureOptions::LINEAR));
    }
}

fn upload_shared(
    ctx: &egui::Context,
    texture: &mut Option<TextureHandle>,
    pixels: &std::sync::Arc<egui::ColorImage>,
) {
    let data = egui::ImageData::Color(std::sync::Arc::clone(pixels));
    if let Some(texture) = texture {
        texture.set(data, TextureOptions::LINEAR);
    } else {
        *texture = Some(ctx.load_texture("photo", data, TextureOptions::LINEAR));
    }
}

impl Canvas {
    /// Draw the full, unframed texture once. Crop handles and rotation only change
    /// the screen-space transform, never the RAW decode or preview raster.
    pub fn composition(
        &mut self,
        ui: &mut egui::Ui,
        draft: &mut crate::composition::Composition,
    ) -> bool {
        const HANDLE_MARGIN: f32 = 30.;
        let (bounds, response) =
            ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        let painter = ui.painter_at(bounds);
        let work = bounds.shrink(HANDLE_MARGIN);
        self.area = work.size();
        self.dpi = ui.ctx().pixels_per_point();
        let Some(texture) = self
            .direct
            .or_else(|| self.overview.as_ref().map(TextureHandle::id))
        else {
            painter.text(
                bounds.center(),
                egui::Align2::CENTER_CENTER,
                crate::i18n::tr("正在准备照片…"),
                egui::FontId::proportional(14.),
                Palette::get(ui.ctx()).muted,
            );
            return false;
        };
        let (rect, mesh) = draft.scene(texture, work, self.dpi);
        painter.add(mesh);
        !draft.busy() && draft.overlay(&response, &painter, rect)
    }

    pub fn confirm_crop(
        &mut self,
        crop: pm_engine::crop::CropSettings,
        source: pm_engine::crop::SourceSize,
    ) -> bool {
        let Ok(frame) = crop.frame(source) else {
            return false;
        };
        let (w, h) = frame.native_size();
        let Ok(size) = RenderExtent::source(w, h) else {
            return false;
        };
        let full = self
            .size
            .is_some_and(|s| (s.width, s.height) == (source.width, source.height))
            && self
                .overview_meta
                .is_some_and(|m| !m.original && !m.liquify_compare)
            && (self.direct.is_some() || self.overview.is_some());
        self.size = Some(size);
        self.proxy_size = None;
        self.displayed = None;
        self.invalidate_comparison();
        self.tile_target = None;
        self.tile = None;
        self.tile_pixels = None;
        self.direct_tile = None;
        self.neutral = None;
        self.overlay = None;
        self.live_liquify = None;
        self.crop_preview = full.then_some((frame, source));
        if !full {
            self.direct = None;
            self.overview = None;
            self.overview_pixels = None;
        }
        self.overview_meta = None;
        self.overview_source = None;
        self.overview_extent = None;
        full
    }

    pub fn invalidate_comparison(&mut self) {
        self.original_view = None;
        self.edited_view = None;
        self.settled_overview = None;
        self.zoom_history.clear();
    }

    // Only managed texture handles can be held independently. Direct tiles
    // reuse one mutable binding and must never be parked under an older key.
    fn park_tile(&mut self, next: Target) {
        let Some(old) = self.tile_target.take() else {
            return;
        };
        if old.edit != next.edit
            || old.source != next.source
            || old.interactive
            || old.split
            || old.original
            || old.liquify_compare
            || old == next
        {
            return;
        }
        if let Some(texture) = self.tile.take() {
            self.zoom_history.push((old, texture));
            let mut bytes: usize = self.zoom_history.iter().map(|(_, t)| t.byte_size()).sum();
            while bytes > ZOOM_HISTORY_BYTES || self.zoom_history.len() > 4 {
                bytes -= self.zoom_history.remove(0).1.byte_size();
            }
        }
    }

    pub fn restore_zoom(&mut self, target: Target) -> bool {
        if target.interactive
            || target.original
            || target.split
            || target.liquify_compare
            || self.displayed == Some(target)
            || self.displayed.is_none_or(|t| t.original)
            || self.crop_preview.is_some()
        {
            return false;
        }
        if target.region.is_none() {
            if self.settled_overview != Some(target) || self.overview_meta.is_none() {
                return false;
            }
            self.park_tile(target);
            self.tile = None;
            self.direct_tile = None;
        } else {
            let Some(i) = self.zoom_history.iter().position(|(t, _)| *t == target) else {
                return false;
            };
            let (_, texture) = self.zoom_history.remove(i);
            self.park_tile(target);
            self.tile = Some(texture);
            self.tile_target = Some(target);
            self.direct_tile = None;
        }
        self.neutral = None;
        self.edited(target);
        true
    }

    pub fn restore_comparison(&mut self, target: Target) -> bool {
        let Some(previous) = self.displayed else {
            return false;
        };
        if previous.original == target.original || target.interactive {
            return false;
        }
        if target.original {
            let matched = self.original_view.as_mut().is_some_and(|(saved, _)| {
                let same_view = saved.source == target.source
                    && saved.edge == target.edge
                    && saved.region == target.region;
                if same_view {
                    *saved = target;
                }
                same_view
            });
            if !matched {
                // Split view already rendered the exact same neutral viewport.
                let split = Target {
                    original: false,
                    split: true,
                    liquify_compare: previous.liquify_compare,
                    ..target
                };
                let Some(texture) = self.neutral.as_ref().filter(|_| previous == split) else {
                    return false;
                };
                self.original_view = Some((target, texture.clone()));
            }
        } else if self.edited_view != Some(target) {
            return false;
        }
        self.displayed = Some(target);
        true
    }

    fn edited(&mut self, target: Target) {
        self.zoom_history
            .retain(|(old, _)| old.source == target.source && old.edit == target.edit);
        if target.region.is_none() {
            self.settled_overview =
                (!target.interactive && !target.split && !target.liquify_compare).then_some(target);
        }
        if self.original_view.as_ref().is_some_and(|(saved, _)| {
            saved.source != target.source
                || saved.edge != target.edge
                || saved.region != target.region
        }) {
            self.original_view = None;
        }
        self.edited_view = Some(target);
        self.displayed = Some(target);
    }

    /// Cache a finished edited render while `original` comparison is still held so releasing
    /// `按住原图` switches immediately via `restore_comparison()` with 0 ms SDK work.
    pub fn stash_edited(&mut self, ctx: &egui::Context, frame: Frame) {
        let displayed = self.displayed;
        self.present(ctx, frame);
        if displayed.is_some_and(|t| t.original) {
            self.displayed = displayed;
        }
    }

    pub fn set_overlay(&mut self, overlay: Option<TextureHandle>) {
        self.overlay = overlay;
    }

    pub fn set_live_liquify(&mut self, live: Option<(egui::TextureId, Option<ViewportRect>)>) {
        self.live_liquify = live;
    }

    pub fn base_pixels_for(
        &self,
        source: u64,
        edit: u64,
        region: Option<ViewportRect>,
    ) -> Option<std::sync::Arc<egui::ColorImage>> {
        if let Some(r) = region {
            self.tile_pixels
                .as_ref()
                .filter(|(t, _)| {
                    t.source == source
                        && t.edit == edit
                        && t.region == Some(r)
                        && !t.original
                        && !t.split
                })
                .map(|(_, img)| std::sync::Arc::clone(img))
        } else {
            self.overview_pixels
                .as_ref()
                .filter(|(m, _)| m.source == source && m.edit == edit && !m.original)
                .map(|(_, img)| std::sync::Arc::clone(img))
        }
    }

    pub fn has_direct_for(&self, source: u64, edit: u64, region: Option<ViewportRect>) -> bool {
        if let Some(r) = region {
            self.direct_tile.is_some()
                && self.tile_target.is_some_and(|t| {
                    t.source == source
                        && t.edit == edit
                        && t.region == Some(r)
                        && !t.original
                        && !t.split
                })
        } else {
            self.direct.is_some()
                && self
                    .overview_meta
                    .is_some_and(|m| m.source == source && m.edit == edit && !m.original)
        }
    }

    pub fn view_moving(&self) -> bool {
        self.view_motion
            .is_some_and(|at| at.elapsed() < VIEW_SETTLE)
    }

    pub fn has_current_overview(
        &self,
        source: u64,
        edit: u64,
        original: bool,
        liquify_compare: bool,
    ) -> bool {
        (self.direct.is_some() || self.overview.is_some())
            && self.overview_meta.is_some_and(|m| {
                m.source == source
                    && m.edit == edit
                    && m.original == original
                    && m.liquify_compare == liquify_compare
                    && self.size == Some(m.size)
            })
    }

    pub fn set_authoritative_size(&mut self, size: RenderExtent) {
        if self.size != Some(size) {
            self.invalidate_comparison();
        }
        self.size = Some(size);
        self.proxy_size = None;
    }

    fn aspect_compatible(a: RenderExtent, b: RenderExtent) -> bool {
        let ar_a = a.width as f64 / a.height.max(1) as f64;
        let ar_b = b.width as f64 / b.height.max(1) as f64;
        (ar_a - ar_b).abs() <= 0.02 * ar_a.max(ar_b)
    }

    fn retain_compatible_overview(&mut self, target: Target, size: Option<RenderExtent>) {
        let exact_meta = self.overview_meta.is_some_and(|m| {
            m.source == target.source
                && m.original == target.original
                && m.liquify_compare == target.liquify_compare
                && size.is_some_and(|s| s == m.size)
        });
        if !exact_meta {
            self.overview_meta = None;
            self.overview_pixels = None;
            self.settled_overview = None;
        }
        let keep_backdrop = self.crop_preview.is_none()
            && self.overview_source == Some(target.source)
            && match (self.overview_extent, size) {
                (Some(ov), Some(cur)) => Self::aspect_compatible(ov, cur),
                _ => false,
            };
        if !exact_meta && !keep_backdrop {
            self.direct = None;
            self.overview = None;
            self.overview_source = None;
            self.overview_extent = None;
        }
    }

    pub fn accept_direct(&mut self, id: egui::TextureId, target: Target) {
        if target.region.is_none() {
            self.direct = Some(id);
            self.overview = None;
            self.overview_pixels = None;
            self.overview_source = Some(target.source);
            self.overview_extent = self.size;
            self.overview_meta = self.size.map(|size| OverviewMeta {
                source: target.source,
                edit: target.edit,
                size,
                original: target.original,
                liquify_compare: target.liquify_compare,
            });
            self.direct_tile = None;
            self.tile = None;
            self.tile_target = None;
            self.tile_pixels = None;
        } else {
            self.retain_compatible_overview(target, self.size);
            self.direct_tile = Some(id);
            self.tile = None;
            self.tile_target = Some(target);
            self.tile_pixels = None;
        }
        self.crop_preview = None;
        self.apply_pending_kept_view(true);
        self.edited(target);
        self.neutral = None;
    }

    pub fn present_preliminary(&mut self, ctx: &egui::Context, frame: Frame) {
        self.set_authoritative_size(frame.canvas);
        if let Some(bins) = frame.histogram {
            self.histogram.publish(frame.target, bins);
        }
        self.direct = None;
        self.direct_tile = None;
        self.tile = None;
        self.tile_target = None;
        self.tile_pixels = None;
        self.neutral = None;
        self.crop_preview = None;
        let shared = std::sync::Arc::new(frame.pixels);
        upload_shared(ctx, &mut self.overview, &shared);
        self.overview_source = Some(frame.target.source);
        self.overview_extent = Some(frame.canvas);
        self.overview_meta = None;
        self.overview_pixels = None;
        self.displayed = None;
        self.settled_overview = None;
        self.edited_view = None;
        self.apply_pending_kept_view(true);
    }

    pub fn present(&mut self, ctx: &egui::Context, frame: Frame) {
        let target = frame.target;
        self.set_authoritative_size(frame.canvas);
        if target.original {
            let texture = ctx.load_texture("original", frame.pixels, TextureOptions::LINEAR);
            self.original_view = Some((target, texture));
            self.displayed = Some(target);
            return;
        }
        if let Some(bins) = frame.histogram {
            self.histogram.publish(target, bins);
        }
        if let Some(base) = frame.neutral {
            upload(ctx, &mut self.neutral, base);
        } else {
            self.neutral = None;
        }
        if target.region.is_some() {
            self.retain_compatible_overview(target, Some(frame.canvas));
            self.park_tile(target);
            self.direct_tile = None;
            let shared = std::sync::Arc::new(frame.pixels);
            upload_shared(ctx, &mut self.tile, &shared);
            self.tile_target = Some(target);
            self.tile_pixels = (!target.split).then_some((target, shared));
        } else {
            self.direct = None;
            let shared = std::sync::Arc::new(frame.pixels);
            upload_shared(ctx, &mut self.overview, &shared);
            self.overview_source = Some(target.source);
            self.overview_extent = Some(frame.canvas);
            let meta = OverviewMeta {
                source: target.source,
                edit: target.edit,
                size: frame.canvas,
                original: target.original,
                liquify_compare: target.liquify_compare,
            };
            self.overview_meta = Some(meta);
            self.overview_pixels = (!target.split).then_some((meta, shared));
            self.direct_tile = None;
            self.tile = None;
            self.tile_target = None;
            self.tile_pixels = None;
        }
        self.crop_preview = None;
        self.apply_pending_kept_view(true);
        self.edited(target);
    }

    pub fn seed_proxy_texture(&mut self, source: u64, texture: TextureHandle) {
        if self.size.is_some() || self.displayed.is_some() || self.direct.is_some() {
            return;
        }
        let sz = texture.size();
        if sz[0] > 0 && sz[1] > 0 {
            self.proxy_size = RenderExtent::preview(sz[0] as u32, sz[1] as u32).ok();
        }
        self.overview = Some(texture);
        self.overview_source = Some(source);
        self.overview_extent = self.proxy_size;
    }

    pub fn seed_proxy_image(&mut self, ctx: &egui::Context, source: u64, img: egui::ColorImage) {
        if self.size.is_some() || self.displayed.is_some() || self.direct.is_some() {
            return;
        }
        let [w, h] = img.size;
        if w > 0 && h > 0 {
            self.proxy_size = RenderExtent::preview(w as u32, h as u32).ok();
        }
        upload(ctx, &mut self.overview, img);
        self.overview_source = Some(source);
        self.overview_extent = self.proxy_size;
    }

    pub fn capture_kept_view(&self) -> Option<KeptView> {
        if !self.keep_view_on_switch || self.zoom.is_none() {
            return None;
        }
        let size = self.size?;
        let full = egui::vec2(size.width.max(1) as f32, size.height.max(1) as f32);
        let dpi = self.dpi.max(0.5);
        let scale = self.scale.max(1e-4);
        let pan_px = self.pan * dpi / scale;
        Some(KeptView {
            scale: self.scale.clamp(0.1, 16.0),
            center_uv: [
                (0.5 - pan_px.x / full.x).clamp(0.0, 1.0),
                (0.5 - pan_px.y / full.y).clamp(0.0, 1.0),
            ],
        })
    }

    pub fn install_kept_view(&mut self, keep_view_on_switch: bool, pending: Option<KeptView>) {
        self.keep_view_on_switch = keep_view_on_switch;
        self.pending_kept_view = pending;
    }

    fn apply_pending_kept_view(&mut self, consume: bool) {
        let kept = if consume {
            self.pending_kept_view.take()
        } else {
            self.pending_kept_view
        };
        let (Some(kept), Some(size)) = (kept, self.size) else {
            return;
        };
        let full = egui::vec2(size.width.max(1) as f32, size.height.max(1) as f32);
        let dpi = self.dpi.max(0.5);
        let fit = if self.area.x > 0.0 && self.area.y > 0.0 {
            (self.area * dpi / full).min_elem().min(1.0)
        } else {
            0.25
        };
        let scale = kept.scale.max(fit).clamp(0.1, 16.0);
        self.zoom = Some(scale);
        self.scale = scale;
        let display = full * (scale / dpi);
        let limit = ((display - self.area) * 0.5).max(Vec2::ZERO);
        let raw_pan = egui::vec2(
            (0.5 - kept.center_uv[0]) * full.x * scale / dpi,
            (0.5 - kept.center_uv[1]) * full.y * scale / dpi,
        );
        self.pan = raw_pan.clamp(-limit, limit);
        self.view_motion = None;
    }

    pub fn fit(&mut self) {
        self.zoom = None;
        self.pan = Vec2::ZERO;
        self.view_motion = None;
    }

    pub fn actual_size(&mut self) {
        self.set_zoom(1.);
    }

    pub fn toggle_100_zoom(&mut self, cursor: Option<Pos2>) {
        let Some(size) = self.size else {
            return;
        };
        let full = egui::vec2(size.width as f32, size.height as f32);
        let fit = (self.area * self.dpi / full).min_elem().min(1.);
        let at_100 = self.zoom.is_some() && (self.scale - 1.0).abs() < 0.01;
        if at_100 || self.scale > 1.0 {
            self.fit();
            self.scale = fit;
        } else {
            let next = 1.0_f32.max(fit);
            if let (Some(pos), Some(center)) = (cursor, self.last_viewport_center) {
                let offset = pos - center;
                self.pan = offset - (offset - self.pan) * (next / self.scale.max(1e-4));
            }
            self.zoom = Some(next);
            self.scale = next;
            self.view_motion = None;
        }
    }

    pub fn set_zoom(&mut self, next: f32) {
        let next = next.clamp(0.1, 16.);
        if self.scale > 1e-4 {
            self.pan *= next / self.scale;
        }
        self.zoom = Some(next);
        self.view_motion = None;
    }

    pub fn step_zoom(&mut self, factor: f32) {
        if self.scale > 0. {
            let next = (self.scale * factor).clamp(self.scale.min(0.1), 16.);
            self.pan *= next / self.scale;
            self.zoom = Some(next);
            self.view_motion = None;
        }
    }

    pub fn compare_controls(&mut self, ui: &mut egui::Ui, r: Rect) {
        use crate::widgets::{Btn, Look};
        let split = r.with_max_x(r.center().x - 2.);
        let original = r.with_min_x(r.center().x + 2.);
        if Btn::new("分屏")
            .leading("columns-2")
            .hint(&Cmd::Split.hint(crate::i18n::tr("拖动分隔线，双击居中")))
            .show(
                ui,
                split,
                if self.split { Look::Active } else { Look::Flat },
            )
            .clicked()
        {
            self.split = !self.split;
        }
        let held = self.original && ui.input(|i| i.pointer.primary_down());
        let response = Btn::new("原图")
            .leading("eye")
            .id(ui.id().with("hold-original"))
            .hint(&Cmd::CompareOriginal.hint(crate::i18n::tr("按住对比原图")))
            .show(ui, original, if held { Look::Active } else { Look::Flat });
        let down = (self.original || response.is_pointer_button_down_on())
            && ui.is_enabled()
            && ui.input(|i| i.focused && i.pointer.primary_down());
        if down != self.original {
            ui.ctx().request_repaint();
        }
        self.original = down;
    }

    pub fn zoom_controls(&mut self, ui: &mut egui::Ui, r: Rect) {
        use crate::widgets::{Btn, Look};
        let fit = r.with_max_x(r.left() + 26.);
        if Btn::icon("scan", "适应窗口")
            .hint(&Cmd::Fit.hint(crate::i18n::tr("适应窗口")))
            .show(
                ui,
                fit,
                if self.zoom.is_none() {
                    Look::Active
                } else {
                    Look::Flat
                },
            )
            .clicked()
        {
            self.fit();
        }
        let one_to_one = Rect::from_min_max(
            egui::pos2(fit.right() + 2., r.top()),
            egui::pos2(fit.right() + 42., r.bottom()),
        );
        let at_100 = self.zoom.is_some() && (self.scale - 1.0).abs() < 0.01;
        if Btn::new("1:1")
            .hint(&if at_100 {
                Cmd::Fit.hint(crate::i18n::tr("适应窗口"))
            } else {
                Cmd::ActualSize.hint("100%")
            })
            .show(
                ui,
                one_to_one,
                if at_100 { Look::Active } else { Look::Flat },
            )
            .clicked()
        {
            if at_100 {
                self.fit();
            } else {
                self.actual_size();
            }
        }
        let scale = r.with_min_x(one_to_one.right() + 2.).with_max_x(r.right() - 28.);
        let keep_btn = Rect::from_min_max(egui::pos2(r.right() - 26., r.top()), r.right_bottom());
        if Btn::icon(
            if self.keep_view_on_switch {
                "lock"
            } else {
                "lock-open"
            },
            if self.keep_view_on_switch {
                "切图保持缩放位置：已开启（点击关闭）"
            } else {
                "切图保持缩放位置：已关闭（点击开启，便于连拍对比对焦）"
            },
        )
        .show(
            ui,
            keep_btn,
            if self.keep_view_on_switch {
                Look::Active
            } else {
                Look::Flat
            },
        )
        .clicked()
        {
            self.keep_view_on_switch = !self.keep_view_on_switch;
        }
        let label = format!("{:.0}%   ", self.scale * 100.);
        let zoom = Btn::new(&label)
            .id(ui.id().with("zoom-button"))
            .hint("选择缩放比例")
            .show(ui, scale, Look::Flat);
        let p = Palette::get(ui.ctx());
        let chevron_color = if ui.is_enabled() {
            p.secondary
        } else {
            p.muted
        };
        crate::icons::paint(
            ui.painter(),
            Rect::from_center_size(scale.right_center() - egui::vec2(10., 0.), Vec2::splat(12.)),
            "chevron-down",
            chevron_color,
        );
        let id = ui.id().with("zoom");
        if zoom.clicked() {
            ui.memory_mut(|m| m.toggle_popup(id));
        }
        egui::popup::popup_above_or_below_widget(
            ui,
            id,
            &zoom,
            egui::AboveOrBelow::Above,
            egui::PopupCloseBehavior::CloseOnClick,
            |ui| {
                p.popup(ui);
                ui.set_min_width(146.);
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                if zoom_menu_row(ui, p, "适应窗口", Some(Cmd::Fit), self.zoom.is_none()) {
                    self.fit();
                }
                for pct in [25, 50, 75, 100, 150, 200, 400] {
                    let s = pct as f32 / 100.;
                    let shortcut = match pct {
                        100 => Some(Cmd::ActualSize),
                        200 => Some(Cmd::DoubleSize),
                        _ => None,
                    };
                    let lbl = format!("{pct}%");
                    if zoom_menu_row(ui, p, &lbl, shortcut, self.zoom == Some(s)) {
                        self.set_zoom(s);
                    }
                }
            },
        );
    }

    pub fn target(
        &self,
        source: u64,
        edit: u64,
        interactive: bool,
        before: bool,
        liquify_compare: bool,
    ) -> Target {
        let bounds = self.area * self.dpi;
        const MIN_PREVIEW_EDGE: u32 = 256;
        let full_edge = (bounds.max_elem().ceil() as u32)
            .clamp(MIN_PREVIEW_EDGE, pm_render_contract::MAX_PREVIEW_WIDTH);
        let original = self.original || before;
        let liquify_compare = liquify_compare && !original;
        let split = self.split && !original;
        if let Some(size) = self.size {
            let full = egui::vec2(size.width as f32, size.height as f32);
            let visible = bounds / self.scale.max(1e-4);
            if self.zoom.is_some() && (visible.x < full.x || visible.y < full.y) {
                let raw_start = (full - visible) * 0.5 - self.pan * self.dpi / self.scale;
                let vis_end = (raw_start + visible).ceil().min(full);
                let vis_start = raw_start.floor().max(Vec2::ZERO);
                // Bound off-screen work on large displays. An oversized margin
                // can even lower visible density when the tile hits the edge cap.
                let pad = (visible * 0.25).min(Vec2::splat(256. / self.scale.min(1.)));
                let ov_start = (vis_start - pad).floor().max(Vec2::ZERO);
                let ov_end = (vis_end + pad).ceil().min(full);
                let ov_extent = (ov_end - ov_start).max(Vec2::splat(1.));
                let tile_cap = (bounds.max_elem() * 1.5).ceil().clamp(
                    MIN_PREVIEW_EDGE as f32,
                    pm_render_contract::MAX_PREVIEW_WIDTH as f32,
                ) as u32;
                let edge = ((ov_extent.max_elem() * self.scale.min(1.)).ceil() as u32)
                    .clamp(MIN_PREVIEW_EDGE, tile_cap);
                // Reuse the already-rendered overscan tile whenever the viewport stays inside it
                // and its effective texel density remains sharp enough for the current zoom.
                let tile = if original {
                    self.original_view.as_ref().map(|v| v.0)
                } else {
                    self.tile_target
                };
                if let Some(cached) = tile.filter(|c| {
                    c.source == source
                        && c.edit == edit
                        && c.original == original
                        && c.liquify_compare == liquify_compare
                        && c.split == split
                        && (interactive || !c.interactive)
                }) {
                    if let Some(r) = cached.region {
                        let c_min = egui::vec2(r.x as f32, r.y as f32);
                        let c_max = egui::vec2((r.x + r.width) as f32, (r.y + r.height) as f32);
                        let covered = vis_start.x >= c_min.x
                            && vis_start.y >= c_min.y
                            && vis_end.x <= c_max.x
                            && vis_end.y <= c_max.y;
                        let cached_density =
                            (cached.edge as f32 / r.width.max(r.height).max(1) as f32).min(1.);
                        let desired_density = (edge as f32 / ov_extent.max_elem()).min(1.);
                        let (lo, hi) = if interactive {
                            (0.65, 1.85)
                        } else {
                            (0.92, 1.60)
                        };
                        let sharp_ok = cached_density >= desired_density * lo
                            && (desired_density >= 0.99 || cached_density <= desired_density * hi);
                        if covered && sharp_ok {
                            return cached;
                        }
                    }
                }
                return Target {
                    source,
                    edit,
                    region: Some(ViewportRect::new(
                        ov_start.x as _,
                        ov_start.y as _,
                        ov_extent.x as _,
                        ov_extent.y as _,
                    )),
                    edge,
                    original,
                    liquify_compare,
                    split,
                    interactive,
                };
            }
        }
        Target {
            source,
            edit,
            region: None,
            edge: full_edge,
            original,
            liquify_compare,
            split,
            interactive,
        }
    }

    pub fn last_photo_screen_rect(&self) -> Option<Rect> {
        self.last_photo_rect
    }

    pub(crate) fn last_canvas_bounds(&self) -> Option<Rect> {
        self.last_canvas_bounds
    }

    /// Screen X coordinate of the split divider anchored to image coordinates (`rect`),
    /// clamped to the visible intersection of the image (`visible`).
    fn split_screen_x(&self, rect: Rect, visible: Rect) -> f32 {
        let frac = self.split_at.unwrap_or(0.5).clamp(0., 1.);
        (rect.left() + rect.width() * frac).clamp(visible.left(), visible.right())
    }

    /// Process zoom/pan input before `direct_preview()` so same-frame GPU grading sees the latest view.
    pub fn interact(&mut self, ui: &mut egui::Ui, allow_pan: bool, can_zoom: bool) -> CanvasView {
        let (viewport, response) = ui.allocate_exact_size(
            ui.available_size().max(Vec2::splat(1.)),
            Sense::click_and_drag(),
        );
        let bounds = viewport.shrink(12.);
        self.area = bounds.size().max(Vec2::splat(1.));
        self.dpi = ui.ctx().pixels_per_point();
        self.last_viewport_center = Some(viewport.center());
        let mut panning = false;
        let mut splitting = false;
        let mut split_hover = false;
        if let Some(size) = self.size {
            let full = egui::vec2(size.width as f32, size.height as f32);
            let fit = (self.area * self.dpi / full).min_elem().min(1.);
            self.scale = self.zoom.unwrap_or(fit);
            if self.split && !self.original && self.neutral.is_some() {
                let display = full * (self.scale / self.dpi);
                let rect = Rect::from_center_size(bounds.center() + self.pan, display);
                let visible = rect.intersect(bounds);
                if visible.width() >= 2. && visible.height() >= 2. {
                    let x = self.split_screen_x(rect, visible);
                    let handle = Rect::from_center_size(
                        egui::pos2(x, visible.center().y),
                        egui::vec2(26., visible.height()),
                    );
                    let drag = ui
                        .interact(handle, ui.id().with("divider"), Sense::click_and_drag())
                        .on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
                    if drag.double_clicked() {
                        self.split_at = Some(
                            ((visible.center().x - rect.left()) / rect.width().max(1.))
                                .clamp(0., 1.),
                        );
                        splitting = true;
                    } else if drag.dragged() {
                        let next_x = drag
                            .interact_pointer_pos()
                            .map(|p| p.x)
                            .unwrap_or(x + drag.drag_delta().x)
                            .clamp(visible.left(), visible.right());
                        self.split_at =
                            Some(((next_x - rect.left()) / rect.width().max(1.)).clamp(0., 1.));
                        splitting = true;
                    } else if drag.is_pointer_button_down_on() {
                        splitting = true;
                    }
                    split_hover = drag.hovered() || splitting;
                }
            }
            let gizmo_active = crate::beauty::relight::is_gizmo_capturing_pointer(ui.ctx());
            if !splitting && !gizmo_active && (response.clicked() || response.drag_started()) {
                if let Some(focused) = ui.memory(|m| m.focused()) {
                    ui.memory_mut(|m| m.surrender_focus(focused));
                }
            }
            let modal_or_popup = ui
                .ctx()
                .memory(|m| m.any_popup_open() || m.top_modal_layer().is_some());
            let over_canvas = !modal_or_popup
                && !split_hover
                && !gizmo_active
                && response.hovered()
                && ui.rect_contains_pointer(viewport);
            if can_zoom
                && over_canvas
                && (allow_pan
                    || !ui.input(|i| i.pointer.primary_down() || i.pointer.primary_released()))
            {
                let scroll = ui.input(|i| i.raw_scroll_delta.y);
                if scroll != 0. {
                    let min_zoom = (fit * 0.85).min(0.25);
                    let next = (self.scale * (scroll * 0.003).exp()).clamp(min_zoom, 16.);
                    if scroll < 0. && next <= fit * 1.02 && self.zoom.is_some() {
                        self.fit();
                        self.scale = fit;
                    } else if (next - self.scale).abs() > 1e-6 {
                        let offset =
                            response.hover_pos().unwrap_or(viewport.center()) - viewport.center();
                        self.pan = offset - (offset - self.pan) * (next / self.scale);
                        self.zoom = Some(next);
                        self.scale = next;
                        self.view_motion = Some(Instant::now());
                    }
                }
            }
            if can_zoom
                && !splitting
                && over_canvas
                && allow_pan
                && response.double_clicked_by(egui::PointerButton::Primary)
            {
                let at_fit = self.zoom.is_none() || self.scale <= fit * 1.02;
                if !at_fit {
                    self.fit();
                    self.scale = fit;
                } else {
                    let next = 1.0_f32.max(fit);
                    let offset =
                        response.hover_pos().unwrap_or(viewport.center()) - viewport.center();
                    self.pan = offset - (offset - self.pan) * (next / self.scale.max(1e-4));
                    self.zoom = Some(next);
                    self.scale = next;
                    self.view_motion = None;
                }
            }
            let display = full * (self.scale / self.dpi);
            let limit = ((display - self.area) * 0.5).max(Vec2::ZERO);
            let pannable = limit.x > 0.5 || limit.y > 0.5;
            // Read raw pointer delta while primary (with allow_pan/Space) or middle button is
            // held on the canvas, bypassing egui's 12px `max_click_dist` drag deadzone.
            let (raw_delta, middle_down, primary_down) = ui.input(|i| {
                (
                    i.pointer.delta(),
                    i.pointer.middle_down(),
                    i.pointer.primary_down(),
                )
            });
            let primary_pan = !splitting
                && !gizmo_active
                && allow_pan
                && ((response.is_pointer_button_down_on() && primary_down)
                    || response.dragged_by(egui::PointerButton::Primary));
            let middle_pan = !splitting
                && ((middle_down && (over_canvas || self.panning))
                    || response.dragged_by(egui::PointerButton::Middle));
            if primary_pan || middle_pan {
                let delta = if raw_delta != Vec2::ZERO {
                    raw_delta
                } else {
                    response.drag_delta()
                };
                let before = self.pan;
                self.pan = (self.pan + delta).clamp(-limit, limit);
                if self.pan != before {
                    self.view_motion = Some(Instant::now());
                }
                panning = (pannable && (self.pan != before || delta.length() > 0.5)) || middle_pan;
            } else {
                if self.panning {
                    self.view_motion = None;
                }
                self.pan = self.pan.clamp(-limit, limit);
            }
            if over_canvas && (middle_pan || (allow_pan && pannable)) {
                ui.ctx().set_cursor_icon(if panning {
                    egui::CursorIcon::Grabbing
                } else {
                    egui::CursorIcon::Grab
                });
            }
            self.panning = panning;
            if let Some(at) = self.view_motion {
                let remaining = VIEW_SETTLE.saturating_sub(at.elapsed());
                if remaining.is_zero() {
                    self.view_motion = None;
                } else {
                    ui.ctx()
                        .request_repaint_after(remaining + Duration::from_millis(8));
                }
            }
        } else {
            self.panning = false;
            self.view_motion = None;
        }
        CanvasView {
            viewport,
            bounds,
            response,
            panning,
            split_hover,
        }
    }

    pub fn paint(
        &mut self,
        ui: &mut egui::Ui,
        view: CanvasView,
        ai_pending: bool,
    ) -> Option<(egui::Response, egui::Painter, Rect, bool)> {
        let painter = ui.painter_at(view.viewport);
        painter.rect_filled(view.viewport, 0., ui.visuals().extreme_bg_color);
        let Some(size) = self.size else {
            if let (Some(proxy), Some(id)) = (
                self.proxy_size,
                self.direct
                    .or_else(|| self.overview.as_ref().map(TextureHandle::id)),
            ) {
                let full = egui::vec2(proxy.width as f32, proxy.height as f32);
                let fit = (self.area * self.dpi / full).min_elem();
                let display = full * (fit / self.dpi);
                let rect = Rect::from_center_size(view.bounds.center(), display);
                let painter = painter.with_clip_rect(view.bounds.intersect(rect));
                painter.image(id, rect, UV, Color32::WHITE);
            } else {
                painter.text(
                    view.viewport.center(),
                    egui::Align2::CENTER_CENTER,
                    crate::i18n::tr("正在准备照片…"),
                    egui::FontId::proportional(16.),
                    Palette::get(ui.ctx()).muted,
                );
            }
            return None;
        };
        let full = egui::vec2(size.width as f32, size.height as f32);
        let display = full * (self.scale / self.dpi);
        let rect = Rect::from_center_size(view.bounds.center() + self.pan, display);
        crate::trace::qa_rect(ui, ui.id().with("qa-photo"), "photo", rect.intersect(view.bounds));
        self.last_photo_rect = Some(rect);
        self.last_canvas_bounds = Some(view.bounds);
        let painter = painter.with_clip_rect(view.bounds.intersect(rect));
        if let Some((target, texture)) = self
            .original_view
            .as_ref()
            .filter(|(target, _)| self.displayed == Some(*target))
        {
            if target.region.is_some() && self.crop_preview.is_none() {
                if let Some(id) = self
                    .direct
                    .or_else(|| self.overview.as_ref().map(TextureHandle::id))
                {
                    painter.image(id, rect, UV, Color32::WHITE);
                }
            }
            let original_rect = target.region.map_or(rect, |region| {
                let pos = rect.min + egui::vec2(region.x as f32, region.y as f32) / full * display;
                let scaled = egui::vec2(region.width as f32, region.height as f32) / full * display;
                Rect::from_min_size(pos, scaled)
            });
            painter.image(texture.id(), original_rect, UV, Color32::WHITE);
            paint_canvas_badge(
                &ui.painter_at(view.viewport),
                egui::pos2(view.bounds.center().x, view.bounds.top() + 19.),
                egui::Align2::CENTER_CENTER,
                "原图",
            );
            return None;
        }
        if let Some((live_id, live_region)) = self.live_liquify {
            match live_region {
                None => {
                    painter.image(live_id, rect, UV, Color32::WHITE);
                }
                Some(region) => {
                    if let Some(id) = self
                        .direct
                        .or_else(|| self.overview.as_ref().map(TextureHandle::id))
                    {
                        painter.image(id, rect, UV, Color32::WHITE);
                    }
                    let pos =
                        rect.min + egui::vec2(region.x as f32, region.y as f32) / full * display;
                    let scaled =
                        egui::vec2(region.width as f32, region.height as f32) / full * display;
                    painter.image(
                        live_id,
                        Rect::from_min_size(pos, scaled),
                        UV,
                        Color32::WHITE,
                    );
                }
            }
        } else {
            if let Some(id) = self
                .direct
                .or_else(|| self.overview.as_ref().map(TextureHandle::id))
            {
                if let Some((frame, source)) = self.crop_preview {
                    let mut mesh = egui::Mesh::with_texture(id);
                    mesh.add_rect_with_uv(rect, UV, Color32::WHITE);
                    for vertex in &mut mesh.vertices {
                        let [x, y] =
                            frame.output_to_source([vertex.uv.x as f64, vertex.uv.y as f64]);
                        vertex.uv = egui::pos2(
                            (x / source.width as f64) as f32,
                            (y / source.height as f64) as f32,
                        );
                    }
                    painter.add(mesh);
                } else {
                    painter.image(id, rect, UV, Color32::WHITE);
                }
            }
            let tile = self
                .direct_tile
                .or_else(|| self.tile.as_ref().map(TextureHandle::id));
            if let (Some(tile), Some(region)) = (tile, self.tile_target.and_then(|t| t.region)) {
                let pos = rect.min + egui::vec2(region.x as f32, region.y as f32) / full * display;
                let scaled = egui::vec2(region.width as f32, region.height as f32) / full * display;
                painter.image(tile, Rect::from_min_size(pos, scaled), UV, Color32::WHITE);
            }
        }
        if let Some(o) = &self.overlay {
            painter.image(o.id(), rect, UV, Color32::WHITE);
        }
        if let Some(base) = self.neutral.as_ref().filter(|_| self.split) {
            let visible = rect.intersect(view.bounds);
            if visible.width() >= 2. && visible.height() >= 2. {
                let x = self.split_screen_x(rect, visible);
                let mut left_clip = visible;
                left_clip.max.x = x;
                let mut right_clip = visible;
                right_clip.min.x = x;
                let source = if let Some(r) = self.displayed.and_then(|t| t.region) {
                    Rect::from_min_size(
                        rect.min + egui::vec2(r.x as f32, r.y as f32) / full * display,
                        egui::vec2(r.width as f32, r.height as f32) / full * display,
                    )
                } else {
                    rect
                };
                let left_painter = painter.with_clip_rect(left_clip);
                if left_clip.width() > 0.0 {
                    left_painter.image(base.id(), source, UV, Color32::WHITE);
                }
                let pill_y = (visible.top().max(view.bounds.top() + 46.) + 10.)
                    .min((visible.bottom() - 28.).max(visible.top() + 4.));
                if left_clip.width() >= 56. {
                    paint_canvas_badge(
                        &left_painter,
                        egui::pos2(visible.left() + 12., pill_y),
                        egui::Align2::LEFT_TOP,
                        "原图",
                    );
                }
                if right_clip.width() >= 68. {
                    paint_canvas_badge(
                        &painter.with_clip_rect(right_clip),
                        egui::pos2(visible.right() - 12., pill_y),
                        egui::Align2::RIGHT_TOP,
                        "效果图",
                    );
                }
                painter.vline(x, visible.y_range(), (3.5, Color32::from_black_alpha(150)));
                painter.vline(x, visible.y_range(), (1.5, Color32::WHITE));
                let center = egui::pos2(x, visible.center().y);
                let radius = if view.split_hover { 13.5 } else { 11.5 };
                let handle_painter = ui
                    .painter_at(view.viewport)
                    .with_clip_rect(visible.expand2(egui::vec2(15., 0.)).intersect(view.bounds));
                handle_painter.circle(
                    center,
                    radius,
                    Color32::from_black_alpha(190),
                    egui::Stroke::new(1.5_f32, Color32::WHITE),
                );
                let arrow = 3.2;
                let gap = 2.6;
                for dir in [-1.0_f32, 1.0] {
                    handle_painter.add(egui::Shape::line(
                        vec![
                            center + egui::vec2(dir * gap, -arrow),
                            center + egui::vec2(dir * (gap + arrow), 0.),
                            center + egui::vec2(dir * gap, arrow),
                        ],
                        egui::Stroke::new(1.5_f32, Color32::WHITE),
                    ));
                }
            }
        }
        if ai_pending {
            paint_canvas_badge(
                &ui.painter_at(view.viewport),
                egui::pos2(view.bounds.center().x, view.bounds.top() + 19.),
                egui::Align2::CENTER_CENTER,
                "AI 精修计算中…",
            );
        }
        Some((view.response, painter, rect, view.panning))
    }
}

fn zoom_menu_row(
    ui: &mut egui::Ui,
    p: Palette,
    label: &str,
    shortcut: Option<Cmd>,
    selected: bool,
) -> bool {
    let width = ui.available_width().max(146.);
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 26.), Sense::click());
    let label_tr = crate::i18n::tr_str(label).into_owned();
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, true, selected, label_tr.clone())
    });
    if selected {
        ui.painter().rect_filled(rect, crate::style::R_XS, p.selected);
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, crate::style::R_XS, p.hover);
    }
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    ui.painter().text(
        rect.left_center() + egui::vec2(10., 0.),
        egui::Align2::LEFT_CENTER,
        crate::i18n::tr_str(label).as_ref(),
        if selected {
            crate::style::medium_font(ui.ctx(), 12.)
        } else {
            egui::FontId::proportional(12.)
        },
        if selected { p.accent } else { p.text },
    );
    if let Some(sc) = shortcut {
        ui.painter().text(
            rect.right_center() - egui::vec2(10., 0.),
            egui::Align2::RIGHT_CENTER,
            sc.label(),
            egui::FontId::proportional(11.),
            p.subtle,
        );
    }
    resp.clicked()
}

fn paint_canvas_badge(painter: &egui::Painter, pos: Pos2, align: egui::Align2, text: &str) {
    let font = egui::FontId::proportional(12.);
    let galley = painter.layout_no_wrap(crate::i18n::tr_str(text).into_owned(), font, Color32::WHITE);
    let size = galley.size() + egui::vec2(18., 8.);
    let rect = align.anchor_size(pos, size);
    painter.rect(
        rect,
        11,
        Color32::from_black_alpha(188),
        egui::Stroke::new(1.0_f32, Color32::from_white_alpha(64)),
        egui::StrokeKind::Inside,
    );
    painter.galley(rect.center() - galley.size() * 0.5, galley, Color32::WHITE);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target_with(source: u64, edit: u64, region: Option<ViewportRect>) -> Target {
        Target {
            source,
            edit,
            region,
            edge: 1500,
            original: false,
            liquify_compare: false,
            split: false,
            interactive: false,
        }
    }

    #[test]
    fn seed_proxy_image_never_poisons_authoritative_size_or_zoom_regions() {
        let ctx = egui::Context::default();
        let mut canvas = Canvas {
            area: egui::vec2(1200., 800.),
            dpi: 1.0,
            scale: 1.0,
            ..Canvas::default()
        };

        canvas.seed_proxy_image(
            &ctx,
            1,
            egui::ColorImage::new([1067, 1600], Color32::from_rgb(120, 120, 120)),
        );
        assert_eq!(canvas.size, None);
        assert_eq!(
            canvas.proxy_size,
            Some(RenderExtent::preview(1067, 1600).unwrap())
        );
        assert_eq!(canvas.overview_source, Some(1));
        assert!(canvas.overview.is_some());

        // Even if zoom is set before the authoritative frame arrives, target() must NOT
        // compute zoom regions in thumbnail/proxy coordinates.
        canvas.set_zoom(2.0);
        let t = canvas.target(1, 0, false, false, false);
        assert_eq!(t.region, None);

        // Authoritative size clears proxy_size and blocks late proxy overwrites.
        let real = RenderExtent::source(3525, 5287).unwrap();
        canvas.set_authoritative_size(real);
        assert_eq!(canvas.size, Some(real));
        assert_eq!(canvas.proxy_size, None);

        let before_id = canvas.overview.as_ref().map(TextureHandle::id);
        canvas.seed_proxy_image(
            &ctx,
            1,
            egui::ColorImage::new([256, 384], Color32::BLACK),
        );
        assert_eq!(canvas.size, Some(real));
        assert_eq!(canvas.proxy_size, None);
        assert_eq!(canvas.overview.as_ref().map(TextureHandle::id), before_id);
    }

    #[test]
    fn retain_compatible_overview_keeps_same_source_backdrop_and_clears_on_source_or_crop_change() {
        let ctx = egui::Context::default();
        let mut canvas = Canvas {
            area: egui::vec2(1200., 800.),
            dpi: 1.0,
            ..Canvas::default()
        };
        // Seed a same-aspect fast proxy for source 1 (overview_meta is None).
        canvas.seed_proxy_image(
            &ctx,
            1,
            egui::ColorImage::new([1067, 1600], Color32::from_rgb(80, 90, 100)),
        );
        let real = RenderExtent::source(3525, 5287).unwrap();
        canvas.set_authoritative_size(real);

        // Accept a zoomed direct tile for source 1: visual overview backdrop MUST stay alive
        // even though overview_meta is None (has_current_overview remains strict = false).
        let zoom_s1 = target_with(1, 1, Some(ViewportRect::new(500, 500, 1000, 1000)));
        canvas.accept_direct(egui::TextureId::Managed(42), zoom_s1);
        assert!(canvas.overview.is_some());
        assert_eq!(canvas.overview_source, Some(1));
        assert!(!canvas.has_current_overview(1, 1, false, false));

        // Switching to a different source must wipe the previous source's backdrop.
        let zoom_s2 = target_with(2, 1, Some(ViewportRect::new(500, 500, 1000, 1000)));
        canvas.accept_direct(egui::TextureId::Managed(43), zoom_s2);
        assert!(canvas.overview.is_none());
        assert!(canvas.direct.is_none());
        assert_eq!(canvas.overview_source, None);

        // Confirming a crop clears overview_source/extent so an uncropped backdrop is never
        // retained once crop_preview ends.
        canvas.accept_direct(egui::TextureId::Managed(50), target_with(2, 2, None));
        assert!(canvas.direct.is_some());
        assert_eq!(canvas.overview_source, Some(2));
        let mut crop = pm_engine::crop::CropSettings::default();
        crop.rect.width = 0.5;
        let reused = canvas.confirm_crop(
            crop,
            pm_engine::crop::SourceSize {
                width: 3525,
                height: 5287,
            },
        );
        assert!(reused);
        assert_eq!(canvas.overview_source, None);
        assert_eq!(canvas.overview_extent, None);
        let zoom_after_crop = target_with(2, 3, Some(ViewportRect::new(0, 0, 500, 500)));
        canvas.accept_direct(egui::TextureId::Managed(51), zoom_after_crop);
        assert!(canvas.direct.is_none());
        assert!(canvas.overview.is_none());
    }

    #[test]
    fn zoom_overscan_cap_is_256px_at_100_percent() {
        let canvas = Canvas {
            size: Some(RenderExtent::source(4000, 3000).unwrap()),
            area: egui::vec2(1600., 1200.),
            dpi: 1.0,
            zoom: Some(1.0),
            scale: 1.0,
            pan: Vec2::ZERO,
            ..Canvas::default()
        };
        let target = canvas.target(1, 0, false, false, false);
        let region = target.region.expect("zoomed target should emit a region");
        // visible = 1600x1200, visible * 0.25 = 400x300, clamped by 256px cap on each side -> +512px.
        assert_eq!(region.width, 1600 + 256 * 2);
        assert_eq!(region.height, 1200 + 256 * 2);
    }

    #[test]
    fn wheel_zoom_is_ignored_while_photo_is_loading_or_switching() {
        let ctx = egui::Context::default();
        let mut canvas = Canvas {
            size: Some(RenderExtent::source(3525, 5287).unwrap()),
            ..Canvas::default()
        };
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1000., 800.));
        let wheel_input = || egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(egui::pos2(500., 400.)),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0., 120.),
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };

        // Frame 0: establish layout/hover rect while photo is still loading (`can_zoom = false`).
        let _ = ctx.run(wheel_input(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = canvas.interact(ui, true, false);
            });
        });
        assert_eq!(canvas.zoom, None);

        // Frame 1: wheel scroll while `can_zoom = false` must NOT mutate `canvas.zoom`.
        let _ = ctx.run(wheel_input(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = canvas.interact(ui, true, false);
            });
        });
        assert_eq!(canvas.zoom, None);

        // Frame 2: once photo has landed (`can_zoom = true`), wheel scroll zooms normally.
        let _ = ctx.run(wheel_input(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let _ = canvas.interact(ui, true, true);
            });
        });
        assert!(canvas.zoom.is_some_and(|z| z > 0.0));
    }
}
