use std::sync::Arc;

use egui::{self, vec2, Align2, Color32, FontId, Id, Margin, Rect, RichText, Sense, Stroke, Ui};
use pm_engine::{
    optical::{search_lensfun_lenses, OpticalProfileSource, OpticalProfileSummary},
    project::PhotoEntry,
};
use pm_sdk::{LoadedOpticalInfo, LoadedPhotoInfo};

use super::{
    slider::ResetSlider,
    toggle,
    widgets::{box_fill, button, divider, row, select, Palette, ACCENT},
};
use crate::{
    icons::paint,
    library::widgets::truncate,
    widgets::{at, button as action_button, Look},
};

const MODES: [&str; 4] = ["关闭", "自动", "RAW 内嵌", "Lensfun"];
const LENS_SEARCH_LIMIT: usize = 24;

#[derive(Clone)]
struct LensSearchCache {
    query: String,
    camera_make: String,
    camera_model: String,
    results: Arc<[String]>,
}

struct ResolvedDisplay {
    badge: &'static str,
    matched: bool,
    active: bool,
    profile_name: String,
    camera_label: String,
    has_distortion: bool,
    has_tca: bool,
    has_vignette: bool,
    override_active: bool,
}

fn mode_index(raw: f32) -> i32 {
    if raw.is_finite() {
        raw.round() as i32
    } else {
        0
    }
}

fn source_badge(source: OpticalProfileSource) -> &'static str {
    match source {
        OpticalProfileSource::EmbeddedSony => "RAW 内嵌 (Sony)",
        OpticalProfileSource::EmbeddedDng => "RAW 内嵌 (DNG)",
        OpticalProfileSource::Lensfun => "Lensfun",
        OpticalProfileSource::None => "未匹配",
    }
}

fn from_summary(summary: &OpticalProfileSummary, active: bool) -> ResolvedDisplay {
    let matched = summary.source != OpticalProfileSource::None;
    let profile_name = if !summary.profile_name.trim().is_empty() {
        summary.profile_name.trim().to_owned()
    } else {
        summary.lens_label.trim().to_owned()
    };
    ResolvedDisplay {
        badge: source_badge(summary.source),
        matched,
        active: active && matched,
        profile_name,
        camera_label: summary.camera_label.trim().to_owned(),
        has_distortion: summary.has_distortion,
        has_tca: summary.has_tca,
        has_vignette: summary.has_vignette,
        override_active: false,
    }
}

fn override_display(
    override_name: &str,
    optical: Option<&LoadedOpticalInfo>,
    active: bool,
) -> ResolvedDisplay {
    let matching_summary = optical
        .and_then(|o| o.lensfun_summary.as_ref())
        .filter(|s| {
            s.source == OpticalProfileSource::Lensfun
                && (s.lens_label.eq_ignore_ascii_case(override_name)
                    || s.profile_name.eq_ignore_ascii_case(override_name))
        });
    if let Some(summary) = matching_summary {
        let mut display = from_summary(summary, active);
        display.profile_name = override_name.to_owned();
        display.override_active = true;
        return display;
    }
    let camera_label = optical
        .map(|o| o.auto_summary.camera_label.trim().to_owned())
        .unwrap_or_default();
    ResolvedDisplay {
        badge: "Lensfun",
        matched: true,
        active,
        profile_name: override_name.to_owned(),
        camera_label,
        has_distortion: false,
        has_tca: false,
        has_vignette: false,
        override_active: true,
    }
}

fn unmatched(info: &LoadedPhotoInfo, optical: &LoadedOpticalInfo) -> ResolvedDisplay {
    ResolvedDisplay {
        badge: "未匹配",
        matched: false,
        active: false,
        profile_name: info.lens.trim().to_owned(),
        camera_label: optical.auto_summary.camera_label.trim().to_owned(),
        has_distortion: false,
        has_tca: false,
        has_vignette: false,
        override_active: false,
    }
}

fn resolve_display(
    mode: i32,
    override_name: Option<&str>,
    info: &LoadedPhotoInfo,
    optical: &LoadedOpticalInfo,
) -> ResolvedDisplay {
    match mode {
        0 => {
            if let Some(ov) = override_name {
                return override_display(ov, Some(optical), false);
            }
            if optical.auto_summary.source != OpticalProfileSource::None {
                from_summary(&optical.auto_summary, false)
            } else if let Some(lf) = optical
                .lensfun_summary
                .as_ref()
                .filter(|s| s.source != OpticalProfileSource::None)
            {
                from_summary(lf, false)
            } else {
                from_summary(&optical.auto_summary, false)
            }
        }
        1 => {
            if let Some(ov) = override_name {
                return override_display(ov, Some(optical), true);
            }
            if !info.is_raw {
                return unmatched(info, optical);
            }
            from_summary(&optical.auto_summary, true)
        }
        2 => {
            if !optical.has_embedded || optical.embedded_source == OpticalProfileSource::None {
                return unmatched(info, optical);
            }
            if optical.auto_summary.source == optical.embedded_source {
                from_summary(&optical.auto_summary, true)
            } else {
                let lens_label = if !optical.auto_summary.lens_label.trim().is_empty() {
                    optical.auto_summary.lens_label.trim().to_owned()
                } else {
                    info.lens.trim().to_owned()
                };
                ResolvedDisplay {
                    badge: source_badge(optical.embedded_source),
                    matched: true,
                    active: true,
                    profile_name: lens_label,
                    camera_label: optical.auto_summary.camera_label.trim().to_owned(),
                    has_distortion: optical.auto_summary.has_distortion,
                    has_tca: optical.auto_summary.has_tca,
                    has_vignette: optical.auto_summary.has_vignette,
                    override_active: false,
                }
            }
        }
        3 => {
            if let Some(ov) = override_name {
                return override_display(ov, Some(optical), true);
            }
            if let Some(lf) = optical.lensfun_summary.as_ref() {
                from_summary(lf, true)
            } else if optical.auto_summary.source == OpticalProfileSource::Lensfun {
                from_summary(&optical.auto_summary, true)
            } else {
                unmatched(info, optical)
            }
        }
        4 => ResolvedDisplay {
            badge: "自定义 LCP",
            matched: false,
            active: false,
            profile_name: info.lens.trim().to_owned(),
            camera_label: optical.auto_summary.camera_label.trim().to_owned(),
            has_distortion: false,
            has_tca: false,
            has_vignette: false,
            override_active: false,
        },
        _ => from_summary(&optical.auto_summary, false),
    }
}

fn format_focal(focal_mm: f32, fallback: &str) -> String {
    if focal_mm.is_finite() && focal_mm > 0.0 {
        if (focal_mm - focal_mm.round()).abs() < 0.05 {
            format!("{:.0}mm", focal_mm.round())
        } else {
            format!("{focal_mm:.1}mm")
        }
    } else {
        fallback.trim().to_owned()
    }
}

fn format_aperture(aperture: f32, fallback: &str) -> String {
    if aperture.is_finite() && aperture > 0.0 {
        let tenths = (aperture * 10.0).round();
        if (tenths % 10.0).abs() < 1e-3 {
            format!("f/{:.0}", tenths / 10.0)
        } else {
            format!("f/{:.1}", tenths / 10.0)
        }
    } else {
        fallback.trim().to_owned()
    }
}

fn format_optics_exif(optical: Option<&LoadedOpticalInfo>, info: &LoadedPhotoInfo) -> String {
    let (focal, aperture) = match optical {
        Some(opt) => (
            format_focal(opt.focal_mm, &info.focal),
            format_aperture(opt.aperture, &info.aperture),
        ),
        None => (info.focal.trim().to_owned(), info.aperture.trim().to_owned()),
    };
    match (focal.is_empty(), aperture.is_empty()) {
        (false, false) => format!("{focal} · {aperture}"),
        (false, true) => focal,
        (true, false) => aperture,
        (true, true) => String::new(),
    }
}

fn paint_chip(ui: &mut Ui, text: &str, fill: Color32, border: Color32, color: Color32) {
    let font = FontId::proportional(10.);
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font, color);
    let size = vec2(galley.size().x + 10., 18.);
    let (_, rect) = ui.allocate_space(size);
    box_fill(ui, rect, fill, border);
    ui.painter().galley(
        rect.left_center() + vec2(5., -galley.size().y * 0.5),
        galley,
        color,
    );
}

fn status_card(ui: &mut Ui, display: &ResolvedDisplay, exif_optics: &str, palette: Palette) {
    egui::Frame::NONE
        .fill(palette.inset)
        .stroke(Stroke::new(1.0_f32, palette.line))
        .corner_radius(4)
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing = vec2(4., 5.);
            let top = row(ui, 18.);
            let (badge_fill, badge_border, badge_color) = if display.active {
                (
                    ui.visuals().selection.bg_fill,
                    ACCENT.gamma_multiply(0.65),
                    ACCENT,
                )
            } else if display.matched {
                (palette.raised, palette.strong, palette.secondary)
            } else {
                (palette.raised, palette.line, palette.subtle)
            };
            let badge_font = FontId::proportional(10.);
            let badge_galley = ui.painter().layout_no_wrap(
                display.badge.to_owned(),
                badge_font,
                badge_color,
            );
            let badge_w = (badge_galley.size().x + 12.).min(top.width());
            let badge_rect = Rect::from_min_size(top.min, vec2(badge_w, 18.));
            box_fill(ui, badge_rect, badge_fill, badge_border);
            ui.painter().with_clip_rect(badge_rect).galley(
                badge_rect.left_center() + vec2(6., -badge_galley.size().y * 0.5),
                badge_galley,
                badge_color,
            );

            if !exif_optics.is_empty() {
                let exif_rect = top.with_min_x((badge_rect.right() + 6.).min(top.right()));
                if exif_rect.width() > 16. {
                    ui.painter().with_clip_rect(exif_rect).text(
                        exif_rect.right_center(),
                        Align2::RIGHT_CENTER,
                        exif_optics,
                        FontId::monospace(10.),
                        palette.subtle,
                    );
                }
            }

            if !display.profile_name.is_empty() {
                let name_rect = row(ui, 16.);
                let color = if display.active {
                    palette.text
                } else {
                    palette.secondary
                };
                truncate(
                    ui,
                    name_rect,
                    &display.profile_name,
                    FontId::proportional(11.),
                    color,
                );
                let hover = if display.camera_label.is_empty() {
                    display.profile_name.clone()
                } else {
                    format!("{}\n{}", display.profile_name, display.camera_label)
                };
                ui.interact(
                    name_rect,
                    ui.id().with("optical-profile-name"),
                    Sense::hover(),
                )
                .on_hover_text(hover);
            }

            let mut caps: Vec<&str> = Vec::with_capacity(4);
            if display.has_distortion {
                caps.push("畸变");
            }
            if display.has_tca {
                caps.push("色差");
            }
            if display.has_vignette {
                caps.push("暗角");
            }
            if display.override_active {
                caps.push("手动覆写");
            }
            if !caps.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(4., 4.);
                    for cap in caps {
                        paint_chip(ui, cap, palette.raised, palette.line, palette.secondary);
                    }
                });
            }
        });
}

fn disclosure_with_default(ui: &mut Ui, id_salt: &str, label: &str, default_open: bool) -> bool {
    let id = ui.make_persistent_id(id_salt);
    let rect = row(ui, 24.);
    let palette = Palette::get(ui.ctx());
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(default_open);
    let r = button(ui, rect, id, label);
    if r.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    let color = if r.hovered() || r.has_focus() {
        palette.text
    } else {
        palette.secondary
    };
    paint(
        ui.painter(),
        Rect::from_center_size(rect.left_center() + vec2(6., 0.), vec2(12., 12.)),
        if open {
            "chevron-down"
        } else {
            "chevron-right"
        },
        color,
    );
    ui.painter().text(
        rect.left_center() + vec2(16., 0.),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(11.),
        color,
    );
    open
}

fn cached_lens_search(ui: &Ui, id: Id, query: &str, info: &LoadedPhotoInfo) -> Arc<[String]> {
    if let Some(cache) = ui.data(|d| d.get_temp::<LensSearchCache>(id)) {
        if cache.query == query
            && cache.camera_make == info.camera_make
            && cache.camera_model == info.camera_model
        {
            return cache.results;
        }
    }
    let results: Arc<[String]> = search_lensfun_lenses(
        query,
        &info.camera_make,
        &info.camera_model,
        LENS_SEARCH_LIMIT,
    )
    .into();
    ui.data_mut(|d| {
        d.insert_temp(
            id,
            LensSearchCache {
                query: query.to_owned(),
                camera_make: info.camera_make.clone(),
                camera_model: info.camera_model.clone(),
                results: Arc::clone(&results),
            },
        );
    });
    results
}

fn override_picker(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
    default_open: bool,
    palette: Palette,
) -> bool {
    let mut changed = false;
    let current = photo.lens_profile_override().map(str::to_owned);
    if !disclosure_with_default(ui, "lensfun-override-disclosure", "手动选择 Lensfun 镜头", default_open)
    {
        return false;
    }

    let query_id = ui.make_persistent_id(("lensfun-query", &info.path));
    let mut query = ui
        .data(|d| d.get_temp::<String>(query_id))
        .unwrap_or_default();

    let search_row = row(ui, 26.);
    let clear_w = 72.;
    let input_rect = at(search_row, 0., 0., (search_row.width() - clear_w - 6.).max(60.), 26.);
    let clear_rect = at(search_row, input_rect.width() + 6., 0., clear_w, 26.);

    palette.input(
        ui,
        input_rect,
        query_id.with("edit"),
        &mut query,
        "搜索镜头型号…",
        false,
    );
    ui.data_mut(|d| d.insert_temp(query_id, query.clone()));

    let clear_look = if current.is_some() {
        Look::Box
    } else {
        Look::Off
    };
    if action_button(
        ui,
        clear_rect,
        "x",
        "清除覆写",
        "清除手动镜头覆写，恢复自动匹配",
        clear_look,
    )
    .clicked()
    {
        changed |= photo.set_lens_profile_override(None);
    }

    let cache_id = ui.make_persistent_id(("lensfun-search-cache", &info.path));
    let results = cached_lens_search(ui, cache_id, &query, info);

    let selected_text = current
        .as_deref()
        .unwrap_or("自动匹配（未覆写）");
    let mut next_override: Option<Option<String>> = None;
    let combo = egui::ComboBox::from_id_salt(("lensfun-override-combo", &info.path))
        .width(ui.available_width())
        .selected_text(selected_text)
        .truncate()
        .show_ui(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
            if ui
                .selectable_label(current.is_none(), "自动匹配（无覆写）")
                .clicked()
            {
                next_override = Some(None);
            }
            if results.is_empty() {
                ui.separator();
                ui.weak("无匹配的 Lensfun 镜头");
            } else {
                ui.separator();
                for name in results.iter() {
                    if ui
                        .selectable_label(current.as_deref() == Some(name.as_str()), name)
                        .on_hover_text(name)
                        .clicked()
                    {
                        next_override = Some(Some(name.clone()));
                    }
                }
            }
        });
    if let Some(name) = current.as_deref() {
        combo.response.on_hover_text(name);
    }

    if let Some(choice) = next_override {
        match choice {
            Some(name) => {
                changed |= photo.set_lens_profile_override(Some(&name));
                if mode_index(photo.params.lens_profile_mode) == 2 {
                    photo.params.lens_profile_mode = 3.0;
                    changed = true;
                }
            }
            None => {
                changed |= photo.set_lens_profile_override(None);
            }
        }
    }

    changed
}

fn percent_slider(ui: &mut Ui, label: &str, value: &mut f32) -> bool {
    ResetSlider {
        unit: "%",
        ..Default::default()
    }
    .show(ui, label, value, 0.0..=200.0, 100.0, 0)
}

pub(super) fn section_controls(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
) -> bool {
    let mut changed = false;
    let palette = Palette::get(ui.ctx());
    let raw_mode = mode_index(photo.params.lens_profile_mode);
    let mut mode_value = if (0..=3).contains(&raw_mode) {
        raw_mode as f32
    } else {
        -1.0
    };

    if select(ui, "镜头配置", &mut mode_value, &MODES)
        && photo.params.lens_profile_mode != mode_value
    {
        photo.params.lens_profile_mode = mode_value;
        changed = true;
    }

    let current_mode = mode_index(photo.params.lens_profile_mode);
    if current_mode == 4 {
        ui.label(
            RichText::new("当前工程配置为自定义 LCP，可切换为以上模式启用矫正")
                .size(10.5)
                .color(palette.subtle),
        );
    } else if !info.is_raw && current_mode == 1 {
        ui.label(
            RichText::new("JPEG/PNG 默认不自动矫正，可切换为 Lensfun 手动启用")
                .size(10.5)
                .color(palette.subtle),
        );
    }

    let override_name = photo.lens_profile_override().map(str::to_owned);
    let exif_optics = format_optics_exif(info.optical.as_ref(), info);
    let resolved = if let Some(optical) = info.optical.as_ref() {
        Some(resolve_display(
            current_mode,
            override_name.as_deref(),
            info,
            optical,
        ))
    } else {
        override_name
            .as_deref()
            .map(|ov| override_display(ov, None, current_mode > 0))
    };

    if let Some(display) = resolved.as_ref() {
        status_card(ui, display, &exif_optics, palette);
    }

    if photo.params.lens_profile_mode > 0.5 {
        changed |= percent_slider(ui, "畸变矫正", &mut photo.params.lens_distortion_amount);
        changed |= percent_slider(ui, "色差矫正", &mut photo.params.lens_tca_amount);
        changed |= percent_slider(ui, "暗角矫正", &mut photo.params.lens_vignette_amount);
        changed |= toggle(ui, "自动裁切黑边", &mut photo.params.lens_auto_crop);

        let default_open = override_name.is_some()
            || (current_mode == 3 && resolved.as_ref().is_some_and(|d| !d.matched));
        changed |= override_picker(ui, photo, info, default_open, palette);
    }

    ui.add_space(4.);
    divider(ui, 0.);
    ui.add_space(2.);
    changed
}

pub(super) fn reset(photo: &mut PhotoEntry) -> bool {
    let mut changed = photo.set_lens_profile_override(None);
    let p = &mut photo.params;
    if p.lens_profile_mode != 1.0 {
        p.lens_profile_mode = 1.0;
        changed = true;
    }
    if p.lens_distortion_amount != 100.0 {
        p.lens_distortion_amount = 100.0;
        changed = true;
    }
    if p.lens_tca_amount != 100.0 {
        p.lens_tca_amount = 100.0;
        changed = true;
    }
    if p.lens_vignette_amount != 100.0 {
        p.lens_vignette_amount = 100.0;
        changed = true;
    }
    if p.lens_auto_crop != 1.0 {
        p.lens_auto_crop = 1.0;
        changed = true;
    }
    changed
}
