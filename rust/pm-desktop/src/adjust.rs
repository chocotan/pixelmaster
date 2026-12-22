use egui::{self, vec2, Align2, FontId, Rect, Ui, UiBuilder};
use pm_engine::{project::PhotoEntry, AdjustParams};
use pm_sdk::{LoadedPhotoInfo, LoadedWbPreset};

mod color;
mod curve;
mod dcp;
mod lens;
mod slider;
mod widgets;
pub(crate) use color::hsl_channel;
pub use curve::curves;
pub use slider::slider;
use slider::ResetSlider;
pub(crate) use slider::{beauty_slider, beauty_slider_colored, skin_texture_slider};
use widgets::*;
pub(crate) use widgets::{disclosure, divider, section_with_count, switch};

// A group reset must not replace the rest of the recipe or create an empty history entry.
macro_rules! restore {
    ($p:ident, $($key:ident: $value:expr),+ $(,)?) => {{
        let mut changed = false;
        $(if $p.$key != $value { $p.$key = $value; changed = true; })+
        changed
    }};
}

pub fn panel(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
    picking: &mut bool,
) -> bool {
    let mut changed = false;
    ui.push_id(("adjust", &info.path), |ui| {
        ui.spacing_mut().item_spacing = vec2(0., 0.);
        divider(ui, 0.);
        if section(ui, "相机配置文件", |ui| changed |= profile(ui, photo, info)) {
            if info.is_raw {
                changed |= photo.set_dcp_profile_path(None);
            }
            let p = &mut photo.params;
            changed |= restore!(p, profile_id: 0., profile_amount: 100.);
        }
        let p = &mut photo.params;
        if section(ui, "颜色", |ui| {
            if info.is_raw && !info.wb_presets.is_empty() {
                changed |= wb_preset_picker(ui, p, info);
            }
            if info.is_raw || info.as_shot_wb.is_some() || p.kelvin > 0. {
                let shot = info.as_shot_wb.as_ref().and_then(|wb| wb.first()).copied()
                    .filter(|k| k.is_finite() && *k > 0.).unwrap_or(6500.) as f32;
                let label = if p.kelvin > 0. { "色温 (RAW)" } else { "色温 (按拍摄)" };
                changed |= ResetSlider {
                    colors: &[0x4b7be5, 0xececef, 0xf5a623], unit: "K", as_shot: Some(shot.round()), step: Some(50.), ..Default::default()
                }.show(ui, label, &mut p.kelvin, 2000.0..=12500.0, 0., 0);
            } else {
                changed |= gradient(ui, "色温", &mut p.temperature, &[0x4b7be5, 0x8c8c96, 0xf5a623]);
            }
            changed |= gradient(ui, "色调", &mut p.tint, &[0x4ec978, 0x8c8c96, 0xe064c8]);
            changed |= gradient(ui, "自然饱和度", &mut p.vibrance, &[0x6a6a74, 0x50a8e8, 0xe59c3c]);
            changed |= gradient(ui, "饱和度", &mut p.saturation, &[0x6a6a74, 0xe05a5a, 0xf5b841]);
        }) {
            changed |= restore!(p, kelvin: 0., temperature: 0., tint: 0., vibrance: 0., saturation: 0.);
        }
        if section(ui, "影调", |ui| {
            changed |= switch(ui, "HDR", &mut p.hdr_enabled, Some("保留高于 SDR 白色的亮部，用于 HDR 预览与 OpenEXR 导出"));
            if p.hdr_enabled {
                changed |= slider(ui, "最大曝光范围", &mut p.hdr_max_ev, 0.0..=5.0, 3., 1);
            }
            changed |= slider(ui, "曝光", &mut p.exposure, -5.0..=5.0, 0., 2);
            for (label, value) in [
                ("对比度", &mut p.contrast), ("亮度", &mut p.brightness),
                ("高光", &mut p.highlights), ("阴影", &mut p.shadows),
                ("白色", &mut p.whites), ("黑色", &mut p.blacks),
                ("清晰度", &mut p.clarity), ("去雾", &mut p.dehaze),
            ] { changed |= signed(ui, label, value); }
        }) {
            changed |= restore!(p, hdr_enabled: false, hdr_max_ev: 3., exposure: 0., contrast: 0.,
                brightness: 0., highlights: 0., shadows: 0., whites: 0., blacks: 0., clarity: 0., dehaze: 0.);
        }
        if section(ui, "曲线", |ui| {
            changed |= curve::global(ui, &mut photo.curves, p);
        }) {
            for points in &mut photo.curves {
                if *points != curve::IDENTITY {
                    *points = curve::IDENTITY.to_vec();
                    changed = true;
                }
            }
            changed |= restore!(p, apply_curve: 1., parametric_regions: [0.; 4], parametric_splits: [25., 50., 75.]);
        }
        if section(ui, "HSL", |ui| changed |= color::hsl(ui, p)) {
            changed |= restore!(p, hsl: [[0.; 3]; 8], bw_enabled: 0., bw_mix: [0.; 8]);
        }
        if section(ui, "色彩分级", |ui| changed |= color::grading(ui, p)) {
            changed |= restore!(p, color_grading: [[0.; 3]; 4], grading_blending: 50., grading_balance: 0.);
        }
        if section(ui, "点颜色", |ui| changed |= color::points(ui, p, picking)) {
            *picking = false;
            if p.point_count > 0. {
                p.point_count = 0.;
                p.point_colors.fill(Default::default());
                changed = true;
            }
        }
        changed |= effects(ui, photo, info);
        let p = &mut photo.params;
        if section(ui, "校准", |ui| changed |= color::calibration(ui, p)) {
            changed |= restore!(p, calib_rh: 0., calib_rs: 0., calib_gh: 0., calib_gs: 0., calib_bh: 0., calib_bs: 0.);
        }
    });
    changed
}

fn profile(ui: &mut Ui, photo: &mut PhotoEntry, info: &LoadedPhotoInfo) -> bool {
    const PROFILES: [&str; 6] = [
        "PixelMaster 色彩 (默认)",
        "中性 (Neutral)",
        "鲜艳 (Vivid)",
        "风景 (Landscape)",
        "人像 (Portrait)",
        "单色 (Monochrome)",
    ];
    let palette = Palette::get(ui.ctx());
    let make = info.camera_make.trim();
    let model = info.camera_model.trim();
    let camera = if make.is_empty() && model.is_empty() {
        info.camera.clone()
    } else if model.to_lowercase().starts_with(&make.to_lowercase()) {
        model.to_owned()
    } else {
        format!("{make} {model}").trim().to_owned()
    };
    ui.spacing_mut().item_spacing.y = 8.;
    let rect = row(ui, 24.);
    crate::icons::paint(
        ui.painter(),
        Rect::from_center_size(rect.left_center() + vec2(7., 0.), vec2(14., 14.)),
        "camera",
        palette.accent,
    );
    let origin = rect.left_center() + vec2(20., 0.);
    if camera.is_empty() {
        ui.painter().text(
            origin,
            Align2::LEFT_CENTER,
            "RAW / 相机配置文件",
            FontId::proportional(13.),
            palette.subtle,
        );
    } else {
        let galley = ui.painter().layout_no_wrap(
            camera.clone(),
            FontId::proportional(12.),
            palette.secondary,
        );
        let badge = Rect::from_min_size(
            origin - vec2(0., 10.5),
            vec2((galley.size().x + 14.).min(rect.width() - 20.), 21.),
        );
        box_fill(ui, badge, palette.inset, palette.line);
        ui.painter().with_clip_rect(badge).galley(
            origin + vec2(7., -galley.size().y * 0.5),
            galley,
            palette.secondary,
        );
        ui.interact(badge, ui.id().with("camera"), egui::Sense::hover())
            .on_hover_text(camera);
    }
    let mut changed = if info.is_raw {
        dcp::picker(ui, photo, info, &PROFILES)
    } else {
        select(ui, "", &mut photo.params.profile_id, &PROFILES)
    };
    if photo.params.profile_id != 0. || (info.is_raw && photo.dcp_profile_path().is_some()) {
        changed |= ResetSlider {
            unit: "%",
            ..Default::default()
        }
        .show(
            ui,
            "配置数量",
            &mut photo.params.profile_amount,
            0.0..=200.0,
            100.,
            0,
        );
    }
    changed
}

fn format_wb_preset(preset: &LoadedWbPreset) -> String {
    let label = preset.label.trim();
    if preset.kelvin.is_finite() && preset.kelvin > 0.0 {
        let k = preset.kelvin.round() as i32;
        if label.eq_ignore_ascii_case(&format!("{k}K")) {
            label.to_owned()
        } else {
            format!("{label} ({k}K)")
        }
    } else {
        label.to_owned()
    }
}

fn wb_preset_matches(p: &AdjustParams, preset: &LoadedWbPreset) -> bool {
    preset.kelvin.is_finite()
        && preset.tint.is_finite()
        && (p.kelvin - preset.kelvin).abs() < 1.0
        && (p.tint - preset.tint).abs() < 0.5
}

fn wb_preset_picker(ui: &mut Ui, p: &mut AdjustParams, info: &LoadedPhotoInfo) -> bool {
    let palette = Palette::get(ui.ctx());
    let line = row(ui, 36.);
    ui.painter().text(
        line.left_center(),
        Align2::LEFT_CENTER,
        "白平衡预设",
        FontId::proportional(13.),
        palette.secondary,
    );
    let combo_w = (line.width() - 72.).max(110.);
    let combo_rect = Rect::from_min_size(
        egui::pos2(line.right() - combo_w, line.center().y - 15.),
        vec2(combo_w, 30.),
    );
    let as_shot = p.kelvin <= 0.0 && p.tint.abs() <= 1e-4;
    let matched = (!as_shot)
        .then(|| {
            info.wb_presets
                .iter()
                .find(|preset| wb_preset_matches(p, preset))
        })
        .flatten();
    let selected = if as_shot {
        "拍摄原样".to_owned()
    } else if let Some(preset) = matched {
        format_wb_preset(preset)
    } else {
        "自定义".to_owned()
    };

    let mut changed = false;
    let mut child = ui.new_child(UiBuilder::new().max_rect(combo_rect));
    child.spacing_mut().interact_size.y = combo_rect.height();
    egui::ComboBox::from_id_salt("raw-wb-preset")
        .width(combo_rect.width())
        .selected_text(selected)
        .truncate()
        .show_ui(&mut child, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Truncate);
            if ui.selectable_label(as_shot, "拍摄原样").clicked()
                && (p.kelvin != 0.0 || p.tint != 0.0)
            {
                p.kelvin = 0.0;
                p.tint = 0.0;
                changed = true;
            }
            ui.separator();
            for preset in &info.wb_presets {
                let text = format_wb_preset(preset);
                let active = !as_shot && wb_preset_matches(p, preset);
                if ui.selectable_label(active, text).clicked()
                    && preset.kelvin.is_finite()
                    && preset.tint.is_finite()
                {
                    let next_k = preset.kelvin.clamp(2000.0, 12500.0);
                    let next_t = preset.tint.clamp(-100.0, 100.0);
                    if p.kelvin != next_k || p.tint != next_t {
                        p.kelvin = next_k;
                        p.tint = next_t;
                        changed = true;
                    }
                }
            }
        });
    changed
}

fn effects(ui: &mut Ui, photo: &mut PhotoEntry, info: &LoadedPhotoInfo) -> bool {
    let mut changed = false;
    let raw_noise = if info.is_raw { 25. } else { 0. };
    let p = &mut photo.params;
    if section(ui, "细节", |ui| {
        changed |= slider(ui, "锐化数量", &mut p.sharpen, 0.0..=150.0, 0., 0);
        changed |= slider(ui, "锐化半径", &mut p.sharpen_radius, 0.5..=3.0, 1., 1);
        changed |= amount(ui, "锐化细节", &mut p.sharpen_detail, 25.);
        changed |= amount(ui, "锐化蒙版", &mut p.sharpen_masking, 0.);
        changed |= signed(ui, "纹理", &mut p.texture);
        changed |= amount(ui, "祛颜色噪点", &mut p.color_noise, raw_noise);
        changed |= amount(ui, "祛亮度噪点", &mut p.noise_reduction, 0.);
        if info.raw_denoise_ready || p.ai_denoise_amount > 0. {
            ui.add_enabled_ui(info.raw_denoise_ready, |ui| {
                changed |= amount(ui, "AI 原生降噪", &mut p.ai_denoise_amount, 0.);
            });
        }
        if disclosure(ui, "降噪细节", false) {
            changed |= amount(ui, "颜色细节", &mut p.color_noise_detail, 50.);
            changed |= amount(ui, "颜色平滑", &mut p.color_noise_smoothness, 50.);
            changed |= amount(ui, "亮度细节", &mut p.noise_reduction_detail, 50.);
            changed |= amount(ui, "亮度对比", &mut p.noise_reduction_contrast, 0.);
        }
    }) {
        changed |= restore!(p, sharpen: 0., sharpen_radius: 1., sharpen_detail: 25., sharpen_masking: 0.,
            texture: 0., color_noise: raw_noise, color_noise_detail: 50., color_noise_smoothness: 50.,
            noise_reduction: 0., noise_reduction_detail: 50., noise_reduction_contrast: 0., ai_denoise_amount: 0.);
    }
    if section(ui, "颗粒", |ui| {
        changed |= amount(ui, "颗粒效果", &mut p.grain_amount, 0.);
        let mut size = p.grain_size * 25.;
        if amount(ui, "大小", &mut size, 25.) {
            p.grain_size = size / 25.;
            changed = true;
        }
        changed |= amount(ui, "粗糙度", &mut p.grain_roughness, 50.);
    }) {
        changed |= restore!(p, grain_amount: 0., grain_size: 1., grain_roughness: 50.);
    }
    if section(ui, "暗角", |ui| {
        changed |= select(
            ui,
            "暗角样式",
            &mut p.vignette_style,
            &["高光优先", "色彩优先", "叠加混合"],
        );
        changed |= signed(ui, "暗角大小", &mut p.vignette);
        changed |= signed(ui, "暗角圆度", &mut p.vignette_roundness);
        changed |= amount(ui, "暗角羽化", &mut p.vignette_feather, 50.);
        changed |= amount(ui, "暗角中点", &mut p.vignette_mid, 50.);
        changed |= amount(ui, "高光对比度", &mut p.vignette_highlights, 0.);
    }) {
        changed |= restore!(p, vignette_style: 0., vignette: 0., vignette_roundness: 0.,
            vignette_feather: 50., vignette_mid: 50., vignette_highlights: 0.);
    }
    if section(ui, "氛围光效", |ui| {
        changed |= amount(ui, "胶片褪色", &mut p.fade, 0.);
        changed |= amount(ui, "高光柔光", &mut p.soft_glow, 0.);
        changed |= amount(ui, "光学色散", &mut p.color_dispersion, 0.);
        changed |= amount(ui, "径向模糊", &mut p.radial_blur, 0.);
    }) {
        changed |= restore!(p, fade: 0., soft_glow: 0., color_dispersion: 0., radial_blur: 0.);
    }
    if section(ui, "镜头几何", |ui| {
        changed |= lens::section_controls(ui, photo, info);
        let p = &mut photo.params;
        changed |= signed(ui, "镜头畸变", &mut p.distortion);
        changed |= signed(ui, "横向色差校正", &mut p.chromatic_aberration);
        changed |= signed(ui, "垂直透视", &mut p.keystone_v);
        changed |= signed(ui, "水平透视", &mut p.keystone_h);
    }) {
        changed |= lens::reset(photo);
        let p = &mut photo.params;
        changed |=
            restore!(p, distortion: 0., chromatic_aberration: 0., keystone_v: 0., keystone_h: 0.);
    }
    changed
}

fn signed(ui: &mut Ui, label: &str, value: &mut f32) -> bool {
    slider(ui, label, value, -100.0..=100.0, 0., 0)
}

pub(crate) fn local_exposure(ui: &mut Ui, value: &mut f32) -> bool {
    ResetSlider {
        unit: " EV",
        step: Some(0.05),
        ..Default::default()
    }
    .show(ui, "曝光", value, -5.0..=5., 0., 2)
}

fn gradient(ui: &mut Ui, label: &str, value: &mut f32, colors: &[u32]) -> bool {
    ResetSlider {
        colors,
        ..Default::default()
    }
    .show(ui, label, value, -100.0..=100.0, 0., 0)
}

fn amount(ui: &mut Ui, label: &str, value: &mut f32, default: f32) -> bool {
    slider(ui, label, value, 0.0..=100.0, default, 0)
}

pub(super) fn toggle(ui: &mut Ui, label: &str, value: &mut f32) -> bool {
    let mut checked = *value > 0.5;
    if switch(ui, label, &mut checked, None) {
        *value = if checked { 1. } else { 0. };
        return true;
    }
    false
}
