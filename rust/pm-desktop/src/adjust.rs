use std::sync::Arc;

use egui::{self, vec2, Align2, FontId, Id, Rect, Ui, UiBuilder};
use pm_engine::{
    native_wb_tables::native_wb_matrix, point_color::PointColor, project::PhotoEntry,
    raw::neutral_linear_srgb_to_kelvin_tint, AdjustParams,
};
use pm_sdk::{LoadedPhotoInfo, LoadedWbPreset};

mod color;
mod creative_look;
mod curve;
mod dcp;
mod film;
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

const COLOR_PICK_TARGET_ID: &str = "pm-color-pick-target";
const WB_FALLBACK_SNAP_ID: &str = "pm-wb-pick-fallback-snap";
const LIVE_HISTOGRAM_BINS_ID: &str = "pm-live-histogram-bins";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColorPickTarget {
    #[default]
    PointColor,
    WhiteBalance,
}

pub(crate) fn color_pick_target(ctx: &egui::Context) -> ColorPickTarget {
    ctx.data(|d| d.get_temp::<ColorPickTarget>(Id::new(COLOR_PICK_TARGET_ID)))
        .unwrap_or_default()
}

pub(crate) fn set_color_pick_target(ctx: &egui::Context, target: ColorPickTarget) {
    ctx.data_mut(|d| d.insert_temp(Id::new(COLOR_PICK_TARGET_ID), target));
}

#[allow(dead_code)]
pub(crate) fn publish_live_histogram_bins(ctx: &egui::Context, bins: Arc<[[u32; 256]; 4]>) {
    ctx.data_mut(|d| d.insert_temp(Id::new(LIVE_HISTOGRAM_BINS_ID), bins));
}

fn uses_kelvin_wb(p: &AdjustParams, info: &LoadedPhotoInfo) -> bool {
    info.is_raw || info.as_shot_wb.is_some() || p.kelvin > 0.0
}

fn mul_mat3(m: [f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn inv_mat3(m: [f32; 9]) -> Option<[f32; 9]> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if !det.is_finite() || det.abs() <= 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        c00 * inv,
        (m[2] * m[7] - m[1] * m[8]) * inv,
        (m[1] * m[5] - m[2] * m[4]) * inv,
        c01 * inv,
        (m[0] * m[8] - m[2] * m[6]) * inv,
        (m[2] * m[3] - m[0] * m[5]) * inv,
        c02 * inv,
        (m[1] * m[6] - m[0] * m[7]) * inv,
        (m[0] * m[4] - m[1] * m[3]) * inv,
    ])
}

/// Forward D65-normalized illuminant linear-sRGB color matching `s5_tone_local.wgsl::raw_wb`.
fn kelvin_illuminant_srgb(kelvin: f32) -> [f32; 3] {
    let t = kelvin.clamp(1500.0, 25000.0);
    let x = if t <= 4000.0 {
        -0.2661239e9 / (t * t * t) - 0.2343589e6 / (t * t) + 0.8776956e3 / t + 0.179910
    } else if t <= 7000.0 {
        -3.0258469e9 / (t * t * t) + 2.1070379e6 / (t * t) + 0.2226347e3 / t + 0.240390
    } else {
        -2.0064e9 / (t * t * t) + 1.9018e6 / (t * t) + 0.24748e3 / t + 0.237040
    };
    let y = if t <= 2222.0 {
        -1.1063814 * x * x * x - 1.34811020 * x * x + 2.18555832 * x - 0.20219683
    } else if t <= 4000.0 {
        -0.9549476 * x * x * x - 1.37418593 * x * x + 2.09137015 * x - 0.16748867
    } else {
        3.0817580 * x * x * x - 5.87338670 * x * x + 3.75112997 * x - 0.37001483
    };
    let yy = y.max(1e-4);
    let xyz = [x / yy, 1.0, (1.0 - x - y) / yy];
    [
        (3.2404542 * xyz[0] - 1.5371385 * xyz[1] - 0.4985314 * xyz[2]).max(1e-4),
        (-0.9692660 * xyz[0] + 1.8760108 * xyz[1] + 0.0415560 * xyz[2]).max(1e-4),
        (0.0556434 * xyz[0] - 0.2040259 * xyz[1] + 1.0572252 * xyz[2]).max(1e-4),
    ]
}

fn solve_relative_wb_temp_tint(linear_rgb: [f32; 3]) -> Option<(f32, f32)> {
    let [r, g, b] = linear_rgb;
    if !r.is_finite() || !g.is_finite() || !b.is_finite() || g <= 1e-5 {
        return None;
    }
    let cost = |temp: f32, tint: f32| -> f32 {
        let [rw, gw, bw] = mul_mat3(native_wb_matrix(temp, tint), [r, g, b]);
        if gw <= 1e-5 {
            return f32::INFINITY;
        }
        let dr = rw / gw - 1.0;
        let db = bw / gw - 1.0;
        dr * dr + db * db + 1e-7 * (temp * temp + tint * tint)
    };
    let mut best_t = 0.0_f32;
    let mut best_m = 0.0_f32;
    let mut best_c = cost(0.0, 0.0);
    for ti in -10..=10 {
        for mi in -10..=10 {
            let t = ti as f32 * 10.0;
            let m = mi as f32 * 10.0;
            let c = cost(t, m);
            if c < best_c {
                best_c = c;
                best_t = t;
                best_m = m;
            }
        }
    }
    let mut step = 5.0_f32;
    while step >= 0.25 {
        let mut improved = true;
        while improved {
            improved = false;
            for (dt, dm) in [(-step, 0.0), (step, 0.0), (0.0, -step), (0.0, step)] {
                let nt = (best_t + dt).clamp(-100.0, 100.0);
                let nm = (best_m + dm).clamp(-100.0, 100.0);
                let c = cost(nt, nm);
                if c + 1e-9 < best_c {
                    best_c = c;
                    best_t = nt;
                    best_m = nm;
                    improved = true;
                }
            }
        }
        step *= 0.5;
    }
    Some((best_t.round().clamp(-100.0, 100.0), best_m.round().clamp(-100.0, 100.0)))
}

/// Solve and apply White Balance from pre-WB scene-linear sRGB `[r, g, b]` (D65-anchored).
pub(crate) fn apply_wb_linear_sample(
    p: &mut AdjustParams,
    info: &LoadedPhotoInfo,
    linear_rgb: [f32; 3],
) -> bool {
    if uses_kelvin_wb(p, info) {
        let Some(solved) = neutral_linear_srgb_to_kelvin_tint(linear_rgb) else {
            return false;
        };
        let next_k = solved.kelvin.round().clamp(2000.0, 12500.0);
        let next_t = solved.tint.round().clamp(-100.0, 100.0);
        if (p.kelvin - next_k).abs() > 1e-3 || (p.tint - next_t).abs() > 1e-3 {
            p.kelvin = next_k;
            p.tint = next_t;
            return true;
        }
        false
    } else {
        let Some((next_temp, next_tint)) = solve_relative_wb_temp_tint(linear_rgb) else {
            return false;
        };
        if (p.temperature - next_temp).abs() > 1e-3 || (p.tint - next_tint).abs() > 1e-3 {
            p.temperature = next_temp;
            p.tint = next_tint;
            return true;
        }
        false
    }
}

/// Recover pre-WB linear sRGB from a post-WB Oklab sample (seamless fallback when canvas sampling
/// runs through `pick_point_color`).
fn oklab_post_wb_to_pre_wb_linear(
    p: &AdjustParams,
    info: &LoadedPhotoInfo,
    point: PointColor,
) -> Option<[f32; 3]> {
    let (sin_h, cos_h) = point.hue.to_radians().sin_cos();
    let a = point.chroma * cos_h;
    let b = point.chroma * sin_h;
    let l_ = point.lum + 0.3963377774 * a + 0.2158037573 * b;
    let m_ = point.lum - 0.1055613458 * a - 0.06385417283 * b;
    let s_ = point.lum - 0.08948418498 * a - 1.291485548 * b;
    let lc = l_ * l_ * l_;
    let mc = m_ * m_ * m_;
    let sc = s_ * s_ * s_;
    let post = [
        (4.077186584 * lc - 3.307622433 * mc + 0.2308591902 * sc).max(1e-5),
        (-1.268576503 * lc + 2.609687090 * mc - 0.3411557376 * sc).max(1e-5),
        (-0.004196542781 * lc - 0.7033996582 * mc + 1.706796050 * sc).max(1e-5),
    ];
    if uses_kelvin_wb(p, info) {
        let shot_k = info
            .as_shot_wb
            .as_ref()
            .and_then(|wb| wb.first())
            .copied()
            .filter(|k| k.is_finite() && *k > 0.0)
            .unwrap_or(6500.0) as f32;
        let shot_t = info
            .as_shot_wb
            .as_ref()
            .and_then(|wb| wb.get(1))
            .copied()
            .filter(|t| t.is_finite())
            .unwrap_or(0.0) as f32;
        let (eff_k, eff_t) = if p.kelvin > 0.0 {
            (p.kelvin, p.tint)
        } else {
            (shot_k, (shot_t + p.tint).clamp(-100.0, 100.0))
        };
        let inv_tint = inv_mat3(native_wb_matrix(0.0, eff_t))?;
        let untinted = mul_mat3(inv_tint, post);
        let ill = kelvin_illuminant_srgb(eff_k);
        let d65 = kelvin_illuminant_srgb(6500.0);
        Some([
            (untinted[0] * ill[0] / d65[0]).max(1e-5),
            (untinted[1] * ill[1] / d65[1]).max(1e-5),
            (untinted[2] * ill[2] / d65[2]).max(1e-5),
        ])
    } else {
        let inv_wb = inv_mat3(native_wb_matrix(p.temperature, p.tint))?;
        let pre = mul_mat3(inv_wb, post);
        Some([pre[0].max(1e-5), pre[1].max(1e-5), pre[2].max(1e-5)])
    }
}

// A group reset must not replace the rest of the recipe or create an empty history entry.
macro_rules! restore {
    ($p:ident, $($key:ident: $value:expr),+ $(,)?) => {{
        let mut changed = false;
        $(if $p.$key != $value { $p.$key = $value; changed = true; })+
        changed
    }};
}

fn diff(v: f32, default: f32) -> usize {
    usize::from((v - default).abs() > 1e-3)
}

fn profile_modified_count(photo: &PhotoEntry, is_raw: bool) -> usize {
    let p = &photo.params;
    usize::from(p.profile_id != 0. || (is_raw && photo.dcp_profile_path().is_some()))
        + diff(p.profile_amount, 100.)
}

fn color_modified_count(p: &AdjustParams) -> usize {
    diff(p.kelvin, 0.)
        + diff(p.temperature, 0.)
        + diff(p.tint, 0.)
        + diff(p.vibrance, 0.)
        + diff(p.saturation, 0.)
}

fn tone_modified_count(p: &AdjustParams) -> usize {
    diff(p.exposure, 0.)
        + diff(p.contrast, 0.)
        + diff(p.brightness, 0.)
        + diff(p.highlights, 0.)
        + diff(p.shadows, 0.)
        + diff(p.whites, 0.)
        + diff(p.blacks, 0.)
        + diff(p.clarity, 0.)
        + diff(p.dehaze, 0.)
        + usize::from(p.hdr_enabled)
        + diff(p.hdr_max_ev, 3.)
        + diff(p.sdr_brightness, 0.)
        + diff(p.sdr_contrast, 0.)
        + diff(p.sdr_highlights, 0.)
        + diff(p.sdr_shadows, 0.)
        + diff(p.sdr_whites, 0.)
        + diff(p.sdr_clarity, 0.)
}

fn curve_modified_count(photo: &PhotoEntry) -> usize {
    let p = &photo.params;
    photo
        .curves
        .iter()
        .filter(|pts| pts.as_slice() != curve::IDENTITY)
        .count()
        + usize::from(p.apply_curve <= 0.5)
        + p.parametric_regions.iter().map(|&v| diff(v, 0.)).sum::<usize>()
        + usize::from(p.parametric_splits != [25., 50., 75.])
}

fn hsl_modified_count(p: &AdjustParams) -> usize {
    p.hsl.iter().flatten().map(|&v| diff(v, 0.)).sum::<usize>()
        + usize::from(p.bw_enabled > 0.5)
        + p.bw_mix.iter().map(|&v| diff(v, 0.)).sum::<usize>()
}

fn grading_modified_count(p: &AdjustParams) -> usize {
    p.color_grading
        .iter()
        .filter(|band| band.iter().any(|&v| v.abs() > 1e-3))
        .count()
        + diff(p.grading_blending, 50.)
        + diff(p.grading_balance, 0.)
}

fn points_modified_count(p: &AdjustParams) -> usize {
    (p.point_count.round().max(0.) as usize).min(p.point_colors.len())
}

fn detail_modified_count(p: &AdjustParams, raw_noise: f32) -> usize {
    diff(p.sharpen, 0.)
        + diff(p.sharpen_radius, 1.)
        + diff(p.sharpen_detail, 25.)
        + diff(p.sharpen_masking, 0.)
        + diff(p.texture, 0.)
        + diff(p.color_noise, raw_noise)
        + diff(p.noise_reduction, 0.)
        + diff(p.ai_denoise_amount, 0.)
        + diff(p.color_noise_detail, 50.)
        + diff(p.color_noise_smoothness, 50.)
        + diff(p.noise_reduction_detail, 50.)
        + diff(p.noise_reduction_contrast, 0.)
}

fn grain_modified_count(p: &AdjustParams) -> usize {
    diff(p.grain_amount, 0.) + diff(p.grain_size, 1.) + diff(p.grain_roughness, 50.)
}

fn vignette_modified_count(p: &AdjustParams) -> usize {
    diff(p.vignette_style, 0.)
        + diff(p.vignette, 0.)
        + diff(p.vignette_roundness, 0.)
        + diff(p.vignette_feather, 50.)
        + diff(p.vignette_mid, 50.)
        + diff(p.vignette_highlights, 0.)
}

fn atmosphere_modified_count(p: &AdjustParams) -> usize {
    diff(p.fade, 0.)
        + diff(p.soft_glow, 0.)
        + diff(p.color_dispersion, 0.)
        + diff(p.radial_blur, 0.)
}

fn lens_modified_count(photo: &PhotoEntry) -> usize {
    let p = &photo.params;
    usize::from(photo.lens_profile_override().is_some())
        + diff(p.lens_profile_mode, 1.)
        + diff(p.lens_distortion_amount, 100.)
        + diff(p.lens_tca_amount, 100.)
        + diff(p.lens_vignette_amount, 100.)
        + diff(p.lens_auto_crop, 1.)
        + diff(p.distortion, 0.)
        + diff(p.chromatic_aberration, 0.)
        + diff(p.keystone_v, 0.)
        + diff(p.keystone_h, 0.)
}

fn calibration_modified_count(p: &AdjustParams) -> usize {
    diff(p.calib_rh, 0.)
        + diff(p.calib_rs, 0.)
        + diff(p.calib_gh, 0.)
        + diff(p.calib_gs, 0.)
        + diff(p.calib_bh, 0.)
        + diff(p.calib_bs, 0.)
}

pub(crate) fn is_modified(photo: &PhotoEntry, info: Option<&LoadedPhotoInfo>) -> bool {
    let is_raw = info.is_some_and(|i| i.is_raw);
    let raw_noise = if is_raw { 25. } else { 0. };
    let p = &photo.params;
    profile_modified_count(photo, is_raw)
        + film::film_modified_count(photo)
        + film::color_match_modified_count(p)
        + color_modified_count(p)
        + tone_modified_count(p)
        + curve_modified_count(photo)
        + hsl_modified_count(p)
        + grading_modified_count(p)
        + points_modified_count(p)
        + detail_modified_count(p, raw_noise)
        + grain_modified_count(p)
        + vignette_modified_count(p)
        + atmosphere_modified_count(p)
        + lens_modified_count(photo)
        + calibration_modified_count(p)
        > 0
}

pub fn panel(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
    picking: &mut bool,
) -> bool {
    let cached_hist = ui
        .ctx()
        .data(|d| d.get_temp::<Arc<[[u32; 256]; 4]>>(Id::new(LIVE_HISTOGRAM_BINS_ID)));
    panel_with_histogram(ui, photo, info, picking, cached_hist.as_deref())
}

pub fn panel_with_histogram(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
    picking: &mut bool,
    histogram: Option<&[[u32; 256]; 4]>,
) -> bool {
    let mut changed = false;
    let ctx = ui.ctx().clone();

    // Intercept a completed White Balance eyedropper sample if delivered through the shared
    // Point Color sample queue (`poll_color`), restoring `point_colors` untouched.
    if color_pick_target(&ctx) == ColorPickTarget::WhiteBalance {
        let snap_id = Id::new(WB_FALLBACK_SNAP_ID);
        let snap = ctx.data(|d| d.get_temp::<(String, usize, Option<PointColor>)>(snap_id));
        if let Some((snap_path, prev_count, prev_tail)) = snap {
            let cur_count = (photo.params.point_count.round().max(0.) as usize)
                .min(photo.params.point_colors.len());
            if snap_path == info.path && !*picking {
                if cur_count == prev_count + 1 && prev_count < photo.params.point_colors.len() {
                    let sampled = photo.params.point_colors[prev_count];
                    photo.params.point_colors[prev_count] = prev_tail.unwrap_or_default();
                    photo.params.point_count = prev_count as f32;
                    if let Some(pre_rgb) = oklab_post_wb_to_pre_wb_linear(&photo.params, info, sampled)
                    {
                        let _ = apply_wb_linear_sample(&mut photo.params, info, pre_rgb);
                    }
                    changed = true;
                }
                ctx.data_mut(|d| d.remove::<(String, usize, Option<PointColor>)>(snap_id));
                set_color_pick_target(&ctx, ColorPickTarget::PointColor);
            } else if snap_path != info.path {
                ctx.data_mut(|d| d.remove::<(String, usize, Option<PointColor>)>(snap_id));
                set_color_pick_target(&ctx, ColorPickTarget::PointColor);
            }
        } else if !*picking {
            set_color_pick_target(&ctx, ColorPickTarget::PointColor);
        }
    }

    ui.push_id(("adjust", &info.path), |ui| {
        ui.spacing_mut().item_spacing = vec2(0., 0.);
        divider(ui, 0.);
        let profile_count = profile_modified_count(photo, info.is_raw);
        let cl_count = creative_look::modified_count(&photo.params);
        let film_count = film::film_modified_count(photo);
        let unified_count = profile_count + cl_count + film_count;
        if section_with_count(ui, "配置文件与 LUT", false, unified_count, |ui| {
            changed |= unified_profile_panel(ui, photo, info, profile_count, cl_count, film_count);
        }) {
            if info.is_raw {
                changed |= photo.set_dcp_profile_path(None);
            }
            changed |= photo.set_global_lut_path(None);
            let p = &mut photo.params;
            changed |= restore!(
                p,
                profile_id: 0.,
                profile_amount: 100.,
                creative_look_id: 0.,
                creative_look_strength: 100.,
                creative_look_illuminant: 0.,
                global_lut_id: 0.,
                global_lut_strength: 100.,
                global_lut_color_space: 0.,
            );
        }
        let cm_count = film::color_match_modified_count(&photo.params);
        if section_with_count(ui, "参考图追色", false, cm_count, |ui| {
            changed |= film::color_match(ui, photo)
        }) {
            changed |= photo.set_color_match_ref_path(None);
            let p = &mut photo.params;
            if p.color_match_stats != Default::default() {
                p.color_match_stats = Default::default();
                changed = true;
            }
            changed |= restore!(
                p,
                color_match_strength: 0.,
                color_match_tone: 100.,
                color_match_color: 100.,
                color_match_skin_protect: 65.,
            );
        }
        let p = &mut photo.params;
        let color_count = color_modified_count(p);
        if section_with_count(ui, "颜色", true, color_count, |ui| {
            wb_eyedropper_bar(ui, p, info, picking);
            if info.is_raw && !info.wb_presets.is_empty() {
                changed |= wb_preset_picker(ui, p, info);
            }
            if info.is_raw || info.as_shot_wb.is_some() || p.kelvin > 0. {
                let shot = info
                    .as_shot_wb
                    .as_ref()
                    .and_then(|wb| wb.first())
                    .copied()
                    .filter(|k| k.is_finite() && *k > 0.)
                    .unwrap_or(6500.) as f32;
                let label = if p.kelvin > 0. {
                    "色温 (RAW)"
                } else {
                    "色温 (按拍摄)"
                };
                changed |= ResetSlider {
                    id_salt: Some("raw-kelvin"),
                    colors: &[0x4b7be5, 0xececef, 0xf5a623],
                    unit: "K",
                    as_shot: Some(shot.round()),
                    step: Some(50.),
                    ..Default::default()
                }
                .show(ui, label, &mut p.kelvin, 2000.0..=12500.0, 0., 0);
            } else {
                changed |=
                    gradient(ui, "色温", &mut p.temperature, &[0x4b7be5, 0x8c8c96, 0xf5a623]);
            }
            changed |= gradient(ui, "色调", &mut p.tint, &[0x4ec978, 0x8c8c96, 0xe064c8]);
            changed |=
                gradient(ui, "自然饱和度", &mut p.vibrance, &[0x6a6a74, 0x50a8e8, 0xe59c3c]);
            changed |= gradient(ui, "饱和度", &mut p.saturation, &[0x6a6a74, 0xe05a5a, 0xf5b841]);
        }) {
            changed |=
                restore!(p, kelvin: 0., temperature: 0., tint: 0., vibrance: 0., saturation: 0.);
        }
        let tone_count = tone_modified_count(p);
        if section_with_count(ui, "影调", true, tone_count, |ui| {
            changed |= slider(ui, "曝光", &mut p.exposure, -5.0..=5.0, 0., 2);
            for (label, value) in [
                ("对比度", &mut p.contrast),
                ("亮度", &mut p.brightness),
                ("高光", &mut p.highlights),
                ("阴影", &mut p.shadows),
                ("白色", &mut p.whites),
                ("黑色", &mut p.blacks),
                ("清晰度", &mut p.clarity),
                ("去雾", &mut p.dehaze),
            ] {
                changed |= signed(ui, label, value);
            }
            if disclosure(ui, "HDR 高动态范围", p.hdr_enabled) {
                if switch(
                    ui,
                    "启用 HDR 编辑与导出",
                    &mut p.hdr_enabled,
                    Some("开启后解锁 OpenEXR (.exr) 32-bit 线性高动态范围导出，并支持 SDR 预览映射微调"),
                ) {
                    changed = true;
                }
                ui.add_enabled_ui(p.hdr_enabled, |ui| {
                    changed |= ResetSlider {
                        unit: " EV",
                        step: Some(0.1),
                        ..Default::default()
                    }
                    .show(ui, "HDR 高光余量", &mut p.hdr_max_ev, 0.0..=5.0, 3., 1);
                    if disclosure(ui, "SDR 预览映射微调", false) {
                        for (label, value) in [
                            ("SDR 亮度", &mut p.sdr_brightness),
                            ("SDR 对比度", &mut p.sdr_contrast),
                            ("SDR 高光", &mut p.sdr_highlights),
                            ("SDR 阴影", &mut p.sdr_shadows),
                            ("SDR 白色", &mut p.sdr_whites),
                            ("SDR 清晰度", &mut p.sdr_clarity),
                        ] {
                            changed |= signed(ui, label, value);
                        }
                    }
                });
            }
        }) {
            if p.hdr_enabled {
                p.hdr_enabled = false;
                changed = true;
            }
            changed |= restore!(
                p,
                exposure: 0., contrast: 0., brightness: 0., highlights: 0.,
                shadows: 0., whites: 0., blacks: 0., clarity: 0., dehaze: 0.,
                hdr_max_ev: 3., sdr_brightness: 0., sdr_contrast: 0.,
                sdr_highlights: 0., sdr_shadows: 0., sdr_whites: 0., sdr_clarity: 0.,
            );
        }
        let curve_count = curve_modified_count(photo);
        if section_with_count(ui, "曲线", false, curve_count, |ui| {
            changed |= curve::global(ui, &mut photo.curves, &mut photo.params, histogram);
        }) {
            for points in &mut photo.curves {
                if *points != curve::IDENTITY {
                    *points = curve::IDENTITY.to_vec();
                    changed = true;
                }
            }
            let p = &mut photo.params;
            changed |= restore!(p, apply_curve: 1., parametric_regions: [0.; 4], parametric_splits: [25., 50., 75.]);
        }
        let p = &mut photo.params;
        let hsl_count = hsl_modified_count(p);
        if section_with_count(ui, "HSL", false, hsl_count, |ui| changed |= color::hsl(ui, p)) {
            changed |= restore!(p, hsl: [[0.; 3]; 8], bw_enabled: 0., bw_mix: [0.; 8]);
        }
        let grading_count = grading_modified_count(p);
        if section_with_count(ui, "色彩分级", false, grading_count, |ui| {
            changed |= color::grading(ui, p)
        }) {
            changed |=
                restore!(p, color_grading: [[0.; 3]; 4], grading_blending: 50., grading_balance: 0.);
        }
        let points_count = points_modified_count(p);
        if section_with_count(ui, "点颜色", false, points_count, |ui| {
            changed |= color::points(ui, p, picking)
        }) {
            if color_pick_target(&ctx) == ColorPickTarget::PointColor {
                *picking = false;
            }
            if p.point_count > 0. {
                p.point_count = 0.;
                p.point_colors.fill(Default::default());
                changed = true;
            }
        }
        changed |= effects(ui, photo, info);
        let p = &mut photo.params;
        let calib_count = calibration_modified_count(p);
        if section_with_count(ui, "校准", false, calib_count, |ui| {
            changed |= color::calibration(ui, p)
        }) {
            changed |= restore!(p, calib_rh: 0., calib_rs: 0., calib_gh: 0., calib_gs: 0., calib_bh: 0., calib_bs: 0.);
        }
    });
    changed
}

fn wb_eyedropper_bar(
    ui: &mut Ui,
    p: &AdjustParams,
    info: &LoadedPhotoInfo,
    picking: &mut bool,
) {
    let ctx = ui.ctx().clone();
    let wb_picking = *picking && color_pick_target(&ctx) == ColorPickTarget::WhiteBalance;
    let cur_count = (p.point_count.round().max(0.) as usize).min(p.point_colors.len());
    let bounds = row(ui, 30.);
    let label = if wb_picking {
        "取消白平衡取样"
    } else {
        "白平衡吸管"
    };
    let hint = "点击照片中的中性白或中性灰区域，自动计算并对齐色温与色调（Esc 取消）";
    let look = if wb_picking {
        crate::widgets::Look::Active
    } else {
        crate::widgets::Look::Box
    };
    if crate::widgets::button(ui, bounds, "pipette", label, hint, look).clicked() {
        if wb_picking {
            *picking = false;
            ctx.data_mut(|d| {
                d.remove::<(String, usize, Option<PointColor>)>(Id::new(WB_FALLBACK_SNAP_ID));
            });
            set_color_pick_target(&ctx, ColorPickTarget::PointColor);
        } else {
            set_color_pick_target(&ctx, ColorPickTarget::WhiteBalance);
            let tail = p.point_colors.get(cur_count).copied();
            ctx.data_mut(|d| {
                d.insert_temp(
                    Id::new(WB_FALLBACK_SNAP_ID),
                    (info.path.clone(), cur_count, tail),
                );
            });
            *picking = true;
        }
    }
    if wb_picking {
        ui.weak(crate::i18n::tr("点击画面中性白/灰区域校正白平衡，Esc 取消"));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProfileSubTab {
    CameraProfile,
    CreativeLook,
    FilmLut,
}

const PROFILE_SUBTAB_ID: &str = "pm-unified-profile-subtab";

fn unified_profile_panel(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
    profile_count: usize,
    cl_count: usize,
    film_count: usize,
) -> bool {
    let show_looks = creative_look::has_available_looks(info, &photo.params);
    let tab_id = Id::new(PROFILE_SUBTAB_ID);
    let mut active = ui
        .ctx()
        .data(|d| d.get_temp::<ProfileSubTab>(tab_id))
        .unwrap_or_else(|| {
            if show_looks && cl_count > 0 {
                ProfileSubTab::CreativeLook
            } else if film_count > 0 {
                ProfileSubTab::FilmLut
            } else {
                ProfileSubTab::CameraProfile
            }
        });
    if !show_looks && active == ProfileSubTab::CreativeLook {
        active = ProfileSubTab::CameraProfile;
        ui.ctx().data_mut(|d| d.insert_temp(tab_id, active));
    }

    let palette = Palette::get(ui.ctx());
    ui.spacing_mut().item_spacing.y = 8.0;
    let bar = row(ui, 26.0);
    let gap = 4.0;
    let tabs_3 = [
        (ProfileSubTab::CameraProfile, "配置文件", "dcp", profile_count),
        (ProfileSubTab::CreativeLook, "创意外观", "look", cl_count),
        (ProfileSubTab::FilmLut, "胶片 / LUT", "film", film_count),
    ];
    let tabs_2 = [
        (ProfileSubTab::CameraProfile, "配置文件", "dcp", profile_count),
        (ProfileSubTab::FilmLut, "胶片 / LUT", "film", film_count),
    ];
    let tabs: &[(ProfileSubTab, &str, &str, usize)] = if show_looks { &tabs_3 } else { &tabs_2 };
    let count_f = tabs.len() as f32;
    let tab_w = ((bar.width() - gap * (count_f - 1.0)) / count_f).max(56.0);
    for (idx, &(tab, label, salt, count)) in tabs.iter().enumerate() {
        let rect = Rect::from_min_size(
            egui::pos2(bar.left() + idx as f32 * (tab_w + gap), bar.top()),
            vec2(tab_w, bar.height()),
        );
        let selected = active == tab;
        let resp = crate::widgets::button_with_id(
            ui,
            ui.id().with(("profile-tab", salt)),
            rect,
            "",
            label,
            "",
            if selected {
                crate::widgets::Look::Active
            } else {
                crate::widgets::Look::Box
            },
        );
        if count > 0 && !selected {
            ui.painter().circle_filled(
                egui::pos2(rect.right() - 6.0, rect.top() + 6.0),
                2.5,
                palette.accent,
            );
        }
        if resp.clicked() && !selected {
            active = tab;
            ui.ctx().data_mut(|d| d.insert_temp(tab_id, active));
        }
    }

    match active {
        ProfileSubTab::CameraProfile => {
            let mut changed = profile(ui, photo, info);
            if !show_looks {
                let (btn_changed, imported) = creative_look::import_look_button(ui, photo);
                changed |= btn_changed;
                if imported {
                    ui.ctx()
                        .data_mut(|d| d.insert_temp(tab_id, ProfileSubTab::CreativeLook));
                }
            }
            changed
        }
        ProfileSubTab::CreativeLook => creative_look::section(ui, photo, info),
        ProfileSubTab::FilmLut => film::simulation(ui, photo),
    }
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
            crate::i18n::tr("RAW / 相机配置文件"),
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
        crate::i18n::tr("白平衡预设"),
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
        crate::i18n::tr("拍摄原样").to_owned()
    } else if let Some(preset) = matched {
        format_wb_preset(preset)
    } else {
        crate::i18n::tr("自定义").to_owned()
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
            if ui.selectable_label(as_shot, crate::i18n::tr("拍摄原样")).clicked()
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
    let detail_count = detail_modified_count(p, raw_noise);
    if section_with_count(ui, "细节", false, detail_count, |ui| {
        changed |= slider(ui, "锐化数量", &mut p.sharpen, 0.0..=150.0, 0., 0);
        changed |= slider(ui, "锐化半径", &mut p.sharpen_radius, 0.5..=3.0, 1., 1);
        changed |= amount(ui, "锐化细节", &mut p.sharpen_detail, 25.);
        changed |= amount(ui, "锐化蒙版", &mut p.sharpen_masking, 0.);
        changed |= signed(ui, "纹理", &mut p.texture);
        changed |= amount(ui, "祛颜色噪点", &mut p.color_noise, raw_noise);
        changed |= amount(ui, "祛亮度噪点", &mut p.noise_reduction, 0.);
        let ai_denoise = ui.add_enabled_ui(info.raw_denoise_ready, |ui| {
            changed |= amount(ui, "AI 原生降噪", &mut p.ai_denoise_amount, 0.);
        });
        if !info.raw_denoise_ready {
            let reason = if !info.is_raw {
                crate::i18n::tr("AI 原生降噪仅支持 Bayer RAW 原片（当前为非 RAW 图像）")
            } else {
                crate::i18n::tr("当前 RAW 传感器类型不受支持或 AI 原生降噪模型（RawNIND）未就绪")
            };
            ui.interact(
                ai_denoise.response.rect,
                ui.id().with("ai-denoise-disabled-hint"),
                egui::Sense::hover(),
            )
            .on_hover_text(reason);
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
    let grain_count = grain_modified_count(p);
    if section_with_count(ui, "颗粒", false, grain_count, |ui| {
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
    let vignette_count = vignette_modified_count(p);
    if section_with_count(ui, "暗角", false, vignette_count, |ui| {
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
    let atmosphere_count = atmosphere_modified_count(p);
    if section_with_count(ui, "氛围光效", false, atmosphere_count, |ui| {
        changed |= amount(ui, "胶片褪色", &mut p.fade, 0.);
        changed |= amount(ui, "高光柔光", &mut p.soft_glow, 0.);
        changed |= amount(ui, "光学色散", &mut p.color_dispersion, 0.);
        changed |= amount(ui, "径向模糊", &mut p.radial_blur, 0.);
    }) {
        changed |= restore!(p, fade: 0., soft_glow: 0., color_dispersion: 0., radial_blur: 0.);
    }
    let lens_count = lens_modified_count(photo);
    if section_with_count(ui, "镜头几何", false, lens_count, |ui| {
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
