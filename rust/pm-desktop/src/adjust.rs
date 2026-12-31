use std::sync::Arc;

use egui::{self, pos2, vec2, Align2, FontId, Id, Rect, Ui, UiBuilder};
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
pub(crate) use widgets::{
    disclosure, divider, flush_orphaned_bypass, section_with_bypass, section_with_bypass_params,
    section_with_count, select, switch, take_bypass_preview_delta,
};

const COLOR_PICK_TARGET_ID: &str = "pm-color-pick-target";
const WB_FALLBACK_SNAP_ID: &str = "pm-wb-pick-fallback-snap";
const LIVE_HISTOGRAM_BINS_ID: &str = "pm-live-histogram-bins";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColorPickTarget {
    #[default]
    PointColor,
    WhiteBalance,
    LensBlurFocus,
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
        let solved_ohno = (p.wb_model_version >= 1)
            .then(|| pm_engine::wb_ohno::neutral_linear_srgb_to_ohno_kelvin_tint(linear_rgb))
            .flatten();
        let (next_k, next_t) = if let Some((ok, ot)) = solved_ohno {
            (ok.round().clamp(2000.0, 12500.0), ot.round().clamp(-100.0, 100.0))
        } else {
            let Some(solved) = neutral_linear_srgb_to_kelvin_tint(linear_rgb) else {
                return false;
            };
            (
                solved.kelvin.round().clamp(2000.0, 12500.0),
                solved.tint.round().clamp(-100.0, 100.0),
            )
        };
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
        + usize::from(p.wb_model_version != 0)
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
        + usize::from(p.tone_mapping_mode != 0)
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
    diff(p.grain_amount, 0.)
        + diff(p.grain_size, 1.)
        + diff(p.grain_roughness, 50.)
        + usize::from(p.grain_version != 0)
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

fn lens_blur_modified_count(p: &AdjustParams) -> usize {
    diff(p.lens_blur_amount, 0.)
        + diff(p.lens_blur_focus, 0.5)
        + diff(p.lens_blur_range, 0.2)
        + diff(p.lens_blur_catseye, 0.)
}

fn lens_modified_count(photo: &PhotoEntry) -> usize {
    let p = &photo.params;
    usize::from(photo.lens_profile_override().is_some())
        + diff(p.lens_profile_mode, 1.)
        + diff(p.lens_distortion_amount, 100.)
        + diff(p.lens_tca_amount, 100.)
        + diff(p.lens_vignette_amount, 100.)
        + diff(p.lens_auto_crop, 1.)
        + diff(p.defringe_amount, 0.)
        + diff(p.chromatic_aberration, 0.)
}

fn calibration_modified_count(p: &AdjustParams) -> usize {
    diff(p.calib_rh, 0.)
        + diff(p.calib_rs, 0.)
        + diff(p.calib_gh, 0.)
        + diff(p.calib_gs, 0.)
        + diff(p.calib_bh, 0.)
        + diff(p.calib_bs, 0.)
        + usize::from(p.calibration_version != 0)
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
        + lens_blur_modified_count(p)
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
        let en = crate::i18n::is_en();

        // 1. 颜色
        let color_count = color_modified_count(&photo.params);
        if section_with_bypass(
            ui,
            photo,
            "颜色",
            true,
            color_count,
            |photo| {
                let p = &mut photo.params;
                p.kelvin = 0.;
                p.temperature = 0.;
                p.tint = 0.;
                p.vibrance = 0.;
                p.saturation = 0.;
                p.wb_model_version = 0;
            },
            |ui, photo| {
                let p = &mut photo.params;
                changed |= wb_controls(ui, p, info, picking);
                let light = Palette::get(ui.ctx()).light;
                let temp_colors: &[u32] = if light {
                    &[0x5B82C4, 0x9CA3AF, 0xD49448]
                } else {
                    &[0x2E4C80, 0x6E6E77, 0x9A6B28]
                };
                let tint_colors: &[u32] = if light {
                    &[0x489E78, 0x9CA3AF, 0xB85D9E]
                } else {
                    &[0x2D6A4F, 0x6E6E77, 0x7B3B6E]
                };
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
                        colors: temp_colors,
                        unit: "K",
                        as_shot: Some(shot.round()),
                        step: Some(50.),
                        ..Default::default()
                    }
                    .show(ui, label, &mut p.kelvin, 2000.0..=12500.0, 0., 0);
                } else {
                    changed |= gradient(ui, "色温", &mut p.temperature, temp_colors);
                }
                changed |= gradient(ui, "色调", &mut p.tint, tint_colors);
                changed |= signed(ui, "自然饱和度", &mut p.vibrance);
                changed |= signed(ui, "饱和度", &mut p.saturation);
                let mut wb_v = f32::from(p.wb_model_version.min(1));
                if select(ui, "白平衡算法", &mut wb_v, &["经典曲线", "CIE Ohno 正交"]) {
                    p.wb_model_version = wb_v.round().clamp(0.0, 1.0) as u8;
                    changed = true;
                }
            },
        ) {
            let p = &mut photo.params;
            changed |=
                restore!(p, kelvin: 0., temperature: 0., tint: 0., vibrance: 0., saturation: 0.);
            if p.wb_model_version != 0 {
                p.wb_model_version = 0;
                changed = true;
            }
        }

        // 2. 影调
        let tone_count = tone_modified_count(&photo.params);
        if section_with_bypass(
            ui,
            photo,
            "影调",
            true,
            tone_count,
            |photo| {
                let p = &mut photo.params;
                p.hdr_enabled = false;
                p.tone_mapping_mode = 0;
                p.exposure = 0.;
                p.contrast = 0.;
                p.brightness = 0.;
                p.highlights = 0.;
                p.shadows = 0.;
                p.whites = 0.;
                p.blacks = 0.;
                p.clarity = 0.;
                p.dehaze = 0.;
                p.hdr_max_ev = 3.;
                p.sdr_brightness = 0.;
                p.sdr_contrast = 0.;
                p.sdr_highlights = 0.;
                p.sdr_shadows = 0.;
                p.sdr_whites = 0.;
                p.sdr_clarity = 0.;
            },
            |ui, photo| {
                let p = &mut photo.params;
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
                let mut tm = f32::from(p.tone_mapping_mode.min(1));
                if select(ui, "色调映射", &mut tm, &["标准胶片", "ALDRT 广色域"]) {
                    p.tone_mapping_mode = tm.round().clamp(0.0, 1.0) as u8;
                    changed = true;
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
            },
        ) {
            let p = &mut photo.params;
            if p.hdr_enabled {
                p.hdr_enabled = false;
                changed = true;
            }
            if p.tone_mapping_mode != 0 {
                p.tone_mapping_mode = 0;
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

        // 3. 曲线
        let curve_count = curve_modified_count(photo);
        if section_with_bypass(
            ui,
            photo,
            "曲线",
            false,
            curve_count,
            |photo| {
                for points in &mut photo.curves {
                    *points = curve::IDENTITY.to_vec();
                }
                photo.params.apply_curve = 1.;
                photo.params.parametric_regions = [0.; 4];
                photo.params.parametric_splits = [25., 50., 75.];
            },
            |ui, photo| {
                changed |= curve::global(ui, &mut photo.curves, &mut photo.params, histogram);
            },
        ) {
            for points in &mut photo.curves {
                if *points != curve::IDENTITY {
                    *points = curve::IDENTITY.to_vec();
                    changed = true;
                }
            }
            let p = &mut photo.params;
            changed |= restore!(p, apply_curve: 1., parametric_regions: [0.; 4], parametric_splits: [25., 50., 75.]);
        }

        // 4. 风格与追色 ([配置文件 | 创意风格 | 胶片 LUT | 参考追色])
        let profile_count = profile_modified_count(photo, info.is_raw);
        let cl_count = creative_look::modified_count(&photo.params);
        let film_count = film::film_modified_count(photo);
        let cm_count = film::color_match_modified_count(&photo.params);
        let style_count = profile_count + cl_count + film_count + cm_count;
        let style_title = if en { "Look & Color Match" } else { "风格与追色" };
        if section_with_bypass(
            ui,
            photo,
            style_title,
            false,
            style_count,
            |photo| {
                if info.is_raw {
                    let _ = photo.set_dcp_profile_path(None);
                }
                let _ = photo.set_global_lut_path(None);
                let _ = photo.set_color_match_ref_path(None);
                let p = &mut photo.params;
                p.profile_id = 0.;
                p.profile_amount = 100.;
                p.creative_look_id = 0.;
                p.creative_look_strength = 100.;
                p.creative_look_illuminant = 0.;
                p.global_lut_id = 0.;
                p.global_lut_strength = 100.;
                p.global_lut_color_space = 0.;
                p.color_match_stats = Default::default();
                p.color_match_strength = 0.;
                p.color_match_tone = 100.;
                p.color_match_color = 100.;
                p.color_match_skin_protect = 65.;
            },
            |ui, photo| {
                changed |= unified_profile_panel(
                    ui,
                    photo,
                    info,
                    profile_count,
                    cl_count,
                    film_count,
                    cm_count,
                );
            },
        ) {
            if info.is_raw {
                changed |= photo.set_dcp_profile_path(None);
            }
            changed |= photo.set_global_lut_path(None);
            changed |= photo.set_color_match_ref_path(None);
            let p = &mut photo.params;
            if p.color_match_stats != Default::default() {
                p.color_match_stats = Default::default();
                changed = true;
            }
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
                color_match_strength: 0.,
                color_match_tone: 100.,
                color_match_color: 100.,
                color_match_skin_protect: 65.,
            );
        }

        // 5. 混色器 ([HSL | 点颜色])
        let hsl_count = hsl_modified_count(&photo.params);
        let points_count = points_modified_count(&photo.params);
        let mixer_count = hsl_count + points_count;
        let mixer_title = if en { "Color Mixer" } else { "混色器" };
        if section_with_bypass(
            ui,
            photo,
            mixer_title,
            false,
            mixer_count,
            |photo| {
                let p = &mut photo.params;
                p.hsl = [[0.; 3]; 8];
                p.bw_enabled = 0.;
                p.bw_mix = [0.; 8];
                p.point_count = 0.;
                p.point_colors.fill(Default::default());
            },
            |ui, photo| {
                changed |= color_mixer_panel(
                    ui,
                    &mut photo.params,
                    picking,
                    hsl_count,
                    points_count,
                );
            },
        ) {
            if color_pick_target(&ctx) == ColorPickTarget::PointColor {
                *picking = false;
            }
            let p = &mut photo.params;
            changed |= restore!(p, hsl: [[0.; 3]; 8], bw_enabled: 0., bw_mix: [0.; 8]);
            if p.point_count > 0. {
                p.point_count = 0.;
                p.point_colors.fill(Default::default());
                changed = true;
            }
        }

        // 6. 色彩分级
        let grading_count = grading_modified_count(&photo.params);
        if section_with_bypass(
            ui,
            photo,
            "色彩分级",
            false,
            grading_count,
            |photo| {
                let p = &mut photo.params;
                p.color_grading = [[0.; 3]; 4];
                p.grading_blending = 50.;
                p.grading_balance = 0.;
            },
            |ui, photo| changed |= color::grading(ui, &mut photo.params),
        ) {
            let p = &mut photo.params;
            changed |=
                restore!(p, color_grading: [[0.; 3]; 4], grading_blending: 50., grading_balance: 0.);
        }

        // 7. 细节 + 8. 光学矫正 + 9. 质感与光效 + 10. 镜头虚化 (2.5D)
        changed |= effects(ui, photo, info, picking);

        // 11. 相机校准
        let calib_count = calibration_modified_count(&photo.params);
        let calib_title = if en {
            "Camera Calibration"
        } else {
            "相机校准"
        };
        if section_with_bypass(
            ui,
            photo,
            calib_title,
            false,
            calib_count,
            |photo| {
                let p = &mut photo.params;
                p.calibration_version = 0;
                p.calib_rh = 0.;
                p.calib_rs = 0.;
                p.calib_gh = 0.;
                p.calib_gs = 0.;
                p.calib_bh = 0.;
                p.calib_bs = 0.;
            },
            |ui, photo| changed |= color::calibration(ui, &mut photo.params),
        ) {
            let p = &mut photo.params;
            if p.calibration_version != 0 {
                p.calibration_version = 0;
                changed = true;
            }
            changed |= restore!(p, calib_rh: 0., calib_rs: 0., calib_gh: 0., calib_gs: 0., calib_bh: 0., calib_bs: 0.);
        }
    });
    changed
}

fn segmented_subtabs_with_dots(
    ui: &mut Ui,
    id: Id,
    labels: &[&str],
    counts: &[usize],
    active: &mut usize,
) -> bool {
    let palette = Palette::get(ui.ctx());
    let bar = row(ui, 26.0);
    let changed = palette.segmented(ui, bar, id, labels, active);
    let inner = bar.shrink(2.0);
    let seg_w = (inner.width() / labels.len().max(1) as f32).max(0.0);
    for (idx, &count) in counts.iter().enumerate() {
        if count > 0 && idx != *active {
            let right = if idx + 1 == labels.len() {
                inner.right()
            } else {
                inner.left() + (idx + 1) as f32 * seg_w
            };
            ui.painter().circle_filled(
                pos2(right - 5.5, inner.top() + 5.5),
                2.2,
                palette.accent,
            );
        }
    }
    changed
}

const MIXER_SUBTAB_ID: &str = "pm-color-mixer-subtab";

fn color_mixer_panel(
    ui: &mut Ui,
    p: &mut AdjustParams,
    picking: &mut bool,
    hsl_count: usize,
    points_count: usize,
) -> bool {
    let en = crate::i18n::is_en();
    let tab_id = Id::new(MIXER_SUBTAB_ID);
    let mut active = ui
        .ctx()
        .data(|d| d.get_temp::<usize>(tab_id))
        .unwrap_or_else(|| usize::from(hsl_count == 0 && points_count > 0))
        .min(1);
    ui.spacing_mut().item_spacing.y = 6.0;
    let labels = ["HSL", if en { "Point Color" } else { "点颜色" }];
    if segmented_subtabs_with_dots(ui, tab_id, &labels, &[hsl_count, points_count], &mut active) {
        ui.ctx().data_mut(|d| d.insert_temp(tab_id, active));
    }
    if active == 0 {
        color::hsl(ui, p)
    } else {
        color::points(ui, p, picking)
    }
}

fn wb_controls(
    ui: &mut Ui,
    p: &mut AdjustParams,
    info: &LoadedPhotoInfo,
    picking: &mut bool,
) -> bool {
    let ctx = ui.ctx().clone();
    let wb_picking = *picking && color_pick_target(&ctx) == ColorPickTarget::WhiteBalance;
    let cur_count = (p.point_count.round().max(0.) as usize).min(p.point_colors.len());
    let has_presets = info.is_raw && !info.wb_presets.is_empty();
    let hint = "点击照片中的中性白或中性灰区域，自动计算并对齐色温与色调（Esc 取消）";
    let mut changed = false;

    let mut toggle_wb_pick = || {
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
    };

    if has_presets {
        let palette = Palette::get(ui.ctx());
        let line = row(ui, 32.);
        ui.painter().text(
            line.left_center(),
            Align2::LEFT_CENTER,
            crate::i18n::tr("白平衡预设"),
            FontId::proportional(12.5),
            palette.secondary,
        );
        let combo_w = (line.width() - 104.).max(108.);
        let combo_rect = Rect::from_min_size(
            pos2(line.right() - combo_w, line.center().y - 14.),
            vec2(combo_w, 28.),
        );
        let pipette_rect = Rect::from_min_size(
            pos2(combo_rect.left() - 32., line.center().y - 14.),
            vec2(28., 28.),
        );
        let look = if wb_picking {
            crate::widgets::Look::Active
        } else {
            crate::widgets::Look::Box
        };
        if crate::widgets::button(ui, pipette_rect, "pipette", "", hint, look).clicked() {
            toggle_wb_pick();
        }
        changed |= wb_preset_combo(ui, p, info, combo_rect);
    } else {
        let bounds = row(ui, 28.);
        let label = if wb_picking {
            "取消白平衡取样"
        } else {
            "白平衡吸管"
        };
        let look = if wb_picking {
            crate::widgets::Look::Active
        } else {
            crate::widgets::Look::Box
        };
        if crate::widgets::button(ui, bounds, "pipette", label, hint, look).clicked() {
            toggle_wb_pick();
        }
    }

    if wb_picking {
        ui.weak(crate::i18n::tr("点击画面中性白/灰区域校正白平衡，Esc 取消"));
    }
    changed
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProfileSubTab {
    CameraProfile,
    CreativeLook,
    FilmLut,
    ColorMatch,
}

const PROFILE_SUBTAB_ID: &str = "pm-unified-profile-subtab";

fn unified_profile_panel(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    info: &LoadedPhotoInfo,
    profile_count: usize,
    cl_count: usize,
    film_count: usize,
    cm_count: usize,
) -> bool {
    let en = crate::i18n::is_en();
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
            } else if cm_count > 0 {
                ProfileSubTab::ColorMatch
            } else {
                ProfileSubTab::CameraProfile
            }
        });
    if !show_looks && active == ProfileSubTab::CreativeLook {
        active = ProfileSubTab::CameraProfile;
        ui.ctx().data_mut(|d| d.insert_temp(tab_id, active));
    }

    ui.spacing_mut().item_spacing.y = 8.0;
    let tabs_4 = [
        (
            ProfileSubTab::CameraProfile,
            if en { "Profile" } else { "配置文件" },
            profile_count,
        ),
        (
            ProfileSubTab::CreativeLook,
            if en { "Look" } else { "创意风格" },
            cl_count,
        ),
        (
            ProfileSubTab::FilmLut,
            if en { "Film LUT" } else { "胶片 LUT" },
            film_count,
        ),
        (
            ProfileSubTab::ColorMatch,
            if en { "Match" } else { "参考追色" },
            cm_count,
        ),
    ];
    let tabs_3 = [
        (
            ProfileSubTab::CameraProfile,
            if en { "Profile" } else { "配置文件" },
            profile_count,
        ),
        (
            ProfileSubTab::FilmLut,
            if en { "Film LUT" } else { "胶片 LUT" },
            film_count,
        ),
        (
            ProfileSubTab::ColorMatch,
            if en { "Match" } else { "参考追色" },
            cm_count,
        ),
    ];
    let tabs: &[(ProfileSubTab, &str, usize)] = if show_looks { &tabs_4 } else { &tabs_3 };
    let labels: Vec<&str> = tabs.iter().map(|t| t.1).collect();
    let counts: Vec<usize> = tabs.iter().map(|t| t.2).collect();
    let mut active_idx = tabs.iter().position(|t| t.0 == active).unwrap_or(0);
    if segmented_subtabs_with_dots(ui, tab_id, &labels, &counts, &mut active_idx) {
        active = tabs[active_idx].0;
        ui.ctx().data_mut(|d| d.insert_temp(tab_id, active));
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
        ProfileSubTab::ColorMatch => film::color_match(ui, photo),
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

fn wb_preset_combo(
    ui: &mut Ui,
    p: &mut AdjustParams,
    info: &LoadedPhotoInfo,
    combo_rect: Rect,
) -> bool {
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
    let selected_label = selected.clone();
    let combo = egui::ComboBox::from_id_salt("raw-wb-preset")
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
    combo.response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::ComboBox,
            child.is_enabled(),
            selected_label.clone(),
        )
    });
    changed
}

fn effects(ui: &mut Ui, photo: &mut PhotoEntry, info: &LoadedPhotoInfo, picking: &mut bool) -> bool {
    let mut changed = false;
    let ctx = ui.ctx().clone();
    let en = crate::i18n::is_en();
    let raw_noise = if info.is_raw { 25. } else { 0. };

    // 7. 细节
    let detail_count = detail_modified_count(&photo.params, raw_noise);
    if section_with_bypass(
        ui,
        photo,
        "细节",
        false,
        detail_count,
        |photo| {
            let p = &mut photo.params;
            p.sharpen = 0.;
            p.sharpen_radius = 1.;
            p.sharpen_detail = 25.;
            p.sharpen_masking = 0.;
            p.texture = 0.;
            p.color_noise = raw_noise;
            p.color_noise_detail = 50.;
            p.color_noise_smoothness = 50.;
            p.noise_reduction = 0.;
            p.noise_reduction_detail = 50.;
            p.noise_reduction_contrast = 0.;
            p.ai_denoise_amount = 0.;
        },
        |ui, photo| {
            let p = &mut photo.params;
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
                    crate::i18n::tr("AI 原生降噪仅支持相机 RAW 原片（Bayer / 富士 X-Trans）")
                } else {
                    crate::i18n::tr("当前 RAW 传感器暂不受支持或 AI 原生降噪模型未就绪")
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
        },
    ) {
        let p = &mut photo.params;
        changed |= restore!(p, sharpen: 0., sharpen_radius: 1., sharpen_detail: 25., sharpen_masking: 0.,
            texture: 0., color_noise: raw_noise, color_noise_detail: 50., color_noise_smoothness: 50.,
            noise_reduction: 0., noise_reduction_detail: 50., noise_reduction_contrast: 0., ai_denoise_amount: 0.);
    }

    // 8. 光学矫正
    let lens_count = lens_modified_count(photo);
    let optics_title = if en { "Optics" } else { "光学矫正" };
    if section_with_bypass(
        ui,
        photo,
        optics_title,
        false,
        lens_count,
        |photo| {
            let _ = lens::reset(photo);
            photo.params.chromatic_aberration = 0.;
        },
        |ui, photo| {
            changed |= lens::section_controls(ui, photo, info);
            let p = &mut photo.params;
            changed |= signed(ui, "横向色差校正", &mut p.chromatic_aberration);
        },
    ) {
        changed |= lens::reset(photo);
        let p = &mut photo.params;
        changed |= restore!(p, chromatic_aberration: 0.);
    }

    // 9. 质感与光效 ([暗角 | 颗粒 | 光效])
    let vignette_count = vignette_modified_count(&photo.params);
    let grain_count = grain_modified_count(&photo.params);
    let atmosphere_count = atmosphere_modified_count(&photo.params);
    let effects_count = vignette_count + grain_count + atmosphere_count;
    let effects_title = if en {
        "Effects & Glow"
    } else {
        "质感与光效"
    };
    if section_with_bypass(
        ui,
        photo,
        effects_title,
        false,
        effects_count,
        |photo| {
            let p = &mut photo.params;
            p.vignette_style = 0.;
            p.vignette = 0.;
            p.vignette_roundness = 0.;
            p.vignette_feather = 50.;
            p.vignette_mid = 50.;
            p.vignette_highlights = 0.;
            p.grain_version = 0;
            p.grain_amount = 0.;
            p.grain_size = 1.;
            p.grain_roughness = 50.;
            p.fade = 0.;
            p.soft_glow = 0.;
            p.color_dispersion = 0.;
            p.radial_blur = 0.;
        },
        |ui, photo| {
            let tab_id = Id::new("pm-effects-glow-subtab");
            let mut active = ui
                .ctx()
                .data(|d| d.get_temp::<usize>(tab_id))
                .unwrap_or_else(|| {
                    if vignette_count > 0 {
                        0
                    } else if grain_count > 0 {
                        1
                    } else if atmosphere_count > 0 {
                        2
                    } else {
                        0
                    }
                })
                .min(2);
            ui.spacing_mut().item_spacing.y = 6.0;
            let labels = [
                if en { "Vignette" } else { "暗角" },
                if en { "Grain" } else { "颗粒" },
                if en { "Glow" } else { "光效" },
            ];
            if segmented_subtabs_with_dots(
                ui,
                tab_id,
                &labels,
                &[vignette_count, grain_count, atmosphere_count],
                &mut active,
            ) {
                ui.ctx().data_mut(|d| d.insert_temp(tab_id, active));
            }
            let p = &mut photo.params;
            match active {
                0 => {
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
                }
                1 => {
                    let mut gv = f32::from(p.grain_version.min(1));
                    if select(ui, "颗粒引擎", &mut gv, &["经典颗粒", "高斯胶片颗粒"]) {
                        p.grain_version = gv.round().clamp(0.0, 1.0) as u8;
                        changed = true;
                    }
                    if p.grain_version != 0 && p.grain_amount <= 0.1 {
                        ui.weak(crate::i18n::tr("拖动「颗粒效果」后生效"));
                    }
                    changed |= amount(ui, "颗粒效果", &mut p.grain_amount, 0.);
                    let mut size = p.grain_size * 25.;
                    if amount(ui, "大小", &mut size, 25.) {
                        p.grain_size = size / 25.;
                        changed = true;
                    }
                    changed |= amount(ui, "粗糙度", &mut p.grain_roughness, 50.);
                }
                _ => {
                    changed |= amount(ui, "胶片褪色", &mut p.fade, 0.);
                    changed |= amount(ui, "高光柔光", &mut p.soft_glow, 0.);
                    changed |= amount(ui, "光学色散", &mut p.color_dispersion, 0.);
                    changed |= amount(ui, "径向模糊", &mut p.radial_blur, 0.);
                }
            }
        },
    ) {
        let p = &mut photo.params;
        if p.grain_version != 0 {
            p.grain_version = 0;
            changed = true;
        }
        changed |= restore!(
            p,
            vignette_style: 0., vignette: 0., vignette_roundness: 0.,
            vignette_feather: 50., vignette_mid: 50., vignette_highlights: 0.,
            grain_amount: 0., grain_size: 1., grain_roughness: 50.,
            fade: 0., soft_glow: 0., color_dispersion: 0., radial_blur: 0.,
        );
    }

    // 10. 镜头虚化 (2.5D)
    let bokeh_count = lens_blur_modified_count(&photo.params);
    if section_with_bypass(
        ui,
        photo,
        "镜头虚化 (2.5D)",
        false,
        bokeh_count,
        |photo| {
            let p = &mut photo.params;
            p.lens_blur_amount = 0.;
            p.lens_blur_focus = 0.5;
            p.lens_blur_range = 0.2;
            p.lens_blur_catseye = 0.;
        },
        |ui, photo| {
            let p = &mut photo.params;
            let focus_picking =
                *picking && color_pick_target(&ctx) == ColorPickTarget::LensBlurFocus;
            let bounds = row(ui, 28.);
            let label = if focus_picking {
                "取消画面对焦"
            } else {
                "点击画面对焦"
            };
            if crate::widgets::button(
                ui,
                bounds,
                "crosshair",
                label,
                "点击照片中的主体或前景区域，自动拾取并对齐 2.5D 对焦深度（Esc 取消）",
                if focus_picking {
                    crate::widgets::Look::Active
                } else {
                    crate::widgets::Look::Box
                },
            )
            .clicked()
            {
                if focus_picking {
                    *picking = false;
                    set_color_pick_target(&ctx, ColorPickTarget::PointColor);
                } else {
                    set_color_pick_target(&ctx, ColorPickTarget::LensBlurFocus);
                    *picking = true;
                }
            }
            if focus_picking {
                ui.weak(crate::i18n::tr("点击画面中的清晰主体即可自动对焦，Esc 取消"));
            }
            changed |= amount(ui, "虚化强度", &mut p.lens_blur_amount, 0.);
            ui.add_enabled_ui(p.lens_blur_amount > 0.1, |ui| {
                changed |= slider(ui, "对焦深度", &mut p.lens_blur_focus, 0.0..=1.0, 0.5, 2);
                changed |= slider(ui, "景深范围", &mut p.lens_blur_range, 0.05..=0.5, 0.2, 2);
                changed |= amount(ui, "猫眼口径蚀", &mut p.lens_blur_catseye, 0.);
            });
        },
    ) {
        if color_pick_target(&ctx) == ColorPickTarget::LensBlurFocus {
            *picking = false;
            set_color_pick_target(&ctx, ColorPickTarget::PointColor);
        }
        let p = &mut photo.params;
        changed |= restore!(
            p,
            lens_blur_amount: 0.,
            lens_blur_focus: 0.5,
            lens_blur_range: 0.2,
            lens_blur_catseye: 0.
        );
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
