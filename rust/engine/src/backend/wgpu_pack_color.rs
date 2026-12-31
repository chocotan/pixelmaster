use super::GpuSourceInfo;
use crate::{AdjustParams, SourceEncoding};
use pm_gpu_engine::uniforms::color::{ColorParams, PointColor};

pub(super) fn pack(
    p: &AdjustParams,
    source: GpuSourceInfo,
    width: u32,
    height: u32,
) -> ColorParams {
    let mut result = ColorParams {
        controls: [p.saturation, p.vibrance, p.fade, p.soft_glow],
        finish: [
            p.grain_amount,
            p.grain_size,
            p.grain_roughness / 100.0,
            u8::from(source.encoding == SourceEncoding::LinearSrgb) as f32,
        ],
        vignette: [
            p.vignette,
            p.vignette_mid,
            p.vignette_feather / 100.0,
            p.vignette_roundness / 100.0,
        ],
        vignette_extra: [
            p.vignette_highlights / 100.0,
            p.vignette_style,
            if p.global_lut_id > 0.5 && p.global_lut_strength > 1e-4 {
                (p.global_lut_strength / 100.0).clamp(0.0, 1.0)
            } else {
                0.0
            },
            if p.color_match_strength > 1e-4 {
                (p.color_match_strength / 100.0).clamp(0.0, 1.0)
            } else {
                0.0
            },
        ],
        grade_control: [
            0.0,
            p.grading_blending.clamp(0.0, 100.0) / 100.0,
            p.grading_balance.clamp(-100.0, 100.0) / 100.0,
            u8::from(p.bw_enabled > 0.5) as f32,
        ],
        calibration_sat: [
            if p.calibration_version >= 1 { 0.0 } else { p.calib_rs },
            if p.calibration_version >= 1 { 0.0 } else { p.calib_gs },
            if p.calibration_version >= 1 { 0.0 } else { p.calib_bs },
            if p.color_match_strength > 1e-4 {
                (p.color_match_skin_protect / 100.0).clamp(0.0, 1.0)
            } else {
                0.0
            },
        ],
        config: [u32::from(p.apply_curve > 0.5), 0, 0, 0],
        canvas: [width as f32, height as f32, 0.0, 0.0],
        parametric: p.parametric_regions,
        parametric_splits: [
            p.parametric_splits[0] / 100.0,
            p.parametric_splits[1] / 100.0,
            p.parametric_splits[2] / 100.0,
            0.0,
        ],
        guide_options: [
            0.0,
            0.0,
            if p.creative_look_id > 0.5 && p.creative_look_strength > 1e-4 {
                (p.creative_look_strength / 100.0).clamp(0.0, 1.0)
            } else {
                0.0
            },
            0.0,
        ],
        ..Default::default()
    };
    for (row, wheel) in p.color_grading.into_iter().enumerate() {
        let values = crate::render_params::grading_wheel(wheel);
        result.grading[row][..3].copy_from_slice(&values);
        if values.iter().any(|v| *v != 0.0) {
            result.grade_control[0] = 1.0;
        }
    }
    result.grading[0][3] = u8::from(p.grain_version >= 1) as f32;
    for (i, value) in p.bw_mix.into_iter().enumerate() {
        result.bw_mix[i / 4][i % 4] = value.clamp(-100.0, 100.0) / 100.0;
    }
    for (row, values) in p.hsl.into_iter().enumerate() {
        result.hsl[row][..3].copy_from_slice(&values);
    }
    for (i, point) in p
        .point_colors
        .into_iter()
        .take(p.point_count as usize)
        .filter(|p| !p.is_neutral())
        .enumerate()
    {
        let words = point.words();
        result.points[i] = PointColor {
            sample: [words[0], words[1], words[2], words[6]],
            adjustment: [words[3], words[4], words[5], 0.0],
            widths: [words[7], words[8], words[9], 0.0],
        };
        result.config[1] += 1;
    }
    result
}
