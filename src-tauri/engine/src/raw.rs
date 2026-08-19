//! Safe-ish wrapper over system LibRaw (bindgen C API).
//!
//! One instance per decode call — LibRaw instances are not thread-safe,
//! but independent instances decode concurrently without issue.
//!
//! Pipeline: open_file -> set params (fixed daylight WB, camera matrix,
//! 16-bit linear sRGB, AHD, no auto-bright) -> unpack -> dcraw_process -> make_mem_image.

use anyhow::{bail, Context, Result};
use std::ffi::CString;
use std::path::Path;

#[allow(non_camel_case_types, non_upper_case_globals, dead_code)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/libraw_bindings.rs"));
}

/// Try to extract the embedded JPEG preview from a RAW file (fast, no demosaic).
pub fn extract_thumb_jpeg(path: &Path) -> Option<Vec<u8>> {
    let c = CString::new(path.to_str()?).ok()?;
    unsafe {
        let h = ffi::libraw_init(0);
        if h.is_null() {
            return None;
        }
        let out = (|| -> Option<Vec<u8>> {
            if ffi::libraw_open_file(h, c.as_ptr()) != 0 {
                return None;
            }
            if ffi::libraw_unpack_thumb(h) != 0 {
                return None;
            }
            let mut err: std::ffi::c_int = 0;
            let img = ffi::libraw_dcraw_make_mem_thumb(h, &mut err);
            if img.is_null() || err != 0 {
                return None;
            }
            let im = &*img;
            let res = if im.type_ == 1 {
                // LIBRAW_IMAGE_JPEG
                Some(std::slice::from_raw_parts(im.data.as_ptr(), im.data_size as usize).to_vec())
            } else {
                None
            };
            ffi::libraw_dcraw_clear_mem(img);
            res
        })();
        ffi::libraw_close(h);
        out
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AsShotWb {
    pub kelvin: f32,
    pub tint: f32,
}

pub struct DevelopedRaw {
    pub width: u32,
    pub height: u32,
    /// Interleaved RGB, 16-bit linear sRGB at LibRaw's fixed daylight reference.
    pub rgb16: Vec<u16>,
    pub make: String,
    pub model: String,
    pub as_shot_wb: Option<AsShotWb>,
}

fn kelvin2xy(k_in: f32) -> [f32; 2] {
    let k = k_in.clamp(1667.0, 25000.0);
    let x = if k < 4000.0 {
        -0.2661239e9 / (k * k * k) - 0.2343589e6 / (k * k) + 0.8776956e3 / k + 0.179910
    } else if k <= 7000.0 {
        -4.6070e9 / (k * k * k) + 2.9678e6 / (k * k) + 0.09911e3 / k + 0.244063
    } else {
        -2.0064e9 / (k * k * k) + 1.9018e6 / (k * k) + 0.24748e3 / k + 0.237040
    };
    let y = if k < 4000.0 {
        -1.1063814 * x * x * x - 1.34811020 * x * x + 2.18555832 * x - 0.20219683
    } else {
        -3.0 * x * x + 2.87 * x - 0.275
    };
    [x, y]
}

fn solve_kelvin_tint(xy: [f32; 2]) -> Option<AsShotWb> {
    if !xy[0].is_finite()
        || !xy[1].is_finite()
        || !(0.2..=0.5).contains(&xy[0])
        || !(0.2..=0.5).contains(&xy[1])
    {
        return None;
    }
    const AXIS: [f32; 2] = [-0.02, 0.05];
    const AXIS_NORM: f32 = AXIS[0] * AXIS[0] + AXIS[1] * AXIS[1];
    let evaluate = |kelvin: f32| {
        let base = kelvin2xy(kelvin);
        let delta = [xy[0] - base[0], xy[1] - base[1]];
        let tint_fraction =
            ((delta[0] * AXIS[0] + delta[1] * AXIS[1]) / AXIS_NORM).clamp(-1.0, 1.0);
        let predicted = [
            base[0] + AXIS[0] * tint_fraction,
            base[1] + AXIS[1] * tint_fraction,
        ];
        let error = (xy[0] - predicted[0]).powi(2) + (xy[1] - predicted[1]).powi(2);
        (error, tint_fraction * 100.0)
    };

    let mut best = (f32::INFINITY, 6500.0, 0.0);
    for kelvin in (2000..=12000).step_by(25) {
        let (error, tint) = evaluate(kelvin as f32);
        if error < best.0 {
            best = (error, kelvin as f32, tint);
        }
    }
    let start = (best.1 as i32 - 25).max(2000);
    let end = (best.1 as i32 + 25).min(12000);
    for kelvin in start..=end {
        let (error, tint) = evaluate(kelvin as f32);
        if error < best.0 {
            best = (error, kelvin as f32, tint);
        }
    }
    Some(AsShotWb {
        kelvin: best.1,
        tint: best.2.clamp(-100.0, 100.0),
    })
}

fn xy_from_xyz(xyz: [f32; 3]) -> Option<[f32; 2]> {
    let sum = xyz[0] + xyz[1] + xyz[2];
    if !sum.is_finite() || sum <= 1e-6 || xyz.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some([xyz[0] / sum, xyz[1] / sum])
}

fn invert_3x3(matrix: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = matrix;
    let cofactor00 = e * i - f * h;
    let cofactor01 = c * h - b * i;
    let cofactor02 = b * f - c * e;
    let determinant = a * cofactor00 + d * cofactor01 + g * cofactor02;
    if !determinant.is_finite() || determinant.abs() <= 1e-8 {
        return None;
    }
    let inverse = 1.0 / determinant;
    let result = [
        [
            cofactor00 * inverse,
            cofactor01 * inverse,
            cofactor02 * inverse,
        ],
        [
            (f * g - d * i) * inverse,
            (a * i - c * g) * inverse,
            (c * d - a * f) * inverse,
        ],
        [
            (d * h - e * g) * inverse,
            (b * g - a * h) * inverse,
            (a * e - b * d) * inverse,
        ],
    ];
    result
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        .then_some(result)
}

fn camera_illuminant_xy(cam_mul: [f32; 4], cam_xyz: [[f32; 3]; 4]) -> Option<[f32; 2]> {
    let xyz_to_camera = [cam_xyz[0], cam_xyz[1], cam_xyz[2]];
    let camera_to_xyz = invert_3x3(xyz_to_camera)?;
    let camera_neutral = [1.0 / cam_mul[0], 1.0 / cam_mul[1], 1.0 / cam_mul[2]];
    let xyz_d65 = [
        camera_to_xyz[0][0] * camera_neutral[0]
            + camera_to_xyz[0][1] * camera_neutral[1]
            + camera_to_xyz[0][2] * camera_neutral[2],
        camera_to_xyz[1][0] * camera_neutral[0]
            + camera_to_xyz[1][1] * camera_neutral[1]
            + camera_to_xyz[1][2] * camera_neutral[2],
        camera_to_xyz[2][0] * camera_neutral[0]
            + camera_to_xyz[2][1] * camera_neutral[1]
            + camera_to_xyz[2][2] * camera_neutral[2],
    ];
    // The LibRaw camera matrix is D65-referenced. Convert the recovered white
    // to the D50 PCS used to identify a physical camera illuminant. Constants
    // are the standard Bradford D65-to-D50 adaptation matrix (matrix
    // reference convention; the render CAT itself is CAT16).
    let xyz_d50 = [
        1.0479298 * xyz_d65[0] + 0.0229468 * xyz_d65[1] - 0.0501922 * xyz_d65[2],
        0.0296278 * xyz_d65[0] + 0.9904345 * xyz_d65[1] - 0.0170738 * xyz_d65[2],
        -0.0092430 * xyz_d65[0] + 0.0150552 * xyz_d65[1] + 0.7518743 * xyz_d65[2],
    ];
    xy_from_xyz(xyz_d50)
}

fn estimate_as_shot_wb(
    cam_mul: [f32; 4],
    pre_mul: [f32; 4],
    rgb_cam: [[f32; 4]; 3],
    cam_xyz: [[f32; 3]; 4],
    as_shot_applied: bool,
) -> Option<AsShotWb> {
    if as_shot_applied
        || cam_mul[..3]
            .iter()
            .any(|value| !value.is_finite() || *value <= 1e-4)
    {
        return None;
    }

    if let Some(white_balance) = camera_illuminant_xy(cam_mul, cam_xyz).and_then(solve_kelvin_tint)
    {
        return Some(white_balance);
    }

    // Legacy fallback for files that expose a valid camera-to-RGB transform
    // but no invertible XYZ-to-camera matrix.
    let primary = if pre_mul[..3]
        .iter()
        .all(|value| value.is_finite() && *value > 1e-4)
    {
        let ratio = [
            pre_mul[0] / cam_mul[0],
            pre_mul[1] / cam_mul[1],
            pre_mul[2] / cam_mul[2],
        ];
        let multiplier = [
            rgb_cam[0][0] * ratio[0] + rgb_cam[0][1] * ratio[1] + rgb_cam[0][2] * ratio[2],
            rgb_cam[1][0] * ratio[0] + rgb_cam[1][1] * ratio[1] + rgb_cam[1][2] * ratio[2],
            rgb_cam[2][0] * ratio[0] + rgb_cam[2][1] * ratio[1] + rgb_cam[2][2] * ratio[2],
        ];
        if multiplier
            .iter()
            .all(|value| value.is_finite() && *value > 1e-4)
        {
            let white_rgb = [
                1.0 / multiplier[0],
                1.0 / multiplier[1],
                1.0 / multiplier[2],
            ];
            let xyz = [
                0.4124564 * white_rgb[0] + 0.3575761 * white_rgb[1] + 0.1804375 * white_rgb[2],
                0.2126729 * white_rgb[0] + 0.7151522 * white_rgb[1] + 0.0721750 * white_rgb[2],
                0.0193339 * white_rgb[0] + 0.1191920 * white_rgb[1] + 0.9503041 * white_rgb[2],
            ];
            xy_from_xyz(xyz).and_then(solve_kelvin_tint)
        } else {
            None
        }
    } else {
        None
    };
    if primary.is_some() {
        return primary;
    }

    let camera_neutral = [1.0 / cam_mul[0], 1.0 / cam_mul[1], 1.0 / cam_mul[2]];
    let xyz = [
        cam_xyz[0][0] * camera_neutral[0]
            + cam_xyz[1][0] * camera_neutral[1]
            + cam_xyz[2][0] * camera_neutral[2],
        cam_xyz[0][1] * camera_neutral[0]
            + cam_xyz[1][1] * camera_neutral[1]
            + cam_xyz[2][1] * camera_neutral[2],
        cam_xyz[0][2] * camera_neutral[0]
            + cam_xyz[1][2] * camera_neutral[1]
            + cam_xyz[2][2] * camera_neutral[2],
    ];
    xy_from_xyz(xyz).and_then(solve_kelvin_tint)
}

fn err_str(ret: std::ffi::c_int) -> String {
    unsafe { std::ffi::CStr::from_ptr(ffi::libraw_strerror(ret)) }
        .to_string_lossy()
        .into_owned()
}

fn c_str(bytes: &[std::ffi::c_char]) -> String {
    let v: Vec<u8> = bytes
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&v).trim().to_string()
}

pub fn develop(path: &Path) -> Result<DevelopedRaw> {
    let cpath = CString::new(path.as_os_str().to_string_lossy().as_bytes())?;
    unsafe {
        let data = ffi::libraw_init(0);
        if data.is_null() {
            bail!("libraw_init failed");
        }
        let result = (|| {
            let params = &mut (*data).params;
            params.use_camera_wb = 0; // fixed daylight reference; Kelvin is applied in the shader
            params.use_camera_matrix = 3;
            params.output_bps = 16;
            params.output_color = 1; // sRGB primaries
            params.user_qual = 3; // AHD demosaic
            params.no_auto_bright = 1;
            params.gamm[0] = 1.0;
            params.gamm[1] = 1.0;

            let ret = ffi::libraw_open_file(data, cpath.as_ptr());
            if ret != 0 {
                bail!("libraw_open_file: {}", err_str(ret));
            }
            let color = &(*data).color;
            let as_shot_wb = estimate_as_shot_wb(
                color.cam_mul,
                color.pre_mul,
                color.rgb_cam,
                color.cam_xyz,
                color.as_shot_wb_applied != 0,
            );

            let ret = ffi::libraw_unpack(data);
            if ret != 0 {
                bail!("libraw_unpack: {}", err_str(ret));
            }
            let ret = ffi::libraw_dcraw_process(data);
            if ret != 0 {
                bail!("libraw_dcraw_process: {}", err_str(ret));
            }

            let mut err: std::ffi::c_int = 0;
            let img = ffi::libraw_dcraw_make_mem_image(data, &mut err);
            if img.is_null() || err != 0 {
                bail!("libraw_dcraw_make_mem_image failed (err={err})");
            }
            let img = &*img;
            if img.bits != 16 || img.colors != 3 {
                bail!(
                    "unexpected mem_image format: bits={} colors={}",
                    img.bits,
                    img.colors
                );
            }
            let n = img.data_size as usize / 2;
            let rgb16 = std::slice::from_raw_parts(img.data.as_ptr() as *const u16, n).to_vec();
            let make = c_str(&(*data).idata.make);
            let model = c_str(&(*data).idata.model);
            Ok(DevelopedRaw {
                width: img.width as u32,
                height: img.height as u32,
                rgb16,
                make,
                model,
                as_shot_wb,
            })
        })();
        ffi::libraw_close(data);
        result
    }
    .with_context(|| format!("LibRaw develop failed: {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_rgb_cam() -> [[f32; 4]; 3] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    }

    #[test]
    fn kelvin_tint_solver_matches_shader_model() {
        let base = kelvin2xy(3400.0);
        let wb = solve_kelvin_tint([base[0] - 0.02 * 0.20, base[1] + 0.05 * 0.20])
            .expect("valid white point");
        assert!((wb.kelvin - 3400.0).abs() <= 30.0, "{wb:?}");
        assert!((wb.tint - 20.0).abs() <= 3.0, "{wb:?}");
    }

    #[test]
    fn daylight_camera_multipliers_resolve_to_d65() {
        let wb = estimate_as_shot_wb([1.0; 4], [1.0; 4], identity_rgb_cam(), [[0.0; 3]; 4], false)
            .expect("daylight WB");
        assert!((wb.kelvin - 6500.0).abs() <= 80.0, "{wb:?}");
        assert!(wb.tint.abs() <= 3.0, "{wb:?}");
    }

    #[test]
    fn sony_a7cm2_camera_illuminant_matches_reference_matrix_solution() {
        let cam_xyz = [
            [0.7460, -0.2365, -0.0588],
            [-0.5687, 1.3442, 0.2474],
            [-0.0624, 0.1156, 0.6584],
            [0.0; 3],
        ];
        let xy = camera_illuminant_xy([2.5429688, 1.0, 1.5224609, 1.0], cam_xyz)
            .expect("valid Sony camera illuminant");
        assert!((xy[0] - 0.35795).abs() < 0.0001, "{xy:?}");
        assert!((xy[1] - 0.37250).abs() < 0.0001, "{xy:?}");
        let wb = solve_kelvin_tint(xy).expect("bounded Kelvin/tint");
        assert!((wb.kelvin - 4576.0).abs() <= 30.0, "{wb:?}");
        assert!((wb.tint - 7.1).abs() <= 3.0, "{wb:?}");
    }

    #[test]
    fn invalid_or_already_applied_camera_wb_is_rejected() {
        assert!(
            estimate_as_shot_wb([0.0; 4], [1.0; 4], identity_rgb_cam(), [[0.0; 3]; 4], false,)
                .is_none()
        );
        assert!(
            estimate_as_shot_wb([1.0; 4], [1.0; 4], identity_rgb_cam(), [[0.0; 3]; 4], true,)
                .is_none()
        );
    }
}
