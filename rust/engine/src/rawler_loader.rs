//! Rawler 0.8.0 dual-decoder backend with Samsung DRI restart-interval & unwind guards (#2A/#2B).
//!
//! - `.dng` files route through Rawler first (supporting Apple ProRAW JPEG-XL DNG,
//!   LinearRaw, compressed DNGs, and `OpcodeList2` + post-HCG `GainMap`), falling back
//!   to LibRaw if Rawler cannot decode or if `ljpeg_has_restart_interval` triggers
//!   (Samsung Galaxy S24 DNGs restart LJPEG predictors every 16 rows).
//! - Proprietary camera RAWs use LibRaw first and fall back to Rawler when LibRaw fails.

use crate::dng_stage2::Stage2Corrections;
use crate::optical::{DngEmbeddedCorrection, RawOpticalMeta, SensorCropTransform};
use crate::raw::{CfaPattern, DevelopedRaw, RawMosaic};
use crate::sensor_defects::{find_all_defects, repair_mosaic_defects};
use anyhow::{anyhow, bail, ensure, Context, Result};
use rawler::decoders::{Orientation, RawDecodeParams, WellKnownIFD};
use rawler::formats::tiff::{Entry, Value, IFD};
use rawler::imgop::xyz::Illuminant;
use rawler::rawimage::{RawImage, RawImageData, RawPhotometricInterpretation};
use rawler::rawsource::RawSource;
use rawler::tags::{DngTag, TiffCommonTag};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

const MAX_RAW_EDGE: usize = 32768;
const MAX_RAW_PIXELS: u64 = 300_000_000;
const TIFF_COMPRESSION_LOSSLESS_JPEG: u16 = 7;

const XTRANS_DEFAULT: [[u8; 6]; 6] = [
    [1, 2, 1, 1, 0, 1],
    [0, 1, 0, 2, 1, 2],
    [1, 2, 1, 1, 0, 1],
    [1, 0, 1, 1, 2, 1],
    [2, 1, 2, 0, 1, 0],
    [1, 0, 1, 1, 2, 1],
];

/// Return `true` if a path has a `.dng` extension (case-insensitive).
pub fn is_dng_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dng"))
}

/// Detect non-zero JPEG DRI (`0xFF 0xDD`) restart intervals inside a lossless-JPEG strip/tile.
/// Rawler 0.8 does not reset predictors on RSTn markers, so those DNGs fall back to LibRaw.
pub fn ljpeg_has_restart_interval(stream: &[u8]) -> bool {
    if !stream.starts_with(&[0xFF, 0xD8]) {
        return false;
    }
    let mut pos = 2;
    while let Some(&[0xFF, marker, high, low]) = stream.get(pos..pos + 4) {
        match marker {
            0xDD => return stream.get(pos + 4..pos + 6).is_some_and(|ri| ri != [0, 0]),
            0xDA | 0xD9 => return false,
            _ => pos += 2 + usize::from(u16::from_be_bytes([high, low])),
        }
    }
    false
}

fn guarded<T>(op: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(op))
        .map_err(|_| anyhow!("Rawler encountered malformed or unsupported RAW data"))?
}

fn ifd_u32(ifd: &IFD, tag: u16) -> Option<u32> {
    ifd.entries.get(&tag).map(|e| e.force_u32(0))
}

fn ifd_f32s(ifd: &IFD, tag: u16) -> Option<Vec<f32>> {
    let e = ifd.entries.get(&tag)?;
    let n = e.value.count();
    let vals: Vec<f32> = (0..n).map(|i| e.force_f32(i)).collect();
    vals.iter().all(|v| v.is_finite()).then_some(vals)
}

fn check_dng_dri_safety(raw_ifd: &IFD, buf: &[u8]) -> Result<()> {
    let compression = ifd_u32(raw_ifd, TiffCommonTag::Compression as u16).unwrap_or(0) as u16;
    if compression != TIFF_COMPRESSION_LOSSLESS_JPEG {
        return Ok(());
    }
    let (off_tag, cnt_tag) = if raw_ifd
        .entries
        .contains_key(&(TiffCommonTag::TileOffsets as u16))
    {
        (TiffCommonTag::TileOffsets as u16, TiffCommonTag::TileByteCounts as u16)
    } else {
        (TiffCommonTag::StripOffsets as u16, TiffCommonTag::StripByteCounts as u16)
    };
    let Some(offs) = raw_ifd.entries.get(&off_tag) else {
        return Ok(());
    };
    let Some(cnts) = raw_ifd.entries.get(&cnt_tag) else {
        return Ok(());
    };
    let n = offs.value.count().min(cnts.value.count());
    for i in 0..n {
        let off = offs.force_usize(i);
        let len = cnts.force_usize(i);
        if let Some(slice) = buf.get(off..off.saturating_add(len)) {
            if ljpeg_has_restart_interval(slice) {
                bail!("DNG LJPEG strip uses non-zero DRI restart markers; falling back to LibRaw");
            }
        }
    }
    Ok(())
}

/// Compensate Rawler 0.8's ActiveArea phase shift on CFA patterns & black level grids.
fn start_patterns_at_sensor_corner(image: &mut RawImage, top: usize, left: usize) {
    let back = |offset: usize, period: usize| (period - offset % period) % period;
    if let RawPhotometricInterpretation::Cfa(config) = &mut image.photometric {
        let cfa = &config.cfa;
        if cfa.width > 0 && cfa.height > 0 {
            config.cfa = cfa.shift(back(2 * left, cfa.width), back(2 * top, cfa.height));
        }
    }
    let black = &image.blacklevel;
    if black.width > 0 && black.height > 0 {
        image.blacklevel = black.shift(back(left, black.width), back(top, black.height));
    }
}

fn orientation_to_libraw_flip(o: Orientation) -> i32 {
    let (transpose, flip_h, flip_v) = o.to_flips();
    i32::from(flip_h) | (i32::from(flip_v) << 1) | (i32::from(transpose) << 2)
}

fn invert_3x3(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = m;
    let c00 = e * i - f * h;
    let c01 = c * h - b * i;
    let c02 = b * f - c * e;
    let det = a * c00 + d * c01 + g * c02;
    if !det.is_finite() || det.abs() <= 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let r = [
        [c00 * inv, c01 * inv, c02 * inv],
        [(f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv],
        [(d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv],
    ];
    r.iter().flatten().all(|v| v.is_finite()).then_some(r)
}

fn mul_3x3(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c])
    })
}

/// XYZ (D65) -> linear sRGB matrix (IEC 61966-2-1).
const XYZ_D65_TO_SRGB: [[f32; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

fn rgb_cam_from_rawler_image(image: &RawImage) -> ([[f32; 3]; 3], [[f32; 3]; 4]) {
    let preferred = image
        .color_matrix
        .get(&Illuminant::D65)
        .or_else(|| image.color_matrix.get(&Illuminant::D50))
        .or_else(|| image.color_matrix.values().next());
    let Some(cm) = preferred.filter(|m| m.len() >= 9 && m.iter().all(|v| v.is_finite())) else {
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        return (eye, [eye[0], eye[1], eye[2], [0.0; 3]]);
    };
    let xyz_to_cam = [
        [cm[0], cm[1], cm[2]],
        [cm[3], cm[4], cm[5]],
        [cm[6], cm[7], cm[8]],
    ];
    let cam_xyz = [xyz_to_cam[0], xyz_to_cam[1], xyz_to_cam[2], [0.0; 3]];
    if let Some(cam_to_xyz) = invert_3x3(xyz_to_cam) {
        let mut srgb = mul_3x3(XYZ_D65_TO_SRGB, cam_to_xyz);
        for row in &mut srgb {
            let sum: f32 = row.iter().sum();
            if sum.is_finite() && sum.abs() > 1e-4 {
                for v in row.iter_mut() {
                    *v /= sum;
                }
            }
        }
        (srgb, cam_xyz)
    } else {
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        (eye, cam_xyz)
    }
}

fn dng_active_and_crop(
    raw_ifd: &IFD,
    root_ifd: &IFD,
    sensor_w: usize,
    sensor_h: usize,
) -> ([usize; 4], [usize; 4]) {
    let active = ifd_f32s(raw_ifd, DngTag::ActiveArea as u16)
        .filter(|v| v.len() == 4)
        .map(|v| [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize])
        .filter(|&[t, l, b, r]| t < b && l < r && r <= sensor_w && b <= sensor_h)
        .unwrap_or([0, 0, sensor_h, sensor_w]);
    let [top, left, bottom, right] = active;
    let origin = ifd_f32s(raw_ifd, DngTag::DefaultCropOrigin as u16)
        .or_else(|| ifd_f32s(root_ifd, DngTag::DefaultCropOrigin as u16))
        .filter(|v| v.len() == 2)
        .map(|v| [v[0].max(0.0) as usize, v[1].max(0.0) as usize])
        .unwrap_or([0, 0]);
    let size = ifd_f32s(raw_ifd, DngTag::DefaultCropSize as u16)
        .or_else(|| ifd_f32s(root_ifd, DngTag::DefaultCropSize as u16))
        .filter(|v| v.len() == 2)
        .map(|v| [v[0].max(1.0) as usize, v[1].max(1.0) as usize])
        .unwrap_or([right - left, bottom - top]);
    let cx = (left + origin[0]).min(right.saturating_sub(1));
    let cy = (top + origin[1]).min(bottom.saturating_sub(1));
    let cw = size[0].min(right.saturating_sub(cx)).max(1);
    let ch = size[1].min(bottom.saturating_sub(cy)).max(1);
    (active, [cx, cy, cw, ch])
}

fn opcode_list_bytes<'a>(ifd: &'a IFD, tag: DngTag) -> &'a [u8] {
    match ifd.entries.get(&(tag as u16)).map(|e: &Entry| &e.value) {
        Some(Value::Undefined(bytes) | Value::Byte(bytes)) => bytes,
        _ => &[],
    }
}

/// Acquire single-plane sensor mosaic (`Bayer` or `XTrans`) through Rawler 0.8.0.
pub fn acquire_mosaic_via_rawler(path: &Path) -> Result<RawMosaic> {
    guarded(|| {
        let source = RawSource::new(path).context("open Rawler source")?;
        let decoder = rawler::get_decoder(&source).context("identify Rawler input")?;
        let is_dng = decoder.format_hint() == rawler::decoders::FormatHint::DNG;
        let params = RawDecodeParams::default();

        let (active_area, crop, opcode2_bytes, orientation_override, dng_baseline_ev, dng_op3) =
            if is_dng {
                let raw_ifd = decoder
                    .ifd(WellKnownIFD::Raw)?
                    .context("DNG missing RAW IFD")?;
                let root_ifd = decoder
                    .ifd(WellKnownIFD::Root)?
                    .context("DNG missing Root IFD")?;
                check_dng_dri_safety(&raw_ifd, source.buf())?;
                let sw = ifd_u32(&raw_ifd, TiffCommonTag::ImageWidth as u16)
                    .context("DNG missing ImageWidth")? as usize;
                let sh = ifd_u32(&raw_ifd, TiffCommonTag::ImageLength as u16)
                    .context("DNG missing ImageLength")? as usize;
                ensure!(
                    sw > 0 && sh > 0 && sw <= MAX_RAW_EDGE && sh <= MAX_RAW_EDGE
                        && (sw as u64) * (sh as u64) <= MAX_RAW_PIXELS,
                    "DNG sensor dimensions {sw}x{sh} out of range"
                );
                let (active, crop) = dng_active_and_crop(&raw_ifd, &root_ifd, sw, sh);
                let orient = ifd_u32(&root_ifd, TiffCommonTag::Orientation as u16)
                    .filter(|&o| (1..=8).contains(&o))
                    .map(|o| Orientation::from_u16(o as u16));
                let op2 = opcode_list_bytes(&raw_ifd, DngTag::OpcodeList2).to_vec();
                let op3 = opcode_list_bytes(&raw_ifd, DngTag::OpcodeList3).to_vec();
                let baseline_ev = ifd_f32s(&raw_ifd, DngTag::BaselineExposure as u16)
                    .or_else(|| ifd_f32s(&root_ifd, DngTag::BaselineExposure as u16))
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0);
                (active, crop, op2, orient, baseline_ev, op3)
            } else {
                let hdr = decoder.raw_image(&source, &params, true)?;
                let (sw, sh) = (hdr.width, hdr.height);
                let c = hdr.crop_area.or(hdr.active_area).map_or([0, 0, sw, sh], |a| {
                    [a.x(), a.y(), a.width(), a.height()]
                });
                ([0, 0, sh, sw], c, Vec::new(), None, 0.0, Vec::new())
            };

        let md = decoder.raw_metadata(&source, &params).ok();
        let mut image = decoder
            .raw_image(&source, &params, false)
            .context("decode RAW with Rawler")?;
        if is_dng {
            start_patterns_at_sensor_corner(&mut image, active_area[0], active_area[1]);
        }

        let (pattern, period) = match &image.photometric {
            RawPhotometricInterpretation::Cfa(cfg) if image.cpp == 1 => {
                let cfa = &cfg.cfa;
                match (cfa.width, cfa.height) {
                    (2, 2) => {
                        let pat = [
                            [cfa.color_at(0, 0) as u8, cfa.color_at(0, 1) as u8],
                            [cfa.color_at(1, 0) as u8, cfa.color_at(1, 1) as u8],
                        ];
                        (CfaPattern::Bayer(pat), 2usize)
                    }
                    (6, 6) => {
                        let mut pat = [[0u8; 6]; 6];
                        for y in 0..6 {
                            for x in 0..6 {
                                pat[y][x] = cfa.color_at(y, x) as u8;
                            }
                        }
                        (CfaPattern::XTrans(pat), 6usize)
                    }
                    other => bail!("unsupported Rawler CFA dimensions {other:?}"),
                }
            }
            _ => bail!("Rawler mosaic path requires single-plane CFA image"),
        };

        let RawImageData::Integer(src_samples) = &image.data else {
            bail!("Rawler mosaic path requires integer sensor samples");
        };
        let [cx, cy, cw, ch] = crop;
        ensure!(
            cx + cw <= image.width && cy + ch <= image.height,
            "Rawler crop {crop:?} exceeds decoded buffer {}x{}",
            image.width,
            image.height
        );

        // Copy cropped window while preserving exact CFA phase starting at (0, 0) of output!
        let mut samples = Vec::with_capacity(cw * ch);
        for y in 0..ch {
            let row_off = (cy + y) * image.width + cx;
            samples.extend_from_slice(&src_samples[row_off..row_off + cw]);
        }
        let shifted_pattern = match pattern {
            CfaPattern::Bayer(p) => CfaPattern::Bayer([
                [p[cy % 2][cx % 2], p[cy % 2][(cx + 1) % 2]],
                [p[(cy + 1) % 2][cx % 2], p[(cy + 1) % 2][(cx + 1) % 2]],
            ]),
            CfaPattern::XTrans(p) => CfaPattern::XTrans(std::array::from_fn(|y| {
                std::array::from_fn(|x| p[(cy + y) % 6][(cx + x) % 6])
            })),
        };

        let black_vec = image.blacklevel.as_vec();
        let black_val = if black_vec.is_empty() {
            0.0
        } else {
            black_vec.iter().sum::<f32>() / black_vec.len() as f32
        };
        let black_levels = [black_val; 4];
        let white_vec = image.whitelevel.as_vec();
        let white_val = white_vec.first().copied().unwrap_or(65535.0).max(black_val + 1.0);
        let white_levels = [white_val; 4];

        let cfa_at = |x: usize, y: usize| -> u8 {
            match shifted_pattern {
                CfaPattern::Bayer(p) => {
                    let c = p[y % 2][x % 2];
                    if c == 1 && (y % 2) == 1 { 3 } else { c }
                }
                CfaPattern::XTrans(p) => p[y % 6][x % 6],
            }
        };

        let defects = find_all_defects(&samples, cw, ch, period, &cfa_at, black_levels, white_levels);
        if !defects.is_empty() {
            repair_mosaic_defects(&mut samples, cw, ch, &cfa_at, &defects, black_levels, white_levels);
        }

        let stage2 = if !opcode2_bytes.is_empty() {
            let st2 = Stage2Corrections::parse(
                &opcode2_bytes,
                active_area[3] - active_area[1],
                active_area[2] - active_area[0],
                1,
            );
            st2.apply_to_mosaic(&mut samples, cw, ch, &cfa_at, black_levels, white_levels);
            Some(st2)
        } else {
            None
        };

        let (rgb_cam, cam_xyz) = rgb_cam_from_rawler_image(&image);
        let cam_wb = [
            image.wb_coeffs[0].max(0.0),
            image.wb_coeffs[1].max(0.0),
            image.wb_coeffs[2].max(0.0),
            if image.wb_coeffs[3] > 0.0 {
                image.wb_coeffs[3]
            } else {
                image.wb_coeffs[1].max(0.0)
            },
        ];
        let mut daylight_wb = [1.0f32; 4];
        for c in 0..3 {
            let denom = cam_xyz[c][0] * 0.9504559 + cam_xyz[c][1] + cam_xyz[c][2] * 1.0890578;
            if denom.is_finite() && denom > 1e-4 {
                daylight_wb[c] = 1.0 / denom;
            }
        }
        daylight_wb[3] = daylight_wb[1];
        let min_d = daylight_wb[..3].iter().copied().fold(f32::INFINITY, f32::min);
        if min_d > 0.0 && min_d.is_finite() {
            for v in &mut daylight_wb {
                *v /= min_d;
            }
        }

        let as_shot_wb = crate::raw::estimate_as_shot_wb_from_cam_xyz(cam_wb, daylight_wb, cam_xyz);
        let orientation = orientation_override
            .or_else(|| md.as_ref().and_then(|m| m.exif.orientation).map(Orientation::from_u16))
            .unwrap_or(image.orientation);

        let dng_embedded: Option<DngEmbeddedCorrection> = if !dng_op3.is_empty() {
            crate::optical::parse_dng_opcodes(&[dng_op3.as_slice()])
        } else {
            None
        };
        let optical = RawOpticalMeta {
            is_raw: true,
            camera_make: image.make.clone(),
            camera_model: image.model.clone(),
            lens_make: md.as_ref().and_then(|m| m.exif.lens_make.clone()).unwrap_or_default(),
            lens_model: md.as_ref().and_then(|m| m.exif.lens_model.clone()).unwrap_or_default(),
            lens_id: 0,
            focal_mm: md.as_ref().and_then(|m| m.exif.focal_length.map(|r| r.as_f32())).unwrap_or(0.0),
            focal_35mm: 0.0,
            aperture: md.as_ref().and_then(|m| m.exif.fnumber.map(|r| r.as_f32())).unwrap_or(0.0),
            focus_distance_m: md.as_ref().and_then(|m| m.exif.subject_distance.map(|r| r.as_f32())).unwrap_or(0.0),
            iso: md
                .as_ref()
                .and_then(|m| m.exif.iso_speed.or(m.exif.iso_speed_ratings.map(u32::from)))
                .unwrap_or(0) as f32,
            min_focal_mm: 0.0,
            max_focal_mm: 0.0,
            max_aperture: 0.0,
            cam_xyz,
            withheld_exposure_ev: dng_baseline_ev.max(0.0),
            sensor_crop: SensorCropTransform::identity(cw as u32, ch as u32),
            // Pinned sources need not have an .arw extension. Read the
            // unencrypted SubIFD tables from the same raw bytes we decoded.
            sony_embedded: if decoder.format_hint() == rawler::decoders::FormatHint::ARW {
                crate::optical::parse_sony_embedded_from_reader(std::io::Cursor::new(source.buf()))
            } else {
                None
            },
            dng_embedded,
        };

        Ok(RawMosaic {
            samples,
            width: cw as u32,
            height: ch as u32,
            pattern: shifted_pattern,
            black_levels,
            white_levels,
            daylight_wb,
            camera_wb: cam_wb,
            rgb_cam,
            cam_xyz,
            orientation: orientation_to_libraw_flip(orientation),
            make: image.make,
            model: image.model,
            as_shot_wb,
            optical: Some(optical),
            stage2,
        })
    })
}

/// Develop any DNG (Bayer CFA, X-Trans CFA, or 3-ch LinearRaw / JPEG-XL Apple ProRAW)
/// or proprietary fallback RAW via Rawler 0.8.0 into `DevelopedRaw`.
pub fn develop_via_rawler(path: &Path) -> Result<DevelopedRaw> {
    if let Ok(mosaic) = acquire_mosaic_via_rawler(path) {
        return Ok(develop_mosaic_cpu(&mosaic));
    }
    // 3-channel LinearRaw (e.g. Apple ProRAW JPEG-XL DNG)
    guarded(|| {
        let source = RawSource::new(path).context("open Rawler source")?;
        let decoder = rawler::get_decoder(&source).context("identify Rawler input")?;
        let is_dng = decoder.format_hint() == rawler::decoders::FormatHint::DNG;
        let params = RawDecodeParams::default();
        let (active_area, crop, opcode2_bytes, orientation_override, dng_baseline_ev) = if is_dng {
            let raw_ifd = decoder.ifd(WellKnownIFD::Raw)?.context("DNG missing RAW IFD")?;
            let root_ifd = decoder.ifd(WellKnownIFD::Root)?.context("DNG missing Root IFD")?;
            check_dng_dri_safety(&raw_ifd, source.buf())?;
            let sw = ifd_u32(&raw_ifd, TiffCommonTag::ImageWidth as u16).context("missing width")? as usize;
            let sh = ifd_u32(&raw_ifd, TiffCommonTag::ImageLength as u16).context("missing height")? as usize;
            let (active, crop) = dng_active_and_crop(&raw_ifd, &root_ifd, sw, sh);
            let orient = ifd_u32(&root_ifd, TiffCommonTag::Orientation as u16)
                .filter(|&o| (1..=8).contains(&o))
                .map(|o| Orientation::from_u16(o as u16));
            let op2 = opcode_list_bytes(&raw_ifd, DngTag::OpcodeList2).to_vec();
            let baseline_ev = ifd_f32s(&raw_ifd, DngTag::BaselineExposure as u16)
                .or_else(|| ifd_f32s(&root_ifd, DngTag::BaselineExposure as u16))
                .and_then(|v| v.first().copied())
                .unwrap_or(0.0);
            (active, crop, op2, orient, baseline_ev)
        } else {
            let hdr = decoder.raw_image(&source, &params, true)?;
            ([0, 0, hdr.height, hdr.width], [0, 0, hdr.width, hdr.height], Vec::new(), None, 0.0)
        };
        let md = decoder.raw_metadata(&source, &params).ok();
        let image = decoder.raw_image(&source, &params, false)?;
        ensure!(
            matches!(image.photometric, RawPhotometricInterpretation::LinearRaw) && image.cpp == 3,
            "Rawler LinearRaw path requires 3-channel LinearRaw"
        );
        let [cx, cy, cw, ch] = crop;
        let black = image.blacklevel.as_vec();
        let b = [
            black.first().copied().unwrap_or(0.0),
            black.get(1).copied().unwrap_or(0.0),
            black.get(2).copied().unwrap_or(0.0),
        ];
        let white = image.whitelevel.as_vec();
        let w = [
            white.first().copied().unwrap_or(65535.0).max(b[0] + 1.0),
            white.get(1).copied().unwrap_or(65535.0).max(b[1] + 1.0),
            white.get(2).copied().unwrap_or(65535.0).max(b[2] + 1.0),
        ];
        let mut linear = Vec::with_capacity(cw * ch * 3);
        for y in 0..ch {
            for x in 0..cw {
                let idx = ((cy + y) * image.width + (cx + x)) * 3;
                for c in 0..3 {
                    let s = match &image.data {
                        RawImageData::Integer(v) => v[idx + c] as f32,
                        RawImageData::Float(v) => v[idx + c],
                    };
                    linear.push(((s - b[c]) / (w[c] - b[c])).max(0.0));
                }
            }
        }
        if !opcode2_bytes.is_empty() {
            let st2 = Stage2Corrections::parse(
                &opcode2_bytes,
                active_area[3] - active_area[1],
                active_area[2] - active_area[0],
                3,
            );
            st2.apply_deferred_gains_to_rgb(&mut linear, cw, ch);
        }
        let (rgb_cam, cam_xyz) = rgb_cam_from_rawler_image(&image);
        let orient = orientation_override
            .or_else(|| md.as_ref().and_then(|m| m.exif.orientation).map(Orientation::from_u16))
            .unwrap_or(image.orientation);
        let flip = orientation_to_libraw_flip(orient);
        let (ow, oh, oriented) = apply_orientation_and_matrix(cw, ch, &linear, rgb_cam, flip);
        let cam_wb = [
            image.wb_coeffs[0].max(0.0),
            image.wb_coeffs[1].max(0.0),
            image.wb_coeffs[2].max(0.0),
            image.wb_coeffs[1].max(0.0),
        ];
        let as_shot_wb = crate::raw::estimate_as_shot_wb_from_cam_xyz(cam_wb, [1.0; 4], cam_xyz);
        let optical = RawOpticalMeta {
            is_raw: true,
            camera_make: image.make.clone(),
            camera_model: image.model.clone(),
            lens_make: String::new(),
            lens_model: md.as_ref().and_then(|m| m.exif.lens_model.clone()).unwrap_or_default(),
            lens_id: 0,
            focal_mm: md.as_ref().and_then(|m| m.exif.focal_length.map(|r| r.as_f32())).unwrap_or(0.0),
            focal_35mm: 0.0,
            aperture: md.as_ref().and_then(|m| m.exif.fnumber.map(|r| r.as_f32())).unwrap_or(0.0),
            focus_distance_m: 0.0,
            iso: md.as_ref().and_then(|m| m.exif.iso_speed).unwrap_or(0) as f32,
            min_focal_mm: 0.0,
            max_focal_mm: 0.0,
            max_aperture: 0.0,
            cam_xyz,
            withheld_exposure_ev: dng_baseline_ev.max(0.0),
            sensor_crop: SensorCropTransform::identity(ow as u32, oh as u32),
            sony_embedded: None,
            dng_embedded: None,
        };
        Ok(DevelopedRaw {
            width: ow as u32,
            height: oh as u32,
            rgb16: oriented,
            make: image.make,
            model: image.model,
            as_shot_wb,
            rgb_cam,
            cam_xyz,
            optical: Some(optical),
        })
    })
}

/// CPU fallback CFA demosaic (bilinear per-channel + daylight WB + Stage2 GainMap + rgb_cam)
/// used for DNG/Rawler/X-Trans fallback paths when GPU demosaic is unavailable or for reference.
pub fn develop_mosaic_cpu(mosaic: &RawMosaic) -> DevelopedRaw {
    let w = mosaic.width as usize;
    let h = mosaic.height as usize;
    let mut linear = vec![0.0f32; w * h * 3];
    let cfa_at = |x: usize, y: usize| -> usize {
        match mosaic.pattern {
            CfaPattern::Bayer(p) => match p[y % 2][x % 2] {
                3 => 1,
                c => usize::from(c.min(2)),
            },
            CfaPattern::XTrans(p) => usize::from(p[y % 6][x % 6].min(2)),
        }
    };
    let sample_norm = |x: usize, y: usize| -> f32 {
        let ch = match mosaic.pattern {
            CfaPattern::Bayer(p) => p[y % 2][x % 2] as usize,
            CfaPattern::XTrans(p) => p[y % 6][x % 6] as usize,
        };
        let b = mosaic.black_levels[ch.min(3)];
        let wl = mosaic.white_levels[ch.min(3)].max(b + 1.0);
        ((f32::from(mosaic.samples[y * w + x]) - b) / (wl - b)).max(0.0)
    };
    let r_win = if matches!(mosaic.pattern, CfaPattern::XTrans(_)) { 2isize } else { 1isize };
    for y in 0..h {
        for x in 0..w {
            let native_c = cfa_at(x, y);
            let mut sums = [0.0f32; 3];
            let mut cnts = [0u32; 3];
            for dy in -r_win..=r_win {
                let ny = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                for dx in -r_win..=r_win {
                    let nx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                    let nc = cfa_at(nx, ny);
                    sums[nc] += sample_norm(nx, ny);
                    cnts[nc] += 1;
                }
            }
            for c in 0..3 {
                let v = if c == native_c {
                    sample_norm(x, y)
                } else if cnts[c] > 0 {
                    sums[c] / cnts[c] as f32
                } else {
                    sample_norm(x, y)
                };
                linear[(y * w + x) * 3 + c] = v * mosaic.daylight_wb[c];
            }
        }
    }
    if let Some(st2) = &mosaic.stage2 {
        st2.apply_deferred_gains_to_rgb(&mut linear, w, h);
    }
    let (ow, oh, rgb16) =
        apply_orientation_and_matrix(w, h, &linear, mosaic.rgb_cam, mosaic.orientation);
    let mut optical = mosaic.optical.clone();
    if let Some(opt) = optical.as_mut() {
        opt.sensor_crop = SensorCropTransform::identity(ow as u32, oh as u32);
    }
    DevelopedRaw {
        width: ow as u32,
        height: oh as u32,
        rgb16,
        make: mosaic.make.clone(),
        model: mosaic.model.clone(),
        as_shot_wb: mosaic.as_shot_wb,
        rgb_cam: mosaic.rgb_cam,
        cam_xyz: mosaic.cam_xyz,
        optical,
    }
}

fn apply_orientation_and_matrix(
    w: usize,
    h: usize,
    linear: &[f32],
    rgb_cam: [[f32; 3]; 3],
    flip: i32,
) -> (usize, usize, Vec<u16>) {
    let transpose = (flip & 4) != 0;
    let flip_h = (flip & 1) != 0;
    let flip_v = (flip & 2) != 0;
    let (ow, oh) = if transpose { (h, w) } else { (w, h) };
    let mut out = vec![0u16; ow * oh * 3];
    for oy in 0..oh {
        for ox in 0..ow {
            let (sx, sy) = if transpose { (oy, ox) } else { (ox, oy) };
            let sx = if flip_h { w - 1 - sx } else { sx };
            let sy = if flip_v { h - 1 - sy } else { sy };
            let s_idx = (sy * w + sx) * 3;
            let [r, g, b] = [linear[s_idx], linear[s_idx + 1], linear[s_idx + 2]];
            let d_idx = (oy * ow + ox) * 3;
            for c in 0..3 {
                let v = (rgb_cam[c][0] * r + rgb_cam[c][1] * g + rgb_cam[c][2] * b)
                    .clamp(0.0, 1.0);
                out[d_idx + c] = (v * 65535.0).round() as u16;
            }
        }
    }
    (ow, oh, out)
}

pub fn default_xtrans_pattern() -> [[u8; 6]; 6] {
    XTRANS_DEFAULT
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn ljpeg_dri_restart_interval_guard_detects_non_zero_dri_only() {
        // SOI + DRI (ri=16) + SOS
        let with_dri = [0xFF, 0xD8, 0xFF, 0xDD, 0x00, 0x04, 0x00, 0x10, 0xFF, 0xDA];
        assert!(ljpeg_has_restart_interval(&with_dri));

        // SOI + DRI (ri=0) + SOS
        let zero_dri = [0xFF, 0xD8, 0xFF, 0xDD, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xDA];
        assert!(!ljpeg_has_restart_interval(&zero_dri));

        // SOI + SOS directly (stops before payload)
        let sos_only = [0xFF, 0xD8, 0xFF, 0xDA, 0xFF, 0xDD, 0x00, 0x04, 0x00, 0x10];
        assert!(!ljpeg_has_restart_interval(&sos_only));
    }

    #[test]
    fn rawler_decodes_bayer_and_xtrans_dng_fixtures_with_active_area_and_gain_map() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("ml/build/research_calibraw/data/formats/image");
        let bayer_dng = root.join("active-area-bayer.dng");
        let xtrans_dng = root.join("active-area-xtrans.dng");
        let gain_dng = root.join("gain-common.dng");
        if !bayer_dng.is_file() {
            return;
        }
        let bm = acquire_mosaic_via_rawler(&bayer_dng).expect("decode active-area Bayer DNG");
        assert!(matches!(bm.pattern, CfaPattern::Bayer(_)));
        assert!(bm.width > 0 && bm.height > 0);

        if xtrans_dng.is_file() {
            let xm = acquire_mosaic_via_rawler(&xtrans_dng).expect("decode active-area X-Trans DNG");
            assert!(matches!(xm.pattern, CfaPattern::XTrans(_)));
            assert!(xm.width > 0 && xm.height > 0);
        }
        if gain_dng.is_file() {
            let gm = acquire_mosaic_via_rawler(&gain_dng).expect("decode gain-common DNG");
            assert!(gm.stage2.as_ref().is_some_and(|s| s.has_deferred_gains()));
        }
    }
}
