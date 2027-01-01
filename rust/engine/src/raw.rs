//! Safe-ish wrapper over system LibRaw (bindgen C API).
//!
//! One instance per decode call — LibRaw instances are not thread-safe,
//! but independent instances decode concurrently without issue.
//!
//! Pipeline: open_file -> set params (fixed daylight WB, camera matrix,
//! 16-bit linear sRGB, AHD, no auto-bright) -> unpack -> dcraw_process -> make_mem_image.

use anyhow::{bail, Context, Result};
#[cfg(any(not(windows), test))]
use std::ffi::CString;
use std::path::Path;

#[allow(non_camel_case_types, non_upper_case_globals, non_snake_case, dead_code, unnecessary_transmutes)]
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/libraw_bindings.rs"));
}

/// Try to extract the embedded JPEG preview from a RAW file (fast, no demosaic).
pub fn extract_thumb_jpeg(path: &Path) -> Option<Vec<u8>> {
    let handle = RawHandle::open(path, |_| {}).ok()?;
    let h = handle.0;
    unsafe {
        if ffi::libraw_unpack_thumb(h) != 0 {
            return None;
        }
        let mut err: std::ffi::c_int = 0;
        let img = ffi::libraw_dcraw_make_mem_thumb(h, &mut err);
        if img.is_null() {
            return None;
        }
        let im = &*img;
        let res = if err == 0 && im.type_ == 1 {
            // LIBRAW_IMAGE_JPEG
            Some(std::slice::from_raw_parts(im.data.as_ptr(), im.data_size as usize).to_vec())
        } else {
            None
        };
        ffi::libraw_dcraw_clear_mem(img);
        res
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AsShotWb {
    pub kelvin: f32,
    pub tint: f32,
}

/// Lightweight header-only RAW camera color calibration (no pixel unpack/demosaic).
#[derive(Debug, Clone)]
pub struct RawHeaderCalibration {
    pub make: String,
    pub model: String,
    pub rgb_cam: [[f32; 3]; 3],
    /// LibRaw `highlight=2` fixed-daylight headroom factor `max(pre_mul[0..3]) / min(pre_mul[0..3])`.
    pub h2_scale: f32,
}

/// Fast header-only LibRaw probe returning camera make/model, `rgb_cam`, and `h2_scale`.
pub fn read_header_calibration(path: &Path) -> Result<RawHeaderCalibration> {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};
    use std::time::UNIX_EPOCH;

    #[derive(Clone, PartialEq, Eq, Hash)]
    struct Key(PathBuf, u64, u128);

    static CACHE: OnceLock<Mutex<HashMap<Key, RawHeaderCalibration>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = std::fs::metadata(path).ok().map(|m| {
        let mt = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Key(path.to_path_buf(), m.len(), mt)
    });
    if let Some(ref k) = key {
        if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(k).cloned() {
            return Ok(hit);
        }
    }

    let cal = unsafe {
        let handle = RawHandle::open(path, |_| {})
            .with_context(|| format!("LibRaw header probe failed: {}", path.display()))?;
        let make = c_str(&(*handle.0).idata.make);
        let model = c_str(&(*handle.0).idata.model);
        let rc = (*handle.0).color.rgb_cam;
        let rgb_cam = [
            [rc[0][0], rc[0][1], rc[0][2]],
            [rc[1][0], rc[1][1], rc[1][2]],
            [rc[2][0], rc[2][1], rc[2][2]],
        ];
        let pm = (*handle.0).color.pre_mul;
        let mut lo = f32::INFINITY;
        let mut hi = 0.0_f32;
        for &v in &pm[..3] {
            if v.is_finite() && v > 1e-4 {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        // LibRaw `scale_colors` (`use_camera_wb=0`, `highlight=2`) divides D65-normalized
        // `pre_mul` by `dmax = max(pre_mul[0..3])`, scaling neutral white by `1 / dmax`.
        let h2_scale = if lo.is_finite() && lo > 1e-4 && hi >= lo {
            let raw_dmax = if hi > 8.0 { hi / lo } else { hi };
            raw_dmax.clamp(1.0, 8.0)
        } else {
            1.0
        };
        RawHeaderCalibration {
            make,
            model,
            rgb_cam,
            h2_scale,
        }
    };

    if let Some(k) = key {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 32 {
            guard.clear();
        }
        guard.insert(k, cal.clone());
    }
    Ok(cal)
}

/// CFA mosaic layout: 2×2 Bayer or Fujifilm 6×6 X-Trans (#3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CfaPattern {
    Bayer([[u8; 2]; 2]),
    XTrans([[u8; 6]; 6]),
}

/// Owned, defect-repaired 1-channel CFA mosaic (Bayer or X-Trans) with full
/// calibration & optional deferred Stage-2 DNG `GainMap`s (#1/#2B/#3).
#[derive(Clone, Debug)]
pub struct RawMosaic {
    pub samples: Vec<u16>,
    pub width: u32,
    pub height: u32,
    pub pattern: CfaPattern,
    pub black_levels: [f32; 4],
    pub white_levels: [f32; 4],
    pub daylight_wb: [f32; 4],
    pub camera_wb: [f32; 4],
    pub rgb_cam: [[f32; 3]; 3],
    pub cam_xyz: [[f32; 3]; 4],
    pub orientation: i32,
    pub make: String,
    pub model: String,
    pub as_shot_wb: Option<AsShotWb>,
    pub optical: Option<crate::optical::RawOpticalMeta>,
    pub stage2: Option<crate::dng_stage2::Stage2Corrections>,
}

/// Helper callable from `rawler_loader` reusing existing camera WB estimation.
pub(crate) fn estimate_as_shot_wb_from_cam_xyz(
    cam_mul: [f32; 4],
    pre_mul: [f32; 4],
    cam_xyz: [[f32; 3]; 4],
) -> Option<AsShotWb> {
    estimate_as_shot_wb(cam_mul, pre_mul, [[0.0; 4]; 3], cam_xyz, false)
}

/// Fast header check returning `true` when `path` uses a Fujifilm X-Trans CFA (`filters == 9`).
pub fn is_xtrans_raw(path: &Path) -> bool {
    RawHandle::open(path, |_| {})
        .ok()
        .is_some_and(|h| unsafe { (*h.0).idata.filters == 9 })
}

/// Acquire single-plane RAW mosaic (`Bayer` or `X-Trans`) using the dual-decoder
/// policy (`DNG -> Rawler first, LibRaw fallback`; `Proprietary -> LibRaw first, Rawler fallback`),
/// followed by zero/hot defect repair and Stage-2 pre-ops (`#2A/#2B/#3`).
pub fn acquire_raw_mosaic(path: &Path) -> Result<RawMosaic> {
    let mut mosaic = if crate::rawler_loader::is_dng_path(path) {
        match crate::rawler_loader::acquire_mosaic_via_rawler(path) {
            Ok(m) => Ok(m),
            Err(_) => acquire_mosaic_libraw(path),
        }
    } else {
        match acquire_mosaic_libraw(path) {
            Ok(m) => Ok(m),
            Err(_) => crate::rawler_loader::acquire_mosaic_via_rawler(path),
        }
    }?;
    // Repair any remaining zero/hot pixels in unified single-plane space.
    let (cw, ch, period) = (
        mosaic.width as usize,
        mosaic.height as usize,
        match mosaic.pattern {
            CfaPattern::Bayer(_) => 2usize,
            CfaPattern::XTrans(_) => 6usize,
        },
    );
    let pat = mosaic.pattern.clone();
    let cfa_at = |x: usize, y: usize| -> u8 {
        match &pat {
            CfaPattern::Bayer(p) => {
                let c = p[y % 2][x % 2];
                if c == 1 && (y % 2) == 1 { 3 } else { c }
            }
            CfaPattern::XTrans(p) => p[y % 6][x % 6],
        }
    };
    let defects = crate::sensor_defects::find_all_defects(
        &mosaic.samples,
        cw,
        ch,
        period,
        &cfa_at,
        mosaic.black_levels,
        mosaic.white_levels,
    );
    if !defects.is_empty() {
        crate::sensor_defects::repair_mosaic_defects(
            &mut mosaic.samples,
            cw,
            ch,
            &cfa_at,
            &defects,
            mosaic.black_levels,
            mosaic.white_levels,
        );
    }
    Ok(mosaic)
}

fn acquire_mosaic_libraw(path: &Path) -> Result<RawMosaic> {
    (|| {
        let handle = RawHandle::open(path, |raw| {
            raw.rawparams.max_raw_memory_mb = (MAX_BAYER_RAW_BYTES / (1024 * 1024)) as u32;
            raw.rawparams.use_rawspeed = 0;
            raw.rawparams.use_dngsdk = 0;
        })?;
        unsafe {
            let data = &*handle.0;
            let optical = extract_raw_optical_meta(data, path);
            let mut sizes = data.sizes;
            if sizes.raw_pitch == 0 {
                sizes.raw_pitch = sizes.raw_width as u32 * 2;
            }
            let rawdata = &data.rawdata;
            if rawdata.raw_image.is_null() || rawdata.raw_alloc.is_null() {
                bail!("LibRaw unpacked no integer raw_image");
            }
            let ret = ffi::libraw_unpack(handle.0);
            if ret != 0 {
                bail!("libraw_unpack: {}", err_str(ret));
            }
            let is_xtrans = data.idata.filters == 9;
            let pattern = if is_xtrans {
                let mut xt = [[0u8; 6]; 6];
                for y in 0..6 {
                    for x in 0..6 {
                        xt[y][x] = (data.idata.xtrans[y][x] as u8).min(2);
                    }
                }
                CfaPattern::XTrans(xt)
            } else {
                let (cfa_channels, _) = bayer_cfa(&data.idata)?;
                CfaPattern::Bayer(cfa_channels)
            };
            let stride = sizes.raw_pitch as usize / 2;
            let w = sizes.width as usize;
            let h = sizes.height as usize;
            anyhow::ensure!(
                w > 0 && h > 0 && stride >= sizes.left_margin as usize + w,
                "invalid LibRaw active window {w}x{h}"
            );
            let mut samples = Vec::new();
            samples.try_reserve_exact(w * h)?;
            for y in 0..h {
                let off = (sizes.top_margin as usize + y) * stride + sizes.left_margin as usize;
                samples.extend_from_slice(std::slice::from_raw_parts(rawdata.raw_image.add(off), w));
            }
            let color = &data.color;
            let black_levels = std::array::from_fn(|c| (color.black + color.cblack[c]) as f32);
            let white_levels = [color.maximum.max(color.black + 1) as f32; 4];
            let rc = color.rgb_cam;
            let rgb_cam = [
                [rc[0][0], rc[0][1], rc[0][2]],
                [rc[1][0], rc[1][1], rc[1][2]],
                [rc[2][0], rc[2][1], rc[2][2]],
            ];
            let as_shot_wb = estimate_as_shot_wb(
                color.cam_mul,
                color.pre_mul,
                color.rgb_cam,
                color.cam_xyz,
                color.as_shot_wb_applied != 0,
            );
            Ok(RawMosaic {
                samples,
                width: sizes.width as u32,
                height: sizes.height as u32,
                pattern,
                black_levels,
                white_levels,
                daylight_wb: color.pre_mul,
                camera_wb: color.cam_mul,
                rgb_cam,
                cam_xyz: color.cam_xyz,
                orientation: sizes.flip,
                make: c_str(&data.idata.make),
                model: c_str(&data.idata.model),
                as_shot_wb,
                optical: Some(optical),
                stage2: None,
            })
        }
    })()
    .with_context(|| format!("LibRaw mosaic acquisition failed: {}", path.display()))
}

pub struct DevelopedRaw {
    pub width: u32,
    pub height: u32,
    /// Interleaved RGB, 16-bit linear sRGB at LibRaw's fixed daylight reference.
    pub rgb16: Vec<u16>,
    pub make: String,
    pub model: String,
    pub as_shot_wb: Option<AsShotWb>,
    /// LibRaw 3×3 camera-to-linear-sRGB matrix (`color.rgb_cam`).
    pub rgb_cam: [[f32; 3]; 3],
    /// LibRaw D65 `XYZ -> camera` matrix (`color.cam_xyz`), for WB preset conversion.
    pub cam_xyz: [[f32; 3]; 4],
    /// Camera/lens optical metadata and manufacturer-embedded correction tables.
    pub optical: Option<crate::optical::RawOpticalMeta>,
}

/// Maximum bytes in either the full pitched sensor frame or the owned active frame.
/// LibRaw's unpack allocation limit is also set to 512 MiB (including its padding).
pub const MAX_BAYER_RAW_BYTES: usize = 512 * 1024 * 1024;

/// Owned, unprocessed integer Bayer samples and the calibration saved by LibRaw
/// at unpack time. Coordinates and CFA are unrotated; no black subtraction, WB,
/// normalization, demosaic, or RGB conversion has been performed by Rust.
#[derive(Debug)]
pub struct BayerRaw {
    /// Tight row-major active window, exactly `width * height` native-endian U16s.
    pub samples: Vec<u16>,
    pub width: u32,
    pub height: u32,
    pub raw_width: u32,
    pub raw_height: u32,
    /// Active window's origin in the original sensor frame.
    pub left_margin: u32,
    pub top_margin: u32,
    /// Original sensor row stride in bytes; owned samples have stride `width * 2`.
    pub raw_pitch: u32,
    pub filters: u32,
    pub colors: u8,
    /// LibRaw channel descriptions, e.g. ASCII `RGBG`; channel 3 may be unused.
    pub cdesc: [u8; 4],
    /// LibRaw channel indices at active-window [y % 2][x % 2]. Filters already
    /// describe the active origin: do NOT shift these by the sensor margins again.
    pub cfa_channels: [[u8; 2]; 2],
    /// Active-window parity [x, y] in model plane order R, G on R's row,
    /// G on B's row, B. The sensor preparation pass uses these to pack RGGB regardless of sensor CFA.
    pub rggb_offsets: [[u8; 2]; 4],
    /// Common black plus channel offsets plus the repeating pattern is the
    /// effective black. These are copied separately, without LibRaw adjust_bl().
    pub black: u32,
    pub channel_black: [u32; 4],
    pub black_pattern_width: u32,
    pub black_pattern_height: u32,
    /// Row-major cblack[6..], repeating from the ACTIVE origin (not sensor origin).
    /// Empty iff both pattern dimensions are zero.
    pub black_pattern: Vec<u32>,
    /// LibRaw color.maximum before black subtraction or adjust_maximum().
    pub white_level: u32,
    /// Unscaled LibRaw pre_mul in cdesc channel order. With three colors, a zero
    /// slot 3 means use slot 1 for the second green (LibRaw scale_colors convention).
    pub daylight_wb: [f32; 4],
    /// Unscaled cam_mul; zero denotes missing camera WB, not a usable multiplier.
    pub camera_wb: [f32; 4],
    /// Unmodified LibRaw camera-to-linear-sRGB matrix, indexed [RGB][camera channel].
    pub rgb_cam: [[f32; 4]; 3],
    /// LibRaw flip bit mask: 1 = horizontal, 2 = vertical, 4 = transpose.
    pub orientation: i32,
    pub make: String,
    pub model: String,
}

struct RawHandle(*mut ffi::libraw_data_t);

impl RawHandle {
    fn open(path: &Path, configure: impl FnOnce(&mut ffi::libraw_data_t)) -> Result<Self> {
        #[cfg(windows)]
        let native = {
            use std::os::windows::ffi::OsStrExt;
            // Rust supplies verbatim drive/UNC paths for long names; let LibRaw report missing files.
            let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
            let mut wide: Vec<u16> = resolved.as_os_str().encode_wide().collect();
            if wide.contains(&0) {
                bail!("NUL in RAW path");
            }
            wide.push(0);
            wide
        };
        #[cfg(not(windows))]
        let native = CString::new(path.as_os_str().as_encoded_bytes())?;

        unsafe {
            let ptr = ffi::libraw_init(0);
            if ptr.is_null() {
                bail!("libraw_init failed");
            }
            let handle = Self(ptr);
            configure(&mut *ptr);
            #[cfg(windows)]
            let ret = ffi::libraw_open_wfile(ptr, native.as_ptr());
            #[cfg(not(windows))]
            let ret = ffi::libraw_open_file(ptr, native.as_ptr());
            if ret != 0 {
                bail!("libraw_open_file: {}", err_str(ret));
            }
            Ok(handle)
        }
    }
}

impl Drop for RawHandle {
    fn drop(&mut self) {
        unsafe { ffi::libraw_close(self.0) }
        #[cfg(test)]
        tests::RAW_CLOSE_COUNT.with(|count| count.set(count.get() + 1));
    }
}

fn bayer_cfa(idata: &ffi::libraw_iparams_t) -> Result<([[u8; 2]; 2], [[u8; 2]; 4])> {
    if idata.raw_count == 0 {
        bail!("unsupported non-RAW image: no sensor frame");
    }
    if idata.filters == 9 {
        bail!("unsupported XTrans CFA: integer 2x2 Bayer required");
    }
    if idata.is_foveon != 0 || idata.filters < 1000 || idata.colors != 3 {
        bail!("unsupported non-Bayer RAW: filters={} colors={}", idata.filters, idata.colors);
    }
    let channel = |y: usize, x: usize| {
        ((idata.filters >> ((((y & 7) << 1) | (x & 1)) << 1)) & 3) as u8
    };
    let cfa = [[channel(0, 0), channel(0, 1)], [channel(1, 0), channel(1, 1)]];
    for y in 0..8 {
        for x in 0..2 {
            if channel(y, x) != cfa[y % 2][x] {
                bail!("unsupported CFA: filters do not repeat every 2x2");
            }
        }
    }
    let mut red = None;
    let mut blue = None;
    let mut greens = 0;
    for (y, row) in cfa.iter().enumerate() {
        for (x, &c) in row.iter().enumerate() {
            match (c, idata.cdesc[c as usize] as u8) {
                (0, b'R') if red.is_none() => red = Some([x as u8, y as u8]),
                (2, b'B') if blue.is_none() => blue = Some([x as u8, y as u8]),
                (1 | 3, b'G') => greens += 1,
                _ => bail!("unsupported Bayer channel mapping: RGB with two greens required"),
            }
        }
    }
    let (Some(r), Some(b)) = (red, blue) else {
        bail!("unsupported Bayer CFA: missing red or blue");
    };
    if greens != 2 || r[0] == b[0] || r[1] == b[1] {
        bail!("unsupported Bayer CFA: red and blue must be diagonally opposite");
    }
    Ok((cfa, [r, [1 - r[0], r[1]], [1 - b[0], b[1]], b]))
}

fn bayer_layout(sizes: &ffi::libraw_image_sizes_t) -> Result<(usize, usize)> {
    let (rw, rh, w, h, left, top, pitch) = (
        sizes.raw_width as usize, sizes.raw_height as usize,
        sizes.width as usize, sizes.height as usize,
        sizes.left_margin as usize, sizes.top_margin as usize,
        sizes.raw_pitch as usize,
    );
    if rw == 0 || rh == 0 || w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
        bail!("invalid Bayer dimensions: nonempty, even active width/height required");
    }
    if left.checked_add(w).filter(|&end| end <= rw).is_none()
        || top.checked_add(h).filter(|&end| end <= rh).is_none()
    {
        bail!("invalid Bayer active window: exceeds original sensor bounds");
    }
    if pitch % 2 != 0 || pitch < rw * 2 {
        bail!("invalid Bayer raw_pitch: aligned U16 sensor row stride required");
    }
    let full_bytes = pitch.checked_mul(rh).context("Bayer full buffer size overflow")?;
    let active_samples = w.checked_mul(h).context("Bayer active buffer size overflow")?;
    let active_bytes = active_samples.checked_mul(2).context("Bayer active byte size overflow")?;
    if full_bytes > MAX_BAYER_RAW_BYTES || active_bytes > MAX_BAYER_RAW_BYTES
        || full_bytes > isize::MAX as usize
    {
        bail!("Bayer buffer exceeds {MAX_BAYER_RAW_BYTES}-byte limit");
    }
    let end = (top + h - 1).checked_mul(pitch)
        .and_then(|offset| offset.checked_add((left + w) * 2))
        .context("Bayer active window offset overflow")?;
    if end > full_bytes {
        bail!("invalid Bayer active window byte range");
    }
    if !(0..=7).contains(&sizes.flip) {
        bail!("unsupported Bayer orientation: {}", sizes.flip);
    }
    Ok((pitch / 2, active_samples))
}

/// Safety: `raw` must be a live, successfully unpacked LibRaw rawdata snapshot.
/// LibRaw provides no allocation length; its raw_image/pitch/height contract is
/// trusted after validation. No references or pointers escape this function.
unsafe fn copy_unpacked_bayer(raw: &ffi::libraw_rawdata_t) -> Result<BayerRaw> {
    if !raw.float_image.is_null() || !raw.float3_image.is_null() || !raw.float4_image.is_null() {
        bail!("unsupported floating-point RAW: integer U16 Bayer required");
    }
    if !raw.color3_image.is_null() || !raw.color4_image.is_null() {
        bail!("unsupported multi-plane RAW: single-plane Bayer required");
    }
    if raw.raw_image.is_null() || raw.raw_alloc.is_null() {
        bail!("unsupported RAW: missing owned integer Bayer sensor buffer");
    }
    if raw.raw_image as usize % std::mem::align_of::<u16>() != 0 {
        bail!("invalid Bayer raw_image alignment");
    }
    if raw.ioparams.fuji_width != 0 || !raw.ph1_cblack.is_null() || !raw.ph1_rblack.is_null() {
        bail!("unsupported RAW: nonrectangular sensor or specialized black correction");
    }
    let (cfa_channels, rggb_offsets) = bayer_cfa(&raw.iparams)?;
    let sizes = &raw.sizes;
    let (stride, count) = bayer_layout(sizes)?;
    let color = &raw.color;
    let (pattern_h, pattern_w) = (color.cblack[4] as usize, color.cblack[5] as usize);
    if (pattern_h == 0) != (pattern_w == 0) {
        bail!("invalid Bayer cblack repeating pattern dimensions");
    }
    let pattern_len = pattern_h.checked_mul(pattern_w).context("Bayer cblack pattern size overflow")?;
    if pattern_len > color.cblack.len() - 6 {
        bail!("invalid Bayer cblack repeating pattern: exceeds metadata storage");
    }
    let pattern = &color.cblack[6..6 + pattern_len];
    let pattern_max = pattern.iter().copied().max().unwrap_or(0);
    if color.maximum == 0 || color.maximum > u16::MAX as u32 {
        bail!("invalid Bayer white level: {}", color.maximum);
    }
    if color.pre_mul.iter().any(|v| !v.is_finite() || *v < 0.0)
        || color.cam_mul.iter().any(|v| !v.is_finite() || *v < 0.0)
        || color.rgb_cam.iter().flatten().any(|v| !v.is_finite())
        || color.rgb_cam.iter().any(|row| row.iter().all(|&v| v == 0.0))
    {
        bail!("invalid Bayer color metadata: finite WB and camera matrix required");
    }
    for &channel in cfa_channels.iter().flatten() {
        let c = channel as usize;
        // LibRaw's three-color scale_colors uses G1 when the G2 slot is zero.
        let wb_channel = if c == 3 && color.pre_mul[3] == 0.0 { 1 } else { c };
        if color.pre_mul[wb_channel] <= 0.0 {
            bail!("invalid Bayer daylight WB for channel {c}");
        }
        if color.black.checked_add(color.cblack[c])
            .and_then(|v| v.checked_add(pattern_max))
            .filter(|&v| v < color.maximum).is_none()
        {
            bail!("invalid Bayer black/white levels for channel {c}");
        }
    }
    let mut samples = Vec::new();
    samples.try_reserve_exact(count).context("allocating owned Bayer active window")?;
    for y in 0..sizes.height as usize {
        let offset = (sizes.top_margin as usize + y) * stride + sizes.left_margin as usize;
        samples.extend_from_slice(std::slice::from_raw_parts(raw.raw_image.add(offset), sizes.width as usize));
    }
    Ok(BayerRaw {
        samples,
        width: sizes.width as u32,
        height: sizes.height as u32,
        raw_width: sizes.raw_width as u32,
        raw_height: sizes.raw_height as u32,
        left_margin: sizes.left_margin as u32,
        top_margin: sizes.top_margin as u32,
        raw_pitch: sizes.raw_pitch,
        filters: raw.iparams.filters,
        colors: raw.iparams.colors as u8,
        cdesc: std::array::from_fn(|c| raw.iparams.cdesc[c] as u8),
        cfa_channels,
        rggb_offsets,
        black: color.black,
        channel_black: std::array::from_fn(|c| color.cblack[c]),
        black_pattern_width: color.cblack[5],
        black_pattern_height: color.cblack[4],
        black_pattern: pattern.to_vec(),
        white_level: color.maximum,
        daylight_wb: color.pre_mul,
        camera_wb: color.cam_mul,
        rgb_cam: color.rgb_cam,
        orientation: sizes.flip,
        make: c_str(&raw.iparams.make),
        model: c_str(&raw.iparams.model),
    })
}

/// Open and unpack a standard integer Bayer RAW, then copy its active sensor
/// window and calibration BEFORE dcraw_process. Each call owns/closes its LibRaw
/// instance, including error and unwind paths. Existing `develop` is independent.
///
/// Requires an even, rectangular RGB Bayer active area and valid daylight color
/// metadata. XTrans, float, multi-plane, Fuji diagonal and specialized Phase One
/// black correction are rejected. RawSpeed/DNG SDK routes are disabled; LibRaw
/// alone unpacks the sensor. Later processing belongs to the RAW graph.
pub fn acquire_bayer(path: &Path) -> Result<BayerRaw> {
    (|| {
        let handle = RawHandle::open(path, |raw| {
            raw.rawparams.max_raw_memory_mb = (MAX_BAYER_RAW_BYTES / (1024 * 1024)) as u32;
            raw.rawparams.use_rawspeed = 0;
            raw.rawparams.use_dngsdk = 0;
        })?;
        unsafe {
            bayer_cfa(&(*handle.0).idata)?;
            // raw_pitch can be unset until unpack allocates the integer plane.
            let mut sizes = (*handle.0).sizes;
            if sizes.raw_pitch == 0 {
                sizes.raw_pitch = sizes.raw_width as u32 * 2;
            }
            bayer_layout(&sizes)?;
            let ret = ffi::libraw_unpack(handle.0);
            if ret != 0 {
                bail!("libraw_unpack: {}", err_str(ret));
            }
            copy_unpacked_bayer(&(*handle.0).rawdata)
        }
    })().with_context(|| format!("LibRaw Bayer acquisition failed: {}", path.display()))
}

/// Classic RAW white point used by the S5 shader and white-balance picker.
pub fn kelvin2xy(k_in: f32) -> [f32; 2] {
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

pub(crate) fn solve_kelvin_tint(xy: [f32; 2]) -> Option<AsShotWb> {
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
    // cam_xyz is D65-referenced and the chromatic adaptation matrix consumes Kelvin/tint in
    // that same D65 colorimetric domain. Solving after a D65->D50 PCS
    // conversion produced a valid D50 number but then mislabelled it as D65,
    // causing a second, excessive blue correction in the renderer.
    xy_from_xyz(xyz_d65)
}

/// Convert camera WB channel multipliers `[r, g, b]` to D65 Kelvin/tint via `cam_xyz`.
pub fn wb_multipliers_to_kelvin_tint(
    channels: [f32; 3],
    cam_xyz: [[f32; 3]; 4],
) -> Option<AsShotWb> {
    if channels
        .iter()
        .any(|value| !value.is_finite() || *value <= 1e-4)
    {
        return None;
    }
    camera_illuminant_xy([channels[0], channels[1], channels[2], channels[1]], cam_xyz)
        .and_then(solve_kelvin_tint)
}

/// Solve the D65 `(kelvin, tint)` white balance that neutralizes a linear-sRGB patch
/// sampled at LibRaw's fixed daylight reference (`raw_wb` inverse CAT target).
pub fn neutral_linear_srgb_to_kelvin_tint(linear_rgb: [f32; 3]) -> Option<AsShotWb> {
    if linear_rgb
        .iter()
        .any(|value| !value.is_finite() || *value <= 1e-5)
    {
        return None;
    }
    let xyz = [
        0.4124564 * linear_rgb[0] + 0.3575761 * linear_rgb[1] + 0.1804375 * linear_rgb[2],
        0.2126729 * linear_rgb[0] + 0.7151522 * linear_rgb[1] + 0.0721750 * linear_rgb[2],
        0.0193339 * linear_rgb[0] + 0.1191920 * linear_rgb[1] + 0.9503041 * linear_rgb[2],
    ];
    xy_from_xyz(xyz).and_then(solve_kelvin_tint)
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

fn first_positive_f32(values: &[f32]) -> f32 {
    values
        .iter()
        .copied()
        .find(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// Fujifilm DR200/DR400 sensors intentionally underexpose by 1/2 stops to retain
/// highlights and restore brightness in JPEG/development (`DevelopmentDynamicRange`
/// `0x1403` takes precedence over `AutoDynamicRange` `0x140b`; `0xffff` = unset).
pub(crate) fn fuji_withheld_exposure_ev(dng_version: u32, dev_dr: u16, auto_dr: u16) -> f32 {
    if dng_version != 0 {
        return 0.0;
    }
    let mode = if dev_dr == 0xffff { auto_dr } else { dev_dr };
    match mode {
        200 => 1.0,
        400 => 2.0,
        _ => 0.0,
    }
}

unsafe fn extract_raw_optical_meta(
    data: &ffi::libraw_data_t,
    path: &Path,
) -> crate::optical::RawOpticalMeta {
    let camera_make = c_str(&data.idata.make);
    let camera_model = c_str(&data.idata.model);
    let lens_make = c_str(&data.lens.LensMake);
    let mut lens_model = c_str(&data.lens.Lens);
    if lens_model.is_empty() {
        lens_model = c_str(&data.lens.makernotes.Lens);
    }
    let lens_id = data.lens.makernotes.LensID;
    let focal_mm = first_positive_f32(&[data.other.focal_len, data.lens.makernotes.CurFocal]);
    let focal_35mm = first_positive_f32(&[
        data.lens.FocalLengthIn35mmFormat as f32,
        data.lens.makernotes.FocalLengthIn35mmFormat,
    ]);
    let aperture = first_positive_f32(&[data.other.aperture, data.lens.makernotes.CurAp]);
    let focus_distance_m = {
        let d = data.makernotes.olympus.FocusDistance;
        if d.is_finite() && d > 0.0 && d < 1e6 {
            d as f32
        } else {
            0.0
        }
    };
    let iso = first_positive_f32(&[data.other.iso_speed]);
    let min_focal_mm = first_positive_f32(&[
        data.lens.MinFocal,
        data.lens.makernotes.MinFocal,
        data.lens.dng.MinFocal,
    ]);
    let max_focal_mm = first_positive_f32(&[
        data.lens.MaxFocal,
        data.lens.makernotes.MaxFocal,
        data.lens.dng.MaxFocal,
    ]);
    let max_aperture = first_positive_f32(&[
        data.lens.EXIF_MaxAp,
        data.lens.MaxAp4MinFocal,
        data.lens.makernotes.MaxAp4CurFocal,
        data.lens.makernotes.MaxAp,
        data.lens.dng.MaxAp4MinFocal,
    ]);
    let cam_xyz = data.color.cam_xyz;

    #[cfg_attr(not(libraw_has_rawopcodes), allow(unused_mut))]
    let mut opcode_slices: Vec<&[u8]> = Vec::with_capacity(3);
    #[cfg(libraw_has_rawopcodes)]
    for op in &data.color.dng_levels.rawopcodes {
        if !op.data.is_null() && op.len > 0 && (op.len as usize) <= 16 * 1024 * 1024 {
            opcode_slices.push(std::slice::from_raw_parts(
                op.data as *const u8,
                op.len as usize,
            ));
        }
    }
    let dng_embedded = crate::optical::parse_dng_opcodes(&opcode_slices).or_else(|| {
        if data.idata.dng_version != 0 {
            crate::optical::parse_dng_embedded_from_file(path)
        } else {
            None
        }
    });

    let is_sony_or_arw = camera_make.to_ascii_lowercase().contains("sony")
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("arw"));
    let sony_embedded = if is_sony_or_arw {
        crate::optical::parse_sony_embedded_from_file(path)
    } else {
        None
    };
    let withheld_exposure_ev = fuji_withheld_exposure_ev(
        data.idata.dng_version,
        data.makernotes.fuji.DevelopmentDynamicRange,
        data.makernotes.fuji.AutoDynamicRange,
    );

    crate::optical::RawOpticalMeta {
        is_raw: true,
        camera_make,
        camera_model,
        lens_make,
        lens_model,
        lens_id,
        focal_mm,
        focal_35mm,
        aperture,
        focus_distance_m,
        iso,
        min_focal_mm,
        max_focal_mm,
        max_aperture,
        cam_xyz,
        withheld_exposure_ev,
        sensor_crop: crate::optical::SensorCropTransform::default(),
        sony_embedded,
        dng_embedded,
    }
}

pub fn develop(path: &Path) -> Result<DevelopedRaw> {
    if crate::rawler_loader::is_dng_path(path) {
        if let Ok(raw) = crate::rawler_loader::develop_via_rawler(path) {
            return Ok(raw);
        }
        return develop_libraw(path);
    }
    match develop_libraw(path) {
        Ok(raw) => Ok(raw),
        Err(libraw_err) => crate::rawler_loader::develop_via_rawler(path).with_context(|| {
            format!("both LibRaw ({libraw_err:#}) and Rawler failed for {}", path.display())
        }),
    }
}

fn develop_libraw(path: &Path) -> Result<DevelopedRaw> {
    (|| {
        let handle = RawHandle::open(path, |raw| {
            let params = &mut raw.params;
            params.use_camera_wb = 0; // fixed daylight reference; Kelvin is applied in the shader
            params.use_camera_matrix = 3;
            params.output_bps = 16;
            params.output_color = 1; // sRGB primaries
            params.user_qual = 3; // AHD demosaic
            params.no_auto_bright = 1;
            params.highlight = 2; // Blend partially saturated channels toward neutral white
            params.gamm[0] = 1.0;
            params.gamm[1] = 1.0;
        })?;
        let data = handle.0;
        unsafe {
            let color = &(*data).color;
            let cam_xyz = color.cam_xyz;
            let as_shot_wb = estimate_as_shot_wb(
                color.cam_mul,
                color.pre_mul,
                color.rgb_cam,
                cam_xyz,
                color.as_shot_wb_applied != 0,
            );
            let mut optical = extract_raw_optical_meta(&*data, path);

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
            let img_ref = &*img;
            if img_ref.bits != 16 || img_ref.colors != 3 {
                let (bits, colors) = (img_ref.bits, img_ref.colors);
                ffi::libraw_dcraw_clear_mem(img);
                bail!(
                    "unexpected mem_image format: bits={bits} colors={colors}"
                );
            }
            let n = img_ref.data_size as usize / 2;
            let rgb16 = std::slice::from_raw_parts(img_ref.data.as_ptr() as *const u16, n).to_vec();
            let width = img_ref.width as u32;
            let height = img_ref.height as u32;
            ffi::libraw_dcraw_clear_mem(img);
            let make = c_str(&(*data).idata.make);
            let model = c_str(&(*data).idata.model);
            let rc = (*data).color.rgb_cam;
            let rgb_cam = [
                [rc[0][0], rc[0][1], rc[0][2]],
                [rc[1][0], rc[1][1], rc[1][2]],
                [rc[2][0], rc[2][1], rc[2][2]],
            ];
            optical.sensor_crop = crate::optical::SensorCropTransform::identity(width, height);
            Ok(DevelopedRaw {
                width,
                height,
                rgb16,
                make,
                model,
                as_shot_wb,
                rgb_cam,
                cam_xyz,
                optical: Some(optical),
            })
        }
    })()
    .with_context(|| format!("LibRaw develop failed: {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        pub(super) static RAW_CLOSE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    fn closed_handles() -> usize {
        RAW_CLOSE_COUNT.with(|count| count.get())
    }

    fn set_cfa(idata: &mut ffi::libraw_iparams_t, cfa: [[u8; 2]; 2]) {
        idata.raw_count = 1;
        idata.colors = 3;
        for (c, &description) in b"RGBG".iter().enumerate() {
            idata.cdesc[c] = description as std::ffi::c_char;
        }
        idata.filters = 0;
        for y in 0..8 {
            for x in 0..2 {
                idata.filters |= (cfa[y % 2][x] as u32) << ((y * 2 + x) * 2);
            }
        }
    }

    fn synthetic_bayer(samples: &mut [u16; 32]) -> Box<ffi::libraw_rawdata_t> {
        let mut raw = Box::new(ffi::libraw_rawdata_t::default());
        raw.raw_image = samples.as_mut_ptr();
        raw.raw_alloc = raw.raw_image.cast();
        raw.sizes.raw_width = 6;
        raw.sizes.raw_height = 4;
        raw.sizes.width = 2;
        raw.sizes.height = 2;
        raw.sizes.left_margin = 1;
        raw.sizes.top_margin = 1;
        raw.sizes.raw_pitch = 16;
        set_cfa(&mut raw.iparams, [[0, 1], [3, 2]]);
        raw.color.black = 10;
        raw.color.cblack[..10].copy_from_slice(&[1, 2, 3, 4, 2, 2, 5, 6, 7, 8]);
        raw.color.maximum = 1023;
        raw.color.pre_mul = [2.0, 1.0, 1.5, 0.0];
        raw.color.rgb_cam = identity_rgb_cam();
        raw
    }

    #[test]
    fn fuji_withheld_exposure_ev_handles_dr_modes_unset_and_dng() {
        assert_eq!(fuji_withheld_exposure_ev(0, 100, 400), 0.0);
        assert_eq!(fuji_withheld_exposure_ev(0, 200, 100), 1.0);
        assert_eq!(fuji_withheld_exposure_ev(0, 400, 100), 2.0);
        assert_eq!(fuji_withheld_exposure_ev(0, 0xffff, 200), 1.0);
        assert_eq!(fuji_withheld_exposure_ev(0, 0xffff, 400), 2.0);
        assert_eq!(fuji_withheld_exposure_ev(0, 0xffff, 0xffff), 0.0);
        assert_eq!(fuji_withheld_exposure_ev(1_400_000, 400, 400), 0.0);
    }

    #[test]
    fn bayer_copy_preserves_active_origin_padding_and_calibration() {
        let mut samples = std::array::from_fn(|i| i as u16);
        let raw = synthetic_bayer(&mut samples);
        let owned = unsafe { copy_unpacked_bayer(&raw) }.unwrap();
        assert_eq!(owned.samples, [9, 10, 17, 18]);
        assert_eq!((owned.width, owned.height, owned.raw_pitch), (2, 2, 16));
        assert_eq!(owned.cfa_channels, [[0, 1], [3, 2]]);
        assert_eq!(owned.rggb_offsets, [[0, 0], [1, 0], [0, 1], [1, 1]]);
        assert_eq!(owned.black, 10);
        assert_eq!(owned.channel_black, [1, 2, 3, 4]);
        assert_eq!(owned.black_pattern, [5, 6, 7, 8]);
        assert_eq!((owned.black_pattern_width, owned.black_pattern_height), (2, 2));
        assert_eq!(owned.white_level, 1023);
        assert_eq!(owned.daylight_wb, [2.0, 1.0, 1.5, 0.0]);
        assert_eq!(owned.camera_wb, [0.0; 4]);
        samples.fill(0);
        assert_eq!(owned.samples, [9, 10, 17, 18]);
    }

    #[test]
    fn bayer_cfa_accepts_four_parities_and_rejects_unsupported_sensors() {
        let mut idata = ffi::libraw_iparams_t::default();
        for (cfa, r, b) in [
            ([[0, 1], [3, 2]], [0, 0], [1, 1]),
            ([[1, 0], [2, 3]], [1, 0], [0, 1]),
            ([[3, 2], [0, 1]], [0, 1], [1, 0]),
            ([[2, 3], [1, 0]], [1, 1], [0, 0]),
            ([[0, 1], [1, 2]], [0, 0], [1, 1]),
        ] {
            set_cfa(&mut idata, cfa);
            let (channels, offsets) = bayer_cfa(&idata).unwrap();
            assert_eq!(channels, cfa);
            assert_eq!(offsets, [r, [1 - r[0], r[1]], [1 - b[0], b[1]], b]);
        }
        for mutate in [
            (|i: &mut ffi::libraw_iparams_t| i.raw_count = 0) as fn(&mut ffi::libraw_iparams_t),
            |i| i.filters = 9,
            |i| i.filters = 0,
            |i| i.is_foveon = 1,
            |i| i.colors = 4,
            |i| i.cdesc[3] = b'X' as _,
            |i| i.filters ^= 1 << 8,
        ] {
            set_cfa(&mut idata, [[0, 1], [3, 2]]);
            idata.is_foveon = 0;
            mutate(&mut idata);
            assert!(bayer_cfa(&idata).is_err());
        }
        for cfa in [[[0, 0], [1, 2]], [[0, 2], [1, 3]], [[1, 1], [1, 2]]] {
            set_cfa(&mut idata, cfa);
            assert!(bayer_cfa(&idata).is_err());
        }
    }

    #[test]
    fn bayer_layout_checks_dimensions_pitch_bounds_orientation_and_limit() {
        let valid = ffi::libraw_image_sizes_t {
            raw_width: 6, raw_height: 4, width: 2, height: 2,
            left_margin: 1, top_margin: 1, raw_pitch: 16,
            ..Default::default()
        };
        assert_eq!(bayer_layout(&valid).unwrap(), (8, 4));
        for mutate in [
            (|s: &mut ffi::libraw_image_sizes_t| s.width = 0) as fn(&mut ffi::libraw_image_sizes_t),
            |s| s.height = 0,
            |s| s.raw_width = 0,
            |s| s.raw_height = 0,
            |s| s.width = 3,
            |s| s.height = 3,
            |s| s.left_margin = 5,
            |s| s.top_margin = 3,
            |s| s.raw_pitch = 11,
            |s| s.raw_pitch = 10,
            |s| s.flip = -1,
            |s| s.flip = 8,
            |s| s.raw_pitch = u32::MAX - 1,
            |s| { s.raw_width = u16::MAX; s.raw_height = u16::MAX;
                s.width = u16::MAX - 1; s.height = u16::MAX - 1;
                s.left_margin = 0; s.top_margin = 0; s.raw_pitch = u16::MAX as u32 * 2; },
        ] {
            let mut sizes = valid;
            mutate(&mut sizes);
            assert!(bayer_layout(&sizes).is_err(), "accepted invalid sizes: {sizes:?}");
        }
        let mut at_limit = valid;
        at_limit.raw_pitch = (MAX_BAYER_RAW_BYTES / valid.raw_height as usize) as u32;
        assert!(bayer_layout(&at_limit).is_ok());
        at_limit.raw_pitch += 2;
        assert!(bayer_layout(&at_limit).is_err());
    }

    #[test]
    fn bayer_copy_rejects_invalid_planes_and_metadata_before_reading_samples() {
        for (mutate, expected) in [
            ((|r: &mut ffi::libraw_rawdata_t| r.raw_image = std::ptr::null_mut()) as fn(&mut ffi::libraw_rawdata_t), "missing owned"),
            (|r| r.raw_alloc = std::ptr::null_mut(), "missing owned"),
            (|r| r.raw_image = std::ptr::dangling_mut::<u8>().cast(), "alignment"),
            (|r| r.float_image = std::ptr::dangling_mut(), "floating-point"),
            (|r| r.float3_image = std::ptr::dangling_mut(), "floating-point"),
            (|r| r.float4_image = std::ptr::dangling_mut(), "floating-point"),
            (|r| r.color3_image = std::ptr::dangling_mut(), "multi-plane"),
            (|r| r.color4_image = std::ptr::dangling_mut(), "multi-plane"),
            (|r| r.ioparams.fuji_width = 1, "nonrectangular"),
            (|r| r.ph1_cblack = std::ptr::dangling_mut(), "specialized"),
            (|r| r.ph1_rblack = std::ptr::dangling_mut(), "specialized"),
            (|r| r.color.cblack[4] = 0, "pattern dimensions"),
            (|r| r.color.cblack[4] = u32::MAX, "pattern"),
            (|r| r.color.cblack[5] = u32::MAX, "pattern"),
            (|r| r.color.maximum = 0, "white level"),
            (|r| r.color.maximum = 65536, "white level"),
            (|r| r.color.black = u32::MAX, "black/white"),
            (|r| r.color.cblack[3] = 1005, "black/white"),
            (|r| r.color.cblack[6] = u32::MAX, "black/white"),
            (|r| r.color.pre_mul[0] = 0.0, "daylight WB"),
            (|r| r.color.pre_mul[1] = 0.0, "daylight WB"),
            (|r| r.color.pre_mul[3] = -1.0, "color metadata"),
            (|r| r.color.pre_mul[3] = f32::NAN, "color metadata"),
            (|r| r.color.cam_mul[0] = f32::INFINITY, "color metadata"),
            (|r| r.color.cam_mul[2] = -1.0, "color metadata"),
            (|r| r.color.rgb_cam[0][0] = f32::NAN, "color metadata"),
            (|r| r.color.rgb_cam[1] = [0.0; 4], "color metadata"),
        ] {
            let mut samples = [0u16; 32];
            let mut raw = synthetic_bayer(&mut samples);
            mutate(&mut raw);
            let err = unsafe { copy_unpacked_bayer(&raw) }.unwrap_err();
            assert!(err.to_string().contains(expected), "{err}, expected {expected}");
        }
    }

    #[test]
    fn bayer_handle_closes_on_errors_and_unwind() {
        let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("missing-bayer-fixture.arw");
        assert!(!missing.exists());
        let before = closed_handles();
        let err = acquire_bayer(&missing).unwrap_err();
        assert!(format!("{err:#}").contains("libraw_open_file"));
        assert_eq!(closed_handles(), before + 1);
        assert!(acquire_bayer(Path::new("nul\0path")).is_err());
        assert_eq!(closed_handles(), before + 1, "invalid CString creates no handle");
        let unpack_error = (|| -> Result<()> {
            unsafe {
                let ptr = ffi::libraw_init(0);
                assert!(!ptr.is_null());
                let _handle = RawHandle(ptr);
                let ret = ffi::libraw_unpack(ptr);
                assert_ne!(ret, 0);
                bail!("libraw_unpack: {}", err_str(ret));
            }
        })();
        assert!(unpack_error.is_err());
        assert_eq!(closed_handles(), before + 2);
        let unwind = std::panic::catch_unwind(|| unsafe {
            let ptr = ffi::libraw_init(0);
            assert!(!ptr.is_null());
            let _handle = RawHandle(ptr);
            panic!("exercise Bayer handle unwind");
        });
        assert!(unwind.is_err());
        assert_eq!(closed_handles(), before + 3);
    }

    fn bayer_fixture() -> Option<std::path::PathBuf> {
        let Some(path) = std::env::var_os("PM_BAYER_RAW_FIXTURE") else {
            eprintln!("SKIP real Bayer fixture: set PM_BAYER_RAW_FIXTURE to a Sony ARW");
            return None;
        };
        let path = std::path::PathBuf::from(path);
        assert!(path.is_file(), "PM_BAYER_RAW_FIXTURE does not exist: {}", path.display());
        Some(path)
    }

    #[test]
    fn bayer_fixture_matches_independent_libraw_unpack() {
        let Some(path) = bayer_fixture() else { return; };
        unsafe {
            let ptr = ffi::libraw_init(0);
            assert!(!ptr.is_null());
            let direct = RawHandle(ptr);
            (*ptr).rawparams.use_rawspeed = 0;
            (*ptr).rawparams.use_dngsdk = 0;
            let cpath = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
            assert_eq!(ffi::libraw_open_file(ptr, cpath.as_ptr()), 0);
            assert_eq!(ffi::libraw_unpack(ptr), 0);
            let raw = &(*ptr).rawdata;
            let s = &raw.sizes;
            eprintln!("fixture {} {}: active {}x{}, sensor {}x{}, margins {},{}, pitch {}, filters {:#x}, black {}, cblack {:?}, maximum {}, pre_mul {:?}, cam_mul {:?}, flip {}",
                c_str(&raw.iparams.make), c_str(&raw.iparams.model), s.width, s.height,
                s.raw_width, s.raw_height, s.left_margin, s.top_margin, s.raw_pitch,
                raw.iparams.filters, raw.color.black, &raw.color.cblack[..6],
                raw.color.maximum, raw.color.pre_mul, raw.color.cam_mul, s.flip);
            let before = closed_handles();
            let owned = acquire_bayer(&path).expect("acquire real integer Bayer fixture");
            assert_eq!(closed_handles(), before + 1, "acquisition closes its handle before returning");
            assert_eq!((owned.width, owned.height), (s.width as u32, s.height as u32));
            assert_eq!((owned.raw_width, owned.raw_height), (s.raw_width as u32, s.raw_height as u32));
            assert_eq!((owned.left_margin, owned.top_margin), (s.left_margin as u32, s.top_margin as u32));
            assert_eq!(owned.raw_pitch, s.raw_pitch);
            assert_eq!(owned.samples.len(), s.width as usize * s.height as usize);
            for (y, row) in owned.samples.chunks_exact(s.width as usize).enumerate() {
                let offset = (y + s.top_margin as usize) * (s.raw_pitch as usize / 2)
                    + s.left_margin as usize;
                let expected = std::slice::from_raw_parts(raw.raw_image.add(offset), s.width as usize);
                assert_eq!(row, expected, "active row {y}");
            }
            assert_eq!(owned.filters, raw.iparams.filters);
            assert_eq!(owned.colors, raw.iparams.colors as u8);
            assert_eq!(owned.cdesc, std::array::from_fn(|c| raw.iparams.cdesc[c] as u8));
            for y in 0..2 {
                for x in 0..2 {
                    assert_eq!(owned.cfa_channels[y][x] as i32, ffi::libraw_COLOR(ptr, y as i32, x as i32));
                }
            }
            let [r, gr, gb, b] = owned.rggb_offsets;
            assert_eq!(owned.cfa_channels[r[1] as usize][r[0] as usize], 0);
            assert_eq!(owned.cfa_channels[b[1] as usize][b[0] as usize], 2);
            assert_eq!(owned.cdesc[owned.cfa_channels[gr[1] as usize][gr[0] as usize] as usize], b'G');
            assert_eq!(owned.cdesc[owned.cfa_channels[gb[1] as usize][gb[0] as usize] as usize], b'G');
            assert_eq!((r[1], b[1]), (gr[1], gb[1]));
            assert_eq!(owned.black, raw.color.black);
            assert_eq!(owned.channel_black, raw.color.cblack[..4]);
            assert_eq!((owned.black_pattern_height, owned.black_pattern_width), (raw.color.cblack[4], raw.color.cblack[5]));
            let pattern_len = (raw.color.cblack[4] * raw.color.cblack[5]) as usize;
            assert_eq!(owned.black_pattern, raw.color.cblack[6..6 + pattern_len]);
            assert_eq!(owned.white_level, raw.color.maximum);
            assert_eq!(owned.daylight_wb, raw.color.pre_mul);
            assert_eq!(owned.camera_wb, raw.color.cam_mul);
            assert_eq!(owned.rgb_cam, raw.color.rgb_cam);
            assert_eq!(owned.orientation, s.flip);
            assert_eq!(owned.make, c_str(&raw.iparams.make));
            assert_eq!(owned.model, c_str(&raw.iparams.model));
            let saved = owned.samples.clone();
            drop(direct);
            assert_eq!(owned.samples, saved, "owned pixels survive LibRaw close");
        }
    }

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
        assert!((xy[0] - 0.325293).abs() < 0.0001, "{xy:?}");
        assert!((xy[1] - 0.344992).abs() < 0.0001, "{xy:?}");
        let wb = solve_kelvin_tint(xy).expect("bounded Kelvin/tint");
        assert!((wb.kelvin - 5769.0).abs() <= 30.0, "{wb:?}");
        assert!((wb.tint - 5.63).abs() <= 1.5, "{wb:?}");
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
