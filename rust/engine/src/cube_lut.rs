//! Standard `.cube` 3D LUT & HaldCLUT PNG parser, multi-color-space evaluator, and GPU packing helper.
//!
//! Supports:
//! - Industry-standard Adobe/Resolve `.cube` 3D LUT files (`LUT_3D_SIZE`, `DOMAIN_MIN`, `DOMAIN_MAX`, `TITLE`, comments)
//! - Standard HaldCLUT PNG files (8-bit and 16-bit RGB/RGBA, levels `4..=16`, e.g. `512×512 = 64³` and `1728×1728 -> 65³`)
//! - Multi-color-space external LUT evaluation (`Srgb`, `Linear`, `ProPhotoRgb`, `SLog3`, `ArriLogC3`)
//! - Exact 6-tetrahedra interpolation matching `s7_color_finish.wgsl` and `local_pro_grading.wgsl`

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};

/// Minimum and maximum supported 3D cube edge lengths (`2^3..=65^3`).
pub const MIN_LUT_SIZE: u32 = 2;
pub const MAX_LUT_SIZE: u32 = 65;

/// Supported HaldCLUT PNG level range (`level 4 = 64×64 = 16³` through `level 16 = 4096×4096 = 256³`).
pub const MIN_HALD_LEVEL: u32 = 4;
pub const MAX_HALD_LEVEL: u32 = 16;

/// Largest external HaldCLUT PNG accepted (128 MiB).
pub const MAX_HALD_PNG_BYTES: usize = 128 << 20;

const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Input color space / transfer curve expected by an external 3D LUT (`.cube` or HaldCLUT PNG).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum LutInputColorSpace {
    /// Standard display-encoded sRGB / Rec.709 (default for built-in spectral film LUTs & most photo `.cube`s).
    #[default]
    Srgb = 0,
    /// Linear sRGB / Rec.709 `[0, 1]` round-trip (`linear -> LUT -> linear -> sRGB`).
    Linear = 1,
    /// ROMM RGB / ProPhoto RGB (D50, gamma 1.8) round-trip (ISO 22028-2 wide-gamut `.cube` LUTs).
    ProPhotoRgb = 2,
    /// Sony S-Log3 / S-Gamut3.Cine input -> display Rec.709 / sRGB output.
    SLog3 = 3,
    /// ARRI LogC3 (EI 800) / ARRI Wide Gamut 3 input -> display Rec.709 / sRGB output.
    ArriLogC3 = 4,
}

impl LutInputColorSpace {
    pub const ALL: [Self; 5] = [
        Self::Srgb,
        Self::Linear,
        Self::ProPhotoRgb,
        Self::SLog3,
        Self::ArriLogC3,
    ];

    #[inline]
    pub fn from_code(code: u32) -> Self {
        match code {
            1 => Self::Linear,
            2 => Self::ProPhotoRgb,
            3 => Self::SLog3,
            4 => Self::ArriLogC3,
            _ => Self::Srgb,
        }
    }

    #[inline]
    pub fn from_f32(value: f32) -> Self {
        if !value.is_finite() {
            return Self::Srgb;
        }
        Self::from_code(value.round().clamp(0.0, 4.0) as u32)
    }

    #[inline]
    pub const fn as_u32(self) -> u32 {
        self as u8 as u32
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        self as u8 as f32
    }

    #[inline]
    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB (标准)",
            Self::Linear => "线性 sRGB (Linear)",
            Self::ProPhotoRgb => "ProPhoto RGB (γ1.8)",
            Self::SLog3 => "Sony S-Log3 (S-Gamut3.Cine)",
            Self::ArriLogC3 => "ARRI LogC3 (AWG3)",
        }
    }

    #[inline]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Srgb => "sRGB (Standard)",
            Self::Linear => "Linear sRGB",
            Self::ProPhotoRgb => "ProPhoto RGB (γ1.8)",
            Self::SLog3 => "Sony S-Log3 (S-Gamut3.Cine)",
            Self::ArriLogC3 => "ARRI LogC3 (AWG3)",
        }
    }
}

/// Linear sRGB (D65) -> Linear ProPhoto RGB (D50, Bradford-adapted).
const SRGB_TO_PROPHOTO: [[f32; 3]; 3] = [
    [0.5293458, 0.3300728, 0.1405813],
    [0.0983744, 0.8734610, 0.0281647],
    [0.0168832, 0.1176725, 0.8654443],
];

/// Linear ProPhoto RGB (D50) -> Linear sRGB (D65, Bradford-adapted).
const PROPHOTO_TO_SRGB: [[f32; 3]; 3] = [
    [2.0340758, -0.7273341, -0.3067418],
    [-0.2288131, 1.2317301, -0.0029169],
    [-0.0085698, -0.1532866, 1.1618564],
];

/// Linear sRGB (D65) -> Linear Sony S-Gamut3.Cine (D65).
const SRGB_TO_SGAMUT3CINE: [[f32; 3]; 3] = [
    [0.6456795, 0.2591145, 0.0952060],
    [0.0875300, 0.7596996, 0.1527704],
    [0.0369574, 0.1292809, 0.8337617],
];

/// Linear sRGB (D65) -> Linear ARRI Wide Gamut 3 (D65).
const SRGB_TO_AWG3: [[f32; 3]; 3] = [
    [0.6313210, 0.2708007, 0.0978783],
    [0.0368199, 0.7930370, 0.1701431],
    [0.0173697, 0.1487892, 0.8338411],
];

#[inline]
fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn srgb_decode_ch(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn srgb_encode_ch(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// ISO 22028-2 ROMM RGB / ProPhoto RGB gamma-1.8 transfer encoding.
#[inline]
fn prophoto_encode_ch(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x < (1.0 / 512.0) {
        16.0 * x
    } else {
        x.powf(1.0 / 1.8)
    }
}

/// ISO 22028-2 ROMM RGB / ProPhoto RGB gamma-1.8 transfer decoding.
#[inline]
fn prophoto_decode_ch(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x < (16.0 / 512.0) {
        x / 16.0
    } else {
        x.powf(1.8)
    }
}

/// Sony S-Log3 OETF (linear reflectance -> 10-bit normalized `[0, 1]`).
#[inline]
fn slog3_encode_ch(v: f32) -> f32 {
    let x = v.max(0.0);
    let out = if x >= 0.01125 {
        (420.0 + ((x + 0.01) / 0.19).log10() * 261.5) / 1023.0
    } else {
        (x * (171.2102946929 - 95.0) / 0.01125 + 95.0) / 1023.0
    };
    out.clamp(0.0, 1.0)
}

/// ARRI LogC3 (EI 800, V3) OETF (linear scene reflectance -> `[0, 1]`).
#[inline]
fn logc3_encode_ch(v: f32) -> f32 {
    let x = v.max(0.0);
    let out = if x > 0.010591 {
        0.247190 * (5.555556 * x + 0.052272).log10() + 0.385537
    } else {
        5.367655 * x + 0.092809
    };
    out.clamp(0.0, 1.0)
}

#[inline]
fn linear_to_oklab_cpu(v: [f32; 3]) -> [f32; 3] {
    let l = 0.41217646 * v[0] + 0.53627396 * v[1] + 0.051440373 * v[2];
    let m = 0.21190920 * v[0] + 0.68071789 * v[1] + 0.10739984 * v[2];
    let s = 0.08834481 * v[0] + 0.28185397 * v[1] + 0.63028091 * v[2];
    let l_ = l.signum() * l.abs().cbrt();
    let m_ = m.signum() * m.abs().cbrt();
    let s_ = s.signum() * s.abs().cbrt();
    [
        0.21045426 * l_ + 0.79361779 * m_ - 0.004072047 * s_,
        1.9779985 * l_ - 2.4285922 * m_ + 0.45059371 * s_,
        0.025904037 * l_ + 0.78277177 * m_ - 0.80867577 * s_,
    ]
}

#[inline]
fn oklab_to_linear_raw_cpu(v: [f32; 3]) -> [f32; 3] {
    let l_ = v[0] + 0.39633778 * v[1] + 0.21580376 * v[2];
    let m_ = v[0] - 0.10556135 * v[1] - 0.063854173 * v[2];
    let s_ = v[0] - 0.089484185 * v[1] - 1.2914855 * v[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    [
        4.0771866 * l - 3.3076224 * m + 0.23085919 * s,
        -1.2685765 * l + 2.6096871 * m - 0.34115574 * s,
        -0.004196543 * l - 0.70339966 * m + 1.7067961 * s,
    ]
}

#[inline]
fn fit_linear_srgb_gamut_cpu(lin: [f32; 3]) -> [f32; 3] {
    // Keep ProPhoto .cube export aligned with S7's oklab_to_srgb_gamut.
    // Its second pass changes lightness as well as chroma for out-of-gamut
    // colors. A constant-lightness projection gives different baked colors.
    let in_gamut = |rgb: [f32; 3]| rgb.iter().all(|&c| (0.0..=1.0).contains(&c));
    if in_gamut(lin) {
        return lin;
    }
    let ok = linear_to_oklab_cpu(lin);
    let raw = oklab_to_linear_raw_cpu(ok);
    if in_gamut(raw) {
        return raw;
    }
    let l = ok[0].clamp(0.0, 1.0);
    if l <= 0.0 {
        return [0.0; 3];
    }
    if l >= 1.0 {
        return [1.0; 3];
    }
    let chroma = (ok[1] * ok[1] + ok[2] * ok[2]).sqrt();
    if chroma <= 1e-6 {
        return [l * l * l; 3];
    }
    let project = |anchor: f32, t: f32| {
        oklab_to_linear_raw_cpu([anchor + (l - anchor) * t, ok[1] * t, ok[2] * t])
    };
    let limit = |anchor| {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if in_gamut(project(anchor, mid)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let overshoot = chroma * (1.0 - limit(l));
    let pull = 0.35 * (overshoot / (overshoot + 0.12));
    let anchor = l + (0.5 - l) * pull;
    project(anchor, limit(anchor)).map(|v| v.clamp(0.0, 1.0))
}

fn sample_grid_tetrahedral(
    grid: &[[f32; 3]],
    n: usize,
    domain_min: [f32; 3],
    domain_max: [f32; 3],
    rgb: [f32; 3],
) -> [f32; 3] {
    let max_idx = (n - 1) as f32;
    let norm = [0usize, 1, 2].map(|c| {
        let span = (domain_max[c] - domain_min[c]).max(1e-6);
        ((rgb[c] - domain_min[c]) / span).clamp(0.0, 1.0) * max_idx
    });

    let r0 = (norm[0].floor() as usize).min(n - 1);
    let g0 = (norm[1].floor() as usize).min(n - 1);
    let b0 = (norm[2].floor() as usize).min(n - 1);
    let r1 = (r0 + 1).min(n - 1);
    let g1 = (g0 + 1).min(n - 1);
    let b1 = (b0 + 1).min(n - 1);

    let fr = norm[0] - r0 as f32;
    let fg = norm[1] - g0 as f32;
    let fb = norm[2] - b0 as f32;

    let at = |r: usize, g: usize, b: usize| -> [f32; 3] { grid[r + (g + b * n) * n] };

    let c000 = at(r0, g0, b0);
    let c111 = at(r1, g1, b1);

    let (c_a, c_b, wa, wb, wc) = if fr >= fg {
        if fg >= fb {
            (at(r1, g0, b0), at(r1, g1, b0), fr - fg, fg - fb, fb)
        } else if fr >= fb {
            (at(r1, g0, b0), at(r1, g0, b1), fr - fb, fb - fg, fg)
        } else {
            (at(r0, g0, b1), at(r1, g0, b1), fb - fr, fr - fg, fg)
        }
    } else if fb > fg {
        (at(r0, g0, b1), at(r0, g1, b1), fb - fg, fg - fr, fr)
    } else if fb > fr {
        (at(r0, g1, b0), at(r0, g1, b1), fg - fb, fb - fr, fr)
    } else {
        (at(r0, g1, b0), at(r1, g1, b0), fg - fr, fr - fb, fb)
    };

    let w0 = 1.0 - wa - wb - wc;
    [0usize, 1, 2].map(|ch| {
        (c000[ch] * w0 + c_a[ch] * wa + c_b[ch] * wb + c111[ch] * wc).clamp(0.0, 1.0)
    })
}

/// Parsed 3D color lookup table stored in standard R-fastest order (`r + g * N + b * N * N`).
#[derive(Clone, Debug, PartialEq)]
pub struct CubeLut3D {
    pub title: String,
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Packed RGBA32F texels (`[r, g, b, 1.0]`) ready for 16-byte-aligned GPU storage upload.
    pub data: Vec<[f32; 4]>,
}

impl CubeLut3D {
    /// Load and parse either a standard `.cube` 3D LUT or a HaldCLUT `.png` from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let is_png_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("png"));
        if is_png_ext {
            return Self::from_hald_png_file(path);
        }
        let bytes = std::fs::read(path)
            .with_context(|| format!("read 3D LUT file {}", path.display()))?;
        if bytes.starts_with(PNG_MAGIC) {
            let title = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("HaldCLUT");
            return Self::from_hald_png_bytes(&bytes, title)
                .with_context(|| format!("decode HaldCLUT PNG {}", path.display()));
        }
        let text = String::from_utf8(bytes)
            .with_context(|| format!("3D LUT file {} is not valid UTF-8 .cube text", path.display()))?;
        Self::parse(&text).with_context(|| format!("parse 3D LUT file {}", path.display()))
    }

    /// Load and decode a RawTherapee / G'MIC / ImageMagick standard HaldCLUT PNG (levels `4..=16`).
    pub fn from_hald_png_file(path: &Path) -> Result<Self> {
        let meta = std::fs::metadata(path)
            .with_context(|| format!("stat HaldCLUT PNG {}", path.display()))?;
        ensure!(
            meta.len() as usize <= MAX_HALD_PNG_BYTES,
            "HaldCLUT PNG {} exceeds 128 MiB limit",
            path.display()
        );
        let bytes = std::fs::read(path)
            .with_context(|| format!("read HaldCLUT PNG {}", path.display()))?;
        let title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("HaldCLUT");
        Self::from_hald_png_bytes(&bytes, title)
            .with_context(|| format!("decode HaldCLUT PNG {}", path.display()))
    }

    /// Decode an 8-bit or 16-bit HaldCLUT PNG (`L^3 × L^3` for `L in 4..=16`) into a `CubeLut3D`.
    ///
    /// Levels `4..=8` (`16³..=64³`) are preserved natively with zero resampling;
    /// higher levels (`9..=16`, e.g. level 12 `1728×1728 = 144³`) are cleanly subsampled
    /// onto `65³` (`MAX_LUT_SIZE`) via exact 6-tetrahedra interpolation.
    pub fn from_hald_png_bytes(bytes: &[u8], title: impl Into<String>) -> Result<Self> {
        Self::from_hald_png_bytes_max_edge(bytes, title, MAX_LUT_SIZE)
    }

    /// Decode a HaldCLUT PNG, subsampling via 6-tetrahedra interpolation when native edge `L^2 > max_edge`.
    pub fn from_hald_png_bytes_max_edge(
        bytes: &[u8],
        title: impl Into<String>,
        max_edge: u32,
    ) -> Result<Self> {
        ensure!(
            bytes.len() <= MAX_HALD_PNG_BYTES,
            "HaldCLUT PNG exceeds 128 MiB limit"
        );
        ensure!(
            (MIN_LUT_SIZE..=MAX_LUT_SIZE).contains(&max_edge),
            "target LUT max_edge {max_edge} out of range {MIN_LUT_SIZE}..={MAX_LUT_SIZE}"
        );
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
            .context("decode PNG image")?;
        let w = img.width();
        let h = img.height();
        ensure!(
            w == h,
            "HaldCLUT PNG must be square (got {w}×{h}; expected L³×L³ such as 512×512 or 1728×1728)"
        );
        let level = (MIN_HALD_LEVEL..=MAX_HALD_LEVEL)
            .find(|&l| l * l * l == w)
            .with_context(|| {
                format!(
                    "PNG size {w}×{h} is not a standard HaldCLUT (supported levels {MIN_HALD_LEVEL}..={MAX_HALD_LEVEL}: 64×64 .. 4096×4096, e.g. level 8 = 512×512 or level 12 = 1728×1728)"
                )
            })?;
        let native_edge = level * level;
        let total = (native_edge as usize) * (native_edge as usize) * (native_edge as usize);
        let mut grid = Vec::with_capacity(total);
        match img {
            image::DynamicImage::ImageRgb16(rgb16) => {
                for p in rgb16.pixels() {
                    grid.push([
                        p[0] as f32 / 65535.0,
                        p[1] as f32 / 65535.0,
                        p[2] as f32 / 65535.0,
                    ]);
                }
            }
            image::DynamicImage::ImageRgba16(rgba16) => {
                for p in rgba16.pixels() {
                    grid.push([
                        p[0] as f32 / 65535.0,
                        p[1] as f32 / 65535.0,
                        p[2] as f32 / 65535.0,
                    ]);
                }
            }
            other => {
                let rgb8 = other.to_rgb8();
                for p in rgb8.pixels() {
                    grid.push([
                        p[0] as f32 / 255.0,
                        p[1] as f32 / 255.0,
                        p[2] as f32 / 255.0,
                    ]);
                }
            }
        }
        ensure!(
            grid.len() == total,
            "HaldCLUT pixel count mismatch: expected {total}, got {}",
            grid.len()
        );

        let title = title.into();
        if native_edge <= max_edge {
            let data = grid
                .into_iter()
                .map(|[r, g, b]| [r, g, b, 1.0])
                .collect();
            return Ok(Self {
                title,
                size: native_edge,
                domain_min: [0.0; 3],
                domain_max: [1.0; 3],
                data,
            });
        }

        let dst_n = max_edge as usize;
        let denom = (max_edge - 1) as f32;
        let src_n = native_edge as usize;
        let mut data = Vec::with_capacity(dst_n * dst_n * dst_n);
        for b in 0..dst_n {
            let bf = b as f32 / denom;
            for g in 0..dst_n {
                let gf = g as f32 / denom;
                for r in 0..dst_n {
                    let rf = r as f32 / denom;
                    let out = sample_grid_tetrahedral(&grid, src_n, [0.0; 3], [1.0; 3], [rf, gf, bf]);
                    data.push([out[0], out[1], out[2], 1.0]);
                }
            }
        }
        Ok(Self {
            title,
            size: max_edge,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data,
        })
    }

    /// Parse standard `.cube` 3D LUT text (`LUT_3D_SIZE`, optional `TITLE`/`DOMAIN_MIN`/`DOMAIN_MAX`).
    pub fn parse(text: &str) -> Result<Self> {
        let mut title = String::new();
        let mut size: Option<u32> = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut data: Vec<[f32; 4]> = Vec::new();

        for (line_no, raw_line) in text.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(first) = parts.next() else {
                continue;
            };
            match first {
                "TITLE" => {
                    let rest = line["TITLE".len()..].trim();
                    title = rest.trim_matches('"').to_string();
                }
                "LUT_3D_SIZE" => {
                    let n_str = parts
                        .next()
                        .with_context(|| format!("line {}: missing LUT_3D_SIZE value", line_no + 1))?;
                    let n: u32 = n_str
                        .parse()
                        .with_context(|| format!("line {}: invalid LUT_3D_SIZE '{n_str}'", line_no + 1))?;
                    ensure!(
                        (MIN_LUT_SIZE..=MAX_LUT_SIZE).contains(&n),
                        "LUT_3D_SIZE {n} out of supported range {MIN_LUT_SIZE}..={MAX_LUT_SIZE}"
                    );
                    size = Some(n);
                    let total = (n as usize) * (n as usize) * (n as usize);
                    data.reserve(total);
                }
                "LUT_1D_SIZE" => {
                    bail!("line {}: 1D .cube LUTs are not supported for 3D local LUT grading", line_no + 1);
                }
                "DOMAIN_MIN" => {
                    domain_min = parse_triple(&mut parts, line_no + 1, "DOMAIN_MIN")?;
                }
                "DOMAIN_MAX" => {
                    domain_max = parse_triple(&mut parts, line_no + 1, "DOMAIN_MAX")?;
                }
                "LUT_3D_INPUT_RANGE" => {
                    // Optional Resolve extension; ignore cleanly if present.
                }
                _ => {
                    let r: f32 = first
                        .parse()
                        .with_context(|| format!("line {}: unexpected token '{first}'", line_no + 1))?;
                    let g_str = parts
                        .next()
                        .with_context(|| format!("line {}: incomplete RGB triple", line_no + 1))?;
                    let b_str = parts
                        .next()
                        .with_context(|| format!("line {}: incomplete RGB triple", line_no + 1))?;
                    let g: f32 = g_str
                        .parse()
                        .with_context(|| format!("line {}: invalid green '{g_str}'", line_no + 1))?;
                    let b: f32 = b_str
                        .parse()
                        .with_context(|| format!("line {}: invalid blue '{b_str}'", line_no + 1))?;
                    ensure!(
                        r.is_finite() && g.is_finite() && b.is_finite(),
                        "line {}: non-finite LUT RGB entry",
                        line_no + 1
                    );
                    data.push([r, g, b, 1.0]);
                }
            }
        }

        let size = size.context(".cube file missing LUT_3D_SIZE header")?;
        for c in 0..3 {
            ensure!(
                domain_min[c].is_finite()
                    && domain_max[c].is_finite()
                    && domain_max[c] > domain_min[c],
                "invalid DOMAIN_MIN/DOMAIN_MAX bounds"
            );
        }
        let expected = (size as usize) * (size as usize) * (size as usize);
        ensure!(
            data.len() == expected,
            ".cube entry count mismatch: expected {expected} ({size}^3), got {}",
            data.len()
        );

        Ok(Self {
            title,
            size,
            domain_min,
            domain_max,
            data,
        })
    }

    /// Generate an analytic identity 3D LUT of edge `size`.
    pub fn identity(size: u32) -> Result<Self> {
        Self::from_fn(size, "Identity", |rgb| rgb)
    }

    /// Generate a procedural 3D LUT by evaluating `transform` on every `[0, 1]^3` lattice point.
    pub fn from_fn(
        size: u32,
        title: impl Into<String>,
        transform: impl Fn([f32; 3]) -> [f32; 3],
    ) -> Result<Self> {
        ensure!(
            (MIN_LUT_SIZE..=MAX_LUT_SIZE).contains(&size),
            "LUT size {size} out of range {MIN_LUT_SIZE}..={MAX_LUT_SIZE}"
        );
        let n = size as usize;
        let denom = (size - 1) as f32;
        let mut data = Vec::with_capacity(n * n * n);
        for b in 0..n {
            let bf = b as f32 / denom;
            for g in 0..n {
                let gf = g as f32 / denom;
                for r in 0..n {
                    let rf = r as f32 / denom;
                    let out = transform([rf, gf, bf]);
                    data.push([
                        out[0].clamp(0.0, 1.0),
                        out[1].clamp(0.0, 1.0),
                        out[2].clamp(0.0, 1.0),
                        1.0,
                    ]);
                }
            }
        }
        Ok(Self {
            title: title.into(),
            size,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data,
        })
    }

    /// Serialize to standard `.cube` text format.
    pub fn to_cube_string(&self) -> String {
        let mut out = String::with_capacity(self.data.len() * 28 + 128);
        if !self.title.is_empty() {
            out.push_str(&format!("TITLE \"{}\"\n", self.title.replace('"', "")));
        }
        out.push_str(&format!("LUT_3D_SIZE {}\n", self.size));
        if self.domain_min != [0.0; 3] || self.domain_max != [1.0; 3] {
            out.push_str(&format!(
                "DOMAIN_MIN {:.6} {:.6} {:.6}\nDOMAIN_MAX {:.6} {:.6} {:.6}\n",
                self.domain_min[0],
                self.domain_min[1],
                self.domain_min[2],
                self.domain_max[0],
                self.domain_max[1],
                self.domain_max[2],
            ));
        }
        for &[r, g, b, _] in &self.data {
            out.push_str(&format!("{r:.6} {g:.6} {b:.6}\n"));
        }
        out
    }

    /// Slice ready for 16-byte aligned `array<vec4f>` GPU upload.
    #[inline]
    pub fn packed_gpu_rgba32f(&self) -> &[[f32; 4]] {
        &self.data
    }

    /// Tightly packed RGB32F slice (`N^3 * 3` floats, R-fastest) for S7 global LUT upload.
    pub fn packed_rgb_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len() * 3);
        for &[r, g, b, _] in &self.data {
            out.push(r);
            out.push(g);
            out.push(b);
        }
        out
    }

    // Blending at the original lattice vertices commutes with interpolation
    // only if S7 never clamps the input domain or the interpolated result.
    fn can_blend_native_grid(&self) -> bool {
        self.domain_min == [0.0; 3]
            && self.domain_max == [1.0; 3]
            && self
                .data
                .iter()
                .all(|p| p[..3].iter().all(|v| (0.0..=1.0).contains(v)))
    }

    /// Bake an sRGB LUT for export and re-import at 100% strength.
    /// For a restricted domain, the LUT clamps outside it but the original
    /// color in S7's mix does not. Sample that mix across the whole sRGB cube.
    pub fn baked_with_strength(&self, strength: f32, title_override: Option<&str>) -> Result<Self> {
        self.baked_for_export(LutInputColorSpace::Srgb, strength, title_override)
    }

    /// Select the desktop export grid. Preserve the native sRGB grid whenever
    /// possible and bake other input spaces to a standard 33³ sRGB cube.
    pub fn baked_for_export(
        &self,
        space: LutInputColorSpace,
        strength: f32,
        title_override: Option<&str>,
    ) -> Result<Self> {
        let edge = match space {
            LutInputColorSpace::Srgb if strength >= 1.0 || self.can_blend_native_grid() => {
                return self.blend_native_grid(strength, title_override);
            }
            LutInputColorSpace::Srgb => self.size.max(33),
            _ => 33,
        };
        self.resample_srgb(space, strength, edge, title_override)
    }

    fn blend_native_grid(&self, strength: f32, title_override: Option<&str>) -> Result<Self> {
        let k = strength.clamp(0.0, 1.0);
        // .cube permits extended RGB values. Clipping them here would
        // change interior samples even at full strength.
        if k == 1.0 {
            let mut baked = self.clone();
            if let Some(title) = title_override {
                baked.title = title.to_owned();
            }
            return Ok(baked);
        }
        let n = self.size as usize;
        let denom = (self.size - 1).max(1) as f32;
        let mut baked = Vec::with_capacity(self.data.len());
        for b in 0..n {
            let bf = b as f32 / denom;
            for g in 0..n {
                let gf = g as f32 / denom;
                for r in 0..n {
                    let rf = r as f32 / denom;
                    let dst = self.data[r + (g + b * n) * n];
                    baked.push([
                        (rf + (dst[0] - rf) * k).clamp(0.0, 1.0),
                        (gf + (dst[1] - gf) * k).clamp(0.0, 1.0),
                        (bf + (dst[2] - bf) * k).clamp(0.0, 1.0),
                        1.0,
                    ]);
                }
            }
        }
        Ok(Self {
            title: title_override
                .map(str::to_owned)
                .unwrap_or_else(|| self.title.clone()),
            size: self.size,
            domain_min: self.domain_min,
            domain_max: self.domain_max,
            data: baked,
        })
    }

    /// Bake a blend strength (`0.0..=1.0`) and `LutInputColorSpace` into a standalone sRGB `.cube` LUT.
    pub fn baked_srgb_with_strength(
        &self,
        space: LutInputColorSpace,
        strength: f32,
        out_size: u32,
        title_override: Option<&str>,
    ) -> Result<Self> {
        if space == LutInputColorSpace::Srgb
            && out_size == self.size
            && (strength >= 1.0 || self.can_blend_native_grid())
        {
            return self.blend_native_grid(strength, title_override);
        }
        self.resample_srgb(space, strength, out_size, title_override)
    }

    fn resample_srgb(
        &self,
        space: LutInputColorSpace,
        strength: f32,
        out_size: u32,
        title_override: Option<&str>,
    ) -> Result<Self> {
        let k = strength.clamp(0.0, 1.0);
        let title = title_override
            .map(str::to_owned)
            .unwrap_or_else(|| self.title.clone());
        Self::from_fn(out_size.clamp(MIN_LUT_SIZE, MAX_LUT_SIZE), title, |srgb| {
            let mapped = self.apply_srgb(srgb, space);
            [
                (srgb[0] + (mapped[0] - srgb[0]) * k).clamp(0.0, 1.0),
                (srgb[1] + (mapped[1] - srgb[1]) * k).clamp(0.0, 1.0),
                (srgb[2] + (mapped[2] - srgb[2]) * k).clamp(0.0, 1.0),
            ]
        })
    }

    /// Evaluate this 3D LUT on display-encoded sRGB `[0, 1]^3` in the requested `LutInputColorSpace`,
    /// returning display-encoded sRGB `[0, 1]^3` matching `s7_color_finish.wgsl::apply_global_lut` 1:1.
    pub fn apply_srgb(&self, srgb_in: [f32; 3], space: LutInputColorSpace) -> [f32; 3] {
        let srgb = [
            srgb_in[0].clamp(0.0, 1.0),
            srgb_in[1].clamp(0.0, 1.0),
            srgb_in[2].clamp(0.0, 1.0),
        ];
        match space {
            LutInputColorSpace::Srgb => self.sample_tetrahedral(srgb),
            LutInputColorSpace::Linear => {
                let lin = [
                    srgb_decode_ch(srgb[0]),
                    srgb_decode_ch(srgb[1]),
                    srgb_decode_ch(srgb[2]),
                ];
                let out_lin = self.sample_tetrahedral(lin);
                [
                    srgb_encode_ch(out_lin[0]),
                    srgb_encode_ch(out_lin[1]),
                    srgb_encode_ch(out_lin[2]),
                ]
            }
            LutInputColorSpace::ProPhotoRgb => {
                let lin = [
                    srgb_decode_ch(srgb[0]),
                    srgb_decode_ch(srgb[1]),
                    srgb_decode_ch(srgb[2]),
                ];
                let pp_lin = mul3(&SRGB_TO_PROPHOTO, lin);
                let pp_enc = [
                    prophoto_encode_ch(pp_lin[0].max(0.0)),
                    prophoto_encode_ch(pp_lin[1].max(0.0)),
                    prophoto_encode_ch(pp_lin[2].max(0.0)),
                ];
                let lut_out = self.sample_tetrahedral(pp_enc);
                let pp_lin_out = [
                    prophoto_decode_ch(lut_out[0]),
                    prophoto_decode_ch(lut_out[1]),
                    prophoto_decode_ch(lut_out[2]),
                ];
                let srgb_lin_out = fit_linear_srgb_gamut_cpu(mul3(&PROPHOTO_TO_SRGB, pp_lin_out));
                [
                    srgb_encode_ch(srgb_lin_out[0]),
                    srgb_encode_ch(srgb_lin_out[1]),
                    srgb_encode_ch(srgb_lin_out[2]),
                ]
            }
            LutInputColorSpace::SLog3 => {
                let lin = [
                    srgb_decode_ch(srgb[0]),
                    srgb_decode_ch(srgb[1]),
                    srgb_decode_ch(srgb[2]),
                ];
                let sg_lin = mul3(&SRGB_TO_SGAMUT3CINE, lin);
                let log_in = [
                    slog3_encode_ch(sg_lin[0].max(0.0)),
                    slog3_encode_ch(sg_lin[1].max(0.0)),
                    slog3_encode_ch(sg_lin[2].max(0.0)),
                ];
                self.sample_tetrahedral(log_in)
            }
            LutInputColorSpace::ArriLogC3 => {
                let lin = [
                    srgb_decode_ch(srgb[0]),
                    srgb_decode_ch(srgb[1]),
                    srgb_decode_ch(srgb[2]),
                ];
                let awg_lin = mul3(&SRGB_TO_AWG3, lin);
                let log_in = [
                    logc3_encode_ch(awg_lin[0].max(0.0)),
                    logc3_encode_ch(awg_lin[1].max(0.0)),
                    logc3_encode_ch(awg_lin[2].max(0.0)),
                ];
                self.sample_tetrahedral(log_in)
            }
        }
    }

    /// Serialize to standard `.cube` text format with optional header attribution comments.
    pub fn to_cube_string_with_comments(&self, comments: &[&str]) -> String {
        let mut out = String::with_capacity(self.data.len() * 28 + 256);
        for line in comments {
            if !line.trim().is_empty() {
                out.push_str("# ");
                out.push_str(line.trim());
                out.push('\n');
            }
        }
        out.push_str(&self.to_cube_string());
        out
    }

    /// Exact 6-tetrahedra 3D interpolation matching `sample_lut3d_tetrahedral` in WGSL.
    pub fn sample_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size as usize;
        let max_idx = (self.size - 1) as f32;
        let norm = [0usize, 1, 2].map(|c| {
            let span = (self.domain_max[c] - self.domain_min[c]).max(1e-6);
            ((rgb[c] - self.domain_min[c]) / span).clamp(0.0, 1.0) * max_idx
        });

        let r0 = (norm[0].floor() as usize).min(n - 1);
        let g0 = (norm[1].floor() as usize).min(n - 1);
        let b0 = (norm[2].floor() as usize).min(n - 1);
        let r1 = (r0 + 1).min(n - 1);
        let g1 = (g0 + 1).min(n - 1);
        let b1 = (b0 + 1).min(n - 1);

        let fr = norm[0] - r0 as f32;
        let fg = norm[1] - g0 as f32;
        let fb = norm[2] - b0 as f32;

        let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
            let v = self.data[r + (g + b * n) * n];
            [v[0], v[1], v[2]]
        };

        let c000 = at(r0, g0, b0);
        let c111 = at(r1, g1, b1);

        let (c_a, c_b, wa, wb, wc) = if fr >= fg {
            if fg >= fb {
                // fr >= fg >= fb
                (at(r1, g0, b0), at(r1, g1, b0), fr - fg, fg - fb, fb)
            } else if fr >= fb {
                // fr >= fb > fg
                (at(r1, g0, b0), at(r1, g0, b1), fr - fb, fb - fg, fg)
            } else {
                // fb > fr >= fg
                (at(r0, g0, b1), at(r1, g0, b1), fb - fr, fr - fg, fg)
            }
        } else if fb > fg {
            // fb > fg > fr
            (at(r0, g0, b1), at(r0, g1, b1), fb - fg, fg - fr, fr)
        } else if fb > fr {
            // fg >= fb > fr
            (at(r0, g1, b0), at(r0, g1, b1), fg - fb, fb - fr, fr)
        } else {
            // fg > fr >= fb
            (at(r0, g1, b0), at(r1, g1, b0), fg - fr, fr - fb, fb)
        };

        let w0 = 1.0 - wa - wb - wc;
        [0usize, 1, 2].map(|ch| {
            (c000[ch] * w0 + c_a[ch] * wa + c_b[ch] * wb + c111[ch] * wc).clamp(0.0, 1.0)
        })
    }

    /// Resolve either a built-in local LUT preset (`builtin:<id>`) or a `.cube` file path on disk.
    pub fn resolve_ref(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if let Some(preset_id) = trimmed.strip_prefix("builtin:") {
            return builtin_local_lut(preset_id)
                .with_context(|| format!("unknown built-in local 3D LUT preset '{preset_id}'"));
        }
        Self::from_file(Path::new(trimmed))
    }
}

/// Built-in procedural 17^3 `.cube`-compatible 3D LUT presets for instant local grading.
pub struct BuiltinLutPreset {
    pub id: &'static str,
    pub label_zh: &'static str,
    pub label_en: &'static str,
}

pub const BUILTIN_LOCAL_LUT_PRESETS: [BuiltinLutPreset; 6] = [
    BuiltinLutPreset {
        id: "builtin:golden_hour",
        label_zh: "暖阳金调",
        label_en: "Golden Hour",
    },
    BuiltinLutPreset {
        id: "builtin:teal_orange",
        label_zh: "青橙电影",
        label_en: "Teal & Orange",
    },
    BuiltinLutPreset {
        id: "builtin:cool_sky",
        label_zh: "清透蓝空",
        label_en: "Crisp Sky Blue",
    },
    BuiltinLutPreset {
        id: "builtin:rich_foliage",
        label_zh: "深翠胶片",
        label_en: "Rich Foliage Film",
    },
    BuiltinLutPreset {
        id: "builtin:film_matte",
        label_zh: "柔和哑光",
        label_en: "Soft Film Matte",
    },
    BuiltinLutPreset {
        id: "builtin:warm_food",
        label_zh: "暖香美食",
        label_en: "Warm Culinary",
    },
];

/// Generate one of the built-in 17^3 local 3D LUT presets analytically.
pub fn builtin_local_lut(preset_id: &str) -> Option<CubeLut3D> {
    let key = preset_id.strip_prefix("builtin:").unwrap_or(preset_id);
    match key {
        "golden_hour" => CubeLut3D::from_fn(17, "Golden Hour", |[r, g, b]| {
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let hi = (y * y).clamp(0.0, 1.0);
            let nr = (r * 1.07 + 0.035 * hi).clamp(0.0, 1.0);
            let ng = (g * 1.02 + 0.015 * hi).clamp(0.0, 1.0);
            let nb = (b * 0.90 + 0.02 * (1.0 - y)).clamp(0.0, 1.0);
            [nr, ng, nb]
        })
        .ok(),
        "teal_orange" => CubeLut3D::from_fn(17, "Teal & Orange", |[r, g, b]| {
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let sh = (1.0 - y).powf(1.5);
            let hi = y.powf(1.3);
            let nr = (r + 0.08 * hi - 0.06 * sh).clamp(0.0, 1.0);
            let ng = (g + 0.02 * hi + 0.02 * sh).clamp(0.0, 1.0);
            let nb = (b - 0.07 * hi + 0.09 * sh).clamp(0.0, 1.0);
            [nr, ng, nb]
        })
        .ok(),
        "cool_sky" => CubeLut3D::from_fn(17, "Crisp Sky Blue", |[r, g, b]| {
            let blue_dom = (b - 0.5 * (r + g)).max(0.0);
            let nr = (r * (0.94 - 0.12 * blue_dom)).clamp(0.0, 1.0);
            let ng = (g * (0.98 + 0.04 * blue_dom)).clamp(0.0, 1.0);
            let nb = (b * (1.05 + 0.10 * blue_dom) + 0.02 * blue_dom).clamp(0.0, 1.0);
            [nr, ng, nb]
        })
        .ok(),
        "rich_foliage" => CubeLut3D::from_fn(17, "Rich Foliage Film", |[r, g, b]| {
            let green_dom = (g - 0.5 * (r + b)).max(0.0);
            let s_curve = |v: f32| {
                let c = v.clamp(0.0, 1.0);
                (c + 0.07 * (c * (1.0 - c) * (2.0 * c - 1.0))).clamp(0.0, 1.0)
            };
            let nr = s_curve(r * (1.0 - 0.14 * green_dom));
            let ng = s_curve(g * (1.02 + 0.08 * green_dom));
            let nb = s_curve(b * (0.95 + 0.10 * green_dom));
            [nr, ng, nb]
        })
        .ok(),
        "film_matte" => CubeLut3D::from_fn(17, "Soft Film Matte", |[r, g, b]| {
            let lift = 0.045;
            let comp = 0.94;
            let map = |v: f32| {
                let c = v.clamp(0.0, 1.0);
                let s = c * c * (3.0 - 2.0 * c);
                (lift + (0.72 * c + 0.28 * s) * (comp - lift)).clamp(0.0, 1.0)
            };
            [map(r * 1.01), map(g), map(b * 0.985)]
        })
        .ok(),
        "warm_food" => CubeLut3D::from_fn(17, "Warm Culinary", |[r, g, b]| {
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let boost = 1.12;
            let nr = (y + (r - y) * boost + 0.035 * (1.0 - y)).clamp(0.0, 1.0);
            let ng = (y + (g - y) * 1.06 + 0.015 * (1.0 - y)).clamp(0.0, 1.0);
            let nb = (y + (b - y) * 0.96 - 0.025 * y).clamp(0.0, 1.0);
            [nr, ng, nb]
        })
        .ok(),
        _ => None,
    }
}

fn parse_triple<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    line_no: usize,
    keyword: &str,
) -> Result<[f32; 3]> {
    let mut out = [0.0_f32; 3];
    for (idx, dst) in out.iter_mut().enumerate() {
        let tok = parts
            .next()
            .with_context(|| format!("line {line_no}: {keyword} missing component {idx}"))?;
        let val: f32 = tok
            .parse()
            .with_context(|| format!("line {line_no}: invalid {keyword} float '{tok}'"))?;
        ensure!(val.is_finite(), "line {line_no}: non-finite {keyword}");
        *dst = val;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Global Physical Spectral Film 3D LUT Bundle (`assets/luts/film_luts_v1.pmlut`)
// ---------------------------------------------------------------------------

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// Sentinel `global_lut_id` indicating a user-imported custom `.cube` file path.
pub const CUSTOM_GLOBAL_LUT_ID: u32 = 1000;
const PMLUT_MAGIC: &[u8; 8] = b"PMLUT001";

#[derive(Clone, Debug, serde::Deserialize)]
pub struct FilmLutMeta {
    pub id: u32,
    pub slug: String,
    pub name_zh: String,
    pub name_en: String,
    pub category: String,
    #[serde(default)]
    pub is_bw: bool,
    pub size: u32,
    pub index: usize,
    #[serde(default)]
    pub de00_tet_mean: f32,
    #[serde(default)]
    pub gray_drift_u8: f32,
    #[serde(default)]
    pub source_license: String,
    #[serde(default)]
    pub attribution: String,
}

#[derive(Clone, Debug, serde::Deserialize)]
struct FilmLutManifestFile {
    bundle_file: String,
    edge: u32,
    count: usize,
    #[serde(default)]
    license_notice: String,
    luts: Vec<FilmLutMeta>,
}

/// Runtime catalog backed by the compact zstd-packed `assets/luts/film_luts_v1.pmlut` bundle.
pub struct FilmLutCatalog {
    pub dir: PathBuf,
    pub license_notice: String,
    pub entries: Vec<FilmLutMeta>,
    edge: u32,
    bundle_path: PathBuf,
    decoded_uncompressed: OnceLock<Vec<u8>>,
    lut_cache: Mutex<HashMap<u32, Arc<CubeLut3D>>>,
}

impl FilmLutCatalog {
    /// Locate `assets/luts/` across `PM_ASSETS`, executable sibling dirs, and repo workspace.
    pub fn discover_dir() -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Some(dir) = std::env::var_os("PM_ASSETS").filter(|v| !v.is_empty()) {
            let p = PathBuf::from(dir);
            candidates.push(p.join("luts"));
            candidates.push(p);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(bin_dir) = exe.parent() {
                candidates.push(bin_dir.join("assets").join("luts"));
                if let Some(parent) = bin_dir.parent() {
                    candidates.push(parent.join("share").join("pixelmaster").join("luts"));
                    candidates.push(parent.join("assets").join("luts"));
                }
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("assets").join("luts"));
        }
        // Development tree fallback from `rust/engine`
        candidates.push(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("assets")
                .join("luts"),
        );

        candidates
            .into_iter()
            .find(|dir| dir.join("manifest.json").is_file() && dir.join("film_luts_v1.pmlut").is_file())
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self> {
        let manifest_path = dir.join("manifest.json");
        let text = std::fs::read_to_string(&manifest_path)
            .with_context(|| format!("read film LUT manifest {}", manifest_path.display()))?;
        let parsed: FilmLutManifestFile = serde_json::from_str(&text)
            .with_context(|| format!("parse film LUT manifest {}", manifest_path.display()))?;
        let bundle_path = dir.join(&parsed.bundle_file);
        ensure!(
            bundle_path.is_file(),
            "missing film LUT binary bundle {}",
            bundle_path.display()
        );
        ensure!(
            (MIN_LUT_SIZE..=MAX_LUT_SIZE).contains(&parsed.edge) && parsed.luts.len() == parsed.count,
            "film LUT manifest count/edge mismatch"
        );
        Ok(Self {
            dir: dir.to_path_buf(),
            license_notice: parsed.license_notice,
            entries: parsed.luts,
            edge: parsed.edge,
            bundle_path,
            decoded_uncompressed: OnceLock::new(),
            lut_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn meta_by_id(&self, id: u32) -> Option<&FilmLutMeta> {
        self.entries.iter().find(|e| e.id == id)
    }

    fn raw_payload(&self) -> Result<&[u8]> {
        if let Some(buf) = self.decoded_uncompressed.get() {
            return Ok(buf.as_slice());
        }
        let bytes = std::fs::read(&self.bundle_path)
            .with_context(|| format!("read film LUT bundle {}", self.bundle_path.display()))?;
        ensure!(bytes.len() >= 24 && &bytes[..8] == PMLUT_MAGIC, "invalid PMLUT001 header");
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let edge = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let encoding = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let expected_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        ensure!(
            count == self.entries.len() && edge == self.edge && encoding == 1,
            "PMLUT001 metadata mismatch (count={count}, edge={edge}, enc={encoding})"
        );
        let decompressed = zstd::stream::decode_all(&bytes[24..])
            .context("decompress PMLUT001 zstd payload")?;
        ensure!(
            decompressed.len() == expected_len,
            "PMLUT001 decompressed length mismatch: expected {expected_len}, got {}",
            decompressed.len()
        );
        let _ = self.decoded_uncompressed.set(decompressed);
        Ok(self.decoded_uncompressed.get().unwrap().as_slice())
    }

    /// Decode and cache a single `33^3` physical film 3D LUT by its catalog ID (`1..=31`).
    pub fn load_by_id(&self, id: u32) -> Result<Arc<CubeLut3D>> {
        if let Ok(guard) = self.lut_cache.lock() {
            if let Some(hit) = guard.get(&id) {
                return Ok(Arc::clone(hit));
            }
        }
        let meta = self
            .meta_by_id(id)
            .with_context(|| format!("unknown built-in film LUT id {id}"))?;
        let payload = self.raw_payload()?;
        let n = self.edge as usize;
        let triples = n * n * n;
        let scalars = triples * 3;
        let chunk_bytes = scalars * 2;
        let start = meta.index * chunk_bytes;
        let end = start + chunk_bytes;
        ensure!(end <= payload.len(), "film LUT chunk out of bounds for id {id}");
        let chunk = &payload[start..end];
        let lo = &chunk[..scalars];
        let hi = &chunk[scalars..];

        let mut data = Vec::with_capacity(triples);
        let mut prev = [0_u16; 3];
        for i in 0..triples {
            let mut rgb = [0.0_f32; 3];
            for c in 0..3 {
                let s = i * 3 + c;
                let d_u16 = u16::from(lo[s]) | (u16::from(hi[s]) << 8);
                let val = if i == 0 {
                    d_u16
                } else {
                    prev[c].wrapping_add(d_u16)
                };
                prev[c] = val;
                rgb[c] = val as f32 / 65535.0;
            }
            data.push([rgb[0], rgb[1], rgb[2], 1.0]);
        }

        let lut = Arc::new(CubeLut3D {
            title: meta.name_en.clone(),
            size: self.edge,
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            data,
        });
        if let Ok(mut guard) = self.lut_cache.lock() {
            guard.insert(id, Arc::clone(&lut));
        }
        Ok(lut)
    }
}

/// Process-wide lazily loaded physical film LUT catalog (`assets/luts/`).
pub fn global_film_catalog() -> Result<Arc<FilmLutCatalog>> {
    static CATALOG: OnceLock<Result<Arc<FilmLutCatalog>, String>> = OnceLock::new();
    match CATALOG.get_or_init(|| {
        let dir = FilmLutCatalog::discover_dir()
            .ok_or_else(|| "assets/luts/film_luts_v1.pmlut not found".to_owned())?;
        FilmLutCatalog::load_from_dir(&dir)
            .map(Arc::new)
            .map_err(|e| format!("{e:#}"))
    }) {
        Ok(cat) => Ok(Arc::clone(cat)),
        Err(msg) => bail!("{msg}"),
    }
}

/// Load a built-in physical spectral film LUT (`1..=31`).
pub fn load_film_lut_by_id(id: u32) -> Result<Arc<CubeLut3D>> {
    global_film_catalog()?.load_by_id(id)
}

#[derive(Hash, PartialEq, Eq)]
struct CustomCubeKey {
    path: PathBuf,
    len: u64,
    mtime: Option<SystemTime>,
}

/// Load and cache a user-imported `.cube` or HaldCLUT `.png` file from disk, invalidating automatically if modified.
pub fn load_custom_cube_cached(path: &Path) -> Result<Arc<CubeLut3D>> {
    static CACHE: OnceLock<Mutex<HashMap<CustomCubeKey, Arc<CubeLut3D>>>> = OnceLock::new();
    let meta = std::fs::metadata(path)
        .with_context(|| format!("stat custom 3D LUT {}", path.display()))?;
    let key = CustomCubeKey {
        path: path.to_path_buf(),
        len: meta.len(),
        mtime: meta.modified().ok(),
    };
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            return Ok(Arc::clone(hit));
        }
    }
    let parsed = Arc::new(CubeLut3D::from_file(path)?);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 16 {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&parsed));
    }
    Ok(parsed)
}

/// Resolve the active global 3D LUT from `(global_lut_id, optional custom path)`.
pub fn resolve_global_lut(
    global_lut_id: u32,
    custom_path: Option<&Path>,
) -> Result<Option<Arc<CubeLut3D>>> {
    if global_lut_id == 0 {
        return Ok(None);
    }
    if global_lut_id == CUSTOM_GLOBAL_LUT_ID {
        let Some(path) = custom_path else {
            return Ok(None);
        };
        return load_custom_cube_cached(path).map(Some);
    }
    load_film_lut_by_id(global_lut_id).map(Some)
}
