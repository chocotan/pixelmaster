//! Resolution-independent crop framing; metadata/math only, pixels remain in Halide.
//! Adapted geometry conventions from LightCraft geom/crop.rs and pipeline/geometry.rs,
//! commit b70ae1741e8236757377ca85eecaafb8788a82ab (MIT).
//! Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
//! See docs/technical/licenses/algorithm-MIT.txt.
use serde::{Deserialize, Serialize};

pub const CROP_ACTIVE: usize = 1770;
pub const CROP_AFFINE: usize = 1771;
const EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CropRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}
impl Default for CropRect {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum CropAspect {
    Original,
    #[default]
    Free,
    Square,
    FourThree,
    FourFive,
    EightFiveEleven,
    FiveSeven,
    ThreeTwo,
    SixteenNine,
    SixteenTen,
    Custom {
        width: f64,
        height: f64,
    },
}
impl CropAspect {
    pub fn ratio(self, source: SourceSize, quarter_turns: u8) -> Result<Option<f64>, String> {
        source.validate()?;
        let ratio = match self {
            Self::Free => return Ok(None),
            Self::Original => {
                if quarter_turns % 2 == 0 {
                    source.width as f64 / source.height as f64
                } else {
                    source.height as f64 / source.width as f64
                }
            }
            Self::Square => 1.0,
            Self::FourThree => 4.0 / 3.0,
            Self::FourFive => 4.0 / 5.0,
            Self::EightFiveEleven => 8.5 / 11.0,
            Self::FiveSeven => 5.0 / 7.0,
            Self::ThreeTwo => 3.0 / 2.0,
            Self::SixteenNine => 16.0 / 9.0,
            Self::SixteenTen => 16.0 / 10.0,
            Self::Custom { width, height } => {
                if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 || width > 1000.0 || height > 1000.0 {
                    return Err("自定义比例必须为有限正数".into());
                }
                width / height
            }
        };
        if !ratio.is_finite() || !(0.01..=100.0).contains(&ratio) {
            return Err("裁剪比例须在 1:100 至 100:1 之间".into());
        }
        Ok(Some(ratio))
    }

    /// Canonicalize positive `(width, height)` dimensions back to a standard preset when matched.
    pub fn canonical_from_dims(width: f64, height: f64) -> Self {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Self::Free;
        }
        let ratio = width / height;
        const PRESETS: &[(CropAspect, f64)] = &[
            (CropAspect::Square, 1.0),
            (CropAspect::FourThree, 4.0 / 3.0),
            (CropAspect::FourFive, 4.0 / 5.0),
            (CropAspect::EightFiveEleven, 8.5 / 11.0),
            (CropAspect::FiveSeven, 5.0 / 7.0),
            (CropAspect::ThreeTwo, 3.0 / 2.0),
            (CropAspect::SixteenNine, 16.0 / 9.0),
            (CropAspect::SixteenTen, 16.0 / 10.0),
        ];
        for &(preset, target) in PRESETS {
            if (ratio - target).abs() < 1e-4 {
                return preset;
            }
        }
        Self::Custom { width, height }
    }

    /// Swap orientation for a 90-degree turn or aspect flip, preserving clean integer ratios
    /// and restoring standard variants (`ThreeTwo`, `FourThree`, `SixteenNine`, etc.) on return.
    pub fn swapped(self, source: SourceSize, prev_turns: u8) -> Result<Self, String> {
        Ok(match self {
            Self::Free | Self::Original | Self::Square => self,
            Self::FourThree => Self::Custom { width: 3.0, height: 4.0 },
            Self::FourFive => Self::Custom { width: 5.0, height: 4.0 },
            Self::EightFiveEleven => Self::Custom { width: 11.0, height: 8.5 },
            Self::FiveSeven => Self::Custom { width: 7.0, height: 5.0 },
            Self::ThreeTwo => Self::Custom { width: 2.0, height: 3.0 },
            Self::SixteenNine => Self::Custom { width: 9.0, height: 16.0 },
            Self::SixteenTen => Self::Custom { width: 10.0, height: 16.0 },
            Self::Custom { width, height } => {
                // Validate before swapping.
                let _ = self.ratio(source, prev_turns)?;
                Self::canonical_from_dims(height, width)
            }
        })
    }
}

/// Source means the decoder's EXIF-oriented image, never the raw sensor extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceSize {
    pub width: u32,
    pub height: u32,
}
impl SourceSize {
    pub fn validate(self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            Err("影像尺寸不能为空".into())
        } else {
            Ok(())
        }
    }
    /// Only for metadata before decoding. Do not call again on a decoded image.
    pub fn from_encoded(width: u32, height: u32, exif: u8) -> Result<Self, String> {
        if !(1..=8).contains(&exif) {
            return Err("EXIF 朝向须为 1 至 8".into());
        }
        let size = if exif >= 5 {
            Self {
                width: height,
                height: width,
            }
        } else {
            Self { width, height }
        };
        size.validate()?;
        Ok(size)
    }
}

/// Rect is relative to the EXIF-oriented source dimensions in the straighten frame.
/// Straighten rotates about the full image center. Quarter turns rotate the cropped
/// output clockwise, preserving the selected source region. Flips are output-axis flips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct CropSettings {
    pub rect: CropRect,
    pub aspect: CropAspect,
    pub quarter_turns: u8,
    pub straighten: f64,
    pub flip_h: bool,
    pub flip_v: bool,
}

/// Source pixel boundary coordinates = [a*u+b*v+c, d*u+e*v+f].
/// Halide uses pixel indices, so subtract 0.5 AFTER this mapping.
#[derive(Clone, Copy, Debug)]
pub struct CropFrame {
    pub affine: [f64; 6],
    pub native_width: f64,
    pub native_height: f64,
}
impl CropFrame {
    pub fn output_to_source(self, uv: [f64; 2]) -> [f64; 2] {
        let [a, b, c, d, e, f] = self.affine;
        [a * uv[0] + b * uv[1] + c, d * uv[0] + e * uv[1] + f]
    }
    pub fn source_to_output(self, xy: [f64; 2]) -> [f64; 2] {
        let [a, b, c, d, e, f] = self.affine;
        let determinant = a * e - b * d;
        [
            (e * (xy[0] - c) - b * (xy[1] - f)) / determinant,
            (-d * (xy[0] - c) + a * (xy[1] - f)) / determinant,
        ]
    }
    pub fn native_size(self) -> (u32, u32) {
        (
            self.native_width.round().max(1.0) as u32,
            self.native_height.round().max(1.0) as u32,
        )
    }
    pub fn fit(self, width: u32, height: u32) -> Result<(u32, u32), String> {
        if width == 0 || height == 0 {
            return Err("输出尺寸不能为空".into());
        }
        let scale = (width as f64 / self.native_width).min(height as f64 / self.native_height);
        Ok((
            (self.native_width * scale).round().max(1.0) as u32,
            (self.native_height * scale).round().max(1.0) as u32,
        ))
    }
    pub fn pixel_to_source(
        self,
        x: f64,
        y: f64,
        width: u32,
        height: u32,
    ) -> Result<[f64; 2], String> {
        if width == 0 || height == 0 || !x.is_finite() || !y.is_finite() {
            return Err("无效输出坐标".into());
        }
        Ok(self.output_to_source([(x + 0.5) / width as f64, (y + 0.5) / height as f64]))
    }
    /// Write these six values at CROP_AFFINE and 1 at CROP_ACTIVE in the
    /// existing render parameter block; reserve slots and bump AOT/schema first.
    pub fn halide_affine(self) -> [f32; 6] {
        let mut packed = self.affine.map(|v| v as f32);
        let [a, b, _, d, e, _] = self.affine;
        if (b == 0.0 && d == 0.0) || (a == 0.0 && e == 0.0) {
            // S1 reflects pixel centers about the canvas, then always samples
            // from the low edge. For a reversed axis it recovers that edge as
            // high_f32 - span_f32. Use the same rounding for a forward axis.
            for (i, span) in [(2, a + b), (5, d + e)] {
                if span > 0.0 {
                    packed[i] = (self.affine[i] + span) as f32 - span as f32;
                }
            }
        }
        packed
    }
}

impl CropSettings {
    /// Convert screen-axis perspective to the source axes before straightening.
    /// The discrete turn is known here. It cannot be recovered unambiguously
    /// from a final crop affine at the ±45° endpoints.
    pub fn source_keystone(self, vertical: f32, horizontal: f32) -> (f32, f32) {
        let v = if self.flip_v { -vertical } else { vertical };
        let h = if self.flip_h { -horizontal } else { horizontal };
        match self.quarter_turns {
            1 => (-h, v),
            2 => (-v, -h),
            3 => (h, -v),
            _ => (v, h),
        }
    }

    pub fn validate(self, source: SourceSize) -> Result<(), String> {
        source.validate()?;
        self.aspect.ratio(source, self.quarter_turns)?;
        let r = self.rect;
        if self.quarter_turns > 3
            || !self.straighten.is_finite()
            || !(-45.0..=45.0).contains(&self.straighten)
        {
            return Err("旋转须为 0 至 3 个直角，拉直须在 ±45° 内".into());
        }
        if ![r.x, r.y, r.width, r.height]
            .into_iter()
            .all(f64::is_finite)
            || r.width <= EPS
            || r.height <= EPS
            || r.x < -EPS
            || r.y < -EPS
            || r.x + r.width > 1.0 + EPS
            || r.y + r.height > 1.0 + EPS
        {
            return Err("裁剪矩形必须非空且位于源相对坐标 0 至 1 内".into());
        }
        Ok(())
    }
    fn frame_unchecked(self, source: SourceSize) -> CropFrame {
        let w = source.width as f64;
        let h = source.height as f64;
        let map = |mut u: f64, mut v: f64| {
            if self.flip_h {
                u = 1.0 - u;
            }
            if self.flip_v {
                v = 1.0 - v;
            }
            let (u, v) = match self.quarter_turns {
                1 => (v, 1.0 - u),
                2 => (1.0 - u, 1.0 - v),
                3 => (1.0 - v, u),
                _ => (u, v),
            };
            let x = (self.rect.x + u * self.rect.width) * w - w * 0.5;
            let y = (self.rect.y + v * self.rect.height) * h - h * 0.5;
            let (sin, cos) = (-self.straighten.to_radians()).sin_cos();
            [cos * x - sin * y + w * 0.5, sin * x + cos * y + h * 0.5]
        };
        let p = map(0.0, 0.0);
        let x = map(1.0, 0.0);
        let y = map(0.0, 1.0);
        let (cw, ch) = (self.rect.width * w, self.rect.height * h);
        let (nw, nh) = if self.quarter_turns % 2 == 0 {
            (cw, ch)
        } else {
            (ch, cw)
        };
        CropFrame {
            affine: [
                x[0] - p[0],
                y[0] - p[0],
                p[0],
                x[1] - p[1],
                y[1] - p[1],
                p[1],
            ],
            native_width: nw,
            native_height: nh,
        }
    }
    pub fn frame(self, source: SourceSize) -> Result<CropFrame, String> {
        self.validate(source)?;
        if !self.within_image(source) {
            return Err("裁剪超出旋转后的影像边界".into());
        }
        let f = self.frame_unchecked(source);
        if let Some(ratio) = self.aspect.ratio(source, self.quarter_turns)? {
            if ((f.native_width / f.native_height) / ratio - 1.0).abs() > 1e-6 {
                return Err("裁剪矩形与锁定比例不一致".into());
            }
        }
        Ok(f)
    }
    pub fn within_image(self, source: SourceSize) -> bool {
        let f = self.frame_unchecked(source);
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
            .into_iter()
            .all(|p| {
                let q = f.output_to_source(p);
                q[0] >= -EPS
                    && q[1] >= -EPS
                    && q[0] <= source.width as f64 + EPS
                    && q[1] <= source.height as f64 + EPS
            })
    }
    /// Refit without expanding the selection; retain its center when possible.
    pub fn constrained(mut self, source: SourceSize) -> Result<Self, String> {
        self.validate(source)?;
        if let Some(mut ratio) = self.aspect.ratio(source, self.quarter_turns)? {
            if self.quarter_turns % 2 == 1 {
                ratio = 1.0 / ratio;
            }
            let normalized_ratio = ratio * source.height as f64 / source.width as f64;
            let cx = self.rect.x + self.rect.width * 0.5;
            let cy = self.rect.y + self.rect.height * 0.5;
            self.rect.width = self.rect.width.min(self.rect.height * normalized_ratio);
            self.rect.height = self.rect.width / normalized_ratio;
            self.rect.x = cx - self.rect.width * 0.5;
            self.rect.y = cy - self.rect.height * 0.5;
        }
        if self.within_image(source) {
            return Ok(self);
        }
        // Shift the crop center into the source before shrinking; inverse rotation
        // makes a rectangle's four corner inequalities linear in its scale.
        let center = self.frame_unchecked(source).output_to_source([0.5, 0.5]);
        if center[0] < 0.0
            || center[1] < 0.0
            || center[0] > source.width as f64
            || center[1] > source.height as f64
        {
            self.rect.x = (1.0 - self.rect.width) * 0.5;
            self.rect.y = (1.0 - self.rect.height) * 0.5;
        }
        let original = self.rect;
        let candidate = |scale: f64| {
            let mut c = self;
            c.rect.width = original.width * scale;
            c.rect.height = original.height * scale;
            c.rect.x = original.x + (original.width - c.rect.width) * 0.5;
            c.rect.y = original.y + (original.height - c.rect.height) * 0.5;
            c
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..48 {
            let m = (lo + hi) * 0.5;
            if candidate(m).within_image(source) {
                lo = m;
            } else {
                hi = m;
            }
        }
        let result = candidate(lo);
        result.frame(source)?;
        Ok(result)
    }
    pub fn rotate_quarter(mut self, clockwise: bool, source: SourceSize) -> Result<Self, String> {
        let prev_turns = self.quarter_turns;
        self.quarter_turns = (self.quarter_turns + if clockwise { 1 } else { 3 }) % 4;
        // A locked ratio rotates with the crop so quarter turns preserve the region and canonical presets.
        self.aspect = self.aspect.swapped(source, prev_turns)?;
        self.constrained(source)
    }
    pub fn straighten_line(
        mut self,
        a: [f64; 2],
        b: [f64; 2],
        source: SourceSize,
    ) -> Result<Self, String> {
        if !a.into_iter().chain(b).all(f64::is_finite) {
            return Err("无效拉直线".into());
        }
        let dx = (b[0] - a[0]) * source.width as f64;
        let dy = (b[1] - a[1]) * source.height as f64;
        if dx.hypot(dy) < 1e-6 {
            return Err("拉直线过短".into());
        }
        let angle = dy.atan2(dx).to_degrees();
        self.straighten = -((angle + 45.0).rem_euclid(90.0) - 45.0);
        self.constrained(source)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CropHandle {
    Move,
    NorthWest,
    North,
    NorthEast,
    East,
    SouthEast,
    South,
    SouthWest,
    West,
}

/// Drag deltas are in the rect's straighten-frame/source-relative axes. Use
/// `source_delta_to_crop` after mapping window points back to the uncropped image.
pub fn source_delta_to_crop(delta: [f64; 2], source: SourceSize, angle: f64) -> [f64; 2] {
    let (s, c) = angle.to_radians().sin_cos();
    let (x, y) = (
        delta[0] * source.width as f64,
        delta[1] * source.height as f64,
    );
    [
        (c * x - s * y) / source.width as f64,
        (s * x + c * y) / source.height as f64,
    ]
}

pub fn drag_crop(
    start: CropSettings,
    handle: CropHandle,
    delta: [f64; 2],
    source: SourceSize,
) -> Result<CropSettings, String> {
    start.validate(source)?;
    if !delta.into_iter().all(f64::is_finite) {
        return Err("无效拖动坐标".into());
    }
    let mut end = start;
    let r = start.rect;
    if handle == CropHandle::Move {
        let max_x = (1.0 - r.width).max(0.0);
        let max_y = (1.0 - r.height).max(0.0);
        let mut rx = (r.x + delta[0]).clamp(0.0, max_x);
        let mut ry = (r.y + delta[1]).clamp(0.0, max_y);
        if start.straighten.abs() > EPS {
            let w = source.width as f64;
            let h = source.height as f64;
            let (sin, cos) = (-start.straighten.to_radians()).sin_cos();
            let hw = r.width * w * 0.5;
            let hh = r.height * h * 0.5;
            let ext_x = cos.abs() * hw + sin.abs() * hh;
            let ext_y = sin.abs() * hw + cos.abs() * hh;
            if ext_x <= w * 0.5 + EPS && ext_y <= h * 0.5 + EPS {
                let sx = (rx + r.width * 0.5 - 0.5) * w;
                let sy = (ry + r.height * 0.5 - 0.5) * h;
                let px = (cos * sx - sin * sy + w * 0.5)
                    .clamp(ext_x.min(w * 0.5), (w - ext_x).max(w * 0.5));
                let py = (sin * sx + cos * sy + h * 0.5)
                    .clamp(ext_y.min(h * 0.5), (h - ext_y).max(h * 0.5));
                let dx_src = px - w * 0.5;
                let dy_src = py - h * 0.5;
                let sx2 = cos * dx_src + sin * dy_src;
                let sy2 = -sin * dx_src + cos * dy_src;
                rx = (sx2 / w + 0.5 - r.width * 0.5).clamp(0.0, max_x);
                ry = (sy2 / h + 0.5 - r.height * 0.5).clamp(0.0, max_y);
            }
        }
        end.rect.x = rx;
        end.rect.y = ry;
    } else {
        let left = matches!(
            handle,
            CropHandle::NorthWest | CropHandle::West | CropHandle::SouthWest
        );
        let right = matches!(
            handle,
            CropHandle::NorthEast | CropHandle::East | CropHandle::SouthEast
        );
        let top = matches!(
            handle,
            CropHandle::NorthWest | CropHandle::North | CropHandle::NorthEast
        );
        let bottom = matches!(
            handle,
            CropHandle::SouthWest | CropHandle::South | CropHandle::SouthEast
        );
        let minimum_x = (1.0 / source.width as f64).min(r.width);
        let minimum_y = (1.0 / source.height as f64).min(r.height);
        let mut x0 = r.x;
        let mut y0 = r.y;
        let mut x1 = r.x + r.width;
        let mut y1 = r.y + r.height;
        if left {
            x0 = (x0 + delta[0]).clamp(0.0, x1 - minimum_x);
        }
        if right {
            x1 = (x1 + delta[0]).clamp(x0 + minimum_x, 1.0);
        }
        if top {
            y0 = (y0 + delta[1]).clamp(0.0, y1 - minimum_y);
        }
        if bottom {
            y1 = (y1 + delta[1]).clamp(y0 + minimum_y, 1.0);
        }
        if let Some(mut ratio) = start.aspect.ratio(source, start.quarter_turns)? {
            if start.quarter_turns % 2 == 1 {
                ratio = 1.0 / ratio;
            }
            ratio *= source.height as f64 / source.width as f64;
            let ax = if left {
                r.x + r.width
            } else if right {
                r.x
            } else {
                r.x + r.width * 0.5
            };
            let ay = if top {
                r.y + r.height
            } else if bottom {
                r.y
            } else {
                r.y + r.height * 0.5
            };
            if (left || right) && (top || bottom) {
                let max_w = if left { ax } else { 1.0 - ax };
                let max_h = if top { ay } else { 1.0 - ay };
                let w_x = x1 - x0;
                let h_y = y1 - y0;
                let rel_x = (w_x - r.width).abs() / r.width.max(EPS);
                let rel_y = (h_y - r.height).abs() / r.height.max(EPS);
                let (mut width, mut height) = if rel_x >= rel_y {
                    (w_x, w_x / ratio)
                } else {
                    (h_y * ratio, h_y)
                };
                if width > max_w {
                    width = max_w;
                    height = width / ratio;
                }
                if height > max_h {
                    height = max_h;
                    width = height * ratio;
                }
                let min_w = minimum_x.max(minimum_y * ratio).min(max_w).min(max_h * ratio);
                if width < min_w {
                    width = min_w;
                    height = width / ratio;
                }
                x0 = if left { ax - width } else { ax };
                x1 = x0 + width;
                y0 = if top { ay - height } else { ay };
                y1 = y0 + height;
            } else if left || right {
                let max_w = if left { ax } else { 1.0 - ax };
                let mut width = (x1 - x0).min(max_w);
                let mut height = width / ratio;
                if height > 1.0 {
                    height = 1.0;
                    width = height * ratio;
                }
                x0 = if left { ax - width } else { ax };
                x1 = x0 + width;
                y0 = (ay - height * 0.5).clamp(0.0, (1.0 - height).max(0.0));
                y1 = y0 + height;
            } else {
                let max_h = if top { ay } else { 1.0 - ay };
                let mut height = (y1 - y0).min(max_h);
                let mut width = height * ratio;
                if width > 1.0 {
                    width = 1.0;
                    height = width / ratio;
                }
                x0 = (ax - width * 0.5).clamp(0.0, (1.0 - width).max(0.0));
                x1 = x0 + width;
                y0 = if top { ay - height } else { ay };
                y1 = y0 + height;
            }
        }
        end.rect = CropRect {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        };
    }
    // Interpolate from the valid drag-start frame to the requested rectangle.
    // This preserves the opposite handle and aspect at image boundaries.
    let interpolate = |t: f64| {
        let mut c = start;
        c.rect = CropRect {
            x: r.x + (end.rect.x - r.x) * t,
            y: r.y + (end.rect.y - r.y) * t,
            width: r.width + (end.rect.width - r.width) * t,
            height: r.height + (end.rect.height - r.height) * t,
        };
        c
    };
    let fits = |c: CropSettings| c.validate(source).is_ok() && c.within_image(source);
    if fits(end) {
        return Ok(end);
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..48 {
        let m = (lo + hi) * 0.5;
        if fits(interpolate(m)) {
            lo = m;
        } else {
            hi = m;
        }
    }
    let out = interpolate(lo);
    out.frame(source)?;
    Ok(out)
}
