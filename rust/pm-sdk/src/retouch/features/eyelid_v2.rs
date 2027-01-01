//! Native 1:1 Two-Stage Eyelid Enhancement (`EyelidV2`):
//!   - Stage 1 (`eyelid_remover.onnx`, 512x512 RGB): erases existing eyelid creases into a clean
//!     upper-lid canvas (cached per face so style/slider changes never re-run Stage 1).
//!   - Stage 2 (`eyelid_generator.onnx`, 256x256 RGB + 3px crease curve guide): synthesizes a
//!     crisp anatomical crease across 6 styles (`flat`, `open`, `parallel`, `eu`, `moon`, `single`)
//!     with luminance-adaptive guide scaling and gain.
use super::*;
use crate::masks::hlf::fill_polygon_u8;
use anyhow::ensure;
use pm_ai::eyelid_v2::{self, GENERATOR_PIXELS, GENERATOR_SIZE, REMOVER_PIXELS, REMOVER_SIZE};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const TEMPLATE_SHA: &str = "5d7b42206ba5c96a73c128b0bb3ed1030509d44bb224a4900695c45d6144e8ac";
const EYE_IDS_L: [usize; 14] = [18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 5, 6, 7, 8];
const EYE_IDS_R: [usize; 14] = [44, 43, 42, 41, 40, 39, 38, 37, 36, 14, 15, 16, 17, 9];
const UPPER_LID_L: [usize; 5] = [18, 19, 20, 21, 22];
const UPPER_LID_R: [usize; 5] = [40, 39, 38, 37, 36];
const LOWER_BROW_L: [usize; 5] = [0, 8, 7, 6, 5];
const LOWER_BROW_R: [usize; 5] = [14, 15, 16, 17, 9];
const EYE_CONTOUR_L: [usize; 8] = [18, 19, 20, 21, 22, 23, 24, 25];
const EYE_CONTOUR_R: [usize; 8] = [36, 37, 38, 39, 40, 41, 42, 43];
const BROW_L: [usize; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
const BROW_R: [usize; 9] = [9, 10, 11, 12, 13, 14, 15, 16, 17];

type Points194 = [[f32; 2]; 194];

/// Both networks expect an upright eye, with the original corner ordering.
/// Undo only the discrete crop orientation. Straightening, lens correction
/// and shape edits remain part of the image and the projected landmarks.
#[derive(Clone, Copy, Default, PartialEq)]
struct EyeOrientation {
    transpose: bool,
    flip_x: bool,
    flip_y: bool,
}

impl EyeOrientation {
    fn new(crop: pm_engine::crop::CropSettings) -> Self {
        Self {
            transpose: crop.quarter_turns % 2 == 1,
            flip_x: crop.flip_h ^ matches!(crop.quarter_turns, 1 | 2),
            flip_y: crop.flip_v ^ matches!(crop.quarter_turns, 2 | 3),
        }
    }

    fn axes<T>(self, x: T, y: T) -> (T, T) {
        if self.transpose { (y, x) } else { (x, y) }
    }

    fn upright(self, (w, h): (u32, u32), (u, v): (f32, f32)) -> [f32; 2] {
        let x = if self.flip_x { 1.0 - u } else { u };
        let y = if self.flip_y { 1.0 - v } else { v };
        let (x, y) = self.axes(x * w as f32, y * h as f32);
        [x - 0.5, y - 0.5]
    }

    fn output_pixel(self, (w, h): (usize, usize), x: usize, y: usize) -> (usize, usize) {
        let (x, y) = self.axes(x, y);
        let x = if self.flip_x { w - 1 - x } else { x };
        let y = if self.flip_y { h - 1 - y } else { y };
        (x, y)
    }

    fn output_rect(self, full: (u32, u32), [l, t, r, b]: [usize; 4]) -> [u32; 4] {
        let size = (full.0 as usize, full.1 as usize);
        let (x0, y0) = self.output_pixel(size, l, t);
        let (x1, y1) = self.output_pixel(size, r - 1, b - 1);
        [x0.min(x1) as u32, y0.min(y1) as u32, x0.max(x1) as u32 + 1, y0.max(y1) as u32 + 1]
    }

    fn output_offset(self, w: usize, h: usize, x: usize, y: usize) -> usize {
        let (ow, oh) = self.axes(w, h);
        let (ox, oy) = self.output_pixel((ow, oh), x, y);
        (oy * ow + ox) * 3
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum EyelidStyle {
    Flat = 0,
    Open = 1,
    Parallel = 2,
    Eu = 3,
    Moon = 4,
    Single = 5,
}

impl EyelidStyle {
    pub(in crate::retouch) fn from_param(v: f32) -> Self {
        match v.round() as i32 {
            1 => Self::Open,
            2 => Self::Parallel,
            3 => Self::Eu,
            4 => Self::Moon,
            5 => Self::Single,
            _ => Self::Flat,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct AppliedKey {
    degree: f32,
    style: EyelidStyle,
    width: f32,
    length: f32,
    medial_height: f32,
    lateral_height: f32,
    medial_length: f32,
    lateral_length: f32,
}

impl AppliedKey {
    fn from_inputs(degree: f32, sub: SparseSubParams) -> Self {
        Self {
            degree: degree.clamp(0.0, 100.0),
            style: EyelidStyle::from_param(sub.eyelid_style),
            width: sub.eyelid_width.clamp(0.0, 100.0),
            length: sub.eyelid_length.clamp(0.0, 100.0),
            medial_height: sub.eyelid_medial_height.clamp(0.0, 100.0),
            lateral_height: sub.eyelid_lateral_height.clamp(0.0, 100.0),
            medial_length: sub.eyelid_medial_length.clamp(0.0, 100.0),
            lateral_length: sub.eyelid_lateral_length.clamp(0.0, 100.0),
        }
    }
}

fn digest_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_template_1024(dir: &Path) -> Result<Points194> {
    let path = eyelid_v2::template_path(dir).context("missing eyelid_v2 1024 LM194 template")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest_hex(&raw) == TEMPLATE_SHA,
        "eyelid_v2 requires pinned 1024 LM194 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "eyelid_v2 non-finite template"
    );
    Ok(pts)
}

#[derive(Clone, Copy)]
struct Affine2x3 {
    m: [[f64; 3]; 2],
}

impl Affine2x3 {
    fn fit_similarity(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Result<Self> {
        let n = src.len().min(dst.len());
        ensure!(n >= 142, "eyelid_v2 requires >= 142 landmarks");
        let nf = n as f64;
        let (mut sx, mut sy, mut dx, mut dy) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            sx += f64::from(src[i][0]);
            sy += f64::from(src[i][1]);
            dx += f64::from(dst[i][0]);
            dy += f64::from(dst[i][1]);
        }
        sx /= nf;
        sy /= nf;
        dx /= nf;
        dy /= nf;
        let (mut var, mut dot, mut cross) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let x = f64::from(src[i][0]) - sx;
            let y = f64::from(src[i][1]) - sy;
            let u = f64::from(dst[i][0]) - dx;
            let v = f64::from(dst[i][1]) - dy;
            var += x * x + y * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(var > 1e-10, "eyelid_v2 degenerate 194 landmarks");
        let a = dot / var;
        let b = cross / var;
        let det = a * a + b * b;
        ensure!(det.is_finite() && det > 1e-12, "eyelid_v2 singular similarity");
        let tx = dx - a * sx + b * sy;
        let ty = dy - b * sx - a * sy;
        Ok(Self {
            m: [[a, -b, tx], [b, a, ty]],
        })
    }

    fn compose(lhs: Self, rhs: Self) -> Self {
        let a = lhs.m;
        let b = rhs.m;
        Self {
            m: [
                [
                    a[0][0] * b[0][0] + a[0][1] * b[1][0],
                    a[0][0] * b[0][1] + a[0][1] * b[1][1],
                    a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2],
                ],
                [
                    a[1][0] * b[0][0] + a[1][1] * b[1][0],
                    a[1][0] * b[0][1] + a[1][1] * b[1][1],
                    a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2],
                ],
            ],
        }
    }

    fn inverse(self) -> Result<Self> {
        let [[a, b, tx], [c, d, ty]] = self.m;
        let det = a * d - b * c;
        ensure!(det.is_finite() && det.abs() > 1e-12, "eyelid_v2 singular affine");
        let inv = 1.0 / det;
        let ia = d * inv;
        let ib = -b * inv;
        let ic = -c * inv;
        let id = a * inv;
        Ok(Self {
            m: [
                [ia, ib, -(ia * tx + ib * ty)],
                [ic, id, -(ic * tx + id * ty)],
            ],
        })
    }

    #[inline]
    fn apply_f32(self, p: [f32; 2]) -> [f32; 2] {
        let x = f64::from(p[0]);
        let y = f64::from(p[1]);
        [
            (self.m[0][0] * x + self.m[0][1] * y + self.m[0][2]) as f32,
            (self.m[1][0] * x + self.m[1][1] * y + self.m[1][2]) as f32,
        ]
    }
}

#[inline]
fn sat8_round_even(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// Keys bicubic kernel matching OpenCV `INTER_CUBIC` (`a = -0.75`).
#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let t2 = 1.0 - t;
    let w2 = ((A + 2.0) * t2 - (A + 3.0)) * t2 * t2 + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

#[inline]
fn sample_bicubic_border<T: Copy + Into<f32>>(
    src: &[T],
    sw: usize,
    sh: usize,
    u: f32,
    v: f32,
    clamp_border: bool,
) -> [f32; 3] {
    let ix = u.floor() as isize;
    let iy = v.floor() as isize;
    let wx = cubic_weights(u - ix as f32);
    let wy = cubic_weights(v - iy as f32);
    let max_x = sw as isize - 1;
    let max_y = sh as isize - 1;
    let mut acc = [0.0_f32; 3];
    for ky in 0..4 {
        let py_raw = iy + ky as isize - 1;
        let py = if clamp_border {
            py_raw.clamp(0, max_y) as usize
        } else if py_raw < 0 || py_raw > max_y {
            continue;
        } else {
            py_raw as usize
        };
        let wy_k = wy[ky];
        let row = py * sw;
        for kx in 0..4 {
            let px_raw = ix + kx as isize - 1;
            let px = if clamp_border {
                px_raw.clamp(0, max_x) as usize
            } else if px_raw < 0 || px_raw > max_x {
                continue;
            } else {
                px_raw as usize
            };
            let w = wy_k * wx[kx];
            let base = (row + px) * 3;
            acc[0] += src[base].into() * w;
            acc[1] += src[base + 1].into() * w;
            acc[2] += src[base + 2].into() * w;
        }
    }
    acc
}

fn resize_bicubic_u8_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let v = (y as f32 + 0.5) * sy - 0.5;
        let row = y * dw * 3;
        for x in 0..dw {
            let u = (x as f32 + 0.5) * sx - 0.5;
            let c = sample_bicubic_border(src, sw, sh, u, v, true);
            let k = row + x * 3;
            dst[k] = sat8_round_even(c[0]);
            dst[k + 1] = sat8_round_even(c[1]);
            dst[k + 2] = sat8_round_even(c[2]);
        }
    }
    dst
}

fn resize_bicubic_f32_rgb(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; dw * dh * 3];
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let v = (y as f32 + 0.5) * sy - 0.5;
        let row = y * dw * 3;
        for x in 0..dw {
            let u = (x as f32 + 0.5) * sx - 0.5;
            let c = sample_bicubic_border(src, sw, sh, u, v, true);
            let k = row + x * 3;
            dst[k] = c[0];
            dst[k + 1] = c[1];
            dst[k + 2] = c[2];
        }
    }
    dst
}

fn warp_affine_bicubic_u8_rgb(
    src: &[u8],
    sw: usize,
    sh: usize,
    inv: Affine2x3,
    [left, top, dw, dh]: [usize; 4],
) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    // OpenCV affine tables round each part of the map at 1/1024 px
    // before quantizing to the 1/32 px interpolation grid.
    let fixed = |v: f64| (1024.0 * v).round_ties_even() as i64;
    let m = inv.m;
    for y in 0..dh {
        let yf = (top + y) as f64;
        let ox = fixed(m[0][1] * yf + m[0][2]) + 16;
        let oy = fixed(m[1][1] * yf + m[1][2]) + 16;
        let row = y * dw * 3;
        for x in 0..dw {
            let xf = (left + x) as f64;
            let u = ((ox + fixed(m[0][0] * xf)) >> 5) as f32 / 32.0;
            let v = ((oy + fixed(m[1][0] * xf)) >> 5) as f32 / 32.0;
            let c = sample_bicubic_border(src, sw, sh, u, v, false);
            let k = row + x * 3;
            dst[k] = sat8_round_even(c[0]);
            dst[k + 1] = sat8_round_even(c[1]);
            dst[k + 2] = sat8_round_even(c[2]);
        }
    }
    dst
}

fn eye_rect(pts: &[[f32; 2]], ids: &[usize], w: usize, h: usize, margin: f64) -> [usize; 4] {
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &i in ids {
        let p = pts[i];
        min_x = min_x.min(f64::from(p[0]));
        min_y = min_y.min(f64::from(p[1]));
        max_x = max_x.max(f64::from(p[0]));
        max_y = max_y.max(f64::from(p[1]));
    }
    let lo_x = min_x - margin;
    let lo_y = min_y - margin;
    let hi_x = max_x + margin;
    let hi_y = max_y + margin;
    let side = (hi_x - lo_x).max(hi_y - lo_y);
    let cx = 0.5 * (lo_x + hi_x);
    let cy = 0.5 * (lo_y + hi_y);
    let x = (cx - 0.5 * side).clamp(0.0, w.saturating_sub(1) as f64).trunc() as usize;
    let y = (cy - 0.5 * side).clamp(0.0, h.saturating_sub(1) as f64).trunc() as usize;
    let side_i = (side.trunc() as isize).max(1) as usize;
    let rw = side_i.min(w.saturating_sub(x));
    let rh = side_i.min(h.saturating_sub(y));
    [x, y, rw, rh]
}

fn polygon_area(pts: &[[f32; 2]], ids: &[usize]) -> f64 {
    let n = ids.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = pts[ids[i]];
        let b = pts[ids[(i + 1) % n]];
        sum += f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1]);
    }
    0.5 * sum.abs()
}

/// Landmark visibility describes the contour, including the lash line when an
/// eye is closed. Require actual sclera/iris coverage in each remover crop.
fn visible_eye(
    ctx: &Context,
    slot: usize,
    full: (u32, u32),
    [l, t, r, b]: [u32; 4],
    area: f64,
    cancel: &CancellationToken,
) -> Result<bool> {
    let sx = f64::from(ctx.canvas.0) / f64::from(full.0);
    let sy = f64::from(ctx.canvas.1) / f64::from(full.1);
    let mut visible = 0usize;
    for y in t..b {
        if y & 63 == 0 {
            cancel.check()?;
        }
        let cy = (y as f64 + 0.5) * sy - 0.5;
        for x in l..r {
            let cx = (x as f64 + 0.5) * sx - 0.5;
            let probability = ctx.mask(cx, cy, slot, Sem::Eyes.as_usize());
            visible += usize::from(sat8_round_even(probability * 255.0) > 100);
        }
    }
    let coverage = visible as f64 / area;
    pm_ai::portrait_trace::event("eyelid_visibility", || {
        serde_json::json!({"slot":slot, "rect":[l,t,r,b], "visible":visible, "area":area, "coverage":coverage})
    });
    Ok(coverage >= 0.6)
}

#[inline]
fn piecewise_slider(val: f64, v0: f64, v50: f64, v100: f64) -> f64 {
    let v = val.clamp(0.0, 100.0);
    if v <= 50.0 {
        v0 + (v50 - v0) * (v / 50.0)
    } else {
        v50 + (v100 - v50) * ((v - 50.0) / 50.0)
    }
}

struct StyleNorm {
    style: EyelidStyle,
    w: f64,
    l: f64,
    h_lat: f64,
    h_med: f64,
    l_lat: f64,
    l_med: f64,
}

fn normalize_style(key: AppliedKey) -> StyleNorm {
    let mut w = piecewise_slider(f64::from(key.width), -10.0, 0.0, 20.0);
    let mut l = piecewise_slider(f64::from(key.length), -15.0, 0.0, 15.0);
    let mut h_lat = piecewise_slider(f64::from(key.lateral_height), -20.0, 0.0, 30.0);
    let mut h_med = piecewise_slider(f64::from(key.medial_height), -20.0, 0.0, 30.0);
    let mut l_lat = piecewise_slider(f64::from(key.lateral_length), -15.0, 0.0, 15.0);
    let mut l_med = piecewise_slider(f64::from(key.medial_length), -15.0, 0.0, 15.0);
    match key.style {
        EyelidStyle::Open => {
            h_lat -= w.max(0.0) / 2.5;
        }
        EyelidStyle::Flat => {
            w -= 2.0;
            h_med -= 4.5;
            l_lat -= 6.5;
            l_med += 4.0;
        }
        EyelidStyle::Parallel => {
            w += 6.0;
            h_lat -= 4.0;
        }
        EyelidStyle::Eu => {
            w += 5.0;
            l -= 2.0;
            h_med -= 3.0;
        }
        EyelidStyle::Moon | EyelidStyle::Single => {}
    }
    StyleNorm {
        style: key.style,
        w,
        l,
        h_lat,
        h_med,
        l_lat,
        l_med,
    }
}

#[inline]
fn style_base_lift(style: EyelidStyle, u_ml: f64) -> f64 {
    let u = u_ml.clamp(0.0, 1.0);
    let arch = (std::f64::consts::PI * u).sin();
    match style {
        EyelidStyle::Open => 0.010 + 0.145 * u.powf(0.65) + 0.032 * arch,
        // Flat and Parallel share the same template. The medial taper and
        // lateral shortening for Flat are already applied by normalize_style.
        EyelidStyle::Flat | EyelidStyle::Parallel => 0.132 + 0.018 * u + 0.018 * arch,
        EyelidStyle::Eu => 0.150 + 0.022 * u + 0.045 * arch,
        EyelidStyle::Moon => 0.035 + 0.135 * arch.max(0.0).powf(1.10),
        EyelidStyle::Single => 0.0,
    }
}

/// Least-squares polynomial fit `sum_{k=0..=deg} c[k] * x^k` via partial-pivoting Gaussian solve.
fn polyfit(xs: &[f64], ys: &[f64], deg: usize) -> Vec<f64> {
    let m = (deg + 1).min(xs.len().max(1));
    let mut ata = vec![0.0_f64; m * m];
    let mut aty = vec![0.0_f64; m];
    let mut xp = vec![1.0_f64; m];
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        xp[0] = 1.0;
        for k in 1..m {
            xp[k] = xp[k - 1] * x;
        }
        for r in 0..m {
            aty[r] += xp[r] * y;
            for c in 0..m {
                ata[r * m + c] += xp[r] * xp[c];
            }
        }
    }
    // Small Tikhonov regularization guards against nearly collinear points.
    for i in 0..m {
        ata[i * m + i] += 1e-12;
    }
    for col in 0..m {
        let mut pivot = col;
        let mut best = ata[col * m + col].abs();
        for r in (col + 1)..m {
            let v = ata[r * m + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if pivot != col {
            for c in col..m {
                ata.swap(col * m + c, pivot * m + c);
            }
            aty.swap(col, pivot);
        }
        let diag = ata[col * m + col];
        if diag.abs() < 1e-15 {
            continue;
        }
        for r in (col + 1)..m {
            let f = ata[r * m + col] / diag;
            ata[r * m + col] = 0.0;
            for c in (col + 1)..m {
                ata[r * m + c] -= f * ata[col * m + c];
            }
            aty[r] -= f * aty[col];
        }
    }
    let mut coeffs = vec![0.0_f64; m];
    for r in (0..m).rev() {
        let mut s = aty[r];
        for c in (r + 1)..m {
            s -= ata[r * m + c] * coeffs[c];
        }
        let diag = ata[r * m + r];
        coeffs[r] = if diag.abs() > 1e-15 { s / diag } else { 0.0 };
    }
    coeffs
}

#[inline]
fn polyval(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn fit_poly4_and_sample(
    xs: &[f64],
    ys: &[f64],
    x_start: f64,
    x_end: f64,
    n_samples: usize,
) -> (Vec<f64>, Vec<f64>) {
    let x_min = xs.iter().copied().fold(f64::INFINITY, f64::min);
    let x_max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let xm = 0.5 * (x_min + x_max);
    let scale = (0.5 * (x_max - x_min)).max(1.0);
    let xn: Vec<f64> = xs.iter().map(|&x| (x - xm) / scale).collect();
    let deg = 4.min(xs.len().saturating_sub(1).max(1));
    let coeffs = polyfit(&xn, ys, deg);
    let lo = x_start.clamp(0.0, 255.0);
    let hi = x_end.clamp(0.0, 255.0);
    let mut ox = Vec::with_capacity(n_samples);
    let mut oy = Vec::with_capacity(n_samples);
    let denom = (n_samples.saturating_sub(1)).max(1) as f64;
    for i in 0..n_samples {
        let x = lo + (hi - lo) * (i as f64 / denom);
        let y = polyval(&coeffs, (x - xm) / scale);
        ox.push(x);
        oy.push(y);
    }
    (ox, oy)
}

fn interp_1d(x: f64, xp: &[f64], yp: &[f64]) -> f64 {
    let n = xp.len();
    if n == 0 {
        return 0.0;
    }
    if x <= xp[0] {
        return yp[0];
    }
    if x >= xp[n - 1] {
        return yp[n - 1];
    }
    for i in 0..(n - 1) {
        if x <= xp[i + 1] {
            let denom = (xp[i + 1] - xp[i]).max(1e-9);
            let t = (x - xp[i]) / denom;
            return yp[i] + (yp[i + 1] - yp[i]) * t;
        }
    }
    yp[n - 1]
}

#[allow(clippy::too_many_arguments)]
fn compute_crease_curve_256(
    upper_pts_256: &[[f32; 2]; 5],
    lower_brow_256: &[[f32; 2]; 5],
    is_left: bool,
    style: EyelidStyle,
    l: f64,
    w: f64,
    h_lat: f64,
    h_med: f64,
    l_lat: f64,
    l_med: f64,
    n_samples: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut up: Vec<[f64; 2]> = upper_pts_256
        .iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1])])
        .collect();
    up.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut br: Vec<[f64; 2]> = lower_brow_256
        .iter()
        .map(|p| [f64::from(p[0]), f64::from(p[1])])
        .collect();
    br.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let br_x: Vec<f64> = br.iter().map(|p| p[0]).collect();
    let br_y: Vec<f64> = br.iter().map(|p| p[1]).collect();
    let up_x: Vec<f64> = up.iter().map(|p| p[0]).collect();
    let up_y: Vec<f64> = up.iter().map(|p| p[1]).collect();

    let x_min = up[0][0];
    let x_max = up[up.len() - 1][0];
    let span = (x_max - x_min).max(8.0);
    let up_u: Vec<f64> = up_x.iter().map(|&x| (x - x_min) / span).collect();
    let lid_poly = polyfit(&up_u, &up_y, 3.min(up.len().saturating_sub(1)));

    let mut s_x = Vec::with_capacity(33);
    let mut base_y = Vec::with_capacity(33);
    for i in 0..33 {
        let su = i as f64 / 32.0;
        let u_ml = if is_left { 1.0 - su } else { su };
        let lid_y = polyval(&lid_poly, su);
        s_x.push(x_min + su * span);
        base_y.push(lid_y - style_base_lift(style, u_ml) * span);
    }

    let (pts_x, mut pts_y) = fit_poly4_and_sample(&s_x, &base_y, x_min, x_max, 256);

    // Medial/lateral quadratic height adjustments matching `guide.py::_adjust_medial_lateral_heights`.
    let px_min = pts_x.iter().copied().fold(f64::INFINITY, f64::min);
    let px_max = pts_x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if px_max - px_min >= 2.0 {
        let x_mid = 0.5 * (px_min + px_max);
        let x_q1 = 0.5 * (px_min + x_mid);
        let x_q3 = 0.5 * (x_mid + px_max);
        let half_span = (x_mid - px_min).max(1e-4);
        let h_left = if is_left { h_lat } else { h_med };
        let h_right = if is_left { h_med } else { h_lat };
        for i in 0..pts_x.len() {
            let x = pts_x[i];
            let wl = if style == EyelidStyle::Open && !is_left {
                if x <= x_q1 {
                    (x - px_min) / (x_q1 - px_min).max(1e-4)
                } else if x <= x_q3 {
                    1.0 - (x - x_q1) / (x_q3 - x_q1).max(1e-4)
                } else {
                    0.0
                }
            } else if x < x_mid {
                (x_mid - x) / half_span
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let wr = if style == EyelidStyle::Open && is_left {
                if x >= x_q3 {
                    1.0 - (x - x_q3) / (px_max - x_q3).max(1e-4)
                } else if x > x_q1 {
                    (x - x_q1) / (x_q3 - x_q1).max(1e-4)
                } else {
                    0.0
                }
            } else if x > x_mid {
                (x - x_mid) / half_span
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            pts_y[i] -= wl * wl * h_left + wr * wr * h_right;
        }
    }

    // Width is a vertical shift in the already normalized 256 eye tile.
    for i in 0..pts_x.len() {
        let x = pts_x[i];
        if style == EyelidStyle::Open {
            let u = (x - x_min) / span;
            let u_ml = (if is_left { 1.0 - u } else { u }).clamp(0.0, 1.0);
            pts_y[i] -= u_ml.sqrt() * w;
        } else {
            pts_y[i] -= w;
        }
        let brow_y = interp_1d(x, &br_x, &br_y);
        let lid_y = polyval(&lid_poly, ((x - x_min) / span).clamp(0.0, 1.0));
        let y_floor = lid_y - 2.0;
        let y_ceil = (brow_y + (0.08 * span).max(6.0)).min(y_floor);
        pts_y[i] = pts_y[i].clamp(y_ceil, y_floor);
    }

    let px_per_unit = span / 150.0;
    let ext_lat = (l + l_lat) * px_per_unit;
    let ext_med = if style == EyelidStyle::Open {
        0.0
    } else {
        (l + l_med) * px_per_unit
    };
    let (raw_start, raw_end) = if is_left {
        (x_min - ext_lat, x_max + ext_med)
    } else {
        (x_min - ext_med, x_max + ext_lat)
    };
    let mut x_start = raw_start.min(x_min + 0.18 * span).max(4.0);
    let mut x_end = raw_end.max(x_max - 0.18 * span).min(251.0);
    if x_end - x_start < 12.0 {
        x_start = x_min.max(4.0);
        x_end = x_max.min(251.0);
    }

    let (cx, mut cy) = fit_poly4_and_sample(&pts_x, &pts_y, x_start, x_end, n_samples);
    for i in 0..cx.len() {
        let x = cx[i];
        let brow_y = interp_1d(x, &br_x, &br_y);
        let lid_y = interp_1d(x, &up_x, &up_y);
        let y_floor = lid_y + if style == EyelidStyle::Open { 2.0 } else { -1.0 };
        let y_ceil = (brow_y + (0.06 * span).max(5.0)).min(y_floor);
        cy[i] = cy[i].clamp(y_ceil, y_floor);
    }
    (cx, cy)
}

fn draw_line_8conn(mask: &mut [u8], size: usize, mut x0: i32, mut y0: i32, x1: i32, y1: i32) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        if x0 >= 0 && y0 >= 0 && (x0 as usize) < size && (y0 as usize) < size {
            mask[y0 as usize * size + x0 as usize] = 255;
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn rasterize_curve_mask(cx: &[f64], cy: &[f64], size: usize) -> Vec<u8> {
    let mut canvas = vec![0u8; size * size];
    if cx.is_empty() {
        return canvas;
    }
    let max_i = (size - 1) as i32;
    let mut prev_x = (cx[0].trunc() as i32).clamp(0, max_i);
    let mut prev_y = (cy[0].trunc() as i32).clamp(0, max_i);
    canvas[prev_y as usize * size + prev_x as usize] = 255;
    for i in 1..cx.len() {
        let nx = (cx[i].trunc() as i32).clamp(0, max_i);
        let ny = (cy[i].trunc() as i32).clamp(0, max_i);
        draw_line_8conn(&mut canvas, size, prev_x, prev_y, nx, ny);
        prev_x = nx;
        prev_y = ny;
    }
    canvas
}

fn dilate_box_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let trow = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let lo = x.saturating_sub(radius);
            let hi = (x + radius).min(w - 1);
            let mut m = 0u8;
            for &v in &srow[lo..=hi] {
                if v > m {
                    m = v;
                }
            }
            trow[x] = m;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let lo = y.saturating_sub(radius);
        let hi = (y + radius).min(h - 1);
        let orow = &mut out[y * w..(y + 1) * w];
        for py in lo..=hi {
            let trow = &tmp[py * w..(py + 1) * w];
            for x in 0..w {
                if trow[x] > orow[x] {
                    orow[x] = trow[x];
                }
            }
        }
    }
    out
}

/// Exact OpenCV `cv2.GaussianBlur(src, (21, 21), 0)` (`sigma = 0.3*((21-1)*0.5 - 1) + 0.8 = 3.5`).
fn gaussian_blur_21_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    const R: usize = 10;
    const SIGMA: f64 = 3.5;
    let mut kernel = [0.0_f32; 2 * R + 1];
    let mut sum = 0.0_f64;
    for i in 0..kernel.len() {
        let d = i as f64 - R as f64;
        let v = (-0.5 * (d / SIGMA) * (d / SIGMA)).exp();
        kernel[i] = v as f32;
        sum += v;
    }
    for k in &mut kernel {
        *k = (*k as f64 / sum) as f32;
    }
    // Reflect-101 border matching OpenCV default BORDER_DEFAULT.
    let reflect = |idx: isize, n: usize| -> usize {
        let mut i = idx;
        let max = n as isize - 1;
        if max <= 0 {
            return 0;
        }
        while i < 0 || i > max {
            if i < 0 {
                i = -i;
            }
            if i > max {
                i = 2 * max - i;
            }
        }
        i as usize
    };
    let mut tmp = vec![0.0_f32; w * h];
    for y in 0..h {
        let srow = &src[y * w..(y + 1) * w];
        let trow = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let px = reflect(x as isize + ki as isize - R as isize, w);
                acc += f32::from(srow[px]) * kw;
            }
            trow[x] = acc;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let orow = &mut out[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = 0.0_f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let py = reflect(y as isize + ki as isize - R as isize, h);
                acc += tmp[py * w + x] * kw;
            }
            orow[x] = sat8_round_even(acc);
        }
    }
    out
}

fn build_support_mask_from_wide(wide_line: &[u8], size: usize) -> Vec<u8> {
    let mut min_x = size;
    let mut max_x = 0usize;
    let mut col_min_y = vec![size; size];
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            if wide_line[row + x] != 0 {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                if y < col_min_y[x] {
                    col_min_y[x] = y;
                }
            }
        }
    }
    if min_x > max_x {
        return vec![0u8; size * size];
    }
    let y_left = col_min_y[min_x];
    let y_right = col_min_y[max_x];
    for v in &mut col_min_y[..min_x] {
        *v = y_left;
    }
    for v in &mut col_min_y[(max_x + 1)..] {
        *v = y_right;
    }
    for x in (min_x + 1)..max_x {
        if col_min_y[x] >= size {
            col_min_y[x] = col_min_y[x - 1];
        }
    }
    let mut filled = vec![0u8; size * size];
    for y in 0..size {
        let row = y * size;
        for x in 0..size {
            if y >= col_min_y[x] {
                filled[row + x] = 255;
            }
        }
    }
    let dilated = dilate_box_u8(&filled, size, size, 3);
    gaussian_blur_21_u8(&dilated, size, size)
}

fn build_crease_guide(
    upper_pts_256: &[[f32; 2]; 5],
    lower_brow_256: &[[f32; 2]; 5],
    is_left: bool,
    cfg: &StyleNorm,
) -> (Vec<u8>, Vec<u8>) {
    if cfg.style == EyelidStyle::Single {
        return (
            vec![0u8; GENERATOR_PIXELS],
            vec![0u8; GENERATOR_PIXELS],
        );
    }
    let (cx, cy) = compute_crease_curve_256(
        upper_pts_256,
        lower_brow_256,
        is_left,
        cfg.style,
        cfg.l,
        cfg.w,
        cfg.h_lat,
        cfg.h_med,
        cfg.l_lat,
        cfg.l_med,
        1000,
    );
    let (wx, wy) = compute_crease_curve_256(
        upper_pts_256,
        lower_brow_256,
        is_left,
        cfg.style,
        15.0,
        cfg.w,
        cfg.h_lat,
        cfg.h_med,
        15.0,
        15.0,
        1000,
    );
    let line = rasterize_curve_mask(&cx, &cy, GENERATOR_SIZE);
    let guide = dilate_box_u8(&line, GENERATOR_SIZE, GENERATOR_SIZE, 1);
    let wide = rasterize_curve_mask(&wx, &wy, GENERATOR_SIZE);
    let support = build_support_mask_from_wide(&wide, GENERATOR_SIZE);
    (guide, support)
}

#[inline]
fn rgb_to_gray_u8(r: u8, g: u8, b: u8) -> u8 {
    sat8_round_even(0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b))
}

fn measure_top_half_luma(rgb_u8: &[u8], guide_u8: &[u8]) -> f64 {
    let mut vals: Vec<u8> = Vec::with_capacity(1024);
    for (p, &g) in guide_u8.iter().enumerate() {
        if g == 0 {
            continue;
        }
        let base = p * 3;
        let gray = rgb_to_gray_u8(rgb_u8[base], rgb_u8[base + 1], rgb_u8[base + 2]);
        if gray > 0 {
            vals.push(gray);
        }
    }
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable();
    let half = &vals[vals.len() / 2..];
    let sum: u64 = half.iter().map(|&v| u64::from(v)).sum();
    sum as f64 / half.len() as f64
}

fn compute_guide_scale(v_luma: f64, d: f64) -> f64 {
    let t = (v_luma - 70.0) / 130.0;
    let g_lo = 0.05 + 0.05 * t;
    let g_hi = 0.20 + 0.30 * t;
    let d_clamped = d.clamp(0.2, 0.5);
    (g_lo + (g_hi - g_lo) * d_clamped).clamp(0.02, 1.0)
}

fn compute_luminance_adaptive_gain(dg_hwc: &[f32], guide_u8: &[u8], v_luma: f64, d: f64) -> f32 {
    let mut neg_u8 = vec![0u8; dg_hwc.len()];
    for (dst, &v) in neg_u8.iter_mut().zip(dg_hwc.iter()) {
        *dst = sat8_round_even(-255.0 * v);
    }
    let j = measure_top_half_luma(&neg_u8, guide_u8);
    let gain = if d > 0.5 {
        if j > 1e-4 {
            let r = (v_luma * 0.5) / j;
            if r.is_finite() {
                1.0 + ((d - 0.5) / 0.5) * (r - 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        }
        .clamp(0.0, 4.0)
    } else {
        (d / 0.2).min(1.0)
    };
    gain as f32
}

/// Build common upper-lid skin protection mask over `face_rect`, combining SegNeXt22 facial skin
/// minus `(Eyes | Brows | Hair | Glasses | Clothes | Background)` with landmark eyeball exclusion.
fn build_common_eye_mask(
    ctx: &Context,
    slot: Option<usize>,
    face_rect: [u32; 4],
    full: (u32, u32),
    orientation: EyeOrientation,
    pts: &[[f32; 2]],
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let [l, t, r, b] = face_rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let mut mask = vec![255u8; rw * rh];
    if let Some(slot) = slot {
        let scale_x = ctx.canvas.0 as f64 / full.0.max(1) as f64;
        let scale_y = ctx.canvas.1 as f64 / full.1.max(1) as f64;
        mask.par_chunks_exact_mut(rw)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                if y & 63 == 0 {
                    cancel.check()?;
                }
                for (x, out) in row.iter_mut().enumerate() {
                    let (ox, oy) = orientation.output_pixel(
                        (full.0 as usize, full.1 as usize), l as usize + x, t as usize + y,
                    );
                    let cx = (ox as f64 + 0.5) * scale_x - 0.5;
                    let cy = (oy as f64 + 0.5) * scale_y - 0.5;
                    let point = ctx.semantic_point(cx, cy);
                    let skin = point.mask(slot, Sem::FaceSkin.as_usize());
                    let mut excl = 0.0_f32;
                    for owner in 0..ctx.slot_count() {
                        for sem in [
                            Sem::Eyes,
                            Sem::Brows,
                            Sem::Hair,
                            Sem::Clothes,
                            Sem::Background,
                            Sem::Lips,
                            Sem::Teeth,
                        ] {
                            excl = excl.max(point.mask(owner, sem.as_usize()));
                        }
                        for fine in [
                            FineSemantic::EyeGlasses,
                            FineSemantic::LeftHand,
                            FineSemantic::RightHand,
                        ] {
                            excl = excl.max(point.fine_mask(owner, fine));
                        }
                    }
                    let allow = (skin * (1.0 - (excl * 1.5).clamp(0.0, 1.0))).clamp(0.0, 1.0);
                    *out = sat8_round_even(allow * 255.0);
                }
                Ok(())
            })?;
    } else {
        // Fallback landmark-only protection when face has no semantic person slot.
        for brow in [&BROW_L[..], &BROW_R[..]] {
            let poly: Vec<[f32; 2]> = brow
                .iter()
                .map(|&i| [pts[i][0] - l as f32, pts[i][1] - t as f32])
                .collect();
            fill_polygon_u8(&mut mask, rw, rh, &poly, 0);
        }
    }
    // Belt-and-suspenders landmark eyeball aperture exclusion (protects sclera & iris 100%).
    for contour in [&EYE_CONTOUR_L[..], &EYE_CONTOUR_R[..]] {
        let poly: Vec<[f32; 2]> = contour
            .iter()
            .map(|&i| [pts[i][0] - l as f32, pts[i][1] - t as f32])
            .collect();
        fill_polygon_u8(&mut mask, rw, rh, &poly, 0);
    }
    Ok(mask)
}

struct EyeCache {
    is_left: bool,
    /// `[x, y, w, h]` relative to `FaceCache::rect`.
    rem_local: [usize; 4],
    /// `[x, y, w, h]` relative to `FaceCache::rect`.
    inv_local: [usize; 4],
    /// Stage 1 cached Remover delta `[rem_h * rem_w * 3]` FP32 in `[-1, 1]`.
    dr: Vec<f32>,
    /// Stage 1 clean canonical `256x256x3` RGB uint8 tile (for instant Stage 2 re-apply).
    tile_clean_u8: Vec<u8>,
    /// Stage 1 clean canonical `256x256` NCHW FP32 RGB in `[0, 1]`.
    tile_clean_nchw: Vec<f32>,
    /// Affine `full_to_eye` shifted to `face_rect`-local coordinates (`local_px -> 256 tile`).
    local_to_eye: Affine2x3,
    upper_pts_256: [[f32; 2]; 5],
    lower_brow_256: [[f32; 2]; 5],
}

struct FaceCache {
    /// Output coordinates. The RGB, masks and eye workspaces stay upright until delta projection.
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    mcommon: Vec<u8>,
    eyes: Vec<EyeCache>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct EyelidV2 {
    dir: PathBuf,
    cpu_only: bool,
    faces: Vec<FaceCache>,
    full: (u32, u32),
    orientation: EyeOrientation,
    applied: Option<AppliedKey>,
}

impl EyelidV2 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(eyelid_v2::is_installed)
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                let eye_bytes: usize = f
                    .eyes
                    .iter()
                    .map(|e| {
                        e.dr.len() * 4
                            + e.tile_clean_u8.len()
                            + e.tile_clean_nchw.len() * 4
                    })
                    .sum();
                (f.src.len() + f.mcommon.len() + f.delta.len() * 2 + eye_bytes) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        let mut n_eyes = 0usize;
        for f in &self.faces {
            n_eyes += f.eyes.len();
            for px in f.delta.chunks_exact(3) {
                let m = px[0].unsigned_abs().max(px[1].unsigned_abs()).max(px[2].unsigned_abs());
                if m >= 1 {
                    active_px += 1;
                }
                let q = m.min(255) as u8;
                if q > max_u8 {
                    max_u8 = q;
                }
            }
        }
        (n_eyes, active_px, max_u8)
    }

    pub(in crate::retouch) fn detect<F>(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        crop: pm_engine::crop::CropSettings,
        degree: f32,
        sub: SparseSubParams,
        mut fetch: F,
        cancel: &CancellationToken,
        target: &mut pm_ai::session::standalone::StandaloneTarget,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        let tpl = load_template_1024(dir)?;
        let orientation = EyeOrientation::new(crop);
        let (fw, fh) = orientation.axes(full.0 as usize, full.1 as usize);
        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let cpu_only = eyelid_v2::target_is_cpu(target);
        let mut faces = Vec::new();

        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::EyelidEnhance);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() >= 142) else {
                continue;
            };
            if !lm194.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let mut pts = Vec::with_capacity(lm194.len());
            for &[x, y] in lm194 {
                let p = if ctx.geometry.is_identity() {
                    [x * sx, y * sy]
                } else {
                    let uv = ctx.geometry.source_to_output_norm(x + 0.5, y + 0.5)?;
                    orientation.upright(full, uv)
                };
                pts.push(p);
            }
            let yaw_deg = face.pose_euler.map_or(0.0_f32, |e| e[1]);
            if yaw_deg.abs() > 55.0 {
                continue;
            }
            // Geometric profile gate: bilateral nose-to-jaw asymmetry (`> 0.72` ≈ `> 55°` yaw)
            // catches pure 85°–90° side profiles even when Stage-1 pose_euler under-estimates yaw.
            let dl = (pts[54][0] - pts[109][0]).hypot(pts[54][1] - pts[109][1]);
            let dr = (pts[54][0] - pts[141][0]).hypot(pts[54][1] - pts[141][1]);
            let asym = (dl - dr).abs() / (dl + dr).max(1.0);
            if asym > 0.72 {
                continue;
            }
            let Ok(f_mat) = Affine2x3::fit_similarity(&pts, &tpl) else {
                continue;
            };
            let q_pts: Vec<[f32; 2]> = pts.iter().map(|&p| f_mat.apply_f32(p)).collect();
            let ew_l_ref = (pts[22][0] - pts[18][0]).hypot(pts[22][1] - pts[18][1]);
            let ew_r_ref = (pts[36][0] - pts[40][0]).hypot(pts[36][1] - pts[40][1]);
            let ew_max_ref = ew_l_ref.max(ew_r_ref).max(1.0);

            struct PendingEye {
                is_left: bool,
                rem_rect: [usize; 4],
                aligned_rect: [usize; 4],
                inv_rect: [usize; 4],
                m_mat: Affine2x3,
                upper_pts_256: [[f32; 2]; 5],
                lower_brow_256: [[f32; 2]; 5],
            }
            let slot = ctx.slot_faces[..ctx.slot_count()]
                .iter()
                .position(|&idx| idx == fi as i32);
            let mut pending = Vec::new();
            for is_left in [true, false] {
                let ids = if is_left { &EYE_IDS_L[..] } else { &EYE_IDS_R[..] };
                let r_rect = eye_rect(&pts, ids, fw, fh, 10.0);
                if r_rect[2].min(r_rect[3]) < 31 {
                    continue;
                }
                let (ew, eh) = if is_left {
                    (
                        ew_l_ref,
                        (pts[24][0] - pts[20][0]).hypot(pts[24][1] - pts[20][1]),
                    )
                } else {
                    (
                        ew_r_ref,
                        (pts[42][0] - pts[38][0]).hypot(pts[42][1] - pts[38][1]),
                    )
                };
                if ew / ew_max_ref < 0.40 {
                    continue;
                }
                let ratio = if eh > 1e-4 { ew / eh } else { 999.0 };
                if ratio.abs() > 11.0 {
                    continue;
                }
                let contour = if is_left {
                    &EYE_CONTOUR_L[..]
                } else {
                    &EYE_CONTOUR_R[..]
                };
                if let Some(vis) = face.visibility_142.as_deref().filter(|v| v.len() >= 142) {
                    let mean_vis = contour.iter().map(|&i| vis[i]).sum::<f32>() / contour.len() as f32;
                    if mean_vis < 0.50 {
                        continue;
                    }
                }
                let area = polygon_area(&pts, contour);
                if area <= 10.0 {
                    continue;
                }
                if let Some(slot) = slot {
                    let [x, y, w, h] = r_rect;
                    let rect = orientation.output_rect(full, [x, y, x + w, y + h]);
                    if !visible_eye(ctx, slot, full, rect, area, cancel)? {
                        continue;
                    }
                }
                let [ax, ay, aw, ah] = eye_rect(&q_pts, ids, 1024, 1024, 25.0);
                let aw_s = aw.max(1) as f64;
                let ah_s = ah.max(1) as f64;
                let e_mat = Affine2x3 {
                    m: [
                        [256.0 / aw_s, 0.0, -256.0 * ax as f64 / aw_s],
                        [0.0, 256.0 / ah_s, -256.0 * ay as f64 / ah_s],
                    ],
                };
                let m_mat = Affine2x3::compose(e_mat, f_mat);
                let Ok(m_inv) = m_mat.inverse() else {
                    continue;
                };
                let (mut bx0, mut by0) = (f64::INFINITY, f64::INFINITY);
                let (mut bx1, mut by1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                for (cx, cy) in [(0.0_f32, 0.0_f32), (0.0, 255.0), (255.0, 0.0), (255.0, 255.0)] {
                    let mapped = m_inv.apply_f32([cx, cy]);
                    bx0 = bx0.min(f64::from(mapped[0]));
                    by0 = by0.min(f64::from(mapped[1]));
                    bx1 = bx1.max(f64::from(mapped[0]));
                    by1 = by1.max(f64::from(mapped[1]));
                }
                let x0 = (bx0.floor() as isize).clamp(0, fw as isize) as usize;
                let y0 = (by0.floor() as isize).clamp(0, fh as isize) as usize;
                let x1 = ((bx1.floor() as isize) + 1).clamp(0, fw as isize) as usize;
                let y1 = ((by1.floor() as isize) + 1).clamp(0, fh as isize) as usize;
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let up_ids = if is_left { UPPER_LID_L } else { UPPER_LID_R };
                let br_ids = if is_left { LOWER_BROW_L } else { LOWER_BROW_R };
                let upper_pts_256 = std::array::from_fn(|k| m_mat.apply_f32(pts[up_ids[k]]));
                let lower_brow_256 = std::array::from_fn(|k| m_mat.apply_f32(pts[br_ids[k]]));
                pending.push(PendingEye {
                    is_left,
                    rem_rect: r_rect,
                    aligned_rect: [ax, ay, aw, ah],
                    inv_rect: [x0, y0, x1 - x0, y1 - y0],
                    m_mat,
                    upper_pts_256,
                    lower_brow_256,
                });
            }
            if pending.is_empty() {
                continue;
            }

            // Include the footprints of both bicubic lookups in the source ROI.
            let mut face_to_local = f_mat.inverse()?;
            let [a, b, _] = face_to_local.m[0];
            let pad = (2.0 + 2.0 * (a.abs() + b.abs())).ceil() as usize;
            let (mut ul, mut ut, mut ur, mut ub) = (fw, fh, 0usize, 0usize);
            for pe in &pending {
                for r in [pe.rem_rect, pe.inv_rect] {
                    ul = ul.min(r[0]);
                    ut = ut.min(r[1]);
                    ur = ur.max(r[0] + r[2]);
                    ub = ub.max(r[1] + r[3]);
                }
            }
            ul = ul.saturating_sub(pad);
            ut = ut.saturating_sub(pad);
            ur = (ur + pad).min(fw);
            ub = (ub + pad).min(fh);
            if ur <= ul || ub <= ut {
                continue;
            }
            let face_rect = [ul as u32, ut as u32, ur as u32, ub as u32];
            let face_w = ur - ul;
            let face_h = ub - ut;
            let output_rect = orientation.output_rect(full, [ul, ut, ur, ub]);
            let rgb = fetch(output_rect)?;
            ensure!(rgb.len() == face_w * face_h * 3, "eyelid_v2 ROI RGB size mismatch");
            let src = if orientation == EyeOrientation::default() {
                rgb
            } else {
                let mut pixels = Vec::with_capacity(rgb.len());
                for y in 0..face_h {
                    for x in 0..face_w {
                        let p = orientation.output_offset(face_w, face_h, x, y);
                        pixels.extend_from_slice(&rgb[p..p + 3]);
                    }
                }
                pixels
            };

            let mcommon = build_common_eye_mask(ctx, slot, face_rect, full, orientation, &pts, cancel)?;

            // Stage 1: run Remover once per valid eye and build clean local canvas.
            let mut clean = src.clone();
            let mut dr_list = Vec::with_capacity(pending.len());
            for pe in &pending {
                cancel.check()?;
                let lx = pe.rem_rect[0] - ul;
                let ly = pe.rem_rect[1] - ut;
                let rw = pe.rem_rect[2];
                let rh = pe.rem_rect[3];
                let mut crop = vec![0u8; rw * rh * 3];
                for y in 0..rh {
                    let s_off = ((ly + y) * face_w + lx) * 3;
                    let d_off = y * rw * 3;
                    crop[d_off..d_off + rw * 3].copy_from_slice(&src[s_off..s_off + rw * 3]);
                }
                let padded = (100..=REMOVER_SIZE).contains(&rw) && (100..=REMOVER_SIZE).contains(&rh);
                let (canvas_512, dx, dy) = if padded {
                    let dx = (REMOVER_SIZE - rw) / 2;
                    let dy = (REMOVER_SIZE - rh) / 2;
                    let mut c = vec![0u8; REMOVER_PIXELS * 3];
                    for y in 0..rh {
                        let d_off = ((dy + y) * REMOVER_SIZE + dx) * 3;
                        let s_off = y * rw * 3;
                        c[d_off..d_off + rw * 3].copy_from_slice(&crop[s_off..s_off + rw * 3]);
                    }
                    (c, dx, dy)
                } else {
                    (resize_bicubic_u8_rgb(&crop, rw, rh, REMOVER_SIZE, REMOVER_SIZE), 0, 0)
                };
                let mut nchw = vec![0.0_f32; 3 * REMOVER_PIXELS];
                for i in 0..REMOVER_PIXELS {
                    nchw[i] = f32::from(canvas_512[i * 3]) * (1.0 / 255.0);
                    nchw[REMOVER_PIXELS + i] = f32::from(canvas_512[i * 3 + 1]) * (1.0 / 255.0);
                    nchw[2 * REMOVER_PIXELS + i] = f32::from(canvas_512[i * 3 + 2]) * (1.0 / 255.0);
                }
                let dr_512 = eyelid_v2::infer_remover_on(dir, &nchw, target)?;
                let dr = if padded {
                    let mut out = vec![0.0_f32; rw * rh * 3];
                    for y in 0..rh {
                        let s_off = ((dy + y) * REMOVER_SIZE + dx) * 3;
                        let d_off = y * rw * 3;
                        out[d_off..d_off + rw * 3].copy_from_slice(&dr_512[s_off..s_off + rw * 3]);
                    }
                    out
                } else {
                    resize_bicubic_f32_rgb(&dr_512, REMOVER_SIZE, REMOVER_SIZE, rw, rh)
                };
                for y in 0..rh {
                    for x in 0..rw {
                        let ck = ((ly + y) * face_w + (lx + x)) * 3;
                        let dk = (y * rw + x) * 3;
                        for c in 0..3 {
                            let v = f32::from(clean[ck + c]) + dr[dk + c] * 255.0;
                            clean[ck + c] = sat8_round_even(v);
                        }
                    }
                }
                dr_list.push(dr);
            }

            // Keep the intermediate 1024 face raster quantization. Only materialize
            // the part touched by each 256 eye tile, including the cubic halo.
            face_to_local.m[0][2] -= ul as f64;
            face_to_local.m[1][2] -= ut as f64;
            let shift_local_to_full = Affine2x3 {
                m: [[1.0, 0.0, ul as f64], [0.0, 1.0, ut as f64]],
            };
            let mut eyes = Vec::with_capacity(pending.len());
            for (pe, dr) in pending.into_iter().zip(dr_list.into_iter()) {
                let local_to_eye = Affine2x3::compose(pe.m_mat, shift_local_to_full);
                let [ax, ay, aw, ah] = pe.aligned_rect;
                let l = ax.saturating_sub(1);
                let t = ay.saturating_sub(1);
                let w = (ax + aw + 2).min(1024) - l;
                let h = (ay + ah + 2).min(1024) - t;
                let aligned = warp_affine_bicubic_u8_rgb(
                    &clean, face_w, face_h, face_to_local, [l, t, w, h],
                );
                let eye_to_patch = Affine2x3 {
                    m: [
                        [aw as f64 / GENERATOR_SIZE as f64, 0.0, (ax - l) as f64],
                        [0.0, ah as f64 / GENERATOR_SIZE as f64, (ay - t) as f64],
                    ],
                };
                let tile_clean_u8 = warp_affine_bicubic_u8_rgb(
                    &aligned, w, h, eye_to_patch, [0, 0, GENERATOR_SIZE, GENERATOR_SIZE],
                );
                let mut tile_clean_nchw = vec![0.0_f32; 3 * GENERATOR_PIXELS];
                for i in 0..GENERATOR_PIXELS {
                    tile_clean_nchw[i] = f32::from(tile_clean_u8[i * 3]) * (1.0 / 255.0);
                    tile_clean_nchw[GENERATOR_PIXELS + i] =
                        f32::from(tile_clean_u8[i * 3 + 1]) * (1.0 / 255.0);
                    tile_clean_nchw[2 * GENERATOR_PIXELS + i] =
                        f32::from(tile_clean_u8[i * 3 + 2]) * (1.0 / 255.0);
                }
                eyes.push(EyeCache {
                    is_left: pe.is_left,
                    rem_local: [
                        pe.rem_rect[0] - ul,
                        pe.rem_rect[1] - ut,
                        pe.rem_rect[2],
                        pe.rem_rect[3],
                    ],
                    inv_local: [
                        pe.inv_rect[0] - ul,
                        pe.inv_rect[1] - ut,
                        pe.inv_rect[2],
                        pe.inv_rect[3],
                    ],
                    dr,
                    tile_clean_u8,
                    tile_clean_nchw,
                    local_to_eye,
                    upper_pts_256: pe.upper_pts_256,
                    lower_brow_256: pe.lower_brow_256,
                });
            }
            if !eyes.is_empty() {
                faces.push(FaceCache {
                    rect: output_rect,
                    role_scale,
                    src,
                    mcommon,
                    eyes,
                    delta: Vec::new(),
                });
            }
        }

        let mut this = Self {
            dir: dir.to_path_buf(),
            cpu_only,
            faces,
            full,
            orientation,
            applied: None,
        };
        // Execute initial Stage 2 directly under the active `StandaloneTarget` retry loop so any
        // GPU init/runtime error degrades cleanly before committing the stage cache.
        this.apply_inner(degree, sub, cancel, Some(target))?;
        Ok(this)
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        sub: SparseSubParams,
        cancel: &CancellationToken,
    ) -> Result<()> {
        self.apply_inner(degree, sub, cancel, None)
    }

    fn apply_inner(
        &mut self,
        degree: f32,
        sub: SparseSubParams,
        cancel: &CancellationToken,
        mut target: Option<&mut pm_ai::session::standalone::StandaloneTarget>,
    ) -> Result<()> {
        let key = AppliedKey::from_inputs(degree, sub);
        if self.applied == Some(key) {
            return Ok(());
        }
        self.applied = None;
        let cfg = normalize_style(key);
        let dir = &self.dir;
        let cpu_only = self.cpu_only;

        for f in &mut self.faces {
            cancel.check()?;
            let (fw, fh) = self.orientation.axes(
                (f.rect[2] - f.rect[0]) as usize, (f.rect[3] - f.rect[1]) as usize,
            );
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let effective_degree = key.degree * f.role_scale;
            if effective_degree <= 1e-4 {
                continue;
            }
            let d_face = piecewise_slider(f64::from(effective_degree), 0.0, 0.4, 1.0);
            let mut work = f.src.clone();

            for eye in &f.eyes {
                cancel.check()?;
                // 1. Apply Stage 1 Remover delta under `Mcommon`.
                let [rx, ry, rw, rh] = eye.rem_local;
                let rem_scale = if cfg.style == EyelidStyle::Single {
                    d_face as f32
                } else {
                    1.0_f32
                };
                for y in 0..rh {
                    for x in 0..rw {
                        let p = (ry + y) * fw + (rx + x);
                        let mc = f32::from(f.mcommon[p]) * (1.0 / 255.0);
                        if mc <= 0.0 {
                            continue;
                        }
                        let wk = p * 3;
                        let dk = (y * rw + x) * 3;
                        let s = rem_scale * mc * 255.0;
                        for c in 0..3 {
                            let val = f32::from(work[wk + c]) + eye.dr[dk + c] * s;
                            work[wk + c] = sat8_round_even(val);
                        }
                    }
                }
                if cfg.style == EyelidStyle::Single {
                    continue;
                }

                // 2. Build 3px anatomical guide & support mask, scale by lid luma `V`.
                let (guide_u8, support_u8) = build_crease_guide(
                    &eye.upper_pts_256,
                    &eye.lower_brow_256,
                    eye.is_left,
                    &cfg,
                );
                let v_luma = measure_top_half_luma(&eye.tile_clean_u8, &guide_u8);
                let g_scale = compute_guide_scale(v_luma, d_face);
                let mut guide_nchw = vec![0.0_f32; GENERATOR_PIXELS];
                for (dst, &g) in guide_nchw.iter_mut().zip(guide_u8.iter()) {
                    if g != 0 {
                        *dst = f32::from(sat8_round_even(f32::from(g) * g_scale as f32))
                            * (1.0 / 255.0);
                    }
                }

                // 3. Stage 2 Generator inference (pure FP32 RGB).
                let dg_hwc = if let Some(t) = target.as_deref_mut() {
                    eyelid_v2::infer_generator_on(dir, &eye.tile_clean_nchw, &guide_nchw, t)?
                } else {
                    eyelid_v2::infer_generator_with_policy(
                        dir,
                        &eye.tile_clean_nchw,
                        &guide_nchw,
                        cpu_only,
                    )?
                };
                let gain = compute_luminance_adaptive_gain(&dg_hwc, &guide_u8, v_luma, d_face);

                // 4. Scale by `gain` and optional below-curve `support` (skipped for `eu`).
                let mut z_tile = vec![0.0_f32; GENERATOR_PIXELS * 3];
                if cfg.style == EyelidStyle::Eu {
                    for (dst, &v) in z_tile.iter_mut().zip(dg_hwc.iter()) {
                        *dst = v * gain;
                    }
                } else {
                    for p in 0..GENERATOR_PIXELS {
                        let s = gain * (f32::from(support_u8[p]) * (1.0 / 255.0));
                        let k = p * 3;
                        z_tile[k] = dg_hwc[k] * s;
                        z_tile[k + 1] = dg_hwc[k + 1] * s;
                        z_tile[k + 2] = dg_hwc[k + 2] * s;
                    }
                }

                // 5. Bicubic inverse `remap` onto `inv_local` under `Mcommon`.
                let [bx, by, bw, bh] = eye.inv_local;
                let m = eye.local_to_eye.m;
                for y in 0..bh {
                    let ly = (by + y) as f64;
                    for x in 0..bw {
                        let p = (by + y) * fw + (bx + x);
                        let mc = f32::from(f.mcommon[p]) * (1.0 / 255.0);
                        if mc <= 0.0 {
                            continue;
                        }
                        let lx = (bx + x) as f64;
                        let u = (m[0][0] * lx + m[0][1] * ly + m[0][2]) as f32;
                        let v = (m[1][0] * lx + m[1][1] * ly + m[1][2]) as f32;
                        if u < -1.0
                            || v < -1.0
                            || u > GENERATOR_SIZE as f32
                            || v > GENERATOR_SIZE as f32
                        {
                            continue;
                        }
                        let dz = sample_bicubic_border(
                            &z_tile,
                            GENERATOR_SIZE,
                            GENERATOR_SIZE,
                            (u * 32.0).round_ties_even() / 32.0,
                            (v * 32.0).round_ties_even() / 32.0,
                            false,
                        );
                        let wk = p * 3;
                        let s = mc * 255.0;
                        for c in 0..3 {
                            let val = f32::from(work[wk + c]) + dz[c] * s;
                            work[wk + c] = sat8_round_even(val);
                        }
                    }
                }
            }

            for y in 0..fh {
                for x in 0..fw {
                    let i = (y * fw + x) * 3;
                    let j = self.orientation.output_offset(fw, fh, x, y);
                    for c in 0..3 {
                        f.delta[j + c] = i16::from(work[i + c]) - i16::from(f.src[i + c]);
                    }
                }
            }
        }
        self.applied = Some(key);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native EyelidV2 material");
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native EyelidV2 material");
        super::project_native_rgb_f32(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_crease_curve_256, EyelidStyle};

    #[test]
    fn crease_length_uses_full_gain_and_anchors_open_medial_corner() {
        let lid = [60.0, 90.0, 120.0, 150.0, 180.0].map(|x| [x, 150.0]);
        let brow = lid.map(|[x, _]| [x, 80.0]);
        // 120 px span: (10 + 15) lateral and (10 - 5) medial become 20 and 4 px.
        for (style, is_left, expected) in [
            (EyelidStyle::Moon, true, (40.0, 184.0)),
            (EyelidStyle::Moon, false, (56.0, 200.0)),
            (EyelidStyle::Open, true, (40.0, 180.0)),
            (EyelidStyle::Open, false, (60.0, 200.0)),
        ] {
            let (xs, _) = compute_crease_curve_256(
                &lid, &brow, is_left, style, 10.0, 0.0, 0.0, 0.0, 15.0, -5.0, 1000,
            );
            assert_eq!((xs[0], xs[999]), expected, "{style:?} is_left={is_left}");
        }
    }
}
