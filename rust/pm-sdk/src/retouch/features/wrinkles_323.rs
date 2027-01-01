//! Native WrinklesMain323 unified 8-zone facial-wrinkle engine (`face_wrinkles.onnx`).
//!
//! Architecture:
//! - Aligns each face via 194-point Umeyama similarity transform to the pinned `1536x1536` template.
//! - Builds `t126 [1,4,1024,1024]` from aligned RGB + nostril-perforated `FaceSkin` support.
//! - Shares one `face_wrinkles.onnx` forward pass per face across all 8 facial wrinkle sliders
//!   (`Yzw`, `Ttw`, `Czw`, `Bbw`, `Ljw`, `Zzw`, `Flw` [incl. L/R split], `Mow`) via an LRU cache.
//! - Computes a unified neural wrinkle envelope `E_wrinkle` (preserving `hard_neg` precision while
//!   reviving `Ljw` cheek creases), an explicit `1024x1024` anatomical organ guard `P_organ`, and
//!   a hierarchical `C^1` Partition-of-Unity (`PoU`) 9-way weighting (`sum_z W_z == 1.0` everywhere)
//!   so feathered boundaries share a single correction budget across all 8 sliders.

use super::*;
use crate::masks::hlf::fill_polygon_u8;
use crate::retouch::params::SparseSubParams;
use anyhow::ensure;
use pm_ai::anatomy::lm194;
use pm_ai::body_parser::FineSemantic;
use pm_ai::wrinkles_323::{
    self, WRINKLES_323_CANON, WRINKLES_323_PIXELS, WRINKLES_323_PLANES, WRINKLES_323_SIDE,
};
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

const TEMPLATE_SHA: &str = "a3e2cb86380cf5050eac56c0430296f97be033de3f00fbbc8f53d92ee386cd06";
const NOSTRIL_RING_IDX: [usize; 7] = [62, 63, 64, 57, 69, 70, 71];
const MIDLINE_KNOT_IDX: [usize; 15] = [153, 193, 192, 191, 190, 54, 55, 56, 57, 58, 78, 89, 107, 108, 125];
const BROW_ARCH_KNOT_IDX: [usize; 9] = [109, 0, 1, 2, 190, 11, 10, 9, 141];
const SHARED_CACHE_CAP: usize = 4;
const POU_ZONE_COUNT: usize = 9;

const POU_IDX_TTW: usize = 0;
const POU_IDX_CZW: usize = 1;
const POU_IDX_YZW: usize = 2;
const POU_IDX_BBW: usize = 3;
const POU_IDX_LJW: usize = 4;
const POU_IDX_MOW: usize = 5;
const POU_IDX_ZZW: usize = 6;
const POU_IDX_FLW_L: usize = 7;
const POU_IDX_FLW_R: usize = 8;

type Points194 = [[f32; 2]; 194];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum Wrinkle323Zone {
    Ttw,
    Czw,
    Yzw,
    Bbw,
    Ljw,
    Mow,
    Zzw,
    Flw,
}

impl Wrinkle323Zone {
    pub(in crate::retouch) const fn from_stage_id(id: StageId) -> Option<Self> {
        match id {
            StageId::ForeheadWrinkles => Some(Self::Ttw),
            StageId::FrownWrinkles => Some(Self::Czw),
            StageId::CrowFeet => Some(Self::Yzw),
            StageId::NasalWrinkles => Some(Self::Bbw),
            StageId::CheekWrinkles => Some(Self::Ljw),
            StageId::MarionetteLines => Some(Self::Mow),
            StageId::PerioralWrinkles => Some(Self::Zzw),
            StageId::NasolabialFolds => Some(Self::Flw),
            _ => None,
        }
    }

    pub(in crate::retouch) const fn to_stage_id(self) -> StageId {
        match self {
            Self::Ttw => StageId::ForeheadWrinkles,
            Self::Czw => StageId::FrownWrinkles,
            Self::Yzw => StageId::CrowFeet,
            Self::Bbw => StageId::NasalWrinkles,
            Self::Ljw => StageId::CheekWrinkles,
            Self::Mow => StageId::MarionetteLines,
            Self::Zzw => StageId::PerioralWrinkles,
            Self::Flw => StageId::NasolabialFolds,
        }
    }

    #[inline]
    const fn is_linear(self) -> bool {
        matches!(self, Self::Ttw | Self::Czw | Self::Mow)
    }
}

struct SharedFaceRun {
    /// Precomputed 9-way `C^1` Partition-of-Unity masks (`W_z * E_wrinkle * P_organ`) on `1024x1024`,
    /// quantized to `u16` (`0..=65535` -> `[0.0, 1.0]`).
    /// Indices: `POU_IDX_{TTW,CZW,YZW,BBW,LJW,MOW,ZZW,FLW_L,FLW_R}`.
    zone_masks_q16: [Vec<u16>; POU_ZONE_COUNT],
    /// Interleaved RGB residual `(t427 - small_1024)` of length `3 * 1024 * 1024`.
    residual: Vec<f32>,
    roi_src: Vec<u8>,
    skin_gate: Vec<f32>,
}

static SHARED_RUNS: Mutex<Option<VecDeque<(u64, Arc<SharedFaceRun>)>>> = Mutex::new(None);
static TEMPLATE_CACHE: std::sync::OnceLock<Mutex<Option<(std::path::PathBuf, pm_cache::FileStamp, Points194)>>> =
    std::sync::OnceLock::new();

pub(crate) fn clear_shared_cache() {
    if let Ok(mut g) = SHARED_RUNS.lock() {
        if let Some(q) = g.as_mut() {
            q.clear();
        }
    }
}

fn lookup_shared_run(key: u64) -> Option<Arc<SharedFaceRun>> {
    let mut g = SHARED_RUNS.lock().ok()?;
    let q = g.as_mut()?;
    let pos = q.iter().position(|(k, _)| *k == key)?;
    let entry = q.remove(pos)?;
    let out = Arc::clone(&entry.1);
    q.push_back(entry);
    Some(out)
}

fn insert_shared_run(key: u64, run: Arc<SharedFaceRun>) {
    if let Ok(mut g) = SHARED_RUNS.lock() {
        let q = g.get_or_insert_with(|| VecDeque::with_capacity(SHARED_CACHE_CAP));
        if let Some(pos) = q.iter().position(|(k, _)| *k == key) {
            q.remove(pos);
        }
        while q.len() >= SHARED_CACHE_CAP {
            q.pop_front();
        }
        q.push_back((key, run));
    }
}

fn digest_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_template(dir: &Path) -> Result<Points194> {
    let path = wrinkles_323::template_path(dir).context("missing WrinklesMain323 LM194 template")?;
    let stamp = pm_cache::FileStamp::from_path(&path)?;
    let cache = TEMPLATE_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(g) = cache.lock() {
        if let Some((cached_path, cached_stamp, pts)) = g.as_ref() {
            if cached_path == &path && *cached_stamp == stamp {
                return Ok(*pts);
            }
        }
    }
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest_hex(&raw) == TEMPLATE_SHA,
        "WrinklesMain323 requires pinned 1536 LM194 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "WrinklesMain323 non-finite template"
    );
    if let Ok(mut g) = cache.lock() {
        *g = Some((path, stamp, pts));
    }
    Ok(pts)
}

#[derive(Clone, Copy)]
struct Sim2D {
    a: f64,
    b: f64,
    // The first column of the linear part is x_sign * [a, b].
    // Landmark indices retain their source-side identity under a crop flip.
    x_sign: f64,
    tx: f64,
    ty: f64,
}

impl Sim2D {
    fn fit(src: &Points194, dst: &Points194, mirrored: bool) -> Result<Self> {
        let x_sign = if mirrored { -1.0 } else { 1.0 };
        let mean = |p: &Points194, c: usize| {
            p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.0
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (x_sign * (f64::from(s[0]) - sx), f64::from(s[1]) - sy);
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        let var = xx + yy;
        ensure!(var > 1e-8, "WrinklesMain323 degenerate 194 landmarks");
        let (a, b) = (dot / var, cross / var);
        let det = a * a + b * b;
        ensure!(det.is_finite() && det > 1e-12, "WrinklesMain323 singular similarity");
        Ok(Self {
            a,
            b,
            x_sign,
            tx: dx - a * x_sign * sx + b * sy,
            ty: dy - b * x_sign * sx - a * sy,
        })
    }

    #[inline]
    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.x_sign * self.b / det);
        Self {
            a,
            b,
            x_sign: self.x_sign,
            tx: -a * self.x_sign * self.tx + b * self.ty,
            ty: -b * self.x_sign * self.tx - a * self.ty,
        }
    }

    #[inline]
    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        self.apply(f64::from(x), f64::from(y)).map(|v| v as f32)
    }

    #[inline]
    fn apply(self, x: f64, y: f64) -> [f64; 2] {
        let x = self.x_sign * x;
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    fn roi(self, full: (u32, u32)) -> Option<[u32; 4]> {
        let inv = self.inverse();
        let side = WRINKLES_323_CANON as f64;
        let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for (cx, cy) in [(0.0, 0.0), (side, 0.0), (0.0, side), (side, side)] {
            let [px, py] = inv.apply(cx, cy);
            x0 = x0.min(px.floor() as i64);
            y0 = y0.min(py.floor() as i64);
            x1 = x1.max(px.ceil() as i64 + 1);
            y1 = y1.max(py.ceil() as i64 + 1);
        }
        let l = x0.clamp(0, full.0 as i64 - 1) as u32;
        let t = y0.clamp(0, full.1 as i64 - 1) as u32;
        let r = x1.clamp(0, full.0 as i64 - 1) as u32;
        let b = y1.clamp(0, full.1 as i64 - 1) as u32;
        if r.saturating_sub(l) < 10 || b.saturating_sub(t) < 10 {
            return None;
        }
        Some([l, t, r, b])
    }
}

/// Worker slider curve (`ml/scripts/wrinkles_v1_pipeline.py::wrinkle_gain`).
#[inline]
fn wrinkle_gain(strength: f32, linear: bool) -> f32 {
    let x = strength.clamp(0.0, 1.0);
    if x <= 0.001 {
        return 0.0;
    }
    if linear {
        return x;
    }
    let s = x * x;
    // The worker checks the effective gain again before dispatching the zone.
    if s <= 0.001 {
        return 0.0;
    }
    if s > 0.4 && s < 0.8 {
        let t = (s - 0.4) / 0.4;
        return 0.4 + 0.4 * (t * t * (3.0 - 2.0 * t));
    }
    s
}

#[inline]
fn reflect101(mut i: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    while i < 0 || i >= len {
        i = if i < 0 { -i } else { 2 * len - i - 2 };
    }
    i as usize
}

/// Separable `cv2.blur(src, (kx, ky), BORDER_REFLECT_101)` in parallel.
fn box_blur_reflect101_f32(src: &[f32], w: usize, h: usize, kx: usize, ky: usize) -> Vec<f32> {
    let mut tmp = if kx <= 1 {
        src.to_vec()
    } else {
        let ax = (kx / 2) as isize;
        let inv = 1.0 / kx as f32;
        let mut buf = vec![0.0_f32; w * h];
        buf.par_chunks_exact_mut(w)
            .zip(src.par_chunks_exact(w))
            .for_each(|(d, s)| {
                let mut sum = 0.0_f64;
                for i in 0..kx {
                    sum += f64::from(s[reflect101(i as isize - ax, w as isize)]);
                }
                for x in 0..w {
                    d[x] = (sum as f32) * inv;
                    let add = s[reflect101(x as isize + kx as isize - ax, w as isize)];
                    let sub = s[reflect101(x as isize - ax, w as isize)];
                    sum += f64::from(add) - f64::from(sub);
                }
            });
        buf
    };
    if ky <= 1 {
        return tmp;
    }
    let ay = (ky / 2) as isize;
    let inv = 1.0 / ky as f32;
    let mut out_t = vec![0.0_f32; w * h];
    out_t.par_chunks_exact_mut(h).enumerate().for_each(|(x, col)| {
        let mut sum = 0.0_f64;
        for i in 0..ky {
            sum += f64::from(tmp[reflect101(i as isize - ay, h as isize) * w + x]);
        }
        for y in 0..h {
            col[y] = (sum as f32) * inv;
            let add = tmp[reflect101(y as isize + ky as isize - ay, h as isize) * w + x];
            let sub = tmp[reflect101(y as isize - ay, h as isize) * w + x];
            sum += f64::from(add) - f64::from(sub);
        }
    });
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = out_t[x * h + y];
        }
    });
    tmp
}

/// Separable `cv2.blur(src, (k, k), BORDER_CONSTANT, borderValue=0)`.
fn box_blur_zero_f32(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    if k <= 1 {
        return src.to_vec();
    }
    let r = (k / 2) as isize;
    let inv = 1.0 / k as f32;
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            let mut sum = 0.0_f64;
            for i in 0..k {
                let idx = i as isize - r;
                if idx >= 0 && (idx as usize) < w {
                    sum += f64::from(s[idx as usize]);
                }
            }
            for x in 0..w {
                d[x] = (sum as f32) * inv;
                let add_i = x as isize + k as isize - r;
                let sub_i = x as isize - r;
                if add_i >= 0 && (add_i as usize) < w {
                    sum += f64::from(s[add_i as usize]);
                }
                if sub_i >= 0 && (sub_i as usize) < w {
                    sum -= f64::from(s[sub_i as usize]);
                }
            }
        });
    let mut out_t = vec![0.0_f32; w * h];
    out_t.par_chunks_exact_mut(h).enumerate().for_each(|(x, col)| {
        let mut sum = 0.0_f64;
        for i in 0..k {
            let idx = i as isize - r;
            if idx >= 0 && (idx as usize) < h {
                sum += f64::from(tmp[idx as usize * w + x]);
            }
        }
        for y in 0..h {
            col[y] = (sum as f32) * inv;
            let add_i = y as isize + k as isize - r;
            let sub_i = y as isize - r;
            if add_i >= 0 && (add_i as usize) < h {
                sum += f64::from(tmp[add_i as usize * w + x]);
            }
            if sub_i >= 0 && (sub_i as usize) < h {
                sum -= f64::from(tmp[sub_i as usize * w + x]);
            }
        }
    });
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = out_t[x * h + y];
        }
    });
    tmp
}

/// O(N) 1D sliding-window max/min using a monotonic deque (handles arbitrary kernel sizes fast).
fn morph_1d_f32(src: &[f32], dst: &mut [f32], k: usize, is_max: bool, dq: &mut VecDeque<usize>) {
    let n = src.len();
    let r = k / 2;
    dq.clear();
    let mut right = 0usize;
    for i in 0..n {
        let hi = (i + r).min(n - 1);
        while right <= hi {
            let v = src[right];
            while let Some(&back) = dq.back() {
                if (is_max && src[back] <= v) || (!is_max && src[back] >= v) {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(right);
            right += 1;
        }
        let lo = i.saturating_sub(r);
        while let Some(&front) = dq.front() {
            if front < lo {
                dq.pop_front();
            } else {
                break;
            }
        }
        dst[i] = src[*dq.front().unwrap()];
    }
}

fn morph_box_f32(src: &[f32], w: usize, h: usize, k: usize, is_max: bool) -> Vec<f32> {
    if k <= 1 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            let mut dq = VecDeque::with_capacity(k + 1);
            morph_1d_f32(s, d, k, is_max, &mut dq);
        });
    let mut out_t = vec![0.0_f32; w * h];
    out_t.par_chunks_exact_mut(h).enumerate().for_each(|(x, col)| {
        let mut s = vec![0.0_f32; h];
        for y in 0..h {
            s[y] = tmp[y * w + x];
        }
        let mut dq = VecDeque::with_capacity(k + 1);
        morph_1d_f32(&s, col, k, is_max, &mut dq);
    });
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = out_t[x * h + y];
        }
    });
    tmp
}

/// O(N) binary box dilation (`cv2.dilate(bin, ones((k, k)))`).
fn dilate_binary_u8(src: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    let r = k / 2;
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            let mut count = 0usize;
            for &v in &s[..=r.min(w - 1)] {
                count += usize::from(v != 0);
            }
            for x in 0..w {
                d[x] = u8::from(count > 0);
                if x >= r {
                    count -= usize::from(s[x - r] != 0);
                }
                if x + r + 1 < w {
                    count += usize::from(s[x + r + 1] != 0);
                }
            }
        });
    let mut out_t = vec![0u8; w * h];
    out_t.par_chunks_exact_mut(h).enumerate().for_each(|(x, col)| {
        let mut count = 0usize;
        for y in 0..=r.min(h - 1) {
            count += usize::from(tmp[y * w + x] != 0);
        }
        for y in 0..h {
            col[y] = u8::from(count > 0);
            if y >= r {
                count -= usize::from(tmp[(y - r) * w + x] != 0);
            }
            if y + r + 1 < h {
                count += usize::from(tmp[(y + r + 1) * w + x] != 0);
            }
        }
    });
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = out_t[x * h + y];
        }
    });
    tmp
}

fn warp_affine_u8(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    dst_w: usize,
    dst_h: usize,
    dst_to_src: Sim2D,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * ch];
    let sw_i = sw as isize;
    let sh_i = sh as isize;
    out.par_chunks_exact_mut(dst_w * ch)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f64;
            for x in 0..dst_w {
                let [sx, sy] = dst_to_src.apply(x as f64, yf);
                if sx < -1.0 || sy < -1.0 || sx > sw as f64 || sy > sh as f64 {
                    continue;
                }
                let x0 = sx.floor() as isize;
                let y0 = sy.floor() as isize;
                let fx = (sx - x0 as f64) as f32;
                let fy = (sy - y0 as f64) as f32;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let get = |px: isize, py: isize, c: usize| -> f32 {
                    if px >= 0 && px < sw_i && py >= 0 && py < sh_i {
                        f32::from(src[(py as usize * sw + px as usize) * ch + c])
                    } else {
                        0.0
                    }
                };
                for c in 0..ch {
                    let v = get(x0, y0, c) * w00
                        + get(x0 + 1, y0, c) * w10
                        + get(x0, y0 + 1, c) * w01
                        + get(x0 + 1, y0 + 1, c) * w11;
                    row[x * ch + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}

fn resize_linear_u8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * ch];
    let sx_r = sw as f64 / dw as f64;
    let sy_r = sh as f64 / dh as f64;
    let sw_m = (sw - 1) as isize;
    let sh_m = (sh - 1) as isize;
    out.par_chunks_exact_mut(dw * ch)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = (y as f64 + 0.5) * sy_r - 0.5;
            let y0 = (fy.floor() as isize).clamp(0, sh_m) as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = (fy - fy.floor()).clamp(0.0, 1.0) as f32;
            let wy0 = 1.0 - wy;
            for x in 0..dw {
                let fx = (x as f64 + 0.5) * sx_r - 0.5;
                let x0 = (fx.floor() as isize).clamp(0, sw_m) as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = (fx - fx.floor()).clamp(0.0, 1.0) as f32;
                let wx0 = 1.0 - wx;
                let i00 = (y0 * sw + x0) * ch;
                let i10 = (y0 * sw + x1) * ch;
                let i01 = (y1 * sw + x0) * ch;
                let i11 = (y1 * sw + x1) * ch;
                for c in 0..ch {
                    let top = f32::from(src[i00 + c]) * wx0 + f32::from(src[i10 + c]) * wx;
                    let bot = f32::from(src[i01 + c]) * wx0 + f32::from(src[i11 + c]) * wx;
                    row[x * ch + c] = (top * wy0 + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}

/// Exact `select_ttw` (`wrinkles_v1_pipeline.py:193`).
fn select_ttw(p_raw: &[[i32; 2]; 194], gate: &[f32], c1: &[f32], c2: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let y = p_raw[54][1].clamp(0, n as i32 - 1) as usize;
    let h = (y + 10).min(n - 1);
    let b = p_raw[190][1].clamp(0, h as i32) as usize;
    let mut l = p_raw[2][0].clamp(0, n as i32) as usize;
    let mut r = p_raw[11][0].clamp(0, n as i32) as usize;
    if l > r {
        std::mem::swap(&mut l, &mut r);
    }
    let mut g = vec![0.0_f32; n * n];
    if h > 0 {
        g[..h * n].copy_from_slice(&c2[..h * n]);
    }
    if b > 0 {
        g[..b * n].fill(1.0);
    }
    let band_lo = b.saturating_sub(10);
    if band_lo < h {
        let blurred = box_blur_reflect101_f32(&g, n, n, 21, 21);
        g[band_lo * n..h * n].copy_from_slice(&blurred[band_lo * n..h * n]);
    }
    if h > 0 && l < r {
        for row in 0..h {
            let base = row * n;
            for col in l..r {
                g[base + col] = (g[base + col] - c1[base + col]).max(0.0);
            }
        }
    }
    let edge_lo = h.saturating_sub(22);
    let edge_hi = h.saturating_sub(1);
    if edge_lo < edge_hi {
        // 1D vertical box blur of step ramp `(row < y)` with kernel 21, reflect101.
        let mut ramp_col = vec![0.0_f32; n];
        for row in 0..y.min(n) {
            ramp_col[row] = 1.0;
        }
        let ramp_blur = box_blur_reflect101_f32(&ramp_col, 1, n, 1, 21);
        for row in edge_lo..edge_hi {
            let mult = ramp_blur[row];
            let base = row * n;
            for col in 0..n {
                g[base + col] *= mult;
            }
        }
    }
    for i in 0..n * n {
        g[i] *= gate[i];
    }
    g
}

/// Exact `select_czw` (`wrinkles_v1_pipeline.py:217`).
fn select_czw(p_raw: &[[i32; 2]; 194], gate: &[f32], c1: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let x0 = p_raw[2][0].max(0) as usize;
    let y0 = p_raw[193][1].max(0) as usize;
    let x1 = p_raw[11][0].clamp(0, n as i32 - 1) as usize;
    let y1 = p_raw[55][1].clamp(0, n as i32 - 1) as usize;
    let (lx, rx) = if x0 < x1 { (x0, x1) } else { (x1, x0) };
    let (ty, by) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
    let mut g = vec![0.0_f32; n * n];
    if lx < rx && ty < by {
        for row in ty..by.min(n) {
            let base = row * n;
            g[base + lx..base + rx.min(n)].fill(1.0);
        }
    }
    let ex0 = lx.saturating_sub(10);
    let ey0 = ty.saturating_sub(10);
    let ex1 = (rx + 10).min(n - 1);
    let ey1 = (by + 10).min(n - 1);
    let mut out = vec![0.0_f32; n * n];
    if ex0 < ex1 && ey0 < ey1 {
        let blurred = box_blur_reflect101_f32(&g, n, n, 21, 21);
        for row in ey0..ey1 {
            let base = row * n;
            for col in ex0..ex1 {
                let i = base + col;
                out[i] = blurred[i] * c1[i] * gate[i];
            }
        }
    }
    out
}

/// Exact `select_yzw` (`wrinkles_v1_pipeline.py:255`).
fn select_yzw(
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c4: &[f32],
    c5: &[f32],
    c7: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let px59 = p_raw[59][0].clamp(0, n as i32 - 1) as usize;
    let px66 = p_raw[66][0].clamp(0, n as i32 - 1) as usize;
    let py113 = p_raw[113][1].clamp(0, n as i32 - 1) as usize;
    let py137 = p_raw[137][1].clamp(0, n as i32 - 1) as usize;

    let l_pad = (0, 0, (px59 + 25).min(n - 1), (py113 + 25).min(n - 1));
    let r_pad = (px66.saturating_sub(25), 0, n, (py137 + 25).min(n - 1));

    let c4_d31 = morph_box_f32(c4, n, n, 31, true);
    let mut v14 = vec![0.0_f32; n * n];
    for (x0, y0, x1, y1) in [l_pad, r_pad] {
        if x0 < x1 && y0 < y1 {
            for row in y0..y1 {
                let base = row * n;
                v14[base + x0..base + x1].copy_from_slice(&c4_d31[base + x0..base + x1]);
            }
        }
    }

    let mut v20 = vec![0u8; n * n];
    for (x0, y0, x1, y1) in [(0, 0, px59, py113), (px66, 0, n, py137)] {
        if x0 < x1 && y0 < y1 {
            for row in y0..y1 {
                let base = row * n;
                for col in x0..x1 {
                    let i = base + col;
                    let gt = gate[i];
                    let d = c5[i] - v14[i];
                    let s1 = if d > 0.0 { gt * d } else { d };
                    let c7s = c7[i];
                    let s = if c7s > 0.0 { s1.max(gt * c7s) } else { s1 };
                    if gt > 0.0 && s > 0.01 {
                        v20[i] = 1;
                    }
                }
            }
        }
    }

    let v20_d51 = dilate_binary_u8(&v20, n, n, 51);
    let mut v20_dil = vec![0u8; n * n];
    for (x0, y0, x1, y1) in [l_pad, r_pad] {
        if x0 < x1 && y0 < y1 {
            for row in y0..y1 {
                let base = row * n;
                v20_dil[base + x0..base + x1].copy_from_slice(&v20_d51[base + x0..base + x1]);
            }
        }
    }

    let py2 = p_raw[2][1].clamp(0, n as i32 - 1) as usize;
    let py114 = p_raw[114][1].clamp(0, n as i32 - 1) as usize;
    let (ly0, ly1) = if py2 <= py114 { (py2, py114) } else { (py114, py2) };
    let py11 = p_raw[11][1].clamp(0, n as i32 - 1) as usize;
    let py136 = p_raw[136][1].clamp(0, n as i32 - 1) as usize;
    let (ry0, ry1) = if py11 <= py136 { (py11, py136) } else { (py136, py11) };

    let mut masked = vec![0.0_f32; n * n];
    if px59 > 0 && ly0 < ly1 {
        for row in ly0..ly1 {
            let base = row * n;
            for col in 0..px59 {
                masked[base + col] = f32::from(v20_dil[base + col]);
            }
        }
    }
    if px66 < n && ry0 < ry1 {
        for row in ry0..ry1 {
            let base = row * n;
            for col in px66..n {
                masked[base + col] = f32::from(v20_dil[base + col]);
            }
        }
    }

    let blurred = box_blur_reflect101_f32(&masked, n, n, 21, 21);
    let mut out = vec![0.0_f32; n * n];
    for (ix0, iy0, ix1, iy1) in [(0, ly0, px59, ly1), (px66, ry0, n, ry1)] {
        if ix0 >= ix1 || iy0 >= iy1 {
            continue;
        }
        let ex0 = ix0.saturating_sub(10);
        let ey0 = iy0.saturating_sub(10);
        let ex1 = (ix1 + 10).min(n - 1);
        let ey1 = (iy1 + 10).min(n - 1);
        for row in ey0..ey1 {
            let base = row * n;
            for col in ex0..ex1 {
                let i = base + col;
                out[i] = out[i].max(blurred[i] * gate[i]);
            }
        }
    }
    out
}

/// Exact `select_bbw` (`wrinkles_v1_pipeline.py:330`).
fn select_bbw(
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c1: &[f32],
    c4: &[f32],
    c8: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let mut px0 = p_raw[22][0].max(15) as usize - 15;
    let mut py0 = p_raw[190][1].max(15) as usize - 15;
    let mut px1 = (p_raw[40][0] + 15).clamp(0, n as i32 - 1) as usize;
    let mut py1 = (p_raw[57][1] + 15).clamp(0, n as i32 - 1) as usize;
    if px0 > px1 {
        std::mem::swap(&mut px0, &mut px1);
    }
    if py0 > py1 {
        std::mem::swap(&mut py0, &mut py1);
    }
    let mut out = vec![0.0_f32; n * n];
    if px1 <= px0 || py1 <= py0 {
        return out;
    }
    let v13 = morph_box_f32(c1, n, n, 11, false);
    let mut v16 = vec![0u8; n * n];
    for row in py0..py1 {
        let base = row * n;
        for col in px0..px1 {
            let i = base + col;
            if gate[i] > 0.0 && ((c8[i] - v13[i]) - c4[i]) > 0.0 {
                v16[i] = 1;
            }
        }
    }
    let v16_d = dilate_binary_u8(&v16, n, n, 21);

    let mut ix0 = p_raw[22][0].clamp(0, n as i32 - 1) as usize;
    let mut iy0 = p_raw[190][1].clamp(0, n as i32 - 1) as usize;
    let mut ix1 = p_raw[40][0].clamp(0, n as i32 - 1) as usize;
    let mut iy1 = p_raw[57][1].clamp(0, n as i32 - 1) as usize;
    if ix0 > ix1 {
        std::mem::swap(&mut ix0, &mut ix1);
    }
    if iy0 > iy1 {
        std::mem::swap(&mut iy0, &mut iy1);
    }
    let mut feathered = vec![0.0_f32; n * n];
    if ix1 > ix0 && iy1 > iy0 {
        let h = iy1 - iy0;
        let w = ix1 - ix0;
        let k = (0.07_f32 * w as f32) as usize;
        for dy in 0..h {
            let row = iy0 + dy;
            let base = row * n;
            for dx in 0..w {
                let v = f32::from(v16_d[base + ix0 + dx]);
                let wt = if k > 0 {
                    let dist = dx.min(w - dx).min(dy.min(h - dy));
                    ((255 * dist) / k).min(255) as f32 / 255.0
                } else {
                    1.0
                };
                feathered[base + ix0 + dx] = v * wt;
            }
        }
    }
    let blurred = box_blur_reflect101_f32(&feathered, n, n, 21, 21);
    for row in py0..py1 {
        let base = row * n;
        for col in px0..px1 {
            let i = base + col;
            out[i] = blurred[i] * gate[i];
        }
    }
    out
}

/// Exact `select_ljw` (`wrinkles_v1_pipeline.py:376`).
fn select_ljw(
    f32_pts: &Points194,
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c4: &[f32],
    c6: &[f32],
    scale: f32,
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let start = (p_raw[55][1] - 15).clamp(0, n as i32 - 1) as usize;
    let score = if scale > 3.5 && scale < 3.51 {
        morph_box_f32(c6, n, n, 11, true)
    } else {
        let c4_d = morph_box_f32(c4, n, n, 11, true);
        c6.iter()
            .zip(&c4_d)
            .map(|(&a, &b)| (a - b).max(0.0))
            .collect()
    };
    let thresh = if scale > 1.83 && scale < 1.84 { 0.0_f32 } else { 0.05_f32 };

    let dx_l = f64::from(f32_pts[54][0] - f32_pts[109][0]);
    let dy_l = f64::from(f32_pts[54][1] - f32_pts[109][1]);
    let dx_r = f64::from(f32_pts[54][0] - f32_pts[141][0]);
    let dy_r = f64::from(f32_pts[54][1] - f32_pts[141][1]);
    let ratio = (dx_l.hypot(dy_l) / dx_r.hypot(dy_r).max(1e-12)) as f32;
    let top = if ratio < 0.25 || ratio > 4.0 {
        p_raw[110][1].min(p_raw[140][1]).clamp(0, n as i32 - 1) as usize
    } else {
        p_raw[55][1].clamp(0, n as i32 - 1) as usize
    };

    let mut keep = vec![0u8; n * n];
    let top_row = start.max(top).min(n);
    keep[top_row * n..].fill(1);
    let mut ml = p_raw[75][0].clamp(0, n as i32 - 1) as usize;
    let mut mr = p_raw[81][0].clamp(0, n as i32 - 1) as usize;
    if ml > mr {
        std::mem::swap(&mut ml, &mut mr);
    }
    let mouth_y = p_raw[64][1].min(p_raw[71][1]).clamp(0, n as i32 - 1) as usize;
    for row in mouth_y..n {
        let base = row * n;
        keep[base + ml..base + mr].fill(0);
    }
    let nose_idx = [60, 61, 62, 63, 64, 58, 71, 70, 69, 68, 67];
    let nose_poly: Vec<[f32; 2]> = nose_idx
        .iter()
        .map(|&i| [p_raw[i][0] as f32, p_raw[i][1] as f32])
        .collect();
    fill_polygon_u8(&mut keep, n, n, &nose_poly, 0);

    let masked: Vec<f32> = (0..n * n)
        .map(|i| {
            if keep[i] != 0 && score[i] * gate[i] > thresh {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let mut cheek = box_blur_reflect101_f32(&masked, n, n, 21, 21);
    cheek[..start * n].fill(0.0);
    for i in 0..n * n {
        cheek[i] *= gate[i];
    }
    cheek
}

/// Exact `select_mow` (`wrinkles_v1_pipeline.py:407`).
fn select_mow(
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c0: &[f32],
    c3: &[f32],
    c6: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let mut ox0 = (p_raw[119][0] - 10).max(0) as usize;
    let mut ox1 = (p_raw[131][0] + 10).clamp(0, n as i32 - 1) as usize;
    if ox0 > ox1 {
        std::mem::swap(&mut ox0, &mut ox1);
    }
    let oy0 = (p_raw[58][1] - 10).clamp(0, n as i32 - 1) as usize;
    let oy1 = n;

    let mut ix0 = p_raw[119][0].clamp(0, n as i32 - 1) as usize;
    let mut ix1 = p_raw[131][0].clamp(0, n as i32 - 1) as usize;
    if ix0 > ix1 {
        std::mem::swap(&mut ix0, &mut ix1);
    }
    let iy0 = p_raw[58][1].clamp(0, n as i32 - 1) as usize;

    let mut out = vec![0.0_f32; n * n];
    if ox0 >= ox1 || oy0 >= oy1 {
        return out;
    }
    let mut kept = vec![0.0_f32; n * n];
    if ix0 < ix1 && iy0 < n {
        for row in iy0..n {
            let base = row * n;
            for col in ix0..ix1 {
                let i = base + col;
                if ((c3[i] - c6[i]) - c0[i]) > 0.0 {
                    kept[i] = 1.0;
                }
            }
        }
    }
    let blurred = box_blur_reflect101_f32(&kept, n, n, 21, 21);
    for row in oy0..oy1 {
        let base = row * n;
        for col in ox0..ox1 {
            let i = base + col;
            out[i] = blurred[i] * gate[i];
        }
    }
    out
}

/// Exact `select_zzw` (`wrinkles_v1_pipeline.py:438`).
fn select_zzw(f32_pts: &Points194, p_raw: &[[i32; 2]; 194], gate: &[f32], c0: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let mut ix0 = ((f32_pts[73][0] / 1.5 - 100.0).trunc() as i32).max(0) as usize;
    let mut ix1 = ((f32_pts[83][0] / 1.5 + 100.0).trunc() as i32).clamp(0, n as i32 - 1) as usize;
    if ix0 > ix1 {
        std::mem::swap(&mut ix0, &mut ix1);
    }
    let mut iy0 = p_raw[57][1].max(0) as usize;
    let mut iy1 = p_raw[125][1].clamp(0, n as i32 - 1) as usize;
    if iy0 > iy1 {
        std::mem::swap(&mut iy0, &mut iy1);
    }
    let ox0 = ix0.saturating_sub(5);
    let oy0 = iy0.saturating_sub(5);
    let ox1 = (ix1 + 5).min(n - 1);
    let oy1 = (iy1 + 5).min(n - 1);
    let mut out = vec![0.0_f32; n * n];
    if ox0 >= ox1 || oy0 >= oy1 {
        return out;
    }
    let mut kept = vec![0.0_f32; n * n];
    if ix0 < ix1 && iy0 < iy1 {
        for row in iy0..iy1 {
            let base = row * n;
            for col in ix0..ix1 {
                let i = base + col;
                if c0[i] * gate[i] > 0.01 {
                    kept[i] = 1.0;
                }
            }
        }
    }
    let blurred = box_blur_reflect101_f32(&kept, n, n, 11, 11);
    for row in oy0..oy1 {
        let base = row * n;
        for col in ox0..ox1 {
            let i = base + col;
            out[i] = blurred[i] * gate[i];
        }
    }
    out
}

/// Continuous un-split `select_flw` envelope used inside the unified neural wrinkle envelope
/// `E_wrinkle`. Smoothstep + soft max filter + box blur avoids bistable lobe drops on 1-px
/// shifts while `build_anatomical_pou_1024` already isolates `POU_IDX_FLW_L` / `POU_IDX_FLW_R`.
fn select_flw_combined(gate: &[f32], c4: &[f32], c6: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let raw: Vec<f32> = (0..n * n)
        .map(|i| {
            let s4 = smoothstep_f32(0.35, 0.65, c4[i]);
            smoothstep_f32(0.02, 0.12, gate[i] * (s4 - c6[i]).max(0.0))
        })
        .collect();
    let grown = morph_box_f32(&raw, n, n, 21, true);
    let blurred = box_blur_zero_f32(&grown, n, n, 21);
    blurred.into_iter().zip(gate).map(|(b, &g)| b * g).collect()
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn point_to_segment_dist(px: f32, py: f32, a: [f32; 2], b: [f32; 2]) -> f32 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let denom = (vx * vx + vy * vy).max(1e-6);
    let t = (((px - a[0]) * vx + (py - a[1]) * vy) / denom).clamp(0.0, 1.0);
    let cx = a[0] + t * vx;
    let cy = a[1] + t * vy;
    (px - cx).hypot(py - cy)
}

/// Piecewise-linear clamped interpolation (`np.interp`) over knots sorted ascending by key `k`.
fn interp_sorted_knots(x: f32, knots: &[(f32, f32)]) -> f32 {
    if knots.is_empty() {
        return 0.0;
    }
    if x <= knots[0].0 {
        return knots[0].1;
    }
    let last = knots.len() - 1;
    if x >= knots[last].0 {
        return knots[last].1;
    }
    for i in 0..last {
        let (x0, y0) = knots[i];
        let (x1, y1) = knots[i + 1];
        if x <= x1 {
            let dx = x1 - x0;
            if dx <= 1e-6 {
                return y1;
            }
            let t = (x - x0) / dx;
            return y0 + (y1 - y0) * t;
        }
    }
    knots[last].1
}

/// Exact O(N) Felzenszwalb-Huttenlocher 1D squared Euclidean distance transform.
fn dt_1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        let qf = q as f32;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for q in 0..n {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let d = qf - v[k] as f32;
        out[q] = d * d + f[v[k]];
    }
}

/// Exact 2D Euclidean distance to the nearest non-zero pixel in `mask_u8` (`0.0` inside mask).
fn euclidean_distance_transform_outside(mask_u8: &[u8], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    if !mask_u8.iter().any(|&v| v != 0) {
        return vec![1.0e6_f32; n];
    }
    let inf = 1.0e12_f32;
    let mut row_dt = vec![0.0_f32; n];
    row_dt
        .par_chunks_exact_mut(w)
        .zip(mask_u8.par_chunks_exact(w))
        .for_each(|(dst, src)| {
            let mut f = vec![0.0_f32; w];
            for x in 0..w {
                f[x] = if src[x] != 0 { 0.0 } else { inf };
            }
            let mut v = vec![0usize; w];
            let mut z = vec![0.0_f32; w + 1];
            dt_1d_sq(&f, dst, &mut v, &mut z);
        });
    let mut col_t = vec![0.0_f32; n];
    col_t.par_chunks_exact_mut(h).enumerate().for_each(|(x, dst)| {
        let mut f = vec![0.0_f32; h];
        for y in 0..h {
            f[y] = row_dt[y * w + x];
        }
        let mut v = vec![0usize; h];
        let mut z = vec![0.0_f32; h + 1];
        dt_1d_sq(&f, dst, &mut v, &mut z);
    });
    let mut out = vec![0.0_f32; n];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = col_t[x * h + y].max(0.0).sqrt();
        }
    });
    out
}

/// Separable 9x9 Gaussian blur (`sigma = 2.0`, `BORDER_REFLECT_101`), matching `cv2.GaussianBlur(..., (9,9), 2.0)`.
fn gaussian_blur_9x9_sigma2_f32(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    // Unnormalized exp(-d^2 / (2 * 2.0^2)) for d in -4..=4, normalized to sum == 1.0.
    const K: [f32; 9] = [
        0.027_630_55,
        0.066_282_25,
        0.123_831_54,
        0.180_173_82,
        0.204_163_69,
        0.180_173_82,
        0.123_831_54,
        0.066_282_25,
        0.027_630_55,
    ];
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(dst, row)| {
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (ki, &kw) in K.iter().enumerate() {
                    let sx = reflect101(x as isize + ki as isize - 4, w as isize);
                    acc += row[sx] * kw;
                }
                dst[x] = acc;
            }
        });
    let mut out = vec![0.0_f32; w * h];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let ys: [usize; 9] = std::array::from_fn(|ki| reflect101(y as isize + ki as isize - 4, h as isize));
        for x in 0..w {
            let mut acc = 0.0_f32;
            for ki in 0..9 {
                acc += tmp[ys[ki] * w + x] * K[ki];
            }
            row[x] = acc;
        }
    });
    out
}

/// Build the exact hierarchical `C^1` Partition-of-Unity 9-way weights `W_z` (summing to `1.0`
/// identically at every pixel on `1024x1024`) and explicit anatomical organ guard `P_organ`.
fn build_anatomical_pou_1024(f_pts1536: &Points194) -> ([Vec<f32>; POU_ZONE_COUNT], Vec<f32>) {
    let n = WRINKLES_323_SIDE;
    let pts: Points194 = std::array::from_fn(|i| [f_pts1536[i][0] / 1.5, f_pts1536[i][1] / 1.5]);

    let mean_pts = |slice: &[[f32; 2]]| -> [f32; 2] {
        let inv = 1.0 / slice.len().max(1) as f32;
        let (mut sx, mut sy) = (0.0_f32, 0.0_f32);
        for &[x, y] in slice {
            sx += x;
            sy += y;
        }
        [sx * inv, sy * inv]
    };
    let le_ctr = mean_pts(&pts[18..26]);
    let re_ctr = mean_pts(&pts[36..44]);
    let ie = (re_ctr[0] - le_ctr[0]).hypot(re_ctr[1] - le_ctr[1]).max(1.0);

    let h = (0.028 * ie).max(4.0);
    let h_mid = (0.012 * ie).max(2.5);
    let h_comm = (0.022 * ie).max(3.5);

    // 1D precomputed anatomical curves along rows (`y`) or columns (`x`).
    let mut mid_knots: Vec<(f32, f32)> = MIDLINE_KNOT_IDX.iter().map(|&i| (pts[i][1], pts[i][0])).collect();
    mid_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let x_mid: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &mid_knots)).collect();

    let brow_top_y = 0.5 * (pts[2][1] + pts[11][1]);
    let glab_top_y = brow_top_y - 0.07 * ie;
    let nasion_y = 0.65 * pts[54][1] + 0.35 * pts[55][1];
    let mut czw_lx = 0.5 * (pts[2][0] + pts[22][0]);
    let mut czw_rx = 0.5 * (pts[11][0] + pts[40][0]);
    if czw_lx > czw_rx {
        std::mem::swap(&mut czw_lx, &mut czw_rx);
    }

    let mut brow_knots: Vec<(f32, f32)> = BROW_ARCH_KNOT_IDX.iter().map(|&i| (pts[i][0], pts[i][1])).collect();
    brow_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let in_czw_x_row: Vec<f32> = (0..n)
        .map(|x| {
            let px = x as f32 + 0.5;
            smoothstep_f32(czw_lx - h, czw_lx + h, px) * (1.0 - smoothstep_f32(czw_rx - h, czw_rx + h, px))
        })
        .collect();
    let y_upper_cut_row: Vec<f32> = (0..n)
        .map(|x| {
            let px = x as f32 + 0.5;
            let y_brow = interp_sorted_knots(px, &brow_knots);
            let c = in_czw_x_row[x];
            c * nasion_y + (1.0 - c) * y_brow
        })
        .collect();

    // Split 2: BBW nasal dorsum sidewalls.
    let bbw_bot_y = 0.45 * pts[56][1] + 0.55 * pts[57][1];
    let mut nose_lw_knots = [
        (pts[54][1], pts[22][0] + 0.25 * (pts[59][0] - pts[22][0])),
        (pts[59][1], pts[59][0] - 0.03 * ie),
        (pts[60][1], pts[60][0] - 0.04 * ie),
        (pts[62][1], pts[62][0] - 0.03 * ie),
    ];
    nose_lw_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut nose_rw_knots = [
        (pts[54][1], pts[40][0] - 0.25 * (pts[40][0] - pts[66][0])),
        (pts[66][1], pts[66][0] + 0.03 * ie),
        (pts[67][1], pts[67][0] + 0.04 * ie),
        (pts[69][1], pts[69][0] + 0.03 * ie),
    ];
    nose_rw_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nose_lw: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &nose_lw_knots)).collect();
    let nose_rw: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &nose_rw_knots)).collect();

    // Split 3: YZW infraorbital rim curve.
    let mut orb_knots = [
        (pts[109][0] - 0.10 * ie, pts[18][1] + 0.30 * ie),
        (pts[18][0], pts[18][1] + 0.26 * ie),
        (pts[24][0], pts[24][1] + 0.21 * ie),
        (pts[22][0], pts[22][1] + 0.15 * ie),
        (0.5 * (pts[54][0] + pts[55][0]), pts[55][1] + 0.05 * ie),
        (pts[40][0], pts[40][1] + 0.15 * ie),
        (pts[42][0], pts[42][1] + 0.21 * ie),
        (pts[36][0], pts[36][1] + 0.26 * ie),
        (pts[141][0] + 0.10 * ie, pts[36][1] + 0.30 * ie),
    ];
    orb_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let y_orb_cut_row: Vec<f32> = (0..n).map(|x| interp_sorted_knots(x as f32 + 0.5, &orb_knots)).collect();

    // Split 4: ZZW tight cutaneous perioral ring (exact Euclidean distance to outer lip contour).
    let mut lip_poly = vec![0u8; n * n];
    fill_polygon_u8(&mut lip_poly, n, n, &pts[73..95], 255);
    let dist_to_lip = euclidean_distance_transform_outside(&lip_poly, n, n);

    let mut x_zzw_l_knots = [
        (pts[58][1] - 0.05 * ie, pts[64][0] + 0.01 * ie),
        (pts[64][1], pts[64][0] - 0.01 * ie),
        (pts[73][1], pts[73][0] - 0.025 * ie),
        (pts[108][1], pts[73][0] + 0.015 * ie),
    ];
    x_zzw_l_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut x_zzw_r_knots = [
        (pts[58][1] - 0.05 * ie, pts[71][0] - 0.01 * ie),
        (pts[71][1], pts[71][0] + 0.01 * ie),
        (pts[83][1], pts[83][0] + 0.025 * ie),
        (pts[108][1], pts[83][0] - 0.015 * ie),
    ];
    x_zzw_r_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let x_zzw_l: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &x_zzw_l_knots)).collect();
    let x_zzw_r: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &x_zzw_r_knots)).collect();
    let zzw_top_y = pts[58][1] - 0.02 * ie;
    let zzw_bot_y = 0.5 * (pts[107][1] + pts[108][1]);
    let r_zzw = 0.165 * ie;

    // Split 5: Commissural separating hyperplane & FLW / MOW / LJW lateral corridors.
    let flw_al = [pts[62][0] - 0.035 * ie, pts[62][1] - 0.05 * ie];
    let flw_bl = [pts[73][0] - 0.075 * ie, pts[73][1]];
    let flw_ar = [pts[69][0] + 0.035 * ie, pts[69][1] - 0.05 * ie];
    let flw_br = [pts[83][0] + 0.075 * ie, pts[83][1]];
    let mut flw_l_knots = [(flw_al[1], flw_al[0]), (flw_bl[1], flw_bl[0])];
    flw_l_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut flw_r_knots = [(flw_ar[1], flw_ar[0]), (flw_br[1], flw_br[0])];
    flw_r_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let axis_flw_lx: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &flw_l_knots)).collect();
    let axis_flw_rx: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &flw_r_knots)).collect();
    let r_flw = 0.145 * ie;
    let flw_top_y = flw_al[1].min(flw_ar[1]) - 0.07 * ie;

    let mow_cl = [pts[73][0] - 0.055 * ie, pts[73][1] + 0.02 * ie];
    let mow_dl = pts[122];
    let mow_cr = [pts[83][0] + 0.055 * ie, pts[83][1] + 0.02 * ie];
    let mow_dr = pts[128];
    let mut mow_l_knots = [(mow_cl[1], mow_cl[0]), (mow_dl[1], mow_dl[0])];
    mow_l_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut mow_r_knots = [(mow_cr[1], mow_cr[0]), (mow_dr[1], mow_dr[0])];
    mow_r_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let axis_mow_lx: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &mow_l_knots)).collect();
    let axis_mow_rx: Vec<f32> = (0..n).map(|y| interp_sorted_knots(y as f32 + 0.5, &mow_r_knots)).collect();
    let r_mow = 0.155 * ie;

    let pt73 = pts[73];
    let pt83 = pts[83];

    let mut w_ttw = vec![0.0_f32; n * n];
    let mut w_czw = vec![0.0_f32; n * n];
    let mut w_yzw = vec![0.0_f32; n * n];
    let mut w_bbw = vec![0.0_f32; n * n];
    let mut w_ljw = vec![0.0_f32; n * n];
    let mut w_mow = vec![0.0_f32; n * n];
    let mut w_zzw = vec![0.0_f32; n * n];
    let mut w_flw_l = vec![0.0_f32; n * n];
    let mut w_flw_r = vec![0.0_f32; n * n];

    // Single fused parallel row pass computing all 9 exact Partition-of-Unity weights.
    w_ttw
        .par_chunks_exact_mut(n)
        .zip(w_czw.par_chunks_exact_mut(n))
        .zip(w_yzw.par_chunks_exact_mut(n))
        .zip(w_bbw.par_chunks_exact_mut(n))
        .zip(w_ljw.par_chunks_exact_mut(n))
        .zip(w_mow.par_chunks_exact_mut(n))
        .zip(w_zzw.par_chunks_exact_mut(n))
        .zip(w_flw_l.par_chunks_exact_mut(n))
        .zip(w_flw_r.par_chunks_exact_mut(n))
        .enumerate()
        .for_each(|(y, ((((((((r_ttw, r_czw), r_yzw), r_bbw), r_ljw), r_mow_out), r_zzw_out), r_flw_l), r_flw_r))| {
            let py = y as f32 + 0.5;
            let xm = x_mid[y];
            let in_czw_y = smoothstep_f32(glab_top_y - h, glab_top_y + h, py);
            let s_bbw_y = 1.0 - smoothstep_f32(bbw_bot_y - h, bbw_bot_y + h, py);
            let nlw = nose_lw[y];
            let nrw = nose_rw[y];
            let zzl = x_zzw_l[y];
            let zzr = x_zzw_r[y];
            let s_zzw_y = smoothstep_f32(zzw_top_y - h * 0.75, zzw_top_y + h * 0.75, py)
                * (1.0 - smoothstep_f32(zzw_bot_y - h, zzw_bot_y + h, py));
            let s_flw_y = smoothstep_f32(flw_top_y - h, flw_top_y + h, py);
            let afl = axis_flw_lx[y];
            let afr = axis_flw_rx[y];
            let aml = axis_mow_lx[y];
            let amr = axis_mow_rx[y];
            let flw_l_y_ok = py >= flw_al[1] - 0.06 * ie;
            let flw_r_y_ok = py >= flw_ar[1] - 0.06 * ie;
            let dist_row = &dist_to_lip[y * n..(y + 1) * n];

            for x in 0..n {
                let px = x as f32 + 0.5;

                // Split 1: Upper face (TTW + CZW) vs Mid/Lower face.
                let y_uc = y_upper_cut_row[x];
                let w_upper = 1.0 - smoothstep_f32(y_uc - h, y_uc + h, py);
                let s_czw = in_czw_x_row[x] * in_czw_y;
                r_czw[x] = w_upper * s_czw;
                r_ttw[x] = w_upper * (1.0 - s_czw);
                let mut w_rem = 1.0 - w_upper;

                // Split 2: Nasal bridge (BBW).
                let s_bbw = smoothstep_f32(nlw - h, nlw + h, px)
                    * (1.0 - smoothstep_f32(nrw - h, nrw + h, px))
                    * s_bbw_y;
                r_bbw[x] = w_rem * s_bbw;
                w_rem *= 1.0 - s_bbw;

                // Split 3: Periorbital / crow's-feet (YZW) vs Lower face.
                let y_oc = y_orb_cut_row[x];
                let s_yzw = 1.0 - smoothstep_f32(y_oc - h, y_oc + h, py);
                r_yzw[x] = w_rem * s_yzw;
                let w_lower = w_rem * (1.0 - s_yzw);

                // Split 4: Tight perioral cutaneous ring (ZZW) vs Lateral lower face.
                let s_zzw = (1.0 - smoothstep_f32(r_zzw - h, r_zzw + h, dist_row[x]))
                    * smoothstep_f32(zzl - h * 0.75, zzl + h * 0.75, px)
                    * (1.0 - smoothstep_f32(zzr - h * 0.75, zzr + h * 0.75, px))
                    * s_zzw_y;
                r_zzw_out[x] = w_lower * s_zzw;
                let w_lat = w_lower * (1.0 - s_zzw);

                // Split 5: Commissural plane (FLW above vs MOW below) & cheek complement (LJW).
                let s_right = smoothstep_f32(-h_mid, h_mid, px - xm);
                let s_left = 1.0 - s_right;
                let y_comm_l = pt73[1] + 0.12 * (pt73[0] - px).max(0.0);
                let y_comm_r = pt83[1] + 0.12 * (px - pt83[0]).max(0.0);
                let y_comm = s_left * y_comm_l + s_right * y_comm_r;
                let s_below_comm = smoothstep_f32(y_comm - h_comm, y_comm + h_comm, py);
                let s_above_comm = 1.0 - s_below_comm;

                let d_flw_l = if px >= afl && flw_l_y_ok {
                    0.0
                } else {
                    point_to_segment_dist(px, py, flw_al, flw_bl)
                };
                let d_flw_r = if px <= afr && flw_r_y_ok {
                    0.0
                } else {
                    point_to_segment_dist(px, py, flw_ar, flw_br)
                };
                let s_flw_corr = (s_left * (1.0 - smoothstep_f32(r_flw - h, r_flw + h, d_flw_l))
                    + s_right * (1.0 - smoothstep_f32(r_flw - h, r_flw + h, d_flw_r)))
                    * s_flw_y;

                let d_mow_l = if px >= aml {
                    0.0
                } else {
                    point_to_segment_dist(px, py, mow_cl, mow_dl)
                };
                let d_mow_r = if px <= amr {
                    0.0
                } else {
                    point_to_segment_dist(px, py, mow_cr, mow_dr)
                };
                let s_mow_corr = s_left * (1.0 - smoothstep_f32(r_mow - h, r_mow + h, d_mow_l))
                    + s_right * (1.0 - smoothstep_f32(r_mow - h, r_mow + h, d_mow_r));

                let w_flw_tot = w_lat * s_above_comm * s_flw_corr;
                let w_mow_val = w_lat * s_below_comm * s_mow_corr;
                r_flw_l[x] = w_flw_tot * s_left;
                r_flw_r[x] = w_flw_tot * s_right;
                r_mow_out[x] = w_mow_val;
                r_ljw[x] = (w_lat - w_flw_tot - w_mow_val).max(0.0);
            }
        });

    // Explicit 1024x1024 landmark organ protection mask (lips/oral, nostrils, dilated eyes, brows).
    let mut organ_block = lip_poly;
    // FaceSkin can include the ears. Stop at the per-face jaw contour, carrying
    // its temple endpoints upward to leave the full forehead under skin control.
    let mut face = vec![0u8; n * n];
    let mut outline = pts[lm194::JAW].to_vec();
    outline.extend([[pts[lm194::RIGHT_TEMPLE][0], 0.0], [pts[lm194::LEFT_TEMPLE][0], 0.0]]);
    fill_polygon_u8(&mut face, n, n, &outline, 1);
    for (block, inside) in organ_block.iter_mut().zip(face) {
        if inside == 0 {
            *block = 255;
        }
    }
    let nostril_poly: Vec<[f32; 2]> = NOSTRIL_RING_IDX.iter().map(|&idx| pts[idx]).collect();
    fill_polygon_u8(&mut organ_block, n, n, &nostril_poly, 255);
    let mut eye_b = vec![0u8; n * n];
    fill_polygon_u8(&mut eye_b, n, n, &pts[18..26], 1);
    fill_polygon_u8(&mut eye_b, n, n, &pts[36..44], 1);
    let eye_dil = dilate_binary_u8(&eye_b, n, n, 11);
    for (dst, &e) in organ_block.iter_mut().zip(&eye_dil) {
        if e != 0 {
            *dst = 255;
        }
    }
    fill_polygon_u8(&mut organ_block, n, n, &pts[0..9], 255);
    fill_polygon_u8(&mut organ_block, n, n, &pts[9..18], 255);
    let organ_f: Vec<f32> = organ_block.into_iter().map(|v| f32::from(v) / 255.0).collect();
    let organ_blur = gaussian_blur_9x9_sigma2_f32(&organ_f, n, n);
    let organ_allow: Vec<f32> = organ_blur.into_iter().map(|v| (1.0 - v).clamp(0.0, 1.0)).collect();

    (
        [w_ttw, w_czw, w_yzw, w_bbw, w_ljw, w_mow, w_zzw, w_flw_l, w_flw_r],
        organ_allow,
    )
}

/// The central forehead selector subtracts c1 where the glabella selector uses
/// it. Pool that competition across the same brow span and 21-row feather as
/// the selectors. A single noisy c1 pixel must not split a horizontal line.
fn glabella_share(p: &[[i32; 2]; 194], forehead: &[f32], glabella: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let left = p[2][0].min(p[11][0]).clamp(0, n as i32) as usize;
    let right = p[2][0].max(p[11][0]).clamp(0, n as i32) as usize;
    let pooled = |mask: &[f32]| {
        let rows: Vec<f32> = mask.chunks_exact(n)
            .map(|row| row[left..right].iter().sum())
            .collect();
        box_blur_reflect101_f32(&rows, 1, n, 1, 21)
    };
    pooled(forehead).into_iter().zip(pooled(glabella))
        .map(|(f, g)| smoothstep_f32(0.35, 0.65, g / (f + g).max(f32::EPSILON)))
        .collect()
}

/// Transfer only the disputed part of an existing partition. Neither operation
/// adds a new residual, increases the all-on envelope or borrows from the mouth.
fn refine_zone_ownership(
    weights: &mut [Vec<f32>; POU_ZONE_COUNT],
    p: &[[i32; 2]; 194],
    glabella: &[f32],
    folds: &[f32],
    gate: &[f32],
) {
    let n = WRINKLES_323_SIDE;
    let [forehead, frown, _, _, cheek, _, _, left, right] = weights;
    let x0 = 0.5 * (p[2][0] + p[22][0]) as f32;
    let x1 = 0.5 * (p[11][0] + p[40][0]) as f32;
    let mut grown = vec![0.0_f32; n];
    let mut window = VecDeque::with_capacity(22);
    for y in 0..n {
        let start = y * n;
        if glabella[y] > 0.0 {
            for x in 0..n {
                let i = start + x;
                let px = x as f32 + 0.5;
                let side = smoothstep_f32(x0 - 10.0, x0 + 10.0, px)
                    * (1.0 - smoothstep_f32(x1 - 10.0, x1 + 10.0, px));
                let upper = forehead[i] + frown[i];
                frown[i] = frown[i].max(upper * glabella[y] * side);
                forehead[i] = upper - frown[i];
            }
        }
        // Follow a curved c4/c6 fold by at most the 10-pixel dilation radius.
        // Horizontal growth preserves the commissure split from marionette lines.
        let range = start..start + n;
        for fold in [&mut left[range.clone()], &mut right[range.clone()]] {
            morph_1d_f32(fold, &mut grown, 21, true, &mut window);
            for x in 0..n {
                let i = start + x;
                if cheek[i] > 0.0 && folds[i] > 0.0 && gate[i] > 0.0 {
                    let confidence = (folds[i] / gate[i]).clamp(0.0, 1.0);
                    let shift = (grown[x] - fold[x]).min(cheek[i]) * confidence;
                    fold[x] += shift;
                    cheek[i] -= shift;
                }
            }
        }
    }
}

/// Build all 9 quantized `C^1` Partition-of-Unity zone masks (`W_z * E_wrinkle * P_organ`) once per face.
fn build_pou_zone_masks_q16(
    f_pts: &Points194,
    gate: &[f32],
    planes: &[f32],
    scale: f32,
) -> [Vec<u16>; POU_ZONE_COUNT] {
    let n = WRINKLES_323_SIDE;
    let npix = WRINKLES_323_PIXELS;
    let p_raw: [[i32; 2]; 194] = std::array::from_fn(|i| {
        [(f_pts[i][0] / 1.5).trunc() as i32, (f_pts[i][1] / 1.5).trunc() as i32]
    });
    let plane = |c: usize| -> &[f32] { &planes[c * npix..(c + 1) * npix] };

    // Unified neural wrinkle envelope E_wrinkle = max(combined_323, c6_cheek_env * (W_ljw > 0.1)) * P_organ.
    let mut combined = select_ttw(&p_raw, gate, plane(1), plane(2));
    let merge = |acc: &mut [f32], m: &[f32]| {
        for (a, b) in acc.iter_mut().zip(m) {
            if *b > *a {
                *a = *b;
            }
        }
    };
    let czw = select_czw(&p_raw, gate, plane(1));
    let glabella = glabella_share(&p_raw, &combined, &czw);
    merge(&mut combined, &czw);
    drop(czw);
    merge(&mut combined, &select_yzw(&p_raw, gate, plane(4), plane(5), plane(7)));
    merge(&mut combined, &select_bbw(&p_raw, gate, plane(1), plane(4), plane(8)));
    merge(&mut combined, &select_ljw(f_pts, &p_raw, gate, plane(4), plane(6), scale));
    merge(&mut combined, &select_mow(&p_raw, gate, plane(0), plane(3), plane(6)));
    merge(&mut combined, &select_zzw(f_pts, &p_raw, gate, plane(0)));
    let folds = select_flw_combined(gate, plane(4), plane(6));
    merge(&mut combined, &folds);

    let c6 = plane(6);
    let c6_bin: Vec<f32> = (0..npix)
        .map(|i| if c6[i] * gate[i] > 0.025 { 1.0 } else { 0.0 })
        .collect();
    let c6_cheek_blur = box_blur_reflect101_f32(&c6_bin, n, n, 21, 21);

    let (mut w_pou, organ_allow) = build_anatomical_pou_1024(f_pts);
    let w_ljw_ref = &w_pou[POU_IDX_LJW];
    let env_organ: Vec<f32> = (0..npix)
        .into_par_iter()
        .map(|i| {
            let cheek_env = if w_ljw_ref[i] > 0.1 {
                c6_cheek_blur[i] * gate[i]
            } else {
                0.0
            };
            (combined[i].max(cheek_env) * organ_allow[i]).clamp(0.0, 1.0)
        })
        .collect();

    refine_zone_ownership(&mut w_pou, &p_raw, &glabella, &folds, gate);
    std::array::from_fn(|zi| {
        w_pou[zi]
            .par_iter()
            .zip(&env_organ)
            .map(|(&w, &e)| ((w * e).clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect()
    })
}

/// Build landmark eye protection mask in `512x512` ROI space (`build_landmark_eye_mask_512`).
fn build_landmark_eye_512(f_pts: &Points194, mat: Sim2D, rw: usize, rh: usize) -> Vec<f32> {
    let mut canvas = vec![0u8; WRINKLES_323_CANON * WRINKLES_323_CANON];
    fill_polygon_u8(&mut canvas, WRINKLES_323_CANON, WRINKLES_323_CANON, &f_pts[18..26], 255);
    fill_polygon_u8(&mut canvas, WRINKLES_323_CANON, WRINKLES_323_CANON, &f_pts[36..44], 255);
    // Warp 1536 canvas -> 512x512 ROI grid in one pass: `(x512, y512) -> (x_roi, y_roi) -> (x1536, y1536)`.
    let sx = rw as f64 / 512.0;
    let sy = rh as f64 / 512.0;
    let mut e512 = vec![0u8; 512 * 512];
    e512.par_chunks_exact_mut(512).enumerate().for_each(|(y, row)| {
        let ry = (y as f64 + 0.5) * sy - 0.5;
        for x in 0..512 {
            let rx = (x as f64 + 0.5) * sx - 0.5;
            let [cx, cy] = mat.apply(rx, ry);
            let ix = cx.round() as isize;
            let iy = cy.round() as isize;
            if ix >= 0 && ix < WRINKLES_323_CANON as isize && iy >= 0 && iy < WRINKLES_323_CANON as isize {
                if canvas[iy as usize * WRINKLES_323_CANON + ix as usize] > 16 {
                    row[x] = 1;
                }
            }
        }
    });
    let dil = dilate_binary_u8(&e512, 512, 512, 11);
    let dil_f: Vec<f32> = dil.into_iter().map(f32::from).collect();
    box_blur_reflect101_f32(&dil_f, 512, 512, 11, 11)
}

/// Warp `residual_1024 * mask_1024` directly from `1024x1024` to native ROI `(rw, rh)` with
/// Bias-80 clamp, eye protection, and non-skin semantic gate, quantized to `1/16 u8` fixed-point `i16`.
fn warp_zone_delta_q16(
    residual: &[f32],
    mask_q16: &[u16],
    mat_1024: Sim2D,
    rw: usize,
    rh: usize,
    eye_512: &[f32],
    skin_gate: &[f32],
) -> Vec<i16> {
    let n = WRINKLES_323_SIDE;
    let inv_u16 = 1.0_f32 / 65535.0_f32;
    let mut masked_res = vec![0.0_f32; n * n * 3];
    masked_res
        .par_chunks_exact_mut(n * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let m_row = &mask_q16[y * n..(y + 1) * n];
            let r_row = &residual[y * n * 3..(y + 1) * n * 3];
            for x in 0..n {
                let mq = m_row[x];
                if mq != 0 {
                    let m = f32::from(mq) * inv_u16;
                    let k = x * 3;
                    row[k] = r_row[k] * m;
                    row[k + 1] = r_row[k + 1] * m;
                    row[k + 2] = r_row[k + 2] * m;
                }
            }
        });

    let mut out = vec![0i16; rw * rh * 3];
    let ex_s = 512.0 / rw.max(1) as f64;
    let ey_s = 512.0 / rh.max(1) as f64;
    let n_i = n as isize;
    out.par_chunks_exact_mut(rw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f64;
            let ey = (((yf + 0.5) * ey_s - 0.5).round() as isize).clamp(0, 511) as usize;
            let s_row = &skin_gate[y * rw..(y + 1) * rw];
            for x in 0..rw {
                let sg = s_row[x];
                if sg <= 1e-4 {
                    continue;
                }
                let [ux, uy] = mat_1024.apply(x as f64, yf);
                if ux < -1.0 || uy < -1.0 || ux > n as f64 || uy > n as f64 {
                    continue;
                }
                let x0 = ux.floor() as isize;
                let y0 = uy.floor() as isize;
                let fx = (ux - x0 as f64) as f32;
                let fy = (uy - y0 as f64) as f32;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let get = |px: isize, py: isize, c: usize| -> f32 {
                    if px >= 0 && px < n_i && py >= 0 && py < n_i {
                        masked_res[(py as usize * n + px as usize) * 3 + c]
                    } else {
                        0.0
                    }
                };
                let ex = (((x as f64 + 0.5) * ex_s - 0.5).round() as isize).clamp(0, 511) as usize;
                let prot = (1.0 - eye_512[ey * 512 + ex]).clamp(0.0, 1.0) * sg;
                if prot <= 1e-4 {
                    continue;
                }
                let k = x * 3;
                for c in 0..3 {
                    let d = (get(x0, y0, c) * w00
                        + get(x0 + 1, y0, c) * w10
                        + get(x0, y0 + 1, c) * w01
                        + get(x0 + 1, y0 + 1, c) * w11)
                        .clamp(-80.0, 175.0)
                        * prot;
                    row[k + c] = (d * 16.0).round().clamp(-32000.0, 32000.0) as i16;
                }
            }
        });
    out
}

fn fingerprint_face_inputs(
    stamp: &[u8; 32],
    full: (u32, u32),
    rect: [u32; 4],
    transform: [u64; 5],
    small: &[u8],
    supp: &[u8],
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    stamp.hash(&mut h);
    full.hash(&mut h);
    rect.hash(&mut h);
    transform.hash(&mut h);
    // Strided sample across the entire 1024x1024 RGB + support planes (~85k samples, <0.2ms).
    let mut i = 0usize;
    while i < small.len() {
        small[i].hash(&mut h);
        i += 37;
    }
    let mut j = 0usize;
    while j < supp.len() {
        supp[j].hash(&mut h);
        j += 29;
    }
    h.finish()
}

struct FaceWrinkle323 {
    rect: [u32; 4],
    role_scale: f32,
    roi_src: Vec<u8>,
    /// Primary `1/16 u8` fixed-point delta (for `Flw`, this is `flw_left`).
    delta_q16: Vec<i16>,
    /// Right-side `1/16 u8` fixed-point delta (populated only for `Wrinkle323Zone::Flw`).
    delta_right_q16: Option<Vec<i16>>,
    out_roi: Vec<u8>,
}

pub(in crate::retouch) struct Wrinkles323Stage {
    zone: Wrinkle323Zone,
    faces: Vec<FaceWrinkle323>,
    full: [u32; 2],
    applied_key: Option<(u32, u32)>,
}

impl Wrinkles323Stage {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(wrinkles_323::is_installed)
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        self.full
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.roi_src.len()
                    + f.out_roi.len()
                    + f.delta_q16.len() * 2
                    + f.delta_right_q16.as_ref().map_or(0, |v| v.len() * 2)) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            if let Some(dr) = f.delta_right_q16.as_deref() {
                for (l, r) in f.delta_q16.chunks_exact(3).zip(dr.chunks_exact(3)) {
                    let q16 = l[0]
                        .saturating_add(r[0])
                        .abs()
                        .max(l[1].saturating_add(r[1]).abs())
                        .max(l[2].saturating_add(r[2]).abs());
                    let u = ((q16 as i32 + 8) >> 4).min(255) as u8;
                    if u >= 1 {
                        active_px += 1;
                        if u > max_u8 {
                            max_u8 = u;
                        }
                    }
                }
            } else {
                for d in f.delta_q16.chunks_exact(3) {
                    let q16 = d[0].abs().max(d[1].abs()).max(d[2].abs());
                    let u = ((q16 as i32 + 8) >> 4).min(255) as u8;
                    if u >= 1 {
                        active_px += 1;
                        if u > max_u8 {
                            max_u8 = u;
                        }
                    }
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    #[allow(dead_code)]
    pub(in crate::retouch) fn detect<F>(
        zone: Wrinkle323Zone,
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        Self::detect_with_sig(zone, dir, ctx, full, None, fetch, cancel)
    }

    pub(in crate::retouch) fn detect_with_sig<F>(
        zone: Wrinkle323Zone,
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        input_sig: Option<u64>,
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        cancel.check()?;
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "WrinklesMain323 requires nonempty native and semantic canvases"
        );
        let tpl = load_template(dir)?;
        let model_path = wrinkles_323::model_path(dir).context("wrinkles_main_323.onnx missing")?;
        let model_stamp = pm_cache::FileStamp::from_path(&model_path)?.digest();

        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let sem_sx = ctx.canvas.0 as f64 / full.0 as f64;
        let sem_sy = ctx.canvas.1 as f64 / full.1 as f64;
        let img_long = full.0.max(full.1) as f32;
        // Quarter turns preserve winding. One reflected axis reverses it,
        // even for a tilted or asymmetric face. Read the canvas, not the pose.
        let [[x, y], [u, v], [p, q]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| ctx.geometry.output_to_source_boundary(uv));
        let mirrored = (u - x) * (q - y) < (p - x) * (v - y);

        let mut faces = Vec::new();
        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, zone.to_stage_id());
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() == 194) else {
                continue;
            };
            let Some(slot) = ctx
                .slot_faces
                .iter()
                .take(ctx.slot_count())
                .position(|&idx| idx >= 0 && idx as usize == fi)
            else {
                continue;
            };
            let mut pts: Points194 = [[0.0_f32; 2]; 194];
            if ctx.geometry.is_identity() {
                for i in 0..194 {
                    pts[i] = [lm194[i][0] * sx, lm194[i][1] * sy];
                }
            } else {
                let mut ok = true;
                for i in 0..194 {
                    if let Ok((u, v)) =
                        ctx.geometry.source_to_output_norm(lm194[i][0] + 0.5, lm194[i][1] + 0.5)
                    {
                        pts[i] = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
            }
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let Ok(fit_full) = Sim2D::fit(&pts, &tpl, mirrored) else {
                continue;
            };
            let Some(rect) = fit_full.roi(full) else {
                continue;
            };
            let [l, t, r, b] = rect;
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            let local_pts: Points194 =
                std::array::from_fn(|i| [pts[i][0] - l as f32, pts[i][1] - t as f32]);
            let Ok(mat) = Sim2D::fit(&local_pts, &tpl, mirrored) else {
                continue;
            };
            let back = mat.inverse();
            let f_pts: Points194 = std::array::from_fn(|i| mat.project(local_pts[i]));
            if !f_pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }

            // Canonical pixels can be identical after undoing orientation, but
            // roi_src and the native semantic gate live in the output frame.
            let transform = [mat.a, mat.b, mat.x_sign, mat.tx, mat.ty].map(f64::to_bits);
            let fast_key = input_sig.map(|sig| {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                sig.hash(&mut h);
                model_stamp.hash(&mut h);
                full.hash(&mut h);
                rect.hash(&mut h);
                transform.hash(&mut h);
                slot.hash(&mut h);
                h.finish()
            });
            let cached_fast = fast_key.and_then(lookup_shared_run);
            let (roi_src, skin_gate, shared) = if let Some(hit) = cached_fast {
                (hit.roi_src.clone(), None, hit)
            } else {
                let roi_src = fetch(rect)?;
                ensure!(roi_src.len() == rw * rh * 3, "WrinklesMain323 ROI RGB mismatch");

                // Sample FaceSkin support + strict non-skin protection across the ROI.
                let mut skin_roi_u8 = vec![0u8; rw * rh];
                let mut skin_gate = vec![0.0_f32; rw * rh];
                skin_roi_u8
                    .par_chunks_exact_mut(rw)
                    .zip(skin_gate.par_chunks_exact_mut(rw))
                    .enumerate()
                    .for_each(|(y, (su_row, sg_row))| {
                        let cy = (t as f64 + y as f64 + 0.5) * sem_sy - 0.5;
                        for x in 0..rw {
                            let cx = (l as f64 + x as f64 + 0.5) * sem_sx - 0.5;
                            let pt = ctx.semantic_point(cx, cy);
                            let face_skin = pt.mask(slot, Sem::FaceSkin.as_usize());
                            su_row[x] = (face_skin * 255.0).round().clamp(0.0, 255.0) as u8;
                            let block = pt
                                .mask(slot, Sem::Hair.as_usize())
                                .max(pt.mask(slot, Sem::Eyes.as_usize()))
                                .max(pt.mask(slot, Sem::Brows.as_usize()))
                                .max(pt.mask(slot, Sem::Lips.as_usize()))
                                .max(pt.mask(slot, Sem::Teeth.as_usize()))
                                .max(pt.mask(slot, Sem::OralCavity.as_usize()))
                                .max(pt.mask(slot, Sem::Clothes.as_usize()))
                                .max(pt.mask(slot, Sem::Background.as_usize()))
                                .max(pt.fine_mask(slot, FineSemantic::EyeGlasses));
                            let allow = if face_skin > block && face_skin > 0.15 {
                                ((face_skin - 0.15) / 0.30).clamp(0.0, 1.0) * (1.0 - block).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            sg_row[x] = allow;
                        }
                    });

                let face_1536 = warp_affine_u8(&roi_src, rw, rh, 3, WRINKLES_323_CANON, WRINKLES_323_CANON, back);
                let mut support_1536 =
                    warp_affine_u8(&skin_roi_u8, rw, rh, 1, WRINKLES_323_CANON, WRINKLES_323_CANON, back);
                let nostril_poly: Vec<[f32; 2]> = NOSTRIL_RING_IDX.iter().map(|&idx| f_pts[idx]).collect();
                fill_polygon_u8(&mut support_1536, WRINKLES_323_CANON, WRINKLES_323_CANON, &nostril_poly, 0);

                let small_1024 = resize_linear_u8(
                    &face_1536,
                    WRINKLES_323_CANON,
                    WRINKLES_323_CANON,
                    WRINKLES_323_SIDE,
                    WRINKLES_323_SIDE,
                    3,
                );
                let supp_1024 = resize_linear_u8(
                    &support_1536,
                    WRINKLES_323_CANON,
                    WRINKLES_323_CANON,
                    WRINKLES_323_SIDE,
                    WRINKLES_323_SIDE,
                    1,
                );

                let cache_key = fingerprint_face_inputs(&model_stamp, full, rect, transform, &small_1024, &supp_1024);
                let shared = if let Some(hit) = lookup_shared_run(cache_key) {
                    if let Some(fk) = fast_key {
                        insert_shared_run(fk, Arc::clone(&hit));
                    }
                    hit
                } else {
                    cancel.check()?;
                    let scale_norm = 2.0_f32 / 255.0_f32;
                    let mut t126 = vec![0.0_f32; 4 * WRINKLES_323_PIXELS];
                    for i in 0..WRINKLES_323_PIXELS {
                        t126[i] = (f32::from(small_1024[i * 3]) - 127.5) * scale_norm;
                        t126[WRINKLES_323_PIXELS + i] = (f32::from(small_1024[i * 3 + 1]) - 127.5) * scale_norm;
                        t126[2 * WRINKLES_323_PIXELS + i] =
                            (f32::from(small_1024[i * 3 + 2]) - 127.5) * scale_norm;
                        t126[3 * WRINKLES_323_PIXELS + i] = (f32::from(supp_1024[i]) - 127.5) * scale_norm;
                    }
                    let out = wrinkles_323::infer_in(dir, &t126)?;
                    ensure!(
                        out.planes.len() == WRINKLES_323_PLANES * WRINKLES_323_PIXELS
                            && out.color.len() == 3 * WRINKLES_323_PIXELS,
                        "WrinklesMain323 output size mismatch"
                    );
                    let mut residual = vec![0.0_f32; 3 * WRINKLES_323_PIXELS];
                    for i in 0..WRINKLES_323_PIXELS {
                        residual[i * 3] = out.color[i] - f32::from(small_1024[i * 3]);
                        residual[i * 3 + 1] =
                            out.color[WRINKLES_323_PIXELS + i] - f32::from(small_1024[i * 3 + 1]);
                        residual[i * 3 + 2] =
                            out.color[2 * WRINKLES_323_PIXELS + i] - f32::from(small_1024[i * 3 + 2]);
                    }
                    let scale = img_long / rw.max(rh).max(1) as f32;
                    let zone_masks_q16 = build_pou_zone_masks_q16(&f_pts, &out.gate, &out.planes, scale);
                    let run = Arc::new(SharedFaceRun {
                        zone_masks_q16,
                        residual,
                        roi_src: roi_src.clone(),
                        skin_gate: skin_gate.clone(),
                    });
                    insert_shared_run(cache_key, Arc::clone(&run));
                    if let Some(fk) = fast_key {
                        insert_shared_run(fk, Arc::clone(&run));
                    }
                    run
                };
                (roi_src, Some(skin_gate), shared)
            };
            let skin_gate_ref: &[f32] = skin_gate.as_deref().unwrap_or(&shared.skin_gate);

            let eye_512 = build_landmark_eye_512(&f_pts, mat, rw, rh);
            // `mat_1024` maps native ROI `(x, y)` directly to `1024x1024` model grid (`1536 -> 1024` is `* 2/3`).
            let s1024 = WRINKLES_323_SIDE as f64 / WRINKLES_323_CANON as f64;
            let mat_1024 = Sim2D {
                a: mat.a * s1024,
                b: mat.b * s1024,
                x_sign: mat.x_sign,
                tx: mat.tx * s1024,
                ty: mat.ty * s1024,
            };

            let (delta_q16, delta_right_q16) = match zone {
                Wrinkle323Zone::Ttw => (
                    warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_TTW],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    ),
                    None,
                ),
                Wrinkle323Zone::Czw => (
                    warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_CZW],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    ),
                    None,
                ),
                Wrinkle323Zone::Yzw => (
                    warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_YZW],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    ),
                    None,
                ),
                Wrinkle323Zone::Bbw => (
                    warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_BBW],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    ),
                    None,
                ),
                Wrinkle323Zone::Ljw => (
                    warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_LJW],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    ),
                    None,
                ),
                Wrinkle323Zone::Mow => (
                    warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_MOW],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    ),
                    None,
                ),
                Wrinkle323Zone::Zzw => (
                    warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_ZZW],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    ),
                    None,
                ),
                Wrinkle323Zone::Flw => {
                    let dl = warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_FLW_L],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    );
                    let dr = warp_zone_delta_q16(
                        &shared.residual,
                        &shared.zone_masks_q16[POU_IDX_FLW_R],
                        mat_1024,
                        rw,
                        rh,
                        &eye_512,
                        skin_gate_ref,
                    );
                    (dl, Some(dr))
                }
            };

            let out_roi = roi_src.clone();
            faces.push(FaceWrinkle323 {
                rect,
                role_scale,
                roi_src,
                delta_q16,
                delta_right_q16,
                out_roi,
            });
        }

        Ok(Self {
            zone,
            faces,
            full: [full.0, full.1],
            applied_key: None,
        })
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        sub: SparseSubParams,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let (gain_a, gain_b) = match self.zone {
            Wrinkle323Zone::Flw => (
                wrinkle_gain(sub.flw_left, false),
                wrinkle_gain(sub.flw_right, false),
            ),
            z => (wrinkle_gain(degree / 100.0, z.is_linear()), 0.0),
        };
        let key = (gain_a.to_bits(), gain_b.to_bits());
        if self.applied_key == Some(key) {
            return Ok(());
        }
        let inv16 = 1.0_f32 / 16.0_f32;
        for f in &mut self.faces {
            cancel.check()?;
            let fa = gain_a * f.role_scale;
            let fb = gain_b * f.role_scale;
            if fa <= 1e-6 && fb <= 1e-6 {
                f.out_roi.copy_from_slice(&f.roi_src);
                continue;
            }
            if let Some(dr) = f.delta_right_q16.as_deref() {
                let ga = fa * inv16;
                let gb = fb * inv16;
                f.out_roi
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, dst)| {
                        let d = f32::from(f.delta_q16[i]) * ga + f32::from(dr[i]) * gb;
                        *dst = (f32::from(f.roi_src[i]) + d).round().clamp(0.0, 255.0) as u8;
                    });
            } else {
                let ga = fa * inv16;
                f.out_roi
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, dst)| {
                        let d = f32::from(f.delta_q16[i]) * ga;
                        *dst = (f32::from(f.roi_src[i]) + d).round().clamp(0.0, 255.0) as u8;
                    });
            }
        }
        self.applied_key = Some(key);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(canvas[0] > 0 && canvas[1] > 0, "empty WrinklesMain323 canvas");
        let (fw, fh) = (frame.width as usize, frame.height as usize);
        if fw == 0 || fh == 0 {
            return Ok(());
        }
        let sx = self.full[0] as f64 / canvas[0] as f64;
        let sy = self.full[1] as f64 / canvas[1] as f64;
        let exact = canvas == self.full;
        let area_down = sx > 1.001 || sy > 1.001;
        let inv_area = 1.0 / (sx * sy);
        for f in &self.faces {
            cancel.check()?;
            let [l, t, r, b] = f.rect;
            if r <= l || b <= t {
                continue;
            }
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            let left = origin[0].max((l as f64 / sx).floor() as u32);
            let right = (origin[0] + frame.width).min((r as f64 / sx).ceil() as u32);
            let top = origin[1].max((t as f64 / sy).floor() as u32);
            let bottom = (origin[1] + frame.height).min((b as f64 / sy).ceil() as u32);
            if right <= left || bottom <= top {
                continue;
            }
            let y_start = (top - origin[1]) as usize;
            let row_count = (bottom - top) as usize;
            let rgba_slice = &mut frame.rgba[y_start * fw * 4..(y_start + row_count) * fw * 4];
            if exact {
                rgba_slice
                    .par_chunks_exact_mut(fw * 4)
                    .enumerate()
                    .for_each(|(dy, row)| {
                        let y = top + dy as u32;
                        let row_q = (y - t) as usize * rw;
                        for x in left..right {
                            let j = (x - origin[0]) as usize * 4;
                            let q = (row_q + (x - l) as usize) * 3;
                            for c in 0..3 {
                                let d = i32::from(f.out_roi[q + c]) - i32::from(f.roi_src[q + c]);
                                if d != 0 {
                                    row[j + c] = (i32::from(row[j + c]) + d).clamp(0, 255) as u8;
                                }
                            }
                        }
                    });
                continue;
            }
            if area_down {
                let x_cols: Vec<(usize, u32, u32, Vec<f64>)> = (left..right)
                    .map(|x| {
                        let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
                        let px0 = l.max(x0.floor() as u32);
                        let px1 = r.min(x1.ceil() as u32);
                        let wxs = (px0..px1)
                            .map(|px| (x1.min((px + 1) as f64) - x0.max(px as f64)).max(0.0))
                            .collect();
                        ((x - origin[0]) as usize * 4, px0, px1, wxs)
                    })
                    .collect();
                rgba_slice
                    .par_chunks_exact_mut(fw * 4)
                    .enumerate()
                    .for_each(|(dy, row)| {
                        let y = top + dy as u32;
                        let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
                        let py0 = t.max(y0.floor() as u32);
                        let py1 = b.min(y1.ceil() as u32);
                        let wys: Vec<f64> = (py0..py1)
                            .map(|py| (y1.min((py + 1) as f64) - y0.max(py as f64)).max(0.0))
                            .collect();
                        for (j, px0, px1, wxs) in &x_cols {
                            let mut sum = [0.0_f64; 3];
                            for (yi, py) in (py0..py1).enumerate() {
                                let wy = wys[yi];
                                let row_q = (py - t) as usize * rw;
                                for (xi, px) in (*px0..*px1).enumerate() {
                                    let weight = wy * wxs[xi];
                                    let q = (row_q + (px - l) as usize) * 3;
                                    for c in 0..3 {
                                        sum[c] += weight
                                            * (f64::from(f.out_roi[q + c])
                                                - f64::from(f.roi_src[q + c]));
                                    }
                                }
                            }
                            for c in 0..3 {
                                if sum[c] != 0.0 {
                                    row[*j + c] = (f64::from(row[*j + c]) + sum[c] * inv_area)
                                        .round()
                                        .clamp(0.0, 255.0)
                                        as u8;
                                }
                            }
                        }
                    });
                continue;
            }
            rgba_slice
                .par_chunks_exact_mut(fw * 4)
                .enumerate()
                .for_each(|(dy, row)| {
                    let y = top + dy as u32;
                    let py = (y as f64 + 0.5) * sy - 0.5 - t as f64;
                    if py < -0.5 || py > rh as f64 - 0.5 {
                        return;
                    }
                    let py_c = py.clamp(0.0, (rh - 1) as f64);
                    let iy0 = py_c.floor() as usize;
                    let iy1 = (iy0 + 1).min(rh - 1);
                    let fy = py_c - iy0 as f64;
                    let row0 = iy0 * rw;
                    let row1 = iy1 * rw;
                    for x in left..right {
                        let px = (x as f64 + 0.5) * sx - 0.5 - l as f64;
                        if px < -0.5 || px > rw as f64 - 0.5 {
                            continue;
                        }
                        let px_c = px.clamp(0.0, (rw - 1) as f64);
                        let ix0 = px_c.floor() as usize;
                        let ix1 = (ix0 + 1).min(rw - 1);
                        let fx = px_c - ix0 as f64;
                        let w00 = (1.0 - fx) * (1.0 - fy);
                        let w10 = fx * (1.0 - fy);
                        let w01 = (1.0 - fx) * fy;
                        let w11 = fx * fy;
                        let q00 = (row0 + ix0) * 3;
                        let q10 = (row0 + ix1) * 3;
                        let q01 = (row1 + ix0) * 3;
                        let q11 = (row1 + ix1) * 3;
                        let j = (x - origin[0]) as usize * 4;
                        for c in 0..3 {
                            let d00 = f64::from(f.out_roi[q00 + c]) - f64::from(f.roi_src[q00 + c]);
                            let d10 = f64::from(f.out_roi[q10 + c]) - f64::from(f.roi_src[q10 + c]);
                            let d01 = f64::from(f.out_roi[q01 + c]) - f64::from(f.roi_src[q01 + c]);
                            let d11 = f64::from(f.out_roi[q11 + c]) - f64::from(f.roi_src[q11 + c]);
                            let d = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
                            if d != 0.0 {
                                row[j + c] =
                                    (f64::from(row[j + c]) + d).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                });
        }
        Ok(())
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_start: usize,
        rows: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(canvas[0] > 0 && canvas[1] > 0, "empty WrinklesMain323 canvas");
        if width == 0 || rows == 0 {
            return Ok(());
        }
        let sx = self.full[0] as f64 / canvas[0] as f64;
        let sy = self.full[1] as f64 / canvas[1] as f64;
        let exact = canvas == self.full;
        let area_down = sx > 1.001 || sy > 1.001;
        let inv_area = 1.0 / (sx * sy);
        let inv255 = 1.0_f32 / 255.0_f32;
        let row_origin = origin[1].saturating_add(y_start as u32);
        for f in &self.faces {
            let [l, t, r, b] = f.rect;
            if r <= l || b <= t {
                continue;
            }
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            let left = origin[0].max((l as f64 / sx).floor() as u32);
            let right = (origin[0] + width as u32).min((r as f64 / sx).ceil() as u32);
            let top = row_origin.max((t as f64 / sy).floor() as u32);
            let bottom = (row_origin + rows as u32).min((b as f64 / sy).ceil() as u32);
            if right <= left || bottom <= top {
                continue;
            }
            let local_y0 = (top - row_origin) as usize;
            let row_count = (bottom - top) as usize;
            let rgb_slice = &mut rgb[local_y0 * width * 3..(local_y0 + row_count) * width * 3];
            if exact {
                rgb_slice
                    .par_chunks_exact_mut(width * 3)
                    .enumerate()
                    .for_each(|(dy, row)| {
                        let y = top + dy as u32;
                        let row_q = (y - t) as usize * rw;
                        for x in left..right {
                            let j = (x - origin[0]) as usize * 3;
                            let q = (row_q + (x - l) as usize) * 3;
                            for c in 0..3 {
                                let d = f32::from(f.out_roi[q + c]) - f32::from(f.roi_src[q + c]);
                                if d != 0.0 {
                                    row[j + c] = (row[j + c] + d * inv255).clamp(0.0, 1.0);
                                }
                            }
                        }
                    });
                continue;
            }
            if area_down {
                let x_cols: Vec<(usize, u32, u32, Vec<f64>)> = (left..right)
                    .map(|x| {
                        let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
                        let px0 = l.max(x0.floor() as u32);
                        let px1 = r.min(x1.ceil() as u32);
                        let wxs = (px0..px1)
                            .map(|px| (x1.min((px + 1) as f64) - x0.max(px as f64)).max(0.0))
                            .collect();
                        ((x - origin[0]) as usize * 3, px0, px1, wxs)
                    })
                    .collect();
                rgb_slice
                    .par_chunks_exact_mut(width * 3)
                    .enumerate()
                    .for_each(|(dy, row)| {
                        let y = top + dy as u32;
                        let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
                        let py0 = t.max(y0.floor() as u32);
                        let py1 = b.min(y1.ceil() as u32);
                        let wys: Vec<f64> = (py0..py1)
                            .map(|py| (y1.min((py + 1) as f64) - y0.max(py as f64)).max(0.0))
                            .collect();
                        for (j, px0, px1, wxs) in &x_cols {
                            let mut sum = [0.0_f64; 3];
                            for (yi, py) in (py0..py1).enumerate() {
                                let wy = wys[yi];
                                let row_q = (py - t) as usize * rw;
                                for (xi, px) in (*px0..*px1).enumerate() {
                                    let weight = wy * wxs[xi];
                                    let q = (row_q + (px - l) as usize) * 3;
                                    for c in 0..3 {
                                        sum[c] += weight
                                            * (f64::from(f.out_roi[q + c])
                                                - f64::from(f.roi_src[q + c]));
                                    }
                                }
                            }
                            for c in 0..3 {
                                if sum[c] != 0.0 {
                                    let d = (sum[c] * inv_area) as f32 * inv255;
                                    row[*j + c] = (row[*j + c] + d).clamp(0.0, 1.0);
                                }
                            }
                        }
                    });
                continue;
            }
            rgb_slice
                .par_chunks_exact_mut(width * 3)
                .enumerate()
                .for_each(|(dy, row)| {
                    let y = top + dy as u32;
                    let py = (y as f64 + 0.5) * sy - 0.5 - t as f64;
                    if py < -0.5 || py > rh as f64 - 0.5 {
                        return;
                    }
                    let py_c = py.clamp(0.0, (rh - 1) as f64);
                    let iy0 = py_c.floor() as usize;
                    let iy1 = (iy0 + 1).min(rh - 1);
                    let fy = py_c - iy0 as f64;
                    let row0 = iy0 * rw;
                    let row1 = iy1 * rw;
                    for x in left..right {
                        let px = (x as f64 + 0.5) * sx - 0.5 - l as f64;
                        if px < -0.5 || px > rw as f64 - 0.5 {
                            continue;
                        }
                        let px_c = px.clamp(0.0, (rw - 1) as f64);
                        let ix0 = px_c.floor() as usize;
                        let ix1 = (ix0 + 1).min(rw - 1);
                        let fx = px_c - ix0 as f64;
                        let w00 = (1.0 - fx) * (1.0 - fy);
                        let w10 = fx * (1.0 - fy);
                        let w01 = (1.0 - fx) * fy;
                        let w11 = fx * fy;
                        let q00 = (row0 + ix0) * 3;
                        let q10 = (row0 + ix1) * 3;
                        let q01 = (row1 + ix0) * 3;
                        let q11 = (row1 + ix1) * 3;
                        let j = (x - origin[0]) as usize * 3;
                        for c in 0..3 {
                            let d00 = f64::from(f.out_roi[q00 + c]) - f64::from(f.roi_src[q00 + c]);
                            let d10 = f64::from(f.out_roi[q10 + c]) - f64::from(f.roi_src[q10 + c]);
                            let d01 = f64::from(f.out_roi[q01 + c]) - f64::from(f.roi_src[q01 + c]);
                            let d11 = f64::from(f.out_roi[q11 + c]) - f64::from(f.roi_src[q11 + c]);
                            let d = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
                            if d != 0.0 {
                                row[j + c] = (row[j + c] + d as f32 * inv255).clamp(0.0, 1.0);
                            }
                        }
                    }
                });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zone_stage_id_roundtrip() {
        for z in [
            Wrinkle323Zone::Ttw,
            Wrinkle323Zone::Czw,
            Wrinkle323Zone::Yzw,
            Wrinkle323Zone::Bbw,
            Wrinkle323Zone::Ljw,
            Wrinkle323Zone::Mow,
            Wrinkle323Zone::Zzw,
            Wrinkle323Zone::Flw,
        ] {
            assert_eq!(Wrinkle323Zone::from_stage_id(z.to_stage_id()), Some(z));
        }
    }

    #[test]
    fn euclidean_dt_matches_bruteforce_and_handles_empty() {
        let (w, h) = (17, 13);
        let empty = vec![0u8; w * h];
        assert!(euclidean_distance_transform_outside(&empty, w, h)
            .iter()
            .all(|&v| v > 1e5));

        let mut mask = vec![0u8; w * h];
        let seeds = [(3usize, 4usize), (11, 2), (9, 10)];
        for &(sx, sy) in &seeds {
            mask[sy * w + sx] = 255;
        }
        let dt = euclidean_distance_transform_outside(&mask, w, h);
        for y in 0..h {
            for x in 0..w {
                let best = seeds
                    .iter()
                    .map(|&(sx, sy)| (x as f32 - sx as f32).hypot(y as f32 - sy as f32))
                    .fold(f32::INFINITY, f32::min);
                assert!((dt[y * w + x] - best).abs() < 1e-4, "mismatch at ({x},{y})");
            }
        }
    }

    #[test]
    fn pou_partition_of_unity_and_zero_core_overlap_on_pinned_template() {
        let tpl_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/retouch/face_wrinkles.template.bin");
        if !tpl_path.exists() {
            return;
        }
        let raw = fs::read(&tpl_path).expect("read template");
        assert_eq!(raw.len(), 194 * 8);
        let mut tpl: Points194 = [[0.0; 2]; 194];
        for (v, bytes) in tpl.iter_mut().flatten().zip(raw.chunks_exact(4)) {
            *v = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        let (w_pou, organ_allow) = build_anatomical_pou_1024(&tpl);
        let npix = WRINKLES_323_PIXELS;

        // 1. Exact algebraic Partition of Unity: sum_z W_z(x, y) == 1.0 everywhere.
        let mut min_sum = f32::INFINITY;
        let mut max_sum = f32::NEG_INFINITY;
        for i in 0..npix {
            let s: f32 = (0..POU_ZONE_COUNT).map(|z| w_pou[z][i]).sum();
            min_sum = min_sum.min(s);
            max_sum = max_sum.max(s);
        }
        assert!(
            min_sum >= 0.999_99 && max_sum <= 1.000_01,
            "PoU sum drifted: [{min_sum}, {max_sum}]"
        );

        // 2. Zero core territory overlap (W_z > 0.50) across all 8 semantic zones,
        //    and every zone (including Ljw!) has substantial core area.
        let mut w8: Vec<Vec<f32>> = vec![
            w_pou[POU_IDX_TTW].clone(),
            w_pou[POU_IDX_CZW].clone(),
            w_pou[POU_IDX_YZW].clone(),
            w_pou[POU_IDX_BBW].clone(),
            w_pou[POU_IDX_LJW].clone(),
            w_pou[POU_IDX_MOW].clone(),
            w_pou[POU_IDX_ZZW].clone(),
        ];
        let w_flw: Vec<f32> = w_pou[POU_IDX_FLW_L]
            .iter()
            .zip(&w_pou[POU_IDX_FLW_R])
            .map(|(&l, &r)| l + r)
            .collect();
        w8.push(w_flw);

        for (zi, w) in w8.iter().enumerate() {
            let core_px = w.iter().filter(|&&v| v > 0.5).count();
            assert!(core_px > 5_000, "zone {zi} core unexpectedly small: {core_px}");
        }
        for a in 0..8 {
            for b in (a + 1)..8 {
                let both = w8[a]
                    .iter()
                    .zip(&w8[b])
                    .filter(|&(&va, &vb)| va > 0.5 && vb > 0.5)
                    .count();
                assert_eq!(both, 0, "zones {a} and {b} core overlapped on {both} pixels");
            }
        }

        // 3. Organ guard protects outer-lip center and eye centers.
        let lip_cx = (tpl[73..95].iter().map(|p| p[0]).sum::<f32>() / 22.0 / 1.5).round() as usize;
        let lip_cy = (tpl[73..95].iter().map(|p| p[1]).sum::<f32>() / 22.0 / 1.5).round() as usize;
        assert!(
            organ_allow[lip_cy * WRINKLES_323_SIDE + lip_cx] < 0.05,
            "lip center must be protected by organ guard"
        );
    }

    #[test]
    fn select_flw_combined_is_continuous_and_preserves_three_lobes() {
        let n = WRINKLES_323_SIDE;
        let gate = vec![1.0_f32; n * n];
        let c6 = vec![0.0_f32; n * n];

        // 1. Small perturbation around c4 = 0.5 must produce a tiny, continuous envelope change
        //    (no binary threshold jump at 128/255).
        let mut c4_lo = vec![0.0_f32; n * n];
        let mut c4_hi = vec![0.0_f32; n * n];
        for y in 400..440 {
            for x in 300..340 {
                c4_lo[y * n + x] = 0.49;
                c4_hi[y * n + x] = 0.51;
            }
        }
        let env_lo = select_flw_combined(&gate, &c4_lo, &c6);
        let env_hi = select_flw_combined(&gate, &c4_hi, &c6);
        let max_jump = env_lo
            .iter()
            .zip(&env_hi)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_jump < 0.15,
            "select_flw_combined jumped discontinuously around c4=0.5: max_jump={max_jump:.4}"
        );
        assert!(
            env_lo[420 * n + 320] > 0.5 && env_hi[420 * n + 320] > 0.5,
            "envelope at c4≈0.5 should remain active without binary dropout"
        );

        // 2. Fragmented 3-component nasolabial folds must keep all 3 lobes (no 2-largest drop!).
        let mut c4_three = vec![0.0_f32; n * n];
        let lobes = [
            (260..310, 420..470), // large lobe 1
            (700..750, 420..470), // large lobe 2
            (270..295, 540..565), // smaller lower fragment (3rd component)
        ];
        for (xr, yr) in lobes {
            for y in yr {
                for x in xr.clone() {
                    c4_three[y * n + x] = 0.90;
                }
            }
        }
        let env_three = select_flw_combined(&gate, &c4_three, &c6);
        assert!(
            env_three[445 * n + 285] > 0.9,
            "lobe 1 must be preserved"
        );
        assert!(
            env_three[445 * n + 725] > 0.9,
            "lobe 2 must be preserved"
        );
        assert!(
            env_three[552 * n + 282] > 0.9,
            "3rd fragmented lobe must NOT be dropped: got {:.4}",
            env_three[552 * n + 282]
        );
    }

    #[test]
    fn project_conserves_energy_on_downscale_without_nn_aliasing() {
        // 1-px vertical stripe (alternating +40 / 0 u8 delta) across a 64×64 ROI on a 64×64 full
        // image. Downscaled 2× to 32×32, nearest-neighbor would either drop the entire stripe (0)
        // or double it (+40); exact area-averaging yields +20 everywhere and conserves energy!
        let full = [64u32, 64u32];
        let (rw, rh) = (64usize, 64usize);
        let roi_src = vec![100u8; rw * rh * 3];
        let mut out_roi = roi_src.clone();
        for y in 0..rh {
            for x in 0..rw {
                if x % 2 == 0 {
                    let k = (y * rw + x) * 3;
                    out_roi[k] = 140;
                    out_roi[k + 1] = 120;
                    out_roi[k + 2] = 60;
                }
            }
        }
        let stage = Wrinkles323Stage {
            zone: Wrinkle323Zone::Flw,
            faces: vec![FaceWrinkle323 {
                rect: [0, 0, 64, 64],
                role_scale: 1.0,
                roi_src,
                delta_q16: Vec::new(),
                delta_right_q16: None,
                out_roi,
            }],
            full,
            applied_key: None,
        };

        // Test `project` (u8 RGBA Frame) at 2× downscale.
        let mut frame = Frame {
            width: 32,
            height: 32,
            rgba: vec![100u8; 32 * 32 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        let cancel = CancellationToken::default();
        stage
            .project(&mut frame, [32, 32], [0, 0], &cancel)
            .expect("project 2x downscale");
        for px in frame.rgba.chunks_exact(4) {
            assert_eq!(px[0], 120, "expected area-averaged R=120, got {}", px[0]);
            assert_eq!(px[1], 110, "expected area-averaged G=110, got {}", px[1]);
            assert_eq!(px[2], 80, "expected area-averaged B=80, got {}", px[2]);
        }

        // Test `project_rgb_f32` at non-integer downscale (64 -> 37): total integrated delta
        // energy must match the full-res mean (+20/255, +10/255, -20/255) without aliasing!
        let (dw, dh) = (37usize, 37usize);
        let base = 100.0_f32 / 255.0_f32;
        let mut rgb = vec![base; dw * dh * 3];
        stage
            .project_rgb_f32(&mut rgb, dw, 0, dh, [dw as u32, dh as u32], [0, 0])
            .expect("project_rgb_f32 non-integer downscale");
        let mut mean_d = [0.0_f64; 3];
        for px in rgb.chunks_exact(3) {
            for c in 0..3 {
                mean_d[c] += (px[c] - base) as f64 * 255.0;
            }
        }
        let npix = (dw * dh) as f64;
        for c in 0..3 {
            mean_d[c] /= npix;
        }
        assert!(
            (mean_d[0] - 20.0).abs() < 0.05
                && (mean_d[1] - 10.0).abs() < 0.05
                && (mean_d[2] + 20.0).abs() < 0.05,
            "non-integer downscale did not conserve delta energy: mean_d={mean_d:?}"
        );
    }
}
