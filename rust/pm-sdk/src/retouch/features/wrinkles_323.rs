//! Native WrinklesMain323 1:1 unified 8-zone facial-wrinkle engine (`wrinkles_main_323.onnx`).
//!
//! 1:1 mirror of `ml/scripts/wrinkles_v1_pipeline.py`:
//! - Aligns each face via 194-point Umeyama similarity transform to the pinned `1536x1536` template.
//! - Builds `t126 [1,4,1024,1024]` from aligned RGB + nostril-perforated `FaceSkin` support.
//! - Shares ONE `wrinkles_main_323.onnx` forward pass per face across all 8 facial wrinkle sliders
//!   (`Yzw`, `Ttw`, `Czw`, `Bbw`, `Ljw`, `Zzw`, `Flw` [incl. L/R split], `Mow`) via an LRU cache.
//! - Evaluates each zone's exact 1:1 regional selector (`select_{ttw,czw,yzw,bbw,ljw,mow,zzw,flw}`)
//!   and worker `wrinkle_gain(strength, linear)` curve, with landmark eye & non-skin protection.

use super::*;
use crate::masks::hlf::fill_polygon_u8;
use crate::retouch::params::SparseSubParams;
use anyhow::ensure;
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
const FLW_MIDLINE_IDX: [usize; 10] = [54, 55, 56, 57, 58, 98, 104, 89, 107, 108];
const SHARED_CACHE_CAP: usize = 4;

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

    #[inline]
    const fn is_linear(self) -> bool {
        matches!(self, Self::Ttw | Self::Czw | Self::Mow)
    }
}

struct SharedFaceRun {
    gate: Vec<f32>,
    planes: Vec<f32>,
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
    tx: f64,
    ty: f64,
}

impl Sim2D {
    fn fit(src: &Points194, dst: &Points194) -> Result<Self> {
        let mean = |p: &Points194, c: usize| {
            p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.0
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (f64::from(s[0]) - sx, f64::from(s[1]) - sy);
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
            tx: dx - a * sx + b * sy,
            ty: dy - b * sx - a * sy,
        })
    }

    #[inline]
    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.b / det);
        Self {
            a,
            b,
            tx: -a * self.tx + b * self.ty,
            ty: -b * self.tx - a * self.ty,
        }
    }

    #[inline]
    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        [
            (self.a * f64::from(x) - self.b * f64::from(y) + self.tx) as f32,
            (self.b * f64::from(x) + self.a * f64::from(y) + self.ty) as f32,
        ]
    }

    #[inline]
    fn apply(self, x: f64, y: f64) -> [f64; 2] {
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
    if linear {
        return x;
    }
    if x <= 0.001 {
        return 0.0;
    }
    let s = x * x;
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

/// Keep the 2 largest 8-connected foreground components (matches `_two_largest_u8`).
fn two_largest_components_u8(binary: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut areas: Vec<(u32, usize)> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut next_label = 0u32;
    for idx in 0..n {
        if binary[idx] == 0 || labels[idx] != 0 {
            continue;
        }
        next_label += 1;
        let lbl = next_label;
        labels[idx] = lbl;
        stack.push(idx);
        let mut area = 0usize;
        while let Some(cur) = stack.pop() {
            area += 1;
            let cx = cur % w;
            let cy = cur / w;
            let y0 = cy.saturating_sub(1);
            let y1 = (cy + 1).min(h - 1);
            let x0 = cx.saturating_sub(1);
            let x1 = (cx + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let ni = row + nx;
                    if binary[ni] != 0 && labels[ni] == 0 {
                        labels[ni] = lbl;
                        stack.push(ni);
                    }
                }
            }
        }
        areas.push((lbl, area));
    }
    if areas.is_empty() {
        return vec![0u8; n];
    }
    areas.sort_by(|a, b| b.1.cmp(&a.1));
    let keep0 = areas[0].0;
    let keep1 = if areas.len() > 1 { areas[1].0 } else { 0 };
    labels
        .into_iter()
        .map(|l| u8::from(l != 0 && (l == keep0 || l == keep1)))
        .collect()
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

/// Exact `select_flw` (`wrinkles_v1_pipeline.py:481` + midline taper `692`) returning `(flw_left, flw_right)`.
fn select_flw_lr(f32_pts: &Points194, gate: &[f32], c4: &[f32], c6: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = WRINKLES_323_SIDE;
    let b4_raw: Vec<u8> = c4
        .iter()
        .map(|&v| u8::from((v * 255.0).round().clamp(0.0, 255.0) > 128.0))
        .collect();
    let b4 = two_largest_components_u8(&b4_raw, n, n);
    let raw2: Vec<u8> = (0..n * n)
        .map(|i| {
            let diff = f32::from(b4[i]) - c6[i];
            u8::from(gate[i] > 0.0 && diff > 0.0 && (gate[i] * diff) > 0.05)
        })
        .collect();
    let b2 = two_largest_components_u8(&raw2, n, n);
    let grown_u8 = dilate_binary_u8(&b2, n, n, 21);
    let grown_f: Vec<f32> = grown_u8.into_iter().map(f32::from).collect();
    let blurred = box_blur_zero_f32(&grown_f, n, n, 21);

    let sum_x: f32 = FLW_MIDLINE_IDX.iter().map(|&idx| f32_pts[idx][0] / 1.5).sum();
    let split = ((sum_x / FLW_MIDLINE_IDX.len() as f32).trunc() as isize).clamp(1, n as isize - 1) as usize;

    let mut flw_l = vec![0.0_f32; n * n];
    let mut flw_r = vec![0.0_f32; n * n];
    let mut col_taper = vec![0.0_f32; n];
    for col in 0..n {
        let dist = (col as f32 + 0.5 - split as f32).abs();
        col_taper[col] = ((dist - 1.5) / 3.0).clamp(0.0, 1.0);
    }
    for row in 0..n {
        let base = row * n;
        for col in 0..n {
            let i = base + col;
            let val = blurred[i] * gate[i] * col_taper[col];
            if col < split {
                flw_l[i] = val;
            } else {
                flw_r[i] = val;
            }
        }
    }
    (flw_l, flw_r)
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
    mask: &[f32],
    mat_1024: Sim2D,
    rw: usize,
    rh: usize,
    eye_512: &[f32],
    skin_gate: &[f32],
) -> Vec<i16> {
    let n = WRINKLES_323_SIDE;
    let mut masked_res = vec![0.0_f32; n * n * 3];
    masked_res
        .par_chunks_exact_mut(n * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let m_row = &mask[y * n..(y + 1) * n];
            let r_row = &residual[y * n * 3..(y + 1) * n * 3];
            for x in 0..n {
                let m = m_row[x];
                if m > 1e-6 {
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
    small: &[u8],
    supp: &[u8],
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    stamp.hash(&mut h);
    full.hash(&mut h);
    rect.hash(&mut h);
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

        let mut faces = Vec::new();
        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::NasolabialFolds);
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
            let Ok(fit_full) = Sim2D::fit(&pts, &tpl) else {
                continue;
            };
            let Some(rect) = fit_full.roi(full) else {
                continue;
            };
            let [l, t, r, b] = rect;
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            let local_pts: Points194 =
                std::array::from_fn(|i| [pts[i][0] - l as f32, pts[i][1] - t as f32]);
            let Ok(mat) = Sim2D::fit(&local_pts, &tpl) else {
                continue;
            };
            let back = mat.inverse();
            let f_pts: Points194 = std::array::from_fn(|i| mat.project(local_pts[i]));
            if !f_pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }

            let fast_key = input_sig.map(|sig| {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                sig.hash(&mut h);
                model_stamp.hash(&mut h);
                full.hash(&mut h);
                rect.hash(&mut h);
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

                let cache_key = fingerprint_face_inputs(&model_stamp, full, rect, &small_1024, &supp_1024);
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
                    let run = Arc::new(SharedFaceRun {
                        gate: out.gate,
                        planes: out.planes,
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

            let p_raw: [[i32; 2]; 194] = std::array::from_fn(|i| {
                [(f_pts[i][0] / 1.5).trunc() as i32, (f_pts[i][1] / 1.5).trunc() as i32]
            });
            let plane = |c: usize| -> &[f32] {
                &shared.planes[c * WRINKLES_323_PIXELS..(c + 1) * WRINKLES_323_PIXELS]
            };
            let eye_512 = build_landmark_eye_512(&f_pts, mat, rw, rh);
            // `mat_1024` maps native ROI `(x, y)` directly to `1024x1024` model grid (`1536 -> 1024` is `* 2/3`).
            let s1024 = WRINKLES_323_SIDE as f64 / WRINKLES_323_CANON as f64;
            let mat_1024 = Sim2D {
                a: mat.a * s1024,
                b: mat.b * s1024,
                tx: mat.tx * s1024,
                ty: mat.ty * s1024,
            };

            let (delta_q16, delta_right_q16) = match zone {
                Wrinkle323Zone::Ttw => {
                    let m = select_ttw(&p_raw, &shared.gate, plane(1), plane(2));
                    (warp_zone_delta_q16(&shared.residual, &m, mat_1024, rw, rh, &eye_512, skin_gate_ref), None)
                }
                Wrinkle323Zone::Czw => {
                    let m = select_czw(&p_raw, &shared.gate, plane(1));
                    (warp_zone_delta_q16(&shared.residual, &m, mat_1024, rw, rh, &eye_512, skin_gate_ref), None)
                }
                Wrinkle323Zone::Yzw => {
                    let m = select_yzw(&p_raw, &shared.gate, plane(4), plane(5), plane(7));
                    (warp_zone_delta_q16(&shared.residual, &m, mat_1024, rw, rh, &eye_512, skin_gate_ref), None)
                }
                Wrinkle323Zone::Bbw => {
                    let m = select_bbw(&p_raw, &shared.gate, plane(1), plane(4), plane(8));
                    (warp_zone_delta_q16(&shared.residual, &m, mat_1024, rw, rh, &eye_512, skin_gate_ref), None)
                }
                Wrinkle323Zone::Ljw => {
                    let scale = img_long / rw.max(rh).max(1) as f32;
                    let m = select_ljw(&f_pts, &p_raw, &shared.gate, plane(4), plane(6), scale);
                    (warp_zone_delta_q16(&shared.residual, &m, mat_1024, rw, rh, &eye_512, skin_gate_ref), None)
                }
                Wrinkle323Zone::Mow => {
                    let m = select_mow(&p_raw, &shared.gate, plane(0), plane(3), plane(6));
                    (warp_zone_delta_q16(&shared.residual, &m, mat_1024, rw, rh, &eye_512, skin_gate_ref), None)
                }
                Wrinkle323Zone::Zzw => {
                    let m = select_zzw(&f_pts, &p_raw, &shared.gate, plane(0));
                    (warp_zone_delta_q16(&shared.residual, &m, mat_1024, rw, rh, &eye_512, skin_gate_ref), None)
                }
                Wrinkle323Zone::Flw => {
                    let (ml, mr) = select_flw_lr(&f_pts, &shared.gate, plane(4), plane(6));
                    let dl = warp_zone_delta_q16(&shared.residual, &ml, mat_1024, rw, rh, &eye_512, skin_gate_ref);
                    let dr = warp_zone_delta_q16(&shared.residual, &mr, mat_1024, rw, rh, &eye_512, skin_gate_ref);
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
        let sx = self.full[0] as f64 / canvas[0] as f64;
        let sy = self.full[1] as f64 / canvas[1] as f64;
        for f in &self.faces {
            cancel.check()?;
            let [l, t, r, b] = f.rect;
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            let x0 = ((l as f64 / sx).floor() as isize - origin[0] as isize).clamp(0, fw as isize) as usize;
            let x1 = ((r as f64 / sx).ceil() as isize - origin[0] as isize).clamp(0, fw as isize) as usize;
            let y0 = ((t as f64 / sy).floor() as isize - origin[1] as isize).clamp(0, fh as isize) as usize;
            let y1 = ((b as f64 / sy).ceil() as isize - origin[1] as isize).clamp(0, fh as isize) as usize;
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            for y in y0..y1 {
                let py = (origin[1] as f64 + y as f64 + 0.5) * sy - 0.5 - t as f64;
                if py < -0.5 || py > rh as f64 - 0.5 {
                    continue;
                }
                let iy = (py.round() as isize).clamp(0, rh as isize - 1) as usize;
                let row_out = y * fw;
                for x in x0..x1 {
                    let px = (origin[0] as f64 + x as f64 + 0.5) * sx - 0.5 - l as f64;
                    if px < -0.5 || px > rw as f64 - 0.5 {
                        continue;
                    }
                    let ix = (px.round() as isize).clamp(0, rw as isize - 1) as usize;
                    let src_k = (iy * rw + ix) * 3;
                    let dst_k = (row_out + x) * 4;
                    for c in 0..3 {
                        let d = i32::from(f.out_roi[src_k + c]) - i32::from(f.roi_src[src_k + c]);
                        if d != 0 {
                            frame.rgba[dst_k + c] = (i32::from(frame.rgba[dst_k + c]) + d).clamp(0, 255) as u8;
                        }
                    }
                }
            }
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
        let sx = self.full[0] as f64 / canvas[0] as f64;
        let sy = self.full[1] as f64 / canvas[1] as f64;
        let inv255 = 1.0_f32 / 255.0_f32;
        for f in &self.faces {
            let [l, t, r, b] = f.rect;
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            let x0 = ((l as f64 / sx).floor() as isize - origin[0] as isize).clamp(0, width as isize) as usize;
            let x1 = ((r as f64 / sx).ceil() as isize - origin[0] as isize).clamp(0, width as isize) as usize;
            if x1 <= x0 {
                continue;
            }
            for dy in 0..rows {
                let y = y_start + dy;
                let py = (origin[1] as f64 + y as f64 + 0.5) * sy - 0.5 - t as f64;
                if py < -0.5 || py > rh as f64 - 0.5 {
                    continue;
                }
                let iy = (py.round() as isize).clamp(0, rh as isize - 1) as usize;
                let row_out = dy * width;
                for x in x0..x1 {
                    let px = (origin[0] as f64 + x as f64 + 0.5) * sx - 0.5 - l as f64;
                    if px < -0.5 || px > rw as f64 - 0.5 {
                        continue;
                    }
                    let ix = (px.round() as isize).clamp(0, rw as isize - 1) as usize;
                    let src_k = (iy * rw + ix) * 3;
                    let dst_k = (row_out + x) * 3;
                    for c in 0..3 {
                        let d = f32::from(f.out_roi[src_k + c]) - f32::from(f.roi_src[src_k + c]);
                        if d != 0.0 {
                            rgb[dst_k + c] = (rgb[dst_k + c] + d * inv255).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
