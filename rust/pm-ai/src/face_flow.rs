//! Neural dense optical-flow face contour smoothing (`face_fluency_flow.onnx`).
//!
//! Aligns each detected face via 142/194-point (or 5-point fallback) similarity transform
//! into a canonical frame, predicts pixel-space backward displacement fields, and projects
//! displacements cleanly back into source-image coordinates.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

use crate::Face;

pub const FLOW_SIZE: u32 = 256;

/// Symmetric canonical 5-point template in 256×256 aligned face space.
#[cfg(test)]
const CANONICAL_5PT: [[f32; 2]; 5] = [
    [97.0, 120.5],  // left eye
    [159.0, 120.5], // right eye
    [128.0, 159.0], // nose tip
    [100.8, 185.0], // left mouth corner
    [155.2, 185.0], // right mouth corner
];

/// Symmetric canonical 5-point template in 256×256 aligned face space for
/// legacy 256×256 neural contour smoothing fallback.
const CANONICAL_5PT_SMOOTH: [[f32; 2]; 5] = [
    [95.7, 119.0],  // left eye
    [160.3, 119.0], // right eye
    [128.0, 157.9], // nose tip
    [98.7, 185.7],  // left mouth corner
    [157.3, 185.7], // right mouth corner
];

/// Cached per-face dense backward optical flow field in canonical 256×256 space.
#[derive(Debug, Clone)]
pub struct FaceFlowField {
    pub width: u32,
    pub height: u32,
    /// 2×3 affine mapping source pixel `(x, y)` -> flow pixel `(u, v)`:
    /// `u = m[0]*x + m[1]*y + m[2]`, `v = m[3]*x + m[4]*y + m[5]`.
    pub flow_from_source: [f32; 6],
    /// 2×2 linear transform mapping flow-space vector `(du, dv)` -> source pixel `(dx, dy)`:
    /// `dx = r[0]*du + r[1]*dv`, `dy = r[2]*du + r[3]*dv`.
    pub source_from_flow_rot: [f32; 4],
    /// Interleaved `(du, dv)` primary slimming flow (`width * height * 2`).
    pub primary_xy: Vec<f32>,
    /// Interleaved `(du, dv)` subtle jaw-preserving slimming flow (`width * height * 2`).
    pub subtle_xy: Vec<f32>,
}

impl FaceFlowField {
    /// Scale geometry matrices from proxy pixel coordinates into full source pixels.
    pub fn scale_to_source(&mut self, scale_x: f32, scale_y: f32) {
        if scale_x <= 0.0 || scale_y <= 0.0 {
            return;
        }
        self.flow_from_source[0] /= scale_x;
        self.flow_from_source[1] /= scale_y;
        self.flow_from_source[3] /= scale_x;
        self.flow_from_source[4] /= scale_y;
        self.source_from_flow_rot[0] *= scale_x;
        self.source_from_flow_rot[1] *= scale_x;
        self.source_from_flow_rot[2] *= scale_y;
        self.source_from_flow_rot[3] *= scale_y;
    }

    /// Bounding box of the 256×256 aligned flow domain in source pixels `[x0, y0, x1, y1]`.
    pub fn source_bounds(&self) -> [f32; 4] {
        let [a, b, tx, c, d, ty] = self.flow_from_source;
        let det = a * d - b * c;
        if det.abs() < 1e-10 {
            return [0.0; 4];
        }
        let inv = |u: f32, v: f32| -> [f32; 2] {
            let qx = u - tx;
            let qy = v - ty;
            [(d * qx - b * qy) / det, (-c * qx + a * qy) / det]
        };
        let w = self.width as f32;
        let h = self.height as f32;
        let corners = [inv(0.0, 0.0), inv(w, 0.0), inv(0.0, h), inv(w, h)];
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for [cx, cy] in corners {
            x0 = x0.min(cx);
            y0 = y0.min(cy);
            x1 = x1.max(cx);
            y1 = y1.max(cy);
        }
        [x0, y0, x1, y1]
    }

    /// Sample backward displacement `(dx, dy)` in source pixels for destination `(sx, sy)`.
    ///
    /// `left_strength` and `right_strength` are signed strengths (`1.0` = slider `+100`),
    /// blended smoothly across the canonical face midline (`u = 128`).
    #[inline]
    pub fn sample_source_displacement(
        &self,
        sx: f32,
        sy: f32,
        left_strength: f32,
        right_strength: f32,
        subtle_mix: f32,
    ) -> (f32, f32) {
        let m = &self.flow_from_source;
        let fu = m[0] * sx + m[1] * sy + m[2];
        let fv = m[3] * sx + m[4] * sy + m[5];
        let max_u = (self.width.saturating_sub(1)) as f32;
        let max_v = (self.height.saturating_sub(1)) as f32;
        if fu < 0.0 || fv < 0.0 || fu >= max_u || fv >= max_v {
            return (0.0, 0.0);
        }
        // Smooth left/right split across the canonical vertical midline (u = 128).
        let mid = 0.5 * self.width as f32;
        let half_band = 0.05 * self.width as f32; // ~12.8 px transition band
        let t_lr = ((fu - (mid - half_band)) / (2.0 * half_band)).clamp(0.0, 1.0);
        let s_lr = t_lr * t_lr * (3.0 - 2.0 * t_lr);
        let strength = left_strength * (1.0 - s_lr) + right_strength * s_lr;
        if strength.abs() < 1e-5 {
            return (0.0, 0.0);
        }

        let x0 = fu.floor() as usize;
        let y0 = fv.floor() as usize;
        let x1 = (x0 + 1).min(self.width as usize - 1);
        let y1 = (y0 + 1).min(self.height as usize - 1);
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let w = self.width as usize;

        let sample_buf = |buf: &[f32]| -> (f32, f32) {
            let i00 = (y0 * w + x0) * 2;
            let i10 = (y0 * w + x1) * 2;
            let i01 = (y1 * w + x0) * 2;
            let i11 = (y1 * w + x1) * 2;
            let u_top = buf[i00] + (buf[i10] - buf[i00]) * tx;
            let u_bot = buf[i01] + (buf[i11] - buf[i01]) * tx;
            let v_top = buf[i00 + 1] + (buf[i10 + 1] - buf[i00 + 1]) * tx;
            let v_bot = buf[i01 + 1] + (buf[i11 + 1] - buf[i01 + 1]) * tx;
            (u_top + (u_bot - u_top) * ty, v_top + (v_bot - v_top) * ty)
        };

        let (pu, pv) = sample_buf(&self.primary_xy);
        let (du, dv) = if subtle_mix > 1e-4 && self.subtle_xy.len() == self.primary_xy.len() {
            let (su, sv) = sample_buf(&self.subtle_xy);
            let k = subtle_mix.clamp(0.0, 1.0);
            (pu * (1.0 - k) + su * k, pv * (1.0 - k) + sv * k)
        } else {
            (pu, pv)
        };

        // Smooth edge taper near the 256×256 border so projection into source pixels is C¹ seamless.
        let edge_u = fu.min(max_u - fu);
        let edge_v = fv.min(max_v - fv);
        let edge = (edge_u.min(edge_v) / 8.0).clamp(0.0, 1.0);
        let win = edge * edge * (3.0 - 2.0 * edge);

        // Positive slimming receives balanced gain when stacked with structural contour sliders;
        // negative widening uses a softer gain to prevent outward boundary folding.
        let gain = if strength >= 0.0 {
            strength * 1.12
        } else {
            strength * 0.85
        } * win;

        let su = du * gain;
        let sv = dv * gain;
        let r = &self.source_from_flow_rot;
        (r[0] * su + r[1] * sv, r[2] * su + r[3] * sv)
    }

    /// Sample backward displacement `(dx, dy)` in source pixels for calibrated neural
    /// contour smoothing (`face_fluency_flow.onnx`, 1:1 calibrated at `strength = 1.0`).
    #[inline]
    pub fn sample_smooth_displacement(&self, sx: f32, sy: f32, strength: f32) -> (f32, f32) {
        if strength.abs() < 1e-5 {
            return (0.0, 0.0);
        }
        let m = &self.flow_from_source;
        let fu = m[0] * sx + m[1] * sy + m[2];
        let fv = m[3] * sx + m[4] * sy + m[5];
        let max_u = (self.width.saturating_sub(1)) as f32;
        let max_v = (self.height.saturating_sub(1)) as f32;
        if fu < 0.0 || fv < 0.0 || fu >= max_u || fv >= max_v {
            return (0.0, 0.0);
        }
        let x0 = fu.floor() as usize;
        let y0 = fv.floor() as usize;
        let x1 = (x0 + 1).min(self.width as usize - 1);
        let y1 = (y0 + 1).min(self.height as usize - 1);
        let tx = fu - x0 as f32;
        let ty = fv - y0 as f32;
        let w = self.width as usize;
        let buf = &self.primary_xy;
        let i00 = (y0 * w + x0) * 2;
        let i10 = (y0 * w + x1) * 2;
        let i01 = (y1 * w + x0) * 2;
        let i11 = (y1 * w + x1) * 2;
        let u_top = buf[i00] + (buf[i10] - buf[i00]) * tx;
        let u_bot = buf[i01] + (buf[i11] - buf[i01]) * tx;
        let v_top = buf[i00 + 1] + (buf[i10 + 1] - buf[i00 + 1]) * tx;
        let v_bot = buf[i01 + 1] + (buf[i11 + 1] - buf[i01 + 1]) * tx;
        let du = u_top + (u_bot - u_top) * ty;
        let dv = v_top + (v_bot - v_top) * ty;

        let edge_u = fu.min(max_u - fu);
        let edge_v = fv.min(max_v - fv);
        let edge = (edge_u.min(edge_v) / 8.0).clamp(0.0, 1.0);
        let win = edge * edge * (3.0 - 2.0 * edge);

        let gain = strength * win;
        let su = du * gain;
        let sv = dv * gain;
        let r = &self.source_from_flow_rot;
        (r[0] * su + r[1] * sv, r[2] * su + r[3] * sv)
    }

    /// Produce a median-despiked and Gaussian-smoothed copy of this flow field so
    /// `face_smooth_flow` behaves strictly as a C² local detail residual without jagged islands.
    pub fn smoothed_residual_field(&self) -> Self {
        let w = self.width as usize;
        let h = self.height as usize;
        if w < 3 || h < 3 || self.primary_xy.len() != w * h * 2 {
            return self.clone();
        }
        // Cache by buffer identity + sample fingerprint so repeated `faceFluency` drags skip CPU blur.
        let mut fp = (w as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (h as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (self.primary_xy.len() as u64);
        let stride = (self.primary_xy.len() / 64).max(1);
        let mut idx = 0usize;
        while idx < self.primary_xy.len() {
            fp = fp.rotate_left(7) ^ u64::from(self.primary_xy[idx].to_bits());
            idx += stride;
        }
        let cache_key = (self.primary_xy.as_ptr() as usize, self.primary_xy.len(), fp);
        static SMOOTH_CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<((usize, usize, u64), Vec<f32>)>>> =
            std::sync::OnceLock::new();
        let cache = SMOOTH_CACHE.get_or_init(|| std::sync::Mutex::new(Vec::with_capacity(16)));
        if let Ok(guard) = cache.lock() {
            if let Some((_, cached_xy)) = guard.iter().find(|(k, _)| *k == cache_key) {
                return Self {
                    width: self.width,
                    height: self.height,
                    flow_from_source: self.flow_from_source,
                    source_from_flow_rot: self.source_from_flow_rot,
                    primary_xy: cached_xy.clone(),
                    subtle_xy: self.subtle_xy.clone(),
                };
            }
        }
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let rows_per = h.div_ceil(n_threads).max(1);

        // 1. Parallel 3x3 median filter per component to suppress impulse spikes / isolated hot spots.
        let mut median_xy = vec![0.0f32; w * h * 2];
        let src_xy = &self.primary_xy;
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in median_xy.chunks_mut(rows_per * w * 2).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let mut win_u = [0.0f32; 9];
                    let mut win_v = [0.0f32; 9];
                    let chunk_rows = chunk.len() / (w * 2);
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let out_row = ly * w * 2;
                        for x in 0..w {
                            let mut k = 0usize;
                            for dy in -1isize..=1 {
                                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                                for dx in -1isize..=1 {
                                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                                    let idx = (yy * w + xx) * 2;
                                    win_u[k] = src_xy[idx];
                                    win_v[k] = src_xy[idx + 1];
                                    k += 1;
                                }
                            }
                            win_u.sort_by(f32::total_cmp);
                            win_v.sort_by(f32::total_cmp);
                            let out = out_row + x * 2;
                            chunk[out] = win_u[4];
                            chunk[out + 1] = win_v[4];
                        }
                    }
                });
            }
        });

        // 2. Parallel separable Gaussian smoothing (radius = 2, sigma = 1.2 in 256x256 flow space)
        // to preserve local cheekbone/jawline detail while damping residual 3x3-median quantization.
        const R: usize = 2;
        const SIGMA: f32 = 1.2;
        let mut kernel = [0.0f32; 2 * R + 1];
        let mut ksum = 0.0f32;
        for i in 0..=2 * R {
            let d = i as f32 - R as f32;
            let val = (-d * d / (2.0 * SIGMA * SIGMA)).exp();
            kernel[i] = val;
            ksum += val;
        }
        for v in &mut kernel {
            *v /= ksum;
        }

        let mut tmp_xy = vec![0.0f32; w * h * 2];
        std::thread::scope(|scope| {
            let med_ref = &median_xy;
            for (chunk_idx, chunk) in tmp_xy.chunks_mut(rows_per * w * 2).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = chunk.len() / (w * 2);
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let in_row = y * w * 2;
                        let out_row = ly * w * 2;
                        for x in 0..w {
                            let mut acc_u = 0.0f32;
                            let mut acc_v = 0.0f32;
                            for (ki, &kw) in kernel.iter().enumerate() {
                                let xx = (x as isize + ki as isize - R as isize).clamp(0, w as isize - 1) as usize;
                                let idx = in_row + xx * 2;
                                acc_u += med_ref[idx] * kw;
                                acc_v += med_ref[idx + 1] * kw;
                            }
                            let out = out_row + x * 2;
                            chunk[out] = acc_u;
                            chunk[out + 1] = acc_v;
                        }
                    }
                });
            }
        });

        let mut smooth_xy = vec![0.0f32; w * h * 2];
        std::thread::scope(|scope| {
            let tmp_ref = &tmp_xy;
            for (chunk_idx, chunk) in smooth_xy.chunks_mut(rows_per * w * 2).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = chunk.len() / (w * 2);
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let out_row = ly * w * 2;
                        for x in 0..w {
                            let mut acc_u = 0.0f32;
                            let mut acc_v = 0.0f32;
                            for (ki, &kw) in kernel.iter().enumerate() {
                                let yy = (y as isize + ki as isize - R as isize).clamp(0, h as isize - 1) as usize;
                                let idx = (yy * w + x) * 2;
                                acc_u += tmp_ref[idx] * kw;
                                acc_v += tmp_ref[idx + 1] * kw;
                            }
                            let out = out_row + x * 2;
                            chunk[out] = acc_u;
                            chunk[out + 1] = acc_v;
                        }
                    }
                });
            }
        });

        if let Ok(mut guard) = cache.lock() {
            if let Some(pos) = guard.iter().position(|(k, _)| *k == cache_key) {
                guard.remove(pos);
            } else if guard.len() >= 16 {
                guard.remove(0);
            }
            guard.push((cache_key, smooth_xy.clone()));
        }

        Self {
            width: self.width,
            height: self.height,
            flow_from_source: self.flow_from_source,
            source_from_flow_rot: self.source_from_flow_rot,
            primary_xy: smooth_xy,
            subtle_xy: self.subtle_xy.clone(),
        }
    }
}

/// Closed-form 2D Umeyama similarity fit (`dst = [a, -b; b, a] * src + [tx, ty]`).
/// Returns `(flow_from_source, source_from_flow_rot)` or `None` if degenerate.
pub fn fit_similarity_2d_slice(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Option<([f32; 6], [f32; 4])> {
    let n = src.len();
    if n < 2 || n != dst.len() || src.iter().flatten().any(|v| !v.is_finite()) || dst.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let nf = n as f64;
    let mut ms = [0.0f64; 2];
    let mut md = [0.0f64; 2];
    for i in 0..n {
        ms[0] += src[i][0] as f64;
        ms[1] += src[i][1] as f64;
        md[0] += dst[i][0] as f64;
        md[1] += dst[i][1] as f64;
    }
    ms[0] /= nf;
    ms[1] /= nf;
    md[0] /= nf;
    md[1] /= nf;

    let mut var_s = 0.0f64;
    let mut num_a = 0.0f64;
    let mut num_b = 0.0f64;
    for i in 0..n {
        let sx = src[i][0] as f64 - ms[0];
        let sy = src[i][1] as f64 - ms[1];
        let dx = dst[i][0] as f64 - md[0];
        let dy = dst[i][1] as f64 - md[1];
        var_s += sx * sx + sy * sy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
    }
    if var_s < 1.0 {
        return None;
    }
    let a = num_a / var_s;
    let b = num_b / var_s;
    let det = a * a + b * b;
    if det < 1e-8 || !det.is_finite() {
        return None;
    }
    let tx = md[0] - (a * ms[0] - b * ms[1]);
    let ty = md[1] - (b * ms[0] + a * ms[1]);
    let ia = a / det;
    let ib = -b / det;
    Some((
        [a as f32, -b as f32, tx as f32, b as f32, a as f32, ty as f32],
        [ia as f32, -ib as f32, ib as f32, ia as f32],
    ))
}

/// Closed-form 2D similarity fit (`dst = [a, -b; b, a] * src + [tx, ty]`).
/// Returns `(flow_from_source, source_from_flow_rot)` or `None` if degenerate.
pub fn fit_similarity_2d(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> Option<([f32; 6], [f32; 4])> {
    fit_similarity_2d_slice(src, dst)
}

fn face_five_points(face: &Face) -> Option<[[f32; 2]; 5]> {
    let kps = face.kps;
    let iod = (kps[1][0] - kps[0][0]).hypot(kps[1][1] - kps[0][1]);
    if iod > 4.0 && kps.iter().flatten().all(|v| v.is_finite()) {
        return Some(kps);
    }
    if let Some(lm) = face
        .landmarks_194
        .as_deref()
        .filter(|p| p.len() >= crate::anatomy::lm194::BASE_142)
    {
        let pts = [
            lm[crate::anatomy::lm194::LEFT_PUPIL],
            lm[crate::anatomy::lm194::RIGHT_PUPIL],
            lm[crate::anatomy::lm194::NOSE_TIP],
            lm[crate::anatomy::lm194::MOUTH_LEFT_CORNER],
            lm[crate::anatomy::lm194::MOUTH_RIGHT_CORNER],
        ];
        if (pts[1][0] - pts[0][0]).hypot(pts[1][1] - pts[0][1]) > 4.0
            && pts.iter().flatten().all(|v| v.is_finite())
        {
            return Some(pts);
        }
    }
    if face.landmarks.len() == crate::anatomy::lm106::COUNT {
        let lm = &face.landmarks;
        let mean_range = |r: std::ops::Range<usize>| -> [f32; 2] {
            let n = r.len() as f32;
            let mut acc = [0.0f32; 2];
            for i in r {
                acc[0] += lm[i][0] / n;
                acc[1] += lm[i][1] / n;
            }
            acc
        };
        let le = mean_range(crate::anatomy::lm106::LEFT_EYE);
        let re = mean_range(crate::anatomy::lm106::RIGHT_EYE);
        let nose = lm[crate::anatomy::lm106::NOSE_TIP];
        let ml = lm[crate::anatomy::lm106::MOUTH_LEFT_CORNER];
        let mr = lm[crate::anatomy::lm106::MOUTH_RIGHT_CORNER];
        let pts = [le, re, nose, ml, mr];
        if (re[0] - le[0]).hypot(re[1] - le[1]) > 4.0
            && pts.iter().flatten().all(|v| v.is_finite())
        {
            return Some(pts);
        }
    }
    None
}

const FLUENCY_TEMPLATE_SHA256: &str =
    "b35c16b1bc6a6555553f6c59e24796d38700f81054f235de8970c299bd4a7d49";

fn load_fluency_template(model_path: &std::path::Path) -> Result<Option<[[f32; 2]; 194]>> {
    use sha2::{Digest, Sha256};
    let tpl_path = model_path.with_extension("template.bin");
    if !tpl_path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read(&tpl_path)
        .with_context(|| format!("read fluency template {}", tpl_path.display()))?;
    anyhow::ensure!(
        raw.len() == 194 * 8,
        "face_fluency_flow template size mismatch: got {}, expected 1552",
        raw.len()
    );
    let sha = format!("{:x}", Sha256::digest(&raw));
    anyhow::ensure!(
        sha == FLUENCY_TEMPLATE_SHA256,
        "face_fluency_flow template SHA-256 mismatch: {sha}"
    );
    let mut pts = [[0.0f32; 2]; 194];
    for (i, chunk) in raw.chunks_exact(8).enumerate() {
        pts[i][0] = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
        pts[i][1] = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
    }
    Ok(Some(pts))
}

fn detect_smooth_flow_contract(session: &Session) -> (String, usize) {
    if let Some(inp) = session.inputs().first() {
        let name = inp.name().to_string();
        if let ort::value::ValueType::Tensor { shape, .. } = inp.dtype() {
            if let Some(&h) = shape.get(2) {
                if h == 512 {
                    return (name, 512);
                }
            }
        }
        return (name, FLOW_SIZE as usize);
    }
    ("rgb_mask".to_string(), FLOW_SIZE as usize)
}

/// Rasterize the 45-point contour ring (`P159..164` + `P109..147`, radius=26, thickness=26)
/// into a 512×512 `[0, 1]` mask matching the 1:1 512² training contract.
fn rasterize_contour_band_512(pts194: &[[f32; 2]], m: &[f32; 6]) -> Vec<f32> {
    let sz = 512usize;
    let mut band = vec![0.0f32; sz * sz];
    let r_in_sq = 13.0f32 * 13.0f32;
    let r_out_sq = 39.5f32 * 39.5f32;
    let indices = (159..165).chain(109..148);
    for idx in indices {
        let [px, py] = pts194[idx];
        let cx_f = m[0] * px + m[1] * py + m[2];
        let cy_f = m[3] * px + m[4] * py + m[5];
        if !cx_f.is_finite() || !cy_f.is_finite() {
            continue;
        }
        let cx = cx_f.clamp(-1e6, 1e6) as i32;
        let cy = cy_f.clamp(-1e6, 1e6) as i32;
        let y0 = (cy - 40).max(0);
        let y1 = (cy + 40).min(sz as i32 - 1);
        let x0 = (cx - 40).max(0);
        let x1 = (cx + 40).min(sz as i32 - 1);
        if y0 > y1 || x0 > x1 {
            continue;
        }
        for y in (y0 as usize)..=(y1 as usize) {
            let dy = (y as i32 - cy) as f32;
            let dy2 = dy * dy;
            let row = y * sz;
            for x in (x0 as usize)..=(x1 as usize) {
                let dx = (x as i32 - cx) as f32;
                let d2 = dx * dx + dy2;
                if (r_in_sq..=r_out_sq).contains(&d2) {
                    band[row + x] = 1.0;
                }
            }
        }
    }
    band
}

/// Separable Gaussian blur (`sigma = 1.5`, constant zero border) on a square `[sz × sz]` mask.
fn gaussian_blur_mask_sigma15(mask: &mut [f32], sz: usize) {
    const RADIUS: usize = 5;
    // Normalized exp(-k^2 / (2 * 1.5^2)) for k = -5..=5
    const K: [f32; 11] = [
        0.00102838, 0.00759876, 0.03600077, 0.10936069, 0.21300544, 0.26601192,
        0.21300544, 0.10936069, 0.03600077, 0.00759876, 0.00102838,
    ];
    let mut tmp = vec![0.0f32; sz * sz];
    for y in 0..sz {
        let row = y * sz;
        for x in 0..sz {
            let mut acc = 0.0f32;
            for (ki, &w) in K.iter().enumerate() {
                let sx = x as isize + ki as isize - RADIUS as isize;
                if sx >= 0 && (sx as usize) < sz {
                    acc += mask[row + sx as usize] * w;
                }
            }
            tmp[row + x] = acc;
        }
    }
    for y in 0..sz {
        let row = y * sz;
        for x in 0..sz {
            let mut acc = 0.0f32;
            for (ki, &w) in K.iter().enumerate() {
                let sy = y as isize + ki as isize - RADIUS as isize;
                if sy >= 0 && (sy as usize) < sz {
                    acc += tmp[sy as usize * sz + x] * w;
                }
            }
            mask[row + x] = acc.clamp(0.0, 1.0);
        }
    }
}

/// Neural dense contour-smoothing optical flow (`face_fluency_flow.onnx`).
///
/// Auto-detects the canonical 512×512 1:1 model (`[-1, 1]` RGB + 45-pt contour ring × foreground
/// mask with 142/194-pt Umeyama alignment) vs legacy 256×256 `[0, 1]` RGB + face-skin mask,
/// outputting a 2-channel half-canvas normalized backward displacement field (`flow * 0.5 * W`).
pub struct FaceSmoothFlow {
    session: Session,
    input_name: String,
    size: usize,
    template_194: Option<[[f32; 2]; 194]>,
}

impl FaceSmoothFlow {
    pub(crate) fn from_session_with_path(
        session: Session,
        model_path: &std::path::Path,
    ) -> Result<Self> {
        let (input_name, size) = detect_smooth_flow_contract(&session);
        let template_194 = load_fluency_template(model_path)?;
        Ok(Self {
            session,
            input_name,
            size,
            template_194,
        })
    }

    pub(crate) fn session(&self) -> &Session { &self.session }

    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Self::from_session_with_path(session, std::path::Path::new(model_path))
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session_cpu(model_path)?;
        Self::from_session_with_path(session, std::path::Path::new(model_path))
    }

    /// Infer the dense contour-smoothing backward flow field for one face in `proxy` space.
    /// `fg_mask` is an optional single-channel proxy-sized `u8` foreground mask (person minus hands
    /// for the 512² 1:1 model, or face skin for legacy 256²).
    pub fn infer(
        &mut self,
        proxy: &image::RgbImage,
        face: &Face,
        fg_mask: Option<&[u8]>,
    ) -> Result<FaceFlowField> {
        let sz = self.size;
        let is_512 = sz == 512;
        let (flow_from_source, source_from_flow_rot) = if is_512 {
            if let (Some(pts194), Some(tpl194)) = (
                face.landmarks_194.as_deref().filter(|p| p.len() == 194),
                self.template_194.as_ref(),
            ) {
                let left = (pts194[109][0] - pts194[54][0]).hypot(pts194[109][1] - pts194[54][1]);
                let right = (pts194[141][0] - pts194[54][0]).hypot(pts194[141][1] - pts194[54][1]);
                let n = if 0.33 * right <= left && left <= 3.0 * right { 142 } else { 194 };
                fit_similarity_2d_slice(&pts194[..n], &tpl194[..n])
                    .context("degenerate 142/194-point Umeyama similarity fit for face_fluency_flow")?
            } else {
                let kps = face_five_points(face)
                    .context("missing valid landmarks for face_fluency_flow")?;
                let dst512 = CANONICAL_5PT_SMOOTH.map(|[x, y]| [x * 2.0, y * 2.0]);
                fit_similarity_2d(&kps, &dst512)
                    .context("degenerate 5-point similarity fit for face_fluency_flow")?
            }
        } else {
            let kps = face_five_points(face)
                .context("missing valid 5-point landmarks for face_fluency_flow")?;
            fit_similarity_2d(&kps, &CANONICAL_5PT_SMOOTH)
                .context("degenerate 5-point similarity fit for face_fluency_flow")?
        };

        let [a, b, tx, c, d, ty] = flow_from_source;
        let det = a * d - b * c;
        let w_img = proxy.width() as i32;
        let h_img = proxy.height() as i32;
        let expected_mask = (proxy.width() as usize) * (proxy.height() as usize);
        let valid_mask = fg_mask.filter(|m| m.len() == expected_mask);

        let band_512 = if is_512 {
            face.landmarks_194
                .as_deref()
                .filter(|p| p.len() == 194)
                .map(|pts| rasterize_contour_band_512(pts, &flow_from_source))
        } else {
            None
        };

        let mut input = Array4::<f32>::zeros((1, 4, sz, sz));
        let mut mask_plane = vec![0.0f32; sz * sz];
        let coord_scale = sz as f32 / FLOW_SIZE as f32;

        for y in 0..sz {
            for x in 0..sz {
                let qx = x as f32 - tx;
                let qy = y as f32 - ty;
                let sx = (d * qx - b * qy) / det;
                let sy = (-c * qx + a * qy) / det;
                let ix = sx.floor() as i32;
                let iy = sy.floor() as i32;
                let fx = sx - ix as f32;
                let fy = sy - iy as f32;
                let at = |xx: i32, yy: i32, ch: usize| -> f32 {
                    let cx = xx.clamp(0, w_img - 1) as u32;
                    let cy = yy.clamp(0, h_img - 1) as u32;
                    proxy.get_pixel(cx, cy)[ch] as f32
                };
                for ch in 0..3 {
                    let top = at(ix, iy, ch) * (1.0 - fx) + at(ix + 1, iy, ch) * fx;
                    let bot = at(ix, iy + 1, ch) * (1.0 - fx) + at(ix + 1, iy + 1, ch) * fx;
                    let val = top * (1.0 - fy) + bot * fy;
                    input[[0, ch, y, x]] = if is_512 {
                        (val - 127.5) * (1.0 / 127.5)
                    } else {
                        val * (1.0 / 255.0)
                    };
                }
                let fg_val = if let Some(mask) = valid_mask {
                    let at_m = |xx: i32, yy: i32| -> f32 {
                        if xx < 0 || yy < 0 || xx >= w_img || yy >= h_img {
                            return 0.0;
                        }
                        mask[yy as usize * (w_img as usize) + xx as usize] as f32 * (1.0 / 255.0)
                    };
                    let top = at_m(ix, iy) * (1.0 - fx) + at_m(ix + 1, iy) * fx;
                    let bot = at_m(ix, iy + 1) * (1.0 - fx) + at_m(ix + 1, iy + 1) * fx;
                    top * (1.0 - fy) + bot * fy
                } else {
                    // Soft canonical oval fallback when semantic foreground parsing is unavailable.
                    let nx = (x as f32 - 128.0 * coord_scale) / (76.0 * coord_scale);
                    let ny = (y as f32 - 140.0 * coord_scale) / (96.0 * coord_scale);
                    let r = (nx * nx + ny * ny).sqrt();
                    (1.0 - ((r - 0.85) / 0.15).clamp(0.0, 1.0)).clamp(0.0, 1.0)
                };
                mask_plane[y * sz + x] = if let Some(ref band) = band_512 {
                    (band[y * sz + x] * fg_val).clamp(0.0, 1.0)
                } else {
                    fg_val.clamp(0.0, 1.0)
                };
            }
        }

        if is_512 && band_512.is_some() {
            gaussian_blur_mask_sigma15(&mut mask_plane, sz);
        }
        for y in 0..sz {
            let row = y * sz;
            for x in 0..sz {
                input[[0, 3, y, x]] = mask_plane[row + x];
            }
        }

        let value =
            ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let input_name = self.input_name.as_str();
        let data = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![input_name => value],
            |e| anyhow::anyhow!("face_fluency_flow infer failed: {e:?}"),
            |outputs| {
                let (shape, data) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let channels = shape.get(1).copied().unwrap_or(0) as usize;
                let plane = sz * sz;
                if channels != 2 || data.len() < 2 * plane {
                    anyhow::bail!("unexpected face_fluency_flow output shape: {shape:?}");
                }
                Ok(data.to_vec())
            },
        )?;
        let plane = sz * sz;

        // Convert half-canvas normalized displacement units (`1.0 = 0.5 * sz`, i.e. 256 px512
        // or 128 px256) into canonical flow-grid pixel displacement units.
        let scale = 0.5 * sz as f32;
        let mut primary_xy = vec![0.0f32; plane * 2];
        for i in 0..plane {
            let dx = data[i] * scale;
            let dy = data[plane + i] * scale;
            primary_xy[i * 2] = if dx.is_finite() { dx } else { 0.0 };
            primary_xy[i * 2 + 1] = if dy.is_finite() { dy } else { 0.0 };
        }

        Ok(FaceFlowField {
            width: sz as u32,
            height: sz as u32,
            flow_from_source,
            source_from_flow_rot,
            primary_xy,
            subtle_xy: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_fit_and_scale_to_source_round_trip() {
        // Rotate & scale the canonical 5 points into a 2000×3000 photo
        let angle = 0.22f32;
        let scale = 2.5f32;
        let tx = 410.0f32;
        let ty = 620.0f32;
        let (ca, sa) = (angle.cos() * scale, angle.sin() * scale);
        let mut src = [[0.0f32; 2]; 5];
        for i in 0..5 {
            let [u, v] = CANONICAL_5PT[i];
            src[i] = [ca * u - sa * v + tx, sa * u + ca * v + ty];
        }
        let (m, rot) = fit_similarity_2d(&src, &CANONICAL_5PT).unwrap();
        for i in 0..5 {
            let u = m[0] * src[i][0] + m[1] * src[i][1] + m[2];
            let v = m[3] * src[i][0] + m[4] * src[i][1] + m[5];
            assert!((u - CANONICAL_5PT[i][0]).abs() < 1e-3);
            assert!((v - CANONICAL_5PT[i][1]).abs() < 1e-3);
        }
        // Pushing a unit vector forward then back must recover identity
        let du = 3.0f32;
        let dv = -2.0f32;
        let dx = rot[0] * du + rot[1] * dv;
        let dy = rot[2] * du + rot[3] * dv;
        let du2 = m[0] * dx + m[1] * dy;
        let dv2 = m[3] * dx + m[4] * dy;
        assert!((du2 - du).abs() < 1e-3 && (dv2 - dv).abs() < 1e-3);

        // Scaling proxy->source preserves exact displacement scaling
        let mut field = FaceFlowField {
            width: FLOW_SIZE,
            height: FLOW_SIZE,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: vec![0.0; (FLOW_SIZE * FLOW_SIZE * 2) as usize],
            subtle_xy: vec![0.0; (FLOW_SIZE * FLOW_SIZE * 2) as usize],
        };
        for i in 0..(FLOW_SIZE * FLOW_SIZE) as usize {
            field.primary_xy[i * 2] = -2.0;
            field.primary_xy[i * 2 + 1] = 0.5;
        }
        let (d0x, d0y) = field.sample_source_displacement(src[2][0], src[2][1], 1.0, 1.0, 0.0);
        field.scale_to_source(2.0, 3.0);
        let (d1x, d1y) =
            field.sample_source_displacement(src[2][0] * 2.0, src[2][1] * 3.0, 1.0, 1.0, 0.0);
        assert!((d1x - d0x * 2.0).abs() < 1e-2);
        assert!((d1y - d0y * 3.0).abs() < 1e-2);
    }

    #[test]
    fn left_right_split_independently_controls_each_cheek() {
        let (m, rot) = fit_similarity_2d(&CANONICAL_5PT, &CANONICAL_5PT).unwrap();
        let mut field = FaceFlowField {
            width: FLOW_SIZE,
            height: FLOW_SIZE,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: vec![0.0; (FLOW_SIZE * FLOW_SIZE * 2) as usize],
            subtle_xy: vec![0.0; (FLOW_SIZE * FLOW_SIZE * 2) as usize],
        };
        for y in 0..FLOW_SIZE as usize {
            for x in 0..FLOW_SIZE as usize {
                let idx = (y * FLOW_SIZE as usize + x) * 2;
                field.primary_xy[idx] = if x < 128 { -4.0 } else { 4.0 };
            }
        }
        // Only left side active
        let (lx, _) = field.sample_source_displacement(80.0, 160.0, 1.0, 0.0, 0.0);
        let (rx, _) = field.sample_source_displacement(180.0, 160.0, 1.0, 0.0, 0.0);
        assert!(lx < -3.0, "left cheek should move, got {lx}");
        assert!(rx.abs() < 1e-4, "right cheek must stay stationary, got {rx}");
    }
}
