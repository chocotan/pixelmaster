//! Neural dense optical-flow face contour smoothing (`face_fluency_flow.onnx`).
//!
//! Aligns each detected face via 142/194-point (or 5-point fallback) similarity transform
//! into a canonical frame, predicts pixel-space backward displacement fields, and projects
//! displacements cleanly back into source-image coordinates.

use crate::anatomy::{lm106, lm194};
use crate::Face;
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{Tensor, TensorElementType, ValueType},
};
use pm_render_contract::math::bilinear_mix_f32;
use std::path::Path;

/// Compatibility grid for existing geometric fields, independent of ONNX resolution.
pub const FLOW_SIZE: u32 = 256;
pub const MODEL_FILENAME: &str = "face_fluency_flow.onnx";
pub(crate) const TEMPLATE_FILENAME: &str = "face_fluency_flow.template.bin";

const EDGE: usize = 512;
const PLANE: usize = EDGE * EDGE;
const INPUT: &str = "input";
const OUTPUT: &str = "flow";
const INPUT_SHAPE: [i64; 4] = [1, 4, EDGE as i64, EDGE as i64];
const OUTPUT_SHAPE: [i64; 4] = [1, 2, EDGE as i64, EDGE as i64];

/// Symmetric canonical 5-point template in 256×256 aligned face space.
#[cfg(test)]
const CANONICAL_5PT: [[f32; 2]; 5] = [
    [97.0, 120.5],  // left eye
    [159.0, 120.5], // right eye
    [128.0, 159.0], // nose tip
    [100.8, 185.0], // left mouth corner
    [155.2, 185.0], // right mouth corner
];

/// Five-point alignment in 512 px crop coordinates when a face lacks LM194.
const FALLBACK_5PT: [[f32; 2]; 5] = [
    [191.4, 238.0], [320.6, 238.0], [256.0, 315.8], [197.4, 371.4], [314.6, 371.4],
];

/// Per-face backward displacement in aligned flow pixels.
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

    /// Bounding box of the aligned flow domain in source pixels `[x0, y0, x1, y1]`.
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
        let components = w.checked_mul(h).and_then(|pixels| pixels.checked_mul(2));
        if w < 3 || h < 3 || components != Some(self.primary_xy.len()) {
            return self.clone();
        }
        // Allocator addresses can recur on the next photo. A regular stride
        // through the interleaved field can also miss both cheeks and every
        // vertical component. The filter depends on the full XY plane and size.
        use pm_cache::SmallLru;
        use sha2::{Digest, Sha256};
        use std::sync::{Arc, Mutex, OnceLock};
        const MAX_FIELDS: usize = 16;
        type FilterCache = SmallLru<([u32; 2], [u8; 32]), Arc<Vec<f32>>>;
        static CACHE: OnceLock<Mutex<FilterCache>> = OnceLock::new();
        let mut digest = Sha256::new();
        for value in &self.primary_xy {
            digest.update(value.to_le_bytes());
        }
        let key = ([self.width, self.height], digest.finalize().into());
        let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(MAX_FIELDS)));
        let filtered = SmallLru::get_or_insert_with(cache, key, || {
            Arc::new(self.filter_primary_xy(w, h))
        });

        Self {
            width: self.width,
            height: self.height,
            flow_from_source: self.flow_from_source,
            source_from_flow_rot: self.source_from_flow_rot,
            primary_xy: filtered.as_ref().clone(),
            subtle_xy: self.subtle_xy.clone(),
        }
    }

    fn filter_primary_xy(&self, w: usize, h: usize) -> Vec<f32> {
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

        smooth_xy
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
    let valid = |pts: &[[f32; 2]; 5]| {
        const MIN_EYE_SPAN_PX: f32 = 4.0;
        (pts[1][0] - pts[0][0]).hypot(pts[1][1] - pts[0][1]) > MIN_EYE_SPAN_PX
            && pts.iter().flatten().all(|v| v.is_finite())
    };
    if valid(&face.kps) {
        return Some(face.kps);
    }
    if let Some(lm) = face
        .landmarks_194
        .as_deref()
        .filter(|p| p.len() >= lm194::BASE_142)
    {
        let pts = [
            lm[lm194::LEFT_PUPIL],
            lm[lm194::RIGHT_PUPIL],
            lm[lm194::NOSE_TIP],
            lm[lm194::MOUTH_LEFT_CORNER],
            lm[lm194::MOUTH_RIGHT_CORNER],
        ];
        if valid(&pts) {
            return Some(pts);
        }
    }
    let lm = &face.landmarks;
    if lm.len() != lm106::COUNT {
        return None;
    }
    let eye_center = |range: std::ops::Range<usize>| {
        let count = range.len() as f32;
        let mut center = [0.0; 2];
        for i in range {
            center[0] += lm[i][0] / count;
            center[1] += lm[i][1] / count;
        }
        center
    };
    let pts = [
        eye_center(lm106::LEFT_EYE),
        eye_center(lm106::RIGHT_EYE),
        lm[lm106::NOSE_TIP],
        lm[lm106::MOUTH_LEFT_CORNER],
        lm[lm106::MOUTH_RIGHT_CORNER],
    ];
    valid(&pts).then_some(pts)
}

const FLUENCY_TEMPLATE_SHA256: &str =
    "b35c16b1bc6a6555553f6c59e24796d38700f81054f235de8970c299bd4a7d49";

fn check_contract(session: &Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 1,
        "face_fluency_flow requires one input and one flow output"
    );
    for (port, name, expected) in [
        (&session.inputs()[0], INPUT, INPUT_SHAPE),
        (&session.outputs()[0], OUTPUT, OUTPUT_SHAPE),
    ] {
        ensure!(
            port.name() == name
                && matches!(port.dtype(),
                ValueType::Tensor { ty: TensorElementType::Float32, shape, .. }
                    if shape[..] == expected),
            "face_fluency_flow requires {name} FP32 {expected:?}, got {} {:?}",
            port.name(),
            port.dtype()
        );
    }
    Ok(())
}

/// Rasterize 45 annuli at the two temple arcs and the jaw. Centres are
/// truncated to integer pixels. Include the outside half-pixel of the stroke.
fn rasterize_contour_band(band: &mut [f32], pts194: &[[f32; 2]], m: &[f32; 6]) {
    const INNER_PX: f32 = 13.0;
    const OUTER_PX: f32 = 39.5;
    let search_px = OUTER_PX.ceil() as i32;
    let radii_sq = (INNER_PX * INNER_PX)..=(OUTER_PX * OUTER_PX);
    let indices = (lm194::FOREHEAD_LEFT + 1..lm194::FOREHEAD_ARCH.end)
        .chain(lm194::JAW.start..lm194::FOREHEAD_RIGHT);
    for idx in indices {
        let [px, py] = pts194[idx];
        let cx_f = m[0] * px + m[1] * py + m[2];
        let cy_f = m[3] * px + m[4] * py + m[5];
        if !cx_f.is_finite() || !cy_f.is_finite() {
            continue;
        }
        let cx = cx_f.clamp(-1e6, 1e6) as i32;
        let cy = cy_f.clamp(-1e6, 1e6) as i32;
        let y0 = (cy - search_px).max(0);
        let y1 = (cy + search_px).min(EDGE as i32 - 1);
        let x0 = (cx - search_px).max(0);
        let x1 = (cx + search_px).min(EDGE as i32 - 1);
        if y0 > y1 || x0 > x1 {
            continue;
        }
        for y in (y0 as usize)..=(y1 as usize) {
            let dy = (y as i32 - cy) as f32;
            let dy2 = dy * dy;
            let row = y * EDGE;
            for x in (x0 as usize)..=(x1 as usize) {
                let dx = (x as i32 - cx) as f32;
                let d2 = dx * dx + dy2;
                if radii_sq.contains(&d2) {
                    band[row + x] = 1.0;
                }
            }
        }
    }
}

/// Separable Gaussian blur (`sigma = 1.5` crop pixels, constant zero border).
fn gaussian_blur_mask_sigma15(mask: &mut [f32]) {
    use pm_render_contract::raster::{Border, SeparableKernel};

    const K: [f32; 11] = [
        0.001_028_38,
        0.007_598_76,
        0.036_000_77,
        0.109_360_69,
        0.213_005_44,
        0.266_011_92,
        0.213_005_44,
        0.109_360_69,
        0.036_000_77,
        0.007_598_76,
        0.001_028_38,
    ];
    SeparableKernel::new(&K, Border::Zero).apply(mask, EDGE);
    for value in mask {
        *value = value.clamp(0.0, 1.0);
    }
}

/// Soft foreground estimate in crop pixels when semantic analysis is unavailable.
fn fallback_foreground(x: usize, y: usize) -> f32 {
    const CENTER: [f32; 2] = [256., 280.];
    const RADII: [f32; 2] = [152., 192.];
    const SOLID_RADIUS: f32 = 0.85;
    const FEATHER: f32 = 0.15;
    let nx = (x as f32 - CENTER[0]) / RADII[0];
    let ny = (y as f32 - CENTER[1]) / RADII[1];
    let radius = (nx * nx + ny * ny).sqrt();
    (1.0 - ((radius - SOLID_RADIUS) / FEATHER).clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

/// The RGB planes replicate the border, while the foreground mask reads
/// zero outside the source. Normalize RGB after interpolation and mask before.
fn aligned_input(
    proxy: &image::RgbImage,
    fg: Option<&[u8]>,
    points: Option<&[[f32; 2]]>,
    affine: [f32; 6],
) -> Result<Vec<f32>> {
    const RGB_MID: f32 = 127.5;
    let (w, h) = (proxy.width() as i32, proxy.height() as i32);
    ensure!(
        w > 0 && h > 0,
        "face_fluency_flow requires a nonempty proxy"
    );
    let fg = fg.filter(|mask| mask.len() == w as usize * h as usize);
    let [a, b, tx, c, d, ty] = affine;
    let det = a * d - b * c;
    let mut input = vec![0.0; 4 * PLANE];
    let (rgb, mask) = input.split_at_mut(3 * PLANE);
    if let Some(points) = points {
        rasterize_contour_band(mask, points, &affine);
    }
    for y in 0..EDGE {
        for x in 0..EDGE {
            let idx = y * EDGE + x;
            let qx = x as f32 - tx;
            let qy = y as f32 - ty;
            let sx = (d * qx - b * qy) / det;
            let sy = (-c * qx + a * qy) / det;
            let (ix, iy) = (sx.floor() as i32, sy.floor() as i32);
            let (fx, fy) = (sx - ix as f32, sy - iy as f32);
            let (nx, ny) = (ix.saturating_add(1), iy.saturating_add(1));
            let taps = [(ix, iy), (nx, iy), (ix, ny), (nx, ny)];
            let sample = |[p, q, r, s]: [f32; 4]| bilinear_mix_f32(p, q, r, s, fx, fy);
            let colors = taps
                .map(|(u, v)| proxy.get_pixel(u.clamp(0, w - 1) as u32, v.clamp(0, h - 1) as u32));
            for ch in 0..3 {
                let value = sample(colors.map(|pixel| pixel[ch] as f32));
                rgb[ch * PLANE + idx] = (value - RGB_MID) * (1.0 / RGB_MID);
            }
            let alpha = match fg {
                Some(data) => sample(taps.map(|(u, v)| {
                    if u < 0 || v < 0 || u >= w || v >= h {
                        0.0
                    } else {
                        data[v as usize * w as usize + u as usize] as f32 * (1.0 / 255.0)
                    }
                })),
                None => fallback_foreground(x, y),
            };
            let weight = if points.is_some() {
                mask[idx] * alpha
            } else {
                alpha
            };
            mask[idx] = weight.clamp(0.0, 1.0);
        }
    }
    if points.is_some() {
        gaussian_blur_mask_sigma15(mask);
    }
    Ok(input)
}

/// Both registered releases use a single 512² FP32 contract and one pinned template.
pub struct FaceSmoothFlow {
    session: Session,
    template: [[f32; 2]; lm194::TOTAL],
}

impl FaceSmoothFlow {
    pub(crate) fn from_session_with_path(session: Session, model_path: &Path) -> Result<Self> {
        check_contract(&session)?;
        let path = model_path.with_file_name(TEMPLATE_FILENAME);
        let template = crate::model_paths::load_pinned_lm194(&path, FLUENCY_TEMPLATE_SHA256)
            .with_context(|| {
                format!(
                    "face_fluency_flow requires the verified template {}",
                    path.display()
                )
            })?;
        Ok(Self { session, template })
    }

    pub(crate) fn session(&self) -> &Session {
        &self.session
    }

    pub fn new(model_path: &str) -> Result<Self> {
        Self::from_session_with_path(
            crate::session::pm_session(model_path)?,
            Path::new(model_path),
        )
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        Self::from_session_with_path(
            crate::session::pm_session_cpu(model_path)?,
            Path::new(model_path),
        )
    }

    /// Predict backward displacements for one face in the proxy coordinate system.
    pub fn infer(
        &mut self,
        proxy: &image::RgbImage,
        face: &Face,
        fg_mask: Option<&[u8]>,
    ) -> Result<FaceFlowField> {
        let points = face
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() == lm194::TOTAL);
        let (flow_from_source, source_from_flow_rot) = if let Some(pts) = points {
            // A strongly foreshortened side needs the additional forehead landmarks.
            let span = |index: usize| {
                let [x, y] = pts[lm194::NOSE_BRIDGE_TOP];
                (pts[index][0] - x).hypot(pts[index][1] - y)
            };
            let left = span(lm194::LEFT_TEMPLE);
            let right = span(lm194::RIGHT_TEMPLE);
            const FRONTAL_RATIO_MIN: f32 = 0.33;
            const FRONTAL_RATIO_MAX: f32 = 3.0;
            let n = if FRONTAL_RATIO_MIN * right <= left && left <= FRONTAL_RATIO_MAX * right {
                lm194::BASE_142
            } else {
                lm194::TOTAL
            };
            fit_similarity_2d_slice(&pts[..n], &self.template[..n])
                .context("degenerate 142/194-point Umeyama similarity fit for face_fluency_flow")?
        } else {
            let kps =
                face_five_points(face).context("missing valid landmarks for face_fluency_flow")?;
            fit_similarity_2d(&kps, &FALLBACK_5PT)
                .context("degenerate 5-point similarity fit for face_fluency_flow")?
        };

        let input = aligned_input(proxy, fg_mask, points, flow_from_source)?;
        let value =
            Tensor::from_array((INPUT_SHAPE, input)).context("face_fluency_flow input tensor")?;
        let mut primary_xy = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![INPUT => value],
            |e| anyhow::anyhow!("face_fluency_flow infer failed: {e:?}"),
            |outputs| {
                let (shape, data) = outputs
                    .get(OUTPUT)
                    .context("face_fluency_flow missing flow")?
                    .try_extract_tensor::<f32>()
                    .context("face_fluency_flow output must be FP32")?;
                ensure!(
                    shape[..] == OUTPUT_SHAPE && data.len() == 2 * PLANE,
                    "face_fluency_flow expected {OUTPUT_SHAPE:?}, got {shape:?}"
                );
                let mut xy = Vec::with_capacity(data.len());
                let (dx, dy) = data.split_at(PLANE);
                for (&x, &y) in dx.iter().zip(dy) {
                    xy.extend_from_slice(&[x, y]);
                }
                Ok(xy)
            },
        )?;
        // Scale after leaving ORT's denormal mode, as in the original sampler.
        const HALF_CANVAS_PX: f32 = 0.5 * EDGE as f32;
        for component in &mut primary_xy {
            let pixels = *component * HALF_CANVAS_PX;
            *component = if pixels.is_finite() { pixels } else { 0.0 };
        }
        Ok(FaceFlowField {
            width: EDGE as u32,
            height: EDGE as u32,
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
