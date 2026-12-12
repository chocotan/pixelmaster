//! Unified dense displacement field composer (`DenseWarpField`).
//!
//! Composes all facial and body reshaping into one single backward pixel-space
//! displacement field (`src = dst + warp`) shared identically by:
//!   1. Halide L1 preview & export (sampled once with Catmull-Rom bicubic),
//!   2. Real-time WebGL2 drag preview (`compute_relative_warp_grid`), and
//!   3. L2 AI retouch mask alignment (inverse-warped semantic masks).
//!
//! The existing facial stack retains its own border fade, displacement cap and
//! Jacobian relaxation. BodyProgram is composed afterwards, without those
//! face-only policies changing body values.
//!   - Layer 1: Neural dense optical flow (`FaceFlowField`) for `face_slim` + left/right split.
//!   - Layer 2: Curvature-driven Facial Fluency (`face_fluency`) smoothing cheekbone/hollow/jaw bumps.
//!   - Layer 3: Continuous C² canonical face-space contour basis for fine contour sliders
//!     (`quangu`, `hegu`, `v_face`, `face_small`, `face_width`, `temple`, `chin_*`, `dianxiaba`,
//!     `shouxiaba`, `sym_liquify`) with 3/4 profile yaw attenuation to 0.0 and pixel-accurate
//!     `local_tone_bank` semantic protection (background/hair damping + organ locking).
//!   - Layer 4: Analytic local organ ops (`eye_*`, `nose_*`, `mouth_*`, `brow_*`, `hair*`) and
//!     hair/scalp controls.
//!   - Layer 5: Face-only image border fade and Jacobian anti-fold relaxation.

use crate::analyzer::PhotoAnalysis;
use crate::face_flow::FaceFlowField;
use crate::warp::uv_mesh::{resolve_194_points, FaceUvAtlas, UvMeshField};
use crate::warp::{
    face, FaceFrame, LiquifyParams, NATIVE_HEADER_ROWS, NATIVE_MAX_OPS,
    NATIVE_OP_ANISO_SCALE, NATIVE_OP_ROTATE, NATIVE_OP_SCALE, PROTECT_SEM_EYES,
    PROTECT_SEM_HEAD, PROTECT_SEM_TEETH,
};
use crate::Face;
use anyhow::{ensure, Result};
use super::body_shaping_program::{BodySupportReport, PreparedBodyProgram};
use std::sync::{Arc, Mutex, OnceLock};

const MAX_FIELD_EDGE: u32 = 768;
const CONTOUR_KNOTS: usize = 33;
const CRANIAL_RAYS: usize = 27;

fn trace_prepare(started: &mut Option<std::time::Instant>, phase: &str) {
    if let Some(start) = started {
        eprintln!("[pm-ai] warp_prepare_cpu phase={phase} ms={:.6}", start.elapsed().as_secs_f64() * 1000.0);
        *start = std::time::Instant::now();
    }
}

/// Person-major `local_tone_bank` channel indices (4 slots × 17 semantics = 68 bytes/px).
const BANK_STRIDE: usize = 68;
const SEM_WHOLE_PERSON: usize = 0;
const SEM_CLOTHES: usize = 1;
const SEM_FACE_SKIN: usize = 3;
const SEM_BODY_SKIN: usize = 4;
const SEM_HAIR: usize = 5;
const SEM_BROWS: usize = 6;
const SEM_EYES: usize = 7;
const SEM_LIPS: usize = 8;
const SEM_TEETH: usize = 9;
const SEM_BACKGROUND: usize = 11;
const SEM_NECK_SKIN: usize = 13;
const SEM_FACE_FEATURES: [usize; 8] = [6, 7, 8, 9, 10, 14, 15, 16];

/// Dense backward pixel-space displacement field (`src_x = dst_x + dx`, `src_y = dst_y + dy`).
#[derive(Debug, Clone)]
pub struct DenseWarpField {
    pub width: u32,
    pub height: u32,
    pub source_width: u32,
    pub source_height: u32,
    /// Interleaved `(dx, dy)` in full source pixels, length `width * height * 2`.
    pub xy: Vec<f32>,
}

impl DenseWarpField {
    pub fn identity(source_width: u32, source_height: u32) -> Self {
        Self {
            width: 1,
            height: 1,
            source_width: source_width.max(1),
            source_height: source_height.max(1),
            xy: vec![0.0, 0.0],
        }
    }

    pub fn is_identity(&self) -> bool {
        (self.width <= 1 && self.height <= 1) || self.xy.iter().all(|v| v.abs() < 1e-4)
    }

    /// Bilinearly sample backward displacement `(dx, dy)` at full source pixel `(sx, sy)`.
    #[inline]
    pub fn sample_at_source(&self, sx: f32, sy: f32) -> (f32, f32) {
        if self.width <= 1 && self.height <= 1 {
            return (0.0, 0.0);
        }
        let fx = (sx + 0.5) * self.width as f32 / self.source_width.max(1) as f32 - 0.5;
        let fy = (sy + 0.5) * self.height as f32 / self.source_height.max(1) as f32 - 0.5;
        let fx = fx.clamp(0.0, (self.width - 1) as f32);
        let fy = fy.clamp(0.0, (self.height - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.width as usize - 1);
        let y1 = (y0 + 1).min(self.height as usize - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let w = self.width as usize;
        let i00 = (y0 * w + x0) * 2;
        let i10 = (y0 * w + x1) * 2;
        let i01 = (y1 * w + x0) * 2;
        let i11 = (y1 * w + x1) * 2;
        let dx_top = self.xy[i00] + (self.xy[i10] - self.xy[i00]) * tx;
        let dx_bot = self.xy[i01] + (self.xy[i11] - self.xy[i01]) * tx;
        let dy_top = self.xy[i00 + 1] + (self.xy[i10 + 1] - self.xy[i00 + 1]) * tx;
        let dy_bot = self.xy[i01 + 1] + (self.xy[i11 + 1] - self.xy[i01 + 1]) * tx;
        let dx = dx_top + (dx_bot - dx_top) * ty;
        let dy = dy_top + (dy_bot - dy_top) * ty;
        (
            if dx.is_finite() { dx } else { 0.0 },
            if dy.is_finite() { dy } else { 0.0 },
        )
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn raised_cosine(x: f32, center: f32, half_width: f32) -> f32 {
    let d = ((x - center) / half_width.max(1e-4)).abs();
    if d >= 1.0 {
        0.0
    } else {
        0.5 * (1.0 + (std::f32::consts::PI * d).cos())
    }
}

/// Fast separable box blur in-place on a single-channel `f32` buffer.
fn box_blur_f32(buf: &mut [f32], w: usize, h: usize, radius: usize) {
    if radius == 0 || w < 2 || h < 2 {
        return;
    }
    let mut tmp = vec![0.0f32; w * h];
    let inv = 1.0 / (2 * radius + 1) as f32;
    let n_threads = if w * h >= 32_768 {
        std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8))
    } else {
        1
    };
    if n_threads > 1 {
        let rows_per = h.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                let buf_ref: &[f32] = buf;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    for ly in 0..chunk_rows {
                        let row = (y0 + ly) * w;
                        let out_row = ly * w;
                        let mut sum = buf_ref[row] * (radius + 1) as f32;
                        for i in 1..=radius {
                            sum += buf_ref[row + i.min(w - 1)];
                        }
                        for x in 0..w {
                            out_chunk[out_row + x] = sum * inv;
                            let add_x = (x + radius + 1).min(w - 1);
                            let sub_x = x.saturating_sub(radius);
                            sum += buf_ref[row + add_x] - buf_ref[row + sub_x];
                        }
                    }
                });
            }
        });
        let cols_per = w.div_ceil(n_threads).max(1);
        let tmp_ref: &[f32] = &tmp;
        // Partition vertically into column strips via a parallel strip buffer? No, each strip
        // computes into a small Vec or we compute independent column bands and write row-slices?
        // Actually even simpler & zero contention: compute transpose-free vertical pass per column band
        // into per-worker Vec then copy back rows, OR parallelize across column tiles without overlap?
        //Wait: column `x` writes ONLY `buf[y*w + x]` — instead of false sharing across threads, compute
        // into a small strip Vec of height `h * strip_w` and scatter per row, OR notice each row is contiguous:
        // even faster: each worker owns column band `x0..x1`, allocates `local = vec![0.0f32; strip_w]`?
        // Even better: transpose `tmp`? No: writing `buf` by row is trivial when `out_chunks` are rows,
        // just loop `y0..y1` in chunks of `rows_per` (with sliding window init at `y0`!) -> ZERO temporary strips!
        let rows_per = h.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in buf.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    let mut sums = vec![0.0f32; w];
                    let top_row = y0.saturating_sub(radius);
                    if y0 < radius {
                        let pad = radius - y0 + 1;
                        let r0 = &tmp_ref[..w];
                        for x in 0..w {
                            sums[x] = r0[x] * pad as f32;
                        }
                        for yy in 1..=(y0 + radius).min(h - 1) {
                            let rr = &tmp_ref[yy * w..(yy + 1) * w];
                            for x in 0..w {
                                sums[x] += rr[x];
                            }
                        }
                    } else {
                        for yy in top_row..=(y0 + radius).min(h - 1) {
                            let rr = &tmp_ref[yy * w..(yy + 1) * w];
                            for x in 0..w {
                                sums[x] += rr[x];
                            }
                        }
                        if y0 + radius >= h {
                            let over = y0 + radius - (h - 1);
                            let last = &tmp_ref[(h - 1) * w..h * w];
                            for x in 0..w {
                                sums[x] += last[x] * over as f32;
                            }
                        }
                    }
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let out_row = &mut out_chunk[ly * w..(ly + 1) * w];
                        let add_r = &tmp_ref[(y + radius + 1).min(h - 1) * w..];
                        let sub_r = &tmp_ref[y.saturating_sub(radius) * w..];
                        for x in 0..w {
                            out_row[x] = sums[x] * inv;
                            sums[x] += add_r[x] - sub_r[x];
                        }
                    }
                });
            }
        });
        let _ = cols_per;
        return;
    }
    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        let mut sum = buf[row] * (radius + 1) as f32;
        for i in 1..=radius {
            sum += buf[row + i.min(w - 1)];
        }
        for x in 0..w {
            tmp[row + x] = sum * inv;
            let add_x = (x + radius + 1).min(w - 1);
            let sub_x = x.saturating_sub(radius);
            sum += buf[row + add_x] - buf[row + sub_x];
        }
    }
    // Keep each column's f32 recurrence, but visit contiguous rows for cache locality.
    let mut sums: Vec<f32> = tmp[..w].iter().map(|v| v * (radius + 1) as f32).collect();
    for i in 1..=radius {
        let row = i.min(h - 1) * w;
        for x in 0..w {
            sums[x] += tmp[row + x];
        }
    }
    for y in 0..h {
        let row = y * w;
        let add_row = (y + radius + 1).min(h - 1) * w;
        let sub_row = y.saturating_sub(radius) * w;
        for x in 0..w {
            buf[row + x] = sums[x] * inv;
            sums[x] += tmp[add_row + x] - tmp[sub_row + x];
        }
    }
}

/// Fast morphological max dilation (box radius `radius`) on a single-channel `f32` buffer.
fn dilate_max_f32(buf: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w < 2 || h < 2 {
        return buf.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let n_threads = if w * h >= 32_768 {
        std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8))
    } else {
        1
    };
    if n_threads > 1 {
        let rows_per = h.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    for ly in 0..chunk_rows {
                        let src_row = &buf[(y0 + ly) * w..(y0 + ly + 1) * w];
                        let dst_row = &mut out_chunk[ly * w..(ly + 1) * w];
                        for x in 0..w {
                            let x0 = x.saturating_sub(radius);
                            let x1 = (x + radius).min(w - 1);
                            let mut m = 0.0f32;
                            for &v in &src_row[x0..=x1] {
                                m = m.max(v);
                            }
                            dst_row[x] = m;
                        }
                    }
                });
            }
        });
        let tmp_ref: &[f32] = &tmp;
        std::thread::scope(|scope| {
            for (chunk_idx, out_chunk) in out.chunks_mut(rows_per * w).enumerate() {
                let y0 = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = out_chunk.len() / w;
                    for ly in 0..chunk_rows {
                        let y = y0 + ly;
                        let cy0 = y.saturating_sub(radius);
                        let cy1 = (y + radius).min(h - 1);
                        let dst_row = &mut out_chunk[ly * w..(ly + 1) * w];
                        dst_row.copy_from_slice(&tmp_ref[cy0 * w..(cy0 + 1) * w]);
                        for yy in (cy0 + 1)..=cy1 {
                            let rr = &tmp_ref[yy * w..(yy + 1) * w];
                            for x in 0..w {
                                dst_row[x] = dst_row[x].max(rr[x]);
                            }
                        }
                    }
                });
            }
        });
        return out;
    }
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            let mut m = 0.0f32;
            for xx in x0..=x1 {
                m = m.max(buf[row + xx]);
            }
            tmp[row + x] = m;
        }
    }
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        for x in 0..w {
            let mut m = 0.0f32;
            for yy in y0..=y1 {
                m = m.max(tmp[yy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    out
}

/// Precomputed pixel-accurate semantic protection maps at dense warp field resolution.
pub(crate) struct SemanticWarpGuard {
    w: usize,
    h: usize,
    /// `1.0` on face/neck skin + narrow jaw silhouette feather; smoothly damped on clothes/hands/bg.
    contour_allow: Vec<f32>,
    /// `1.0` across the entire face (skin + eyes/brows/lips/teeth) for conformal `SmallFaceField`;
    /// gently feathers into near hairline/neck while locking background, clothes, and fingers/hands.
    small_face_allow: Vec<f32>,
    /// `1.0` on eyes/brows/lips/teeth (feathered); `0.0` elsewhere.
    organ_lock: Vec<f32>,
    /// `1.0` on whole person + narrow feather; decays to `0.15` on pure background for body reshaping.
    person_allow: Vec<f32>,
    /// Smooth hair probability map `[0, 1]` for semantic hairline & cranial crown ray detection.
    hair_map: Vec<f32>,
    /// Smooth `1.0` on face skin + inner features (zero on hair/bg); locks forehead during crown lift.
    face_core_lock: Vec<f32>,
    /// Smooth `1.0` on face + hair with strict background/clothes shield; locks bg during hairline shift.
    head_allow: Vec<f32>,
    /// Crisp `1.0` on exposed teeth (`SEM_TEETH`) for open-mouth smile & mouth-width protection.
    teeth_lock: Vec<f32>,
    /// Crisp `1.0` on eyes/eyelids (`SEM_EYES`) for nasal-radix & brow protection.
    eye_lock: Vec<f32>,
    /// Pure smooth face-skin probability `[0, 1]` (`SEM_FACE_SKIN`) for cheek contour visibility tracing.
    face_skin_map: Vec<f32>,
    /// Eroded, strict zero-leak occlusion guard (`SEM_BODY_SKIN` hands/fingers + `SEM_CLOTHES`).
    solid_occ: Vec<f32>,
    /// Smooth, eroded unobstructed confident cheek zone mask for modulating `face_smooth_flow` residual.
    cheek_zone_allow: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GuardCacheKey {
    bank_ptr: usize,
    bank_len: usize,
    fingerprint: u64,
    field_w: usize,
    field_h: usize,
    active_face: Option<usize>,
}

fn bank_fingerprint(analysis: &PhotoAnalysis, bank: &[u8]) -> u64 {
    let mut h: u64 = (analysis.source_width as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (analysis.source_height as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (bank.len() as u64)
        ^ ((analysis.context.faces.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    for f in &analysis.context.faces {
        for v in f.bbox {
            h = h.rotate_left(9) ^ (v.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        for pt in f.landmarks.iter().step_by(17) {
            h = h.rotate_left(7)
                ^ (pt[0].to_bits() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (pt[1].to_bits() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
    }
    for &sf in &analysis.slot_faces {
        h = h.rotate_left(5) ^ (sf as u64);
    }
    let pixels = bank.len() / BANK_STRIDE;
    if pixels > 0 {
        let step = (pixels / 256).max(1);
        for px in (0..pixels).step_by(step) {
            let base = px * BANK_STRIDE;
            // Sample active slot-0 semantic planes (face skin, hair, clothes, eyes, bg)
            let w = (bank[base + SEM_FACE_SKIN] as u64)
                | ((bank[base + SEM_HAIR] as u64) << 8)
                | ((bank[base + SEM_CLOTHES] as u64) << 16)
                | ((bank[base + SEM_EYES] as u64) << 24)
                | ((bank[base + SEM_BACKGROUND] as u64) << 32)
                | ((bank[base + SEM_BODY_SKIN] as u64) << 40)
                | ((bank[base + SEM_WHOLE_PERSON] as u64) << 48);
            h = h.rotate_left(11) ^ w.wrapping_mul(0x94D0_49BB_1331_11EB);
        }
    }
    h
}

impl SemanticWarpGuard {
    fn from_analysis_cached(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
    ) -> Option<Arc<Self>> {
        let bank = analysis.local_tone_bank.as_deref()?;
        if analysis.proxy_width == 0
            || analysis.proxy_height == 0
            || bank.len() != (analysis.proxy_width as usize) * (analysis.proxy_height as usize) * BANK_STRIDE
        {
            return None;
        }
        let key = GuardCacheKey {
            bank_ptr: bank.as_ptr() as usize,
            bank_len: bank.len(),
            fingerprint: bank_fingerprint(analysis, bank),
            field_w,
            field_h,
            active_face,
        };
        static CACHE: OnceLock<Mutex<Vec<(GuardCacheKey, Option<Arc<SemanticWarpGuard>>)>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(6)));
        if let Ok(mut guard) = cache.lock() {
            if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
                let entry = guard.remove(pos);
                let res = entry.1.clone();
                guard.push(entry);
                return res;
            }
        }
        let built = Self::from_analysis(analysis, field_w, field_h, active_face).map(Arc::new);
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 6 {
                guard.remove(0);
            }
            guard.push((key, built.clone()));
        }
        built
    }

    fn from_analysis(
        analysis: &PhotoAnalysis,
        field_w: usize,
        field_h: usize,
        active_face: Option<usize>,
    ) -> Option<Self> {
        let bank = analysis.local_tone_bank.as_deref()?;
        let pw = analysis.proxy_width as usize;
        let ph = analysis.proxy_height as usize;
        if pw == 0 || ph == 0 || bank.len() != pw * ph * BANK_STRIDE {
            return None;
        }
        // Determine which person slot(s) to read from the 4-slot semantic bank.
        let mut slots = Vec::with_capacity(4);
        for (slot, &face_idx) in analysis.slot_faces.iter().enumerate() {
            if face_idx >= 0 {
                if active_face.is_none() || active_face == Some(face_idx as usize) {
                    slots.push(slot);
                }
            }
        }
        if slots.is_empty() {
            slots.push(0);
        }

        // Pre-aggregate per-proxy-pixel semantic floats once, then bilinearly upsample to
        // `(field_w, field_h)` so segmentation edges never introduce stair-step jaggies ("毛刺").
        let pn = pw * ph;
        let mut p_face = vec![0.0f32; pn];
        let mut p_neck = vec![0.0f32; pn];
        let mut p_body = vec![0.0f32; pn];
        let mut p_hair = vec![0.0f32; pn];
        let mut p_clothes = vec![0.0f32; pn];
        let mut p_organs = vec![0.0f32; pn];
        let mut p_eyes = vec![0.0f32; pn];
        let mut p_teeth = vec![0.0f32; pn];
        let mut p_feat = vec![0.0f32; pn];
        let mut p_person = vec![0.0f32; pn];
        let mut p_bg = vec![0.0f32; pn];
        let inv255 = 1.0 / 255.0;

        for idx in 0..pn {
            let base = idx * BANK_STRIDE;
            let mut face_skin = 0u8;
            let mut neck_skin = 0u8;
            let mut body_skin = 0u8;
            let mut hair = 0u8;
            let mut clothes = 0u8;
            let mut organs = 0u8;
            let mut eyes_only = 0u8;
            let mut teeth_only = 0u8;
            let mut face_feat = 0u8;
            let mut person = 0u8;
            let mut bg_min = 255u8;
            for &slot in &slots {
                let s = base + slot * 17;
                face_skin = face_skin.max(bank[s + SEM_FACE_SKIN]);
                neck_skin = neck_skin.max(bank[s + SEM_NECK_SKIN]);
                body_skin = body_skin.max(bank[s + SEM_BODY_SKIN]);
                hair = hair.max(bank[s + SEM_HAIR]);
                clothes = clothes.max(bank[s + SEM_CLOTHES]);
                eyes_only = eyes_only
                    .max(bank[s + SEM_EYES])
                    .max(bank[s + 15])
                    .max(bank[s + 16]);
                teeth_only = teeth_only
                    .max(bank[s + SEM_TEETH])
                    .max(bank[s + 14]);
                organs = organs
                    .max(bank[s + SEM_BROWS])
                    .max(bank[s + SEM_EYES])
                    .max(bank[s + SEM_LIPS])
                    .max(bank[s + SEM_TEETH]);
                for &ch in &SEM_FACE_FEATURES {
                    face_feat = face_feat.max(bank[s + ch]);
                }
                person = person.max(bank[s + SEM_WHOLE_PERSON]);
                bg_min = bg_min.min(bank[s + SEM_BACKGROUND]);
            }
            p_face[idx] = face_skin as f32 * inv255;
            p_neck[idx] = neck_skin as f32 * inv255;
            p_body[idx] = body_skin as f32 * inv255;
            p_hair[idx] = hair as f32 * inv255;
            p_clothes[idx] = clothes as f32 * inv255;
            p_organs[idx] = organs as f32 * inv255;
            p_eyes[idx] = eyes_only as f32 * inv255;
            p_teeth[idx] = teeth_only as f32 * inv255;
            p_feat[idx] = face_feat as f32 * inv255;
            p_person[idx] = person as f32 * inv255;
            p_bg[idx] = bg_min as f32 * inv255;
        }

        let n = field_w * field_h;
        let mut skin_map = vec![0.0f32; n];
        let mut face_core_map = vec![0.0f32; n];
        let mut hair_map = vec![0.0f32; n];
        let mut solid_guard_map = vec![0.0f32; n];
        let mut bg_map = vec![0.0f32; n];
        let mut organ_lock = vec![0.0f32; n];
        let mut eye_lock = vec![0.0f32; n];
        let mut teeth_lock = vec![0.0f32; n];
        let mut person_allow = vec![0.0f32; n];

        let sx_scale = pw as f32 / field_w as f32;
        let sy_scale = ph as f32 / field_h as f32;
        let mut face_skin_map = vec![0.0f32; n];
        let mut bg_smooth = vec![0.0f32; n];
        for fy in 0..field_h {
            let py_f = ((fy as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (ph - 1) as f32);
            let y0 = py_f.floor() as usize;
            let y1 = (y0 + 1).min(ph - 1);
            let ty = py_f - y0 as f32;
            let row0 = y0 * pw;
            let row1 = y1 * pw;
            for fx in 0..field_w {
                let px_f = ((fx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (pw - 1) as f32);
                let x0 = px_f.floor() as usize;
                let x1 = (x0 + 1).min(pw - 1);
                let tx = px_f - x0 as f32;
                let bilerp = |buf: &[f32]| -> f32 {
                    let top = buf[row0 + x0] + (buf[row0 + x1] - buf[row0 + x0]) * tx;
                    let bot = buf[row1 + x0] + (buf[row1 + x1] - buf[row1 + x0]) * tx;
                    top + (bot - top) * ty
                };
                let face_f = bilerp(&p_face);
                let neck_f = bilerp(&p_neck);
                let body_f = bilerp(&p_body);
                let hair_f = bilerp(&p_hair);
                let clothes_f = bilerp(&p_clothes);
                let feat_f = bilerp(&p_feat);
                let bg_f = bilerp(&p_bg);
                let idx = fy * field_w + fx;

                skin_map[idx] = face_f.max(neck_f * 0.72).clamp(0.0, 1.0);
                face_skin_map[idx] = face_f;
                face_core_map[idx] = face_f.max(feat_f);
                hair_map[idx] = hair_f;
                solid_guard_map[idx] = clothes_f.max(body_f * 0.95);
                bg_map[idx] = bg_f.max(clothes_f * 0.90).max(body_f * 0.85);
                bg_smooth[idx] = bg_f;
                organ_lock[idx] = bilerp(&p_organs);
                eye_lock[idx] = bilerp(&p_eyes);
                teeth_lock[idx] = bilerp(&p_teeth);
                person_allow[idx] = bilerp(&p_person).max(face_f).max(neck_f);
            }
        }

        // Only activate semantic guard if the bank actually contains non-empty portrait coverage.
        if skin_map.iter().all(|&v| v < 0.05) && person_allow.iter().all(|&v| v < 0.05) {
            return None;
        }

        // Smooth skin/face halo (~2.2% of field edge) and let cheek-adjacent hair + wisps glide
        // continuously with the jawline while locking fingers/hands (`body_skin`), collars (`clothes`),
        // and pure distant background cleanly.
        let max_dim = field_w.max(field_h) as f32;
        let skin_r = ((max_dim * 0.022).round() as usize).clamp(3, 16);
        let mut skin_env = skin_map.clone();
        box_blur_f32(&mut skin_env, field_w, field_h, skin_r);
        box_blur_f32(&mut skin_env, field_w, field_h, skin_r);

        let solid_r = ((max_dim * 0.010).round() as usize).clamp(2, 9);
        let mut solid_blur = solid_guard_map.clone();
        box_blur_f32(&mut solid_blur, field_w, field_h, solid_r);
        box_blur_f32(&mut solid_blur, field_w, field_h, solid_r);

        let bg_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        box_blur_f32(&mut bg_smooth, field_w, field_h, bg_r);

        let mut contour_allow = vec![0.0f32; n];
        for i in 0..n {
            let near_skin = (skin_env[i] * 2.4).clamp(0.0, 1.0);
            let near_hair = hair_map[i]
                * (1.0 - solid_blur[i]).clamp(0.0, 1.0)
                * (skin_env[i] * 2.1).clamp(0.0, 1.0);
            let carry = near_skin.max(near_hair * 0.88);
            let bg_damp = 1.0 - 0.92 * smoothstep(0.35, 0.85, bg_smooth[i]) * (1.0 - near_skin);
            let base_allow = (carry * 0.88 + 0.12 * bg_damp).clamp(0.0, 1.0);
            let shield = 1.0 - 0.90 * smoothstep(0.16, 0.75, solid_blur[i]) * (1.0 - face_core_map[i]);
            contour_allow[i] = (base_allow * shield).clamp(0.0, 1.0);
        }
        let ca_smooth_r = ((max_dim * 0.008).round() as usize).clamp(1, 6);
        box_blur_f32(&mut contour_allow, field_w, field_h, ca_smooth_r);
        box_blur_f32(&mut contour_allow, field_w, field_h, ca_smooth_r);

        // Dedicated smooth allow mask for conformal `SmallFaceField` and `UvMeshField::WholeFace`:
        // monotonic rolloff across cheek-adjacent hair and backlit wisps (zero gap canyons),
        // while strictly locking hands/fingers (`BodySkin`), collars (`Clothes`), and distant bg.
        let sf_r = ((max_dim * 0.024).round() as usize).clamp(3, 18);
        let mut face_env = face_core_map.clone();
        box_blur_f32(&mut face_env, field_w, field_h, sf_r);
        box_blur_f32(&mut face_env, field_w, field_h, sf_r);

        let mut small_face_allow = vec![0.0f32; n];
        for i in 0..n {
            let core = face_core_map[i];
            let near_face = (face_env[i] * 2.2).clamp(0.0, 1.0);
            let near_hair = hair_map[i]
                * (1.0 - solid_blur[i]).clamp(0.0, 1.0)
                * (face_env[i] * 2.2).clamp(0.0, 1.0);
            let allow_region = core.max(near_face).max(near_hair * 0.92);
            let bg_damp = 1.0 - 0.90 * smoothstep(0.35, 0.85, bg_smooth[i]) * (1.0 - near_face);
            let shield = 1.0 - 0.92 * smoothstep(0.14, 0.72, solid_blur[i]) * (1.0 - core);
            small_face_allow[i] = (allow_region * bg_damp * shield).clamp(0.0, 1.0);
        }
        let sf_smooth_r = ((max_dim * 0.008).round() as usize).clamp(2, 6);
        box_blur_f32(&mut small_face_allow, field_w, field_h, sf_smooth_r);
        box_blur_f32(&mut small_face_allow, field_w, field_h, sf_smooth_r);
        // Keep pure face interior locked at 1.0 so inner organs remain strictly conformal.
        for i in 0..n {
            if face_core_map[i] > 0.85 {
                small_face_allow[i] = small_face_allow[i].max(face_core_map[i]);
            }
        }

        // Soft feather on organ lock so eyes/brows/lips/teeth stay 100% locked with zero hard crease.
        let org_r = ((max_dim * 0.008).round() as usize).clamp(2, 7);
        let mut org_blur = organ_lock.clone();
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        for i in 0..n {
            organ_lock[i] = organ_lock[i].max(org_blur[i] * 1.35).clamp(0.0, 1.0);
        }

        // Person envelope for body reshaping
        let pers_r = ((max_dim * 0.016).round() as usize).clamp(3, 12);
        let mut pers_blur = person_allow.clone();
        box_blur_f32(&mut pers_blur, field_w, field_h, pers_r);
        for i in 0..n {
            let p = person_allow[i].max(pers_blur[i] * 1.8).clamp(0.0, 1.0);
            person_allow[i] = 0.15 + 0.85 * p;
        }

        // Smooth hair probability, forehead/face-core lock, and head-only (face + hair) allow map
        // for semantically guarded hairline arch & cranial crown dome sculpting.
        let mut hair_smooth = hair_map.clone();
        let hair_r = ((max_dim * 0.005).round() as usize).clamp(1, 4);
        box_blur_f32(&mut hair_smooth, field_w, field_h, hair_r);

        let fcore_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        let mut face_core_lock = face_core_map.clone();
        box_blur_f32(&mut face_core_lock, field_w, field_h, fcore_r);
        for i in 0..n {
            face_core_lock[i] = face_core_map[i].max(face_core_lock[i] * 1.15).clamp(0.0, 1.0);
        }

        let mut head_allow = vec![0.0f32; n];
        for i in 0..n {
            let head_raw = face_core_map[i].max(hair_map[i]);
            let bg_shield = 1.0 - smoothstep(0.15, 0.70, bg_map[i].max(solid_blur[i]));
            head_allow[i] = (head_raw * (0.20 + 0.80 * bg_shield)).clamp(0.0, 1.0);
        }
        let ha_r = ((max_dim * 0.009).round() as usize).clamp(2, 7);
        box_blur_f32(&mut head_allow, field_w, field_h, ha_r);
        box_blur_f32(&mut head_allow, field_w, field_h, ha_r);
        for i in 0..n {
            let pure_bg = smoothstep(0.45, 0.90, bg_map[i]) * (1.0 - hair_smooth[i]) * (1.0 - face_core_map[i]);
            head_allow[i] *= (1.0 - pure_bg).clamp(0.0, 1.0);
        }

        let teeth_r = ((max_dim * 0.008).round() as usize).clamp(2, 6);
        let mut teeth_blur = teeth_lock.clone();
        box_blur_f32(&mut teeth_blur, field_w, field_h, teeth_r);
        box_blur_f32(&mut teeth_blur, field_w, field_h, teeth_r);
        for i in 0..n {
            teeth_lock[i] = teeth_lock[i].max(teeth_blur[i] * 1.85).clamp(0.0, 1.0);
        }

        let eye_r = ((max_dim * 0.007).round() as usize).clamp(2, 5);
        let mut eye_blur = eye_lock.clone();
        box_blur_f32(&mut eye_blur, field_w, field_h, eye_r);
        for i in 0..n {
            eye_lock[i] = eye_lock[i].max(eye_blur[i] * 1.55).clamp(0.0, 1.0);
        }

        // Strict dilated occlusion map for hands/fingers/clothes (`solid_occ`) and smooth
        // unobstructed cheek-zone confidence mask (`cheek_zone_allow`) for neural detail residual.
        let solid_dil_r = ((max_dim * 0.008).round() as usize).clamp(1, 6);
        let solid_dil = dilate_max_f32(&solid_guard_map, field_w, field_h, solid_dil_r);
        let mut solid_occ = solid_dil;
        let solid_occ_blur_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        box_blur_f32(&mut solid_occ, field_w, field_h, solid_occ_blur_r);
        for i in 0..n {
            solid_occ[i] = smoothstep(0.08, 0.52, solid_occ[i].max(solid_guard_map[i]));
        }

        let face_skin_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
        box_blur_f32(&mut face_skin_map, field_w, field_h, face_skin_r);

        // Keep solid occluders (fingers/hands/clothes) strongly dilated while preserving the
        // outer cheek contour envelope so `face_smooth_flow` works on hair-framed portraits too.
        let occ_margin_r = ((max_dim * 0.008).round() as usize).clamp(1, 6);
        let mut solid_dil = dilate_max_f32(&solid_guard_map, field_w, field_h, occ_margin_r);
        let occ_blur_r = ((max_dim * 0.010).round() as usize).clamp(2, 8);
        box_blur_f32(&mut solid_dil, field_w, field_h, occ_blur_r);
        box_blur_f32(&mut solid_dil, field_w, field_h, occ_blur_r);
        box_blur_f32(&mut solid_dil, field_w, field_h, occ_blur_r);

        let mut cheek_zone_allow = vec![0.0f32; n];
        for i in 0..n {
            if solid_guard_map[i] > 0.20 {
                continue;
            }
            let solid_keep = 1.0 - smoothstep(0.02, 0.55, solid_dil[i]);
            let hair_keep = 1.0 - smoothstep(0.25, 0.72, hair_smooth[i]);
            let organ_keep = 1.0 - smoothstep(0.18, 0.68, organ_lock[i]);
            let bg_keep = 1.0 - smoothstep(0.42, 0.88, bg_smooth[i]);
            cheek_zone_allow[i] =
                (contour_allow[i] * bg_keep * solid_keep * hair_keep * organ_keep * (1.0 - solid_occ[i]))
                    .clamp(0.0, 1.0);
        }
        let cz_blur_r = ((max_dim * 0.012).round() as usize).clamp(2, 9);
        box_blur_f32(&mut cheek_zone_allow, field_w, field_h, cz_blur_r);
        box_blur_f32(&mut cheek_zone_allow, field_w, field_h, cz_blur_r);
        // Re-clamp hard solid occlusion core (fingers/clothes) strictly to 0.0.
        for i in 0..n {
            if solid_guard_map[i] > 0.35 {
                cheek_zone_allow[i] = 0.0;
            }
        }

        Some(Self {
            w: field_w,
            h: field_h,
            contour_allow,
            small_face_allow,
            organ_lock,
            person_allow,
            hair_map: hair_smooth,
            face_core_lock,
            head_allow,
            teeth_lock,
            eye_lock,
            face_skin_map,
            solid_occ,
            cheek_zone_allow,
        })
    }

    #[inline]
    fn sample_chan(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
        let cx = fx.clamp(0.0, (w - 1) as f32);
        let cy = fy.clamp(0.0, (h - 1) as f32);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = cx - x0 as f32;
        let ty = cy - y0 as f32;
        let top = buf[y0 * w + x0] + (buf[y0 * w + x1] - buf[y0 * w + x0]) * tx;
        let bot = buf[y1 * w + x0] + (buf[y1 * w + x1] - buf[y1 * w + x0]) * tx;
        top + (bot - top) * ty
    }

    #[inline]
    pub(crate) fn contour_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.contour_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(crate) fn small_face_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.small_face_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(crate) fn organ_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.organ_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(crate) fn teeth_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.teeth_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(crate) fn eye_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.eye_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    fn person_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.person_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    fn hair_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.hair_map, self.w, self.h, fx, fy)
    }

    #[inline]
    fn face_core_lock_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.face_core_lock, self.w, self.h, fx, fy)
    }

    #[inline]
    fn head_allow_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.head_allow, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(crate) fn face_skin_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.face_skin_map, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(crate) fn solid_occ_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.solid_occ, self.w, self.h, fx, fy)
    }

    #[inline]
    pub(crate) fn cheek_zone_at(&self, fx: f32, fy: f32) -> f32 {
        Self::sample_chan(&self.cheek_zone_allow, self.w, self.h, fx, fy)
    }
}

#[inline]
fn line_intersection_2d(p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], p4: [f32; 2]) -> [f32; 2] {
    let a1 = (p1[1] - p2[1]) as f64;
    let b1 = (p2[0] - p1[0]) as f64;
    let c1 = p1[0] as f64 * p2[1] as f64 - p2[0] as f64 * p1[1] as f64;
    let a2 = (p3[1] - p4[1]) as f64;
    let b2 = (p4[0] - p3[0]) as f64;
    let c2 = p3[0] as f64 * p4[1] as f64 - p4[0] as f64 * p3[1] as f64;
    let d = a1 * b2 - a2 * b1;
    if d.abs() < 1e-8 {
        return [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    }
    [((b1 * c2 - b2 * c1) / d) as f32, ((a2 * c1 - a1 * c2) / d) as f32]
}

fn select_head_pose_class(pts194: &[[f32; 2]; 194]) -> usize {
    let inter = line_intersection_2d(pts194[21], pts194[39], pts194[54], pts194[55]);
    let dl = (inter[0] - pts194[109][0]).hypot(inter[1] - pts194[109][1]);
    let dr = (inter[0] - pts194[141][0]).hypot(inter[1] - pts194[141][1]);
    if dl >= 3.06 * dr {
        return 2;
    }
    if dr >= 3.06 * dl {
        return 1;
    }
    let p57 = pts194[57];
    let (mut lmin, mut lmax) = (f32::INFINITY, 0.0f32);
    for i in 113..=117 {
        let d = (pts194[i][0] - p57[0]).hypot(pts194[i][1] - p57[1]);
        lmin = lmin.min(d);
        lmax = lmax.max(d);
    }
    if lmin <= 1e-4 || lmax * 0.40 >= lmin {
        return 1;
    }
    let (mut rmin, mut rmax) = (f32::INFINITY, 0.0f32);
    for i in 133..=137 {
        let d = (pts194[i][0] - p57[0]).hypot(pts194[i][1] - p57[1]);
        rmin = rmin.min(d);
        rmax = rmax.max(d);
    }
    if rmin <= 1e-4 || rmax * 0.40 >= rmin {
        return 2;
    }
    0
}

#[inline]
fn orient2d_f64(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn in_ccw_circumcircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> bool {
    let ax = a[0] - p[0];
    let ay = a[1] - p[1];
    let bx = b[0] - p[0];
    let by = b[1] - p[1];
    let cx = c[0] - p[0];
    let cy = c[1] - p[1];
    let det = (ax * ax + ay * ay) * (bx * cy - by * cx)
        - (bx * bx + by * by) * (ax * cy - ay * cx)
        + (cx * cx + cy * cy) * (ax * by - ay * bx);
    det > 1e-9
}

/// Deterministic Bowyer-Watson 2D Delaunay triangulation for small landmark meshes (<= 256 pts).
fn delaunay_2d(pts: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut coords = Vec::with_capacity(n + 3);
    for &p in pts {
        let x = p[0] as f64;
        let y = p[1] as f64;
        if !x.is_finite() || !y.is_finite() {
            return Vec::new();
        }
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        coords.push([x, y]);
    }
    let dx = (max_x - min_x).max(1.0);
    let dy = (max_y - min_y).max(1.0);
    let dmax = dx.max(dy);
    let mid_x = 0.5 * (min_x + max_x);
    let mid_y = 0.5 * (min_y + max_y);
    // Super-triangle vertices at indices n, n+1, n+2 in strict CCW order
    coords.push([mid_x - 20.0 * dmax, mid_y - 4.0 * dmax]);
    coords.push([mid_x + 20.0 * dmax, mid_y - 4.0 * dmax]);
    coords.push([mid_x, mid_y + 20.0 * dmax]);
    let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];

    for p_idx in 0..n {
        let p = coords[p_idx];
        let mut bad_edges: Vec<[usize; 2]> = Vec::new();
        let mut kept: Vec<[usize; 3]> = Vec::with_capacity(tris.len());
        for t in tris.drain(..) {
            if in_ccw_circumcircle(coords[t[0]], coords[t[1]], coords[t[2]], p) {
                bad_edges.push([t[0], t[1]]);
                bad_edges.push([t[1], t[2]]);
                bad_edges.push([t[2], t[0]]);
            } else {
                kept.push(t);
            }
        }
        tris = kept;
        for i in 0..bad_edges.len() {
            let e = bad_edges[i];
            let mut shared = false;
            for (j, other) in bad_edges.iter().enumerate() {
                if i != j
                    && ((e[0] == other[0] && e[1] == other[1])
                        || (e[0] == other[1] && e[1] == other[0]))
                {
                    shared = true;
                    break;
                }
            }
            if !shared {
                let o = orient2d_f64(coords[e[0]], coords[e[1]], p);
                if o > 1e-10 {
                    tris.push([e[0], e[1], p_idx]);
                } else if o < -1e-10 {
                    tris.push([e[1], e[0], p_idx]);
                }
            }
        }
    }

    tris.retain(|t| t[0] < n && t[1] < n && t[2] < n);
    tris
}

/// Unified 125-vertex Delaunay mesh field for `face_small`, split `face_width` (forehead/cheeks/jaw),
/// and true 3D perspective `FaceWarp3D` (`face3d_pitch`, `face3d_yaw`, `face3d_roll`).
/// Inner 101 anatomical vertices use real 194-point landmarks (including 7 forehead points) +
/// true 3D Euler pose when available; 24 outer contour anchors remain strictly pinned (`0` bg warp).
struct SmallFaceField {
    fw: usize,
    fh: usize,
    /// Conservative source-pixel bounding box `[x0, y0, x1, y1]`.
    bounds: [f32; 4],
    /// Backward displacement `(dx, dy)` in full source pixels, length `fw * fh * 2`.
    xy: Vec<f32>,
}

impl SmallFaceField {
    fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        sw: f32,
        sh: f32,
        fw: usize,
        fh_grid: usize,
    ) -> Option<Self> {
        let small_t = (p.face_small / 100.0).clamp(-1.0, 1.0);
        let fw_l_t = ((p.face_width + p.face_width_left) / 100.0).clamp(-1.0, 1.25);
        let fw_r_t = ((p.face_width + p.face_width_right) / 100.0).clamp(-1.0, 1.25);
        let f3_pitch = (p.face3d_pitch / 100.0).clamp(-1.0, 1.0);
        let f3_yaw = (p.face3d_yaw / 100.0).clamp(-1.0, 1.0);
        let f3_roll = (p.face3d_roll / 100.0).clamp(-1.0, 1.0);
        let f3_active = f3_pitch.abs() > 1e-4 || f3_yaw.abs() > 1e-4 || f3_roll.abs() > 1e-4;
        if small_t.abs() <= 1e-4
            && fw_l_t.abs() <= 1e-4
            && fw_r_t.abs() <= 1e-4
            && !f3_active
        {
            return None;
        }
        let pts = resolve_194_points(face, Some(frame))?;
        let ex = frame.ex;
        let ey = frame.ey;
        let bw = frame.bw.max(8.0);
        let fh_face = frame.fh.max(8.0);
        let sw_safe = sw.max(1.0);
        let sh_safe = sh.max(1.0);

        // 1. Assemble 125 vertices (`HeadNarrow` topology): 0..101 inner face + 7 real forehead + 24 outer anchors.
        let mut src = [[0.0f32; 2]; 125];
        src[0..18].copy_from_slice(&pts[0..18]);   // eyebrows (18)
        src[18..27].copy_from_slice(&pts[18..27]); // L eye + pupil (9)
        src[27..36].copy_from_slice(&pts[36..45]); // R eye + pupil (9)
        src[36..55].copy_from_slice(&pts[54..73]); // nose (19)
        src[55..77].copy_from_slice(&pts[73..95]); // mouth (22)
        for k in 0..17 {
            src[77 + k] = pts[109 + k * 2];        // 17 jaw contour pts (109..141 step 2)
        }
        let fore_idx = [144usize, 147, 150, 153, 156, 159, 162];
        for (k, &fi) in fore_idx.iter().enumerate() {
            src[94 + k] = pts[fi];                 // 7 real forehead dome pts
        }

        // True 3D Euler pose (`pose_euler`) when available; fallback to bilateral cheek yaw ratio.
        let (pitch_deg, yaw_deg) = if let Some([p_e, y_e, _]) = face.pose_euler {
            if p_e.is_finite() && y_e.is_finite() {
                (p_e, y_e)
            } else {
                (0.0, 0.0)
            }
        } else {
            let dl = (pts[54][0] - pts[109][0]).hypot(pts[54][1] - pts[109][1]);
            let dr = (pts[54][0] - pts[141][0]).hypot(pts[54][1] - pts[141][1]);
            (0.0, ((dl - dr) / (dl + dr).max(1.0)).clamp(-0.9, 0.9) * 65.0)
        };
        let w_x = (yaw_deg.clamp(-70.0, 70.0) + 80.0) / 160.0;
        let w_y = (pitch_deg.clamp(-70.0, 70.0) + 80.0) / 160.0;
        let c_pt = [
            pts[109][0] * (1.0 - w_x) + pts[141][0] * w_x,
            src[97][1] * (1.0 - w_y) + pts[125][1] * w_y,
        ];

        let pose_cls = select_head_pose_class(&pts);
        let contour_factor = &FaceUvAtlas::global().head_contour_factors()[pose_cls];
        let mut min_y_18_n = 1.0f32;
        for k in 0..24 {
            let dx = src[77 + k][0] - c_pt[0];
            let dy = src[77 + k][1] - c_pt[1];
            min_y_18_n = min_y_18_n.min((c_pt[1] + 1.8 * dy) / sh_safe);
            src[101 + k] = [
                c_pt[0] + contour_factor[k] * dx,
                c_pt[1] + contour_factor[k] * dy,
            ];
        }

        // 2. Border-aware shrink anchor S near nasal radix `pts[54]` matching `HeadNarrow`.
        let face_size = ((face.bbox[2] - face.bbox[0]) / sw_safe)
            .max((face.bbox[3] - face.bbox[1]) / sh_safe)
            .clamp(0.0, 1.0);
        let border_scale = ((face_size - 0.10).max(0.0) * 8.0).min(3.0);
        let mut min_x_n = 1.0f32;
        let mut max_x_n = 0.0f32;
        let mut max_y_n = 0.0f32;
        for &pt in &src[0..101] {
            min_x_n = min_x_n.min(pt[0] / sw_safe);
            max_x_n = max_x_n.max(pt[0] / sw_safe);
            max_y_n = max_y_n.max(pt[1] / sh_safe);
        }
        let base_s = pts[54];
        let mut sx_n = base_s[0] / sw_safe;
        let mut sy_n = base_s[1] / sh_safe;
        if min_x_n < 0.20 {
            sx_n = (sx_n + (min_x_n - 0.20).max(-0.20) * 0.50 * border_scale).max(0.0001);
        }
        if max_x_n > 0.80 {
            sx_n = (sx_n + (max_x_n - 0.80).min(0.20) * 0.50 * border_scale).min(0.9999);
        }
        if min_y_18_n < 0.0 {
            sy_n = (sy_n + min_y_18_n.max(-0.20) * 0.25 * border_scale).max(0.0001);
        }
        if max_y_n > 0.80 {
            sy_n = (sy_n + (max_y_n - 0.80).min(0.20) * 0.50 * border_scale).min(0.9999);
        }
        let s_pt = [
            (sx_n * sw_safe).clamp(base_s[0] - 0.14 * bw, base_s[0] + 0.14 * bw),
            (sy_n * sh_safe).clamp(base_s[1] - 0.14 * fh_face, base_s[1] + 0.14 * fh_face),
        ];

        // 3. Deform inner vertices 0..101 (`face_small`, split `face_width`, and `FaceWarp3D`).
        let mut dst = src;
        let small_strength = small_t * 0.064 * (0.50 * (s_pt[1] / sh_safe) + 0.80).clamp(0.0, 1.0);
        let half_bw = (0.5 * bw).max(1.0);
        let max_l = (77..=85)
            .map(|k| -((src[k][0] - s_pt[0]) * ex[0] + (src[k][1] - s_pt[1]) * ex[1]))
            .fold(0.20 * bw, f32::max);
        let max_r = (85..=93)
            .map(|k| (src[k][0] - s_pt[0]) * ex[0] + (src[k][1] - s_pt[1]) * ex[1])
            .fold(0.20 * bw, f32::max);
        let yaw_l = smoothstep(0.32, 0.78, max_l / half_bw);
        let yaw_r = smoothstep(0.32, 0.78, max_r / half_bw);

        // Precompute 3D Euler rotation matrix + perspective parameters for FaceWarp3D
        let pitch_rad = f3_pitch * 0.21;
        let yaw_rad = f3_yaw * 0.25;
        let roll_rad = f3_roll * 0.12;
        let (sp, cp) = pitch_rad.sin_cos();
        let (sy_r, cy_r) = yaw_rad.sin_cos();
        let (sr, cr) = roll_rad.sin_cos();
        let pivot_3d = [
            0.5 * (pts[55][0] + frame.nose_center[0]),
            0.5 * (pts[55][1] + frame.nose_center[1]),
        ];
        let focal = 2.6 * bw;
        let z_pivot = 0.10 * bw;

        for i in 0..101 {
            let mut p_v = src[i];
            if small_strength.abs() > 1e-5 {
                p_v[0] -= (p_v[0] - s_pt[0]) * small_strength;
                p_v[1] -= (p_v[1] - s_pt[1]) * small_strength;
            }
            if fw_l_t.abs() > 1e-4 || fw_r_t.abs() > 1e-4 {
                let rx = p_v[0] - s_pt[0];
                let ry = p_v[1] - s_pt[1];
                let lx = rx * ex[0] + ry * ex[1];
                let s_lr = smoothstep(-0.08 * bw, 0.08 * bw, lx);
                let fw_t = fw_l_t * (1.0 - s_lr) + fw_r_t * s_lr;
                let yaw_lr = yaw_l * (1.0 - s_lr) + yaw_r * s_lr;
                let fw_amp = (fw_t * 0.036 * yaw_lr).clamp(-0.048, 0.052);
                // Keep interior organs and central bangs rigid while narrowing outer cheek/jaw/temple
                let w_core = if i >= 77 && i < 94 {
                    1.0
                } else if i >= 94 {
                    0.65 * smoothstep(0.24 * bw, 0.44 * bw, lx.abs())
                } else if i < 18 {
                    0.22 * smoothstep(0.28 * bw, 0.46 * bw, lx.abs())
                } else {
                    smoothstep(0.32 * bw, 0.50 * bw, lx.abs())
                };
                let d_lx = lx * fw_amp * w_core;
                p_v[0] += ex[0] * d_lx;
                p_v[1] += ex[1] * d_lx;
            }
            if f3_active {
                let rx = p_v[0] - pivot_3d[0];
                let ry = p_v[1] - pivot_3d[1];
                let lx = rx * ex[0] + ry * ex[1];
                let ly = rx * ey[0] + ry * ey[1];
                let lz = if i < 18 {
                    0.15 * bw
                } else if i < 36 {
                    0.16 * bw
                } else if i <= 40 {
                    let ridge = [0.20f32, 0.27, 0.34, 0.39, 0.36];
                    ridge[i - 36] * bw
                } else if i < 55 {
                    0.26 * bw
                } else if i < 77 {
                    0.22 * bw
                } else if i < 94 {
                    let nx = (lx / (0.56 * bw)).clamp(-1.0, 1.0);
                    (1.0 - nx * nx) * 0.14 * bw
                } else {
                    let nx = (lx / (0.56 * bw)).clamp(-1.0, 1.0);
                    (1.0 - nx * nx) * 0.13 * bw
                } - z_pivot;

                // Rx(pitch)
                let y1 = ly * cp - lz * sp;
                let z1 = ly * sp + lz * cp;
                // Ry(yaw)
                let x2 = lx * cy_r + z1 * sy_r;
                let z2 = -lx * sy_r + z1 * cy_r;
                // Rz(roll)
                let x3 = x2 * cr - y1 * sr;
                let y3 = x2 * sr + y1 * cr;
                let persp = focal / (focal - z2).max(0.45 * focal);
                let nx_local = x3 * persp;
                let ny_local = y3 * persp;
                let silhouette_blend = if i >= 77 { 0.78 } else { 1.0 };
                let dx_l = (nx_local - lx) * silhouette_blend;
                let dy_l = (ny_local - ly) * silhouette_blend;
                p_v[0] += ex[0] * dx_l + ey[0] * dy_l;
                p_v[1] += ex[1] * dx_l + ey[1] * dy_l;
            }
            dst[i] = p_v;
        }

        // 4. Triangulate in source space & rasterize backward displacement (`src - dst`) on `(fw, fh_grid)`.
        let tris = delaunay_2d(&src);
        if tris.is_empty() {
            return None;
        }
        let mut bx0 = sw_safe;
        let mut by0 = sh_safe;
        let mut bx1 = 0.0f32;
        let mut by1 = 0.0f32;
        for &p_a in &src[101..125] {
            bx0 = bx0.min(p_a[0]);
            by0 = by0.min(p_a[1]);
            bx1 = bx1.max(p_a[0]);
            by1 = by1.max(p_a[1]);
        }
        let fscale_x = fw as f32 / sw_safe;
        let fscale_y = fh_grid as f32 / sh_safe;
        let mut xy = vec![0.0f32; fw * fh_grid * 2];
        let organ_shield_width_only = small_t.abs() <= 1e-4 && !f3_active;

        struct SmallTri {
            p0: [f32; 2],
            p1: [f32; 2],
            p2: [f32; 2],
            d0: [f32; 2],
            d1: [f32; 2],
            d2: [f32; 2],
            inv_det: f32,
            min_x: usize,
            max_x: usize,
            min_y: usize,
            max_y: usize,
        }

        let mut active_tris = Vec::with_capacity(tris.len());
        for [i0, i1, i2] in tris {
            let d0 = [src[i0][0] - dst[i0][0], src[i0][1] - dst[i0][1]];
            let d1 = [src[i1][0] - dst[i1][0], src[i1][1] - dst[i1][1]];
            let d2 = [src[i2][0] - dst[i2][0], src[i2][1] - dst[i2][1]];
            if d0[0].abs() + d0[1].abs() + d1[0].abs() + d1[1].abs() + d2[0].abs() + d2[1].abs()
                < 1e-4
            {
                continue;
            }
            let p0 = [
                (dst[i0][0] + 0.5) * fscale_x - 0.5,
                (dst[i0][1] + 0.5) * fscale_y - 0.5,
            ];
            let p1 = [
                (dst[i1][0] + 0.5) * fscale_x - 0.5,
                (dst[i1][1] + 0.5) * fscale_y - 0.5,
            ];
            let p2 = [
                (dst[i2][0] + 0.5) * fscale_x - 0.5,
                (dst[i2][1] + 0.5) * fscale_y - 0.5,
            ];
            let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if det.abs() < 1e-5 {
                continue;
            }
            let min_x = p0[0].min(p1[0]).min(p2[0]).floor().clamp(0.0, (fw - 1) as f32) as usize;
            let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().clamp(0.0, (fw - 1) as f32) as usize;
            let min_y =
                p0[1].min(p1[1]).min(p2[1]).floor().clamp(0.0, (fh_grid - 1) as f32) as usize;
            let max_y =
                p0[1].max(p1[1]).max(p2[1]).ceil().clamp(0.0, (fh_grid - 1) as f32) as usize;
            active_tris.push(SmallTri {
                p0,
                p1,
                p2,
                d0,
                d1,
                d2,
                inv_det: 1.0 / det,
                min_x,
                max_x,
                min_y,
                max_y,
            });
        }

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let rows_per_chunk = fh_grid.div_ceil(n_threads).max(1);
        let inv_fscale_x = 1.0 / fscale_x;
        let inv_fscale_y = 1.0 / fscale_y;
        let inv_sw_safe = 1.0 / sw_safe;
        let inv_sh_safe = 1.0 / sh_safe;

        std::thread::scope(|scope| {
            let tris_ref = &active_tris;
            for (chunk_idx, chunk) in xy.chunks_mut(rows_per_chunk * fw * 2).enumerate() {
                let y_start = chunk_idx * rows_per_chunk;
                let chunk_rows = chunk.len() / (fw * 2);
                let y_end = y_start + chunk_rows;
                scope.spawn(move || {
                    for tri in tris_ref {
                        if tri.max_y < y_start || tri.min_y >= y_end {
                            continue;
                        }
                        let ry0 = tri.min_y.max(y_start);
                        let ry1 = tri.max_y.min(y_end - 1);
                        let p0 = tri.p0;
                        let p1 = tri.p1;
                        let p2 = tri.p2;
                        let d0 = tri.d0;
                        let d1 = tri.d1;
                        let d2 = tri.d2;
                        let inv_det = tri.inv_det;
                        for py_i in ry0..=ry1 {
                            let py = py_i as f32;
                            let vd_y = (py + 0.5) * inv_fscale_y - 0.5;
                            let row_off = (py_i - y_start) * fw * 2;
                            for px_i in tri.min_x..=tri.max_x {
                                let px = px_i as f32;
                                let w0 = ((p1[0] - px) * (p2[1] - py)
                                    - (p2[0] - px) * (p1[1] - py))
                                    * inv_det;
                                if w0 < -1e-4 {
                                    continue;
                                }
                                let w1 = ((p2[0] - px) * (p0[1] - py)
                                    - (p0[0] - px) * (p2[1] - py))
                                    * inv_det;
                                if w1 < -1e-4 {
                                    continue;
                                }
                                let w2 = 1.0 - w0 - w1;
                                if w2 < -1e-4 {
                                    continue;
                                }
                                let w0 = w0.max(0.0);
                                let w1 = w1.max(0.0);
                                let w2 = w2.max(0.0);
                                let wsum = (w0 + w1 + w2).max(1e-6);
                                let inv_wsum = 1.0 / wsum;
                                let mut dx = (w0 * d0[0] + w1 * d1[0] + w2 * d2[0]) * inv_wsum;
                                let mut dy = (w0 * d0[1] + w1 * d1[1] + w2 * d2[1]) * inv_wsum;

                                let vd_x = (px + 0.5) * inv_fscale_x - 0.5;
                                let vs_u = ((vd_x + dx) * inv_sw_safe).clamp(0.0, 1.0);
                                let vs_v = ((vd_y + dy) * inv_sh_safe).clamp(0.0, 1.0);
                                let edge_f = smoothstep(0.0, 0.025, vs_u)
                                    * smoothstep(0.0, 0.025, 1.0 - vs_u)
                                    * smoothstep(0.0, 0.025, vs_v)
                                    * smoothstep(0.0, 0.025, 1.0 - vs_v);
                                dx *= edge_f;
                                dy *= edge_f;

                                if let Some(g) = guard {
                                    let fx = px_i as f32;
                                    let fy = py_i as f32;
                                    let mut allow = g.small_face_at(fx, fy);
                                    if organ_shield_width_only {
                                        allow *= 1.0 - 0.85 * g.organ_lock_at(fx, fy);
                                    }
                                    dx *= allow;
                                    dy *= allow;
                                }
                                let idx = row_off + px_i * 2;
                                chunk[idx] = dx;
                                chunk[idx + 1] = dy;
                            }
                        }
                    }
                });
            }
        });

        Some(Self {
            fw,
            fh: fh_grid,
            bounds: [
                (bx0 - 8.0).clamp(0.0, sw_safe),
                (by0 - 8.0).clamp(0.0, sh_safe),
                (bx1 + 8.0).clamp(0.0, sw_safe),
                (by1 + 8.0).clamp(0.0, sh_safe),
            ],
            xy,
        })
    }

    #[inline]
    fn eval(&self, sx: f32, sy: f32, fscale_x: f32, fscale_y: f32) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let fx = ((sx + 0.5) * fscale_x - 0.5).clamp(0.0, (self.fw - 1) as f32);
        let fy = ((sy + 0.5) * fscale_y - 0.5).clamp(0.0, (self.fh - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.fw - 1);
        let y1 = (y0 + 1).min(self.fh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let i00 = (y0 * self.fw + x0) * 2;
        let i10 = (y0 * self.fw + x1) * 2;
        let i01 = (y1 * self.fw + x0) * 2;
        let i11 = (y1 * self.fw + x1) * 2;
        let dx_t = self.xy[i00] + (self.xy[i10] - self.xy[i00]) * tx;
        let dx_b = self.xy[i01] + (self.xy[i11] - self.xy[i01]) * tx;
        let dy_t = self.xy[i00 + 1] + (self.xy[i10 + 1] - self.xy[i00 + 1]) * tx;
        let dy_b = self.xy[i01 + 1] + (self.xy[i11 + 1] - self.xy[i01 + 1]) * tx;
        (dx_t + (dx_b - dx_t) * ty, dy_t + (dy_b - dy_t) * ty)
    }
}

const FLUENCY_STATIONS: usize = 49;

/// Curvature-regularized 1D cheek contour fluency curve parameterized in head-frame arc-length `s`.
/// Traces continuous visible unoccluded cheek segments, anchors smoothly to occlusion boundaries
/// (hands/fingers, hair, eyes, mouth), and propagates smoothly along local inward normals.
struct CheekFluencySide {
    pts: [[f32; 2]; FLUENCY_STATIONS],
    n_out: [[f32; 2]; FLUENCY_STATIONS],
    disp: [f32; FLUENCY_STATIONS],
    span: f32,
    active: bool,
}

impl CheekFluencySide {
    fn build(
        raw_pts: &[[f32; 2]],
        origin: [f32; 2],
        ex: [f32; 2],
        ey: [f32; 2],
        bw: f32,
        side_sign: f32,
        fluency_t: f32,
        yaw_side: f32,
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> Self {
        let zero = Self {
            pts: [[0.0; 2]; FLUENCY_STATIONS],
            n_out: [[side_sign, 0.0]; FLUENCY_STATIONS],
            disp: [0.0; FLUENCY_STATIONS],
            span: 0.28 * bw,
            active: false,
        };
        if fluency_t < 1e-4 || yaw_side < 1e-4 || raw_pts.len() < 4 {
            return zero;
        }

        // 1. Lightly denoise raw landmark polyline while pinning temple & chin endpoints.
        let mut poly = raw_pts.to_vec();
        for _ in 0..3 {
            let prev = poly.clone();
            for i in 1..(poly.len() - 1) {
                poly[i][0] = 0.25 * prev[i - 1][0] + 0.50 * prev[i][0] + 0.25 * prev[i + 1][0];
                poly[i][1] = 0.25 * prev[i - 1][1] + 0.50 * prev[i][1] + 0.25 * prev[i + 1][1];
            }
        }

        // 2. Resample uniformly in Euclidean head-frame arc-length `s in [0, total_s]`.
        let mut cum_s = vec![0.0f32; poly.len()];
        for i in 1..poly.len() {
            let ds = (poly[i][0] - poly[i - 1][0]).hypot(poly[i][1] - poly[i - 1][1]);
            cum_s[i] = cum_s[i - 1] + ds;
        }
        let total_s = *cum_s.last().unwrap_or(&0.0);
        if total_s < 8.0 {
            return zero;
        }
        let mut pts = [[0.0f32; 2]; FLUENCY_STATIONS];
        let mut cursor = 0usize;
        for k in 0..FLUENCY_STATIONS {
            let target_s = total_s * (k as f32 / (FLUENCY_STATIONS - 1) as f32);
            while cursor + 1 < cum_s.len() - 1 && cum_s[cursor + 1] < target_s {
                cursor += 1;
            }
            let seg_len = (cum_s[cursor + 1] - cum_s[cursor]).max(1e-5);
            let frac = ((target_s - cum_s[cursor]) / seg_len).clamp(0.0, 1.0);
            pts[k] = [
                poly[cursor][0] + (poly[cursor + 1][0] - poly[cursor][0]) * frac,
                poly[cursor][1] + (poly[cursor + 1][1] - poly[cursor][1]) * frac,
            ];
        }

        // 3. Unit tangents and inward/outward normals along arc-length `s`.
        let mut n_in = [[0.0f32; 2]; FLUENCY_STATIONS];
        let mut n_out = [[0.0f32; 2]; FLUENCY_STATIONS];
        let mut max_span = 0.28 * bw;
        for k in 0..FLUENCY_STATIONS {
            max_span = max_span.max(pts[k][0] * side_sign);
            let i0 = k.saturating_sub(1);
            let i1 = (k + 1).min(FLUENCY_STATIONS - 1);
            let tx = pts[i1][0] - pts[i0][0];
            let ty = pts[i1][1] - pts[i0][1];
            let tlen = tx.hypot(ty).max(1e-5);
            let (ux, uy) = (tx / tlen, ty / tlen);
            // Left (side_sign = -1): n_in = [uy, -ux]; Right (side_sign = +1): n_in = [-uy, ux].
            let ix = -side_sign * uy;
            let iy = side_sign * ux;
            n_in[k] = [ix, iy];
            n_out[k] = [-ix, -iy];
        }

        // 4. Trace contour visibility against hands/fingers, hair, and inner organs.
        let mut vis = [1.0f32; FLUENCY_STATIONS];
        if let Some(g) = guard {
            let to_guard = |lx: f32, ly: f32| -> (f32, f32) {
                let sx = origin[0] + ex[0] * lx + ey[0] * ly;
                let sy = origin[1] + ex[1] * lx + ey[1] * ly;
                ((sx + 0.5) * fscale_x - 0.5, (sy + 0.5) * fscale_y - 0.5)
            };
            for k in 0..FLUENCY_STATIONS {
                let mut solid_occ_k = 0.0f32;
                let mut org_k = 0.0f32;
                for &d_in in &[0.0f32, 0.03 * bw, 0.065 * bw] {
                    let lx = pts[k][0] + n_in[k][0] * d_in;
                    let ly = pts[k][1] + n_in[k][1] * d_in;
                    let (fx, fy) = to_guard(lx, ly);
                    solid_occ_k = solid_occ_k.max(g.solid_occ_at(fx, fy));
                    if d_in > 0.01 * bw {
                        org_k = org_k.max(g.organ_lock_at(fx, fy));
                    }
                }
                let occ = solid_occ_k.max(org_k);
                let (fx_in, fy_in) = to_guard(
                    pts[k][0] + n_in[k][0] * (0.04 * bw),
                    pts[k][1] + n_in[k][1] * (0.04 * bw),
                );
                let skin_in = (g.face_skin_at(fx_in, fy_in) * 1.4)
                    .max(g.contour_at(fx_in, fy_in) * (1.0 - occ))
                    .clamp(0.0, 1.0);
                vis[k] = (1.0 - smoothstep(0.12, 0.48, occ)) * smoothstep(0.15, 0.45, skin_in);
            }
        }

        // 5. Partition into continuous visible cheek segments and solve regularized 1D d(s).
        let mut disp = [0.0f32; FLUENCY_STATIONS];
        let mut any_active = false;
        let ds = total_s / (FLUENCY_STATIONS - 1) as f32;
        let mut i = 0usize;
        while i < FLUENCY_STATIONS {
            if vis[i] < 0.40 {
                i += 1;
                continue;
            }
            let seg_a = i;
            while i < FLUENCY_STATIONS && vis[i] >= 0.40 {
                i += 1;
            }
            let seg_b = i - 1;
            let seg_len = seg_b - seg_a + 1;
            if seg_len < 4 {
                continue;
            }

            // Asymmetric outward-convex ideal curve pinned at visible segment endpoints `[seg_a, seg_b]`.
            let mut ideal = pts[seg_a..=seg_b].to_vec();
            for _ in 0..36 {
                let prev = ideal.clone();
                for j in 1..(seg_len - 1) {
                    let avg = [
                        0.25 * prev[j - 1][0] + 0.50 * prev[j][0] + 0.25 * prev[j + 1][0],
                        0.25 * prev[j - 1][1] + 0.50 * prev[j][1] + 0.25 * prev[j + 1][1],
                    ];
                    let no = n_out[seg_a + j];
                    let out_dot = (avg[0] - prev[j][0]) * no[0] + (avg[1] - prev[j][1]) * no[1];
                    let blend = if out_dot > 0.0 { 0.85 } else { 0.50 };
                    ideal[j][0] = prev[j][0] + (avg[0] - prev[j][0]) * blend;
                    ideal[j][1] = prev[j][1] + (avg[1] - prev[j][1]) * blend;
                }
            }

            let edge_fade = ((seg_len - 1) as f32 * 0.24).clamp(2.2, 5.5);
            let mut d_raw = vec![0.0f64; seg_len];
            let mut w_data = vec![0.0f64; seg_len];
            for j in 0..seg_len {
                let k = seg_a + j;
                if j == 0 || j + 1 == seg_len {
                    w_data[j] = 1e6;
                    d_raw[j] = 0.0;
                    continue;
                }
                let s_norm = k as f32 / (FLUENCY_STATIONS - 1) as f32;
                let end_fade = smoothstep(0.0, 0.12, s_norm) * smoothstep(1.0, 0.86, s_norm);
                let dist_edge = j.min(seg_len - 1 - j) as f32;
                let occ_fade = smoothstep(0.0, edge_fade, dist_edge);
                let anchor_w = (end_fade * occ_fade * vis[k]).clamp(0.0, 1.0);
                let diff = (pts[k][0] - ideal[j][0]) * n_out[k][0]
                    + (pts[k][1] - ideal[j][1]) * n_out[k][1];
                let clamped = (diff * fluency_t * 1.15 * anchor_w * yaw_side)
                    .clamp(-0.036 * bw, 0.048 * bw);
                d_raw[j] = f64::from(clamped);
                w_data[j] = 0.25 + 0.75 * f64::from(anchor_w);
            }

            if let Some(solved) = solve_regularized_1d_curve(&d_raw, &w_data, 1.5, 10.0) {
                let mut seg_d = vec![0.0f32; seg_len];
                let max_mag = (0.048 * bw).min(0.28 * max_span);
                for j in 1..(seg_len - 1) {
                    let s_norm = (seg_a + j) as f32 / (FLUENCY_STATIONS - 1) as f32;
                    let end_fade = smoothstep(0.0, 0.10, s_norm) * smoothstep(1.0, 0.88, s_norm);
                    let dist_edge = j.min(seg_len - 1 - j) as f32;
                    let occ_fade = smoothstep(0.0, edge_fade, dist_edge);
                    seg_d[j] = (solved[j] as f32 * end_fade * occ_fade).clamp(-0.036 * bw, max_mag);
                }
                // Enforce slope bound |dd/ds| <= 0.30 and apply light interior binomial pass
                // so normal propagation remains C² silky smooth with Jacobian > 0 everywhere.
                let max_step = 0.30 * ds;
                for j in 1..seg_len {
                    seg_d[j] = seg_d[j].clamp(seg_d[j - 1] - max_step, seg_d[j - 1] + max_step);
                }
                for j in (0..(seg_len - 1)).rev() {
                    seg_d[j] = seg_d[j].clamp(seg_d[j + 1] - max_step, seg_d[j + 1] + max_step);
                }
                seg_d[0] = 0.0;
                seg_d[seg_len - 1] = 0.0;
                if seg_len >= 5 {
                    for _ in 0..2 {
                        let prev = seg_d.clone();
                        for j in 1..(seg_len - 1) {
                            seg_d[j] = 0.25 * prev[j - 1] + 0.50 * prev[j] + 0.25 * prev[j + 1];
                        }
                    }
                }
                for j in 0..seg_len {
                    disp[seg_a + j] = seg_d[j];
                    if seg_d[j].abs() > 0.03 {
                        any_active = true;
                    }
                }
            }
        }

        Self {
            pts,
            n_out,
            disp,
            span: max_span,
            active: any_active,
        }
    }

    #[inline]
    fn eval_local(&self, lx: f32, ly: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let mut best_d2 = f32::INFINITY;
        let mut best_seg = 0usize;
        let mut best_t = 0.0f32;
        let mut best_proj = [0.0f32; 2];
        for i in 0..(FLUENCY_STATIONS - 1) {
            let a = self.pts[i];
            let b = self.pts[i + 1];
            let vx = b[0] - a[0];
            let vy = b[1] - a[1];
            let len2 = vx * vx + vy * vy;
            let t = if len2 > 1e-5 {
                (((lx - a[0]) * vx + (ly - a[1]) * vy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = a[0] + vx * t;
            let py = a[1] + vy * t;
            let d2 = (lx - px) * (lx - px) + (ly - py) * (ly - py);
            if d2 < best_d2 {
                best_d2 = d2;
                best_seg = i;
                best_t = t;
                best_proj = [px, py];
            }
        }
        let d_s = self.disp[best_seg] + (self.disp[best_seg + 1] - self.disp[best_seg]) * best_t;
        if d_s.abs() < 1e-4 {
            return (0.0, 0.0);
        }
        let nx = self.n_out[best_seg][0]
            + (self.n_out[best_seg + 1][0] - self.n_out[best_seg][0]) * best_t;
        let ny = self.n_out[best_seg][1]
            + (self.n_out[best_seg + 1][1] - self.n_out[best_seg][1]) * best_t;
        let nlen = nx.hypot(ny).max(1e-5);
        let (nox, noy) = (nx / nlen, ny / nlen);
        // Signed inward distance along n_in = -n_out.
        let dist_in = -((lx - best_proj[0]) * nox + (ly - best_proj[1]) * noy);
        let r_in = 0.56 * self.span;
        let r_out = if d_s < 0.0 {
            0.48 * self.span
        } else {
            0.34 * self.span
        };
        let w_r = if dist_in >= 0.0 {
            let u = (dist_in / r_in).clamp(0.0, 1.0);
            let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
            c * c
        } else {
            let u = (-dist_in / r_out).clamp(0.0, 1.0);
            let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
            c * c
        };
        if w_r < 1e-4 {
            return (0.0, 0.0);
        }
        (d_s * w_r * nox, d_s * w_r * noy)
    }
}

/// Solve SPD banded curvature-regularized 1D system:
/// `(diag(w_data) + lambda_1 * D1^T D1 + lambda_2 * D2^T D2) d = w_data * d_raw`.
fn solve_regularized_1d_curve(
    d_raw: &[f64],
    w_data: &[f64],
    lambda_1: f64,
    lambda_2: f64,
) -> Option<Vec<f64>> {
    let m = d_raw.len();
    if m < 3 || w_data.len() != m {
        return None;
    }
    let mut a = vec![0.0f64; m * m];
    let mut b = vec![0.0f64; m];
    for i in 0..m {
        a[i * m + i] += w_data[i];
        b[i] += w_data[i] * d_raw[i];
    }
    for i in 0..(m - 1) {
        a[i * m + i] += lambda_1;
        a[(i + 1) * m + (i + 1)] += lambda_1;
        a[i * m + (i + 1)] -= lambda_1;
        a[(i + 1) * m + i] -= lambda_1;
    }
    for i in 1..(m - 1) {
        let idx = [i - 1, i, i + 1];
        let coeff = [1.0f64, -2.0, 1.0];
        for r in 0..3 {
            for c in 0..3 {
                a[idx[r] * m + idx[c]] += lambda_2 * coeff[r] * coeff[c];
            }
        }
    }
    // Cholesky factorization L L^T = A (guaranteed SPD).
    let mut l = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = a[i * m + j];
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                if sum <= 1e-12 || !sum.is_finite() {
                    return None;
                }
                l[i * m + j] = sum.sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    let mut y = vec![0.0f64; m];
    for i in 0..m {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * m + k] * y[k];
        }
        y[i] = sum / l[i * m + i];
    }
    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut sum = y[i];
        for k in (i + 1)..m {
            sum -= l[k * m + i] * x[k];
        }
        x[i] = sum / l[i * m + i];
    }
    Some(x)
}

struct FluencyGrid {
    lx0: f32,
    ly0: f32,
    inv_dx: f32,
    inv_dy: f32,
    gw: usize,
    gh: usize,
    xy: Vec<f32>,
}

impl FluencyGrid {
    fn build(
        left: &CheekFluencySide,
        right: &CheekFluencySide,
        bw: f32,
        fh: f32,
        ly_min: f32,
        ly_max: f32,
    ) -> Self {
        let lx0 = -0.92 * bw;
        let lx1 = 0.92 * bw;
        let ly0 = ly_min - 0.30 * fh;
        let ly1 = ly_max + 0.30 * fh;
        let span_x = (lx1 - lx0).max(2.0);
        let span_y = (ly1 - ly0).max(2.0);
        let gw = ((span_x * 0.5).ceil() as usize + 1).clamp(32, 256);
        let gh = ((span_y * 0.5).ceil() as usize + 1).clamp(32, 256);
        let step_x = span_x / (gw - 1) as f32;
        let step_y = span_y / (gh - 1) as f32;
        let mut xy = vec![0.0f32; gw * gh * 2];
        let n_threads = std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8));
        let rows_per = gh.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in xy.chunks_mut(rows_per * gw * 2).enumerate() {
                let y_start = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = chunk.len() / (gw * 2);
                    for local_y in 0..chunk_rows {
                        let gy = y_start + local_y;
                        let ly = ly0 + gy as f32 * step_y;
                        let row_off = local_y * gw * 2;
                        for gx in 0..gw {
                            let lx = lx0 + gx as f32 * step_x;
                            let mut fx = 0.0f32;
                            let mut fy = 0.0f32;
                            if left.active && lx < 0.18 * bw {
                                let (dx, dy) = left.eval_local(lx, ly);
                                fx += dx;
                                fy += dy;
                            }
                            if right.active && lx > -0.18 * bw {
                                let (dx, dy) = right.eval_local(lx, ly);
                                fx += dx;
                                fy += dy;
                            }
                            let idx = row_off + gx * 2;
                            chunk[idx] = fx;
                            chunk[idx + 1] = fy;
                        }
                    }
                });
            }
        });
        Self {
            lx0,
            ly0,
            inv_dx: (gw - 1) as f32 / span_x,
            inv_dy: (gh - 1) as f32 / span_y,
            gw,
            gh,
            xy,
        }
    }

    #[inline]
    fn sample(&self, lx: f32, ly: f32) -> (f32, f32) {
        let fx = (lx - self.lx0) * self.inv_dx;
        let fy = (ly - self.ly0) * self.inv_dy;
        if fx < 0.0 || fx > (self.gw - 1) as f32 || fy < 0.0 || fy > (self.gh - 1) as f32 {
            return (0.0, 0.0);
        }
        let x0 = (fx.floor() as usize).min(self.gw - 2);
        let y0 = (fy.floor() as usize).min(self.gh - 2);
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let i00 = (y0 * self.gw + x0) * 2;
        let i10 = (y0 * self.gw + x1) * 2;
        let i01 = (y1 * self.gw + x0) * 2;
        let i11 = (y1 * self.gw + x1) * 2;
        let dx_t = self.xy[i00] + (self.xy[i10] - self.xy[i00]) * tx;
        let dx_b = self.xy[i01] + (self.xy[i11] - self.xy[i01]) * tx;
        let dy_t = self.xy[i00 + 1] + (self.xy[i10 + 1] - self.xy[i00 + 1]) * tx;
        let dy_b = self.xy[i01 + 1] + (self.xy[i11 + 1] - self.xy[i01 + 1]) * tx;
        (dx_t + (dx_b - dx_t) * ty, dy_t + (dy_b - dy_t) * ty)
    }
}

/// Smooth 33-knot continuous canonical face-space contour deformation field for one face.
struct CanonicalContourField {
    origin: [f32; 2],
    ex: [f32; 2],
    ey: [f32; 2],
    bw: f32,
    fh: f32,
    ly_min: f32,
    ly_max: f32,
    /// Bounding box in source pixels `[x0, y0, x1, y1]`.
    bounds: [f32; 4],
    /// Left contour local X (negative relative to midline) at each vertical knot.
    x_left: [f32; CONTOUR_KNOTS],
    /// Right contour local X (positive relative to midline) at each vertical knot.
    x_right: [f32; CONTOUR_KNOTS],
    /// Signed inward push amplitude in pixels (`>0` slims inward) at each knot.
    inward_left: [f32; CONTOUR_KNOTS],
    inward_right: [f32; CONTOUR_KNOTS],
    /// Vertical shift in face-Y (`>0` pulls chin downward) at each knot.
    dy_left: [f32; CONTOUR_KNOTS],
    dy_right: [f32; CONTOUR_KNOTS],
    /// Chin-tip vertical projection (`chin_len`, `dianxiaba`, `face_small`, `chin_sharp`).
    chin_pt: [f32; 2],
    chin_dy: f32,
    /// Pre-sampled bilinear lookup for curvature-regularized cheek fluency (`face_fluency`).
    fluency_grid: Option<FluencyGrid>,
    /// Fallback 3 protection ellipses when `SemanticWarpGuard` is absent.
    prot_ellipses: [[f32; 4]; 3],
}

impl CanonicalContourField {
    fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        use_neural_slim: bool,
        has_smooth_flow: bool,
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> Option<Self> {
        let lm = &face.landmarks;
        if lm.len() != 106 {
            return None;
        }
        let ex = frame.ex;
        let ey = frame.ey;
        let bw = frame.bw;
        let fh = frame.fh;
        let inner_mid = [0.5 * (lm[39][0] + lm[89][0]), 0.5 * (lm[39][1] + lm[89][1])];
        let origin = [
            0.6 * inner_mid[0] + 0.4 * lm[73][0],
            0.6 * inner_mid[1] + 0.4 * lm[73][1],
        ];
        let to_local = |pt: [f32; 2]| -> [f32; 2] {
            let dx = pt[0] - origin[0];
            let dy = pt[1] - origin[1];
            [dx * ex[0] + dy * ex[1], dx * ey[0] + dy * ey[1]]
        };

        // Extrapolate temple anchors above lm[1]/lm[17] at outer brow tail height.
        let l_brow_dy = ((lm[1][0] - lm[43][0]) * ey[0] + (lm[1][1] - lm[43][1]) * ey[1]).max(0.06 * fh);
        let r_brow_dy = ((lm[17][0] - lm[101][0]) * ey[0] + (lm[17][1] - lm[101][1]) * ey[1]).max(0.06 * fh);
        let temple_l = [lm[1][0] - ey[0] * 0.95 * l_brow_dy, lm[1][1] - ey[1] * 0.95 * l_brow_dy];
        let temple_r = [lm[17][0] - ey[0] * 0.95 * r_brow_dy, lm[17][1] - ey[1] * 0.95 * r_brow_dy];

        // InsightFace 2D-106 left & right jaw contour chains (top -> chin tip).
        const LEFT_CHAIN: [usize; 17] = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0];
        const RIGHT_CHAIN: [usize; 17] = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19, 20, 21, 22, 23, 24, 0];

        let mut pts_l = Vec::with_capacity(18);
        pts_l.push(to_local(temple_l));
        for &idx in &LEFT_CHAIN {
            let p = to_local(lm[idx]);
            // Skip degenerate interior placeholders on partial synthetic faces while keeping chin tip (idx=0).
            if idx != 0 && p[0] > -0.10 * bw {
                continue;
            }
            pts_l.push(p);
        }
        let mut pts_r = Vec::with_capacity(18);
        pts_r.push(to_local(temple_r));
        for &idx in &RIGHT_CHAIN {
            let p = to_local(lm[idx]);
            if idx != 0 && p[0] < 0.10 * bw {
                continue;
            }
            pts_r.push(p);
        }

        // Sort strictly by local Y so polyline interpolation is well-defined even under head tilt.
        pts_l.sort_by(|a, b| a[1].total_cmp(&b[1]));
        pts_r.sort_by(|a, b| a[1].total_cmp(&b[1]));

        let ly_min = pts_l[0][1].min(pts_r[0][1]);
        let ly_max = to_local(lm[0])[1].max(pts_l.last().unwrap()[1]).max(pts_r.last().unwrap()[1]);
        if ly_max - ly_min < 8.0 {
            return None;
        }

        let sample_chain = |pts: &[[f32; 2]], y: f32| -> f32 {
            if y <= pts[0][1] {
                return pts[0][0];
            }
            for w in pts.windows(2) {
                if y <= w[1][1] {
                    let span = (w[1][1] - w[0][1]).max(1e-4);
                    let t = ((y - w[0][1]) / span).clamp(0.0, 1.0);
                    return w[0][0] + (w[1][0] - w[0][0]) * t;
                }
            }
            pts.last().unwrap()[0]
        };

        let mut x_left = [0.0f32; CONTOUR_KNOTS];
        let mut x_right = [0.0f32; CONTOUR_KNOTS];
        for k in 0..CONTOUR_KNOTS {
            let t = k as f32 / (CONTOUR_KNOTS - 1) as f32;
            let y = ly_min + t * (ly_max - ly_min);
            x_left[k] = sample_chain(&pts_l, y).min(-0.02 * bw);
            x_right[k] = sample_chain(&pts_r, y).max(0.02 * bw);
        }

        // True 3/4 profile yaw attenuation: far occluded side decays smoothly all the way to 0.0
        // (eliminating far-side eye socket and nose wing distortion on profile angles).
        let w_l_max = x_left.iter().map(|v| -v).fold(0.0f32, f32::max);
        let w_r_max = x_right.iter().copied().fold(0.0f32, f32::max);
        let half_bw = (0.5 * bw).max(1.0);
        let yaw_l = smoothstep(0.32, 0.78, w_l_max / half_bw);
        let yaw_r = smoothstep(0.32, 0.78, w_r_max / half_bw);

        // Curvature-regularized arc-length Facial Fluency (`face_fluency`, 0..100):
        // Attenuate analytic CheekFluencySide when neural `face_smooth_flow` is active so real
        // portraits avoid double-stacking along occluded cheek/jaw boundaries.
        let fluency_t = (p.face_fluency / 100.0).clamp(0.0, 1.0);
        let contour_fluency_t = if has_smooth_flow {
            fluency_t * 0.35
        } else {
            fluency_t
        };
        let fluency_left = CheekFluencySide::build(
            &pts_l,
            origin,
            ex,
            ey,
            bw,
            -1.0,
            contour_fluency_t,
            yaw_l,
            guard,
            fscale_x,
            fscale_y,
        );
        let fluency_right = CheekFluencySide::build(
            &pts_r,
            origin,
            ex,
            ey,
            bw,
            1.0,
            contour_fluency_t,
            yaw_r,
            guard,
            fscale_x,
            fscale_y,
        );

        let smooth_arr = |arr: &mut [f32; CONTOUR_KNOTS], passes: usize| {
            for _ in 0..passes {
                let prev = *arr;
                for k in 1..(CONTOUR_KNOTS - 1) {
                    arr[k] = 0.25 * prev[k - 1] + 0.50 * prev[k] + 0.25 * prev[k + 1];
                }
            }
        };
        // Gently denoise x_left / x_right knot positions themselves so the eval contour edge is C² smooth.
        smooth_arr(&mut x_left, 2);
        smooth_arr(&mut x_right, 2);

        // Slider strengths (-1..1 or 0..1)
        // Note: `face_small` is handled exclusively by `SmallFaceField` (Layer 2.5) so it never
        // double-stacks with jawline contour pushes or squashes the chin into the lips.
        let slim_l_t = ((p.face_slim + p.face_slim_left) / 100.0).clamp(-1.0, 1.25);
        let slim_r_t = ((p.face_slim + p.face_slim_right) / 100.0).clamp(-1.0, 1.25);
        let v_l_t = ((p.v_face + p.v_face_left) / 100.0).clamp(-1.0, 1.25);
        let v_r_t = ((p.v_face + p.v_face_right) / 100.0).clamp(-1.0, 1.25);
        let v_t = 0.5 * (v_l_t + v_r_t);
        let cl_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
        let cs_l_t = ((p.chin_sharp + p.chin_sharp_left) / 100.0).clamp(-1.0, 1.25);
        let cs_r_t = ((p.chin_sharp + p.chin_sharp_right) / 100.0).clamp(-1.0, 1.25);
        let cs_t = 0.5 * (cs_l_t + cs_r_t);
        let qg_l_t = ((p.quangu + p.quangu_left) / 100.0).clamp(-1.0, 1.25);
        let qg_r_t = ((p.quangu + p.quangu_right) / 100.0).clamp(-1.0, 1.25);
        let hg_l_t = ((p.hegu + p.hegu_left) / 100.0).clamp(-1.0, 1.25);
        let hg_r_t = ((p.hegu + p.hegu_right) / 100.0).clamp(-1.0, 1.25);
        let fw_l_t = ((p.face_width + p.face_width_left) / 100.0).clamp(-1.0, 1.25);
        let fw_r_t = ((p.face_width + p.face_width_right) / 100.0).clamp(-1.0, 1.25);
        let tp_l_t = ((p.temple + p.temple_left) / 100.0).clamp(-1.0, 1.25);
        let tp_r_t = ((p.temple + p.temple_right) / 100.0).clamp(-1.0, 1.25);
        let dxb_t = (p.dianxiaba / 100.0).clamp(-1.0, 1.0);
        let sxb_t = (p.shouxiaba / 100.0).clamp(-1.0, 1.0);
        let sym_t = (p.sym_liquify / 100.0).clamp(0.0, 1.0);
        let sf_t = (p.short_face / 100.0).clamp(0.0, 1.0);
        let ct_t = (p.chin_tuck / 100.0).clamp(0.0, 1.0);
        let fhw_t = (p.forehead_width / 100.0).clamp(-1.0, 1.0);

        // Calibrated smooth-basis amplitudes (C² linear summation along the jawline has zero blob scalloping).
        // Note: `face_small` & `face_width` are handled by `SmallFaceField`; `v_face`, `short_face`,
        // and `chin_tuck` are handled by the canonical 526-vertex `UvMeshField` (zero double-stacking).
        let slim_amp = if use_neural_slim { 0.0 } else { 0.056 * bw };
        let _ = (v_l_t, v_r_t, v_t, sf_t, ct_t);
        let v_amp_l = 0.0f32;
        let v_amp_r = 0.0f32;
        let quad_curve = |t: f32| t * (0.28 + 0.72 * t.abs());
        let qg_amp_l = quad_curve(qg_l_t) * 0.014 * bw;
        let qg_amp_r = quad_curve(qg_r_t) * 0.014 * bw;
        let hg_scale = |t: f32| if t < 0.0 { 0.018 * bw } else { 0.030 * bw };
        let hg_amp_l = quad_curve(hg_l_t) * hg_scale(hg_l_t);
        let hg_amp_r = quad_curve(hg_r_t) * hg_scale(hg_r_t);
        let _ = (fw_l_t, fw_r_t);
        let tp_amp_l = -(quad_curve(tp_l_t) * 0.042 + fhw_t * 0.030) * bw; // +temple/+forehead_width fills outward
        let tp_amp_r = -(quad_curve(tp_r_t) * 0.042 + fhw_t * 0.030) * bw;
        let cs_amp_l = cs_l_t * 0.032 * bw;
        let cs_amp_r = cs_r_t * 0.032 * bw;
        let sxb_amp = sxb_t * 0.032 * bw;
        let cl_amp = quad_curve(cl_t) * 0.034 * fh;
        let dxb_amp = dxb_t * 0.032 * fh;

        let mut inward_left = [0.0f32; CONTOUR_KNOTS];
        let mut inward_right = [0.0f32; CONTOUR_KNOTS];
        let dy_left = [0.0f32; CONTOUR_KNOTS];
        let dy_right = [0.0f32; CONTOUR_KNOTS];

        let mut any_nonzero = false;
        for k in 0..CONTOUR_KNOTS {
            let t = k as f32 / (CONTOUR_KNOTS - 1) as f32;
            // Smooth C² raised-cosine anatomical basis curves along normalized vertical jaw coordinate `t`:
            // t=0.00 temple, t=0.24 zygoma, t=0.48 masseter, t=0.64 jaw angle, t=0.80 mandible, t=1.00 chin.
            // Broaden lower-chin tapers (`b_v`, `b_sxb`) and focus `b_cs` strictly on the lower chin tip
            // sides (`t=0.80..0.98`) so `chin_sharp` stays distinct from `v_face` with zero concave dents.
            let chin_tip_fade = smoothstep(1.0, 0.88, t);
            let b_tp = raised_cosine(t, 0.06, 0.14);
            let b_qg = raised_cosine(t, 0.28, 0.27);
            let b_slim = raised_cosine(t, 0.64, 0.42) * smoothstep(0.10, 0.30, t) * smoothstep(1.0, 0.86, t);
            let b_hg = raised_cosine(t, 0.62, 0.29);
            let b_v = raised_cosine(t, 0.72, 0.34) * smoothstep(0.28, 0.50, t) * chin_tip_fade;
            let b_cs = raised_cosine(t, 0.87, 0.17) * smoothstep(1.0, 0.94, t);
            let b_sxb = raised_cosine(t, 0.76, 0.30) * smoothstep(1.0, 0.86, t);

            // Facial symmetry (`sym_liquify`) is handled holistically by `TpsSymmetryField`
            // (covering eyes, brows, nose, mouth, and outer jawline together without double-stacking).
            let _ = sym_t;
            let (sym_l, sym_r) = (0.0f32, 0.0f32);

            let side_in_l = v_amp_l * b_v
                + qg_amp_l * b_qg
                + hg_amp_l * b_hg
                + tp_amp_l * b_tp
                + cs_amp_l * b_cs
                + sxb_amp * b_sxb;
            let side_in_r = v_amp_r * b_v
                + qg_amp_r * b_qg
                + hg_amp_r * b_hg
                + tp_amp_r * b_tp
                + cs_amp_r * b_cs
                + sxb_amp * b_sxb;

            let raw_in_l = (side_in_l + slim_amp * slim_l_t * b_slim) * yaw_l + sym_l;
            let raw_in_r = (side_in_r + slim_amp * slim_r_t * b_slim) * yaw_r + sym_r;
            // Per-knot geometric half-width safety cap: never narrow any cross-section of the chin
            // or jaw by more than 22% of its actual half-width, mathematically preventing pointy
            // pinched "beak" chins even when `chin_sharp + shouxiaba + v_face` are all at +100.
            let half_l = (-x_left[k]).max(0.06 * bw);
            let half_r = x_right[k].max(0.06 * bw);
            let max_in_l = (0.068 * bw).min(0.22 * half_l).max(1.0);
            let max_in_r = (0.068 * bw).min(0.22 * half_r).max(1.0);
            let in_l = max_in_l * (raw_in_l / max_in_l).tanh();
            let in_r = max_in_r * (raw_in_r / max_in_r).tanh();

            inward_left[k] = in_l;
            inward_right[k] = in_r;
            if in_l.abs() > 0.05 || in_r.abs() > 0.05 {
                any_nonzero = true;
            }
        }

        let mut any_nonzero = any_nonzero || fluency_left.active || fluency_right.active;
        // Unified saturated chin-tip vertical projection (`chin_len`, `dianxiaba`, `chin_sharp`).
        let raw_chin_dy = cl_amp + dxb_amp + cs_t * 0.014 * fh;
        let max_chin_dy = (0.044 * fh).max(1.0);
        let chin_dy = max_chin_dy * (raw_chin_dy / max_chin_dy).tanh();
        if chin_dy.abs() > 0.05 {
            any_nonzero = true;
        }
        if !any_nonzero {
            return None;
        }

        // Four-pass binomial smoothing across the 33 knots guarantees a C² silky contour profile.
        smooth_arr(&mut inward_left, 4);
        smooth_arr(&mut inward_right, 4);

        // Compute conservative source-pixel bounding box for fast spatial culling.
        let pad_x = 0.85 * bw;
        let pad_y = 0.55 * fh;
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for pt in [
            [origin[0] - ex[0] * pad_x + ey[0] * (ly_min - pad_y), origin[1] - ex[1] * pad_x + ey[1] * (ly_min - pad_y)],
            [origin[0] + ex[0] * pad_x + ey[0] * (ly_min - pad_y), origin[1] + ex[1] * pad_x + ey[1] * (ly_min - pad_y)],
            [origin[0] - ex[0] * pad_x + ey[0] * (ly_max + pad_y), origin[1] - ex[1] * pad_x + ey[1] * (ly_max + pad_y)],
            [origin[0] + ex[0] * pad_x + ey[0] * (ly_max + pad_y), origin[1] + ex[1] * pad_x + ey[1] * (ly_max + pad_y)],
        ] {
            x0 = x0.min(pt[0]);
            y0 = y0.min(pt[1]);
            x1 = x1.max(pt[0]);
            y1 = y1.max(pt[1]);
        }

        let fluency_grid = (fluency_left.active || fluency_right.active)
            .then(|| FluencyGrid::build(&fluency_left, &fluency_right, bw, fh, ly_min, ly_max));

        Some(Self {
            origin,
            ex,
            ey,
            bw,
            fh,
            ly_min,
            ly_max,
            bounds: [x0, y0, x1, y1],
            x_left,
            x_right,
            inward_left,
            inward_right,
            dy_left,
            dy_right,
            chin_pt: lm[0],
            chin_dy,
            fluency_grid,
            prot_ellipses: [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
        })
    }

    #[inline]
    fn fallback_eye_keep(&self, sx: f32, sy: f32) -> f32 {
        let [cx, cy, rx, ry] = self.prot_ellipses[0];
        if rx <= 1.0 || ry <= 1.0 {
            return 1.0;
        }
        let min_r = (0.06 * self.bw).max(8.0);
        let rx = rx.max(min_r);
        let ry = ry.max(min_r);
        let dx = sx - cx;
        let dy = sy - cy;
        let lx = dx * self.ex[0] + dy * self.ex[1];
        let ly = dx * self.ey[0] + dy * self.ey[1];
        let u = lx / rx;
        let v = ly / ry;
        let d2 = u * u + v * v;
        let t = ((d2 - 0.88) / (1.85 - 0.88)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    #[inline]
    fn fallback_organ_keep(&self, sx: f32, sy: f32) -> f32 {
        let mut keep = 1.0f32;
        let min_r = (0.06 * self.bw).max(8.0);
        for &[cx, cy, rx, ry] in &self.prot_ellipses {
            if rx <= 1.0 || ry <= 1.0 {
                continue;
            }
            let rx = rx.max(min_r);
            let ry = ry.max(min_r);
            let dx = sx - cx;
            let dy = sy - cy;
            let lx = dx * self.ex[0] + dy * self.ex[1];
            let ly = dx * self.ey[0] + dy * self.ey[1];
            let u = lx / rx;
            let v = ly / ry;
            let d2 = u * u + v * v;
            let t = ((d2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
            keep *= t * t * (3.0 - 2.0 * t);
        }
        keep
    }

    /// Evaluate smooth backward contour displacement `(dx, dy)` in source pixels.
    #[inline]
    fn eval(&self, sx: f32, sy: f32, guard: Option<&SemanticWarpGuard>, fx: f32, fy: f32, fscale_x: f32, fscale_y: f32) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let rx_o = sx - self.origin[0];
        let ry_o = sy - self.origin[1];
        let lx = rx_o * self.ex[0] + ry_o * self.ex[1];
        let ly = rx_o * self.ey[0] + ry_o * self.ey[1];

        let mut d_local_x = 0.0f32;
        let mut d_local_y = 0.0f32;

        // Vertical envelope across [ly_min - margin, ly_max + margin]
        let y_span = (self.ly_max - self.ly_min).max(1.0);
        let y_margin = 0.16 * self.fh;
        if ly >= self.ly_min - y_margin && ly <= self.ly_max + y_margin {
            let v_env = if ly < self.ly_min {
                smoothstep(self.ly_min - y_margin, self.ly_min, ly)
            } else if ly > self.ly_max {
                smoothstep(self.ly_max + y_margin, self.ly_max, ly)
            } else {
                1.0
            };
            let t = ((ly - self.ly_min) / y_span).clamp(0.0, 1.0);
            let kf = t * (CONTOUR_KNOTS - 1) as f32;
            let k0 = (kf.floor() as usize).min(CONTOUR_KNOTS - 2);
            let frac = kf - k0 as f32;
            let lerp = |a: &[f32; CONTOUR_KNOTS]| a[k0] + (a[k0 + 1] - a[k0]) * frac;

            let xl = lerp(&self.x_left);
            let xr = lerp(&self.x_right);
            let in_l = lerp(&self.inward_left);
            let in_r = lerp(&self.inward_right);
            let dy_l = lerp(&self.dy_left);
            let dy_r = lerp(&self.dy_right);
            // Per-side anatomical span so a turned-away far side on a 3/4 profile never
            // shrinks the falloff radius of the visible near cheek.
            let span_l = (-xl).max(0.28 * self.bw);
            let span_r = xr.max(0.28 * self.bw);

            // Asymmetric radial falloff around each contour edge:
            //   - inside cheek (`dist_in >= 0`): tighter decay (`0.34 -> 0.62`) near upper temples
            //     when filling outward so temple expansion never pulls the outer eye corners.
            //   - outside jaw  (`dist_in < 0`):  tight decay (`0.36 * span`) when slimming inward,
            //     widened to `0.52 * span` when filling outward (`inward < 0`) to prevent edge burrs!
            let eval_side = |x_edge: f32, side_sign: f32, side_span: f32, inward: f32, dy_s: f32| -> (f32, f32) {
                if inward.abs() < 1e-4 && dy_s.abs() < 1e-4 {
                    return (0.0, 0.0);
                }
                let dist_in = side_sign * (lx - x_edge);
                let in_frac = if inward < 0.0 {
                    0.34 + 0.28 * smoothstep(0.06, 0.28, t)
                } else {
                    0.62
                };
                let out_frac = if inward < 0.0 { 0.52 } else { 0.36 };
                let w = if dist_in >= 0.0 {
                    let u = (dist_in / (in_frac * side_span)).clamp(0.0, 1.0);
                    let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
                    c * c
                } else {
                    let u = (-dist_in / (out_frac * side_span)).clamp(0.0, 1.0);
                    let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
                    c * c
                } * v_env;
                (-side_sign * inward * w, -dy_s * w)
            };

            let (dlx, dly) = eval_side(xl, 1.0, span_l, in_l, dy_l);
            let (drx, dry) = eval_side(xr, -1.0, span_r, in_r, dy_r);
            d_local_x += dlx + drx;
            d_local_y += dly + dry;
        }

        // Broad smooth chin-tip vertical arch (`chin_len`, `dianxiaba`, `chin_sharp`),
        // tapered cleanly below the lower lip so the mouth stays untouched and the chin projects
        // gracefully without forming a narrow triangular nub.
        if self.chin_dy.abs() > 0.05 {
            let cdx = sx - self.chin_pt[0];
            let cdy = sy - self.chin_pt[1];
            let clx = cdx * self.ex[0] + cdy * self.ex[1];
            let cly = cdx * self.ey[0] + cdy * self.ey[1];
            let u = clx / (0.52 * self.bw);
            let v = cly / (0.30 * self.fh);
            let r2 = u * u + v * v;
            if r2 < 1.0 {
                let lip_fade = smoothstep(-0.22 * self.fh, -0.04 * self.fh, cly);
                let e = 1.0 - r2;
                let w = e * e * lip_fade;
                d_local_y -= self.chin_dy * w;
            }
        }

        let mut f_local_x = 0.0f32;
        let mut f_local_y = 0.0f32;
        if let Some(fg) = &self.fluency_grid {
            let (fx_l, fy_l) = fg.sample(lx, ly);
            f_local_x = fx_l;
            f_local_y = fy_l;
        }
        if let Some(g) = guard {
            if f_local_x.abs() > 1e-4 || f_local_y.abs() > 1e-4 {
                let solid_keep = 1.0 - g.solid_occ_at(fx, fy);
                let pure_hair = g.hair_at(fx, fy) * (1.0 - (g.face_skin_at(fx, fy) * 1.8).clamp(0.0, 1.0));
                let hair_keep = 1.0 - 0.85 * smoothstep(0.28, 0.76, pure_hair);
                let fk = solid_keep * hair_keep;
                f_local_x *= fk;
                f_local_y *= fk;
            }
        }
        d_local_x += f_local_x;
        d_local_y += f_local_y;

        if d_local_x.abs() < 1e-4 && d_local_y.abs() < 1e-4 {
            return (0.0, 0.0);
        }

        let mut dx = self.ex[0] * d_local_x + self.ey[0] * d_local_y;
        let mut dy = self.ex[1] * d_local_x + self.ey[1] * d_local_y;

        // Pixel-accurate semantic protection (background/hair damping + two-sided organ & eye-socket lock)
        if let Some(g) = guard {
            let allow_bg = g.contour_at(fx, fy);
            let lock_dst = g.organ_lock_at(fx, fy);
            let eye_dst = self.fallback_eye_keep(sx, sy);
            let keep_dst = allow_bg * (1.0 - lock_dst) * eye_dst * (1.0 - g.solid_occ_at(fx, fy));
            let src_fx = fx + dx * keep_dst * fscale_x;
            let src_fy = fy + dy * keep_dst * fscale_y;
            let lock_src = g.organ_lock_at(src_fx, src_fy);
            let eye_src = self.fallback_eye_keep(sx + dx * keep_dst, sy + dy * keep_dst);
            let keep = keep_dst * (1.0 - lock_src) * eye_src * (1.0 - g.solid_occ_at(src_fx, src_fy));
            dx *= keep;
            dy *= keep;
        } else {
            let k_dst = self.fallback_organ_keep(sx, sy);
            let k_src = self.fallback_organ_keep(sx + dx * k_dst, sy + dy * k_dst);
            let k = k_dst * k_src;
            dx *= k;
            dy *= k;
        }
        (dx, dy)
    }
}

/// 27-ray semantic cranial arch & dome field for `hairline` and `hair_crown`.
///
/// Ray-casts the semantic hair and face-skin maps across 27 angular rays spanning from left temple
/// over the top of the head to right temple so:
///   - `hairline` smoothly lowers/raises the forehead hairline arch while pinning eyebrows and
///     background at 0.0 px displacement (eliminating straight-line background warping);
///   - `hair_crown` expands the upper hair silhouette along a wide double-shoulder U-shaped dome
///     (peaking gently at the left/right crown shoulders rather than forming a pointy peak) while
///     locking forehead skin and distant background cleanly.
struct CranialArchField {
    center: [f32; 2],
    ex: [f32; 2],
    ey: [f32; 2],
    bw: f32,
    fh: f32,
    hl_t: f32,
    hc_t: f32,
    hv_l: f32,
    hv_r: f32,
    r_brow: [f32; CRANIAL_RAYS],
    r_hl: [f32; CRANIAL_RAYS],
    r_cr: [f32; CRANIAL_RAYS],
    bounds: [f32; 4],
}

/// Smooth bell-shaped 27-ray forehead hairline arch profile (zero at temples, broad across forehead).
const HL_ARCH_FACTORS: [f32; CRANIAL_RAYS] = [
    0.000, 0.000, 0.020, 0.030, 0.060, 0.110, 0.210, 0.270, 0.330, 0.390, 0.450, 0.460, 0.470,
    0.471, 0.470, 0.460, 0.450, 0.390, 0.330, 0.270, 0.210, 0.110, 0.060, 0.030, 0.020, 0.000,
    0.000,
];

/// Broad U-shaped double-shoulder cranial dome profile (fuller on upper crown sides to avoid pointy peaks).
const CROWN_DOME_FACTORS: [f32; CRANIAL_RAYS] = [
    0.000, 0.360, 0.470, 0.500, 0.650, 0.740, 0.790, 0.800, 0.800, 0.800, 0.770, 0.750, 0.720,
    0.700, 0.720, 0.750, 0.770, 0.800, 0.800, 0.800, 0.790, 0.740, 0.650, 0.500, 0.470, 0.360,
    0.000,
];

/// Lateral hair-volume profile matching Type=2006: peaks along left/right side hair and tapers to
/// zero across the top crown center (`k=11..15`) so hair volume broadens/tightens sides cleanly.
const HAIR_VOLUME_FACTORS: [f32; CRANIAL_RAYS] = [
    0.920, 0.980, 1.000, 0.960, 0.860, 0.720, 0.560, 0.400, 0.240, 0.120, 0.040, 0.000, 0.000,
    0.000, 0.000, 0.000, 0.040, 0.120, 0.240, 0.400, 0.560, 0.720, 0.860, 0.960, 1.000, 0.980,
    0.920,
];

impl CranialArchField {
    fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        sw: f32,
        sh: f32,
    ) -> Option<Self> {
        let hl_t = (p.hairline / 100.0).clamp(-1.0, 1.0);
        let hc_t = (p.hair_crown / 100.0).clamp(-1.0, 1.0);
        let hv_l = ((p.hair_volume + p.hair_volume_left) / 100.0).clamp(-1.0, 1.0);
        let hv_r = ((p.hair_volume + p.hair_volume_right) / 100.0).clamp(-1.0, 1.0);
        if hl_t.abs() <= 1e-4 && hc_t.abs() <= 1e-4 && hv_l.abs() <= 1e-4 && hv_r.abs() <= 1e-4 {
            return None;
        }
        let lm = &face.landmarks;
        if lm.len() != 106 {
            return None;
        }
        let ex = frame.ex;
        let ey = frame.ey;
        let bw = frame.bw.max(8.0);
        let fh = frame.fh.max(8.0);
        let eye_mid = [
            0.5 * (frame.le[0] + frame.re[0]),
            0.5 * (frame.le[1] + frame.re[1]),
        ];
        let center = [
            0.55 * eye_mid[0] + 0.45 * lm[73][0],
            0.55 * eye_mid[1] + 0.45 * lm[73][1],
        ];

        let mut r_brow = [0.0f32; CRANIAL_RAYS];
        let mut r_hl = [0.0f32; CRANIAL_RAYS];
        let mut r_cr = [0.0f32; CRANIAL_RAYS];

        let fscale_x = guard.map_or(1.0, |g| g.w as f32 / sw.max(1.0));
        let fscale_y = guard.map_or(1.0, |g| g.h as f32 / sh.max(1.0));

        for k in 0..CRANIAL_RAYS {
            // Sweep from left temple (phi = pi) across top crown (phi = pi/2) to right temple (phi = 0)
            let frac = k as f32 / (CRANIAL_RAYS - 1) as f32;
            let phi = std::f32::consts::PI * (1.0 - frac);
            let ca = phi.cos();
            let sa = phi.sin();
            // Ray direction in image coordinates: +ca * ex - sa * ey (since ey points downward)
            let dir_x = ca * ex[0] - sa * ey[0];
            let dir_y = ca * ex[1] - sa * ey[1];

            let rb = (ca / (0.48 * bw)).hypot(sa / (0.28 * fh)).recip();
            let rhl_def = (ca / (0.56 * bw)).hypot(sa / (0.62 * fh)).recip();
            let rcr_def = (ca / (0.70 * bw)).hypot(sa / (0.94 * fh)).recip();

            r_brow[k] = rb;
            r_hl[k] = rhl_def;
            r_cr[k] = rcr_def;

            if let Some(g) = guard {
                let mut r_skin_end = 0.0f32;
                let mut r_hair_start = 0.0f32;
                let mut r_hair_end = 0.0f32;
                let r_max = (1.68 * fh).max(1.35 * bw);
                let step = (0.022 * fh).max(2.0);
                let mut r = rb;
                while r <= r_max {
                    let sx = center[0] + dir_x * r;
                    let sy = center[1] + dir_y * r;
                    if sx < 0.0 || sx >= sw || sy < 0.0 || sy >= sh {
                        break;
                    }
                    let fx = (sx + 0.5) * fscale_x - 0.5;
                    let fy = (sy + 0.5) * fscale_y - 0.5;
                    let fcore = g.face_core_lock_at(fx, fy);
                    let hair = g.hair_at(fx, fy);
                    if fcore > 0.35 && r < 0.95 * fh {
                        r_skin_end = r;
                    }
                    if hair > 0.35 {
                        if r_hair_start <= 0.0 {
                            r_hair_start = r;
                        }
                        r_hair_end = r;
                    }
                    r += step;
                }
                let det_hl = if r_skin_end > rb + 0.10 * fh && r_hair_start > rb + 0.08 * fh {
                    0.5 * (r_skin_end + r_hair_start)
                } else if r_skin_end > rb + 0.12 * fh {
                    r_skin_end
                } else if r_hair_start > rb + 0.10 * fh && r_hair_start < 0.85 * fh {
                    r_hair_start
                } else {
                    rhl_def
                };
                let clamped_hl = det_hl.clamp(rb + 0.12 * fh, (0.86 * fh).max(rhl_def * 1.18));
                r_hl[k] = 0.68 * clamped_hl + 0.32 * rhl_def;

                if r_hair_end > r_hl[k] + 0.08 * fh {
                    let clamped_cr = r_hair_end.clamp(r_hl[k] + 0.14 * fh, (1.55 * fh).max(rcr_def * 1.35));
                    r_cr[k] = 0.82 * clamped_cr + 0.18 * rcr_def;
                } else {
                    r_cr[k] = rcr_def.max(r_hl[k] + 0.18 * fh);
                }
            }
        }

        // Four-pass binomial smoothing guarantees a C² smooth arch & crown silhouette.
        let smooth_27 = |arr: &mut [f32; CRANIAL_RAYS]| {
            for _ in 0..4 {
                let prev = *arr;
                for k in 1..(CRANIAL_RAYS - 1) {
                    arr[k] = 0.25 * prev[k - 1] + 0.50 * prev[k] + 0.25 * prev[k + 1];
                }
            }
        };
        smooth_27(&mut r_hl);
        smooth_27(&mut r_cr);

        let max_r = r_cr
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            + 0.45 * fh;
        let has_vol = hv_l.abs() > 1e-4 || hv_r.abs() > 1e-4;
        let bounds = [
            center[0] - max_r,
            center[1] - max_r,
            center[0] + max_r,
            center[1] + if has_vol { max_r * 1.15 } else { max_r * 0.45 },
        ];
        Some(Self {
            center,
            ex,
            ey,
            bw,
            fh,
            hl_t,
            hc_t,
            hv_l,
            hv_r,
            r_brow,
            r_hl,
            r_cr,
            bounds,
        })
    }

    #[inline]
    fn eval(
        &self,
        sx: f32,
        sy: f32,
        guard: Option<&SemanticWarpGuard>,
        fx: f32,
        fy: f32,
        fscale_x: f32,
        fscale_y: f32,
    ) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let rx = sx - self.center[0];
        let ry = sy - self.center[1];
        let lx = rx * self.ex[0] + ry * self.ex[1];
        let ly = rx * self.ey[0] + ry * self.ey[1];
        let mut out_dx = 0.0f32;
        let mut out_dy = 0.0f32;

        // 3. Lateral hair volume (`hair_volume` / L / R): smooth outward/inward expansion along
        //    the side-hair silhouette beside cheeks & temples while locking face skin at 0.0 px.
        let hv_side = if lx < 0.0 { self.hv_l } else { self.hv_r };
        if hv_side.abs() > 1e-4 && ly >= -0.35 * self.fh && ly <= 1.05 * self.fh {
            let side_sign = if lx < 0.0 { -1.0f32 } else { 1.0f32 };
            let abs_lx = lx.abs();
            let r_face = 0.48 * self.bw;
            let r_hair = if lx < 0.0 { self.r_cr[0] } else { self.r_cr[CRANIAL_RAYS - 1] }
                .max(r_face + 0.16 * self.bw);
            let w_v = smoothstep(-0.35 * self.fh, 0.05 * self.fh, ly)
                * (1.0 - smoothstep(0.68 * self.fh, 1.05 * self.fh, ly));
            let amp = hv_side * (0.145 * r_hair) * w_v;
            let abs_amp = amp.abs();
            if abs_amp > 1e-4 && abs_lx > r_face {
                let r_peak = r_hair + 0.28 * amp.max(0.0);
                let r_zero = r_hair + (0.28 * self.bw).max(abs_amp * 2.4);
                if abs_lx < r_zero {
                    let w_rad = if abs_lx <= r_peak {
                        let u = ((abs_lx - r_face) / (r_peak - r_face).max(6.0)).clamp(0.0, 1.0);
                        u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                    } else {
                        let u = ((abs_lx - r_peak) / (r_zero - r_peak).max(6.0)).clamp(0.0, 1.0);
                        1.0 - u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                    };
                    // Positive `hv_side` expands hair outward (`+side_sign * ex`), so backward shifts inward (`-side_sign`).
                    let mut shift_x = -side_sign * amp * w_rad;
                    if let Some(g) = guard {
                        let fcore_dst = g.face_core_lock_at(fx, fy);
                        let keep_dst = 1.0 - fcore_dst;
                        let sfx = fx + self.ex[0] * shift_x * keep_dst * fscale_x;
                        let sfy = fy + self.ex[1] * shift_x * keep_dst * fscale_y;
                        let fcore_src = g.face_core_lock_at(sfx, sfy);
                        shift_x *= keep_dst * (1.0 - fcore_src);
                    }
                    out_dx += self.ex[0] * shift_x;
                    out_dy += self.ex[1] * shift_x;
                }
            }
        }

        // Upper cranial hemisphere ops (`hairline`, `hair_crown`, upper-lateral `hair_volume`).
        if ly > 0.08 * self.fh {
            return (out_dx, out_dy);
        }
        let dist = lx.hypot(ly);
        if dist < 4.0 {
            return (out_dx, out_dy);
        }
        let phi = (-ly).atan2(lx).clamp(0.0, std::f32::consts::PI);
        let kf = (1.0 - phi / std::f32::consts::PI) * (CRANIAL_RAYS - 1) as f32;
        let k0 = (kf.floor() as usize).min(CRANIAL_RAYS - 2);
        let frac = kf - k0 as f32;
        let lerp_k = |a: &[f32; CRANIAL_RAYS]| a[k0] + (a[k0 + 1] - a[k0]) * frac;

        let rb = lerp_k(&self.r_brow);
        let rh = lerp_k(&self.r_hl);
        let rc = lerp_k(&self.r_cr);
        let ux = rx / dist;
        let uy = ry / dist;
        let upper_fade = smoothstep(0.08 * self.fh, -0.06 * self.fh, ly);

        let mut dr_back = 0.0f32;

        // 1. Hairline arch (`hairline`, + lowers hairline toward brows, - raises hairline).
        if self.hl_t.abs() > 1e-4 && dist > rb {
            let hl_f = lerp_k(&HL_ARCH_FACTORS);
            let r_outer = rc.max(rh + 0.28 * self.fh);
            if hl_f > 1e-4 && dist < r_outer {
                let w_rad = if dist <= rh {
                    let u = ((dist - rb) / (rh - rb).max(4.0)).clamp(0.0, 1.0);
                    0.5 * (1.0 - (std::f32::consts::PI * u).cos())
                } else {
                    let u = ((dist - rh) / (r_outer - rh).max(4.0)).clamp(0.0, 1.0);
                    let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
                    c * c
                };
                // Positive `hl_t` lowers hairline inward (-u), so backward lookup shifts outward (+u).
                let mut shift = self.hl_t * (0.30 * rh) * hl_f * w_rad * upper_fade;
                if let Some(g) = guard {
                    let allow = g.head_allow_at(fx, fy) * (1.0 - g.organ_lock_at(fx, fy));
                    shift *= allow;
                }
                dr_back += shift;
            }
        }

        // 2. Cranial crown dome (`hair_crown`, + lifts & broadens hair crown in a U-shaped arch).
        if self.hc_t.abs() > 1e-4 {
            let r_in = rh.max(rb + 0.08 * self.fh);
            if dist > r_in {
                let cr_f = lerp_k(&CROWN_DOME_FACTORS);
                let kt = (13.0 - (kf - 13.0).abs()) / 13.0;
                let w_ang = if kt > 0.5 { 0.5 + 0.5 * (kt - 0.5) } else { kt.max(0.0) };
                let amp = self.hc_t * (0.148 * rc) * cr_f * w_ang * upper_fade;
                let abs_amp = amp.abs();
                if abs_amp > 1e-4 {
                    let r_peak = rc + 0.30 * amp.max(0.0);
                    let r_zero = rc + (0.28 * self.fh).max(abs_amp * 2.5);
                    if dist < r_zero {
                        let w_rad = if dist <= r_peak {
                            let u = ((dist - r_in) / (r_peak - r_in).max(6.0)).clamp(0.0, 1.0);
                            u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        } else {
                            let u = ((dist - r_peak) / (r_zero - r_peak).max(6.0)).clamp(0.0, 1.0);
                            1.0 - u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        };
                        // Positive `hc_t` expands crown outward (+u), so backward lookup pulls inward (-u).
                        let mut shift_c = -amp * w_rad;
                        if let Some(g) = guard {
                            let fcore_dst = g.face_core_lock_at(fx, fy);
                            let keep_dst = 1.0 - fcore_dst;
                            let sfx = fx + ux * shift_c * keep_dst * fscale_x;
                            let sfy = fy + uy * shift_c * keep_dst * fscale_y;
                            let fcore_src = g.face_core_lock_at(sfx, sfy);
                            // Lock forehead skin on both dst and src so forehead never stretches upward.
                            shift_c *= keep_dst * (1.0 - fcore_src);
                        }
                        dr_back += shift_c;
                    }
                }
            }
        }

        // 2b. Upper-lateral hair volume dome (`hair_volume` L/R on temple-shoulder arc, 0 at crown center).
        if hv_side.abs() > 1e-4 {
            let r_in = rh.max(rb + 0.08 * self.fh);
            if dist > r_in {
                let hv_f = lerp_k(&HAIR_VOLUME_FACTORS);
                let amp = hv_side * (0.135 * rc) * hv_f * upper_fade;
                let abs_amp = amp.abs();
                if abs_amp > 1e-4 {
                    let r_peak = rc + 0.28 * amp.max(0.0);
                    let r_zero = rc + (0.28 * self.fh).max(abs_amp * 2.4);
                    if dist < r_zero {
                        let w_rad = if dist <= r_peak {
                            let u = ((dist - r_in) / (r_peak - r_in).max(6.0)).clamp(0.0, 1.0);
                            u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        } else {
                            let u = ((dist - r_peak) / (r_zero - r_peak).max(6.0)).clamp(0.0, 1.0);
                            1.0 - u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        };
                        let mut shift_v = -amp * w_rad;
                        if let Some(g) = guard {
                            let fcore_dst = g.face_core_lock_at(fx, fy);
                            let keep_dst = 1.0 - fcore_dst;
                            let sfx = fx + ux * shift_v * keep_dst * fscale_x;
                            let sfy = fy + uy * shift_v * keep_dst * fscale_y;
                            let fcore_src = g.face_core_lock_at(sfx, sfy);
                            shift_v *= keep_dst * (1.0 - fcore_src);
                        }
                        dr_back += shift_v;
                    }
                }
            }
        }

        if dr_back.abs() >= 1e-4 {
            out_dx += ux * dr_back;
            out_dy += uy * dr_back;
        }
        (out_dx, out_dy)
    }
}

/// Regularized 2D Thin-Plate Spline (TPS) facial symmetry warp (`sym_liquify`).
///
/// Harmonizes bilateral eyes, eyebrows, nose wings/tip, mouth corners, and outer jawline across
/// the face symmetry axis while anchoring an outer boundary ring at zero displacement and gating
/// with `SemanticWarpGuard` so background and clothing remain strictly fixed.
struct TpsSymmetryField {
    origin: [f32; 2],
    ex: [f32; 2],
    ey: [f32; 2],
    bw: f32,
    bounds: [f32; 4],
    /// Pre-sampled raw `(dlx, dly)` normalized TPS displacement grid over `nx in [-1.32, 1.32]`,
    /// `ny in [-1.56, 1.56]`, replacing 50 `ln()` calls per pixel with bilinear lookup while keeping
    /// semantic `small_face_at` / `teeth_lock_at` pixel-exact.
    nx_min: f32,
    ny_min: f32,
    inv_dx: f32,
    inv_dy: f32,
    gw: usize,
    gh: usize,
    raw_xy: Vec<f32>,
}

impl TpsSymmetryField {
    #[inline]
    fn tps_kernel(r2: f32) -> f32 {
        if r2 <= 1e-10 {
            0.0
        } else {
            r2 * (r2 + 1e-10).ln()
        }
    }

    fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
        for col in 0..n {
            let mut piv = col;
            let mut best = a[col * n + col].abs();
            for row in (col + 1)..n {
                let v = a[row * n + col].abs();
                if v > best {
                    best = v;
                    piv = row;
                }
            }
            if best < 1e-11 {
                return None;
            }
            if piv != col {
                for j in col..n {
                    a.swap(col * n + j, piv * n + j);
                }
                b.swap(col, piv);
            }
            let diag = a[col * n + col];
            for row in (col + 1)..n {
                let f = a[row * n + col] / diag;
                if f.abs() < 1e-15 {
                    continue;
                }
                for j in col..n {
                    a[row * n + j] -= f * a[col * n + j];
                }
                b[row] -= f * b[col];
            }
        }
        let mut x = vec![0.0f64; n];
        for row in (0..n).rev() {
            let mut sum = b[row];
            for j in (row + 1)..n {
                sum -= a[row * n + j] * x[j];
            }
            x[row] = sum / a[row * n + row];
            if !x[row].is_finite() {
                return None;
            }
        }
        Some(x)
    }

    fn build(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Option<Self> {
        let sym_raw = (p.sym_liquify / 100.0).clamp(0.0, 1.0);
        if sym_raw <= 1e-4 {
            return None;
        }
        let lm = &face.landmarks;
        if lm.len() != 106 {
            return None;
        }
        let bw = frame.bw.max(8.0);
        let fh = frame.fh.max(8.0);
        let eye_mid = [
            0.5 * (frame.le[0] + frame.re[0]),
            0.5 * (frame.le[1] + frame.re[1]),
        ];
        // Fit robust weighted facial midline axis via 2D PCA through midline anatomy so vertically
        // uneven eyes level cleanly without tilting the nose, mouth, or chin.
        let mid_pts = [
            (eye_mid, 1.2f32),
            (lm[72], 1.3),
            (lm[73], 1.5),
            (lm[74], 1.5),
            (lm[86], 1.4),
            (frame.mouth_center, 1.3),
            (lm[0], 1.1),
        ];
        let mut wsum = 0.0f32;
        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        for &(pt, w) in &mid_pts {
            mx += pt[0] * w;
            my += pt[1] * w;
            wsum += w;
        }
        let origin = [mx / wsum, my / wsum];
        let mut sxx = 0.0f32;
        let mut sxy = 0.0f32;
        let mut syy = 0.0f32;
        for &(pt, w) in &mid_pts {
            let dx = pt[0] - origin[0];
            let dy = pt[1] - origin[1];
            sxx += w * dx * dx;
            sxy += w * dx * dy;
            syy += w * dy * dy;
        }
        let mut ey = frame.ey;
        let trace = sxx + syy;
        let diff = sxx - syy;
        let disc = (diff * diff + 4.0 * sxy * sxy).sqrt();
        let lambda = 0.5 * (trace + disc);
        let vx = sxy;
        let vy = lambda - sxx;
        let vlen = vx.hypot(vy);
        if vlen > 1e-4 {
            let mut cand = [vx / vlen, vy / vlen];
            if cand[0] * frame.ey[0] + cand[1] * frame.ey[1] < 0.0 {
                cand = [-cand[0], -cand[1]];
            }
            // Only adopt PCA axis if reasonably aligned with head vertical (< 25 deg deviation)
            if cand[0] * frame.ey[0] + cand[1] * frame.ey[1] > 0.90 {
                ey = cand;
            }
        }
        let ex = [ey[1], -ey[0]];
        let to_norm = |pt: [f32; 2]| -> [f32; 2] {
            let dx = pt[0] - origin[0];
            let dy = pt[1] - origin[1];
            [(dx * ex[0] + dy * ex[1]) / bw, (dx * ey[0] + dy * ey[1]) / bw]
        };

        // Tight frontal yaw gate so 3/4 profiles smoothly attenuate to near-zero (never flattening turned faces).
        let l_span = -to_norm(lm[13])[0];
        let r_span = to_norm(lm[29])[0];
        let yaw_asym = ((l_span - r_span) / (l_span + r_span).max(0.1)).abs();
        let yaw_keep = smoothstep(0.28, 0.08, yaw_asym);
        let alpha = sym_raw * 0.72 * yaw_keep;
        if alpha <= 1e-4 {
            return None;
        }

        let mut ctrl: Vec<[f32; 2]> = Vec::with_capacity(44);
        let mut disp: Vec<[f32; 2]> = Vec::with_capacity(44);
        let cap = 0.085f32; // Max shift 8.5% of face width per anchor

        let add_pair = |ctrl: &mut Vec<[f32; 2]>, disp: &mut Vec<[f32; 2]>, pl: [f32; 2], pr: [f32; 2], weight: f32| {
            let nl = to_norm(pl);
            let nr = to_norm(pr);
            let avg_x = 0.5 * ((-nl[0]) + nr[0]);
            let avg_y = 0.5 * (nl[1] + nr[1]);
            let s = alpha * weight;
            let dlx = ((-avg_x) - nl[0]) * s;
            let dly = (avg_y - nl[1]) * s;
            let drx = (avg_x - nr[0]) * s;
            let dry = (avg_y - nr[1]) * s;
            // Forward destination `q = p + d`; backward map at `q` samples `p = q - d`.
            let dl = [dlx.clamp(-cap, cap), dly.clamp(-cap, cap)];
            let dr = [drx.clamp(-cap, cap), dry.clamp(-cap, cap)];
            ctrl.push([nl[0] + dl[0], nl[1] + dl[1]]);
            disp.push([-dl[0], -dl[1]]);
            ctrl.push([nr[0] + dr[0], nr[1] + dr[1]]);
            disp.push([-dr[0], -dr[1]]);
        };
        let add_axis = |ctrl: &mut Vec<[f32; 2]>, disp: &mut Vec<[f32; 2]>, pt: [f32; 2], weight: f32| {
            let n = to_norm(pt);
            let dx = (-n[0] * alpha * weight).clamp(-cap, cap);
            ctrl.push([n[0] + dx, n[1]]);
            disp.push([-dx, 0.0]);
        };

        // Bilateral inner organs (eyes + irises, brows, nose wings, mouth corners)
        add_pair(&mut ctrl, &mut disp, lm[35], lm[93], 0.90); // outer eye corners
        add_pair(&mut ctrl, &mut disp, lm[39], lm[89], 0.85); // inner eye corners
        add_pair(&mut ctrl, &mut disp, lm[40], lm[94], 0.85); // upper eyelids
        add_pair(&mut ctrl, &mut disp, lm[33], lm[87], 0.85); // lower eyelids
        add_pair(&mut ctrl, &mut disp, lm[38], lm[88], 0.85); // iris/pupil centers
        add_pair(&mut ctrl, &mut disp, lm[43], lm[101], 0.85); // brow outer tails
        add_pair(
            &mut ctrl,
            &mut disp,
            [0.5 * (lm[45][0] + lm[49][0]), 0.5 * (lm[45][1] + lm[49][1])],
            [0.5 * (lm[99][0] + lm[104][0]), 0.5 * (lm[99][1] + lm[104][1])],
            0.85,
        ); // brow peaks
        add_pair(&mut ctrl, &mut disp, lm[46], lm[97], 0.80); // brow inner heads
        add_pair(&mut ctrl, &mut disp, lm[77], lm[83], 0.90); // nose wings
        add_pair(&mut ctrl, &mut disp, lm[52], lm[61], 0.95); // mouth corners
        // Midline anchors (nose tip, upper lip Cupid's bow center, lower lip center, chin tip)
        add_axis(&mut ctrl, &mut disp, lm[86], 0.85);
        add_axis(&mut ctrl, &mut disp, lm[71], 0.80);
        add_axis(&mut ctrl, &mut disp, lm[53], 0.85);
        add_axis(&mut ctrl, &mut disp, lm[0], 0.90);
        // Bilateral outer contour (temples, cheeks, jaw angles, lower chin)
        for &(il, ir) in &[(1usize, 17usize), (11, 27), (14, 30), (2, 18), (5, 21), (7, 23)] {
            add_pair(&mut ctrl, &mut disp, lm[il], lm[ir], 1.0);
        }

        // Skip TPS solve if face is already virtually symmetric.
        if disp.iter().all(|d| d[0].abs() < 1e-4 && d[1].abs() < 1e-4) {
            return None;
        }

        // 12 outer zero-displacement boundary ring anchors so deformation vanishes cleanly outside face.
        let ring_rx = 1.28f32;
        let ring_ry = (1.32 * fh / bw).max(1.28);
        for i in 0..12 {
            let ang = (i as f32 / 12.0) * std::f32::consts::TAU;
            ctrl.push([ring_rx * ang.cos(), ring_ry * ang.sin()]);
            disp.push([0.0, 0.0]);
        }

        let m = ctrl.len();
        let n = m + 3;
        let reg = 0.0045f64;
        let mut mat = vec![0.0f64; n * n];
        let mut bx = vec![0.0f64; n];
        let mut by = vec![0.0f64; n];
        for i in 0..m {
            mat[i * n + i] = reg;
            for j in (i + 1)..m {
                let dx = ctrl[i][0] - ctrl[j][0];
                let dy = ctrl[i][1] - ctrl[j][1];
                let k = Self::tps_kernel(dx * dx + dy * dy) as f64;
                mat[i * n + j] = k;
                mat[j * n + i] = k;
            }
            mat[i * n + m] = 1.0;
            mat[i * n + m + 1] = ctrl[i][0] as f64;
            mat[i * n + m + 2] = ctrl[i][1] as f64;
            mat[m * n + i] = 1.0;
            mat[(m + 1) * n + i] = ctrl[i][0] as f64;
            mat[(m + 2) * n + i] = ctrl[i][1] as f64;
            bx[i] = disp[i][0] as f64;
            by[i] = disp[i][1] as f64;
        }
        let sol_x = Self::solve_linear(mat.clone(), bx, n)?;
        let sol_y = Self::solve_linear(mat, by, n)?;

        let wx: Vec<f32> = sol_x.into_iter().map(|v| v as f32).collect();
        let wy: Vec<f32> = sol_y.into_iter().map(|v| v as f32).collect();
        let nx_min = -1.32f32;
        let nx_max = 1.32f32;
        let ny_min = -1.56f32;
        let ny_max = 1.56f32;
        let gw = (((nx_max - nx_min) * bw * 0.5).ceil() as usize + 1).clamp(32, 224);
        let gh = (((ny_max - ny_min) * bw * 0.5).ceil() as usize + 1).clamp(32, 256);
        let step_nx = (nx_max - nx_min) / (gw - 1) as f32;
        let step_ny = (ny_max - ny_min) / (gh - 1) as f32;
        let mut raw_xy = vec![0.0f32; gw * gh * 2];
        let n_threads = std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8));
        let rows_per = gh.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            let ctrl_ref = &ctrl;
            let wx_ref = &wx;
            let wy_ref = &wy;
            for (chunk_idx, chunk) in raw_xy.chunks_mut(rows_per * gw * 2).enumerate() {
                let y_start = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = chunk.len() / (gw * 2);
                    for local_y in 0..chunk_rows {
                        let ny = ny_min + (y_start + local_y) as f32 * step_ny;
                        let row_off = local_y * gw * 2;
                        for gx in 0..gw {
                            let nx = nx_min + gx as f32 * step_nx;
                            let r_env = nx.hypot(ny * 0.85);
                            let idx = row_off + gx * 2;
                            if r_env >= 1.32 {
                                chunk[idx] = 0.0;
                                chunk[idx + 1] = 0.0;
                                continue;
                            }
                            let mut dlx = wx_ref[m] + wx_ref[m + 1] * nx + wx_ref[m + 2] * ny;
                            let mut dly = wy_ref[m] + wy_ref[m + 1] * nx + wy_ref[m + 2] * ny;
                            for i in 0..m {
                                let dx = nx - ctrl_ref[i][0];
                                let dy = ny - ctrl_ref[i][1];
                                let k = Self::tps_kernel(dx * dx + dy * dy);
                                dlx += wx_ref[i] * k;
                                dly += wy_ref[i] * k;
                            }
                            let fade = smoothstep(1.32, 0.92, r_env);
                            chunk[idx] = dlx * bw * fade;
                            chunk[idx + 1] = dly * bw * fade;
                        }
                    }
                });
            }
        });

        let r_bound = bw.max(fh) * 1.45;
        Some(Self {
            origin,
            ex,
            ey,
            bw,
            bounds: [
                origin[0] - r_bound,
                origin[1] - r_bound,
                origin[0] + r_bound,
                origin[1] + r_bound,
            ],
            nx_min,
            ny_min,
            inv_dx: (gw - 1) as f32 / (nx_max - nx_min),
            inv_dy: (gh - 1) as f32 / (ny_max - ny_min),
            gw,
            gh,
            raw_xy,
        })
    }

    #[inline]
    fn eval(&self, sx: f32, sy: f32, guard: Option<&SemanticWarpGuard>, fx: f32, fy: f32) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let rx = sx - self.origin[0];
        let ry = sy - self.origin[1];
        let nx = (rx * self.ex[0] + ry * self.ex[1]) / self.bw;
        let ny = (rx * self.ey[0] + ry * self.ey[1]) / self.bw;
        let r_env = nx.hypot(ny * 0.85);
        if r_env >= 1.32 {
            return (0.0, 0.0);
        }
        let gx = ((nx - self.nx_min) * self.inv_dx).clamp(0.0, (self.gw - 1) as f32);
        let gy = ((ny - self.ny_min) * self.inv_dy).clamp(0.0, (self.gh - 1) as f32);
        let x0 = (gx.floor() as usize).min(self.gw - 2);
        let y0 = (gy.floor() as usize).min(self.gh - 2);
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;
        let i00 = (y0 * self.gw + x0) * 2;
        let i10 = (y0 * self.gw + x1) * 2;
        let i01 = (y1 * self.gw + x0) * 2;
        let i11 = (y1 * self.gw + x1) * 2;
        let dlx_t = self.raw_xy[i00] + (self.raw_xy[i10] - self.raw_xy[i00]) * tx;
        let dlx_b = self.raw_xy[i01] + (self.raw_xy[i11] - self.raw_xy[i01]) * tx;
        let dly_t = self.raw_xy[i00 + 1] + (self.raw_xy[i10 + 1] - self.raw_xy[i00 + 1]) * tx;
        let dly_b = self.raw_xy[i01 + 1] + (self.raw_xy[i11 + 1] - self.raw_xy[i01 + 1]) * tx;
        let dlx = dlx_t + (dlx_b - dlx_t) * ty;
        let dly = dly_t + (dly_b - dly_t) * ty;
        let mut dx = self.ex[0] * dlx + self.ey[0] * dly;
        let mut dy = self.ex[1] * dlx + self.ey[1] * dly;
        if let Some(g) = guard {
            let allow = g.small_face_at(fx, fy) * (1.0 - 0.70 * g.teeth_lock_at(fx, fy));
            dx *= allow;
            dy *= allow;
        }
        (dx, dy)
    }
}

/// Evaluate analytic Mode B ops (organ or body tables) for one point `(gx, gy)`.
/// Supports isotropic scale, directional push, local rigid rotation (`OP_ROTATE`),
/// anisotropic axis scale (`OP_ANISO_SCALE`), and two-sided semantic protection.
#[inline]
fn eval_mode_b_tables(
    tables: &[[[f32; 4]; 64]],
    gx: f32,
    gy: f32,
    sw: f32,
    sh: f32,
    guard: Option<&SemanticWarpGuard>,
    fscale_x: f32,
    fscale_y: f32,
) -> (f32, f32) {
    if tables.is_empty() {
        return (0.0, 0.0);
    }
    let min_ext = sw.min(sh).max(1.0);
    let mut px = gx;
    let mut py = gy;
    for table in tables {
        if table[0][0] >= -5.0 {
            continue;
        }
        let n_ops = (table[0][1].round() as usize).min(NATIVE_MAX_OPS);
        let raw_c = table[0][2];
        let raw_s = table[0][3];
        let rlen = raw_c.hypot(raw_s);
        let (c_dir, s_dir) = if rlen > 1e-4 {
            (raw_c / rlen, raw_s / rlen)
        } else {
            (1.0, 0.0)
        };
        let eval_keep = |qx: f32, qy: f32, mask_bits: u32| -> f32 {
            let mut raw = 1.0f32;
            for z in 0..3usize {
                if (mask_bits & (1u32 << z)) != 0 {
                    let row = table[1 + z];
                    let zcx = row[0] * sw;
                    let zcy = row[1] * sh;
                    let zrx = (row[2] * min_ext).max(1.0);
                    let zry = (row[3] * min_ext).max(1.0);
                    let zdx = qx - zcx;
                    let zdy = qy - zcy;
                    let zlx = zdx * c_dir + zdy * s_dir;
                    let zly = -zdx * s_dir + zdy * c_dir;
                    let zu = zlx / zrx;
                    let zv = zly / zry;
                    let zd2 = zu * zu + zv * zv;
                    let t = ((zd2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
                    raw *= t * t * (3.0 - 2.0 * t);
                }
            }
            let prot_str = if (mask_bits & 8) != 0 { 0.65 } else { 1.0 };
            let mut keep = 1.0 - prot_str * (1.0 - raw);
            if let Some(g) = guard {
                if (mask_bits & (PROTECT_SEM_TEETH | PROTECT_SEM_EYES | PROTECT_SEM_HEAD)) != 0 {
                    let fx = (qx + 0.5) * fscale_x - 0.5;
                    let fy = (qy + 0.5) * fscale_y - 0.5;
                    if (mask_bits & PROTECT_SEM_TEETH) != 0 {
                        keep *= 1.0 - 0.98 * g.teeth_lock_at(fx, fy);
                    }
                    if (mask_bits & PROTECT_SEM_EYES) != 0 {
                        keep *= 1.0 - 0.98 * g.eye_lock_at(fx, fy);
                    }
                    if (mask_bits & PROTECT_SEM_HEAD) != 0 {
                        keep *= g.small_face_at(fx, fy);
                    }
                }
            }
            keep
        };
        for op_idx in 0..n_ops {
            let r0 = table[NATIVE_HEADER_ROWS + op_idx * 2];
            let r1 = table[NATIVE_HEADER_ROWS + op_idx * 2 + 1];
            let kind = r0[0];
            if kind < 0.5 {
                continue;
            }
            let ocx = r0[1] * sw;
            let ocy = r0[2] * sh;
            let mask_bits = r0[3].round().max(0.0) as u32;
            let orx = (r1[0] * min_ext).max(1.0);
            let ory = (r1[1] * min_ext).max(1.0);
            let dxp = px - ocx;
            let dyp = py - ocy;
            let lx = dxp * c_dir + dyp * s_dir;
            let ly = -dxp * s_dir + dyp * c_dir;
            let u = lx / orx;
            let v = ly / ory;
            let r2 = u * u + v * v;
            if r2 >= 1.0 {
                continue;
            }
            let edge = (1.0 - r2).max(0.0);
            let (rdx, rdy) = if (kind - NATIVE_OP_SCALE).abs() < 0.5 {
                let s = r1[2].clamp(-0.25, 0.25);
                let scale_delta = -s * edge * edge;
                (dxp * scale_delta, dyp * scale_delta)
            } else if (kind - NATIVE_OP_ROTATE).abs() < 0.5 {
                let theta = r1[2].clamp(-0.22, 0.22);
                let ang = -theta * edge * edge;
                let (sa, ca) = ang.sin_cos();
                let rlx = lx * ca - ly * sa - lx;
                let rly = lx * sa + ly * ca - ly;
                (rlx * c_dir - rly * s_dir, rlx * s_dir + rly * c_dir)
            } else if (kind - NATIVE_OP_ANISO_SCALE).abs() < 0.5 {
                let sx = r1[2].clamp(-0.32, 0.32);
                let sy = r1[3].clamp(-0.32, 0.32);
                let dlx = -lx * sx * edge * edge;
                let dly = -ly * sy * edge * edge;
                (dlx * c_dir - dly * s_dir, dlx * s_dir + dly * c_dir)
            } else {
                let push_dx = r1[2] * min_ext;
                let push_dy = r1[3] * min_ext;
                let plx = push_dx * c_dir + push_dy * s_dir;
                let ply = -push_dx * s_dir + push_dy * c_dir;
                let du = (plx / orx).clamp(-0.40, 0.40);
                let dv = (ply / ory).clamp(-0.40, 0.40);
                let msq = (u - du) * (u - du) + (v - dv) * (v - dv);
                let ratio = edge / (msq + edge + 1e-6);
                let w_push = ratio * ratio;
                (-w_push * push_dx, -w_push * push_dy)
            };
            let w_dst = eval_keep(px, py, mask_bits);
            let w_src = eval_keep(px + rdx * w_dst, py + rdy * w_dst, mask_bits);
            let w_eff = w_dst * w_src;
            px += rdx * w_eff;
            py += rdy * w_eff;
        }
    }
    (px - gx, py - gy)
}

/// Build the unified dense backward displacement field for one photo and parameter state
/// at full production quality (`max_edge = 768`).
pub fn build_dense_warp_field(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
) -> Result<DenseWarpField> {
    build_dense_warp_field_with_max_edge(analysis, liquify, active_face, MAX_FIELD_EDGE)
}

#[derive(Debug, Clone)]
pub struct DenseWarpBuild {
    pub field: DenseWarpField,
    pub body_support: BodySupportReport,
}

pub fn build_dense_warp_field_with_max_edge(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Result<DenseWarpField> {
    Ok(build_dense_warp_with_report(analysis, liquify, active_face, max_edge)?.field)
}

/// One shared builder for render, export, retouch and live-grid consumers.
pub fn build_dense_warp_with_report(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> Result<DenseWarpBuild> {
    let mut trace = std::env::var_os("PM_WARP_PREPARE_TRACE").map(|_| std::time::Instant::now());
    ensure!(liquify.as_sig_vec().iter().all(|v| v.is_finite()), "non-finite reshape parameter");
    // Body uses one canonical sampling lattice across live/settled/export.
    let max_edge = if liquify.body_active() { MAX_FIELD_EDGE } else { max_edge };
    let face = build_face_only_dense(analysis, liquify, active_face, max_edge);
    trace_prepare(&mut trace, "dense.face_total");
    let body = PreparedBodyProgram::prepare(analysis, liquify, active_face)?;
    trace_prepare(&mut trace, "dense.body_prepare");
    if body.is_identity() {
        return Ok(DenseWarpBuild { field: face, body_support: body.report });
    }
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    let cap = max_edge.clamp(64, MAX_FIELD_EDGE);
    let scale = (cap as f32 / sw.max(sh) as f32).min(1.0);
    let (width, height) = (((sw as f32*scale).round() as u32).max(2),
        ((sh as f32*scale).round() as u32).max(2));
    let mut xy = vec![0.0; width as usize * height as usize * 2];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8));
    let rows_per_chunk = (height as usize).div_ceil(threads);
    let face_is_id = face.width <= 1 && face.height <= 1;
    std::thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::new();
        for (chunk_index, chunk) in xy.chunks_mut(rows_per_chunk * width as usize * 2).enumerate() {
            let body = &body;
            let face = &face;
            workers.push(scope.spawn(move || -> Result<()> {
                for (local_y, row) in chunk.chunks_mut(width as usize * 2).enumerate() {
                    let y = chunk_index * rows_per_chunk + local_y;
                    let py = (y as f32 + 0.5) * sh as f32 / height as f32 - 0.5;
                    for (x, delta) in row.chunks_exact_mut(2).enumerate() {
                        let px = (x as f32 + 0.5) * sw as f32 / width as f32 - 0.5;
                        let point = [px, py];
                        let source = body.inverse_pixel_center(point)?;
                        let (fx, fy) = if face_is_id { (0.0, 0.0) } else { face.sample_at_source(source[0], source[1]) };
                        let value = [source[0] - px + fx, source[1] - py + fy];
                        ensure!(value.iter().all(|v| v.is_finite()), "non-finite composed dense backmap");
                        delta.copy_from_slice(&value);
                    }
                }
                Ok(())
            }));
        }
        for worker in workers {
            worker.join().expect("body dense worker panicked")?;
        }
        Ok(())
    })?;
    trace_prepare(&mut trace, "dense.body_compose");
    Ok(DenseWarpBuild { field: DenseWarpField { width, height, source_width: sw, source_height: sh, xy },
        body_support: body.report })
}

/// Face field lattice preserving the source aspect ratio, capped by `max_edge`.
fn face_field_dims(sw: u32, sh: u32, max_edge: u32) -> (u32, u32) {
    let cap = max_edge.clamp(64, MAX_FIELD_EDGE);
    let max_src = sw.max(sh);
    if max_src <= cap {
        return (sw.max(2), sh.max(2));
    }
    let scale = cap as f32 / max_src as f32;
    (((sw as f32 * scale).round() as u32).max(2), ((sh as f32 * scale).round() as u32).max(2))
}

/// Populate the analysis-keyed semantic protection cache that the first face reshape request would
/// otherwise build on the foreground. Same key and builder as `build_face_only_dense`; no result is
/// returned because the cache is the product.
pub fn prewarm_semantic_guard(analysis: &PhotoAnalysis, active_face: Option<usize>, max_edge: u32) {
    let (sw, sh) = (analysis.source_width, analysis.source_height);
    if sw == 0 || sh == 0 {
        return;
    }
    let (field_w, field_h) = face_field_dims(sw, sh, max_edge);
    let _ = SemanticWarpGuard::from_analysis_cached(analysis, field_w as usize, field_h as usize, active_face);
}

// Existing Face algorithm and its border/cap/Jacobian policy remain face-only.
fn build_face_only_dense(
    analysis: &PhotoAnalysis,
    liquify: &LiquifyParams,
    active_face: Option<usize>,
    max_edge: u32,
) -> DenseWarpField {
    let sw = analysis.source_width;
    let sh = analysis.source_height;
    if sw == 0 || sh == 0 || !(liquify.contour_active() || liquify.organ_active()) {
        return DenseWarpField::identity(sw, sh);
    }

    let (field_w, field_h) = face_field_dims(sw, sh, max_edge);
    let fw = field_w as usize;
    let fh = field_h as usize;
    let sw_f = sw as f32;
    let sh_f = sh as f32;
    let fscale_x = fw as f32 / sw_f;
    let fscale_y = fh as f32 / sh_f;

    let mut trace = std::env::var_os("PM_WARP_PREPARE_TRACE").map(|_| std::time::Instant::now());
    // Reuse cached pixel-accurate semantic protection maps BEFORE building per-face fields so
    // `CranialArchField`, `UvMeshField`, and `CanonicalContourField` can gate with pixel-exact semantics.
    let guard = SemanticWarpGuard::from_analysis_cached(analysis, fw, fh, active_face);
    trace_prepare(&mut trace, "face.semantic_guard");

    // Collect active faces, their optional neural flow fields, conformal small-face fields,
    // cranial arch/dome fields, canonical UV-atlas fields, smooth contour fields, TPS symmetry
    // fields, and local organ tables.
    struct ActiveFaceEntry<'a> {
        flow: Option<&'a FaceFlowField>,
        flow_bounds: [f32; 4],
        smooth_flow: Option<FaceFlowField>,
        smooth_bounds: [f32; 4],
        frame_bw: f32,
        small_face: Option<SmallFaceField>,
        cranial: Option<CranialArchField>,
        uv_mesh: Option<UvMeshField>,
        contour: Option<CanonicalContourField>,
        tps_sym: Option<TpsSymmetryField>,
        organ_tables: Vec<[[f32; 4]; 64]>,
        organ_bounds: [f32; 4],
    }

    let slim_l_t = ((liquify.face_slim + liquify.face_slim_left) / 100.0).clamp(-1.0, 1.35);
    let slim_r_t = ((liquify.face_slim + liquify.face_slim_right) / 100.0).clamp(-1.0, 1.35);
    let slim_active = slim_l_t.abs() > 1e-4 || slim_r_t.abs() > 1e-4;
    let fluency_t = (liquify.face_fluency / 100.0).clamp(0.0, 1.0);
    let fluency_active = fluency_t > 1e-4;

    let mut face_entries: Vec<ActiveFaceEntry> = Vec::new();
    for (idx, f) in analysis.context.faces.iter().enumerate() {
        if active_face.is_some_and(|sel| sel != idx) {
            continue;
        }
        let flow = analysis
            .face_flows
            .get(idx)
            .and_then(|opt| opt.as_ref())
            .filter(|_| slim_active);
        let flow_bounds = flow.map_or([0.0; 4], FaceFlowField::source_bounds);
        let smooth_flow = analysis
            .face_smooth_flows
            .get(idx)
            .and_then(|opt| opt.as_ref())
            .filter(|_| fluency_active)
            .map(FaceFlowField::smoothed_residual_field);
        let smooth_bounds = smooth_flow
            .as_ref()
            .map_or([0.0; 4], FaceFlowField::source_bounds);
        let frame = FaceFrame::from_face(f);
        let frame_bw = frame.as_ref().map_or(sw_f * 0.28, |fr| fr.bw);
        let small_face = frame
            .as_ref()
            .and_then(|fr| SmallFaceField::build(f, fr, liquify, guard.as_deref(), sw_f, sh_f, fw, fh));
        let cranial = frame
            .as_ref()
            .and_then(|fr| CranialArchField::build(f, fr, liquify, guard.as_deref(), sw_f, sh_f));
        let uv_mesh = frame.as_ref().and_then(|fr| {
            UvMeshField::build(f, fr, liquify, guard.as_deref(), flow.is_some(), sw_f, sh_f, fw, fh)
        });
        let slim_handled = flow.is_some() || uv_mesh.as_ref().is_some_and(|u| u.has_face_lift);
        let contour = frame.as_ref().and_then(|fr| {
            CanonicalContourField::build(
                f,
                fr,
                liquify,
                slim_handled,
                smooth_flow.is_some(),
                guard.as_deref(),
                fscale_x,
                fscale_y,
            )
        });
        let tps_sym = frame
            .as_ref()
            .and_then(|fr| TpsSymmetryField::build(f, fr, liquify));
        let organ_tables = if liquify.organ_active() {
            face::build_organ_geometry_tables(f, liquify, sw, sh)
        } else {
            Vec::new()
        };
        let organ_bounds = if let Some(fr) = &frame {
            let r = fr.bw.max(fr.fh) * 1.15;
            [
                fr.face_center[0] - r,
                fr.face_center[1] - r,
                fr.face_center[0] + r,
                fr.face_center[1] + r,
            ]
        } else {
            [0.0, 0.0, sw_f, sh_f]
        };
        if flow.is_some()
            || smooth_flow.is_some()
            || small_face.is_some()
            || cranial.is_some()
            || uv_mesh.is_some()
            || contour.is_some()
            || tps_sym.is_some()
            || !organ_tables.is_empty()
        {
            face_entries.push(ActiveFaceEntry {
                flow,
                flow_bounds,
                smooth_flow,
                smooth_bounds,
                frame_bw,
                small_face,
                cranial,
                uv_mesh,
                contour,
                tps_sym,
                organ_tables,
                organ_bounds,
            });
        }
    }

    trace_prepare(&mut trace, "face.fields");
    if face_entries.is_empty() {
        return DenseWarpField::identity(sw, sh);
    }

    let min_ext = sw_f.min(sh_f);
    let border_band = (min_ext * 0.015).min(16.0).max(1.0);
    let max_move = (min_ext * 0.12).max(2.0);

    let mut xy = vec![0.0f32; fw * fh * 2];
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let rows_per_chunk = fh.div_ceil(n_threads).max(1);

    std::thread::scope(|scope| {
        for (chunk_idx, chunk) in xy.chunks_mut(rows_per_chunk * fw * 2).enumerate() {
            let y_start = chunk_idx * rows_per_chunk;
            let face_entries_ref = &face_entries;
            let guard_ref = guard.as_deref();
            scope.spawn(move || {
                let chunk_rows = chunk.len() / (fw * 2);
                for local_y in 0..chunk_rows {
                    let y = y_start + local_y;
                    let gy = (y as f32 + 0.5) * sh_f / fh as f32 - 0.5;
                    let gy_base = gy;
                    let vstretch_dy = 0.0;
                    let edge_y = gy.min(sh_f - 1.0 - gy);
                    let row_off = local_y * fw * 2;
                    for x in 0..fw {
                        let gx = (x as f32 + 0.5) * sw_f / fw as f32 - 0.5;
                        // True sequential backward functional composition:
                        // forward order:  organs -> symmetry -> contour/uv/cranial -> face_small -> flow -> body -> vertical stretch
                        // backward order: vertical stretch -> body -> flow -> face_small -> cranial -> uv_mesh -> contour -> symmetry -> organs.
                        let mut px = gx;
                        let mut py = gy_base;


                        // Layer 1 -> 2.5 -> 2.8 -> 3 -> 3.5 -> 4a (Faces)
                        for fe in face_entries_ref {
                            // Layer 1: Neural dense optical flow (`face_slim` + left/right split)
                            if let Some(flow) = fe.flow {
                                let b = fe.flow_bounds;
                                if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                    // Combine tempered neural slimming with canonical `Grid_2005` (`AtlasSlot::FaceLift`)
                                    // so lower-jaw and chin transitions remain smooth without mid-cheek hollowing.
                                    let (mut ndx, mut ndy) = flow.sample_source_displacement(
                                        px, py, slim_l_t * 0.35, slim_r_t * 0.35, 0.0,
                                    );
                                    if (ndx != 0.0 || ndy != 0.0) && guard_ref.is_some() {
                                        let g = guard_ref.unwrap();
                                        let g_fx = (px + 0.5) * fscale_x - 0.5;
                                        let g_fy = (py + 0.5) * fscale_y - 0.5;
                                        let keep_dst = g.contour_at(g_fx, g_fy)
                                            * (1.0 - 0.85 * g.organ_lock_at(g_fx, g_fy))
                                            * (1.0 - g.solid_occ_at(g_fx, g_fy));
                                        let sfx = (px + ndx * keep_dst + 0.5) * fscale_x - 0.5;
                                        let sfy = (py + ndy * keep_dst + 0.5) * fscale_y - 0.5;
                                        let keep = keep_dst
                                            * (1.0 - 0.85 * g.organ_lock_at(sfx, sfy))
                                            * (1.0 - g.solid_occ_at(sfx, sfy));
                                        ndx *= keep;
                                        ndy *= keep;
                                    }
                                    px += ndx;
                                    py += ndy;
                                }
                            }
                            // Layer 1b: Neural smooth flow (`face_fluency`) as a bounded, Gaussian-despiked
                            // local detail residual modulated inside unobstructed confident cheek zones.
                            if let Some(sflow) = &fe.smooth_flow {
                                let b = fe.smooth_bounds;
                                if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                    let (mut sdx, mut sdy) =
                                        sflow.sample_smooth_displacement(px, py, fluency_t);
                                    let smag = sdx.hypot(sdy);
                                    if smag > 1e-4 {
                                        let max_res = (0.038 * fe.frame_bw).max(2.0);
                                        if smag > 0.25 * max_res {
                                            let bounded = max_res * (smag / max_res).tanh();
                                            let s = bounded / smag;
                                            sdx *= s;
                                            sdy *= s;
                                        }
                                        if let Some(g) = guard_ref {
                                            let g_fx = (px + 0.5) * fscale_x - 0.5;
                                            let g_fy = (py + 0.5) * fscale_y - 0.5;
                                            let keep_dst = g.cheek_zone_at(g_fx, g_fy);
                                            let sfx = (px + sdx * keep_dst + 0.5) * fscale_x - 0.5;
                                            let sfy = (py + sdy * keep_dst + 0.5) * fscale_y - 0.5;
                                            let keep_src = g.cheek_zone_at(sfx, sfy);
                                            let keep = keep_dst * keep_src;
                                            sdx *= keep;
                                            sdy *= keep;
                                        }
                                    }
                                    px += sdx;
                                    py += sdy;
                                }
                            }
                            // Layer 2.5: 125-vertex Delaunay Mesh (`face_small`, split `face_width`, and `FaceWarp3D`)
                            if let Some(sf) = &fe.small_face {
                                let (sdx, sdy) = sf.eval(px, py, fscale_x, fscale_y);
                                px += sdx;
                                py += sdy;
                            }
                            // Layer 2.7: Semantic 27-ray Cranial Arch & Dome (`hairline`, `hair_crown`)
                            if let Some(cr) = &fe.cranial {
                                let g_fx = (px + 0.5) * fscale_x - 0.5;
                                let g_fy = (py + 0.5) * fscale_y - 0.5;
                                let (crx, cry) =
                                    cr.eval(px, py, guard_ref, g_fx, g_fy, fscale_x, fscale_y);
                                px += crx;
                                py += cry;
                            }
                            // Layer 2.9: Canonical 526-vertex UV-Atlas Mesh (`v_face`, `short_face`, `chin_tuck`, `philtrum`, `mid_face`, `lower_face`, `mouth_m`)
                            if let Some(uvm) = &fe.uv_mesh {
                                let (udx, udy) = uvm.eval(px, py, fscale_x, fscale_y);
                                px += udx;
                                py += udy;
                            }
                            // Layer 3: Canonical smooth contour basis (`face_slim`, `quangu`, `hegu`, `temple`, `chin_len`, `chin_sharp`, `dianxiaba`, `shouxiaba`)
                            if let Some(cf) = &fe.contour {
                                let g_fx = (px + 0.5) * fscale_x - 0.5;
                                let g_fy = (py + 0.5) * fscale_y - 0.5;
                                let (cdx, cdy) =
                                    cf.eval(px, py, guard_ref, g_fx, g_fy, fscale_x, fscale_y);
                                px += cdx;
                                py += cdy;
                            }
                            // Layer 3.5: Regularized Thin-Plate Spline Facial Symmetry (`sym_liquify`)
                            if let Some(sym) = &fe.tps_sym {
                                let g_fx = (px + 0.5) * fscale_x - 0.5;
                                let g_fy = (py + 0.5) * fscale_y - 0.5;
                                let (sdx, sdy) = sym.eval(px, py, guard_ref, g_fx, g_fy);
                                px += sdx;
                                py += sdy;
                            }
                            // Layer 4a: Analytic organ fine controls with semantic guard
                            if !fe.organ_tables.is_empty() {
                                let b = fe.organ_bounds;
                                if px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3] {
                                    let (odx, ody) = eval_mode_b_tables(
                                        &fe.organ_tables,
                                        px,
                                        py,
                                        sw_f,
                                        sh_f,
                                        guard_ref,
                                        fscale_x,
                                        fscale_y,
                                    );
                                    px += odx;
                                    py += ody;
                                }
                            }
                        }

                        let mut loc_dx = px - gx;
                        let mut loc_dy = py - gy_base;

                        // Layer 5a: Border fade + global displacement cap on local face/body warps
                        // (pose vertical C1 stretch naturally vanishes at top/bottom borders and stays smooth across X).
                        let edge_x = gx.min(sw_f - 1.0 - gx);
                        let bt = (edge_x.min(edge_y) / border_band).clamp(0.0, 1.0);
                        let b_smooth = bt * bt * (3.0 - 2.0 * bt);
                        loc_dx *= b_smooth;
                        loc_dy *= b_smooth;
                        let mag = loc_dx.hypot(loc_dy);
                        if mag > max_move {
                            let s = max_move / mag;
                            loc_dx *= s;
                            loc_dy *= s;
                        }
                        let total_dx = loc_dx;
                        let total_dy = vstretch_dy + loc_dy;
                        let dst = row_off + x * 2;
                        chunk[dst] = if total_dx.is_finite() { total_dx } else { 0.0 };
                        chunk[dst + 1] = if total_dy.is_finite() { total_dy } else { 0.0 };
                    }
                }
            });
        }
    });

    trace_prepare(&mut trace, "face.compose");
    // Layer 5b: Local Jacobian anti-fold relaxation (guarantees fold-free diffeomorphism det(J) >= 0.25).
    enforce_jacobian_safety(&mut xy, fw, fh, sw_f / fw as f32, sh_f / fh as f32);
    trace_prepare(&mut trace, "face.jacobian");

    DenseWarpField {
        width: field_w,
        height: field_h,
        source_width: sw,
        source_height: sh,
        xy,
    }
}

fn enforce_jacobian_safety(xy: &mut [f32], w: usize, h: usize, step_x: f32, step_y: f32) {
    if w < 3 || h < 3 {
        return;
    }
    let inv_2sx = 0.5 / step_x.max(1e-3);
    let inv_2sy = 0.5 / step_y.max(1e-3);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);

    let trace_on = std::env::var_os("PM_WARP_PREPARE_TRACE").is_some();
    let t_j0 = trace_on.then(std::time::Instant::now);

    use rayon::prelude::*;

    // Pass 0: parallel full-field scan to locate any folding cells (det < 0.30).
    let mut bad: Vec<(usize, usize)> = if (h - 2) * (w - 2) >= 32_768 && n_threads > 1 {
        let rows = h - 2;
        let rows_per = rows.div_ceil(n_threads).max(1);
        let xy_ref: &[f32] = xy;
        (1..h - 1)
            .into_par_iter()
            .with_min_len(rows_per)
            .fold(Vec::new, |mut local, y| {
                let row = y * w;
                let row_u = (y - 1) * w;
                let row_d = (y + 1) * w;
                for x in 1..(w - 1) {
                    let il = (row + x - 1) * 2;
                    let ir = (row + x + 1) * 2;
                    let iu = (row_u + x) * 2;
                    let id = (row_d + x) * 2;
                    let ddx_dx = (xy_ref[ir] - xy_ref[il]) * inv_2sx;
                    let ddx_dy = (xy_ref[id] - xy_ref[iu]) * inv_2sy;
                    let ddy_dx = (xy_ref[ir + 1] - xy_ref[il + 1]) * inv_2sx;
                    let ddy_dy = (xy_ref[id + 1] - xy_ref[iu + 1]) * inv_2sy;
                    let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                    if det < 0.30 {
                        local.push((x, y));
                    }
                }
                local
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a
            })
    } else {
        let mut local = Vec::new();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let il = (y * w + (x - 1)) * 2;
                let ir = (y * w + (x + 1)) * 2;
                let iu = ((y - 1) * w + x) * 2;
                let id = ((y + 1) * w + x) * 2;
                let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                if det < 0.30 {
                    local.push((x, y));
                }
            }
        }
        local
    };

    if bad.is_empty() {
        return;
    }
    let bad0_len = bad.len();
    let pass0_ms = t_j0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

    use rayon::prelude::*;

    // Reuse pre-mapped thread-local bitset + scratch buffers so glibc never mmap/page-faults,
    // dilate 7x7 using 64-px u64 bitmasks in ~0.005ms/pass, copy only active row spans, and run
    // bit-exact 5x5 smoothing + neighbor det checks via rayon with coarse row chunks.
    struct JacobianScratch {
        stride: usize,
        bad_bits: Vec<u64>,
        h7_bits: Vec<u64>,
        mark_bits: Vec<u64>,
        row_spans: Vec<(usize, usize)>,
        snap: Vec<f32>,
        mark_stamp: Vec<u32>,
        check_stamp: Vec<u32>,
        marked: Vec<(usize, usize)>,
        to_check: Vec<(usize, usize)>,
        border_bad: Vec<(usize, usize)>,
    }
    thread_local! {
        static JACOBIAN_SCRATCH: std::cell::RefCell<(JacobianScratch, u32)> = std::cell::RefCell::new((JacobianScratch {
            stride: 0,
            bad_bits: Vec::new(),
            h7_bits: Vec::new(),
            mark_bits: Vec::new(),
            row_spans: Vec::new(),
            snap: Vec::new(),
            mark_stamp: Vec::new(),
            check_stamp: Vec::new(),
            marked: Vec::new(),
            to_check: Vec::new(),
            border_bad: Vec::new(),
        }, 0));
    }

    #[inline]
    fn word_range_mask(k: usize, lo_x: usize, hi_x: usize) -> u64 {
        let base = k * 64;
        let end = base + 63;
        if hi_x < base || lo_x > end {
            return 0;
        }
        let s = lo_x.saturating_sub(base);
        let e = (hi_x - base).min(63);
        let lo_m = (!0u64) << s;
        let hi_m = if e == 63 { !0u64 } else { (1u64 << (e + 1)) - 1 };
        lo_m & hi_m
    }

    JACOBIAN_SCRATCH.with(|cell| {
        let mut cell_ref = cell.borrow_mut();
        let (s, stamp_base) = &mut *cell_ref;
        let cells = w * h;
        let stride = w.div_ceil(64);
        let bit_words = stride * h;
        if s.bad_bits.len() < bit_words {
            s.bad_bits.resize(bit_words, 0);
            s.h7_bits.resize(bit_words, 0);
            s.mark_bits.resize(bit_words, 0);
        }
        s.stride = stride;
        if s.row_spans.len() < h {
            s.row_spans.resize(h, (w, 0));
        }
        if s.snap.len() < xy.len() {
            s.snap.resize(xy.len(), 0.0);
        }
        let base_stamp = *stamp_base;
        let need_fallback = !(w >= 16 && h >= 16 && n_threads > 1 && bad.len() > 128);
        if need_fallback {
            if s.mark_stamp.len() < cells {
                s.mark_stamp.resize(cells, 0);
                s.check_stamp.resize(cells, 0);
                *stamp_base = 0;
            }
            if *stamp_base > u32::MAX - 64 {
                s.mark_stamp[..cells].fill(0);
                s.check_stamp[..cells].fill(0);
                *stamp_base = 0;
            }
            *stamp_base += 45;
        }
        let JacobianScratch {
            bad_bits,
            h7_bits,
            mark_bits,
            row_spans,
            snap,
            mark_stamp,
            check_stamp,
            marked,
            to_check,
            border_bad,
            ..
        } = s;
        marked.clear();
        to_check.clear();

        if need_fallback {
            if snap.len() < xy.len() {
                snap.resize(xy.len(), 0.0);
            }
            for pass in 0..40u32 {
                let stamp = base_stamp + pass + 1;
                if pass > 0 {
                    bad.clear();
                    for &(x, y) in to_check.iter() {
                        let il = (y * w + (x - 1)) * 2;
                        let ir = (y * w + (x + 1)) * 2;
                        let iu = ((y - 1) * w + x) * 2;
                        let id = ((y + 1) * w + x) * 2;
                        let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                        let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                        let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                        let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                        let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                        if det < 0.30 {
                            bad.push((x, y));
                        }
                    }
                    if bad.is_empty() {
                        break;
                    }
                }
                marked.clear();
                to_check.clear();
                let (mut x_min, mut x_max, mut y_min, mut y_max) = (w, 0usize, h, 0usize);
                for &(x, y) in &bad {
                    if x == 1 || x == w - 2 || y == 1 || y == h - 2 {
                        let cidx = y * w + x;
                        if check_stamp[cidx] != stamp {
                            check_stamp[cidx] = stamp;
                            to_check.push((x, y));
                        }
                    }
                    for dy in -3i32..=3 {
                        let ny = (y as i32 + dy).clamp(2, (h - 3) as i32) as usize;
                        y_min = y_min.min(ny);
                        y_max = y_max.max(ny);
                        let row = ny * w;
                        for dx in -3i32..=3 {
                            let nx = (x as i32 + dx).clamp(2, (w - 3) as i32) as usize;
                            x_min = x_min.min(nx);
                            x_max = x_max.max(nx);
                            let idx = row + nx;
                            if mark_stamp[idx] != stamp {
                                mark_stamp[idx] = stamp;
                                marked.push((nx, ny));
                            }
                        }
                    }
                }
                if marked.is_empty() {
                    break;
                }
                let rx0 = x_min - 2;
                let rx1 = x_max + 2;
                let row_span = (rx1 - rx0 + 1) * 2;
                for ry in (y_min - 2)..=(y_max + 2) {
                    let off = (ry * w + rx0) * 2;
                    snap[off..off + row_span].copy_from_slice(&xy[off..off + row_span]);
                }
                for &(x, y) in marked.iter() {
                    let mut sx = 0.0f32;
                    let mut sy = 0.0f32;
                    for dy in -2i32..=2 {
                        let row = (y as i32 + dy) as usize * w;
                        for dx in -2i32..=2 {
                            let idx = (row + (x as i32 + dx) as usize) * 2;
                            sx += snap[idx];
                            sy += snap[idx + 1];
                        }
                    }
                    let idx = (y * w + x) * 2;
                    xy[idx] = sx * (1.0 / 25.0);
                    xy[idx + 1] = sy * (1.0 / 25.0);
                    for (cx, cy) in [(x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                        if cx >= 1 && cx < w - 1 && cy >= 1 && cy < h - 1 {
                            let cidx = cy * w + cx;
                            if check_stamp[cidx] != stamp {
                                check_stamp[cidx] = stamp;
                                to_check.push((cx, cy));
                            }
                        }
                    }
                }
            }
            return;
        }

        row_spans[..h].fill((w, 0));
        let (mut dt_dil, mut dt_cpy, mut dt_blr, mut dt_chk) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut passes_run = 0u32;
        for _pass in 0..40u32 {
            if bad.is_empty() {
                break;
            }
            passes_run += 1;
            let t_dil = trace_on.then(std::time::Instant::now);
            let (mut bx0, mut bx1, mut by0, mut by1) = (w, 0usize, h, 0usize);
            border_bad.clear();
            for &(x, y) in &bad {
                bad_bits[y * stride + (x >> 6)] |= 1u64 << (x & 63);
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
                if x == 1 || x == w - 2 || y == 1 || y == h - 2 {
                    border_bad.push((x, y));
                }
            }
            let rx0 = (bx0 as i32 - 3).clamp(2, (w - 3) as i32) as usize;
            let rx1 = (bx1 as i32 + 3).clamp(2, (w - 3) as i32) as usize;
            let ry0 = (by0 as i32 - 3).clamp(2, (h - 3) as i32) as usize;
            let ry1 = (by1 as i32 + 3).clamp(2, (h - 3) as i32) as usize;
            let wk0 = rx0 >> 6;
            let wk1 = rx1 >> 6;
            let bwk0 = bx0 >> 6;
            let bwk1 = bx1 >> 6;

            // 1a. Horizontal 7-wide bitset dilation over [by0..=by1, rx0..=rx1]
            for sy in by0..=by1 {
                let row_off = sy * stride;
                for k in wk0..=wk1 {
                    let cur = bad_bits[row_off + k];
                    let prev = if k > 0 { bad_bits[row_off + k - 1] } else { 0 };
                    let next = if k + 1 < stride { bad_bits[row_off + k + 1] } else { 0 };
                    let p1 = (cur << 1) | (prev >> 63);
                    let p2 = (cur << 2) | (prev >> 62);
                    let p3 = (cur << 3) | (prev >> 61);
                    let n1 = (cur >> 1) | (next << 63);
                    let n2 = (cur >> 2) | (next << 62);
                    let n3 = (cur >> 3) | (next << 61);
                    let d = (cur | p1 | p2 | p3 | n1 | n2 | n3) & word_range_mask(k, rx0, rx1);
                    h7_bits[row_off + k] = d;
                }
                bad_bits[row_off + bwk0..=row_off + bwk1].fill(0);
            }

            // 1b. Vertical 7-wide bitset OR into mark_bits and record tight per-row [min_x, max_x] spans
            for y in ry0..=ry1 {
                let ky0 = y.saturating_sub(3).max(by0);
                let ky1 = (y + 3).min(by1);
                let dst_off = y * stride;
                let mut min_x = w;
                let mut max_x = 0usize;
                for k in wk0..=wk1 {
                    let mut v = 0u64;
                    for sy in ky0..=ky1 {
                        v |= h7_bits[sy * stride + k];
                    }
                    mark_bits[dst_off + k] = v;
                    if v != 0 {
                        let first = k * 64 + v.trailing_zeros() as usize;
                        let last = k * 64 + (63 - v.leading_zeros() as usize);
                        min_x = min_x.min(first);
                        max_x = max_x.max(last);
                    }
                }
                row_spans[y] = (min_x, max_x);
            }
            for sy in by0..=by1 {
                let row_off = sy * stride;
                h7_bits[row_off + wk0..=row_off + wk1].fill(0);
            }
            if let Some(t) = t_dil { dt_dil += t.elapsed().as_secs_f64() * 1000.0; }

            // 2. Copy ONLY per-row tight support [sx0-2..=sx1+2] for rows with nearby marks into snap
            let t_cpy = trace_on.then(std::time::Instant::now);
            let hy0 = ry0 - 2;
            let hy1 = ry1 + 2;
            if snap.len() < xy.len() {
                snap.resize(xy.len(), 0.0);
            }
            for sy in hy0..=hy1 {
                let my0 = sy.saturating_sub(2).max(ry0);
                let my1 = (sy + 2).min(ry1);
                let mut sx0 = w;
                let mut sx1 = 0usize;
                for my in my0..=my1 {
                    let (a, b) = row_spans[my];
                    if a <= b {
                        sx0 = sx0.min(a);
                        sx1 = sx1.max(b);
                    }
                }
                if sx0 <= sx1 {
                    let c0 = sx0 - 2;
                    let c1 = sx1 + 2;
                    let off = (sy * w + c0) * 2;
                    let len = (c1 - c0 + 1) * 2;
                    snap[off..off + len].copy_from_slice(&xy[off..off + len]);
                }
            }
            if let Some(t) = t_cpy { dt_cpy += t.elapsed().as_secs_f64() * 1000.0; }

            // 3. Bit-exact 5x5 box smooth visiting ONLY set bits in mark_bits (coarse rayon chunks)
            let t_blr = trace_on.then(std::time::Instant::now);
            let mb_ref: &[u64] = &mark_bits[..];
            let spans_ref: &[(usize, usize)] = &row_spans[..h];
            let snap_ref: &[f32] = &snap[..xy.len()];
            let n_ry = ry1 - ry0 + 1;
            let min_chunk_rows = (n_ry.div_ceil(n_threads)).max(16);
            if n_ry <= 16 || bad.len() <= 64 {
                for y in ry0..=ry1 {
                    let (a, b) = spans_ref[y];
                    if a > b {
                        continue;
                    }
                    let mb_row = &mb_ref[y * stride..(y + 1) * stride];
                    let xy_row = &mut xy[y * w * 2..(y + 1) * w * 2];
                    for k in (a >> 6)..=(b >> 6) {
                        let mut bits = mb_row[k];
                        while bits != 0 {
                            let x = k * 64 + bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let mut sx = 0.0f32;
                            let mut sy = 0.0f32;
                            for dy in -2i32..=2 {
                                let row = (y as i32 + dy) as usize * w;
                                for dx in -2i32..=2 {
                                    let idx = (row + (x as i32 + dx) as usize) * 2;
                                    sx += snap_ref[idx];
                                    sy += snap_ref[idx + 1];
                                }
                            }
                            xy_row[x * 2] = sx * (1.0 / 25.0);
                            xy_row[x * 2 + 1] = sy * (1.0 / 25.0);
                        }
                    }
                }
            } else {
                xy[ry0 * w * 2..(ry1 + 1) * w * 2]
                    .par_chunks_exact_mut(w * 2)
                    .with_min_len(min_chunk_rows)
                    .enumerate()
                    .for_each(|(ly, xy_row)| {
                        let y = ry0 + ly;
                        let (a, b) = spans_ref[y];
                        if a > b {
                            return;
                        }
                        let mb_row = &mb_ref[y * stride..(y + 1) * stride];
                        for k in (a >> 6)..=(b >> 6) {
                            let mut bits = mb_row[k];
                            while bits != 0 {
                                let x = k * 64 + bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let mut sx = 0.0f32;
                                let mut sy = 0.0f32;
                                for dy in -2i32..=2 {
                                    let row = (y as i32 + dy) as usize * w;
                                    for dx in -2i32..=2 {
                                        let idx = (row + (x as i32 + dx) as usize) * 2;
                                        sx += snap_ref[idx];
                                        sy += snap_ref[idx + 1];
                                    }
                                }
                                xy_row[x * 2] = sx * (1.0 / 25.0);
                                xy_row[x * 2 + 1] = sy * (1.0 / 25.0);
                            }
                        }
                    });
            }
            if let Some(t) = t_blr { dt_blr += t.elapsed().as_secs_f64() * 1000.0; }

            // 4. Bitset-filtered Jacobian check on cells adjacent to mark_bits
            let t_chk = trace_on.then(std::time::Instant::now);
            let cy0 = ry0 - 1;
            let cy1 = ry1 + 1;
            let cx0 = rx0 - 1;
            let cx1 = rx1 + 1;
            let cwk0 = cx0 >> 6;
            let cwk1 = cx1 >> 6;
            let xy_ro: &[f32] = xy;
            let check_row = |cy: usize, out: &mut Vec<(usize, usize)>| {
                let (mut a, mut b) = (w, 0usize);
                for my in cy.saturating_sub(1).max(ry0)..=(cy + 1).min(ry1) {
                    let (sa, sb) = spans_ref[my];
                    if sa <= sb {
                        a = a.min(sa);
                        b = b.max(sb);
                    }
                }
                if a > b {
                    return;
                }
                let rk0 = ((a.saturating_sub(1)).max(cx0) >> 6).max(cwk0);
                let rk1 = ((b + 1).min(cx1) >> 6).min(cwk1);
                let row = cy * w;
                let row_u = (cy - 1) * w;
                let row_d = (cy + 1) * w;
                let cur_base = cy * stride;
                let up_base = (cy - 1) * stride;
                let dn_base = (cy + 1) * stride;
                let has_cur = cy >= ry0 && cy <= ry1;
                let has_up = cy > ry0 && cy - 1 <= ry1;
                let has_dn = cy + 1 >= ry0 && cy + 1 <= ry1;
                for k in rk0..=rk1 {
                    let cur = if has_cur { mb_ref[cur_base + k] } else { 0 };
                    let prev = if has_cur && k > 0 { mb_ref[cur_base + k - 1] } else { 0 };
                    let next = if has_cur && k + 1 < stride { mb_ref[cur_base + k + 1] } else { 0 };
                    let up = if has_up { mb_ref[up_base + k] } else { 0 };
                    let dn = if has_dn { mb_ref[dn_base + k] } else { 0 };
                    let mut near = (cur | (cur << 1) | (prev >> 63) | (cur >> 1) | (next << 63) | up | dn)
                        & word_range_mask(k, cx0, cx1);
                    while near != 0 {
                        let cx = k * 64 + near.trailing_zeros() as usize;
                        near &= near - 1;
                        let il = (row + cx - 1) * 2;
                        let ir = (row + cx + 1) * 2;
                        let iu = (row_u + cx) * 2;
                        let id = (row_d + cx) * 2;
                        let ddx_dx = (xy_ro[ir] - xy_ro[il]) * inv_2sx;
                        let ddx_dy = (xy_ro[id] - xy_ro[iu]) * inv_2sy;
                        let ddy_dx = (xy_ro[ir + 1] - xy_ro[il + 1]) * inv_2sx;
                        let ddy_dy = (xy_ro[id + 1] - xy_ro[iu + 1]) * inv_2sy;
                        let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                        if det < 0.30 {
                            out.push((cx, cy));
                        }
                    }
                }
            };
            let n_cy = cy1 - cy0 + 1;
            if n_cy <= 16 || bad.len() <= 64 {
                bad.clear();
                for cy in cy0..=cy1 {
                    check_row(cy, &mut bad);
                }
            } else {
                let min_chk_rows = (n_cy.div_ceil(n_threads)).max(16);
                bad = (cy0..cy1 + 1)
                    .into_par_iter()
                    .with_min_len(min_chk_rows)
                    .fold(Vec::new, |mut local, cy| {
                        check_row(cy, &mut local);
                        local
                    })
                    .reduce(Vec::new, |mut a, mut b| {
                        if a.len() < b.len() {
                            std::mem::swap(&mut a, &mut b);
                        }
                        a.append(&mut b);
                        a
                    });
            }

            for &(bx, by) in border_bad.iter() {
                if bx >= cx0 && bx <= cx1 && by >= cy0 && by <= cy1 {
                    let at = |xx: usize, yy: usize| -> bool {
                        (mark_bits[yy * stride + (xx >> 6)] >> (xx & 63)) & 1 != 0
                    };
                    if at(bx, by) || at(bx - 1, by) || at(bx + 1, by) || at(bx, by - 1) || at(bx, by + 1) {
                        continue;
                    }
                }
                let il = (by * w + bx - 1) * 2;
                let ir = (by * w + bx + 1) * 2;
                let iu = ((by - 1) * w + bx) * 2;
                let id = ((by + 1) * w + bx) * 2;
                let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                if det < 0.30 {
                    bad.push((bx, by));
                }
            }

            for y in ry0..=ry1 {
                let row_off = y * stride;
                mark_bits[row_off + wk0..=row_off + wk1].fill(0);
                row_spans[y] = (w, 0);
            }
            if let Some(t) = t_chk { dt_chk += t.elapsed().as_secs_f64() * 1000.0; }
        }
        if trace_on {
            eprintln!("[pm-ai] jacobian_detail bad0={bad0_len} passes={passes_run} pass0={pass0_ms:.2} dil={dt_dil:.2} copy={dt_cpy:.2} blur={dt_blr:.2} chk={dt_chk:.2}");
        }
    });
}

#[cfg(test)]
#[path = "dense/prepare_tests.rs"]
mod prepare_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_flow::{fit_similarity_2d, FLOW_SIZE};
    use crate::AIContext;

    fn make_synthetic_analysis(yaw_right_scale: f32, bumpy_zygoma: bool) -> PhotoAnalysis {
        let sw = 1000u32;
        let sh = 1200u32;
        let mut lm = vec![[500.0f32, 560.0]; 106];
        for pt in &mut lm[33..=42] { *pt = [435.0, 470.0]; }
        for pt in &mut lm[43..=51] { *pt = [435.0, 428.0]; }
        for pt in &mut lm[52..=71] { *pt = [500.0, 645.0]; }
        for pt in &mut lm[72..=86] { *pt = [500.0, 565.0]; }
        for pt in &mut lm[87..=96] { *pt = [565.0, 470.0]; }
        for pt in &mut lm[97..=105] { *pt = [565.0, 428.0]; }
        lm[35] = [405.0, 470.0];
        lm[39] = [465.0, 470.0];
        lm[38] = [435.0, 470.0];
        lm[89] = [535.0, 470.0];
        lm[93] = [595.0, 470.0];
        lm[88] = [565.0, 470.0];
        lm[72] = [500.0, 465.0];
        lm[73] = [500.0, 505.0];
        lm[77] = [465.0, 580.0];
        lm[83] = [535.0, 580.0];
        lm[52] = [455.0, 645.0];
        lm[61] = [545.0, 645.0];
        lm[0] = [500.0, 750.0];

        // Realistic smooth oval left & right contour chains (16 stations each)
        let left_chain = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8];
        let right_chain = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19, 20, 21, 22, 23, 24];
        for (i, (&li, &ri)) in left_chain.iter().zip(right_chain.iter()).enumerate() {
            let t = i as f32 / 16.0;
            let y = 450.0 + t * 290.0;
            // Oval half-width peaking near 140px at cheek and tapering to chin
            let mut half = 140.0 * (1.0 - (t * 0.92).powf(2.2)).max(0.15);
            if bumpy_zygoma {
                // Add protruding zygoma bump at i=3..4 and hollow cheek dip at i=7..8
                if i == 3 || i == 4 {
                    half += 22.0;
                } else if i == 7 || i == 8 {
                    half -= 18.0;
                }
            }
            lm[li] = [500.0 - half, y];
            lm[ri] = [500.0 + half * yaw_right_scale, y];
        }

        let face = Face {
            bbox: [360.0, 380.0, 640.0, 760.0],
            score: 0.99,
            kps: [[435.0, 470.0], [565.0, 470.0], [500.0, 565.0], [455.0, 645.0], [545.0, 645.0]],
            landmarks: lm,
            landmarks_194: None,
            pose_euler: None,
            skin_tone: [0.6, 0.5, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        };
        PhotoAnalysis {
            context: AIContext {
                faces: vec![face],
                poses: Vec::new(),
                ..AIContext::default()
            },
            source_width: sw,
            source_height: sh,
            proxy_width: 0,
            proxy_height: 0,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: None,
            retouch_patches: Vec::new(),
            slot_faces: [0, -1, -1, -1],
            person_previews: [None, None, None, None],
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        }
    }

    #[test]
    fn neural_smooth_flow_drives_face_fluency_without_double_stacking() {
        let mut a = make_synthetic_analysis(1.0, false);
        let tpl = [
            [95.7, 119.0],
            [160.3, 119.0],
            [128.0, 157.9],
            [98.7, 185.7],
            [157.3, 185.7],
        ];
        let (m, rot) = fit_similarity_2d(&a.context.faces[0].kps, &tpl).unwrap();
        let mut primary = vec![0.0f32; (FLOW_SIZE * FLOW_SIZE * 2) as usize];
        for y in 120..220 {
            for x in 40..110 {
                primary[(y * FLOW_SIZE as usize + x) * 2] = -4.0;
            }
            for x in 146..216 {
                primary[(y * FLOW_SIZE as usize + x) * 2] = 4.0;
            }
        }
        a.face_smooth_flows = vec![Some(FaceFlowField {
            width: FLOW_SIZE,
            height: FLOW_SIZE,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: primary,
            subtle_xy: Vec::new(),
        })];

        let mut p = LiquifyParams::default();
        p.face_fluency = 100.0;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();
        let (ldx, _) = wf.sample_at_source(390.0, 620.0);
        let (rdx, _) = wf.sample_at_source(610.0, 620.0);
        assert!(ldx < -4.0, "left contour must smooth inward via neural flow, got {ldx}");
        assert!(rdx > 4.0, "right contour must smooth inward via neural flow, got {rdx}");
    }

    #[test]
    fn neural_flow_and_left_right_split_drive_asymmetric_slimming() {
        let mut a = make_synthetic_analysis(1.0, false);
        let tpl = [
            [97.0, 120.5],
            [159.0, 120.5],
            [128.0, 159.0],
            [100.8, 185.0],
            [155.2, 185.0],
        ];
        let (m, rot) = fit_similarity_2d(&a.context.faces[0].kps, &tpl).unwrap();
        let mut primary = vec![0.0f32; (FLOW_SIZE * FLOW_SIZE * 2) as usize];
        for y in 120..220 {
            for x in 40..110 {
                primary[(y * FLOW_SIZE as usize + x) * 2] = -5.0; // left cheek backward flow
            }
            for x in 146..216 {
                primary[(y * FLOW_SIZE as usize + x) * 2] = 5.0; // right cheek backward flow
            }
        }
        a.face_flows = vec![Some(FaceFlowField {
            width: FLOW_SIZE,
            height: FLOW_SIZE,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: primary.clone(),
            subtle_xy: primary,
        })];

        let mut p = LiquifyParams::default();
        p.face_slim_left = 100.0;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();
        let (ldx, _) = wf.sample_at_source(390.0, 620.0);
        let (rdx, _) = wf.sample_at_source(610.0, 620.0);
        assert!(ldx < -5.0, "left cheek must slim via neural flow, got {ldx}");
        assert!(rdx.abs() < 0.5, "right cheek must stay locked when only face_slim_left is set, got {rdx}");
    }

    #[test]
    fn semantic_mask_damps_background_and_locks_organs() {
        let mut a = make_synthetic_analysis(1.0, false);
        let pw = 250u32;
        let ph = 300u32;
        a.proxy_width = pw;
        a.proxy_height = ph;
        let mut bank = vec![0u8; (pw * ph) as usize * BANK_STRIDE];
        for y in 0..ph as usize {
            for x in 0..pw as usize {
                let sx = x as f32 * 4.0;
                let sy = y as f32 * 4.0;
                let base = (y * pw as usize + x) * BANK_STRIDE;
                let in_face = ((sx - 500.0) / 140.0).powi(2) + ((sy - 580.0) / 170.0).powi(2) < 1.0;
                if in_face {
                    bank[base + SEM_FACE_SKIN] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                } else {
                    bank[base + SEM_BACKGROUND] = 255;
                }
                // Place left eye organ lock
                if (sx - 435.0).hypot(sy - 470.0) < 25.0 {
                    bank[base + SEM_EYES] = 255;
                }
            }
        }
        a.local_tone_bank = Some(bank);

        let mut p = LiquifyParams::default();
        p.hegu = 100.0;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();
        // Left jawline at y=620 sits near x=396; pure background sits outside at x=310.
        let (jaw_dx, _) = wf.sample_at_source(396.0, 620.0);
        let (bg_dx, _) = wf.sample_at_source(310.0, 620.0);
        let (eye_dx, eye_dy) = wf.sample_at_source(435.0, 470.0);
        assert!(jaw_dx < -4.0, "jaw contour must slim decisively, got {jaw_dx}");
        assert!(
            bg_dx.abs() < jaw_dx.abs() * 0.20,
            "pure background outside jaw must be damped, jaw={jaw_dx}, bg={bg_dx}"
        );
        assert!(eye_dx.hypot(eye_dy) < 0.25, "eye organ must stay locked, got ({eye_dx}, {eye_dy})");
    }

    #[test]
    fn profile_yaw_attenuates_occluded_far_side_to_zero() {
        // Strong 3/4 profile: right side compressed to 20% width
        let a = make_synthetic_analysis(0.20, false);
        let mut p = LiquifyParams::default();
        p.face_slim = 100.0;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();
        // Left jaw at y=620 sits at x=396; right occluded contour sits at x=521.
        let (near_dx, _) = wf.sample_at_source(396.0, 620.0);
        let (far_dx, _) = wf.sample_at_source(521.0, 620.0);
        assert!(near_dx < -4.0, "visible near cheek should slim, got {near_dx}");
        assert!(
            far_dx.abs() < 0.35,
            "occluded far side on 3/4 profile must attenuate near zero, got {far_dx}"
        );
    }

    #[test]
    fn facial_fluency_pulls_protruding_zygoma_and_lifts_hollow_cheek() {
        let a = make_synthetic_analysis(1.0, true);
        let mut p = LiquifyParams::default();
        p.face_fluency = 100.0;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();
        // Left zygoma protrusion sits near y=515, x=350 -> should pull INWARD (backward dx < 0)
        let (zyg_dx, _) = wf.sample_at_source(350.0, 515.0);
        // Left hollow cheek dip sits near y=585, x=385 -> should lift OUTWARD (backward dx > 0)
        let (hol_dx, _) = wf.sample_at_source(385.0, 585.0);
        assert!(zyg_dx < -1.0, "protruding zygoma should pull inward (dx < 0), got {zyg_dx}");
        assert!(hol_dx > 0.5, "hollow cheek dip should lift outward (dx > 0), got {hol_dx}");
    }

    #[test]
    fn jacobian_guard_keeps_stacked_sliders_fold_free() {
        let a = make_synthetic_analysis(1.0, false);
        let mut p = LiquifyParams::default();
        p.face_slim = 100.0;
        p.v_face = 100.0;
        p.hegu = 100.0;
        p.quangu = 100.0;
        p.face_small = 100.0;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();
        assert!(wf.xy.iter().all(|v| v.is_finite()));
        let w = wf.width as usize;
        let h = wf.height as usize;
        let sx = wf.source_width as f32 / w as f32;
        let sy = wf.source_height as f32 / h as f32;
        let mut min_det = f32::INFINITY;
        let mut min_pt = (0usize, 0usize);
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let il = (y * w + (x - 1)) * 2;
                let ir = (y * w + (x + 1)) * 2;
                let iu = ((y - 1) * w + x) * 2;
                let id = ((y + 1) * w + x) * 2;
                let ddx_dx = (wf.xy[ir] - wf.xy[il]) / (2.0 * sx);
                let ddx_dy = (wf.xy[id] - wf.xy[iu]) / (2.0 * sy);
                let ddy_dx = (wf.xy[ir + 1] - wf.xy[il + 1]) / (2.0 * sx);
                let ddy_dy = (wf.xy[id + 1] - wf.xy[iu + 1]) / (2.0 * sy);
                let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                if det < min_det {
                    min_det = det;
                    min_pt = (x, y);
                }
            }
        }
        let idx = (min_pt.1 * w + min_pt.0) * 2;
        assert!(
            min_det > 0.15,
            "stacked max sliders must remain fold-free, min det(J)={min_det} at {:?} (src=({:.1},{:.1}), d=({:.2},{:.2}))",
            min_pt,
            min_pt.0 as f32 * sx,
            min_pt.1 as f32 * sy,
            wf.xy[idx],
            wf.xy[idx + 1]
        );
    }

    #[test]
    fn small_face_scales_isotropically_and_protects_body_skin_and_clothes() {
        let mut a = make_synthetic_analysis(1.0, false);
        let pw = 250usize;
        let ph = 300usize;
        a.proxy_width = pw as u32;
        a.proxy_height = ph as u32;
        let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
        for py in 0..ph {
            for px in 0..pw {
                let sx = px as f32 * 4.0;
                let sy = py as f32 * 4.0;
                let base = (py * pw + px) * BANK_STRIDE;
                let in_face = ((sx - 500.0) / 145.0).powi(2) + ((sy - 580.0) / 180.0).powi(2) < 1.0;
                if in_face {
                    bank[base + SEM_FACE_SKIN] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                } else {
                    bank[base + SEM_BACKGROUND] = 255;
                }
                if (sx - 435.0).hypot(sy - 470.0) < 25.0 || (sx - 565.0).hypot(sy - 470.0) < 25.0 {
                    bank[base + SEM_EYES] = 255;
                }
                if (sx - 500.0).hypot(sy - 645.0) < 35.0 {
                    bank[base + SEM_LIPS] = 255;
                }
                // V-sign finger touching right cheek edge at x=[645..730], y=[530..610]
                if (645.0..=730.0).contains(&sx) && (530.0..=610.0).contains(&sy) {
                    bank[base + SEM_FACE_SKIN] = 0;
                    bank[base + SEM_BACKGROUND] = 0;
                    bank[base + SEM_BODY_SKIN] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                }
                // Shirt collar directly under chin at y >= 775
                if sy >= 775.0 && (380.0..=620.0).contains(&sx) {
                    bank[base + SEM_FACE_SKIN] = 0;
                    bank[base + SEM_BACKGROUND] = 0;
                    bank[base + SEM_CLOTHES] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                }
            }
        }
        a.local_tone_bank = Some(bank);

        let mut p_pos = LiquifyParams::default();
        p_pos.face_small = 100.0;
        let wf = build_dense_warp_field(&a, &p_pos, None).unwrap();

        // Anchor center C is at x=500, y=0.55*470 + 0.45*505 = 485.75
        // Left eye (435, 470) & right eye (565, 470) should move symmetrically inward toward C
        // (backward dx < 0 for left eye, dx > 0 for right eye).
        let (le_dx, _) = wf.sample_at_source(435.0, 470.0);
        let (re_dx, _) = wf.sample_at_source(565.0, 470.0);
        assert!(le_dx < -3.0 && re_dx > 3.0, "eyes must scale isotropically with face_small: le={le_dx}, re={re_dx}");
        assert!((le_dx + re_dx).abs() < 0.5, "eye scaling must be bilaterally symmetric: le={le_dx}, re={re_dx}");

        // Chin (500, 720) & mouth (500, 645) should BOTH scale upward smoothly at the SAME ratio k = s/(1-s),
        // keeping mouth-to-chin ratio proportional (never squashing chin into lips!).
        let (_, mouth_dy) = wf.sample_at_source(500.0, 645.0);
        let (_, chin_dy) = wf.sample_at_source(500.0, 720.0);
        let k_mouth = mouth_dy / (645.0 - 485.75);
        let k_chin = chin_dy / (720.0 - 485.75);
        assert!(
            (k_mouth - k_chin).abs() < 0.015 && k_mouth > 0.05,
            "mouth and chin must share isotropic scale factor (no chin squash): k_mouth={k_mouth:.4}, k_chin={k_chin:.4}"
        );

        // Finger (SEM_BODY_SKIN) and collar (SEM_CLOTHES) must stay strongly protected!
        let (fin_dx, fin_dy) = wf.sample_at_source(690.0, 570.0);
        let (col_dx, col_dy) = wf.sample_at_source(500.0, 820.0);
        assert!(
            fin_dx.hypot(fin_dy) < 1.8,
            "finger (BodySkin) beside cheek must stay protected, got ({fin_dx:.2}, {fin_dy:.2})"
        );
        assert!(
            col_dx.hypot(col_dy) < 1.8,
            "shirt collar (Clothes) under chin must stay protected, got ({col_dx:.2}, {col_dy:.2})"
        );

        // Negative face_small = -100 enlarges symmetrically (opposite sign at eyes)
        let mut p_neg = LiquifyParams::default();
        p_neg.face_small = -100.0;
        let wf_neg = build_dense_warp_field(&a, &p_neg, None).unwrap();
        let (le_neg_dx, _) = wf_neg.sample_at_source(435.0, 470.0);
        assert!(le_neg_dx > 3.0, "negative face_small must enlarge symmetrically, got {le_neg_dx}");
    }

    #[test]
    fn stacked_chin_sliders_stay_bounded_convex_and_protect_collar() {
        let mut a = make_synthetic_analysis(1.0, false);
        let pw = 250usize;
        let ph = 300usize;
        a.proxy_width = pw as u32;
        a.proxy_height = ph as u32;
        let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
        for py in 0..ph {
            for px in 0..pw {
                let sx = px as f32 * 4.0;
                let sy = py as f32 * 4.0;
                let base = (py * pw + px) * BANK_STRIDE;
                let in_face = ((sx - 500.0) / 145.0).powi(2) + ((sy - 580.0) / 180.0).powi(2) < 1.0;
                if in_face {
                    bank[base + SEM_FACE_SKIN] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                } else {
                    bank[base + SEM_BACKGROUND] = 255;
                }
                if sy >= 780.0 && (380.0..=620.0).contains(&sx) {
                    bank[base + SEM_FACE_SKIN] = 0;
                    bank[base + SEM_BACKGROUND] = 0;
                    bank[base + SEM_CLOTHES] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                }
            }
        }
        a.local_tone_bank = Some(bank);
        let mut p = LiquifyParams::default();
        p.chin_sharp = 100.0;
        p.dianxiaba = 100.0;
        p.shouxiaba = 100.0;
        p.chin_len = 100.0;
        let wf = build_dense_warp_field(&a, &p, None).unwrap();

        // Face height fh ≈ 300px; stacked vertical chin stretch must stay <= 4.8% of fh (~14.5px),
        // never the broken 13-14% rubber stretch (~40px).
        let (_, chin_dy) = wf.sample_at_source(500.0, 745.0);
        assert!(
            chin_dy < -2.0 && chin_dy > -16.0,
            "stacked chin vertical stretch must stay natural & bounded, got chin_dy={chin_dy:.2}"
        );

        // Collar below chin must be protected (no horizontal tear across shirt collar).
        let (col_dx, col_dy) = wf.sample_at_source(500.0, 815.0);
        assert!(
            col_dx.hypot(col_dy) < 2.2,
            "collar below chin must stay shielded from chin elongation, got ({col_dx:.2}, {col_dy:.2})"
        );
    }

    #[test]
    fn new_body_conditions_replace_legacy_flow_and_leave_face_only_identical() {
        let mut a = make_synthetic_analysis(1.0, false);
        let pose = crate::pose::PoseInstance {
            instance_id: None,
            person_id: 0,
            bbox: [300.0, 100.0, 700.0, 1100.0],
            score: 0.99,
            reliability: 1.0,
            face_index: Some(0),
            keypoints: [
                [500.0, 180.0, 0.99], // 0 nose
                [485.0, 170.0, 0.99], // 1 l_eye
                [515.0, 170.0, 0.99], // 2 r_eye
                [470.0, 175.0, 0.99], // 3 l_ear
                [530.0, 175.0, 0.99], // 4 r_ear
                [420.0, 300.0, 0.99], // 5 l_sh
                [580.0, 300.0, 0.99], // 6 r_sh
                [380.0, 460.0, 0.99], // 7 l_el
                [620.0, 460.0, 0.99], // 8 r_el
                [370.0, 600.0, 0.99], // 9 l_wr
                [630.0, 600.0, 0.99], // 10 r_wr
                [440.0, 620.0, 0.99], // 11 l_hip
                [560.0, 620.0, 0.99], // 12 r_hip
                [445.0, 850.0, 0.99], // 13 l_knee
                [555.0, 850.0, 0.99], // 14 r_knee
                [450.0, 1050.0, 0.99], // 15 l_ankle
                [550.0, 1050.0, 0.99], // 16 r_ankle
            ],
        };
        a.context.poses = vec![pose];
        // Synthetic uniform inward flow field covering the full body bbox [300..700, 100..1100]
        let edge = 32usize;
        let mut primary_xy = vec![0.0f32; edge * edge * 2];
        for i in 0..edge * edge {
            primary_xy[i * 2] = 0.75; // flow-space dx -> ~9.3px in source space
            primary_xy[i * 2 + 1] = 0.0;
        }
        let bf = crate::face_flow::FaceFlowField {
            width: edge as u32,
            height: edge as u32,
            flow_from_source: [
                edge as f32 / 400.0,
                0.0,
                -300.0 * edge as f32 / 400.0,
                0.0,
                edge as f32 / 1000.0,
                -100.0 * edge as f32 / 1000.0,
            ],
            source_from_flow_rot: [
                400.0 / edge as f32,
                0.0,
                0.0,
                1000.0 / edge as f32,
            ],
            primary_xy: primary_xy.clone(),
            subtle_xy: primary_xy,
        };
        a.body_slim_flows = vec![Some(bf)];

        let p_off = LiquifyParams { body_slim: 100.0, ..Default::default() };
        let missing = build_dense_warp_with_report(&a, &p_off, None, 256).unwrap();
        assert!(missing.field.is_identity(), "old flow must never substitute for new-model materials");
        assert!(!missing.body_support.features[0].applied);
        a.proxy_width = a.source_width;
        a.proxy_height = a.source_height;
        let pose = &a.context.poses[0];
        let prepared = crate::body_shaping_v1_inputs::prepare_inputs(
            &vec![0; a.proxy_width as usize*a.proxy_height as usize*3],
            a.proxy_width as usize, a.proxy_height as usize, pose.bbox, &pose.keypoints).unwrap();
        a.body_shaping_materials = vec![crate::body_shaping_materials::BodyShapingPersonMaterial {
            pose_index: 0, source_bbox: pose.bbox, proxy_bbox: pose.bbox,
            normal_condition: Some(0), base_fields: Some(std::array::from_fn(|condition|
                crate::body_shaping_v1::BodyShapingFlowField::from_planar_output(
                    &prepared, &[1,2,256,256], &vec![condition as f32+1.0; 2*256*256], condition as i64).unwrap())),
            feedback_scopes: Vec::new(), local_mask: None,
        }];
        let ordinary = build_dense_warp_field(&a, &p_off, None).unwrap();
        let p_on = LiquifyParams { pregnant_protect: 100.0, ..p_off };
        let pregnant = build_dense_warp_field(&a, &p_on, None).unwrap();
        let (ordinary_dx, _) = ordinary.sample_at_source(500.0, 498.0);
        let (pregnant_dx, _) = pregnant.sample_at_source(500.0, 498.0);
        assert!((pregnant_dx-3.0*ordinary_dx).abs() < 1e-4,
            "pregnancy selects condition 2 rather than multiplying an ellipse guard");
        let face_params = LiquifyParams { face_slim: 50.0, ..Default::default() };
        let face = build_face_only_dense(&a, &face_params, None, 256);
        let shared = build_dense_warp_field_with_max_edge(&a, &face_params, None, 256).unwrap();
        assert_eq!(shared.xy, face.xy, "face-only output remains byte-for-byte unchanged");
    }

    #[test]
    fn face_fluency_with_cheek_occlusion_stays_smooth_protects_fingers_and_keeps_positive_jacobian() {
        let mut a = make_synthetic_analysis(1.0, true);
        let pw = 250usize;
        let ph = 300usize;
        a.proxy_width = pw as u32;
        a.proxy_height = ph as u32;
        let mut bank = vec![0u8; pw * ph * BANK_STRIDE];
        for py in 0..ph {
            for px in 0..pw {
                let sx = px as f32 * 4.0;
                let sy = py as f32 * 4.0;
                let base = (py * pw + px) * BANK_STRIDE;
                let in_face = ((sx - 500.0) / 145.0).powi(2) + ((sy - 580.0) / 180.0).powi(2) < 1.0;
                if in_face {
                    bank[base + SEM_FACE_SKIN] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                } else {
                    bank[base + SEM_BACKGROUND] = 255;
                }
                if (sx - 435.0).hypot(sy - 470.0) < 25.0 || (sx - 565.0).hypot(sy - 470.0) < 25.0 {
                    bank[base + SEM_EYES] = 255;
                }
                if (sx - 500.0).hypot(sy - 645.0) < 34.0 {
                    bank[base + SEM_LIPS] = 255;
                }
                // Hair occluding upper right temple.
                if sx > 605.0 && sy < 475.0 {
                    bank[base + SEM_FACE_SKIN] = 0;
                    bank[base + SEM_HAIR] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                }
                // Hand/finger occluding mid-lower left cheek contour [335..398, 568..612].
                if (335.0..=398.0).contains(&sx) && (568.0..=612.0).contains(&sy) {
                    bank[base + SEM_FACE_SKIN] = 0;
                    bank[base + SEM_BACKGROUND] = 0;
                    bank[base + SEM_BODY_SKIN] = 255;
                    bank[base + SEM_WHOLE_PERSON] = 255;
                }
            }
        }
        a.local_tone_bank = Some(bank);

        // Also inject noisy neural smooth_flow that leaks spikes & crosses over the occluding finger
        // to prove Layer 1b Gaussian despiking + unobstructed cheek modulation never chops mid-cheek
        // and never leaks onto fingers/hair.
        let tpl = [
            [97.0, 120.5],
            [159.0, 120.5],
            [128.0, 159.0],
            [100.8, 185.0],
            [155.2, 185.0],
        ];
        let (m, rot) = fit_similarity_2d(&a.context.faces[0].kps, &tpl).unwrap();
        let mut smooth_xy = vec![0.0f32; (FLOW_SIZE * FLOW_SIZE * 2) as usize];
        for y in 110..220 {
            for x in 42..112 {
                let idx = (y * FLOW_SIZE as usize + x) * 2;
                smooth_xy[idx] = if (x + y) % 7 == 0 { -9.0 } else { -1.2 };
            }
        }
        a.face_smooth_flows = vec![Some(FaceFlowField {
            width: FLOW_SIZE,
            height: FLOW_SIZE,
            flow_from_source: m,
            source_from_flow_rot: rot,
            primary_xy: smooth_xy,
            subtle_xy: Vec::new(),
        })];

        for strength in [86.0f32, 100.0] {
            let mut p = LiquifyParams::default();
            p.face_fluency = strength;
            let wf = build_dense_warp_field(&a, &p, None).unwrap();
            assert!(wf.xy.iter().all(|v| v.is_finite()));

            // Zero finger leakage at occluded cheek finger interior.
            let (fdx, fdy) = wf.sample_at_source(362.0, 590.0);
            assert!(
                fdx.hypot(fdy) < 0.35,
                "strength={strength} finger over cheek must stay locked, got ({fdx:.3}, {fdy:.3})"
            );
            // Zero hair leakage on occluded temple.
            let (hdx, hdy) = wf.sample_at_source(640.0, 445.0);
            assert!(
                hdx.hypot(hdy) < 0.35,
                "strength={strength} hair must stay locked, got ({hdx:.3}, {hdy:.3})"
            );

            // Smooth visible upper cheek contour curve (low 2nd-derivative roughness across 6px arc steps).
            let ys = [480.0f32, 486.0, 492.0, 498.0, 504.0, 510.0, 516.0, 522.0, 528.0];
            let dxs: Vec<f32> = ys
                .iter()
                .map(|&y| {
                    let t = ((y - 450.0) / 290.0).clamp(0.0, 1.0);
                    let half = 140.0 * (1.0 - (t * 0.92).powf(2.2)).max(0.15);
                    wf.sample_at_source(500.0 - half + 12.0, y).0
                })
                .collect();
            let active_peak = dxs.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(
                active_peak > 0.8,
                "strength={strength} visible upper cheek contour must remain active (peak={active_peak:.3})"
            );
            let max_d2 = dxs
                .windows(3)
                .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d2 < 0.50,
                "strength={strength} cheek contour curve must stay smooth (max 2nd diff={max_d2:.3}, dxs={dxs:?})"
            );
            // Smooth decay approaching the finger occlusion boundary before reaching zero at the finger.
            let pre_occ = wf.sample_at_source(378.0, 552.0).0.abs();
            assert!(
                pre_occ < active_peak && pre_occ >= fdx.hypot(fdy),
                "strength={strength} pre-occlusion taper must decay smoothly into finger guard: peak={active_peak:.3}, pre_occ={pre_occ:.3}, finger={:.3}",
                fdx.hypot(fdy)
            );

            // Positive Jacobian everywhere (no folds).
            let w = wf.width as usize;
            let h = wf.height as usize;
            let sx = wf.source_width as f32 / w as f32;
            let sy = wf.source_height as f32 / h as f32;
            let mut min_det = f32::INFINITY;
            for y in 1..(h - 1) {
                for x in 1..(w - 1) {
                    let il = (y * w + (x - 1)) * 2;
                    let ir = (y * w + (x + 1)) * 2;
                    let iu = ((y - 1) * w + x) * 2;
                    let id = ((y + 1) * w + x) * 2;
                    let ddx_dx = (wf.xy[ir] - wf.xy[il]) / (2.0 * sx);
                    let ddx_dy = (wf.xy[id] - wf.xy[iu]) / (2.0 * sy);
                    let ddy_dx = (wf.xy[ir + 1] - wf.xy[il + 1]) / (2.0 * sx);
                    let ddy_dy = (wf.xy[id + 1] - wf.xy[iu + 1]) / (2.0 * sy);
                    let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                    min_det = min_det.min(det);
                }
            }
            assert!(min_det > 0.15, "strength={strength} Jacobian must remain positive, min det={min_det}");
        }
    }
}
