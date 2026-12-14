//! Canonical 526-vertex facial UV-atlas displacement engine.
//!
//! Synthesizes a 526-vertex anatomical face mesh from 106-point landmarks using
//! chord-length natural cubic splines, fuses active 280×280 canonical UV offset
//! atlases with a separable 9-tap Gaussian blur and profile yaw damping, and
//! rasterizes backward pixel displacements directly onto the unified dense warp
//! grid with pixel-accurate semantic protection.

use crate::warp::dense::SemanticWarpGuard;
use crate::warp::{FaceFrame, LiquifyParams};
use crate::Face;
use std::sync::OnceLock;

const ATLAS_BYTES: &[u8] = include_bytes!("assets/face_uv_atlas.bin");
const CANVAS_N: usize = 280;
const NUM_VERTS: usize = 526;
const NUM_TRIS: usize = 994;
const BLUR_9TAP: [f32; 9] = [0.05, 0.09, 0.12, 0.15, 0.18, 0.15, 0.12, 0.09, 0.05];

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(crate) enum AtlasSlot {
    VFaceLeftPos = 0,
    VFaceLeftNeg = 1,
    VFaceRightPos = 2,
    VFaceRightNeg = 3,
    ShortFacePos = 4,
    ShortFaceNeg = 5,
    ChinTuckPos = 6,
    ChinTuckNeg = 7,
    PhiltrumPos = 8,
    PhiltrumNeg = 9,
    MidFacePos = 10,
    MidFaceNeg = 11,
    LowerFacePos = 12,
    LowerFaceNeg = 13,
    MouthMPos = 14,
    FaceLift = 15,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartMode {
    Full,
    LeftHalf,
    RightHalf,
}

struct RoiGrid {
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    scale_x: f32,
    scale_y: f32,
    gain: f32,
    /// Interleaved `(qx, qy)` quantized displacements, length `rw * rh * 2`.
    data: Vec<i8>,
}

pub(crate) struct FaceUvAtlas {
    ring_consts: [f32; 8],
    tris: Vec<[u16; 3]>,
    canon_uv: Vec<[f32; 2]>,
    ref_inv_sqrt_area: Vec<f32>,
    ref_inv_dist_v55: Vec<f32>,
    /// Pose-adaptive 24-sector outer anchor contour multipliers `[normal, left, right]`.
    pub(crate) head_contour_factors: [[f32; 24]; 3],
    grids: Vec<RoiGrid>,
}

impl FaceUvAtlas {
    pub(crate) fn global() -> &'static Self {
        static ATLAS: OnceLock<FaceUvAtlas> = OnceLock::new();
        ATLAS.get_or_init(|| Self::parse(ATLAS_BYTES).expect("valid embedded face_uv_atlas.bin"))
    }

    pub(crate) fn head_contour_factors(&self) -> &[[f32; 24]; 3] {
        &self.head_contour_factors
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        let read_u16 = |c: &mut usize| -> Option<u16> {
            let s = bytes.get(*c..*c + 2)?;
            *c += 2;
            Some(u16::from_le_bytes([s[0], s[1]]))
        };
        let read_u32 = |c: &mut usize| -> Option<u32> {
            let s = bytes.get(*c..*c + 4)?;
            *c += 4;
            Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let read_f32 = |c: &mut usize| -> Option<f32> {
            let s = bytes.get(*c..*c + 4)?;
            *c += 4;
            Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };

        if bytes.get(0..4)? != b"PMUV" {
            return None;
        }
        let mut cur = 4usize;
        let version = read_u32(&mut cur)?;
        let n_verts = read_u32(&mut cur)? as usize;
        let n_tris = read_u32(&mut cur)? as usize;
        let n_grids = read_u32(&mut cur)? as usize;
        if version != 1 || n_verts != NUM_VERTS || n_tris != NUM_TRIS || n_grids != 16 {
            return None;
        }

        let mut ring_consts = [0.0f32; 8];
        for v in &mut ring_consts {
            *v = read_f32(&mut cur)?;
        }
        let mut tris = Vec::with_capacity(n_tris);
        for _ in 0..n_tris {
            tris.push([read_u16(&mut cur)?, read_u16(&mut cur)?, read_u16(&mut cur)?]);
        }
        let mut canon_uv = Vec::with_capacity(n_verts);
        for _ in 0..n_verts {
            canon_uv.push([read_f32(&mut cur)?, read_f32(&mut cur)?]);
        }
        let mut ref_inv_sqrt_area = Vec::with_capacity(n_tris);
        for _ in 0..n_tris {
            ref_inv_sqrt_area.push(read_f32(&mut cur)?);
        }
        let mut ref_inv_dist_v55 = Vec::with_capacity(n_verts);
        for _ in 0..n_verts {
            ref_inv_dist_v55.push(read_f32(&mut cur)?);
        }
        let mut head_contour_factors = [[1.6f32; 24]; 3];
        for row in &mut head_contour_factors {
            for v in row.iter_mut() {
                *v = read_f32(&mut cur)?;
            }
        }

        let mut grids = Vec::with_capacity(n_grids);
        for _ in 0..n_grids {
            let _slot = read_u16(&mut cur)?;
            let rx = read_u16(&mut cur)? as usize;
            let ry = read_u16(&mut cur)? as usize;
            let rw = read_u16(&mut cur)? as usize;
            let rh = read_u16(&mut cur)? as usize;
            let scale_x = read_f32(&mut cur)?;
            let scale_y = read_f32(&mut cur)?;
            let gain = read_f32(&mut cur)?;
            let nbytes = rw * rh * 2;
            let raw = bytes.get(cur..cur + nbytes)?;
            cur += nbytes;
            let data = raw.iter().map(|&b| b as i8).collect();
            grids.push(RoiGrid {
                rx,
                ry,
                rw,
                rh,
                scale_x,
                scale_y,
                gain,
                data,
            });
        }

        Some(Self {
            ring_consts,
            tris,
            canon_uv,
            ref_inv_sqrt_area,
            ref_inv_dist_v55,
            head_contour_factors,
            grids,
        })
    }
}

/// 1D natural cubic spline (`f''(0) = f''(n-1) = 0`) parameterized by cumulative chord length.
struct NaturalSpline2D {
    s: Vec<f64>,
    ax: Vec<f64>,
    bx: Vec<f64>,
    cx: Vec<f64>,
    dx: Vec<f64>,
    ay: Vec<f64>,
    by: Vec<f64>,
    cy: Vec<f64>,
    dy: Vec<f64>,
}

impl NaturalSpline2D {
    fn fit_1d(s: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = s.len();
        let a = y.to_vec();
        if n <= 2 {
            let h = (s[n - 1] - s[0]).max(1e-8);
            let slope = if n == 2 { (y[1] - y[0]) / h } else { 0.0 };
            return (a, vec![slope; n], vec![0.0; n], vec![0.0; n]);
        }
        let m = n - 1;
        let mut h = vec![0.0f64; m];
        for i in 0..m {
            h[i] = (s[i + 1] - s[i]).max(1e-8);
        }
        let mut alpha = vec![0.0f64; n];
        for i in 1..m {
            alpha[i] = 3.0 * ((a[i + 1] - a[i]) / h[i] - (a[i] - a[i - 1]) / h[i - 1]);
        }
        let mut l = vec![1.0f64; n];
        let mut mu = vec![0.0f64; n];
        let mut z = vec![0.0f64; n];
        for i in 1..m {
            l[i] = 2.0 * (s[i + 1] - s[i - 1]) - h[i - 1] * mu[i - 1];
            if l[i].abs() < 1e-12 {
                l[i] = 1e-12;
            }
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }
        let mut c = vec![0.0f64; n];
        let mut b = vec![0.0f64; m];
        let mut d = vec![0.0f64; m];
        for j in (0..m).rev() {
            c[j] = z[j] - mu[j] * c[j + 1];
            b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
        }
        (a, b, c, d)
    }

    fn new(pts: &[[f32; 2]]) -> Self {
        let n = pts.len();
        let mut s = Vec::with_capacity(n);
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        s.push(0.0f64);
        xs.push(pts[0][0] as f64);
        ys.push(pts[0][1] as f64);
        let mut acc = 0.0f64;
        for i in 1..n {
            let dx = (pts[i][0] - pts[i - 1][0]) as f64;
            let dy = (pts[i][1] - pts[i - 1][1]) as f64;
            acc += dx.hypot(dy).max(1e-6);
            s.push(acc);
            xs.push(pts[i][0] as f64);
            ys.push(pts[i][1] as f64);
        }
        let (ax, bx, cx, dx) = Self::fit_1d(&s, &xs);
        let (ay, by, cy, dy) = Self::fit_1d(&s, &ys);
        Self { s, ax, bx, cx, dx, ay, by, cy, dy }
    }

    #[inline]
    fn total_len(&self) -> f64 {
        *self.s.last().unwrap_or(&0.0)
    }

    #[inline]
    fn eval(&self, t: f64) -> [f32; 2] {
        let m = self.s.len().saturating_sub(1);
        if m == 0 {
            return [self.ax[0] as f32, self.ay[0] as f32];
        }
        let mut i = 0usize;
        while i + 1 < m && t > self.s[i + 1] {
            i += 1;
        }
        let dt = t - self.s[i];
        let x = self.ax[i] + dt * (self.bx[i] + dt * (self.cx[i] + dt * self.dx[i]));
        let y = self.ay[i] + dt * (self.by[i] + dt * (self.cy[i] + dt * self.dy[i]));
        [x as f32, y as f32]
    }
}

fn spline_subdivide_uniform(pts: &[[f32; 2]], n_sub: usize, out: &mut Vec<[f32; 2]>) {
    let sp = NaturalSpline2D::new(pts);
    let n = pts.len();
    for i in 0..(n - 1) {
        out.push(pts[i]);
        let s0 = sp.s[i];
        let ds = sp.s[i + 1] - s0;
        for k in 1..=n_sub {
            let t = s0 + ds * (k as f64 / (n_sub + 1) as f64);
            out.push(sp.eval(t));
        }
    }
    out.push(pts[n - 1]);
}

fn spline_sample_uniform_interior(pts: &[[f32; 2]], m_interior: usize, out: &mut Vec<[f32; 2]>) {
    let sp = NaturalSpline2D::new(pts);
    let total = sp.total_len();
    for k in 1..=m_interior {
        out.push(sp.eval(total * (k as f64 / (m_interior + 1) as f64)));
    }
}

fn spline_sample_custom_t_interior(pts: &[[f32; 2]], t_list: &[f64], out: &mut Vec<[f32; 2]>) {
    let sp = NaturalSpline2D::new(pts);
    let total = sp.total_len();
    for &t in &t_list[1..(t_list.len() - 1)] {
        out.push(sp.eval(total * t));
    }
}

fn spline_piecewise_seg_t_interior(pts3: &[[f32; 2]; 3], seg0_t: &[f64], seg1_t: &[f64], out: &mut Vec<[f32; 2]>) {
    let sp = NaturalSpline2D::new(pts3);
    for &t in &seg0_t[1..] {
        out.push(sp.eval(sp.s[0] + t * (sp.s[1] - sp.s[0])));
    }
    for &t in &seg1_t[..(seg1_t.len() - 1)] {
        out.push(sp.eval(sp.s[1] + t * (sp.s[2] - sp.s[1])));
    }
}

#[inline]
fn lerp2(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[inline]
fn add2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn mul2(a: [f32; 2], s: f32) -> [f32; 2] {
    [a[0] * s, a[1] * s]
}

#[inline]
fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Resample an open polyline to `count` chord-length uniform points including endpoints.
fn resample_polyline(pts: &[[f32; 2]], count: usize) -> Vec<[f32; 2]> {
    if pts.len() < 2 || count < 2 {
        return vec![pts.first().copied().unwrap_or([0.0, 0.0]); count];
    }
    let sp = NaturalSpline2D::new(pts);
    let total = sp.total_len();
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let t = total * (k as f64 / (count - 1) as f64);
        out.push(sp.eval(t));
    }
    out
}

/// Resolve dense 194-point cranial landmarks: prefers native `Landmark194` output when present
/// and finite, falling back to anatomical synthesis from 106-point landmarks.
pub(crate) fn resolve_194_points(face: &Face, frame: Option<&FaceFrame>) -> Option<[[f32; 2]; 194]> {
    if let Some(pts) = face.landmarks_194.as_ref() {
        if pts.len() == 194 && pts.iter().flatten().all(|v| v.is_finite()) {
            let mut arr = [[0.0f32; 2]; 194];
            arr.copy_from_slice(pts);
            return Some(arr);
        }
    }
    let fr = match frame {
        Some(f) if face.landmarks.len() == 106 => f,
        _ => return None,
    };
    Some(synthesize_194_from_106(face, fr))
}

/// Synthesize canonical 194-point dense facial layout directly from 106-point landmarks.
fn synthesize_194_from_106(face: &Face, frame: &FaceFrame) -> [[f32; 2]; 194] {
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let bw = frame.bw.max(8.0);
    let fh = frame.fh.max(8.0);
    let mut p = [[0.0f32; 2]; 194];

    // 1. Eyebrows (0..8 left outer->top->inner->bot, 9..17 right outer->top->inner->bot)
    let lb_out = lm[43];
    let lb_mid_t = lm[45];
    let lb_in = lm[46];
    let lb_thick = (0.042 * frame.iod).max(2.0);
    let lb_top = resample_polyline(&[lb_out, lm[44], lb_mid_t, lerp2(lb_mid_t, lb_in, 0.5), lb_in], 5);
    for i in 0..5 {
        p[i] = lb_top[i];
    }
    p[5] = add2(lb_in, mul2(ey, lb_thick));
    p[6] = add2(lb_top[3], mul2(ey, lb_thick));
    p[7] = add2(lb_top[2], mul2(ey, lb_thick));
    p[8] = add2(lb_top[1], mul2(ey, lb_thick * 0.8));

    let rb_out = lm[101];
    let rb_mid_t = lm[98];
    let rb_in = lm[97];
    let rb_top = resample_polyline(&[rb_out, lm[99], rb_mid_t, lerp2(rb_mid_t, rb_in, 0.5), rb_in], 5);
    for i in 0..5 {
        p[9 + i] = rb_top[i];
    }
    p[14] = add2(rb_in, mul2(ey, lb_thick));
    p[15] = add2(rb_top[3], mul2(ey, lb_thick));
    p[16] = add2(rb_top[2], mul2(ey, lb_thick));
    p[17] = add2(rb_top[1], mul2(ey, lb_thick * 0.8));

    // 2. Left eye (18..25 rim outer->top->inner->bot, 26 pupil) & Right eye (36..43, 44 pupil)
    let build_eye = |out_c: [f32; 2], top_c: [f32; 2], in_c: [f32; 2], bot_c: [f32; 2], pupil: [f32; 2]| -> [[f32; 2]; 9] {
        let top5 = resample_polyline(&[out_c, top_c, in_c], 5);
        let bot5 = resample_polyline(&[in_c, bot_c, out_c], 5);
        [top5[0], top5[1], top5[2], top5[3], top5[4], bot5[1], bot5[2], bot5[3], pupil]
    };
    let le9 = build_eye(lm[35], lm[40], lm[39], lm[33], lm[38]);
    p[18..27].copy_from_slice(&le9);
    p[27..36].fill(le9[8]);
    let re9 = build_eye(lm[93], lm[94], lm[89], lm[87], lm[88]);
    p[36..45].copy_from_slice(&re9);
    p[45..54].fill(re9[8]);

    // 3. Nose (54..58 bridge->tip->subnasale, 59..65 left flank/wing/nostril, 66..72 right)
    p[54] = lm[72];
    p[55] = lm[73];
    p[56] = lm[74];
    p[57] = lm[86];
    p[58] = lm[80];
    let nw_half = (0.30 * frame.nose_w).max(3.0);
    let l_flank = resample_polyline(
        &[sub2(lm[72], mul2(ex, nw_half)), sub2(lm[74], mul2(ex, nw_half * 1.15)), lm[77]],
        5,
    );
    p[59..64].copy_from_slice(&l_flank);
    p[64] = lerp2(lm[77], lm[78], 0.55);
    p[65] = lm[78];

    let r_flank = resample_polyline(
        &[add2(lm[72], mul2(ex, nw_half)), add2(lm[74], mul2(ex, nw_half * 1.15)), lm[83]],
        5,
    );
    p[66..71].copy_from_slice(&r_flank);
    p[71] = lerp2(lm[83], lm[84], 0.55);
    p[72] = lm[84];

    // 4. Mouth (73..83 upper outer L->R, 84..94 lower outer R->L, 95..106 inner loop, 107..108 chin dimple)
    let m_l = lm[52];
    let m_r = lm[61];
    let m_u_l = lm[63];
    let m_u_c = lm[71];
    let m_u_r = lm[67];
    let m_b_c = lm[53];
    let m_in_c = lerp2(m_u_c, m_b_c, 0.45);
    let up_outer = resample_polyline(
        &[m_l, lerp2(m_l, m_u_l, 0.5), m_u_l, m_u_c, m_u_r, lerp2(m_u_r, m_r, 0.5), m_r],
        11,
    );
    p[73..84].copy_from_slice(&up_outer);
    let lo_l = [0.5 * (m_l[0] + m_b_c[0]), m_b_c[1] * 0.72 + m_l[1] * 0.28];
    let lo_r = [0.5 * (m_r[0] + m_b_c[0]), m_b_c[1] * 0.72 + m_r[1] * 0.28];
    let lo_outer = resample_polyline(&[m_r, lo_r, m_b_c, lo_l, m_l], 13);
    p[84..95].copy_from_slice(&lo_outer[1..12]);
    let in_l = lerp2(m_l, m_in_c, 0.14);
    let in_r = lerp2(m_r, m_in_c, 0.14);
    let in_up = resample_polyline(&[in_l, lerp2(in_l, m_in_c, 0.5), m_in_c, lerp2(m_in_c, in_r, 0.5), in_r], 7);
    p[95..102].copy_from_slice(&in_up);
    let in_lo_c = add2(m_in_c, mul2(ey, (0.14 * frame.mouth_half_h).max(1.0)));
    let in_lo = resample_polyline(&[in_r, lerp2(in_r, in_lo_c, 0.5), in_lo_c, lerp2(in_lo_c, in_l, 0.5), in_l], 7);
    p[102..107].copy_from_slice(&in_lo[1..6]);

    // 5. Outer jaw contour (109..141, 33 pts: exact 1:1 with InsightFace 2D-106 contour)
    const JAW_33: [usize; 33] = [
        1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0,
        24, 23, 22, 21, 20, 19, 18, 32, 31, 30, 29, 28, 27, 26, 25, 17,
    ];
    for (k, &idx) in JAW_33.iter().enumerate() {
        p[109 + k] = lm[idx];
    }
    // Chin dimple midline anchors (107, 108) between lower lip (89) and chin tip (125)
    p[107] = lerp2(p[89], p[125], 0.36);
    p[108] = lerp2(p[89], p[125], 0.68);

    // 6. Forehead arch (142..164, 23 pts sweeping right temple -> top -> left temple) + midline 191..193
    let t_r = p[141];
    let t_l = p[109];
    let t_mid = lerp2(t_l, t_r, 0.5);
    let arch_rx = (0.5 * dist2(t_l, t_r)).max(0.46 * bw);
    let arch_ry = (0.56 * fh).max(0.48 * bw);
    for k in 0..23 {
        let phi = std::f32::consts::PI * (k as f32 / 22.0); // 0=right temple .. pi=left temple
        let px = arch_rx * phi.cos();
        let py = -arch_ry * phi.sin();
        p[142 + k] = add2(t_mid, add2(mul2(ex, px), mul2(ey, py)));
    }
    let top_fh = p[153];
    let glabella = lerp2(p[5], p[14], 0.5);
    p[165..191].fill(lerp2(glabella, top_fh, 0.5));
    p[191] = lerp2(glabella, top_fh, 0.25);
    p[192] = lerp2(glabella, top_fh, 0.50);
    p[193] = lerp2(glabella, top_fh, 0.75);

    p
}

fn preprocess_194(pts_in: &[[f32; 2]; 194]) -> [[f32; 2]; 194] {
    let mut pts = *pts_in;
    let p57 = pts[57];
    let p109 = pts[109];
    let p141 = pts[141];
    let d = sub2(p109, p141);
    let l = d[0].hypot(d[1]);
    if l < 1e-6 {
        return pts;
    }
    let u = [d[0] / l, d[1] / l];
    let proj = |pt: [f32; 2]| -> f32 { (pt[0] - p141[0]) * u[0] + (pt[1] - p141[1]) * u[1] };
    let proj57 = proj(p57);
    const PAIRS: [(usize, usize); 6] = [(60, 67), (61, 68), (62, 69), (63, 70), (64, 71), (65, 72)];
    if 2.0 * proj57 > l {
        for &(li, ri) in &PAIRS {
            let dl = proj(pts_in[li]) - proj57;
            let dr = (proj57 - proj(pts_in[ri])).max(0.0);
            if dr > 8.0 * dl {
                let s = 0.125 * dr - dl;
                pts[li] = add2(pts[li], mul2(u, s));
            }
        }
        let p63p = proj(pts[63]);
        let p117p = proj(pts[117]);
        if p63p > p117p {
            let sh = mul2(u, 2.0 * (p63p - p117p));
            for pt in &mut pts[109..125] {
                *pt = add2(*pt, sh);
            }
            for pt in &mut pts[154..165] {
                *pt = add2(*pt, sh);
            }
        }
    } else {
        for &(li, ri) in &PAIRS {
            let dr = proj57 - proj(pts_in[ri]);
            let dl = (proj(pts_in[li]) - proj57).max(0.0);
            if dl > 8.0 * dr {
                let s = 0.125 * dl - dr;
                pts[ri] = sub2(pts[ri], mul2(u, s));
            }
        }
        let p70p = proj(pts[70]);
        let p133p = proj(pts[133]);
        if p133p > p70p {
            let sh = mul2(u, 2.0 * (p133p - p70p));
            for pt in &mut pts[126..153] {
                *pt = sub2(*pt, sh);
            }
        }
    }
    pts
}

fn point_to_line_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let ab = sub2(b, a);
    let denom = ab[0].hypot(ab[1]);
    if denom < 1e-8 {
        return 0.0;
    }
    ((p[0] - a[0]) * ab[1] - (p[1] - a[1]) * ab[0]).abs() / denom
}

fn check_eye_close(pts: &[[f32; 2]; 194], eye_ids: &[usize], a_idx: usize, b_idx: usize, w_a: usize, w_b: usize) -> bool {
    let thresh = 0.1 * dist2(pts[w_a], pts[w_b]);
    let a = pts[a_idx];
    let b = pts[b_idx];
    eye_ids.iter().any(|&i| point_to_line_dist(pts[i], a, b) <= thresh)
}

fn expand_194_to_526(pts: &[[f32; 2]; 194], for_scale: bool, ring_step: f32, yaw_deg: f32, rc: &[f32; 8]) -> [[f32; 2]; NUM_VERTS] {
    let mut out = Vec::with_capacity(NUM_VERTS);

    // Block 1: Eyebrows [0..19] (20 verts)
    let ext_brow = |p3: [f32; 2], p4: [f32; 2], p5: [f32; 2], p6: [f32; 2]| -> [f32; 2] {
        let m1 = lerp2(p4, p5, 0.5);
        let m2 = lerp2(p3, p6, 0.5);
        let mid = lerp2(m1, m2, 0.5);
        add2(m1, mul2(sub2(m1, mid), 0.5))
    };
    out.extend_from_slice(&pts[0..5]);
    out.push(ext_brow(pts[3], pts[4], pts[5], pts[6]));
    out.extend_from_slice(&pts[5..14]);
    out.push(ext_brow(pts[12], pts[13], pts[14], pts[15]));
    out.extend_from_slice(&pts[14..18]);

    // Block 2 & 3: Left & Right eyes [20..36] and [37..53] (17 + 17 verts)
    let mut tmp = Vec::with_capacity(16);
    for &(start, pupil) in &[(18usize, 26usize), (36usize, 44usize)] {
        tmp.clear();
        spline_subdivide_uniform(&pts[start..start + 5], 1, &mut tmp);
        out.extend_from_slice(&tmp);
        tmp.clear();
        let bot5 = [pts[start + 4], pts[start + 5], pts[start + 6], pts[start + 7], pts[start]];
        spline_subdivide_uniform(&bot5, 1, &mut tmp);
        out.extend_from_slice(&tmp[1..8]);
        out.push(pts[pupil]);
    }

    // Block 4: Nose [54..73] (20 verts)
    out.push(lerp2(out[5], out[15], 0.5));
    out.extend_from_slice(&pts[54..73]);

    // Block 5: Mouth [74..107] (34 verts)
    out.extend_from_slice(&pts[73..107]);

    // Block 6: Nasolabial/philtrum arc (7) + 56 outer contour [108..170]
    let arc_ctrl = [
        lerp2(pts[73], pts[63], 0.5),
        lerp2(pts[78], pts[58], 0.5),
        lerp2(pts[83], pts[70], 0.5),
    ];
    spline_subdivide_uniform(&arc_ctrl, 2, &mut out);
    out.extend_from_slice(&pts[109..165]);

    // Block 7: Left cheek [171..190] (20 verts)
    out.push(lerp2(pts[18], pts[109], 0.5));
    let mut ml = [
        lerp2(pts[111], pts[60], 0.5),
        lerp2(pts[112], pts[61], 0.5),
        lerp2(pts[113], pts[62], 0.5),
        lerp2(pts[114], pts[63], 0.5),
    ];
    if yaw_deg > -25.0 {
        for (k, &cnt) in [5usize, 4, 3, 3].iter().enumerate() {
            let ctrl = [pts[111 + k], ml[k], pts[60 + k]];
            spline_sample_uniform_interior(&ctrl, cnt, &mut out);
        }
    } else {
        if check_eye_close(pts, &[18, 25, 24, 23, 22], 111, 60, 18, 22) {
            ml[0] = lerp2(ml[0], ml[1], 0.5);
            ml[1] = lerp2(ml[1], ml[2], 0.5);
            ml[2] = lerp2(ml[2], ml[3], 0.5);
        }
        let tvs: [&[f64]; 4] = [
            &[0.0, 0.25, 0.55, 0.7, 0.8, 0.9, 1.0],
            &[0.0, 0.25, 0.6, 0.8, 0.9, 1.0],
            &[0.0, 0.25, 0.65, 0.9, 1.0],
            &[0.0, 0.25, 0.65, 0.9, 1.0],
        ];
        for (k, tv) in tvs.iter().enumerate() {
            let ctrl = [pts[111 + k], ml[k], pts[60 + k]];
            spline_sample_custom_t_interior(&ctrl, tv, &mut out);
        }
    }
    let o108 = out[108];
    out.push(lerp2(pts[116], o108, 1.0 / 3.0));
    out.push(lerp2(pts[116], o108, 2.0 / 3.0));
    out.push(lerp2(pts[118], pts[73], 1.0 / 3.0));
    out.push(lerp2(pts[118], pts[73], 2.0 / 3.0));

    // Block 8: Right cheek [191..210] (20 verts)
    out.push(lerp2(pts[36], pts[141], 0.5));
    let mut mr = [
        lerp2(pts[139], pts[67], 0.5),
        lerp2(pts[138], pts[68], 0.5),
        lerp2(pts[137], pts[69], 0.5),
        lerp2(pts[136], pts[70], 0.5),
    ];
    if yaw_deg < 25.0 {
        for (k, &cnt) in [5usize, 4, 3, 3].iter().enumerate() {
            let ctrl = [pts[139 - k], mr[k], pts[67 + k]];
            spline_sample_uniform_interior(&ctrl, cnt, &mut out);
        }
    } else {
        if check_eye_close(pts, &[36, 43, 42, 41, 40], 139, 67, 36, 40) {
            mr[0] = lerp2(mr[0], mr[1], 0.5);
            mr[1] = lerp2(mr[1], mr[2], 0.5);
            mr[2] = lerp2(mr[2], mr[3], 0.5);
        }
        let tvs: [&[f64]; 4] = [
            &[0.0, 0.25, 0.55, 0.7, 0.8, 0.9, 1.0],
            &[0.0, 0.25, 0.6, 0.8, 0.9, 1.0],
            &[0.0, 0.25, 0.65, 0.9, 1.0],
            &[0.0, 0.25, 0.65, 0.9, 1.0],
        ];
        for (k, tv) in tvs.iter().enumerate() {
            let ctrl = [pts[139 - k], mr[k], pts[67 + k]];
            spline_sample_custom_t_interior(&ctrl, tv, &mut out);
        }
    }
    let o114 = out[114];
    out.push(lerp2(pts[134], o114, 1.0 / 3.0));
    out.push(lerp2(pts[134], o114, 2.0 / 3.0));
    out.push(lerp2(pts[132], pts[83], 1.0 / 3.0));
    out.push(lerp2(pts[132], pts[83], 2.0 / 3.0));

    // Block 9: Chin [211..224] (14 verts)
    let dl = mul2(sub2(pts[92], pts[122]), 0.3333);
    let dr = mul2(sub2(pts[86], pts[128]), 0.3333);
    let chin1 = [out[189], add2(pts[122], dl), pts[108], add2(pts[128], dr), out[209]];
    let chin2 = [out[190], add2(pts[122], mul2(dl, 2.0)), pts[107], add2(pts[128], mul2(dr, 2.0)), out[210]];
    tmp.clear();
    spline_subdivide_uniform(&chin1, 1, &mut tmp);
    out.extend_from_slice(&tmp[1..8]);
    tmp.clear();
    spline_subdivide_uniform(&chin2, 1, &mut tmp);
    out.extend_from_slice(&tmp[1..8]);

    // Block 10: Forehead [225..245] (21 verts)
    let f_arcs: [([usize; 3], &[f64], &[f64], &[f64], &[f64]); 3] = [
        (
            [158, 193, 148],
            &[0.0, 0.33, 0.67], &[0.0, 0.33, 0.67, 1.0],
            &[0.0, 0.1, 0.5, 1.0], &[0.0, 0.5, 0.9],
        ),
        (
            [160, 192, 146],
            &[0.0, 0.25, 0.5, 0.75], &[0.0, 0.25, 0.5, 0.75, 1.0],
            &[0.0, 0.1, 0.35, 0.7, 1.0], &[0.0, 0.3, 0.65, 0.9],
        ),
        (
            [162, 191, 144],
            &[0.0, 0.2, 0.4, 0.6, 0.8], &[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            &[0.0, 0.05, 0.2, 0.5, 0.7, 1.0], &[0.0, 0.3, 0.5, 0.8, 0.95],
        ),
    ];
    for (ids, s0_norm, s1_norm, s1_pos, s0_neg) in f_arcs {
        let ctrl = [pts[ids[0]], pts[ids[1]], pts[ids[2]]];
        let s0 = if yaw_deg <= -25.0 { s0_neg } else { s0_norm };
        let s1 = if yaw_deg >= 25.0 { s1_pos } else { s1_norm };
        spline_piecewise_seg_t_interior(&ctrl, s0, s1, &mut out);
    }

    // Block 11: 5 outer rings × 56 contour vertices [246..525] (280 verts)
    let (cx, cy, m00, m01, m10, m11) = if for_scale {
        (pts[57][0], pts[57][1], 1.0f32, 0.0f32, 0.0f32, 1.0f32)
    } else {
        let cx = 0.5 * (pts[139][0] + pts[111][0]);
        let cy = 0.5 * (pts[153][1] + pts[125][1]);
        let vx = pts[141][0] - pts[109][0];
        let vy = pts[141][1] - pts[109][1];
        let vlen = vx.hypot(vy).max(1e-8);
        let dot_v = ((vx * rc[1] + rc[0] * vy) / (vlen * rc[2])).clamp(-1.0, 1.0);
        let ang = dot_v.acos();
        let phi = if vy * rc[1] + vx * rc[3] < 0.0 { ang } else { -ang };
        let (sp, cp) = phi.sin_cos();
        let v28 = sp * rc[6] * 0.5;
        let v26 = sp * rc[5] * 0.5;
        let v36 = cp * rc[4] * 0.5;
        let v32 = cp * rc[7] * 0.5;
        (
            cx,
            cy,
            v32 * cp + v26 * sp,
            v28 * cp + v36 * sp,
            v32 * (-sp) + v26 * cp,
            v28 * (-sp) + v36 * cp,
        )
    };
    let contour_base: Vec<[f32; 2]> = out[115..171].to_vec();
    for ring in 1..=5 {
        let step = ring as f32 * ring_step;
        for &c in &contour_base {
            let dx = (c[0] - cx) * step;
            let dy = (c[1] - cy) * step;
            out.push([dx * m00 + dy * m01 + c[0], dx * m10 + dy * m11 + c[1]]);
        }
    }

    debug_assert_eq!(out.len(), NUM_VERTS);
    let mut arr = [[0.0f32; 2]; NUM_VERTS];
    arr.copy_from_slice(&out[..NUM_VERTS]);
    arr
}

fn compute_vertex_scales(atlas: &FaceUvAtlas, scale_526: &[[f32; 2]; NUM_VERTS]) -> [[f32; 2]; NUM_VERTS] {
    let mut sum_area = [0.0f32; NUM_VERTS];
    let mut cnt_area = [0u16; NUM_VERTS];

    for (t_idx, &[i0, i1, i2]) in atlas.tris.iter().enumerate() {
        let ref_inv = atlas.ref_inv_sqrt_area[t_idx];
        if ref_inv == 0.0 {
            continue;
        }
        let p0 = scale_526[i0 as usize];
        let p1 = scale_526[i1 as usize];
        let p2 = scale_526[i2 as usize];
        let a = dist2(p0, p1);
        let b = dist2(p1, p2);
        let c = dist2(p2, p0);
        let s = 0.5 * (a + b + c);
        let v = s * (s - a) * (s - b) * (s - c);
        let area = if v > 0.0 { v.sqrt() } else { 0.0 };
        let ratio = if area > 0.0 { area.sqrt() * ref_inv } else { 0.0 };
        for idx in [i0 as usize, i1 as usize, i2 as usize] {
            sum_area[idx] += ratio;
            cnt_area[idx] += 1;
        }
    }

    let mut scales = [[1.0f32; 2]; NUM_VERTS];
    let p55 = scale_526[55];
    for v in 0..NUM_VERTS {
        if cnt_area[v] > 0 {
            scales[v][0] = sum_area[v] / cnt_area[v] as f32;
            scales[v][1] = dist2(p55, scale_526[v]) * atlas.ref_inv_dist_v55[v];
        }
    }
    // Avoid zero-scale pinch singularity at nose-tip vertex 55 (`dist2(p55, p55) == 0`).
    let mut sum55 = 0.0f32;
    let mut cnt55 = 0u32;
    for &[a, b, c] in &atlas.tris {
        let tri = [a as usize, b as usize, c as usize];
        if tri.contains(&55) {
            for &nv in &tri {
                if nv != 55 && cnt_area[nv] > 0 && scales[nv][1] > 0.0 {
                    sum55 += scales[nv][1];
                    cnt55 += 1;
                }
            }
        }
    }
    if cnt55 > 0 {
        scales[55][1] = sum55 / cnt55 as f32;
    } else if cnt_area[55] > 0 {
        scales[55][1] = scales[55][0];
    }

    // Inner-lip symmetrization prevents closed-mouth collapse.
    let avg = |a: [f32; 2], b: [f32; 2]| [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
    let a0 = avg(scales[75], scales[94]);
    scales[74] = a0;
    scales[96] = a0;
    let a1 = avg(scales[77], scales[93]);
    let a2 = avg(scales[78], scales[91]);
    scales[97] = a1;
    scales[98] = a2;
    scales[106] = a2;
    scales[107] = a1;
    let b1 = avg(scales[79], scales[90]);
    let b2 = avg(scales[80], scales[89]);
    scales[99] = b1;
    scales[100] = b2;
    scales[104] = b2;
    scales[105] = b1;
    let c1 = avg(scales[82], scales[87]);
    scales[101] = c1;
    scales[103] = c1;
    let d1 = avg(scales[83], scales[85]);
    scales[84] = d1;
    scales[102] = d1;

    for ring in 1..=5 {
        let t = ring as f32 / 5.0;
        let w = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        let start = 246 + (ring - 1) * 56;
        for v in start..(start + 56) {
            scales[v][0] *= w;
            scales[v][1] *= w;
        }
    }
    scales
}

fn blur_280_separable(canvas: &mut [[f32; 2]; CANVAS_N * CANVAS_N]) {
    let mut tmp = vec![[0.0f32; 2]; CANVAS_N * CANVAS_N];
    for y in 0..CANVAS_N {
        let row = y * CANVAS_N;
        for x in 0..CANVAS_N {
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            for (k, &w) in BLUR_9TAP.iter().enumerate() {
                let xi = (x as isize + k as isize - 4).clamp(0, CANVAS_N as isize - 1) as usize;
                let p = canvas[row + xi];
                sx += p[0] * w;
                sy += p[1] * w;
            }
            tmp[row + x] = [sx, sy];
        }
    }
    for y in 0..CANVAS_N {
        for x in 0..CANVAS_N {
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            for (k, &w) in BLUR_9TAP.iter().enumerate() {
                let yi = (y as isize + k as isize - 4).clamp(0, CANVAS_N as isize - 1) as usize;
                let p = tmp[yi * CANVAS_N + x];
                sx += p[0] * w;
                sy += p[1] * w;
            }
            canvas[y * CANVAS_N + x] = [sx, sy];
        }
    }
}

#[inline]
fn sample_canvas_bilinear(canvas: &[[f32; 2]; CANVAS_N * CANVAS_N], u: f32, v: f32) -> [f32; 2] {
    let x = (u * CANVAS_N as f32 - 0.5).clamp(0.0, (CANVAS_N - 1) as f32);
    let y = (v * CANVAS_N as f32 - 0.5).clamp(0.0, (CANVAS_N - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(CANVAS_N - 1);
    let y1 = (y0 + 1).min(CANVAS_N - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let c00 = canvas[y0 * CANVAS_N + x0];
    let c10 = canvas[y0 * CANVAS_N + x1];
    let c01 = canvas[y1 * CANVAS_N + x0];
    let c11 = canvas[y1 * CANVAS_N + x1];
    let tx = [c00[0] + (c10[0] - c00[0]) * fx, c00[1] + (c10[1] - c00[1]) * fx];
    let bx = [c01[0] + (c11[0] - c01[0]) * fx, c01[1] + (c11[1] - c01[1]) * fx];
    [tx[0] + (bx[0] - tx[0]) * fy, tx[1] + (bx[1] - tx[1]) * fy]
}

#[derive(Clone, Copy)]
enum GuardMode {
    /// Contour-only (`v_face`, `chin_tuck`): lock organs + lock collar/earrings/bg.
    Contour,
    /// Face proportions (`short_face`, `philtrum`, `mid_face`, `lower_face`): move face+organs together, lock bg/collar.
    WholeFace,
    /// Mouth contour (`mouth_m`): keep within face + attenuate teeth distortion.
    Mouth,
}

/// Pre-rasterized canonical UV-mesh backward displacement layer for one face at field resolution.
pub(crate) struct UvMeshField {
    fw: usize,
    fh: usize,
    /// Conservative source-pixel bounding box `[x0, y0, x1, y1]`.
    bounds: [f32; 4],
    /// Backward displacement `(dx, dy)` in full source pixels, length `fw * fh * 2`.
    xy: Vec<f32>,
    /// True when `AtlasSlot::FaceLift` (`Grid_2005`) handled `face_slim` in this field.
    pub(crate) has_face_lift: bool,
}

impl UvMeshField {
    /// Build and rasterize active canonical UV-atlas displacements for one face.
    /// Returns `None` when none of the UV-atlas sliders are active.
    pub(crate) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        use_neural_slim: bool,
        sw: f32,
        sh: f32,
        fw: usize,
        fh: usize,
    ) -> Option<Self> {
        let pts194_raw = resolve_194_points(face, Some(frame))?;
        let v_l = ((p.v_face + p.v_face_left) / 100.0).clamp(-1.0, 1.25);
        let v_r = ((p.v_face + p.v_face_right) / 100.0).clamp(-1.0, 1.25);
        let slim_l = ((p.face_slim + p.face_slim_left) / 100.0).clamp(-1.0, 1.25);
        let slim_r = ((p.face_slim + p.face_slim_right) / 100.0).clamp(-1.0, 1.25);
        let ct = (p.chin_tuck / 100.0).clamp(-1.0, 1.0);
        let sf = (p.short_face / 100.0).clamp(-1.0, 1.0);
        let ph = (p.philtrum / 100.0).clamp(-1.0, 1.0);
        let mf = (p.mid_face / 100.0).clamp(-1.0, 1.0);
        let lf = (p.lower_face / 100.0).clamp(-1.0, 1.0);
        let mm = (p.mouth_m / 100.0).clamp(-1.0, 1.0);

        let mut contour_slots: Vec<(AtlasSlot, f32, PartMode)> = Vec::with_capacity(8);
        if v_l > 1e-4 {
            contour_slots.push((AtlasSlot::VFaceLeftPos, v_l, PartMode::Full));
        } else if v_l < -1e-4 {
            contour_slots.push((AtlasSlot::VFaceLeftNeg, -v_l, PartMode::Full));
        }
        if v_r > 1e-4 {
            contour_slots.push((AtlasSlot::VFaceRightPos, v_r, PartMode::Full));
        } else if v_r < -1e-4 {
            contour_slots.push((AtlasSlot::VFaceRightNeg, -v_r, PartMode::Full));
        }
        let mut has_face_lift = false;
        let face_lift_w = if use_neural_slim { 0.78 } else { 1.0 };
        if slim_l.abs() > 1e-4 {
            contour_slots.push((AtlasSlot::FaceLift, slim_l * face_lift_w, PartMode::LeftHalf));
            has_face_lift = true;
        }
        if slim_r.abs() > 1e-4 {
            contour_slots.push((AtlasSlot::FaceLift, slim_r * face_lift_w, PartMode::RightHalf));
            has_face_lift = true;
        }
        let ct_w = ct * 0.68;
        if ct_w > 1e-4 {
            contour_slots.push((AtlasSlot::ChinTuckPos, ct_w, PartMode::Full));
        } else if ct_w < -1e-4 {
            contour_slots.push((AtlasSlot::ChinTuckNeg, -ct_w, PartMode::Full));
        }

        let mut whole_slots: Vec<(AtlasSlot, f32, PartMode)> = Vec::with_capacity(4);
        let sf_w = sf * 0.62;
        if sf_w > 1e-4 {
            whole_slots.push((AtlasSlot::ShortFacePos, sf_w, PartMode::Full));
        } else if sf_w < -1e-4 {
            whole_slots.push((AtlasSlot::ShortFaceNeg, -sf_w, PartMode::Full));
        }
        // Polarity verified against UI & legacy face.rs:
        //   +philtrum shortens philtrum; +mid_face/+lower_face lengthen mid/lower thirds.
        if ph > 1e-4 {
            whole_slots.push((AtlasSlot::PhiltrumPos, ph, PartMode::Full));
        } else if ph < -1e-4 {
            whole_slots.push((AtlasSlot::PhiltrumNeg, -ph, PartMode::Full));
        }
        let mf_w = mf * 0.78;
        if mf_w < -1e-4 {
            whole_slots.push((AtlasSlot::MidFacePos, -mf_w, PartMode::Full));
        } else if mf_w > 1e-4 {
            whole_slots.push((AtlasSlot::MidFaceNeg, mf_w, PartMode::Full));
        }
        let lf_w = lf * 0.68;
        if lf_w < -1e-4 {
            whole_slots.push((AtlasSlot::LowerFacePos, -lf_w, PartMode::Full));
        } else if lf_w > 1e-4 {
            whole_slots.push((AtlasSlot::LowerFaceNeg, lf_w, PartMode::Full));
        }

        let mut mouth_slots: Vec<(AtlasSlot, f32, PartMode)> = Vec::with_capacity(1);
        if mm.abs() > 1e-4 {
            mouth_slots.push((AtlasSlot::MouthMPos, mm, PartMode::Full));
        }

        if contour_slots.is_empty() && whole_slots.is_empty() && mouth_slots.is_empty() {
            return None;
        }

        let atlas = FaceUvAtlas::global();
        let pts194_pp = preprocess_194(&pts194_raw);

        // Prefer Stage-1 predicted 3D yaw when available; otherwise estimate from bilateral cheek ratio.
        let d_l = dist2(pts194_raw[54], pts194_raw[109]);
        let d_r = dist2(pts194_raw[54], pts194_raw[141]);
        let yaw_deg = face
            .pose_euler
            .map(|e| e[1])
            .filter(|y| y.is_finite())
            .unwrap_or_else(|| {
                let yaw_ratio = ((d_l - d_r) / (d_l + d_r).max(1.0)).clamp(-0.9, 0.9);
                yaw_ratio * 65.0
            });
        let yaw_damp = 0.5 + 0.5 * (d_l.min(d_r) / d_l.max(d_r).max(1e-6));

        let live_526 = expand_194_to_526(&pts194_pp, false, 0.1, yaw_deg, &atlas.ring_consts);
        let scale_526 = expand_194_to_526(&pts194_raw, true, 0.1, yaw_deg, &atlas.ring_consts);
        let v_scales = compute_vertex_scales(atlas, &scale_526);

        let dv = sub2(pts194_raw[141], pts194_raw[109]);
        let theta = dv[1].atan2(dv[0]);
        let (sin_t, cos_t) = theta.sin_cos();

        let fscale_x = fw as f32 / sw.max(1.0);
        let fscale_y = fh as f32 / sh.max(1.0);

        let mut live_field = [[0.0f32; 2]; NUM_VERTS];
        let mut bx0 = f32::INFINITY;
        let mut by0 = f32::INFINITY;
        let mut bx1 = f32::NEG_INFINITY;
        let mut by1 = f32::NEG_INFINITY;
        for i in 0..NUM_VERTS {
            let sx = live_526[i][0];
            let sy = live_526[i][1];
            bx0 = bx0.min(sx);
            by0 = by0.min(sy);
            bx1 = bx1.max(sx);
            by1 = by1.max(sy);
            live_field[i] = [sx * fscale_x, sy * fscale_y];
        }

        let mut xy = vec![0.0f32; fw * fh * 2];

        let mut raster_group = |slots: &[(AtlasSlot, f32, PartMode)], mode: GuardMode| {
            if slots.is_empty() {
                return;
            }
            let mut canvas = vec![[0.0f32; 2]; CANVAS_N * CANVAS_N];
            let mut roi_x0 = CANVAS_N;
            let mut roi_y0 = CANVAS_N;
            let mut roi_x1 = 0usize;
            let mut roi_y1 = 0usize;
            for &(slot, strength, part) in slots {
                let g = &atlas.grids[slot as usize];
                let mult_x = strength * g.gain * g.scale_x;
                let mult_y = strength * g.gain * g.scale_y;
                roi_x0 = roi_x0.min(g.rx);
                roi_y0 = roi_y0.min(g.ry);
                roi_x1 = roi_x1.max((g.rx + g.rw).min(CANVAS_N));
                roi_y1 = roi_y1.max((g.ry + g.rh).min(CANVAS_N));
                let x_start = if matches!(part, PartMode::RightHalf) {
                    (0..g.rw)
                        .find(|&x| (x as f32 + 0.5) >= 0.5 * g.rw as f32)
                        .unwrap_or(g.rw)
                } else {
                    0
                };
                let x_end = if matches!(part, PartMode::LeftHalf) {
                    (0..g.rw)
                        .find(|&x| (x as f32 + 0.5) >= 0.5 * g.rw as f32)
                        .unwrap_or(g.rw)
                } else {
                    g.rw
                };
                for y in 0..g.rh {
                    let cy = g.ry + y;
                    if cy >= CANVAS_N {
                        break;
                    }
                    for x in x_start..x_end {
                        let cx = g.rx + x;
                        if cx >= CANVAS_N {
                            break;
                        }
                        let si = (y * g.rw + x) * 2;
                        let di = cy * CANVAS_N + cx;
                        canvas[di][0] += g.data[si] as f32 * mult_x;
                        canvas[di][1] += g.data[si + 1] as f32 * mult_y;
                    }
                }
            }
            let canvas_arr: &mut [[f32; 2]; CANVAS_N * CANVAS_N] =
                canvas.as_mut_slice().try_into().unwrap();
            blur_280_separable(canvas_arr);
            for p in canvas_arr.iter_mut() {
                p[0] *= yaw_damp;
                p[1] *= yaw_damp;
            }
            // Active UV bounding box (with 5-texel blur pad) for fast triangle culling.
            let u_min = roi_x0.saturating_sub(5) as f32 / CANVAS_N as f32;
            let v_min = roi_y0.saturating_sub(5) as f32 / CANVAS_N as f32;
            let u_max = (roi_x1 + 5).min(CANVAS_N) as f32 / CANVAS_N as f32;
            let v_max = (roi_y1 + 5).min(CANVAS_N) as f32 / CANVAS_N as f32;

            struct UvTri {
                p0: [f32; 2],
                p1: [f32; 2],
                p2: [f32; 2],
                uv0: [f32; 2],
                uv1: [f32; 2],
                uv2: [f32; 2],
                s0: [f32; 2],
                s1: [f32; 2],
                s2: [f32; 2],
                inv_det: f32,
                min_x: usize,
                max_x: usize,
                min_y: usize,
                max_y: usize,
            }

            let mut active_tris = Vec::with_capacity(atlas.tris.len());
            for &[i0u, i1u, i2u] in &atlas.tris {
                let (i0, i1, i2) = (i0u as usize, i1u as usize, i2u as usize);
                let uv0 = atlas.canon_uv[i0];
                let uv1 = atlas.canon_uv[i1];
                let uv2 = atlas.canon_uv[i2];
                if uv0[0].max(uv1[0]).max(uv2[0]) < u_min
                    || uv0[0].min(uv1[0]).min(uv2[0]) > u_max
                    || uv0[1].max(uv1[1]).max(uv2[1]) < v_min
                    || uv0[1].min(uv1[1]).min(uv2[1]) > v_max
                {
                    continue;
                }
                let p0 = live_field[i0];
                let p1 = live_field[i1];
                let p2 = live_field[i2];
                let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
                if det.abs() < 1e-6 {
                    continue;
                }
                let min_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0) as usize;
                let max_x = (p0[0].max(p1[0]).max(p2[0]).ceil() as usize).min(fw.saturating_sub(1));
                let min_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0) as usize;
                let max_y = (p0[1].max(p1[1]).max(p2[1]).ceil() as usize).min(fh.saturating_sub(1));
                if min_x > max_x || min_y > max_y {
                    continue;
                }
                active_tris.push(UvTri {
                    p0,
                    p1,
                    p2,
                    uv0,
                    uv1,
                    uv2,
                    s0: v_scales[i0],
                    s1: v_scales[i1],
                    s2: v_scales[i2],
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
            let rows_per_chunk = fh.div_ceil(n_threads).max(1);
            let canvas_ref: &[[f32; 2]; CANVAS_N * CANVAS_N] = &*canvas_arr;
            let tris_ref = &active_tris;

            std::thread::scope(|scope| {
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
                            let uv0 = tri.uv0;
                            let uv1 = tri.uv1;
                            let uv2 = tri.uv2;
                            let s0 = tri.s0;
                            let s1 = tri.s1;
                            let s2 = tri.s2;
                            let inv_det = tri.inv_det;

                            for py_i in ry0..=ry1 {
                                let py = py_i as f32 + 0.5;
                                let row_off = (py_i - y_start) * fw * 2;
                                for px_i in tri.min_x..=tri.max_x {
                                    let px = px_i as f32 + 0.5;
                                    let w0 = ((p1[0] - px) * (p2[1] - py)
                                        - (p2[0] - px) * (p1[1] - py))
                                        * inv_det;
                                    if w0 < -1e-5 {
                                        continue;
                                    }
                                    let w1 = ((p2[0] - px) * (p0[1] - py)
                                        - (p0[0] - px) * (p2[1] - py))
                                        * inv_det;
                                    if w1 < -1e-5 {
                                        continue;
                                    }
                                    let w2 = 1.0 - w0 - w1;
                                    if w2 < -1e-5 {
                                        continue;
                                    }
                                    let ou = w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0];
                                    let ov = w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1];
                                    let raw = sample_canvas_bilinear(canvas_ref, ou, ov);
                                    if raw[0].abs() < 1e-7 && raw[1].abs() < 1e-7 {
                                        continue;
                                    }
                                    let scx = w0 * s0[0] + w1 * s1[0] + w2 * s2[0];
                                    let scy = w0 * s0[1] + w1 * s1[1] + w2 * s2[1];
                                    let ox = raw[0] * scx;
                                    let oy = raw[1] * scy;
                                    let mut dx = cos_t * 1000.0 * ox - sin_t * 1500.0 * oy;
                                    let mut dy = sin_t * 1000.0 * ox + cos_t * 1500.0 * oy;
                                    if let Some(g) = guard {
                                        let fx = px_i as f32;
                                        let fy = py_i as f32;
                                        let allow = match mode {
                                            GuardMode::Contour => {
                                                let k0 = g.contour_at(fx, fy)
                                                    * (1.0 - g.organ_lock_at(fx, fy))
                                                    * (1.0 - g.solid_occ_at(fx, fy));
                                                let sfx = fx + dx * k0 * fscale_x;
                                                let sfy = fy + dy * k0 * fscale_y;
                                                k0 * (1.0 - g.organ_lock_at(sfx, sfy))
                                                    * (1.0 - g.solid_occ_at(sfx, sfy))
                                            }
                                            GuardMode::WholeFace => g.small_face_at(fx, fy),
                                            GuardMode::Mouth => {
                                                g.small_face_at(fx, fy)
                                                    * (1.0 - 0.65 * g.teeth_lock_at(fx, fy))
                                            }
                                        };
                                        dx *= allow;
                                        dy *= allow;
                                    }
                                    let dst = row_off + px_i * 2;
                                    chunk[dst] += dx;
                                    chunk[dst + 1] += dy;
                                }
                            }
                        }
                    });
                }
            });
        };

        raster_group(&contour_slots, GuardMode::Contour);
        raster_group(&whole_slots, GuardMode::WholeFace);
        raster_group(&mouth_slots, GuardMode::Mouth);

        Some(Self {
            fw,
            fh,
            bounds: [bx0 - 8.0, by0 - 8.0, bx1 + 8.0, by1 + 8.0],
            xy,
            has_face_lift,
        })
    }

    #[inline]
    pub(crate) fn eval(&self, sx: f32, sy: f32, fscale_x: f32, fscale_y: f32) -> (f32, f32) {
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
