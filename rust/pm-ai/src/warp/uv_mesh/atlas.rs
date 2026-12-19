//! Static canonical UV-atlas table parsing, vertex scale factors, and 280×280 canvas blending.

use std::sync::OnceLock;

const ATLAS_BYTES: &[u8] = include_bytes!("../assets/face_uv_atlas.bin");

pub(super) const CANVAS_N: usize = 280;
pub(super) const NUM_VERTS: usize = 526;
pub(super) const NUM_TRIS: usize = 994;
pub(super) const N_GRIDS: usize = 16;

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
pub(super) enum PartMode {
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
    pub(super) ring_consts: [f32; 8],
    pub(super) tris: Vec<[u16; 3]>,
    pub(super) canon_uv: Vec<[f32; 2]>,
    ref_inv_sqrt_area: Vec<f32>,
    ref_inv_dist_v55: Vec<f32>,
    /// Pose-adaptive 24-sector outer anchor contour multipliers `[normal, left, right]`.
    pub(crate) head_contour_factors: [[f32; 24]; 3],
    grids: Vec<RoiGrid>,
}

#[inline]
fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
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
        if version != 1 || n_verts != NUM_VERTS || n_tris != NUM_TRIS || n_grids != N_GRIDS {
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
            grids.push(RoiGrid { rx, ry, rw, rh, scale_x, scale_y, gain, data });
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

    pub(super) fn compute_vertex_scales(
        &self,
        scale_526: &[[f32; 2]; NUM_VERTS],
    ) -> [[f32; 2]; NUM_VERTS] {
        let mut sum_area = [0.0f32; NUM_VERTS];
        let mut cnt_area = [0u16; NUM_VERTS];

        for (t_idx, &[i0, i1, i2]) in self.tris.iter().enumerate() {
            let ref_inv = self.ref_inv_sqrt_area[t_idx];
            if ref_inv == 0.0 {
                continue;
            }
            let (p0, p1, p2) = (
                scale_526[i0 as usize],
                scale_526[i1 as usize],
                scale_526[i2 as usize],
            );
            let (a, b, c) = (dist2(p0, p1), dist2(p1, p2), dist2(p2, p0));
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
                scales[v][1] = dist2(p55, scale_526[v]) * self.ref_inv_dist_v55[v];
            }
        }
        // Avoid zero-scale pinch singularity at nose-tip vertex 55 (`dist2(p55, p55) == 0`).
        let mut sum55 = 0.0f32;
        let mut cnt55 = 0u32;
        for &[a, b, c] in &self.tris {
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
        for (ia, ib, [d0, d1]) in [
            (75usize, 94usize, [74usize, 96]),
            (77, 93, [97, 107]),
            (78, 91, [98, 106]),
            (79, 90, [99, 105]),
            (80, 89, [100, 104]),
            (82, 87, [101, 103]),
            (83, 85, [84, 102]),
        ] {
            let v = avg(scales[ia], scales[ib]);
            scales[d0] = v;
            scales[d1] = v;
        }

        // Outer rings 1..=5 attenuate lateral `scales.x` by `max(0, 1 - 0.800001 * ring)`
        // (0.20, 0, 0, 0, 0), keeping `scales.y` so displacement angles stay coherent across tilts.
        for ring in 1..=5 {
            let w = (1.0 - 0.800001 * ring as f32).max(0.0);
            let start = 246 + (ring - 1) * 56;
            for v in start..(start + 56) {
                scales[v][0] *= w;
            }
        }
        scales
    }

    /// Composite active ROI grids onto a 280×280 canvas, apply 9-tap separable blur and yaw
    /// damping, and return `(canvas, [u_min, v_min, u_max, v_max])`.
    pub(super) fn composite_slots(
        &self,
        slots: &[(AtlasSlot, f32, PartMode)],
        yaw_damp: f32,
    ) -> (Vec<[f32; 2]>, [f32; 4]) {
        let mut canvas = vec![[0.0f32; 2]; CANVAS_N * CANVAS_N];
        let (mut roi_x0, mut roi_y0) = (CANVAS_N, CANVAS_N);
        let (mut roi_x1, mut roi_y1) = (0usize, 0usize);

        for &(slot, strength, part) in slots {
            let g = &self.grids[slot as usize];
            let mult_x = strength * g.gain * g.scale_x;
            let mult_y = strength * g.gain * g.scale_y;
            roi_x0 = roi_x0.min(g.rx);
            roi_y0 = roi_y0.min(g.ry);
            roi_x1 = roi_x1.max((g.rx + g.rw).min(CANVAS_N));
            roi_y1 = roi_y1.max((g.ry + g.rh).min(CANVAS_N));
            let mid_x = (0..g.rw)
                .find(|&x| (x as f32 + 0.5) >= 0.5 * g.rw as f32)
                .unwrap_or(g.rw);
            let x_start = if matches!(part, PartMode::RightHalf) { mid_x } else { 0 };
            let x_end = if matches!(part, PartMode::LeftHalf) { mid_x } else { g.rw };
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
        let uv_bounds = [
            roi_x0.saturating_sub(5) as f32 / CANVAS_N as f32,
            roi_y0.saturating_sub(5) as f32 / CANVAS_N as f32,
            (roi_x1 + 5).min(CANVAS_N) as f32 / CANVAS_N as f32,
            (roi_y1 + 5).min(CANVAS_N) as f32 / CANVAS_N as f32,
        ];
        (canvas, uv_bounds)
    }
}

fn blur_280_separable(canvas: &mut [[f32; 2]; CANVAS_N * CANVAS_N]) {
    let mut tmp = vec![[0.0f32; 2]; CANVAS_N * CANVAS_N];
    for y in 0..CANVAS_N {
        let row = y * CANVAS_N;
        for x in 0..CANVAS_N {
            let (mut sx, mut sy) = (0.0f32, 0.0f32);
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
            let (mut sx, mut sy) = (0.0f32, 0.0f32);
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
pub(super) fn sample_canvas_bilinear(
    canvas: &[[f32; 2]; CANVAS_N * CANVAS_N],
    u: f32,
    v: f32,
) -> [f32; 2] {
    let x = (u * CANVAS_N as f32 - 0.5).clamp(0.0, (CANVAS_N - 1) as f32);
    let y = (v * CANVAS_N as f32 - 0.5).clamp(0.0, (CANVAS_N - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(CANVAS_N - 1), (y0 + 1).min(CANVAS_N - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let c00 = canvas[y0 * CANVAS_N + x0];
    let c10 = canvas[y0 * CANVAS_N + x1];
    let c01 = canvas[y1 * CANVAS_N + x0];
    let c11 = canvas[y1 * CANVAS_N + x1];
    let tx = [c00[0] + (c10[0] - c00[0]) * fx, c00[1] + (c10[1] - c00[1]) * fx];
    let bx = [c01[0] + (c11[0] - c01[0]) * fx, c01[1] + (c11[1] - c01[1]) * fx];
    [tx[0] + (bx[0] - tx[0]) * fy, tx[1] + (bx[1] - tx[1]) * fy]
}
