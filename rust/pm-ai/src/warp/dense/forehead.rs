//! F35/36 width (30080/81) and F37/38 height (30082/83), type 1012.
//! PM's arch uses the resolved 194-point layout. The native prepared-point
//! correspondence and per-vertex weights still need same-frame qualification.
use super::cranial_mesh_common::TriangleGridIndex;
use super::SemanticWarpGuard;
use crate::warp::{absolute_pair, add2, dot, mul, sub, uv_mesh::resolve_194_points, FaceFrame, LiquifyParams};
use crate::Face;

// From brow support outwards: the two inner rings, arch, two outer rings.
const RADII: [f32; 5] = [0.6, 0.8, 1.0, 1.2, 1.6];
const COUNT: [usize; 5] = [28, 27, 27, 27, 26];
const TRIANGLES: [[u16; 3]; 235] = topology();

// One fixed half-disk, mirrored for the other side. Join consecutive rings
// by advancing whichever has the next smaller angular coordinate.
const fn topology() -> [[u16; 3]; 235] {
    let mut tris = [[0; 3]; 235];
    let mut n = 0;
    while n < COUNT[0] - 1 {
        tris[n] = [0, (1 + n) as u16, (2 + n) as u16];
        n += 1;
    }
    let mut base = 1;
    let mut ring = 1;
    while ring < COUNT.len() {
        let a = COUNT[ring - 1] - 1;
        let b = COUNT[ring] - 1;
        let mut i = 0;
        let mut j = 0;
        while i < a || j < b {
            let inner = (base + i) as u16;
            let outer = (base + a + 1 + j) as u16;
            if j == b || (i < a && (i + 1) * b <= (j + 1) * a) {
                tris[n] = [inner, outer, inner + 1];
                i += 1;
            } else {
                tris[n] = [inner, outer, outer + 1];
                j += 1;
            }
            n += 1;
        }
        base += a + 1;
        ring += 1;
    }
    tris
}

// Positive half [0,0,-1], negative half [1,0,0]. Double the packed degree once.
fn degree(t: f32) -> f32 {
    let positive = -t.max(0.0);
    let negative = (-t).max(0.0);
    2.0 * (positive + negative)
}

pub(super) struct ForeheadField {
    halves: [Option<TriangleGridIndex>; 2],
    bounds: [f32; 4],
}

impl ForeheadField {
    pub(super) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        sw: f32,
        sh: f32,
    ) -> Option<Self> {
        let width = absolute_pair(p.forehead_width, p.forehead_width_left, p.forehead_width_right).map(degree);
        let height = absolute_pair(p.forehead_height, p.forehead_height_left, p.forehead_height_right).map(degree);
        if width == [0.; 2] && height == [0.; 2] {
            return None;
        }
        let pts = resolve_194_points(face, Some(frame))?;
        let origin = mul(add2(frame.le, frame.re), 0.5);
        let apex = sub(pts[153], origin);
        // Only common vertical motion reaches the seam. A unilateral edit
        // therefore pins the midline, including the inactive half's boundary.
        let seam = if height[0] * height[1] > 0.0 {
            height[0].signum() * height[0].abs().min(height[1].abs())
        } else {
            0.0
        };
        let mut bounds = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let halves = std::array::from_fn(|side| {
            if width[side] == 0. && height[side] == 0. {
                return None;
            }
            let (sign, yaw) = if side == 0 { (-1., frame.yaw_l) } else { (1., frame.yaw_r) };
            let anchor = |i: usize| pts[if side == 0 { 153 + i } else { 153 - i }];
            let mut src = [origin; 136];
            let mut dst = src;
            let mut v = 1;
            for (ring, radius) in RADII.into_iter().enumerate() {
                for k in 0..COUNT[ring] {
                    let u = k as f32 / (COUNT[ring] - 1) as f32;
                    let pos = 11.0 * u;
                    let i = (pos as usize).min(10);
                    let arch = add2(anchor(i), mul(sub(anchor(i + 1), anchor(i)), pos - i as f32));
                    let ray = sub(arch, origin);
                    src[v] = add2(origin, mul(ray, radius));
                    // Type 1012 weights each axis over the outer 20 source pixels.
                    let edge = |v: f32, size: f32| (v.min(size - v) * 0.05).clamp(0., 1.);
                    let border = edge(src[v][0], sw) * edge(src[v][1], sh);
                    let fade = [0., 0.5, 1., 0.5, 0.][ring] * border;
                    let lateral = (std::f32::consts::PI * u).sin().max(0.);
                    let vertical = (1. - u * u) * (seam + (height[side] - seam) * (4. * u).min(1.));
                    let dx = -sign * width[side] * lateral * yaw * 0.024 * frame.bw;
                    let dy = vertical * 0.0425 * dot(apex, frame.ey).abs();
                    dst[v] = add2(src[v], mul(add2(mul(frame.ex, dx), mul(frame.ey, dy)), fade));
                    v += 1;
                }
            }
            let mesh = TriangleGridIndex::build(&src, &dst, &TRIANGLES, true);
            let b = mesh.bounds();
            bounds[0] = bounds[0].min(b[0]);
            bounds[1] = bounds[1].min(b[1]);
            bounds[2] = bounds[2].max(b[2]);
            bounds[3] = bounds[3].max(b[3]);
            Some(mesh)
        });
        Some(Self { halves, bounds })
    }

    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    pub(super) fn source(&self, x: f32, y: f32) -> [f32; 2] {
        for mesh in self.halves.iter().flatten() {
            let b = mesh.bounds();
            if x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] {
                if let Some(src) = mesh.source_of(x, y) {
                    return src;
                }
            }
        }
        [x, y]
    }

    pub(super) fn eval(
        &self,
        x: f32,
        y: f32,
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> [f32; 2] {
        let [sx, sy] = self.source(x, y);
        let dx = sx - x;
        let dy = sy - y;
        if dx == 0.0 && dy == 0.0 {
            return [x, y];
        }
        if let Some(g) = guard {
            let fx = (x + 0.5) * fscale_x - 0.5;
            let fy = (y + 0.5) * fscale_y - 0.5;
            let keep = g.head_allow_at(fx, fy)
                * (1.0 - g.solid_occ_at(fx, fy))
                * (1.0 - g.glasses_lock_at(fx, fy));
            return [x + dx * keep, y + dy * keep];
        }
        [sx, sy]
    }
}
