//! Shared spatial-indexing, triangulation, and edge-attenuation primitives for
//! 194-landmark cranial warp meshes (`CrownMeshField` and `HairVolumeMeshField`).

use super::SemanticWarpGuard;

/// Keep the original connectivity and displacement away from collapsing
/// triangles. A blend towards the source varies signed area quadratically.
/// Resolve a first violation continuously, then recheck adjacent triangles
/// sharing the adjusted vertices. The dense field guard still runs afterwards.
pub(in crate::warp) fn stabilize_triangles(
    src: &[[f32; 2]],
    dst: &mut [[f32; 2]],
    tris: &[[u16; 3]],
) {
    use crate::warp::{add2, mul, sub, subdiv2d::area2};
    let area = |[a, b, c]: [[f32; 2]; 3]| area2(a, b, c);
    for pass in 0..12 {
        let mut changed = false;
        for &tri in tris {
            let ids = tri.map(usize::from);
            let s = ids.map(|i| src[i]);
            let d = ids.map(|i| dst[i]);
            let orig = area(s);
            if orig == 0. || area(d) / orig >= 0.2 {
                continue;
            }
            let blend = |t| [0, 1, 2].map(|i| add2(s[i], mul(sub(d[i], s[i]), t)));
            let scale = if pass == 0 {
                let (mut lo, mut hi) = (0., 1.);
                for _ in 0..14 {
                    let mid = (lo + hi) * 0.5;
                    if area(blend(mid)) / orig >= 0.201 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            } else {
                0.5
            };
            for (i, p) in ids.into_iter().zip(blend(scale)) {
                dst[i] = p;
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

pub(super) const BIN_DIM: usize = 40;
pub(super) const RINGS: usize = 5;
pub(super) const RING_SCALE: [f32; RINGS] = [0.0, 0.3, 0.6, 0.9, 1.2];

/// Linear frame-edge attenuation across the outer `1 / 4.98 = 20.08%` of the frame,
/// evaluated at the sampled source coordinate `(sx, sy)`.
#[inline]
pub(in crate::warp) fn clamp_edge_factor(sx: f32, sy: f32, sw: f32, sh: f32) -> f32 {
    let cn_x = 2.49 - (4.98 * (sx / sw - 0.5)).abs();
    let cn_y = 2.49 - (4.98 * (sy / sh - 0.5)).abs();
    cn_x.min(cn_y).clamp(0.0, 1.0)
}

#[inline]
pub(super) fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub(super) fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Interior `[0.25, 0.5, 0.25]` binomial smoothing preserving endpoints.
pub(super) fn binomial3(arr: &mut [f32], passes: usize) {
    let len = arr.len();
    if len < 3 {
        return;
    }
    let mut prev = vec![0.0f32; len];
    for _ in 0..passes {
        prev.copy_from_slice(arr);
        for k in 1..len - 1 {
            arr[k] = 0.25 * prev[k - 1] + 0.5 * prev[k] + 0.25 * prev[k + 1];
        }
    }
}

/// Lock face-core skin, organs, ears, and eyeglasses on both destination and sampled source
/// using `min` so boundary gradients never square into fold cliffs.
#[inline]
pub(super) fn face_core_keep(
    g: &SemanticWarpGuard,
    px: f32,
    py: f32,
    dx: f32,
    dy: f32,
    fscale_x: f32,
    fscale_y: f32,
) -> f32 {
    let lock = |x: f32, y: f32| {
        let fx = (x + 0.5) * fscale_x - 0.5;
        let fy = (y + 0.5) * fscale_y - 0.5;
        1.0 - g.face_core_lock_at(fx, fy)
    };
    let keep_dst = lock(px, py);
    let keep_src = lock(px + dx * keep_dst, py + dy * keep_dst);
    keep_dst.min(keep_src)
}

/// Precomputed affine barycentric parameters for one active deformed triangle.
#[derive(Clone, Copy)]
struct PrecomputedTri {
    a: [f32; 2],
    v0: [f32; 2],
    v1: [f32; 2],
    inv_denom: f32,
    sa: [f32; 2],
    sv0: [f32; 2],
    sv1: [f32; 2],
}

/// Uniform `BIN_DIM x BIN_DIM` spatial index over destination triangles for fast barycentric lookup.
pub(in crate::warp) struct TriangleGridIndex {
    bounds: [f32; 4],
    bins_origin: [f32; 2],
    bins_inv_cell: [f32; 2],
    tris: Vec<PrecomputedTri>,
    bin_offsets: Vec<u32>,
    bin_items: Vec<u16>,
}

impl TriangleGridIndex {
    pub(in crate::warp) fn build(
        src: &[[f32; 2]],
        dst: &[[f32; 2]],
        tris: &[[u16; 3]],
        skip_stationary: bool,
    ) -> Self {
        let mut b = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut pre_tris: Vec<PrecomputedTri> = Vec::with_capacity(tris.len());
        let mut tri_bboxes: Vec<([f32; 2], [f32; 2])> = Vec::with_capacity(tris.len());
        for tri in tris {
            if skip_stationary {
                let stationary = tri.iter().all(|&i| {
                    let s = src[i as usize];
                    let d = dst[i as usize];
                    (d[0] - s[0]).abs() < 1e-5 && (d[1] - s[1]).abs() < 1e-5
                });
                if stationary {
                    continue;
                }
            }
            let [a, p1, p2] = tri.map(|i| dst[i as usize]);
            let v0 = sub2(p1, a);
            let v1 = sub2(p2, a);
            let denom = v0[0] * v1[1] - v1[0] * v0[1];
            if denom.abs() < 1e-6 {
                continue;
            }
            let [sa, sb, sc] = tri.map(|i| src[i as usize]);
            let mut lo = [f32::INFINITY; 2];
            let mut hi = [f32::NEG_INFINITY; 2];
            for p in [a, p1, p2] {
                lo[0] = lo[0].min(p[0]);
                lo[1] = lo[1].min(p[1]);
                hi[0] = hi[0].max(p[0]);
                hi[1] = hi[1].max(p[1]);
            }
            for p in [a, p1, p2, sa, sb, sc] {
                b[0] = b[0].min(p[0]);
                b[1] = b[1].min(p[1]);
                b[2] = b[2].max(p[0]);
                b[3] = b[3].max(p[1]);
            }
            pre_tris.push(PrecomputedTri {
                a,
                v0,
                v1,
                inv_denom: 1.0 / denom,
                sa,
                sv0: sub2(sb, sa),
                sv1: sub2(sc, sa),
            });
            tri_bboxes.push((lo, hi));
        }
        if pre_tris.is_empty() || !b[0].is_finite() {
            return Self {
                bounds: [1.0, 1.0, 0.0, 0.0],
                bins_origin: [0.0; 2],
                bins_inv_cell: [1.0; 2],
                tris: Vec::new(),
                bin_offsets: vec![0; BIN_DIM * BIN_DIM + 1],
                bin_items: Vec::new(),
            };
        }
        let bounds = [b[0] - 2.0, b[1] - 2.0, b[2] + 2.0, b[3] + 2.0];
        let cell = [
            (bounds[2] - bounds[0]).max(1.0) / BIN_DIM as f32,
            (bounds[3] - bounds[1]).max(1.0) / BIN_DIM as f32,
        ];
        let bins_origin = [bounds[0], bounds[1]];
        let bins_inv_cell = [1.0 / cell[0], 1.0 / cell[1]];
        let bin_of = |x: f32, y: f32| -> (usize, usize) {
            let bx = ((x - bins_origin[0]) * bins_inv_cell[0]).floor();
            let by = ((y - bins_origin[1]) * bins_inv_cell[1]).floor();
            (
                bx.clamp(0.0, (BIN_DIM - 1) as f32) as usize,
                by.clamp(0.0, (BIN_DIM - 1) as f32) as usize,
            )
        };
        let mut cells: Vec<Vec<u16>> = vec![Vec::new(); BIN_DIM * BIN_DIM];
        for (idx, &(lo, hi)) in tri_bboxes.iter().enumerate() {
            let (x0, y0) = bin_of(lo[0], lo[1]);
            let (x1, y1) = bin_of(hi[0], hi[1]);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    cells[y * BIN_DIM + x].push(idx as u16);
                }
            }
        }
        let mut bin_offsets = Vec::with_capacity(cells.len() + 1);
        let mut bin_items = Vec::new();
        bin_offsets.push(0);
        for c in &cells {
            bin_items.extend_from_slice(c);
            bin_offsets.push(bin_items.len() as u32);
        }
        Self {
            bounds,
            bins_origin,
            bins_inv_cell,
            tris: pre_tris,
            bin_offsets,
            bin_items,
        }
    }

    #[inline]
    pub(in crate::warp) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    #[inline]
    fn bin_of(&self, x: f32, y: f32) -> (usize, usize) {
        let bx = ((x - self.bins_origin[0]) * self.bins_inv_cell[0]).floor();
        let by = ((y - self.bins_origin[1]) * self.bins_inv_cell[1]).floor();
        (
            bx.clamp(0.0, (BIN_DIM - 1) as f32) as usize,
            by.clamp(0.0, (BIN_DIM - 1) as f32) as usize,
        )
    }

    /// Interpolated undeformed source position `S` of the deformed triangle containing `(px, py)`.
    #[inline]
    pub(in crate::warp) fn source_of(&self, px: f32, py: f32) -> Option<[f32; 2]> {
        if self.bin_items.is_empty() {
            return None;
        }
        let (bx, by) = self.bin_of(px, py);
        let cell = by * BIN_DIM + bx;
        let items =
            &self.bin_items[self.bin_offsets[cell] as usize..self.bin_offsets[cell + 1] as usize];
        let mut best: Option<(f32, [f32; 2])> = None;
        for &t in items {
            let tri = &self.tris[t as usize];
            let d0 = px - tri.a[0];
            let d1 = py - tri.a[1];
            let w1 = (d0 * tri.v1[1] - tri.v1[0] * d1) * tri.inv_denom;
            let w2 = (tri.v0[0] * d1 - d0 * tri.v0[1]) * tri.inv_denom;
            let w0 = 1.0 - w1 - w2;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                return Some([
                    tri.sa[0] + w1 * tri.sv0[0] + w2 * tri.sv1[0],
                    tri.sa[1] + w1 * tri.sv0[1] + w2 * tri.sv1[1],
                ]);
            }
            let inside = w0.min(w1).min(w2);
            if inside >= -1e-4 && best.is_none_or(|(score, _)| inside > score) {
                best = Some((
                    inside,
                    [
                        tri.sa[0] + w1 * tri.sv0[0] + w2 * tri.sv1[0],
                        tri.sa[1] + w1 * tri.sv0[1] + w2 * tri.sv1[1],
                    ],
                ));
            }
        }
        best.map(|(_, s)| s)
    }
}

#[inline]
fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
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
    det > 1e-12
}

/// Deterministic, scale-normalized Bowyer-Watson 2D Delaunay triangulation for small
/// landmark meshes (`pts.len() <= u16::MAX - 3`).
pub(super) fn delaunay_2d_u16(pts: &[[f32; 2]]) -> Vec<[u16; 3]> {
    let n = pts.len();
    if n < 3 || n > (u16::MAX as usize - 3) {
        return Vec::new();
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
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
    }
    let dmax = (max_x - min_x).max(max_y - min_y);
    if !dmax.is_finite() || dmax < 1e-3 {
        return Vec::new();
    }
    let mid_x = 0.5 * (min_x + max_x);
    let mid_y = 0.5 * (min_y + max_y);
    let inv_scale = 1.0 / dmax;

    // Normalize into [-0.5, 0.5]^2 for resolution-independent predicate precision.
    let mut coords: Vec<[f64; 2]> = Vec::with_capacity(n + 3);
    let mut active: Vec<bool> = Vec::with_capacity(n);
    for &p in pts {
        let nx = (p[0] as f64 - mid_x) * inv_scale;
        let ny = (p[1] as f64 - mid_y) * inv_scale;
        let duplicate = coords.iter().enumerate().any(|(i, c)| {
            active[i] && {
                let dx = c[0] - nx;
                let dy = c[1] - ny;
                dx * dx + dy * dy < 1e-12
            }
        });
        coords.push([nx, ny]);
        active.push(!duplicate);
    }
    // Super-triangle vertices at indices n, n+1, n+2 in strict CCW order.
    coords.push([-20.0, -4.0]);
    coords.push([20.0, -4.0]);
    coords.push([0.0, 20.0]);

    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(n * 2 + 8);
    tris.push([n, n + 1, n + 2]);
    let mut bad_edges: Vec<[usize; 2]> = Vec::with_capacity(32);

    for (p_idx, &is_active) in active.iter().enumerate() {
        if !is_active {
            continue;
        }
        let p = coords[p_idx];
        bad_edges.clear();
        let mut i = 0usize;
        while i < tris.len() {
            let t = tris[i];
            if in_ccw_circumcircle(coords[t[0]], coords[t[1]], coords[t[2]], p) {
                bad_edges.push([t[0], t[1]]);
                bad_edges.push([t[1], t[2]]);
                bad_edges.push([t[2], t[0]]);
                tris.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if bad_edges.is_empty() {
            continue;
        }
        for (ei, &e) in bad_edges.iter().enumerate() {
            let mut shared = false;
            for (ej, &other) in bad_edges.iter().enumerate() {
                if ei != ej
                    && ((e[0] == other[0] && e[1] == other[1])
                        || (e[0] == other[1] && e[1] == other[0]))
                {
                    shared = true;
                    break;
                }
            }
            if !shared {
                let o = orient2d(coords[e[0]], coords[e[1]], p);
                if o > 1e-13 {
                    tris.push([e[0], e[1], p_idx]);
                } else if o < -1e-13 {
                    tris.push([e[1], e[0], p_idx]);
                }
            }
        }
    }

    tris.into_iter()
        .filter(|t| t[0] < n && t[1] < n && t[2] < n)
        .map(|t| [t[0] as u16, t[1] as u16, t[2] as u16])
        .collect()
}
