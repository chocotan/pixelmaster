//! Derive the oriented atlas once from the project's procedural PMUV v1
//! asset. Reuse its connectivity, head sectors and authored displacement
//! profiles. A larger ring alone would put the temples outside the texture.
use super::{FaceUvAtlas, RoiGrid, CANVAS_N, REFERENCE_SIZE};
use crate::geometry::{lerp2, orient2d};
use crate::warp::uv_mesh::topology_526::{
    append_position_rings, POSITION_GROWTH, RING_COUNT, RING_STEP,
};

// Preserve the packed canvas margin on the most expansive axis. A single
// scale keeps the facial aspect ratio and the displacement units matched.
const LAST_RING: f32 = RING_COUNT as f32 * RING_STEP;
const TEMPLATE_SCALE: f32 = (1. + LAST_RING) / (1. + LAST_RING * POSITION_GROWTH[0]);

impl FaceUvAtlas {
    pub(super) fn oriented(
        tris: Vec<[u16; 3]>,
        mut canon_uv: Vec<[f32; 2]>,
        head_contour_factors: [[f32; 24]; 3],
        grids: Vec<RoiGrid>,
    ) -> Self {
        let [sx, sy] = REFERENCE_SIZE;
        for [u, v] in &mut canon_uv {
            *u = (*u - 0.5) * sx * TEMPLATE_SCALE;
            *v = (*v - 0.5) * sy * TEMPLATE_SCALE;
        }
        append_position_rings(&mut canon_uv);
        for [x, y] in &mut canon_uv {
            *x = 0.5 + *x / sx;
            *y = 0.5 + *y / sy;
        }
        // Reference B is the fixed UV geometry in reference pixels. Only
        // the *live* scale mesh expands isotropically about the nose.
        let reference: Vec<_> = canon_uv
            .iter()
            .map(|&[u, v]| [u as f64 * sx as f64, v as f64 * sy as f64])
            .collect();
        let ref_inv_sqrt_area = tris
            .iter()
            .map(|tri| {
                let [a, b, c] = tri.map(|index| reference[index as usize]);
                (0.5 * orient2d(a, b, c)).sqrt().recip() as f32
            })
            .collect();
        let [x55, y55] = reference[55];
        let ref_inv_dist_v55 = reference
            .iter()
            .map(|&[x, y]| {
                let distance = (x - x55).hypot(y - y55);
                if distance == 0. {
                    0.
                } else {
                    distance.recip() as f32
                }
            })
            .collect();
        Self {
            tris,
            canon_uv,
            ref_inv_sqrt_area,
            ref_inv_dist_v55,
            head_contour_factors,
            grids,
        }
    }
}

/// Map a new texel centre into the original lattice. The encoded ROI is
/// surrounded by zero displacement, not a repeated edge pixel.
fn source_index(i: usize) -> f32 {
    let mid = CANVAS_N as f32 * 0.5;
    (i as f32 + 0.5 - mid) / TEMPLATE_SCALE + mid - 0.5
}

impl RoiGrid<&[u8]> {
    pub(super) fn rescale(&self) -> RoiGrid {
        let span = |origin: usize, len: usize| {
            let start = (0..CANVAS_N)
                .take_while(|&i| source_index(i) <= origin as f32 - 1.)
                .count();
            let size = (start..CANVAS_N)
                .take_while(|&i| source_index(i) < (origin + len) as f32)
                .count();
            (start, size)
        };
        let (rx, rw) = span(self.rx, self.rw);
        let (ry, rh) = span(self.ry, self.rh);
        let mut values = Vec::with_capacity(rw * rh);
        for y in ry..ry + rh {
            for x in rx..rx + rw {
                values.push(self.interpolate(source_index(x), source_index(y)));
            }
        }
        // A smaller template increases the live/reference scale by the
        // reciprocal factor. Scale both XY components once to compensate.
        RoiGrid {
            rx,
            ry,
            rw,
            rh,
            scale_x: self.scale_x * TEMPLATE_SCALE,
            scale_y: self.scale_y * TEMPLATE_SCALE,
            gain: self.gain,
            data: values,
        }
    }

    fn interpolate(&self, x: f32, y: f32) -> [f32; 2] {
        let at = |i: isize, j: isize| {
            let col = (i - self.rx as isize) as usize;
            let row = (j - self.ry as isize) as usize;
            if col < self.rw && row < self.rh {
                let i = 2 * (row * self.rw + col);
                [self.data[i] as i8 as f32, self.data[i + 1] as i8 as f32]
            } else {
                [0., 0.]
            }
        };
        let (i, j) = (x.floor() as isize, y.floor() as isize);
        let row = |j| lerp2(at(i, j), at(i + 1, j), x - i as f32);
        lerp2(row(j), row(j + 1), y - j as f32)
    }
}
