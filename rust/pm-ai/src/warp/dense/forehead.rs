//! F35–38 (forehead) and F39 (hairline) share a topology, with different inner rings.
use super::cranial_mesh_common::{stabilize_triangles, TriangleGridIndex};
use super::{smoothstep, SemanticWarpGuard};
use crate::warp::{
    absolute_pair, add2, mul, sub, uv_mesh::resolve_194_points, FaceFrame, LiquifyParams,
};
use crate::Face;

const COLS: usize = 27;
const MID: usize = COLS / 2;
const CENTER: usize = COLS * 5;
const TRIANGLES: [[u16; 3]; 235] = topology();

pub(super) enum Arch {
    Forehead,
    Hairline,
}

// Each outer edge has a facing vertex on the next inner ring. Most strips
// share diagonal directions. The brow strip fans out near the two corners.
const fn inner_column(inner: u16, c: u16) -> u16 {
    if inner == 2 {
        match c {
            8..=10 => return 9,
            11 => return 10,
            16..=18 => return 16,
            20 => return 19,
            24 => return 26,
            _ => {}
        }
    }
    c + matches!(c, 1 | 4..=7 | 13..=16 | 23..=25) as u16
}

const fn topology() -> [[u16; 3]; 235] {
    let order = [4, 3, 0, 1, 2];
    let n = COLS as u16;
    let mut result = [[0; 3]; 235];
    let mut count = 0;
    let mut strip = 0;
    while strip < order.len() - 1 {
        let outer = order[strip] * n;
        let inner = order[strip + 1] * n;
        let mut c = 0;
        let mut j = 0;
        while c < n - 1 {
            let k = inner_column(order[strip + 1], c);
            let i = outer + c;
            while j < k {
                if inner == 2 * n && j == 0 {
                    result[count] = [inner, inner + 1, inner + 2];
                    result[count + 1] = [i, inner, inner + 2];
                    count += 2;
                    j += 2;
                } else {
                    result[count] = [i, inner + j, inner + j + 1];
                    count += 1;
                    j += 1;
                }
            }
            result[count] = [i, inner + k, i + 1];
            count += 1;
            c += 1;
        }
        strip += 1;
    }
    let mut c = 0;
    while c < n - 1 {
        result[count] = [2 * n + c, 2 * n + c + 1, CENTER as u16];
        c += 1;
        count += 1;
    }
    result[count] = [5 * n - 3, 5 * n - 2, 5 * n - 1];
    result
}

// Positive and negative profiles differ. Store nonzero half-rows as hundredths
// and mirror the column, keeping the actual slider value independent per side.
fn radial_gain(ring: usize, col: usize, width: f32, height: f32) -> f32 {
    let weight = |first: usize, row: &[u8]| {
        col.checked_sub(first)
            .and_then(|i| row.get(i))
            .copied()
            .unwrap_or(0) as f32
    };
    let w = match (ring, width > 0.) {
        (0, true) => weight(1, &[4, 10, 18, 29, 38, 35, 32, 24, 18, 9]),
        (1, true) => weight(5, &[8, 10, 10, 12, 8, 6]),
        (3, true) => weight(4, &[2, 4, 6, 6, 4, 2]),
        (0, false) => weight(1, &[4, 10, 20, 26, 32, 34, 34, 32, 20, 12]),
        (1, false) => weight(4, &[6, 12, 14, 14, 12, 6, 2]),
        _ => 0.,
    };
    let h = match (ring, height > 0.) {
        (0, true) => weight(5, &[8, 14, 20, 32, 40, 45, 45, 45, 45]),
        (1, true) => weight(8, &[6, 10, 10, 12, 12, 12]),
        (3, true) => weight(9, &[3, 15, 21, 25, 25]),
        (0, false) => weight(5, &[6, 10, 18, 30, 42, 48, 50, 50, 50]),
        (1, false) => weight(6, &[6, 18, 28, 38, 40, 40, 40, 40]),
        (3, false) => weight(11, &[10, 20, 20]),
        _ => 0.,
    };
    // Degree doubles once. Outward from the center is positive in this frame.
    (width * w + height * h) * (2. * 0.1 / 100.)
}

pub(super) struct ForeheadField {
    mesh: TriangleGridIndex,
}

impl ForeheadField {
    pub(super) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        sw: f32,
        sh: f32,
    ) -> Option<Self> {
        let width = absolute_pair(
            p.forehead_width,
            p.forehead_width_left,
            p.forehead_width_right,
        );
        let height = absolute_pair(
            p.forehead_height,
            p.forehead_height_left,
            p.forehead_height_right,
        );
        if width == [0.; 2] && height == [0.; 2] {
            return None;
        }
        let pts = resolve_194_points(face, Some(frame))?;
        Some(Self::radial(&pts, Arch::Forehead, sw, sh, |ring, col| {
            let c = col.min(COLS - 1 - col);
            let gain = |side: usize| radial_gain(ring, c, width[side], height[side]);
            if col == MID {
                (gain(0) + gain(1)) * 0.5
            } else {
                gain(usize::from(col > MID))
            }
        }))
    }

    pub(super) fn radial(
        pts: &[[f32; 2]; 194],
        arch: Arch,
        sw: f32,
        sh: f32,
        gain: impl Fn(usize, usize) -> f32,
    ) -> Self {
        // Arch, two rings towards the brows, then two rings towards the hair.
        let rings = match arch {
            Arch::Forehead => [0., 0.2, 0.6, -0.2, -0.4],
            Arch::Hairline => [0., 0.3, 0.6, -0.2, -0.4],
        };
        // Prepared point 54 is the midpoint of two extrapolated inner brow
        // anchors. Raw landmark 54 is further down the nose.
        let brow = |i: usize| {
            let a = mul(add2(pts[i + 4], pts[i + 5]), 0.5);
            let b = mul(add2(pts[i + 3], pts[i + 6]), 0.5);
            add2(a, mul(sub(a, mul(add2(a, b), 0.5)), 0.5))
        };
        let origin = mul(add2(brow(0), brow(9)), 0.5);
        let clip = |v: [f32; 2]| [v[0].clamp(0., sw), v[1].clamp(0., sh)];
        let mut src = [clip(origin); CENTER + 1];
        let mut dst = src;
        for col in 0..COLS {
            // Raw points 109..164 form a closed contour. Traverse it backwards
            // from the left temple, through the apex (153), to the right temple.
            let anchor = pts[if col < 2 { 110 - col } else { 166 - col }];
            for (ring, r) in rings.into_iter().enumerate() {
                let i = ring * COLS + col;
                let v = add2(anchor, mul(mul(sub(origin, anchor), r), 1.2));
                let v = clip(v);
                src[i] = v;
                let amount = gain(ring, col);
                // Two independent 20-source-pixel ramps. Clipped points stay fixed.
                let edge = |v: f32, size: f32| (v.min(size - v) * 0.05).clamp(0., 1.);
                let border = edge(v[0], sw) * edge(v[1], sh);
                dst[i] = add2(v, mul(sub(v, origin), amount * border));
            }
        }
        if matches!(arch, Arch::Hairline) {
            // F39 moves the innermost ring, whose three temple vertices
            // can be nearly collinear. Avoid inverting that narrow triangle.
            stabilize_triangles(&src, &mut dst, &TRIANGLES);
        }
        let mesh = TriangleGridIndex::build(&src, &dst, &TRIANGLES, true);
        Self { mesh }
    }

    pub(super) fn bounds(&self) -> [f32; 4] {
        self.mesh.bounds()
    }

    pub(super) fn source(&self, x: f32, y: f32) -> [f32; 2] {
        let b = self.mesh.bounds();
        if x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] {
            return self.mesh.source_of(x, y).unwrap_or([x, y]);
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
            // A thin headband can share the hair label. Test the separate,
            // feathered headwear mask on both ends of the backward lookup.
            let allow = |x, y| {
                g.head_allow_at(x, y)
                    * (1.0 - g.solid_occ_at(x, y))
                    * (1.0 - g.glasses_lock_at(x, y))
                    * (1.0 - g.organ_lock_at(x, y))
                    * (1.0 - smoothstep(0.02, 0.08, g.headwear_at(x, y)))
            };
            let keep = allow(fx, fy);
            let keep = keep.min(allow(fx + dx * fscale_x * keep, fy + dy * fscale_y * keep));
            return [x + dx * keep, y + dy * keep];
        }
        [sx, sy]
    }
}
