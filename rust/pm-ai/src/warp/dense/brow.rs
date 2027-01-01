//! Brow contours in the native 194-point layout. Position, spacing, rotation,
//! thickness and arch share one moving mesh. Endpoint length uses a separate
//! four-ring support with different weights for shortening and lengthening.
use super::cranial_mesh_common::TriangleGridIndex;
use super::SemanticWarpGuard;
use crate::anatomy::lm194;
use crate::warp::{
    absolute_pair, add2, dot, len, mul, split_strength_pair, sub, FaceFrame, LiquifyParams,
};
use crate::Face;

type Point = [f32; 2];
type Triangle = [u16; 3];

// Each side stores the brow contour, moving support and fixed boundary in
// consecutive rings. Offsets below are vertex indices, never pixel distances.
const SHAPE_RING_LEN: usize = 28;
const SHAPE_MIDDLE: usize = SHAPE_RING_LEN;
const SHAPE_OUTER: usize = SHAPE_MIDDLE + SHAPE_RING_LEN;
const SHAPE_TAIL: usize = SHAPE_RING_LEN / 2;
type ShapeSupport = [Point; SHAPE_OUTER + SHAPE_RING_LEN];

fn midpoint(a: Point, b: Point) -> Point {
    mul(add2(a, b), 0.5)
}

fn unit(v: Point) -> Option<Point> {
    let r = len(v);
    (r > 1e-3 && r.is_finite()).then(|| mul(v, r.recip()))
}

// Catmull-Rom at half steps, repeating both endpoint controls.
fn half_steps(p: [Point; 8]) -> [Point; SHAPE_TAIL + 1] {
    std::array::from_fn(|i| {
        let k = i / 2;
        if i % 2 == 0 {
            return p[k];
        }
        let a = sub(p[k + 1], p[k.saturating_sub(1)]);
        let b = sub(p[(k + 2).min(7)], p[k]);
        add2(midpoint(p[k], p[k + 1]), mul(sub(a, b), 0.0625))
    })
}

struct Brow {
    contour: [Point; SHAPE_RING_LEN],
    center: [Point; 9],
    lid: [Point; 3],
}

impl Brow {
    fn new(b: &[Point], lid: &[Point]) -> Self {
        let mut c = [[0.; 2]; 9];
        for i in 1..=4 {
            c[2 * i - 1] = midpoint(b[5 - i], b[4 + i]);
        }
        for i in [2, 4, 6] {
            c[i] = midpoint(c[i - 1], c[i + 1]);
        }
        let head = add2(c[1], mul(sub(c[1], c[3]), 0.25));
        c[0] = add2(mul(head, 0.199999), mul(c[1], 0.800001));
        c[8] = midpoint(c[7], b[0]);
        let top = half_steps([
            head,
            sub(add2(head, b[4]), c[1]),
            b[4],
            b[3],
            b[2],
            b[1],
            sub(add2(b[1], b[0]), c[7]),
            b[0],
        ]);
        let bottom = half_steps([
            b[0],
            midpoint(b[0], b[8]),
            b[8],
            b[7],
            b[6],
            b[5],
            midpoint(b[5], head),
            head,
        ]);
        let mut contour = [[0.; 2]; SHAPE_RING_LEN];
        contour[..=SHAPE_TAIL].copy_from_slice(&top);
        contour[SHAPE_TAIL + 1..].copy_from_slice(&bottom[1..SHAPE_TAIL]);
        Self {
            contour,
            center: c,
            lid: [lid[1], lid[2], lid[3]],
        }
    }

    fn eye_gap(&self, lower: &[Point]) -> f32 {
        lower
            .iter()
            .flat_map(|&p| self.lid.map(|q| len(sub(p, q))))
            .fold(f32::INFINITY, f32::min)
            / 3.
    }

    fn shape_support(&self, other: &Self, up: Point, root: Point) -> Option<ShapeSupport> {
        let mut s = [[0.; 2]; SHAPE_OUTER + SHAPE_RING_LEN];
        s[..SHAPE_RING_LEN].copy_from_slice(&self.contour);
        let gap = self.eye_gap(&s[SHAPE_TAIL + 1..SHAPE_RING_LEN]);
        let radial = |i: usize, k: f32| {
            let c = self.center[i.saturating_sub(3).min(8)];
            add2(c, mul(sub(self.contour[i], c), k))
        };
        for i in 0..=SHAPE_TAIL {
            s[SHAPE_MIDDLE + i] = radial(i, 1.600001);
        }
        let tip = sub(s[0], s[1]);
        s[SHAPE_MIDDLE] = add2(s[SHAPE_MIDDLE], mul(tip, 1.400001));
        let outward = unit(sub(s[SHAPE_MIDDLE], s[0]))?;
        let limit = len(sub(s[0], root));
        let other_head = other.center[1];
        let clearance = len(sub(other.contour[0], other_head)) * 1.500001;
        for (i, k) in [
            2.1, 2.1, 2.5, 3., 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5, 3., 2.8, 2.5, 2.5,
        ]
        .into_iter()
        .enumerate()
        {
            let mut q = radial(i, k);
            if i < 3 {
                q = add2(q, mul(outward, len(sub(s[i], q))));
                if len(sub(q, other_head)) < clearance {
                    q = sub(q, mul(outward, 0.800001));
                }
                let step = mul(sub(s[0], q), 0.1);
                for _ in 0..10 {
                    if len(sub(q, s[0])) < limit {
                        break;
                    }
                    q = add2(q, step);
                }
                if i == 0 {
                    q = add2(q, mul(tip, 2.500001));
                }
            } else {
                q = add2(q, sub(q, s[SHAPE_MIDDLE + i]));
            }
            s[SHAPE_OUTER + i] = q;
        }
        for i in SHAPE_TAIL + 1..SHAPE_RING_LEN {
            let mid = 0.700001 * (0.900001 + 0.015001 * (i - (SHAPE_TAIL + 1)) as f32);
            let mid = if i >= 26 {
                mid * (1. + 0.300001 * (i - 25) as f32)
            } else {
                mid
            };
            let outer = if i >= 25 {
                1.100001 + 0.030001 * (i - 24) as f32
            } else {
                1.
            };
            s[SHAPE_MIDDLE + i] = sub(s[i], mul(up, gap * mid));
            s[SHAPE_OUTER + i] = sub(s[i], mul(up, gap * 1.800001 * outer));
        }
        Some(s)
    }

    fn length_support(&self, up: Point) -> Option<[Point; 96]> {
        let mut s = [[0.; 2]; 96];
        // Length omits the two upper and two lower interpolants near the head.
        s[0] = self.contour[0];
        s[1..23].copy_from_slice(&self.contour[3..25]);
        s[23] = self.contour[27];
        let gap = self.eye_gap(&s[13..24]);
        let inward = mul(unit(sub(self.center[0], self.center[4]))?, gap);
        for i in 0usize..=12 {
            let c = self.center[i.saturating_sub(1).min(8)];
            let ray = sub(s[i], c);
            let scale = match i {
                0 => 3.1,
                1 => 2.4,
                10..=12 => 2.3,
                _ => 2.5,
            };
            s[24 + i] = add2(c, mul(ray, 1.600001));
            s[48 + i] = add2(c, mul(ray, 2.100001));
            let q = add2(c, mul(ray, scale));
            s[72 + i] = add2(q, sub(q, s[24 + i]));
        }
        s[48] = add2(s[48], mul(inward, 0.600001));
        s[72] = add2(s[72], inward);
        for i in 13..24 {
            let weight = 0.900001 + 0.015001 * (i - 13) as f32;
            s[24 + i] = sub(s[i], mul(up, 0.700001 * gap * weight));
            s[48 + i] = sub(s[i], mul(up, 1.200001 * gap));
            s[72 + i] = sub(s[i], mul(up, 1.800001 * gap));
        }
        s[71] = add2(s[71], mul(inward, 0.700001));
        s[95] = add2(s[95], mul(inward, 1.2));
        Some(s)
    }
}

// Stitch the upper and lower arcs, then consecutive closed support rings.
// The arch uses a fan at each extremity and staggered diagonals by the head.
fn topology(length: bool) -> Vec<Triangle> {
    let (n, rings) = if length {
        (24u16, 4)
    } else {
        (SHAPE_RING_LEN as u16, 3)
    };
    let mut triangles = Vec::with_capacity(if length { 332 } else { 278 });
    let mut lower = n - 1;
    let stop = if length { 10 } else { 11 };
    for i in 0..stop {
        let target = if length {
            23 - i
        } else {
            [27, 27, 27, 26, 23, 22, 21, 20, 20, 19, 17][i as usize]
        };
        while lower > target {
            triangles.push([i, lower - 1, lower]);
            lower -= 1;
        }
        triangles.push([i, i + 1, lower]);
    }
    if length {
        triangles.extend([[10, 13, 14], [10, 11, 13], [11, 12, 13]]);
    } else {
        for k in 12..lower {
            triangles.push([11, k, k + 1]);
        }
    }
    for ring in 0..rings - 1 {
        let a = ring * n;
        let b = a + n;
        let mut j = 0;
        for i in 0..n {
            let advance = !length
                && match i {
                    0 | 24 | 27 => ring == 0,
                    2 | 3 | 9 | 10 | 13..=17 | 25 => true,
                    _ => false,
                };
            while j < i + u16::from(advance) {
                triangles.push([a + i, b + j, b + (j + 1) % n]);
                j += 1;
            }
            triangles.push([a + i, a + (i + 1) % n, b + j % n]);
        }
        if j < n {
            triangles.push([a, b + n - 1, b]);
        }
    }
    if !length {
        triangles.push([73, 74, 75]);
    }
    // Both brows share a pass. Near the glabella overlapping support must
    // produce one lookup, never two consecutive pushes of the same pixel.
    for i in 0..triangles.len() {
        triangles.push(triangles[i].map(|v| v + rings * n));
    }
    triangles
}

static SHAPE_TRIANGLES: std::sync::LazyLock<Vec<Triangle>> =
    std::sync::LazyLock::new(|| topology(false));
static LENGTH_TRIANGLES: std::sync::LazyLock<Vec<Triangle>> =
    std::sync::LazyLock::new(|| topology(true));

fn gap<const N: usize>(
    src: &[[Point; N]; 2],
    first: usize,
    second: usize,
    indices: impl Iterator<Item = usize>,
) -> f32 {
    indices
        .flat_map(|i| {
            src.iter()
                .map(move |s| len(sub(s[first + i], s[second + i])))
        })
        .fold(f32::INFINITY, f32::min)
}

// Even a unilateral edit uses both source brows. Measure
// clearance from the moving support to the fixed boundary in source pixels.
fn arch_gap_px(src: &[ShapeSupport; 2]) -> f32 {
    const MAX_ARCH_GAP_PX: f32 = 100_000.0;
    gap(src, SHAPE_MIDDLE, SHAPE_OUTER, 0..SHAPE_RING_LEN).min(MAX_ARCH_GAP_PX)
}

struct Geometry {
    brows: [Brow; 2],
    up: Point,
    horizontal: Point,
    root: Point,
}

impl Geometry {
    fn new(pts: &[Point]) -> Option<Self> {
        let brows = [
            Brow::new(&pts[lm194::LEFT_BROW], &pts[lm194::LEFT_EYE]),
            Brow::new(&pts[lm194::RIGHT_BROW], &pts[lm194::RIGHT_EYE]),
        ];
        let [a, b] = brows.each_ref().map(|br| br.contour[0]);
        let root = midpoint(a, b);
        // Expanded points 159 and 233 are knots of the forehead arch and midline.
        const MIDLINE_KNOT: usize = lm194::MIDLINE.start + 2;
        let forehead = add2(pts[lm194::FOREHEAD_TOP], pts[MIDLINE_KNOT]);
        let up = unit(sub(forehead, mul(root, 2.)))?;
        let horizontal = unit(sub(a, b))?;
        Some(Self {
            brows,
            up,
            horizontal,
            root,
        })
    }

    fn shape(&self, controls: [[f32; 2]; 5]) -> Option<TriangleGridIndex> {
        const FLATTEN_GAIN: f32 = 0.65001;
        const RAISE_GAIN: f32 = 1.100001;
        const HEIGHT_GAIN: f32 = 0.5;
        const DISTANCE_GAIN: f32 = -0.3500001;
        const TILT_RADIANS: f32 = 0.0800001;
        const THICKNESS_GAIN: f32 = 0.400001;
        let [height, distance, tilt, thickness_control, arch] = controls;
        let src = [
            self.brows[0].shape_support(&self.brows[1], self.up, self.root)?,
            self.brows[1].shape_support(&self.brows[0], self.up, self.root)?,
        ];
        let lower = gap(
            &src,
            SHAPE_MIDDLE,
            SHAPE_OUTER,
            SHAPE_TAIL + 1..SHAPE_RING_LEN,
        );
        let upper = gap(&src, SHAPE_MIDDLE, SHAPE_OUTER, 2..SHAPE_RING_LEN);
        let spacing = gap(
            &src,
            SHAPE_MIDDLE,
            SHAPE_OUTER,
            [0, 1, 2, 12, 13, 14].into_iter(),
        );
        let thickness = (5..=9)
            .flat_map(|i| {
                src.iter()
                    .map(move |v| len(sub(v[i], v[SHAPE_RING_LEN - i])))
            })
            .fold(f32::INFINITY, f32::min)
            * 0.25;
        let arch_scale = arch_gap_px(&src);
        let mut dst = src;
        for side in 0..2 {
            if controls.iter().all(|x| x[side] == 0.) {
                continue;
            }
            let sign = if side == 0 { -1. } else { 1. };
            let pivot = self.brows[side].center[4];
            let dh = HEIGHT_GAIN * height[side] * if height[side] > 0. { lower } else { upper };
            let dx = DISTANCE_GAIN * distance[side] * sign * spacing;
            let angle = TILT_RADIANS * tilt[side] * sign;
            let width_support = if thickness_control[side] > 0. {
                lower
            } else {
                thickness
            };
            let width = THICKNESS_GAIN * thickness_control[side] * width_support;
            let arch_gain = if arch[side] < 0. {
                FLATTEN_GAIN
            } else {
                RAISE_GAIN
            };
            let peak = arch_scale * arch[side] * arch_gain;
            for (i, pt) in dst[side][..SHAPE_OUTER].iter_mut().enumerate() {
                let j = i % SHAPE_RING_LEN;
                *pt = add2(add2(*pt, mul(self.up, dh)), mul(self.horizontal, dx));
                if angle != 0. {
                    let [x, y] = sub(*pt, pivot);
                    let (sn, cs) = (angle * ROTATION[i / SHAPE_RING_LEN][j]).sin_cos();
                    *pt = add2(pivot, [x * cs + y * sn, y * cs - x * sn]);
                }
                let edge = if j < SHAPE_TAIL {
                    1.
                } else if j > SHAPE_TAIL {
                    -1.
                } else {
                    0.
                };
                let arch_weight = ARCH[j.min(SHAPE_RING_LEN - j)];
                *pt = add2(*pt, mul(self.up, edge * width + peak * arch_weight));
            }
        }
        Some(TriangleGridIndex::build(
            src.as_flattened(),
            dst.as_flattened(),
            &SHAPE_TRIANGLES,
            true,
        ))
    }
}

const ROTATION: [[f32; SHAPE_RING_LEN]; 2] = [
    [
        0.34, 0.7, 0.7, 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0.82, 0.65, 0.75, 0.6, 0.6, 0.6,
        0.6, 0.7, 1., 0.76, 0.4, 0.45, 0.4, 0.35, 0.5,
    ],
    [
        0.25, 0.65, 0.8, 1., 1., 1., 1., 1., 1., 1., 1., 1., 0.72, 0.55, 0.45, 0.54, 0.4, 0.4,
        0.75, 0.75, 1., 1., 0.45, 0.5, 0.3, 0.33, 0.38, 0.2,
    ],
];
const ARCH: [f32; SHAPE_TAIL + 1] = [
    -0.2000003, -0.2000003, -0.2000003, 0., 0.1000001, 0.3000001, 0.5, 0.7, 0.8, 0.7, 0.5,
    0.3000001, 0.1000001, -0.2000003, -0.2000003,
];

// The first ring follows the eyebrow hairs. The next two taper the skin
// surrounding them. The fourth stays fixed for both signs of a length edit.
const SHORTEN: [[f32; 24]; 3] = [
    [
        1.45, 1.6, 1.6, 1.6, 1.65, 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.1, 1.25, 1.26, 1.35, 1.35,
        1., 1.66, 1.6, 1.6, 1.6,
    ],
    [
        1.25, 1.4, 1.5, 1.5, 1.4, 1., 1., 1., 1., 0.85, 0.85, 0.85, 0.9, 0.9, 0.9, 0.9, 0.9, 1.,
        1., 1., 0.85, 1.3, 1.15, 1.15,
    ],
    [
        1.25, 1.4, 1.5, 1.5, 1.4, 1., 0.8, 0.75, 0.65, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.69, 0.8, 1.,
        1., 1., 0.85, 1.3, 1.15, 1.15,
    ],
];
const LENGTHEN: [[f32; 24]; 3] = [
    [
        1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0.9, 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.,
        1., 1.,
    ],
    [
        1., 1., 0.75, 0.7, 0.65, 1., 0.75, 0.75, 0.7, 0.65, 0.38, 0.5, 0.5, 1., 1., 1., 1., 1., 1.,
        1., 0.6, 0.6, 0.25, 0.5,
    ],
    [
        1., 1., 0.75, 0.7, 0.65, 1., 0.52, 0.5, 0.5, 0.5, 0.2, 0.18, 0.28, 0.5, 0.65, 0.75, 0.82,
        0.92, 1., 1., 0.6, 0.6, 0.25, 0.5,
    ],
];

impl Geometry {
    fn lengths(
        &self,
        face: &Face,
        pts: &[Point],
        head: [f32; 2],
        tail: [f32; 2],
    ) -> Option<Vec<TriangleGridIndex>> {
        let src = [
            self.brows[0].length_support(self.up)?,
            self.brows[1].length_support(self.up)?,
        ];
        let support = gap(&src, 48, 72, [0, 1, 11, 12, 22, 23].into_iter());
        let mut dest = [src; 2];
        for side in 0..2 {
            let c = &self.brows[side].center;
            let axis = sub(c[8], c[0]);
            let outward = unit(axis)?;
            let length = len(axis);
            let margin = pts[109..165]
                .iter()
                .map(|&p| len(sub(p, c[8])))
                .fold(f32::INFINITY, f32::min);
            // Both signs use the visible tail and the nearest of the 56
            // contour points. A low confidence only suppresses this side's tail.
            let visible = face
                .visibility_142
                .as_ref()
                .and_then(|v| v.get(9 * side))
                .is_none_or(|&v| v >= 0.5);
            let tail = if visible {
                tail[side] * ((margin / length - 0.15) / 0.35).clamp(0., 1.)
            } else {
                0.
            };
            let head = head[side];
            for (pass, weights) in [&LENGTHEN, &SHORTEN].into_iter().enumerate() {
                let positive = pass == 0;
                let degree = |v: f32| if positive { v.max(0.) } else { v.min(0.) };
                let h = degree(head) * if positive { 1.1 } else { 1. };
                let t = degree(tail) * if positive { 1.8 } else { 1.6 };
                if h == 0. && t == 0. {
                    continue;
                }
                let dst = &mut dest[pass][side];
                for i in 0..24 {
                    let projection = dot(sub(src[side][i], c[4]), outward);
                    let degree = if projection <= 0. { h } else { t };
                    let delta = degree * 0.8 * (projection / (0.5 * length)) * support;
                    for (ring, weight) in weights.iter().enumerate() {
                        let slot = 24 * ring + i;
                        dst[slot] = add2(dst[slot], mul(outward, weight[i] * delta));
                    }
                }
            }
        }
        Some(
            dest.iter()
                .filter(|dst| **dst != src)
                .map(|dst| {
                    TriangleGridIndex::build(
                        src.as_flattened(),
                        dst.as_flattened(),
                        &LENGTH_TRIANGLES,
                        true,
                    )
                })
                .collect(),
        )
    }
}

pub(super) struct BrowField {
    fields: Vec<TriangleGridIndex>,
    bounds: [f32; 4],
    frame: FaceFrame,
}

impl BrowField {
    pub(super) fn take(face: &Face, frame: &FaceFrame, p: &mut LiquifyParams) -> Option<Self> {
        let signed = |a, l, r| {
            let (l, r) = split_strength_pair(a, l, r);
            [l, r]
        };
        let shape = [
            signed(p.brow_height, p.brow_height_left, p.brow_height_right),
            absolute_pair(p.brow_dist, p.brow_dist_left, p.brow_dist_right),
            signed(p.brow_tilt, p.brow_tilt_left, p.brow_tilt_right),
            signed(p.brow_thick, p.brow_thick_left, p.brow_thick_right),
            signed(p.brow_shape, p.brow_shape_left, p.brow_shape_right),
        ];
        let head = signed(p.brow_len, p.brow_len_left, p.brow_len_right);
        let tail = signed(p.brow_tail, p.brow_tail_left, p.brow_tail_right);
        let has_shape = shape.iter().any(|d| *d != [0.; 2]);
        let has_length = head != [0.; 2] || tail != [0.; 2];
        if !has_shape && !has_length {
            return None;
        }
        // Keep the compatibility table path for 106-point faces. Synthesized
        // points do not contain the true upper and lower brow hair boundaries.
        let pts = face
            .landmarks_194
            .as_deref()
            .filter(|v| v.len() == lm194::TOTAL && v.iter().flatten().all(|x| x.is_finite()))?;
        let geo = Geometry::new(pts)?;
        let mut fields = Vec::new();
        // Pull back lengthening, shortening and then the shared shape mesh.
        if has_length {
            fields.extend(geo.lengths(face, pts, head, tail)?);
        }
        if has_shape {
            fields.push(geo.shape(shape)?);
        }
        // Consume all seven controls only after the geometry is ready. A gated
        // tail must stay stationary through subsequent analytic operations.
        p.brow_dist = 0.;
        p.brow_dist_left = None;
        p.brow_dist_right = None;
        p.brow_height = 0.;
        p.brow_height_left = 0.;
        p.brow_height_right = 0.;
        p.brow_tilt = 0.;
        p.brow_tilt_left = 0.;
        p.brow_tilt_right = 0.;
        p.brow_thick = 0.;
        p.brow_thick_left = 0.;
        p.brow_thick_right = 0.;
        p.brow_shape = 0.;
        p.brow_shape_left = 0.;
        p.brow_shape_right = 0.;
        p.brow_len = 0.;
        p.brow_len_left = 0.;
        p.brow_len_right = 0.;
        p.brow_tail = 0.;
        p.brow_tail_left = 0.;
        p.brow_tail_right = 0.;
        if fields.is_empty() {
            return None;
        }
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for f in &fields {
            let b = f.bounds();
            for i in 0..2 {
                bounds[i] = bounds[i].min(b[i]);
                bounds[i + 2] = bounds[i + 2].max(b[i + 2]);
            }
        }
        Some(Self {
            fields,
            bounds,
            frame: *frame,
        })
    }

    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    pub(super) fn eval(
        &self,
        x: f32,
        y: f32,
        guard: Option<&SemanticWarpGuard>,
        fx: f32,
        fy: f32,
    ) -> Point {
        let mut point = [x, y];
        if x < self.bounds[0] || y < self.bounds[1] || x > self.bounds[2] || y > self.bounds[3] {
            return point;
        }
        let keep = |q: Point| {
            let mut keep = 1.;
            for zone in [self.frame.prot_nose, self.frame.prot_mouth] {
                let d = sub(q, [zone[0], zone[1]]);
                let u = dot(d, self.frame.ex) / zone[2].max(1.);
                let v = dot(d, self.frame.ey) / zone[3].max(1.);
                keep *= super::smoothstep(0.8464, 2.0164, u * u + v * v);
            }
            if let Some(g) = guard {
                let gx = (q[0] + 0.5) * fx - 0.5;
                let gy = (q[1] + 0.5) * fy - 0.5;
                // The explicit lens mask can end below a thin upper rim.
                // Keep that rim inside the rigid part of its feather. The
                // AllFace residual alone also includes lashes and makeup.
                let rim = super::smoothstep(0.05, 0.25, g.eye_glasses_lock_at(gx, gy));
                // The broad head feather reaches across narrow temples. On
                // exposed skin the local contour already supplies its own
                // falloff, so keep the measured extension up to the hairline.
                let face_skin = g.face_skin_at(gx, gy);
                let skin = super::smoothstep(0.55, 0.90, face_skin)
                    * g.hand_occ_keep_at(gx, gy)
                    * (1. - g.headwear_at(gx, gy));
                // hair_at includes the Gaussian halo. Reuse the head guard's
                // pure-hair rule so that halo cannot dim exposed brow tails.
                let hair = g.hair_at(gx, gy) * (1. - (2. * face_skin).clamp(0., 1.));
                keep *= g.small_face_at(gx, gy).max(skin)
                    * (1. - g.bg_lock_at(gx, gy))
                    * (1. - g.eye_lock_at(gx, gy))
                    * (1. - rim)
                    * (1. - hair)
                    * (1. - g.solid_occ_at(gx, gy));
            }
            keep
        };
        for grid in &self.fields {
            let b = grid.bounds();
            if point[0] < b[0] || point[1] < b[1] || point[0] > b[2] || point[1] > b[3] {
                continue;
            }
            if let Some(src) = grid.source_of(point[0], point[1]) {
                let d = sub(src, point);
                let dst_keep = keep(point);
                let src_keep = keep(add2(point, mul(d, dst_keep)));
                point = add2(point, mul(d, dst_keep * src_keep));
            }
        }
        point
    }
}
