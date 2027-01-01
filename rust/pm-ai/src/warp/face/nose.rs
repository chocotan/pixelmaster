//! Nasal geometry. The dense path projects six controls onto one local mesh.
//! The additional radix control and the 106-point sidecar use Mode B.

use crate::warp::{
    add2,
    dense::{
        cranial_mesh_common::{clamp_edge_factor, stabilize_triangles, TriangleGridIndex},
        eval_mode_b_tables, SemanticWarpGuard,
    },
    dot,
    gingiva::source::subdivide,
    len, mul, sub, subdiv2d, FaceFrame, LiquifyParams, WarpOp, PROTECT_EYES, PROTECT_MOUTH,
    PROTECT_SEM_EYES, PROTECT_SEM_GLASSES, PROTECT_SEM_TEETH,
};
use crate::Face;

use super::encode::{
    op_push, op_scale, signed_gain, FaceMetrics, LM_NOSE_ALAR_L, LM_NOSE_ALAR_R,
    LM_NOSE_BRIDGE_LOWER, LM_NOSE_BRIDGE_UPPER, LM_NOSE_ROOT, LM_NOSE_TIP,
};

type Point = [f32; 2];
type Points = [Point; 56];
const VISIBILITY_FLOOR: f32 = 0.85;

// Fixed frontal topology: two mirrored strips and six triangles closing the
// bridge and philtrum. Generate the opposite side with the same winding.
const FRONTAL: [[u16; 3]; 90] = {
    const fn mirror(i: u16) -> u16 {
        match i {
            6..=15 => i + 10,
            26..=29 => i + 4,
            35..=44 => 90 - i,
            _ => i,
        }
    }
    let side = [
        [0, 1, 6],
        [0, 6, 34],
        [1, 2, 7],
        [1, 7, 6],
        [2, 8, 7],
        [2, 12, 8],
        [3, 4, 13],
        [3, 13, 12],
        [4, 5, 14],
        [4, 14, 13],
        [5, 15, 14],
        [6, 7, 36],
        [6, 35, 34],
        [6, 36, 35],
        [7, 8, 37],
        [7, 37, 36],
        [8, 9, 26],
        [8, 12, 9],
        [8, 26, 37],
        [9, 10, 28],
        [9, 12, 13],
        [9, 13, 14],
        [9, 14, 10],
        [9, 27, 26],
        [9, 28, 27],
        [10, 11, 29],
        [10, 14, 15],
        [10, 15, 11],
        [10, 29, 28],
        [11, 15, 43],
        [11, 42, 29],
        [11, 43, 42],
        [15, 44, 43],
        [26, 27, 38],
        [26, 38, 37],
        [27, 28, 39],
        [27, 39, 38],
        [28, 29, 41],
        [28, 40, 39],
        [28, 41, 40],
        [29, 42, 41],
        [36, 37, 38],
    ];
    let mut triangles = [[0; 3]; 90];
    let mut i = 0;
    while i < side.len() {
        let [a, b, c] = side[i];
        triangles[2 * i] = [a, b, c];
        triangles[2 * i + 1] = [mirror(a), mirror(c), mirror(b)];
        i += 1;
    }
    triangles[84] = [2, 22, 12];
    triangles[85] = [3, 12, 22];
    triangles[86] = [5, 45, 15];
    triangles[87] = [15, 45, 44];
    triangles[88] = [5, 46, 45];
    triangles[89] = [5, 25, 46];
    triangles
};

fn mix(a: Point, b: Point, t: f32) -> Point {
    add2(a, mul(sub(b, a), t))
}

fn mid(a: Point, b: Point) -> Point {
    mul(add2(a, b), 0.5)
}

// P is the native 194-point layout. Only construct the prepared Q anchors
// used by this organ. Q54 is between the brows, Q55..73 are P54..72.
fn source(p: &[Point]) -> Option<Points> {
    let brow = |j| {
        let inner = mid(p[j + 4], p[j + 5]);
        mix(inner, mid(p[j + 3], p[j + 6]), -0.25)
    };
    let mut s = [[0.; 2]; 56];
    s[0] = mid(brow(0), brow(9));
    s[1] = p[54];
    s[2] = p[55];
    // Intersect the alar and nasal axes in local coordinates, avoiding
    // cancellation between products of large full-frame coordinates.
    let cross = |[x, y]: Point, [u, v]: Point| x * v - y * u;
    let across = sub(p[69], p[62]);
    let along = sub(p[57], p[56]);
    let det = cross(across, along);
    if det.abs() <= 1e-8 {
        return None;
    }
    s[3] = mix(p[62], p[69], cross(sub(p[56], p[62]), along) / det);
    s[4] = p[57];
    s[5] = p[58];
    s[34] = mix(s[0], s[1], -0.25);
    // Prepared Q108..114, seven points above the upper lip.
    subdivide(
        &[mid(p[63], p[73]), mid(p[78], p[58]), mid(p[83], p[70])],
        &mut s[42..49],
    )
    .ok()?;
    for side in 0..2 {
        let i = side * 10;
        let flank = |j: usize| p[j + side * 7];
        let inner = brow(9 * side);
        let eye = mix(p[54], p[22 + 18 * side], 0.85);
        s[i + 6] = mix(s[0], inner, 0.3);
        s[i + 7] = mix(p[54], eye, 0.3);
        s[i + 8] = mix(p[56], flank(60), 0.7);
        s[i + 9] = flank(62);
        s[i + 10] = mid(flank(63), flank(64));
        s[i + 11] = mix(s[43 + 4 * side], flank(63), 0.3);
        for (j, k) in [3, 4, 4, 5].into_iter().enumerate() {
            s[i + 12 + j] = mid(s[k], s[i + 8 + j]);
        }

        // The cheek guide curves have collinear midpoint controls. Their
        // chord-length cubic samples reduce to straight-line fractions.
        let jaw = |j: usize| p[if side == 0 { 109 + j } else { 141 - j }];
        let corner = p[18 + 18 * side];
        let offset = usize::from(len(sub(jaw(0), corner)) >= 1.5 * len(sub(jaw(1), corner)));
        let cheek = |j: usize, t: f32| mix(jaw(2 + j + offset), flank(60 + j), t);
        let h = 26 + 4 * side;
        s[h] = mid(cheek(0, 5. / 6.), cheek(1, 4. / 5.));
        s[h + 1] = mid(cheek(1, 4. / 5.), cheek(2, 0.75));
        s[h + 2] = cheek(3, 0.75);
        let lip = s[42 + 6 * side];
        s[h + 3] = mix(mid(lip, flank(63)), s[h + 2], 0.2);
        let rim = |j: usize| if side == 0 { 35 + j } else { 55 - j };
        s[rim(0)] = mix(s[34], inner, if side == 0 { 0.6 } else { 0.600001 });
        s[rim(1)] = mix(inner, eye, 0.3);
        s[rim(2)] = eye;
        s[rim(3)] = mid(cheek(0, 4. / 6.), cheek(1, 3. / 5.));
        s[rim(4)] = mid(cheek(1, 3. / 5.), cheek(2, 0.5));
        s[rim(5)] = cheek(3, 0.5);
        s[rim(6)] = mid(mix(jaw(7 + offset), lip, 2. / 3.), s[rim(5)]);
    }
    (s.iter().flatten().all(|v| v.abs() < 100_000.)
        && len(sub(s[3], s[1])) > 1e-4
        && len(sub(s[17], s[7])) > 1e-4)
        .then_some(s)
}

// Independent of the horizontal-shift guard. The visibility scores refer
// to the first-stage 142 landmarks, before insertion of the support points.
fn factors(p: &[Point], visibility: &[f32], pose: [f32; 3]) -> [f32; 3] {
    let n = [56, 57, 58, 62, 63, 64, 65, 69, 70, 71, 72]
        .into_iter()
        .filter(|&i| visibility[i] < VISIBILITY_FLOOR)
        .count();
    let quality = match n {
        0..=3 => 1.,
        4..=5 => 0.45,
        6..=7 => 0.3,
        _ => return [0.; 3],
    };
    let [pitch, yaw, _] = pose.map(f32::abs);
    let left = len(sub(p[113], p[57]));
    let right = len(sub(p[137], p[57]));
    let ratio = left.min(right) / left.max(right).max(1e-6);
    let mut lr = [1., 1.];
    lr[usize::from(left >= right)] = if yaw < 15. {
        1.
    } else if yaw < 30. {
        0.5 + 0.5 * ratio
    } else if yaw < 45. {
        ratio
    } else {
        0.
    };
    // The two discontinuities at 15 and 25 degrees are intentional.
    let height = if pitch < 15. {
        1.
    } else if pitch < 25. {
        0.5 + 0.05 * (pitch - 15.)
    } else {
        0.5 * ((pitch - 25.) * 0.1).min(1.)
    };
    [lr[0] * quality, lr[1] * quality, height * quality]
}

fn shift_factors(p: &[Point]) -> [f32; 2] {
    let base = len(sub(p[54], p[125]));
    let right = len(sub(p[40], p[54]));
    if base <= 0. || right <= 0. {
        return [0.; 2];
    }
    let eye_ratio = len(sub(p[22], p[54])) / right;
    let [l, r] = [109, 126].map(|start| {
        p[start..start + 15]
            .iter()
            .map(|&q| len(sub(p[57], q)) / base)
            .fold(1., f32::min)
    });
    let mut lr = [1., 1.];
    if l != r && l.min(r) < 0.26 {
        let blocked = if l < r {
            eye_ratio < 0.3
        } else {
            eye_ratio > 3.3333
        };
        lr[usize::from(l > r)] = if blocked {
            0.
        } else {
            ((l.min(r) - 0.1) / 0.16).max(0.)
        };
    }
    lr
}

// Orthogonal displacement to the infinite axis AB in the original geometry.
fn project(pt: Point, a: Point, b: Point) -> Point {
    let v = sub(b, a);
    let u = sub(pt, a);
    sub(mul(v, dot(u, v) / dot(v, v)), u)
}

fn destination(s: &Points, degrees: [f32; 6], [left, right, t]: [f32; 3], lr: [f32; 2]) -> Points {
    let [size, wing, bridge, height, tip, shift] = degrees;
    let z = 0.11 * size;
    let b = 0.100000098 * bridge;
    let w = 0.08 * 0.800001025 * wing;
    let mut d = *s;
    for (side, factor) in [left, right].into_iter().enumerate() {
        let i = 6 + side * 10;
        let k = 26 + side * 4;
        // Size, bridge and alar adjustments share the same original axis.
        let weights = [
            0.750000119 * b,
            z + 0.750000119 * b,
            z + 0.750000119 * b,
            z + 0.750000119 * b + w,
            z + w,
            z + w,
        ];
        for (j, g) in weights
            .into_iter()
            .chain([0.800001025 * z + b + w; 4])
            .enumerate()
        {
            let a = i + j;
            d[a] = add2(s[a], mul(project(s[a], s[1], s[3]), factor * g));
        }
        for j in 0..4 {
            let a = k + j;
            let rim = if side == 0 { 38 + j } else { 52 - j };
            d[a] = mix(s[a], s[rim], -factor * 0.800001025 * z);
            if j >= 2 {
                d[a] = add2(d[a], mul(project(s[a], s[1], s[3]), factor * w));
            }
        }
        // The tip reads the current destination, including the other edits.
        let center = mid(d[3], d[4]);
        for (j, weight) in [1., 0.6, 0.3].into_iter().enumerate() {
            let a = i + 7 + j;
            d[a] = mix(d[a], center, tip * 0.300000995 * factor * weight);
        }
    }
    let height = t * signed_gain(height, 0.06, 0.08);
    let horizontal = mul(sub(s[7], s[17]), shift * 0.180000007);
    for a in 1..34 {
        let (weight, h) = match a {
            1..=4 => (1., lr[0].min(lr[1])),
            5 => (0.4, lr[0].min(lr[1])),
            6 | 16 => continue,
            7..=25 => {
                let j = (a - 7) % 10;
                let weight = match j {
                    0..=3 => 0.55,
                    4 => 0.2,
                    5..=7 => 0.7,
                    _ => 0.27,
                };
                (weight, lr[(a - 7) / 10])
            }
            _ => (
                0.32,
                lr[(a - 26) / 4] * [0.15, 0.25, 0.35, 0.7][(a - 26) % 4],
            ),
        };
        d[a] = add2(d[a], mul(project(s[a], s[7], s[17]), height * weight));
        d[a] = add2(d[a], mul(horizontal, h));
    }
    d
}

fn area(p: &Points, tri: [u16; 3]) -> f64 {
    let [a, b, c] = tri.map(|i| p[i as usize]);
    subdiv2d::area2(a, b, c)
}

fn nasal_mesh(
    points: &[Point],
    visibility: &[f32],
    pose: [f32; 3],
    values: [f32; 6],
) -> Option<TriangleGridIndex> {
    if values.iter().all(|v| v.abs() <= 0.01) {
        return None;
    }
    let c = mid(points[21], points[39]);
    let l = len(sub(points[109], c));
    let r = len(sub(points[141], c));
    if l.min(r) <= 0. {
        return None;
    }
    let ratio = l.max(r) / l.min(r);
    let a = 1. - ((ratio - 3.5) / 2.5).clamp(0., 1.);
    if a <= 0. {
        return None;
    }
    let s = source(points)?;
    let degrees = values.map(|x| a * (x / 100.).clamp(-1., 1.));
    let mut d = destination(
        &s,
        degrees,
        factors(points, visibility, pose),
        shift_factors(points),
    );
    if s == d {
        return None;
    }
    let profile = ratio >= 4.
        || [113, 133].into_iter().any(|i| {
            let dist = points[i..i + 5].iter().map(|&q| len(sub(points[57], q)));
            dist.clone().fold(f32::INFINITY, f32::min) <= 0.7 * dist.fold(0., f32::max)
        });
    // Side views can reverse the inner cheek strip even at neutral.
    // Re-triangulate only the source so changing a slider cannot flip diagonals.
    // Vertices already use full-source pixels, hence the unit UV-to-pixel scale.
    let dynamic;
    let tris = if profile || FRONTAL.iter().any(|&tri| area(&s, tri) <= 0.) {
        let indices = subdiv2d::triangulate_source_px(&s, [1, 1]).ok()?.indices;
        dynamic = indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect::<Vec<_>>();
        dynamic.as_slice()
    } else {
        &FRONTAL
    };
    // Constrain only triangles that would collapse under a strong combination.
    // The final dense Jacobian guard remains active after composition.
    stabilize_triangles(&s, &mut d, tris);

    Some(TriangleGridIndex::build(&s, &d, tris, true))
}

pub(in crate::warp) struct NoseField {
    mesh: Option<TriangleGridIndex>,
    radix: Vec<[[f32; 4]; 64]>,
    bounds: [f32; 4],
    size: [f32; 2],
    scale: [f32; 2],
    protected: Vec<Point>,
}

impl NoseField {
    fn clear_mesh_controls(p: &mut LiquifyParams) {
        p.nose_size = 0.;
        p.nose_wing = 0.;
        p.nose_bridge = 0.;
        p.nose_len = 0.;
        p.nose_tip = 0.;
        p.nose_shift = 0.;
    }

    pub(in crate::warp) fn exclusive(mut p: LiquifyParams) -> bool {
        Self::clear_mesh_controls(&mut p);
        p.nose_root = 0.;
        !p.contour_active() && !p.organ_active()
    }

    pub(in crate::warp) fn take(
        face: &Face,
        frame: Option<&FaceFrame>,
        p: &mut LiquifyParams,
        size: [f32; 2],
        scale: [f32; 2],
    ) -> Option<Self> {
        let values = [
            -p.nose_size,
            -p.nose_wing,
            -p.nose_bridge,
            p.nose_len,
            -p.nose_tip,
            -p.nose_shift,
        ];
        if values.iter().all(|v| v.abs() <= 0.01) && p.nose_root.abs() <= 0.01 {
            return None;
        }
        let points = face
            .landmarks_194
            .as_deref()
            .filter(|v| v.len() == 194 && v.iter().flatten().all(|x| x.is_finite()))?;
        let visibility = face
            .visibility_142
            .as_deref()
            .filter(|v| v.len() == 142 && v.iter().all(|x| (0.0..=1.0).contains(x)))?;
        let pose = face
            .pose_euler
            .filter(|v| v.iter().all(|x| x.is_finite()))?;
        // Consume all six controls even when visibility or pose suppresses them.
        // Otherwise the analytic compatibility path would reapply a gated edit.
        Self::clear_mesh_controls(p);
        // A face-like pattern on a headdress can pass detection without a
        // single reliable landmark. The independent shift and radix kernels
        // would otherwise still move the accessory. Keep their own side
        // factors on partially visible faces.
        if visibility.iter().all(|&v| v < VISIBILITY_FLOOR) {
            p.nose_root = 0.;
            return None;
        }
        let mesh = nasal_mesh(points, visibility, pose, values);
        let mut bounds = mesh.as_ref().map_or(
            [
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ],
            TriangleGridIndex::bounds,
        );
        let mut radix = Vec::new();
        // The PM-only radix keeps its Mode B kernel. Evaluate it within this
        // organ so its footprint obeys the same eye and contour protection.
        if p.nose_root.abs() > 0.01 {
            if let Some(frame) = frame {
                let m = FaceMetrics::new(face, frame);
                let mut ops = Vec::with_capacity(2);
                collect_radix_ops(&m, std::mem::take(&mut p.nose_root), &mut ops);
                for op in &ops {
                    let radius = op.rx.max(op.ry);
                    for j in 0..2 {
                        bounds[j] = bounds[j].min(op.center[j] - radius);
                        bounds[j + 2] = bounds[j + 2].max(op.center[j] + radius);
                    }
                }
                radix = super::encode_ops_chunks(&ops, frame, size[0] as u32, size[1] as u32);
            }
        }
        if mesh.is_none() && radix.is_empty() {
            return None;
        }
        let protected = (18..26)
            .chain(36..44)
            .chain(73..95)
            .chain(109..142)
            .map(|i| points[i])
            .filter(|q| {
                (0..2).all(|j| {
                    q[j] >= bounds[j] - 2. / scale[j] && q[j] <= bounds[j + 2] + 2. / scale[j]
                })
            })
            .collect();
        Some(Self {
            mesh,
            radix,
            bounds,
            size,
            scale,
            protected,
        })
    }

    pub(in crate::warp) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    // Pure nasal edits have no other stage that should move these landmarks.
    // Preserve the same fixed samples during Jacobian relaxation, including
    // when no segmentation bank is available.
    pub(in crate::warp) fn pin_samples(&self, mask: &mut [u8], w: usize, h: usize) {
        let [sx, sy] = self.scale;
        for &[x, y] in &self.protected {
            let i = ((x + 0.5) * sx - 0.5).floor() as isize;
            let j = ((y + 0.5) * sy - 0.5).floor() as isize;
            for v in [j, j + 1] {
                for u in [i, i + 1] {
                    if (u as usize) < w && (v as usize) < h {
                        mask[v as usize * w + u as usize] = 1;
                    }
                }
            }
        }
    }

    // A stationary landmark can still move when bilinear sampling blends a
    // displaced neighbour into it. Lock its four grid samples and fade over
    // the next cell. Use grid spacing, independently of image resolution.
    fn clearance(&self, [x, y]: Point) -> f32 {
        let [sx, sy] = self.scale;
        let mut dist = 2f32;
        for &[u, v] in &self.protected {
            dist = dist.min(((u - x) * sx).abs().max(((v - y) * sy).abs()));
        }
        let t = (dist - 1.).max(0.);
        t * t * (3. - 2. * t)
    }

    pub(in crate::warp) fn eval(&self, x: f32, y: f32, guard: Option<&SemanticWarpGuard>) -> Point {
        let dst = [x, y];
        let [l, t, r, b] = self.bounds;
        if x < l || x > r || y < t || y > b {
            return dst;
        }
        let [sx, sy] = self.scale;
        let [sw, sh] = self.size;
        let (dx, dy) = eval_mode_b_tables(&self.radix, x, y, sw, sh, guard, sx, sy);
        let mut src = [x + dx, y + dy];
        if let Some(q) = self
            .mesh
            .as_ref()
            .and_then(|mesh| mesh.source_of(src[0], src[1]))
        {
            src = mix(src, q, clamp_edge_factor(q[0], q[1], sw, sh));
        }
        if src == dst {
            return dst;
        }
        let mut keep = self.clearance(dst).min(self.clearance(src));
        if let Some(g) = guard {
            let allow = |[u, v]: Point| {
                let fx = (u + 0.5) * sx - 0.5;
                let fy = (v + 0.5) * sy - 0.5;
                let lock = g
                    .organ_lock_at(fx, fy)
                    .max(g.teeth_lock_at(fx, fy))
                    .max(g.glasses_lock_val_at(fx, fy))
                    .max(g.solid_occ_at(fx, fy))
                    .max(g.pure_bg_at(fx, fy));
                (1. - lock).clamp(0., 1.)
            };
            keep *= allow(dst);
            keep *= allow(mix(dst, src, keep));
        }
        mix(dst, src, keep)
    }
}

/// Section 2: Nose size & alar slimming (`nose_size`), with proportional bridge taper.
pub(super) fn collect_nose_size_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let nose_t = (p.nose_size / 100.0).clamp(-1.0, 1.0);
    if nose_t.abs() <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let protect = PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH | PROTECT_SEM_GLASSES;

    // 1001 degrees multiply inward projection vectors; Mode B scale is outward.
    let z = -nose_t * 0.109999999;
    ops.push(op_scale(
        frame.nose_center,
        0.92 * frame.nose_w,
        (0.62 * frame.nose_h).min(1.15 * m.nose_lip_gap),
        -z * frame.yaw_mid,
        protect,
    ));
    ops.push(op_scale(
        lm[LM_NOSE_BRIDGE_LOWER],
        0.65 * frame.nose_w,
        0.50 * frame.nose_h,
        -z * 0.800001025 * frame.yaw_mid,
        PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_GLASSES,
    ));

    let alar_shift_l = z * 0.5 * frame.nose_w * frame.yaw_l;
    let alar_shift_r = z * 0.5 * frame.nose_w * frame.yaw_r;
    ops.push(op_push(
        lm[LM_NOSE_ALAR_L],
        0.65 * frame.nose_w,
        0.48 * frame.nose_w,
        mul(ex, alar_shift_l),
        protect,
    ));
    ops.push(op_push(
        lm[LM_NOSE_ALAR_R],
        0.65 * frame.nose_w,
        0.48 * frame.nose_w,
        mul(ex, -alar_shift_r),
        protect,
    ));
}

/// Section 11: Extended Nose Geometry (`nose_len`, `nose_tip`, `nose_wing`, `nose_bridge`, `nose_root`).
pub(super) fn collect_nose_extended_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let protect = PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH | PROTECT_SEM_GLASSES;

    let nl_t = (p.nose_len / 100.0).clamp(-1.0, 1.0);
    if nl_t.abs() > 1e-4 {
        ops.push(op_push(
            lm[LM_NOSE_TIP],
            0.80 * frame.nose_w,
            (0.72 * frame.nose_h).min(0.78 * m.nose_lip_gap),
            mul(
                ey,
                -signed_gain(nl_t, 0.059999999, 0.079999998) * frame.nose_h * frame.yaw_mid,
            ),
            protect,
        ));
    }

    let nt_t = (p.nose_tip / 100.0).clamp(-1.0, 1.0);
    if nt_t.abs() > 1e-4 {
        let tip = -nt_t * 0.300000995;
        ops.push(op_scale(
            lm[LM_NOSE_TIP],
            0.60 * frame.nose_w,
            (0.52 * frame.nose_w).min(0.85 * m.nose_lip_gap),
            -tip * frame.yaw_mid,
            protect,
        ));
    }

    let nw_t = (p.nose_wing / 100.0).clamp(-1.0, 1.0);
    if nw_t.abs() > 1e-4 {
        for (pt, sx, yaw) in [
            (lm[LM_NOSE_ALAR_L], -1.0f32, frame.yaw_l),
            (lm[LM_NOSE_ALAR_R], 1.0f32, frame.yaw_r),
        ] {
            let wing = -nw_t * 0.079999998 * 0.800001025;
            let sh = wing * (0.5 * frame.nose_w) * yaw;
            ops.push(op_push(
                pt,
                0.60 * frame.nose_w,
                0.48 * frame.nose_w,
                mul(ex, -sx * sh),
                protect,
            ));
        }
    }

    let nb_t = (p.nose_bridge / 100.0).clamp(-1.0, 1.0);
    if nb_t.abs() > 1e-4 {
        let bridge_mid = mul(
            add2(lm[LM_NOSE_BRIDGE_UPPER], lm[LM_NOSE_BRIDGE_LOWER]),
            0.5,
        );
        let half_b = 0.28 * frame.nose_w;
        for (sx, yaw) in [(-1.0f32, frame.yaw_l), (1.0f32, frame.yaw_r)] {
            let pt = add2(bridge_mid, mul(ex, sx * half_b));
            let sh = -nb_t * 0.100000098 * half_b * yaw;
            ops.push(op_push(
                pt,
                0.44 * frame.nose_w,
                0.52 * frame.nose_h,
                mul(ex, -sx * sh),
                PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_GLASSES,
            ));
        }
    }

    collect_radix_ops(m, p.nose_root, ops);
}

fn collect_radix_ops(m: &FaceMetrics<'_>, control: f32, ops: &mut Vec<WarpOp>) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let nr_t = (control / 100.0).clamp(-1.0, 1.0);
    if nr_t.abs() > 1e-4 {
        // Positive `nose_root` narrows the nasal radix strictly inside the clearance between
        // `lm[72]` and inner eye corners `lm[39]`/`lm[89]`, reinforced by `PROTECT_SEM_EYES`.
        for (sx, gap, yaw) in [
            (-1.0f32, m.gap_radix_l, frame.yaw_l),
            (1.0f32, m.gap_radix_r, frame.yaw_r),
        ] {
            let rx = (0.48 * gap).min(0.22 * frame.nose_w).max(0.06 * frame.iod);
            let sh = (-nr_t * 0.16 * gap * yaw).clamp(-0.30 * rx, 0.30 * rx);
            let pt = add2(lm[LM_NOSE_ROOT], mul(ex, sx * 0.32 * gap));
            ops.push(op_push(
                pt,
                rx,
                0.30 * frame.nose_h,
                mul(ex, sx * sh),
                PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_GLASSES,
            ));
        }
    }
}

/// Section 15b: Horizontal nasal column shift (`nose_shift`).
pub(super) fn collect_nose_shift_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let nsh_t = (p.nose_shift / 100.0).clamp(-1.0, 1.0);
    if nsh_t.abs() <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;
    // 3-station nasal column translates radix-to-tip cohesively without bending or lip leak.
    let base_dx = nsh_t * 0.180000007 * frame.nose_w * frame.yaw_mid;
    let bridge_rx =
        (0.62 * m.gap_radix_l.min(m.gap_radix_r)).clamp(0.28 * frame.nose_w, 0.50 * frame.nose_w);
    let stations = [
        (
            lm[LM_NOSE_BRIDGE_UPPER],
            0.65f32,
            bridge_rx,
            0.42 * frame.nose_h,
            PROTECT_EYES
                | PROTECT_MOUTH
                | PROTECT_SEM_EYES
                | PROTECT_SEM_TEETH
                | PROTECT_SEM_GLASSES,
        ),
        (
            lm[LM_NOSE_BRIDGE_LOWER],
            0.90f32,
            0.64 * frame.nose_w,
            0.46 * frame.nose_h,
            PROTECT_EYES
                | PROTECT_MOUTH
                | PROTECT_SEM_EYES
                | PROTECT_SEM_TEETH
                | PROTECT_SEM_GLASSES,
        ),
        (
            frame.nose_center,
            1.00f32,
            0.78 * frame.nose_w,
            (0.54 * frame.nose_h).min(0.80 * m.nose_lip_gap),
            PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH | PROTECT_SEM_GLASSES,
        ),
    ];
    for (pt, w, rx, ry, pmask) in stations {
        ops.push(op_push(pt, rx, ry, mul(frame.ex, base_dx * w), pmask));
    }
}
