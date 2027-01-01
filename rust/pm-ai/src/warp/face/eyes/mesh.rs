//! Native 194-point eye geometry. Work in source pixels and invert local
//! triangles once per field sample, in the reverse order of the draws.
use super::{lr_signed, signed_gain};
use crate::warp::{
    absolute_pair, add2,
    dense::{
        cranial_mesh_common::{clamp_edge_factor, TriangleGridIndex},
        SemanticWarpGuard,
    },
    dot,
    gingiva::source::subdivide,
    len, mul, sub, subdiv2d, FaceFrame, LiquifyParams,
};
use crate::Face;

type Pt = [f32; 2];
type Arc = [Pt; 15];
type Ring = [Pt; 28];

fn mid(a: Pt, b: Pt) -> Pt {
    mul(add2(a, b), 0.5)
}
fn extend(o: Pt, p: Pt, scale: f32) -> Pt {
    add2(o, mul(sub(p, o), scale))
}
fn unit(v: Pt) -> Option<Pt> {
    let d = len(v);
    (d > 1e-5 && d.is_finite()).then(|| mul(v, 1. / d))
}
fn arc(a: Pt, b: Pt, c: Pt) -> Option<Arc> {
    let mut res = [[0.; 2]; 15];
    subdivide(&[a, b, c], &mut res).ok()?;
    Some(res)
}
fn ring(a: Pt, b: Pt, c: Pt, d: Pt) -> Option<Ring> {
    let mut res = [[0.; 2]; 28];
    res[..14].copy_from_slice(&arc(a, b, c)?[..14]);
    res[14..].copy_from_slice(&arc(c, d, a)?[..14]);
    Some(res)
}

// Type 1010 measures the radial gap on the entire eye rim, but only
// displacements on the first arc (including both corners) bound the gain.
// Samples 24..=27 still move even when their weights exceed the candidates.
fn outer_corner_limit(
    axis_px: Pt,
    amount: f32,
    clearance_px: f32,
    samples: impl Iterator<Item = (usize, f32)>,
) -> f32 {
    const LAST_ARC_SAMPLE: usize = 14;
    // Source-pixel initial gap and the strict double-precision comparison
    // used to skip negligible motion before dividing by its length.
    const INITIAL_GAP_PX: f32 = 10_000.;
    const MIN_MOTION_PX: f64 = 0.0001;
    let gap_px = clearance_px.min(INITIAL_GAP_PX);
    let mut limit = 1.0_f32;
    for (index, weight) in samples {
        if index > LAST_ARC_SAMPLE {
            continue;
        }
        let motion = mul(axis_px, amount * weight);
        let length_px = dot(motion, motion).sqrt();
        if f64::from(length_px) > MIN_MOTION_PX {
            limit = limit.min(gap_px / length_px);
        }
    }
    limit
}

// Fixed strips can cross on profile views or tightly closed eyes. In
// that case, as for the two dynamic lid stages, triangulate the source
// before applying motion. This keeps diagonals stable while dragging.
fn mesh(src: &[Pt], dst: &mut [Pt], mut tris: Vec<[u16; 3]>) -> Option<TriangleGridIndex> {
    let area = |pts: &[Pt], ids: [usize; 3]| {
        let [a, b, c] = ids.map(|i| pts[i]);
        subdiv2d::area2(a, b, c)
    };
    if tris.is_empty() || tris.iter().any(|t| area(src, t.map(usize::from)) <= 0.) {
        let indices = subdiv2d::triangulate_source_px(src, [1, 1]).ok()?.indices;
        tris = indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
    }
    for _ in 0..12 {
        let mut safe = true;
        for &t in &tris {
            let ids = t.map(usize::from);
            if area(dst, ids) < 0.2 * area(src, ids) {
                for i in ids {
                    dst[i] = mid(src[i], dst[i]);
                }
                safe = false;
            }
        }
        if safe {
            return Some(TriangleGridIndex::build(src, dst, &tris, true));
        }
    }
    None
}

struct Eye<'a> {
    p: &'a [Pt],
    right: bool,
    outer: Pt,
    top: Pt,
    inner: Pt,
    bottom: Pt,
    center: Pt,
    pupil: Pt,
}

impl<'a> Eye<'a> {
    fn new(p: &'a [Pt], right: bool) -> Self {
        let i = if right { 36 } else { 18 };
        Self {
            p,
            right,
            outer: p[i],
            top: p[i + 2],
            inner: p[i + 4],
            bottom: p[i + 6],
            center: p[i + 8],
            pupil: p[i + 17],
        }
    }

    // Source P35/P53 and its two iris-ring neighbours precede the
    // prepared Q20..36/Q37..53 eyelid samples in the size calculation.
    fn size(&self, degree: f32) -> Option<TriangleGridIndex> {
        const BASE: [f32; 28] = [
            1., 0.59, 0.40, 0.20, 0.13, 0.10, 0.05, 0.05, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.28,
            0.65, 0.70, 0.70, 0.70, 1., 1., 1., 1., 1., 0.85, 0.68, 0.68, 0.70,
        ];
        let mut src = [[0.; 2]; 72];
        let start = if self.right { 36 } else { 18 };
        let [r0, r1] = [self.p[start + 9], self.p[start + 13]];
        let mean = mul(add2(add2(self.pupil, r0), r1), 1. / 3.);
        let extent = 0.5 * (len(sub(r0, mean)) + len(sub(r1, mean)));
        let mut contour = [[0.; 2]; 17];
        subdivide(&self.p[start..=start + 4], &mut contour[..=8]).ok()?;
        let lower = [4, 5, 6, 7, 0].map(|i| self.p[start + i]);
        subdivide(&lower, &mut contour[8..]).ok()?;
        src[0] = self.pupil;
        for (v, &pt) in src[1..16].iter_mut().zip(&contour) {
            let d = len(sub(pt, self.pupil));
            *v = extend(
                self.pupil,
                pt,
                0.700001 * 1.550001 * (extent / d.max(1e-6)).min(1.),
            );
        }

        let (a, b) = if self.right {
            (self.inner, self.outer)
        } else {
            (self.outer, self.inner)
        };
        let e = |p, r| extend(self.center, p, r);
        let upper = e(self.top, 1.8);
        let lower = e(self.bottom, 1.8);
        src[16..44].copy_from_slice(&ring(e(a, 1.3), upper, e(b, 1.3), lower)?);
        let edge = 1. + 0.45 * 1.500001;
        src[44..].copy_from_slice(&ring(
            e(a, edge),
            e(upper, 1. + 0.45 * 2.500001),
            e(b, edge),
            e(lower, 1. + 0.45 * 3.000001),
        )?);
        let mut dst = src;
        let gain = 0.25 * signed_gain(degree, 1., 1.3);
        for i in 1..16 {
            dst[i] = extend(self.pupil, src[i], 1. + 0.2 * gain);
        }
        for (i, &base) in BASE.iter().enumerate() {
            let d = i.abs_diff(14).min(i).min(28 - i);
            let horizontal = ((d + 1) as f32 / 7.).min(1.);
            let attenuation = if i == 0 || i >= 14 {
                1. - 0.75 * horizontal
            } else {
                1.
            };
            let weight = 1.5 * base * horizontal * attenuation;
            dst[16 + i] = extend(self.center, src[16 + i], 1. + gain * weight);
        }
        mesh(&src, &mut dst, super::topology::size(self.right))
    }

    // Type 1010 distributes each signed corner adjustment over its own
    // nine samples. The bridge vertices and the outer ring stay fixed.
    fn corners(&self, inside: f32, outside: f32) -> Option<TriangleGridIndex> {
        let e = |p, r| extend(self.center, p, r);
        let top = e(self.top, 1.8);
        let bottom = e(self.bottom, 1.8);
        let mut src = [[0.; 2]; 60];
        src[..28].copy_from_slice(&ring(self.outer, top, self.inner, bottom)?);
        src[28..56].copy_from_slice(&ring(
            e(self.outer, 1. + 0.45 * 1.650001),
            e(top, 1. + 0.45 * 2.500001),
            e(self.inner, 1. + 0.45 * 1.400001),
            e(bottom, 1. + 0.45 * 3.000001),
        )?);
        for (k, i) in [4, 10].into_iter().enumerate() {
            let (a, b) = (src[i], src[28 - i]);
            src[56 + 2 * k] = add2(mul(a, 0.333), mul(b, 0.666));
            src[57 + 2 * k] = add2(mul(a, 0.666), mul(b, 0.333));
        }
        let mut dst = src;
        for (inner, t) in [(true, inside), (false, outside)] {
            if t == 0. {
                continue;
            }
            let weights = match (inner, t > 0.) {
                (true, true) => [0.14, 0.34, 0.50, 0.74, 1., 0.52, 0.40, 0.28, 0.],
                (true, false) => [0.10, 0.30, 0.48, 0.70, 0.90, 1., 0.50, 0.30, 0.07],
                (false, true) => [0., 0.48, 0.78, 1., 0.38, 0.35, 0.18, 0.08, 0.],
                (false, false) => [0.10081, 0.30027, 0.50, 0.85, 0.34, 0.42, 0.25, 0.10, 0.],
            };
            // Recompute all 28 source-pixel gaps after the inner adjustment.
            let clearance_px = (0..28)
                .map(|i| len(sub(dst[i + 28], self.center)) - len(sub(dst[i], self.center)))
                .fold(f32::INFINITY, f32::min)
                .max(0.);
            let first = if inner { 10 } else { 24 };
            let samples = weights
                .into_iter()
                .enumerate()
                .map(|(j, w)| ((first + j) % 28, w));
            // Full-scale gain is a fraction of the half-span between corners.
            const CORNER_GAIN: f32 = 0.1200001;
            let axis_px = mul(sub(self.inner, self.outer), if inner { 0.5 } else { -0.5 });
            let amount = t * CORNER_GAIN;
            let limit = if inner {
                (clearance_px / (len(axis_px) * amount.abs()).max(1e-6)).min(1.)
            } else {
                outer_corner_limit(axis_px, amount, clearance_px, samples.clone())
            };
            let shift = mul(axis_px, amount * limit);
            for (i, w) in samples {
                dst[i] = add2(dst[i], mul(shift, w));
            }
        }
        mesh(&src, &mut dst, Vec::new())
    }

    // Type 1011 targets the outer lower lid. The right side has the
    // opposite arc direction and its support samples are offset by one.
    fn lid(&self, degree: f32) -> Option<TriangleGridIndex> {
        let (a, b) = if self.right {
            (self.inner, self.outer)
        } else {
            (self.outer, self.inner)
        };
        let upper = arc(a, self.top, b)?;
        let lower = arc(b, self.bottom, a)?;
        let support = arc(
            extend(self.center, b, 1. + 0.30 * 1.500001),
            extend(self.top, self.bottom, 1.90),
            extend(self.center, a, 1. + 0.30 * 1.500001),
        )?;
        let mut src = [[0.; 2]; 50];
        src[..14].copy_from_slice(&upper[1..]);
        src[14..28].copy_from_slice(&lower[1..]);
        let offset = usize::from(!self.right);
        src[28..42].copy_from_slice(&support[offset..offset + 14]);
        let pairs = if self.right {
            [(12, 6), (6, 12)]
        } else {
            [(2, 8), (8, 2)]
        };
        for (k, (i, j)) in pairs.into_iter().enumerate() {
            for t in 1..=4 {
                src[41 + k * 4 + t] = extend(lower[j], upper[i], t as f32 * 0.2);
            }
        }
        let weights = if degree > 0. {
            [0.06, 0.11, 0.23, 0.36, 0.42, 0.30]
        } else {
            [0.03, 0.08, 0.17, 0.28, 0.40, 0.27]
        };
        let mut dst = src;
        for (i, w) in weights.into_iter().enumerate() {
            let (v, s) = if self.right {
                (18 - i, 34 - i)
            } else {
                (22 + i, 35 + i)
            };
            dst[v] = extend(src[v], src[s], 0.6 * degree * w);
        }
        mesh(&src, &mut dst, Vec::new())
    }

    fn tilt(&self, degree: f32) -> Option<TriangleGridIndex> {
        let mut src = [self.pupil; 20];
        let p = self.p;
        let (eye, temple, side) = if self.right {
            (36, 141, 9)
        } else {
            (18, 109, 0)
        };
        for (v, &pt) in src[1..9].iter_mut().zip(&p[eye..eye + 8]) {
            *v = extend(self.pupil, pt, 1.2);
        }
        let contour = |i: usize| p[if self.right { temple - i } else { temple + i }];
        let shift =
            usize::from(len(sub(contour(0), self.outer)) >= 1.5 * len(sub(contour(1), self.outer)));
        let jaw = |i: usize| contour(i + shift);
        let nose = if self.right { 66 } else { 59 };
        src[9..16].copy_from_slice(&[
            p[temple],
            p[side],
            p[side + 8],
            p[side + 7],
            p[side + 6],
            p[side + 5],
            p[nose],
        ]);
        src[16] = extend(jaw(2), p[nose + 1], 5. / 6.);
        for j in 0..3 {
            src[17 + j] = extend(jaw(3), p[nose + 2], (3 - j) as f32 / 5.);
        }
        let mut dst = src;
        let (s, c) = (degree * if self.right { 0.06 } else { -0.06 }).sin_cos();
        for i in 1..9 {
            let [x, y] = sub(src[i], self.pupil);
            dst[i] = add2(self.pupil, [x * c + y * s, y * c - x * s]);
        }
        mesh(&src, &mut dst, super::topology::tilt(self.right))
    }

    fn movement(&self, slide: Pt, rise: Pt) -> Option<(TriangleGridIndex, Pt)> {
        let (a, b) = if self.right {
            (self.inner, self.outer)
        } else {
            (self.outer, self.inner)
        };
        let e = |p, r| extend(self.center, p, r);
        let mut src = [[0.; 2]; 60];
        for (offset, midpoint) in [(0, self.top), (30, self.bottom)] {
            let mid = e(midpoint, 1.8);
            let edge = 1. + 0.45 * 1.500001;
            src[offset..offset + 15].copy_from_slice(&arc(
                e(a, edge),
                e(mid, 1. + 0.45 * 3.000001),
                e(b, edge),
            )?);
            src[offset + 15..offset + 30].copy_from_slice(&arc(e(a, 1.3), mid, e(b, 1.3))?);
        }
        let mut dst = src;
        let mut center = self.center;
        for (i, v) in [slide, rise].into_iter().enumerate() {
            if v == [0.; 2] {
                continue;
            }
            let mut gap = f32::INFINITY;
            for k in [0, 30] {
                for j in (0..4).chain(11..15) {
                    let outer = len(sub(dst[k + j], center));
                    let inner = len(sub(dst[k + j + 15], center));
                    gap = gap.min(outer - inner);
                }
            }
            let shift = mul(v, gap.max(0.));
            for k in [15, 45] {
                for pt in &mut dst[k..k + 15] {
                    *pt = add2(*pt, shift);
                }
            }
            // Only the distance stage writes back the cached liquid centre.
            if i == 0 {
                center = add2(center, shift);
            }
        }
        Some((
            mesh(&src, &mut dst, super::topology::movement(self.right))?,
            center,
        ))
    }
}

/// The F6–10 group and the subsequent EyeRefine mesh straddle the
/// nose/mouth/brow passes. Keep their inverse sampling steps separate.
pub(in crate::warp) struct EyeField {
    early: Vec<TriangleGridIndex>,
    late: Vec<TriangleGridIndex>,
    pub(in crate::warp) centers: [Pt; 2],
    size: Pt,
    frame: FaceFrame,
}
impl EyeField {
    pub(in crate::warp) fn take(
        face: &Face,
        frame: &FaceFrame,
        p: &mut LiquifyParams,
        size: Pt,
    ) -> Option<Self> {
        let pair = |m, l, r| {
            let (a, b) = lr_signed(m, l, r);
            [a, b]
        };
        let dist = absolute_pair(p.eye_dist, p.eye_dist_left, p.eye_dist_right);
        let pos = pair(p.eye_pos, p.eye_pos_left, p.eye_pos_right);
        let tilt = pair(p.eye_tilt, p.eye_tilt_left, p.eye_tilt_right);
        let scale = pair(p.eye_size, p.eye_size_left, p.eye_size_right);
        let inside = pair(p.eye_corner_in, p.eye_corner_in_left, p.eye_corner_in_right);
        let outside = pair(
            p.eye_corner_out,
            p.eye_corner_out_left,
            p.eye_corner_out_right,
        );
        let lid = pair(p.eye_lid_down, p.eye_lid_down_left, p.eye_lid_down_right);
        if [dist, pos, tilt, scale, inside, outside, lid]
            .iter()
            .flatten()
            .all(|&x| x == 0.)
        {
            return None;
        }
        let pts = face
            .landmarks_194
            .as_deref()
            .filter(|lm| lm.len() == 194 && lm.iter().flatten().all(|x| x.is_finite()))?;
        let eyes = [Eye::new(pts, false), Eye::new(pts, true)];
        let mut centers = [eyes[0].center, eyes[1].center];
        let mut early = Vec::new();
        let mut late = Vec::new();
        let factors = super::eye_factors(face, pts, frame);
        for (i, eye) in eyes.iter().enumerate() {
            let factor = factors[i];
            if factor == 0. {
                continue;
            }
            if tilt[i] != 0. {
                late.push(eye.tilt(tilt[i] * factor)?);
            }
            if dist[i] != 0. || pos[i] != 0. {
                let x_axis = unit(sub(eyes[1].center, eyes[0].center))?;
                let glabella = |j: usize| {
                    extend(
                        mid(pts[j + 3], pts[j + 6]),
                        mid(pts[j + 4], pts[j + 5]),
                        1.25,
                    )
                };
                let y_axis = unit(sub(pts[57], mid(glabella(0), glabella(9))))?;
                let slide = mul(
                    x_axis,
                    dist[i] * factor * if i == 0 { -0.40000099 } else { 0.40000099 },
                );
                let rise = mul(y_axis, -pos[i] * factor * 0.4500001);
                let (m, c) = eye.movement(slide, rise)?;
                late.push(m);
                centers[i] = c;
            }
            if scale[i] != 0. {
                early.push(eye.size(scale[i] * factor)?);
            }
            if inside[i] != 0. || outside[i] != 0. {
                early.push(eye.corners(inside[i] * factor, outside[i] * factor)?);
            }
            if lid[i] != 0. {
                early.push(eye.lid(lid[i] * factor)?);
            }
        }
        // Only consume the group once all requested geometry was built.
        macro_rules! reset { ($($k:ident),+) => { $(p.$k=Default::default();)+ } }
        reset!(
            eye_dist,
            eye_dist_left,
            eye_dist_right,
            eye_pos,
            eye_pos_left,
            eye_pos_right,
            eye_tilt,
            eye_tilt_left,
            eye_tilt_right,
            eye_size,
            eye_size_left,
            eye_size_right,
            eye_corner_in,
            eye_corner_in_left,
            eye_corner_in_right,
            eye_corner_out,
            eye_corner_out_left,
            eye_corner_out_right,
            eye_lid_down,
            eye_lid_down_left,
            eye_lid_down_right
        );
        if early.is_empty() && late.is_empty() {
            return None;
        }
        Some(Self {
            early,
            late,
            centers,
            size,
            frame: *frame,
        })
    }

    pub(in crate::warp) fn bounds(&self) -> [f32; 4] {
        let mut b = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for m in self.early.iter().chain(&self.late) {
            let q = m.bounds();
            for j in 0..2 {
                b[j] = b[j].min(q[j]);
                b[j + 2] = b[j + 2].max(q[j + 2]);
            }
        }
        b
    }

    fn allow(&self, pt: Pt, guard: Option<&SemanticWarpGuard>, sx: f32, sy: f32) -> f32 {
        let mut keep = 1.;
        for zone in [self.frame.prot_nose, self.frame.prot_mouth] {
            let v = sub(pt, [zone[0], zone[1]]);
            let r = (dot(v, self.frame.ex) / zone[2].max(1.)).powi(2)
                + (dot(v, self.frame.ey) / zone[3].max(1.)).powi(2);
            keep *= super::smoothstep01((r - 0.8464) / (2.0164 - 0.8464));
        }
        if let Some(g) = guard {
            let fx = (pt[0] + 0.5) * sx - 0.5;
            let fy = (pt[1] + 0.5) * sy - 0.5;
            let glasses = super::smoothstep01((g.eye_glasses_lock_at(fx, fy) - 0.05) / 0.20);
            keep *= g.small_face_at(fx, fy) * (1. - glasses);
        }
        keep
    }
    pub(in crate::warp) fn eval(
        &self,
        mut point: Pt,
        late: bool,
        guard: Option<&SemanticWarpGuard>,
        sx: f32,
        sy: f32,
    ) -> Pt {
        for m in if late { &self.late } else { &self.early } {
            let [l, t, r, b] = m.bounds();
            let [x, y] = point;
            if x < l || x > r || y < t || y > b {
                continue;
            }
            let Some(src) = m.source_of(x + 0.5, y + 0.5) else {
                continue;
            };
            let mut keep = clamp_edge_factor(src[0], src[1], self.size[0], self.size[1]);
            let src = sub(src, [0.5; 2]);
            keep *= self.allow(point, guard, sx, sy);
            keep *= self.allow(extend(point, src, keep), guard, sx, sy);
            point = extend(point, src, keep);
        }
        point
    }
}
