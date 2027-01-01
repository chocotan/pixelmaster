//! Mouth landmark meshes and fallback analytic warp operations.

use super::encode::{
    feature_rotate, op_push, op_scale, signed_gain, FaceMetrics, LM_MOUTH_CORNER_L,
    LM_MOUTH_CORNER_R, LM_MOUTH_LOWER_CENTER,
};
use crate::analyzer::PhotoAnalysis;
use crate::anatomy::lm194;
use crate::warp::dense::{
    cranial_mesh_common::{clamp_edge_factor, stabilize_triangles, TriangleGridIndex},
    SemanticWarpGuard,
};
use crate::warp::gingiva::source::{perimeter, side_ratios, subdivide};
use crate::warp::{
    add2, dot, len, mul, sub, subdiv2d, LiquifyParams, Protect, WarpOp,
};
use crate::Face;
use pm_render_contract::semantics::LocalToneSemantic;

type Point = [f32; 2];

fn midpoint(a: Point, b: Point) -> Point {
    mul(add2(a, b), 0.5)
}

fn degree(a: f32) -> f32 {
    (a * 0.01).clamp(-1., 1.)
}

/// P is the installed 142+52 order. Only the required prepared landmarks are
/// derived: Q59 = P58, Q74..107 = P73..106, Q111 = (P58+P78)/2, Q221 = P107.
struct Lips {
    contour: [Point; 60],
    boundary: [Point; 32],
    shift_boundary: [Point; 32],
    corner_support: [Point; 2],
    center: Point,
    pivot: Point,
    up: Point,
    upper: f32,
    lower: f32,
    attenuation: f32,
    factors: [f32; 4],
}

impl Lips {
    fn from_face(face: &Face) -> Option<Self> {
        let p = face.landmarks_194.as_deref()?;
        if p.len() != crate::anatomy::lm194::TOTAL || !p.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let a = len(sub(p[73], p[119]));
        let b = len(sub(p[82], p[131]));
        let center = midpoint(p[98], p[104]);
        let up = sub(p[58], midpoint(p[78], p[98]));
        let upper = len(sub(p[78], p[58])) * 0.5;
        let lower = len(sub(p[89], p[107]));
        if [a, b, upper, lower, len(up), len(sub(p[83], p[73]))]
            .iter()
            .any(|&x| x < 1e-4 || !x.is_finite())
        {
            return None;
        }
        let attenuation = (a.min(b) / a.max(b)).sqrt();
        let pivot = mul(p[73..96].iter().copied().fold([0.; 2], add2), 1. / 23.);
        // 28 interior samples and a common 32-point outer lip. Keep the actual
        // commissures and both sides of the seam, including on closed mouths.
        let mut contour = [[0.; 2]; 60];
        for (start, i, j, end) in [(0, 95, 96, 101), (14, 101, 102, 95)] {
            let d = mul(sub(p[j], p[i]), 0.33);
            contour[start] = p[i];
            contour[start + 1] = add2(p[i], d);
            contour[start + 2] = add2(p[i], mul(d, 2.));
            subdivide(&p[j..j + 5], &mut contour[start + 3..start + 12]).ok()?;
            let d = mul(sub(p[j + 4], p[end]), 0.33);
            contour[start + 12] = add2(p[end], mul(d, 2.));
            contour[start + 13] = add2(p[end], d);
        }
        contour[28..30].copy_from_slice(&p[73..75]);
        subdivide(&p[75..82], &mut contour[30..43]).ok()?;
        contour[43..48].copy_from_slice(&p[82..87]);
        subdivide(&p[87..92], &mut contour[48..57]).ok()?;
        contour[57..60].copy_from_slice(&p[92..95]);

        // The shared side classifier expects raw coordinates starting at slot 1.
        let mut raw = [[0.; 2]; 143];
        raw[1..].copy_from_slice(&p[..142]);
        let [lr, rl] = side_ratios(&raw).ok()?;
        let offset = |eye: usize, from: usize, to: usize| {
            let d = len(sub(p[to], p[eye]));
            usize::from(d > 0. && len(sub(p[from], p[eye])) >= 1.5 * d)
        };
        let l = offset(18, 109, 110);
        let r = offset(36, 141, 140);
        let third = |i: usize, j: usize| add2(p[i], mul(sub(p[j], p[i]), 1. / 3.));
        let near_left = third(118 + l, 73);
        let near_right = third(132 - r, 83);
        let corner_support = [
            mul(add2(p[116 + l], add2(p[63], p[73])), 1. / 3.),
            mul(add2(p[134 - r], add2(p[70], p[83])), 1. / 3.),
        ];
        let mut controls = [
            near_left,
            midpoint(corner_support[0], midpoint(p[114 + l], p[63])),
            p[58],
            midpoint(corner_support[1], midpoint(p[136 - r], p[70])),
            near_right,
        ];
        let mut shift_boundary = [[0.; 2]; 32];
        perimeter(controls, &mut shift_boundary[..17]);
        let mut jaw = [[0.; 2]; 17];
        subdivide(
            &[
                near_right,
                third(128 - r, 86),
                p[108],
                third(122 + l, 92),
                near_left,
            ],
            &mut jaw,
        )
        .ok()?;
        shift_boundary[17..].copy_from_slice(&jaw[1..16]);
        if rl >= 2.6 {
            controls[..2].copy_from_slice(&[p[118], p[116]]);
        } else if lr >= 2.6 {
            controls[3..].copy_from_slice(&[p[134], p[132]]);
        }
        let mut boundary = [[0.; 2]; 32];
        perimeter(controls, &mut boundary[..17]);
        subdivide(&[p[131], p[128], p[125], p[122], p[119]], &mut jaw).ok()?;
        boundary[17..].copy_from_slice(&jaw[1..16]);
        boundary[17] = midpoint(near_right, jaw[1]);
        boundary[31] = midpoint(near_left, jaw[15]);

        let [pitch, yaw, _] = face.pose_euler.unwrap_or_default();
        let side = |v: f32| ((3.25 - v) / (3.25 - 3.06)).clamp(0., 1.);
        let mut factors = [
            side(rl),
            side(lr),
            f32::from(upper / lower >= 0.2),
            f32::from(upper / lower <= 4.),
        ];
        if yaw.abs() >= 15. {
            let u = len(sub(p[113], p[57]));
            let v = len(sub(p[137], p[57]));
            let ratio = u.min(v) / u.max(v).max(1e-5);
            factors[usize::from(u >= v)] *= if yaw.abs() < 30. {
                0.5 + 0.5 * ratio
            } else if yaw.abs() < 45. {
                ratio
            } else {
                0.
            };
        }
        if pitch.abs() >= 15. {
            factors[if pitch > 0. { 2 } else { 3 }] *= if pitch.abs() < 25. {
                1. - 0.05 * (pitch.abs() - 15.)
            } else {
                (0.5 - 0.025 * (pitch.abs() - 25.)).max(0.)
            };
        }
        Some(Self {
            contour,
            boundary,
            shift_boundary,
            corner_support,
            center,
            pivot,
            up,
            upper,
            lower,
            attenuation,
            factors,
        })
    }

    fn source(&self, size: f32) -> Option<[Point; 124]> {
        let mut src = [[0.; 2]; 124];
        src[..60].copy_from_slice(&self.contour);
        src[92..].copy_from_slice(&self.boundary);
        let factor = self.attenuation * if size > 0. { 1. } else { 0.800001 };
        for i in 28..60 {
            let ray = sub(src[i], self.center);
            if len(ray) < 1e-4 {
                return None;
            }
            let radius = if i <= 44 { self.upper } else { self.lower };
            src[i + 32] = add2(src[i], mul(ray, radius * factor / len(ray)));
        }
        Some(src)
    }

    fn resize(&self, d: &mut [Point; 124], size: f32) {
        if size == 0. {
            return;
        }
        let [l, r, u, b] = self.factors;
        let amount = signed_gain(size, 1., 0.600000978) * self.attenuation;
        for (i, v) in d[..92].iter_mut().enumerate() {
            let w = if i < 28 {
                match i {
                    7 => u,
                    21 => b,
                    8..=20 => r,
                    _ => l,
                }
            } else {
                match (i - 28) % 32 {
                    0 => l,
                    1..=7 => u.min(l),
                    8 => u,
                    9..=15 => u.min(r),
                    16 => r,
                    17..=23 => b.min(r),
                    24 => b,
                    _ => b.min(l),
                }
            };
            let scale = if i < 60 { 0.09 } else { 0.07 };
            *v = add2(*v, mul(sub(*v, self.center), amount * w * scale));
        }
    }

    fn thickness(&self, d: &mut [Point; 124], upper: bool, value: f32) {
        if value == 0. {
            return;
        }
        let (start, axis, threshold, increase, decrease, gain) = if upper {
            (29, self.up, 0.1, 0.12, 0.28, self.factors[2])
        } else {
            (45, mul(self.up, -1.), 0.15, 0.18, 0.26, self.factors[3])
        };
        let amount = value * self.attenuation * gain;
        let unit = mul(axis, 1. / len(axis));
        for i in start..start + 15 {
            let partner = if upper { i - 29 } else { (i - 31) % 28 };
            let h = len(sub(d[i], d[partner]));
            if amount > 0. {
                let gap = if upper { h.min(self.upper) } else { h };
                let delta = mul(unit, amount * increase * gap);
                d[i] = add2(d[i], delta);
                d[i + 32] = add2(d[i + 32], delta);
            } else if amount < 0. {
                if h > threshold * len(axis) {
                    d[i] = add2(d[i], mul(unit, amount * decrease * h));
                }
                d[i + 32] = add2(d[i + 32], mul(sub(d[i + 32], d[i]), amount * 0.2));
            }
        }
    }

    fn width(&self, d: &mut [Point; 124], width: f32) {
        if width == 0. {
            return;
        }
        // Pair deltas are evaluated left then right against the updated contour.
        for side in 0..2 {
            let gain = width * 0.400000989 * self.attenuation * self.factors[side];
            for (row, (center, half)) in [(7, 7), (21, 6), (36, 8), (52, 7), (68, 8), (84, 7)]
                .into_iter()
                .enumerate()
            {
                let w = if row < 4 { 0.5 } else { 0.4 };
                for step in 1..=half {
                    let i = if row % 2 == side {
                        center - step
                    } else {
                        center + step
                    };
                    let axis = sub(d[i], midpoint(d[i], d[2 * center - i]));
                    d[i] = add2(d[i], mul(axis, gain * w));
                }
            }
        }
    }

    fn position(&self, d: &mut [Point; 124], tilt: f32, height: f32) {
        // Angular travel is strongest on the seam and lower lip. The upper
        // supports taper towards the nose while the fixed perimeter stays put.
        const UPPER: [f32; 9] = [0.7, 0.85, 0.9, 0.92, 0.92, 0.95, 0.95, 0.95, 0.98];
        const ABOVE: [f32; 9] = [0.6, 0.9, 0.8, 0.8, 0.55, 0.45, 0.35, 0.45, 0.17];
        const BELOW: [f32; 9] = [0.6, 0.6, 0.75, 0.85, 0.65, 0.7, 0.75, 0.8, 0.9];
        let delta = mul(self.up, 0.150000095 * height * self.attenuation);
        for (i, v) in d[..92].iter_mut().enumerate() {
            if tilt != 0. {
                let w = match i {
                    0 | 14 => 0.9,
                    1..=27 => 1.,
                    28..=44 => UPPER[8 - i.abs_diff(36)],
                    45 | 59 => 0.85,
                    46..=58 => 1.,
                    60..=76 => ABOVE[8 - i.abs_diff(68)],
                    _ => BELOW[8 - i.abs_diff(84)],
                };
                let (s, c) = (0.192499995 * tilt * self.attenuation * w).sin_cos();
                let [x, y] = sub(*v, self.pivot);
                *v = add2(self.pivot, [x * c - y * s, x * s + y * c]);
            }
            *v = add2(*v, mul(delta, if i < 28 { 0.8 } else { 0.5 }));
        }
    }

    fn negative_m(&self, amount: f32) -> Option<MouthLayer> {
        let s = &self.contour;
        let thickness = sub(s[7], s[36]);
        let avg = 0.5 * (len(thickness) + len(sub(s[52], s[21])));
        let gap = avg.min(len(sub(s[28], s[44])) / 4.50001);
        let open = len(sub(s[7], s[21])) > 0.05 * gap;
        let n = if open { 28 } else { 15 };
        let mut src = Vec::with_capacity(n + 64);
        src.extend_from_slice(&s[..n]);
        src.extend_from_slice(&s[28..]);
        src.extend_from_slice(&self.boundary);
        let mut dst = src.clone();
        let weight = 1.5 * amount;
        for (i, v) in dst[..n + 32].iter_mut().enumerate() {
            let j = if i < n { i } else { i + 28 - n };
            let w = match j {
                2 | 12 => 0.1,
                3 | 11 => 0.12,
                5 | 6 | 8 | 9 => -0.2,
                7 => -0.22,
                29 | 36 | 43 => -0.25,
                30 | 31 | 41 | 42 => -0.32,
                33 | 39 => 0.2,
                34 | 38 => 0.22,
                35 | 37 => -0.3,
                _ => 0.,
            };
            *v = add2(*v, mul(thickness, w * weight / 6.));
        }
        for (corner, anchor) in [
            (n, self.corner_support[0]),
            (n + 16, self.corner_support[1]),
        ] {
            dst[corner] = add2(
                src[corner],
                mul(sub(anchor, src[corner]), weight * 0.1 / 9.),
            );
        }
        MouthLayer::new(&src, dst, Lock::Interior, None)
    }

    fn shift(&self, p: &[Point], amount: f32) -> Option<MouthLayer> {
        // Horizontal travel as a fraction of the vertical subnasal-to-lip axis.
        const SHIFT_AXIS_FRACTION: f32 = 0.150000095;
        const PROFILE_TRAVEL: f32 = 0.45;
        const LIP_GAIN: f32 = 1.2;
        const FRONTAL_SUPPORT_GAIN: f32 = 0.6;
        const PROFILE_SUPPORT_GAIN: f32 = 0.5;

        let radii = shift_profile_radii(p);
        let mut src = self.source(1.)?;
        let nose_gap_y = p[lm194::NOSE_SUBNASALE][1] - p[lm194::MOUTH_UPPER_CENTER][1];
        if let Some(radii) = radii {
            // Each ring stores its start index, radial gain and vertical offset
            // in units of half the signed nose-to-upper-lip gap.
            const PROFILE_RINGS: [(usize, f32, f32); 2] = [(60, 0.6, 0.3), (92, 1.3, 0.8)];
            for (i, weight) in radii.into_iter().enumerate() {
                let edge = src[28 + i];
                let ray = sub(edge, self.center);
                for (start, gain, offset) in PROFILE_RINGS {
                    src[start + i] = add2(edge, mul(ray, self.upper * gain * weight / len(ray)));
                    if i <= 16 {
                        src[start + i][1] += offset * nose_gap_y * 0.5 * i.abs_diff(8) as f32 / 8.;
                    }
                }
            }
        } else {
            // Type 1017 follows the inner chin row, not the jaw perimeter of 1003.
            src[92..].copy_from_slice(&self.shift_boundary);
            for i in 0..=16usize {
                src[60 + i][1] += 0.3 * nose_gap_y * i.abs_diff(8) as f32 / 8.;
            }
        }
        let across = sub(p[lm194::MOUTH_RIGHT_CORNER], p[lm194::MOUTH_LEFT_CORNER]);
        let (travel, support) = if radii.is_some() {
            (PROFILE_TRAVEL, PROFILE_SUPPORT_GAIN)
        } else {
            (1., FRONTAL_SUPPORT_GAIN)
        };
        let strength = amount * travel;
        let delta = mul(across, SHIFT_AXIS_FRACTION * strength * len(self.up) / len(across));
        let mut dst = src.to_vec();
        for (i, v) in dst[..92].iter_mut().enumerate() {
            *v = add2(*v, mul(delta, if i < 60 { LIP_GAIN } else { support }));
        }
        MouthLayer::new(&src, dst, Lock::None, None)
    }
}

/// Type 1017 chooses its radial support by the nearest jaw gap. The first
/// 17 samples span the upper arc and the last 15 trace the lower arc back.
/// Type 3 has only two doubled lower radii, so reversing type 2 is incorrect.
fn shift_profile_radii(p: &[Point]) -> Option<[f32; 32]> {
    const MAX_PROFILE_GAP_RATIO: f64 = 0.1;
    const LEFT_NEAR: [f32; 32] = [
        1., 1., 1., 1., 1., 1., 1., 1., 1., 1.2, 1.4, 1.6, 2., 2., 2., 2., 2.4,
        2., 2., 2., 1.8, 1.6, 1.4, 1.2, 1., 1., 1., 1., 1., 1., 1., 1.,
    ];
    const RIGHT_NEAR: [f32; 32] = [
        2.4, 2., 2., 2., 2., 1.6, 1.4, 1.2, 1., 1., 1., 1., 1., 1., 1., 1., 1.,
        1., 1., 1., 1., 1., 1., 1., 1., 1., 1.2, 1.4, 1.6, 1.8, 2., 2.,
    ];
    let distance = |v: Point| dot(v, v).sqrt();
    let jaw_gap = |corner: usize, arc: std::ops::Range<usize>| {
        p[arc]
            .iter()
            .map(|&point| distance(sub(point, p[corner])))
            .fold(f32::INFINITY, f32::min)
    };
    let left = jaw_gap(lm194::MOUTH_LEFT_CORNER, 114..124);
    let right = jaw_gap(lm194::MOUTH_RIGHT_CORNER, 126..136);
    let height = distance(sub(p[lm194::NOSE_BRIDGE_TOP], p[lm194::CHIN_TIP]));
    // The ratios are rounded to f32 before the f64 threshold comparison.
    let (dl, dr) = (left / height, right / height);
    (f64::from(dl.min(dr)) < MAX_PROFILE_GAP_RATIO)
        .then_some(if dl <= dr { LEFT_NEAR } else { RIGHT_NEAR })
}

#[derive(Clone, Copy, PartialEq)]
enum Lock {
    None,
    Teeth,
    Interior,
}

struct MouthLayer {
    grid: TriangleGridIndex,
    lock: Lock,
    // On a combination, move the protected dental arch with the whole mouth
    // but keep local size, width and lip edits off the enamel.
    placement: Option<TriangleGridIndex>,
}

impl MouthLayer {
    fn new(
        src: &[Point],
        dst: Vec<Point>,
        lock: Lock,
        placement: Option<Vec<Point>>,
    ) -> Option<Self> {
        let mesh = subdiv2d::triangulate_source_px(src, [1, 1]).ok()?;
        let tris = mesh
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect::<Vec<_>>();
        let build = |mut to: Vec<Point>| {
            stabilize_triangles(src, &mut to, &tris);
            TriangleGridIndex::build(src, &to, &tris, true)
        };
        Some(Self {
            grid: build(dst),
            lock,
            placement: placement.map(build),
        })
    }
}

// Read the owner's original oral partition, without dilating it into the
// vermilion. A full-frame feather can exceed the height of the upper lip.
struct OralCoverage {
    scale: Point,
    origin: Point,
    width: usize,
    coverage: Vec<[u8; 2]>,
}

impl OralCoverage {
    fn new(analysis: &PhotoAnalysis, index: usize, bounds: [f32; 4]) -> Option<Self> {
        let bank = analysis.bank()?;
        let slot = analysis
            .slot_faces()
            .iter()
            .position(|&i| i == index as i32)?;
        if slot >= bank.slots() {
            return None;
        }
        let width = analysis.proxy_width as usize;
        let height = analysis.proxy_height as usize;
        let scale = [
            width as f32 / analysis.source_width as f32,
            height as f32 / analysis.source_height as f32,
        ];
        let x0 = ((bounds[0] * scale[0]) as usize).saturating_sub(1);
        let y0 = ((bounds[1] * scale[1]) as usize).saturating_sub(1);
        let x1 = ((bounds[2] * scale[0]) as usize + 2).min(width);
        let y1 = ((bounds[3] * scale[1]) as usize + 2).min(height);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let mut coverage = Vec::with_capacity((x1 - x0) * (y1 - y0));
        for y in y0..y1 {
            for x in x0..x1 {
                let labels = bank.slot(y * width + x, slot);
                let teeth = labels[LocalToneSemantic::Teeth as usize];
                coverage.push([
                    teeth,
                    teeth.saturating_add(labels[LocalToneSemantic::OralCavity as usize]),
                ]);
            }
        }
        Some(Self {
            scale,
            origin: [x0 as f32, y0 as f32],
            width: x1 - x0,
            coverage,
        })
    }

    fn sample(&self, p: Point, lock: Lock) -> f32 {
        let channel = usize::from(lock == Lock::Interior);
        let height = self.coverage.len() / self.width;
        let [x, y] = [0, 1].map(|i| (p[i] + 0.5) * self.scale[i] - 0.5 - self.origin[i]);
        let x = x.clamp(0., (self.width - 1) as f32);
        let y = y.clamp(0., (height - 1) as f32);
        let row = |j: usize| {
            let r = j * self.width;
            let a = self.coverage[r + x as usize][channel] as f32;
            let b = self.coverage[r + (x as usize + 1).min(self.width - 1)][channel] as f32;
            a + (b - a) * x.fract()
        };
        let top = row(y as usize);
        (top + (row((y as usize + 1).min(height - 1)) - top) * y.fract()) / 255.
    }
}

/// Mesh passes in backward sampling order. Positive M-lip remains a separate
/// atlas operation. Faces with only 106 landmarks use the analytic fallback.
pub(in crate::warp) struct MouthField {
    layers: Vec<MouthLayer>,
    bounds: [f32; 4],
    size: Point,
    subnasale: Point,
    down: Point,
    clearance: f32,
    oral: Option<OralCoverage>,
}

impl MouthField {
    pub(in crate::warp) fn take(
        face: &Face,
        p: &mut LiquifyParams,
        analysis: &PhotoAnalysis,
        index: usize,
    ) -> Option<Self> {
        let position = p.mouth_pos != 0. || p.mouth_tilt != 0.;
        let shape = p.mouth_size != 0. || p.mouth_width != 0. || p.lower_lip != 0.;
        if !shape && !position && p.upper_lip == 0. && p.mouth_shift == 0. && p.mouth_m >= 0. {
            return None;
        }
        let lips = Lips::from_face(face)?;
        let points = face.landmarks_194.as_deref()?;
        let mut layers = Vec::with_capacity(4);

        if p.mouth_m < 0. {
            layers.push(lips.negative_m(-degree(p.mouth_m))?);
        }
        if p.mouth_shift != 0. {
            layers.push(lips.shift(points, degree(p.mouth_shift))?);
        }
        if lips.factors.iter().any(|&f| f >= 0.05) {
            if position || shape {
                let src = lips.source(p.mouth_size)?;
                let mut dst = src;
                lips.resize(&mut dst, degree(p.mouth_size));
                lips.thickness(&mut dst, false, degree(p.lower_lip));
                lips.width(&mut dst, degree(p.mouth_width));
                let place = |v: &mut [Point; 124]| {
                    lips.position(v, degree(p.mouth_tilt), degree(p.mouth_pos))
                };
                place(&mut dst);
                let placement = (position && shape).then(|| {
                    let mut rigid = src;
                    place(&mut rigid);
                    rigid.to_vec()
                });
                // Resizing moves the commissures through the dark oral cavity.
                // Pinning the cavity itself would block inward travel.
                let lock = if p.mouth_size != 0. || p.mouth_width != 0. {
                    Lock::Teeth
                } else if shape {
                    Lock::Interior
                } else {
                    Lock::None
                };
                layers.push(MouthLayer::new(&src, dst.to_vec(), lock, placement)?);
            }
            if p.upper_lip != 0. {
                let src = lips.source(0.)?;
                let mut dst = src;
                lips.thickness(&mut dst, true, degree(p.upper_lip));
                layers.push(MouthLayer::new(&src, dst.to_vec(), Lock::Interior, None)?);
            }
        }
        p.mouth_m = p.mouth_m.max(0.);
        p.mouth_size = 0.;
        p.mouth_width = 0.;
        p.mouth_pos = 0.;
        p.mouth_shift = 0.;
        p.mouth_tilt = 0.;
        p.upper_lip = 0.;
        p.lower_lip = 0.;
        let mut bounds = layers.first()?.grid.bounds();
        for l in &layers[1..] {
            let b = l.grid.bounds();
            for k in 0..2 {
                bounds[k] = bounds[k].min(b[k]);
                bounds[k + 2] = bounds[k + 2].max(b[k + 2]);
            }
        }
        let across = sub(points[83], points[73]);
        let down = mul([-across[1], across[0]], 1. / len(across));
        let oral = if layers.iter().any(|l| l.lock != Lock::None) {
            OralCoverage::new(analysis, index, bounds)
        } else {
            None
        };
        Some(Self {
            layers,
            bounds,
            size: [analysis.source_width as f32, analysis.source_height as f32],
            oral,
            subnasale: points[58],
            down,
            clearance: lips.upper.max(1.),
        })
    }

    pub(in crate::warp) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    pub(in crate::warp) fn eval(
        &self,
        x: f32,
        y: f32,
        guard: Option<&SemanticWarpGuard>,
        sx: f32,
        sy: f32,
    ) -> Point {
        let mut q = [x, y];
        let [l, t, r, b] = self.bounds;
        if x < l || x > r || y < t || y > b {
            return q;
        }
        let coverage = |point: Point, mode: Lock| {
            // The mouth perimeter meets the nose base. Feather towards that
            // boundary in the local mouth frame, on both sides of sampling.
            let a = (dot(sub(point, self.subnasale), self.down) / self.clearance).clamp(0., 1.);
            let keep = a * a * (3. - 2. * a);
            if let Some(g) = guard {
                let fx = (point[0] + 0.5) * sx - 0.5;
                let fy = (point[1] + 0.5) * sy - 0.5;
                let allow = g.small_face_at(fx, fy)
                    * (1. - g.solid_occ_at(fx, fy))
                    * (1. - g.pure_bg_at(fx, fy));
                let lock = if mode == Lock::None {
                    0.
                } else {
                    self.oral
                        .as_ref()
                        .map_or_else(|| g.teeth_lock_at(fx, fy), |roi| roi.sample(point, mode))
                };
                (keep * allow, 1. - lock)
            } else {
                (keep, 1.)
            }
        };
        for layer in &self.layers {
            let Some(src) = layer.grid.source_of(q[0], q[1]) else {
                continue;
            };
            let (dst_keep, dental) = coverage(q, layer.lock);
            let (src_keep, other) = coverage(src, layer.lock);
            let mut delta = sub(src, q);
            if dental * other < 1. {
                let rigid = layer
                    .placement
                    .as_ref()
                    .and_then(|m| m.source_of(q[0], q[1]))
                    .unwrap_or(q);
                delta = add2(sub(rigid, q), mul(sub(src, rigid), dental * other));
            }
            let edge = clamp_edge_factor(src[0], src[1], self.size[0], self.size[1]);
            q = add2(q, mul(delta, dst_keep * src_keep * edge));
        }
        q
    }
}

/// Section 7: Mouth size & width (`mouth_size`, `mouth_width`) with semantic teeth & head lock.
pub(super) fn collect_mouth_basic_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;
    let protect_m = Protect::EYES | Protect::NOSE | Protect::SEM_TEETH | Protect::SEM_HEAD;

    let m_size_t = (p.mouth_size / 100.0).clamp(-1.0, 1.0);
    if m_size_t.abs() > 1e-4 {
        ops.push(op_scale(
            frame.mouth_center,
            1.85 * hw_m,
            (2.60 * hh_m).max(0.95 * hw_m),
            signed_gain(m_size_t, 1.0, 0.600000978) * 0.09 * frame.yaw_mid,
            protect_m,
        ));
    }

    let m_width_t = (p.mouth_width / 100.0).clamp(-1.0, 1.0);
    if m_width_t.abs() > 1e-4 {
        let ex = frame.ex;
        // The corner push uses the lip pair weight; support rings require 1003.
        let d = m_width_t * 0.400000989;
        let shift_l = d * 0.5 * hw_m * frame.yaw_l;
        let shift_r = d * 0.5 * hw_m * frame.yaw_r;
        let rx_m = 0.85 * hw_m;
        let ry_m = (1.60 * hh_m).max(0.62 * hw_m);
        ops.push(op_push(
            add2(lm[LM_MOUTH_CORNER_L], mul(ex, -0.14 * hw_m)),
            rx_m,
            ry_m,
            mul(ex, -shift_l),
            protect_m,
        ));
        ops.push(op_push(
            add2(lm[LM_MOUTH_CORNER_R], mul(ex, 0.14 * hw_m)),
            rx_m,
            ry_m,
            mul(ex, shift_r),
            protect_m,
        ));
    }
}

/// Section 12: Extended Mouth (`mouth_pos`, `upper_lip`, `lower_lip`).
pub(super) fn collect_mouth_extended_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ey = frame.ey;
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;

    let mp_t = (p.mouth_pos / 100.0).clamp(-1.0, 1.0);
    if mp_t.abs() > 1e-4 {
        // The nose-to-upper-lip clearance approximates |a₀|; a₀ points up.
        let base_dy = -mp_t * 0.150000095 * m.nose_lip_gap * frame.yaw_mid;
        for (pt, w) in [
            (lm[LM_MOUTH_CORNER_L], 0.5 * frame.yaw_l),
            (frame.mouth_center, 0.8),
            (lm[LM_MOUTH_CORNER_R], 0.5 * frame.yaw_r),
        ] {
            ops.push(op_push(
                pt,
                1.10 * hw_m,
                m.mouth_apron_ry,
                mul(ey, base_dy * w),
                Protect::EYES | Protect::NOSE | Protect::SEM_HEAD,
            ));
        }
    }

    let ul_t = (p.upper_lip / 100.0).clamp(-1.0, 1.0);
    if ul_t.abs() > 1e-4 {
        ops.push(op_push(
            m.upper_lip_center,
            1.05 * hw_m,
            (1.55 * hh_m).max(0.45 * hw_m),
            mul(ey, -signed_gain(ul_t, 0.28, 0.12) * hh_m * frame.yaw_mid),
            Protect::EYES | Protect::NOSE | Protect::SEM_TEETH,
        ));
    }

    let ll_t = (p.lower_lip / 100.0).clamp(-1.0, 1.0);
    if ll_t.abs() > 1e-4 {
        ops.push(op_push(
            lm[LM_MOUTH_LOWER_CENTER],
            1.05 * hw_m,
            (2.10 * hh_m).max(0.55 * hw_m),
            mul(ey, signed_gain(ll_t, 0.26, 0.18) * hh_m * frame.yaw_mid),
            Protect::EYES | Protect::NOSE | Protect::SEM_TEETH | Protect::SEM_HEAD,
        ));
    }
}

/// F40 uses upper-lip thickness, independent of the positive UV field.
pub(super) fn collect_negative_m_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let weight = (-p.mouth_m / 100.0).clamp(0.0, 1.0) * 1.5;
    if weight == 0.0 {
        return;
    }
    let protect = Protect::EYES | Protect::NOSE | Protect::SEM_TEETH | Protect::SEM_HEAD;
    if let Some(pts) = m.face.landmarks_194.as_deref().filter(|pts| {
        pts.len() == crate::anatomy::lm194::TOTAL && pts.iter().flatten().all(|x| x.is_finite())
    }) {
        // Prepared Q74..107 correspond to raw points 73..106.
        let thickness = sub(pts[98], pts[78]);
        let h = len(thickness);
        let width = len(sub(pts[83], pts[73]));
        let gap = (0.5 * (h + len(sub(pts[89], pts[104])))).min(width / 4.50001);
        if gap > 0.0 {
            let open = len(sub(pts[98], pts[104])) > 0.05 * gap;
            let delta = mul(thickness, weight / 6.0);
            // Use F40 weights at the native lip anchors. Closed lips share the seam.
            for (i, gain) in [(74, -0.25), (75, -0.32), (77, 0.22), (78, -0.25),
                (79, 0.22), (81, -0.32), (82, -0.25)]
            {
                let rx = len(sub(pts[i + 1], pts[i - 1])) * 0.5;
                ops.push(op_push(pts[i], rx, h, mul(delta, gain), protect));
            }
            for (i, gain) in [(96, 0.12), (97, -0.2), (98, -0.22), (99, -0.2), (100, 0.12)] {
                let center = if open { pts[i] } else { mul(add2(pts[i], pts[202 - i]), 0.5) };
                let ry = if open { h.min(len(sub(pts[i], pts[202 - i]))) } else { h };
                let rx = len(sub(pts[i + 1], pts[i - 1])) * 0.5;
                ops.push(op_push(center, rx, ry, mul(delta, gain), protect));
            }
            for (corner, jaw, wing) in [(73, 116, 63), (83, 134, 70)] {
                // Q188/208 are the second thirds from the jaw to the nasolabial arc.
                let support = mul(add2(pts[jaw], add2(pts[corner], pts[wing])), 1.0 / 3.0);
                let shift = mul(sub(support, pts[corner]), weight * 0.1 / 9.0);
                ops.push(op_push(pts[corner], len(sub(pts[corner], pts[corner + 1])), h, shift, protect));
            }
            return;
        }
    }
    let frame = m.frame;
    let hw = frame.mouth_half_w;
    let hh = frame.mouth_half_h;
    let delta = mul(frame.ey, weight * hh / 6.0);
    for (offset, gain) in [(0.0, -frame.yaw_mid), (-0.36, frame.yaw_l), (0.36, frame.yaw_r)] {
        ops.push(op_push(
            add2(m.upper_lip_center, mul(frame.ex, offset * hw)),
            0.36 * hw,
            hh,
            mul(delta, gain),
            Protect::EYES | Protect::NOSE | Protect::SEM_TEETH | Protect::SEM_HEAD,
        ));
    }
}

/// Section 15c: Horizontal `mouth_shift` and rotational `mouth_tilt`.
pub(super) fn collect_mouth_shift_tilt_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;
    let protect_m = Protect::EYES | Protect::NOSE | Protect::SEM_HEAD;

    let msh_t = (p.mouth_shift / 100.0).clamp(-1.0, 1.0);
    if msh_t.abs() > 1e-4 {
        let base_dx = msh_t * 0.150000095 * m.nose_lip_gap * frame.yaw_mid;
        for (pt, w) in [
            (lm[LM_MOUTH_CORNER_L], 1.2 * frame.yaw_l),
            (frame.mouth_center, 1.2),
            (lm[LM_MOUTH_CORNER_R], 1.2 * frame.yaw_r),
        ] {
            ops.push(op_push(
                pt,
                1.10 * hw_m,
                m.mouth_apron_ry,
                mul(frame.ex, base_dx * w),
                protect_m,
            ));
        }
    }

    let mti_t = (p.mouth_tilt / 100.0).clamp(-1.0, 1.0);
    if mti_t.abs() > 1e-4 {
        ops.push(feature_rotate(
            frame.mouth_center,
            1.80 * hw_m,
            (2.40 * hh_m).max(0.95 * hw_m),
            -mti_t * 0.192499995 * frame.yaw_mid,
            protect_m,
        ));
    }
}
