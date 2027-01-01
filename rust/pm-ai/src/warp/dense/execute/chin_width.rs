//! The local chin-width control uses the signed canonical contour. Regularize
//! only that contribution so a combined edit cannot flatten other features.
use super::super::smoothstep;
use super::{CanonicalContourField, Face, FaceFrame, LiquifyParams, SemanticWarpGuard, SlimRoute};
use crate::anatomy::lm194;

type Point = [f32; 2];
const JAW: usize = 33;

#[derive(Clone, Copy)]
struct Sample {
    at: Point,
    delta: Point,
}

struct Contact {
    center: Point,
    offset: Point,
    confidence: f32,
}

pub(super) struct ChinWidth {
    raw: CanonicalContourField,
    scale: Point,
    width: f32,
    knots: [Sample; JAW],
    contact: [Option<Contact>; 2],
}

fn dist2(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn mix(a: Point, b: Point, t: f32) -> Point {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
}

fn grid(p: Point, scale: Point) -> Point {
    [(p[0] + 0.5) * scale[0] - 0.5, (p[1] + 0.5) * scale[1] - 0.5]
}

// Compact support prevents nearby, unrelated features contributing to the mean.
fn average(knots: &[Sample], p: Point, radius: f32) -> (Point, f32) {
    let mut nearest = f32::INFINITY;
    let mut sum = 0.;
    let mut delta = [0.; 2];
    let r2 = radius * radius;
    for k in knots {
        let d = dist2(p, k.at);
        if d >= r2 {
            continue;
        }
        nearest = nearest.min(d);
        let weight = (1. - d / r2).powi(3);
        delta[0] += weight * k.delta[0];
        delta[1] += weight * k.delta[1];
        sum += weight;
    }
    (delta.map(|v| v / sum.max(1e-6)), nearest)
}

impl ChinWidth {
    pub(super) fn take(
        face: &Face,
        frame: &FaceFrame,
        params: &mut LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        scale: Point,
    ) -> Option<Self> {
        if params.shouxiaba.abs() <= 0.01 {
            return None;
        }
        let g = guard?;
        let points = face.landmarks_194.as_deref()?;
        if points.len() != lm194::TOTAL || !points.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let jaw = &points[lm194::JAW];
        let width = dist2(grid(jaw[0], scale), grid(jaw[32], scale)).sqrt();
        if !width.is_finite() || width < 12. {
            return None;
        }
        // Leave 106-point and unmasked scenes on the compatibility path.
        let isolated = LiquifyParams {
            shouxiaba: params.shouxiaba,
            ..Default::default()
        };
        let raw = CanonicalContourField::build(
            face, frame, &isolated, SlimRoute::Contour, false, guard, scale[0], scale[1],
        )?;
        params.shouxiaba = 0.;
        let knots = std::array::from_fn(|i| {
            let p = jaw[i];
            let mut delta = [0.; 2];
            // Sample the inverse field where the contour is moving to.
            for _ in 0..4 {
                let q = [p[0] - delta[0], p[1] - delta[1]];
                let [x, y] = grid(q, scale);
                let (u, v) = raw.eval(q[0], q[1], guard, x, y, scale[0], scale[1]);
                delta = mix(delta, [u, v], 0.55);
            }
            Sample {
                at: grid(p, scale),
                delta,
            }
        });
        let contact = |side: &[Sample]| {
            let mut center = [0.; 2];
            let mut sum = 0.;
            for s in side {
                let w = g.lift_contact_at(s.at[0], s.at[1]);
                center[0] += w * s.at[0];
                center[1] += w * s.at[1];
                sum += w;
            }
            if sum <= 0.01 {
                return None;
            }
            center = center.map(|v| v / sum);
            let (offset, _) = average(side, center, width * 0.29);
            Some(Contact {
                center,
                offset,
                confidence: smoothstep(0., 1., sum),
            })
        };
        let contact = [contact(&knots[3..15]), contact(&knots[18..30])];
        let mut field = Self {
            raw,
            scale,
            width,
            knots,
            contact,
        };
        // The compact interpolation smooths outliers but also reduces a real
        // contraction. Restore the original lateral travel on the load-bearing
        // mandibular arc with one bounded gain, preserving left/right balance.
        let mut requested = 0.;
        let mut actual = 0.;
        for i in (8..15).chain(18..25) {
            let offset = knots[i].delta;
            let displayed = [jaw[i][0] - offset[0], jaw[i][1] - offset[1]];
            let filtered = field.eval(displayed, g);
            requested += offset[0].powi(2) + offset[1].powi(2);
            actual += filtered[0].powi(2) + filtered[1].powi(2);
        }
        if actual > 1e-4 && requested > actual {
            let gain = (requested / actual).sqrt().min(1.2);
            for sample in &mut field.knots {
                sample.delta = sample.delta.map(|v| v * gain);
            }
            for c in field.contact.iter_mut().flatten() {
                c.offset = c.offset.map(|v| v * gain);
            }
        }
        Some(field)
    }

    pub(super) fn bounds(&self) -> [f32; 4] {
        self.raw.bounds()
    }

    pub(super) fn eval(&self, p: Point, g: &SemanticWarpGuard) -> Point {
        let [l, t, r, b] = self.raw.bounds();
        if p[0] < l || p[0] > r || p[1] < t || p[1] > b {
            return [0.; 2];
        }
        let q = grid(p, self.scale);
        let [x, y] = q;
        let (u, v) = self
            .raw
            .eval(p[0], p[1], Some(g), x, y, self.scale[0], self.scale[1]);
        let mut delta = [u, v];
        let (mean, nearest) = average(&self.knots, q, self.width * 0.21);
        if nearest >= (0.16 * self.width).powi(2) {
            return delta;
        }
        let tip = dist2(q, self.knots[16].at).sqrt() / self.width;
        let keep = g.jaw_keep_at(x, y) * smoothstep(0.35, 0.025, g.organ_lock_at(x, y));
        let weight =
            smoothstep(0.10, 0.045, nearest.sqrt() / self.width) * smoothstep(0.035, 0.14, tip);
        delta = mix(delta, mean, weight * keep);
        // A hand resting on the cheek follows one translation. End the
        // transition before the chin tip, inner organs or empty background.
        for c in self.contact.iter().flatten() {
            let radius = dist2(q, c.center).sqrt() / self.width;
            if radius >= 0.28 {
                continue;
            }
            let w = c.confidence
                * smoothstep(0.16, 0.085, nearest.sqrt() / self.width)
                * smoothstep(0.28, 0.085, radius)
                * smoothstep(0.09, 0.22, tip)
                * smoothstep(0., 0.35, g.face_fg_at(x, y));
            delta = mix(delta, c.offset, w * keep);
        }
        delta
    }
}
