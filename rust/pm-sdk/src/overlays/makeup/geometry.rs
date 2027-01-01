//! Source-space coverage for PM pigments. Input UV always belongs to the original
//! image, so a region render uses the same geometry and filtering as a full frame.
use super::{smoothstep, FrameViewport};
use crate::masks::hlf::fill_polygon_u8;
use pm_ai::anatomy::lm194;
use pm_ai::body_parser::feather_mask;
use pm_render_contract::eye_material::{EyeMesh49, LipMesh108};

type Point = [f32; 2];

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn det(a: Point, b: Point) -> f32 {
    a[0] * b[1] - b[0] * a[1]
}

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

/// Even-odd containment with a signed distance to the nearest contour segment.
fn distance_to_ring(p: Point, ring: &[Point]) -> f32 {
    let mut inside = false;
    let mut d2 = f32::MAX;
    let mut a = ring[ring.len() - 1];
    for &b in ring {
        let edge = sub(b, a);
        let delta = sub(p, a);
        if (a[1] > p[1]) != (b[1] > p[1]) && delta[0] < edge[0] * delta[1] / edge[1] {
            inside = !inside;
        }
        let t = (dot(delta, edge) / dot(edge, edge).max(1e-12)).clamp(0., 1.);
        let v = sub(delta, edge.map(|d| t * d));
        d2 = d2.min(dot(v, v));
        a = b;
    }
    if inside {
        d2.sqrt()
    } else {
        -d2.sqrt()
    }
}

pub(super) fn lip_edge_scale(mesh: &LipMesh108) -> f32 {
    // Limit the combined guard and transition (~2.91 proxy pixels) to a
    // quarter of the thinner lip. A fixed inset can erase small mouths.
    let thickness = |i: usize| {
        let [x, y] = sub(mesh.outer[i], mesh.inner[i]);
        x.hypot(y)
    };
    (thickness(9).min(thickness(27)) / 12.).clamp(f32::EPSILON, 1.)
}

pub(super) fn lip_coverage(mesh: &LipMesh108, edge_scale: f32, p: Point) -> f32 {
    // The oral opening is a cut-out, including when the texture classifier
    // confuses the tooth/lip transition with lip pigment. Feather outwards.
    let inner = if mesh.open {
        // A bilinear tap can reach across a proxy-pixel diagonal. Do not
        // recolour that footprint even on a mixed lip/tooth sample.
        let safe = -distance_to_ring(p, &mesh.inner) / edge_scale - std::f32::consts::SQRT_2;
        smoothstep(0., 1.5, safe)
    } else {
        1.
    };
    if inner <= 0. {
        return 0.;
    }
    let outer = distance_to_ring(p, &mesh.outer);
    if outer >= 0. {
        return inner;
    }
    let support = distance_to_ring(p, &mesh.support);
    if support <= 0. {
        return 0.;
    }
    inner * smoothstep(0., support - outer, support)
}

pub(super) fn lens_bounds(eye: &EyeMesh49, viewport: &FrameViewport) -> [f32; 4] {
    let [mut l, mut t] = eye.vertices[0];
    let [mut r, mut b] = eye.vertices[0];
    for &[x, y] in &eye.vertices[1..25] {
        l = l.min(x);
        t = t.min(y);
        r = r.max(x);
        b = b.max(y);
    }
    let (w, h) = (viewport.pw as f32, viewport.ph as f32);
    [l / w, t / h, r / w, b / h]
}

/// Invert the same fan and lid used by S6. PM's pigment is already transparent
/// at the inner mesh boundary, so the 48 outer triangles cannot contribute.
pub(super) fn lens_coverage(eye: &EyeMesh49, p: Point) -> f32 {
    let a = eye.vertices[0];
    let q = sub(p, a);
    for tri in eye.indices[..72].chunks_exact(3) {
        let (i, j) = (usize::from(tri[1]), usize::from(tri[2]));
        let b = sub(eye.vertices[i], a);
        let c = sub(eye.vertices[j], a);
        let area = det(b, c);
        if area.abs() < 1e-9 {
            continue;
        }
        let (u, v) = (det(q, c) / area, det(b, q) / area);
        if u < 0. || v < 0. || u + v > 1. {
            continue;
        }
        let uv = [0, 1].map(|d| u * (eye.uv[i][d] - 0.5) + v * (eye.uv[j][d] - 0.5));
        let radius = uv[0].hypot(uv[1]) * (300. / 110.);
        let lid = smoothstep(0., 1.5, distance_to_ring(p, &eye.lid) * 110. / eye.radius);
        return lens_ring(radius) * lid;
    }
    0.
}

pub(super) fn lens_ring(radius: f32) -> f32 {
    smoothstep(0.26, 0.44, radius) * (1.0 - smoothstep(0.80, 0.98, radius))
}

/// FaceSkin includes the ears. Clip the PM cheek pigment to its own facial
/// contour and remove eye and mouth openings, independent of semantic confidence.
pub(super) struct CheekMask {
    origin: [usize; 2],
    width: usize,
    pixels: Vec<u8>,
}

impl CheekMask {
    pub(super) fn new(landmarks: &[Point], viewport: &FrameViewport) -> Option<Self> {
        if landmarks.len() != lm194::TOTAL || !landmarks.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let project = |&[x, y]: &Point| {
            [
                (x + 0.5) * viewport.pw as f32 / viewport.src_wf,
                (y + 0.5) * viewport.ph as f32 / viewport.src_hf,
            ]
        };
        let contour = lm194::JAW.start..lm194::FOREHEAD_ARCH.end;
        let mut lo = [viewport.pw as f32, viewport.ph as f32];
        let mut hi = [0_f32; 2];
        for p in landmarks[contour.clone()].iter().map(project) {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let origin = lo.map(|v| (v.floor() - 1.) as usize);
        let w = ((hi[0].ceil() + 1.) as usize)
            .min(viewport.pw)
            .saturating_sub(origin[0]);
        let h = ((hi[1].ceil() + 1.) as usize)
            .min(viewport.ph)
            .saturating_sub(origin[1]);
        if w < 2 || h < 2 {
            return None;
        }
        let mut mask = vec![0; w * h];
        for (ring, fill) in [
            (contour, 255),
            (lm194::LEFT_EYE, 0),
            (lm194::RIGHT_EYE, 0),
            (lm194::MOUTH_OUTER, 0),
        ] {
            let xy: Vec<_> = landmarks[ring]
                .iter()
                .map(project)
                .map(|p| sub(p, origin.map(|v| v as f32)))
                .collect();
            fill_polygon_u8(&mut mask, w, h, &xy, fill);
        }
        // Taper inwards over one measured iris radius, including at the jaw.
        let diameter = |i: usize| {
            let [x, y] = sub(project(&landmarks[i]), project(&landmarks[i + 4]));
            x.hypot(y)
        };
        let feather = (0.25 * (diameter(27) + diameter(45))).round() as usize;
        let pixels = feather_mask(&mask, w, h, 0, feather.min(w.min(h)));
        Some(Self {
            origin,
            width: w,
            pixels,
        })
    }

    pub(super) fn at(&self, x: usize, y: usize) -> f32 {
        let x = x.wrapping_sub(self.origin[0]);
        let y = y.wrapping_sub(self.origin[1]);
        if x >= self.width || y >= self.pixels.len() / self.width {
            return 0.;
        }
        f32::from(self.pixels[y * self.width + x]) / 255.
    }
}
