//! Source-owned S6 geometry. Only the native 142 + 52 output has measured iris rings.

use pm_ai::{analyzer::PhotoAnalysis, anatomy::lm194};
use pm_render_contract::eye_material::{EyeMesh49, EyelightBank, LipGeometry};

type Point = [f32; 2];

pub(crate) fn build_eyelight_bank(analysis: &PhotoAnalysis) -> Option<EyelightBank> {
    let extent = [analysis.proxy_width, analysis.proxy_height];
    let source = [analysis.source_width, analysis.source_height];
    if extent.into_iter().chain(source).any(|n| n < 2) {
        eprintln!("[pm-sdk] eyelight: invalid analysis dimensions");
        return None;
    }
    // S1 writes (source pixel index + 0.5) / source extent. S6 multiplies
    // that UV by the proxy extent, so its positions measure from pixel edges.
    let sx = extent[0] as f32 / source[0] as f32;
    let sy = extent[1] as f32 / source[1] as f32;
    let mut slots = analysis.slot_faces();
    if analysis.local_tone_bank.is_none() && slots.iter().all(|&i| i < 0) {
        // Match PhotoAnalysis::assign_face_slots for face-only analyses.
        for (i, slot) in slots
            .iter_mut()
            .enumerate()
            .take(analysis.context.faces.len())
        {
            *slot = i as i32;
        }
    }
    let uv = standard_uv();
    let mut eyes = Vec::new();
    let mut lips = Vec::new();
    for (slot, &id) in slots.iter().enumerate() {
        let Some(face) = analysis.context.faces.get(id as usize) else {
            continue;
        };
        let Some(native) = face
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() == lm194::TOTAL && p.iter().flatten().all(|v| v.is_finite()))
        else {
            eprintln!("[pm-sdk] eyelight face {id}: missing or invalid native 194 landmarks");
            continue;
        };
        if let Some(mesh) = super::build_lip_mesh(face, source, extent) {
            lips.push(LipGeometry {
                face: id as u32,
                slot: slot as u32,
                mesh,
            });
        }
        // A 106-point synthesis fills each entire ring with the pupil point.
        let p: [Point; lm194::TOTAL] =
            std::array::from_fn(|i| [(native[i][0] + 0.5) * sx, (native[i][1] + 0.5) * sy]);
        for side in 0..2 {
            match build_eye(&p, id as u32, slot as u32, side, &uv, extent) {
                Ok(Some(eye)) => eyes.push(eye),
                Ok(None) => (), // Confirmed blink: never publish this side.
                Err(reason) => eprintln!("[pm-sdk] eyelight face {id} side {side}: {reason}"),
            }
        }
    }
    if eyes.is_empty() && lips.is_empty() {
        return None;
    }
    EyelightBank::with_lips(extent, eyes, lips)
        .map_err(|err| eprintln!("[pm-sdk] eyelight: {err}"))
        .ok()
}

fn build_eye(
    p: &[Point; lm194::TOTAL],
    face: u32,
    slot: u32,
    side: u32,
    uv: &[Point; 49],
    extent: [u32; 2],
) -> Result<Option<EyeMesh49>, String> {
    let (k, z, ring, a, b, brow) = if side == 0 {
        (
            lm194::LEFT_EYE.start,
            p[lm194::LEFT_PUPIL],
            [27, 28, 29, 30, 31, 32, 33, 34],
            p[27],
            p[31],
            6,
        )
    } else {
        (
            lm194::RIGHT_EYE.start,
            p[lm194::RIGHT_PUPIL],
            [49, 48, 47, 46, 45, 52, 51, 50],
            p[45],
            p[49],
            16,
        )
    };
    let ring = ring.map(|i| p[i]);
    let center = std::array::from_fn(|d| (z[d] + a[d] + b[d]) / 3.0);
    let radius = (distance(a, center) + distance(b, center)) * 0.5;
    let width = distance(p[k], p[k + 4]);
    if radius <= 0.0
        || radius >= width
        || (0..8).any(|i| cross(sub(ring[i], z), sub(ring[(i + 1) % 8], z)) <= 0.0)
    {
        return Err("degenerate or synthetic native iris ring".into());
    }

    let upper = [0, 1, 2, 3, 4].map(|i| p[k + i]);
    let lower = [4, 5, 6, 7, 0].map(|i| p[k + i]);
    let q = distance(p[k + 2], p[k + 6]) / (width + 0.0001);
    if q <= 0.6 {
        let mid = std::array::from_fn(|d| (p[brow][d] + p[brow + 1][d]) * 0.5);
        if closed(&blink_arc(upper), &blink_arc(lower), side, mid) {
            return Ok(None);
        }
    }
    let mut lid = [[0.0; 2]; 24];
    lid[..12].copy_from_slice(&lid_arc(upper)?);
    lid[12..].copy_from_slice(&lid_arc(lower)?);
    let outer = ring.map(|v| std::array::from_fn(|d| center[d] + 1.55_f32 * (v[d] - center[d])));
    let mesh = EyeMesh49 {
        face,
        slot,
        side,
        vertices: iris(z, ring, outer),
        uv: *uv,
        indices: EyeMesh49::INDICES,
        lid,
        radius,
    };
    mesh.validate(extent)?;
    Ok(Some(mesh))
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn distance(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn cross(a: Point, b: Point) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

// Blink detection uses cubic Hermite tangents and three intervals per segment.
fn blink_arc(p: [Point; 5]) -> [Point; 13] {
    std::array::from_fn(|i| {
        let j = i / 3;
        if i % 3 == 0 {
            return p[j];
        }
        let t = (i % 3) as f32 / 3.0;
        std::array::from_fn(|d| {
            let x = p[j][d];
            let y = p[j + 1][d];
            let m = 0.5 * (y - p[j.saturating_sub(1)][d]);
            let n = 0.5 * (p[(j + 2).min(4)][d] - x);
            x + t * (m + t * (3.0 * (y - x) - 2.0 * m - n + t * (2.0 * (x - y) + m + n)))
        })
    })
}

// For masking, sample each whole arc at equal chord-length intervals. The
// thirteenth point starts the opposite arc, so each corner occurs only once.
fn lid_arc(p: [Point; 5]) -> Result<[Point; 12], String> {
    if p.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("degenerate eyelid arc".into());
    }
    Ok(natural_spline(p, |j, s| {
        let t = s[4] * j as f64 / 12.;
        let i = s[1..4].partition_point(|&knot| knot < t);
        (i, (t - s[i]) / (s[i + 1] - s[i]))
    }))
}

fn closed(upper: &[Point; 13], lower: &[Point; 13], side: u32, brow: Point) -> bool {
    // Both blink arcs run image-left to image-right; the contour itself is cyclic.
    let index = |i: usize| if side == 0 { i } else { 12 - i };
    let start = upper[index(0)];
    let end = upper[index(12)];
    let axis = sub(end, start);
    // LM194 may predict a narrow but non-intersecting opening on a wink. Use
    // the culling module's roll-normalized EAR at the three original knot
    // pairs. A blink must suppress only this eye, even after moving the light.
    let gap = |i: usize| cross(axis, sub(upper[i], lower[12 - i])).abs();
    let width_squared = axis[0] * axis[0] + axis[1] * axis[1];
    let ear = (gap(3) + 2. * gap(6) + gap(9)) / (4. * width_squared);
    if ear < pm_ai::culling::CullingConfig::default().ear_single_eye_threshold {
        return true;
    }
    let sign = if cross(axis, sub(brow, start)) < 0.0 {
        1.0
    } else {
        -1.0
    };
    for i in 1..12 {
        let top = upper[index(i)];
        let bottom = lower[12 - index(i)];
        if (3..=9).contains(&i) && distance(top, bottom) <= 0.1 {
            return true;
        }
        for (corner, direction, near) in [(start, sign, i < 6), (end, -sign, i >= 7)] {
            let a = sub(top, corner);
            let b = sub(bottom, corner);
            let area = cross(a, b);
            if area * direction < 1e-6 {
                return true;
            }
            let dot = a[0] * b[0] + a[1] * b[1];
            if near && area.abs().atan2(dot) < 2.0_f32.to_radians() {
                return true;
            }
        }
    }
    false
}

fn standard_uv() -> [Point; 49] {
    let ring = |r: f32| {
        std::array::from_fn(|i| {
            let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
            [150.0 - r * c, 150.0 - r * s]
        })
    };
    iris([150.0; 2], ring(110.0), ring(170.0)).map(|v| v.map(|x| x / 300.0))
}

fn iris(z: Point, inner: [Point; 8], outer: [Point; 8]) -> [Point; 49] {
    let mut vertices = [[0.0; 2]; 49];
    vertices[0] = z;
    vertices[1..25].copy_from_slice(&spline(inner));
    vertices[25..].copy_from_slice(&spline(outer));
    vertices
}

/// Chord-length natural cubic through nine knots (repeat the first point).
/// End curvatures are zero, even though the ring closes geometrically.
fn spline(ring: [Point; 8]) -> [Point; 24] {
    let knots: [Point; 9] = std::array::from_fn(|i| ring[i % 8]);
    natural_spline(knots, |j, _| (j / 3, (j % 3) as f64 / 3.))
}

// Both meshes use a natural cubic. Each caller specifies a segment and local
// fraction for every output vertex, since only the iris retains every knot.
fn natural_spline<const N: usize, const M: usize>(
    points: [Point; N],
    sample: impl Fn(usize, &[f64; N]) -> (usize, f64),
) -> [Point; M] {
    let mut s = [0.; N];
    for i in 1..N {
        s[i] = s[i - 1] + distance(points[i - 1], points[i]) as f64;
    }
    let h = |i: usize| s[i + 1] - s[i];
    let mut out = [[0.0; 2]; M];
    for axis in 0..2 {
        let x = |i: usize| points[i][axis] as f64;
        let slope = |i: usize| (x(i + 1) - x(i)) / h(i);
        let mut second = [0.0; N];
        let mut upper = [0.0; N];
        // Eliminate the tridiagonal system, then back-substitute.
        for i in 1..N - 1 {
            let diag = 2.0 * (h(i - 1) + h(i)) - h(i - 1) * upper[i - 1];
            upper[i] = h(i) / diag;
            second[i] = (6.0 * (slope(i) - slope(i - 1)) - h(i - 1) * second[i - 1]) / diag;
        }
        for i in (1..N - 1).rev() {
            second[i] -= upper[i] * second[i + 1];
        }
        for (j, point) in out.iter_mut().enumerate() {
            let (i, b) = sample(j, &s);
            let a = 1.0 - b;
            let curve = (a * a * a - a) * second[i] + (b * b * b - b) * second[i + 1];
            point[axis] = (a * x(i) + b * x(i + 1) + h(i) * h(i) * curve / 6.0) as f32;
        }
    }
    out
}
