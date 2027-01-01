//! HeadNarrow (222). Geometry stays in full-image UV except for pixel-space predicates.
use super::subdiv2d::{area2, triangulate_source_px};
use super::uv_mesh::FaceUvAtlas;
use crate::anatomy::lm194::{BASE_142, TOTAL};
use anyhow::{ensure, Context, Result};
use pm_render_contract::geometry::FaceSurgeryMesh;

type Point = [f32; 2];
const INNER: usize = 101;
const RING: usize = 24;
// The reference tests 63 twice and omits 64.
const GATE: [usize; 33] = [
    38, 39, 40, 44, 45, 46, 47, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 63, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76,
];

struct Input<'a> {
    index: usize,
    pixels: &'a [Point],
    euler: Option<[f32; 3]>,
    center: Point,
    scale: f32,
}

pub(super) fn build_meshes(
    faces: &[crate::Face],
    active_face: i32,
    degree: f32,
    size: [u32; 2],
) -> Result<Vec<FaceSurgeryMesh>> {
    build_selected_meshes(faces, active_face, degree, size, None)
}

/// Keep all landmarks for overlap and nearest-neighbour attenuation. Role
/// filtering only controls which meshes write and their actual strength.
pub(super) fn build_selected_meshes(
    faces: &[crate::Face],
    active_face: i32,
    degree: f32,
    size: [u32; 2],
    scales: Option<&[(usize, f32)]>,
) -> Result<Vec<FaceSurgeryMesh>> {
    ensure!(
        size.iter().all(|&n| n >= 4),
        "empty 222 quarter canvas: {size:?}"
    );
    ensure!(
        (-1.0..=1.0).contains(&degree),
        "invalid signed 222 degree {degree}"
    );
    ensure!(
        active_face == -1 || (active_face as usize) < faces.len(),
        "invalid 222 selection {active_face}"
    );
    if degree == 0.0 {
        return Ok(Vec::new());
    }
    let [inv_w, inv_h] = size.map(|n| (n as f32).recip());
    let mut all = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        // Never route a 106-only record through resolve_194_points.
        let pixels = face.landmarks_194.as_deref().with_context(|| {
            format!("222 face {index}: missing native landmarks for overlap check")
        })?;
        ensure!(
            matches!(pixels.len(), BASE_142 | TOTAL),
            "222 face {index}: unexpected landmark count {}",
            pixels.len()
        );
        ensure!(
            pixels.iter().flatten().all(|v| v.is_finite()),
            "222 face {index}: non-finite landmark"
        );
        if let Some(angles) = face.pose_euler {
            ensure!(
                angles.iter().all(|v| v.is_finite()),
                "222 face {index}: invalid Euler pose"
            );
        }
        let [x, y, x2, y2] = face.bbox;
        let (bw, bh) = ((x2 - x) * inv_w, (y2 - y) * inv_h);
        let center = [x * inv_w + 0.5 * bw, y * inv_h + 0.5 * bh];
        ensure!(
            bw > 0.0 && bh > 0.0 && center.iter().all(|c| c.is_finite()),
            "222 face {index}: invalid bbox {:?}",
            face.bbox
        );
        all.push(Input {
            index,
            pixels,
            euler: face.pose_euler,
            center,
            scale: bw.max(bh),
        });
    }
    let mut meshes = Vec::new();
    for face in &all {
        if active_face != -1 && active_face as usize != face.index {
            continue;
        }
        let degree = match scales {
            Some(scales) => {
                let Some((_, scale)) = scales.iter().find(|(i, _)| *i == face.index) else {
                    continue;
                };
                degree * *scale
            }
            None => degree,
        };
        let factor = if active_face == -1 {
            nearest_factor(face, &all)?
        } else {
            1.0
        };
        let effective = degree * factor;
        if effective != 0.0 {
            if let Some(mesh) = build_one(face, &all, effective, size)
                .with_context(|| format!("222 face {}", face.index))?
            {
                meshes.push(mesh);
            }
        }
    }
    Ok(meshes)
}

fn distance(a: Point, b: Point) -> f32 {
    let (x, y) = (a[0] - b[0], a[1] - b[1]);
    (x * x + y * y).sqrt()
}

fn nearest_factor(face: &Input<'_>, all: &[Input<'_>]) -> Result<f32> {
    let mut nearest = f32::INFINITY;
    let mut scale = 0.0;
    for other in all {
        if other.index == face.index {
            continue;
        }
        let d = distance(face.center, other.center);
        ensure!(
            d.is_finite(),
            "222 face {}: invalid center distance",
            face.index
        );
        if d < nearest {
            nearest = d;
            scale = other.scale;
        }
    }
    ensure!(
        (face.scale + scale).is_finite(),
        "222 face {}: invalid combined scale",
        face.index
    );
    Ok((nearest / (face.scale + scale)).min(1.0))
}

// Face has no PnP template/intrinsics or cached rvec. Assume Rz(roll) Ry(yaw) Rx(pitch)
// and take the quaternion logarithm, not the first two Euler components.
fn rotation_xy(face: &Input<'_>, inverted: bool) -> Point {
    let l = face.pixels;
    let [pitch, yaw, mut roll] = face.euler.unwrap_or_else(|| {
        let left = distance(l[54], l[109]);
        let right = distance(l[54], l[141]);
        [
            0.0,
            65.0 * ((left - right) / (left + right).max(1.0)).clamp(-0.9, 0.9),
            0.0,
        ]
    });
    // Stage-1 caps roll at 90 degrees. Recompute the upright eye axis after a half turn.
    if inverted || face.euler.is_none() {
        let sign = if inverted { -1.0 } else { 1.0 };
        roll = (sign * (l[39][1] - l[21][1]))
            .atan2(sign * (l[39][0] - l[21][0]))
            .to_degrees();
    }
    let [(sx, cx), (sy, cy), (sz, cz)] =
        [pitch, yaw, roll].map(|a| (0.5 * f64::from(a).to_radians()).sin_cos());
    let x = sx * cy * cz - cx * sy * sz;
    let y = cx * sy * cz + sx * cy * sz;
    let z = cx * cy * sz - sx * sy * cz;
    let w = cx * cy * cz + sx * sy * sz;
    let n = (x * x + y * y + z * z).sqrt();
    if n == 0.0 {
        return [0.0; 2];
    }
    let scale = 2.0 * w.signum() * n.atan2(w.abs()) / n;
    [(x * scale) as f32 * 57.29578, (y * scale) as f32 * 57.29578]
}

fn contour_class(l: &[Point]) -> usize {
    let line = |[x, y]: Point, [u, v]: Point| [y - v, u - x, x * v - u * y];
    let [a, b, c] = line(l[21], l[39]);
    let [d, e, f] = line(l[54], l[55]);
    let det = a * e - b * d;
    let intersection = if det.abs() <= 1e-8 {
        [0.0; 2]
    } else {
        let inv = det.recip();
        [(b * f - c * e) * inv, (c * d - a * f) * inv]
    };
    let left = distance(intersection, l[109]);
    let right = distance(intersection, l[141]);
    if left >= 3.06 * right {
        return 2;
    }
    if right >= 3.06 * left {
        return 1;
    }
    for (class, cheek) in [(1, &l[113..=117]), (2, &l[133..=137])] {
        let mut min = f32::INFINITY;
        let mut max = 0.0_f32;
        for &p in cheek {
            let d = distance(l[57], p);
            min = min.min(d);
            max = max.max(d);
        }
        if min == 0.0 || min <= 0.4 * max {
            return class;
        }
    }
    0
}

fn inner_points(l: &[Point], pitch: f32) -> [Point; INNER] {
    let mut p = [[0.0; 2]; INNER];
    p[..27].copy_from_slice(&l[..27]);
    p[27..36].copy_from_slice(&l[36..45]);
    p[36..77].copy_from_slice(&l[54..95]);
    for k in 0..17 {
        p[77 + k] = l[109 + 2 * k];
    }
    if l.len() == TOTAL {
        for k in 0..7 {
            p[94 + k] = l[144 + 3 * k];
        }
    } else {
        let end = f32::from_bits(0x3eb33334);
        let tilt = (0.0174 * pitch).cos();
        for axis in 0..2 {
            let (left, right) = (l[109][axis], l[141][axis]);
            let step = (right - left) * f32::from_bits(0x3e2e147c);
            let mut base = 0.5 * (left + right) + f32::from_bits(0x40400001) * step;
            let rise = (l[54][axis] - l[125][axis]) * tilt;
            for (k, h) in [end, 0.70, 0.85, 0.85, 0.85, 0.70, end]
                .into_iter()
                .enumerate()
            {
                p[94 + k][axis] = base + h * rise;
                base -= step;
            }
        }
    }
    p
}

fn on_segment(a: Point, b: Point, p: Point) -> bool {
    area2(a, b, p) == 0.0 && (0..2).all(|k| (a[k].min(b[k])..=a[k].max(b[k])).contains(&p[k]))
}

fn overlaps_neighbor(ring: &[Point; RING], p: Point) -> bool {
    let mut inside = false;
    let mut a = ring[RING - 1];
    for &b in ring {
        if on_segment(a, b, p) {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) && (area2(a, b, p) > 0.0) == (b[1] > a[1]) {
            inside = !inside;
        }
        a = b;
    }
    inside
}

// The 33-point gate counts the upper endpoint and exact ray hits in f32.
fn inside_gate(ring: &[Point; RING], [x, y]: Point) -> bool {
    let mut inside = false;
    let [mut ax, mut ay] = ring[RING - 1];
    for &[bx, by] in ring {
        if (ay < y) != (by < y)
            && x <= ax.max(bx)
            && (ax == bx || x <= ax + (y - ay) * (bx - ax) / (by - ay))
        {
            inside = !inside;
        }
        (ax, ay) = (bx, by);
    }
    inside
}

fn validate_ring(ring: &[Point; RING]) -> Result<()> {
    for i in 0..RING {
        let (a, b) = (ring[i], ring[(i + 1) % RING]);
        ensure!(a != b, "collapsed ring edge {i}");
        for j in i + 1..RING {
            if j == i + 1 || (i == 0 && j == RING - 1) {
                continue;
            }
            let (c, d) = (ring[j], ring[(j + 1) % RING]);
            let crossing =
                area2(a, b, c) * area2(a, b, d) < 0.0 && area2(c, d, a) * area2(c, d, b) < 0.0;
            ensure!(
                !(crossing
                    || on_segment(a, b, c)
                    || on_segment(a, b, d)
                    || on_segment(c, d, a)
                    || on_segment(c, d, b)),
                "ring intersection at edges {i}, {j}"
            );
        }
    }
    Ok(())
}

fn shifted_pivot(l: &[Point], scale: f32, top: f32) -> Point {
    let (mut xmin, mut xmax, mut ymax) = (1.1_f32, -1.1_f32, -1.1_f32);
    for &[x, y] in l {
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymax = ymax.max(y);
    }
    let [mut x, mut y] = l[54];
    let k = (8.0 * (scale - 0.1).max(0.0)).min(3.0);
    if xmin < 0.2 {
        x = (x + 0.5 * k * (xmin - 0.2).max(-0.2)).max(0.0001);
    }
    if xmax > 0.8 {
        x = (x + 0.5 * k * (xmax - 0.8).min(0.2)).min(0.999999);
    }
    if top < 0.0 {
        y = (y + 0.25 * k * top.max(-0.2)).max(0.0001);
    }
    if ymax > 0.8 {
        y = (y + 0.5 * k * (ymax - 0.8).min(0.2)).min(0.999999);
    }
    [x, y]
}

fn build_one(
    face: &Input<'_>,
    all: &[Input<'_>],
    degree: f32,
    size: [u32; 2],
) -> Result<Option<FaceSurgeryMesh>> {
    let [w, h] = size.map(|n| n as f32);
    // Match the single-precision reciprocal used for the face boxes. Rounding
    // here also affects integer overlap probes and the Delaunay diagonals.
    let (inv_w, inv_h) = (w.recip(), h.recip());
    let px = |[x, y]: Point| [x * w, y * h];
    let raw = face.pixels;
    let inverted = raw.len() == TOTAL && raw[153][1] != 0.0 && raw[125][1] < 0.95 * raw[153][1];
    let l: Vec<Point> = raw
        .iter()
        .map(|&[x, y]| {
            if inverted {
                [(w - x) * inv_w, (h - y) * inv_h]
            } else {
                [x * inv_w, y * inv_h]
            }
        })
        .collect();
    let [pitch, yaw] = rotation_xy(face, inverted);
    let inner = inner_points(&l, pitch);
    let mix = |a: f32, b: f32, angle: f32| {
        let weight = (angle.clamp(-70.0, 70.0) + 80.0) / 160.0;
        a * (1.0 - weight) + b * weight
    };
    let cx = mix(l[109][0], l[141][0], yaw);
    let cy = mix(inner[97][1], l[125][1], pitch);
    let expand = |factors: &[f32; RING]| -> [Point; RING] {
        std::array::from_fn(|k| {
            let [x, y] = inner[77 + k];
            [cx + factors[k] * (x - cx), cy + factors[k] * (y - cy)]
        })
    };
    let tables = FaceUvAtlas::global().head_contour_factors();
    let overlap = all.len() > 1 && {
        // Only this face is upright and truncated. Neighbors retain original float pixels.
        let probe = expand(&tables[0]).map(|p| px(p).map(f32::trunc));
        all.iter()
            .filter(|other| other.index != face.index)
            .any(|other| {
                other
                    .pixels
                    .iter()
                    .take(164)
                    .any(|&p| overlaps_neighbor(&probe, p))
            })
    };
    let ring = if overlap {
        expand(&[f32::from_bits(0x3fa66666); RING])
    } else {
        expand(&tables[contour_class(raw)])
    };
    let polygon = ring.map(px);
    // A partially occluded background face can have a crossed contour. Keep
    // the same per-face rejection scope as the containment gate below.
    if let Err(reason) = validate_ring(&polygon) {
        eprintln!("[pm-ai] HeadNarrow: skipped face {}: {reason}", face.index);
        return Ok(None);
    }
    for i in GATE {
        if !inside_gate(&polygon, px(inner[i])) {
            eprintln!(
                "[pm-ai] HeadNarrow: skipped face {}: P{i} failed the 33-point containment gate",
                face.index
            );
            return Ok(None);
        }
    }
    let top = inner[77..]
        .iter()
        .fold(1.0_f32, |t, p| t.min(cy + 1.8 * (p[1] - cy)));
    let [sx, sy] = shifted_pivot(&l, face.scale, top);
    let g = (0.8 + 0.5 * sy).clamp(0.0, 1.0) * 0.10 * degree;
    // Restore both UV sets before subdivision. In floating point a half turn
    // after triangulation can collapse a tiny edge or choose another diagonal.
    let restore = |[x, y]: Point| {
        if inverted {
            [1.0 - x, 1.0 - y]
        } else {
            [x, y]
        }
    };
    let source: Vec<_> = inner.into_iter().chain(ring).map(restore).collect();
    let topology = triangulate_source_px(&source, size)?;
    let mut destination = source.clone();
    let mut try_gain = |g_eff: f32| {
        for (dst, &[x, y]) in destination.iter_mut().zip(&inner) {
            *dst = restore([x - (x - sx) * g_eff, y - (y - sy) * g_eff]);
        }
        if !destination.iter().flatten().all(|v| v.is_finite()) {
            return false;
        }
        for tri in topology.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let sa = area2(source[a], source[b], source[c]);
            let da = area2(destination[a], destination[b], destination[c]);
            if sa.abs() < 1e-10 {
                continue;
            }
            let ratio = da / sa;
            if !ratio.is_finite() || ratio < 0.28 {
                return false;
            }
        }
        true
    };
    if !try_gain(g) {
        // A fraction of the requested gain can jump backwards as a slider
        // crosses the safety limit. Search a fixed interval of absolute gains
        // so the same contour reaches the same cap on each subsequent frame.
        let (mut low, mut high) = (0.0_f32, 0.10_f32);
        for _ in 0..16 {
            let mid = (low + high) * 0.5;
            if mid < g.abs() && try_gain(mid.copysign(g)) {
                low = mid;
            } else {
                high = mid;
            }
        }
        // Keep the original minimum usable strength and verify the final mesh.
        if !try_gain(low.max(0.25 * g.abs()).copysign(g)) {
            eprintln!(
                "[pm-ai] HeadNarrow: skipped face {}: minimum triangle Jacobian below safety floor even after backoff",
                face.index
            );
            return Ok(None);
        }
    }
    for (dup, first) in topology.duplicates {
        ensure!(
            destination[dup as usize] == destination[first as usize],
            "duplicate vertices {dup} and {first} move differently"
        );
    }
    for ids in topology.indices.chunks_exact(3) {
        let [i, j, k] = [ids[0], ids[1], ids[2]].map(usize::from);
        let before = area2(source[i], source[j], source[k]);
        let after = area2(destination[i], destination[j], destination[k]);
        ensure!(
            before > 0.0 && after > 0.0 && (before * after).is_finite(),
            "collapsed or flipped 222 triangle {ids:?}: areas {before} -> {after}"
        );
    }
    Ok(Some(FaceSurgeryMesh {
        face_index: face.index,
        source,
        destination,
        indices: topology.indices,
    }))
}
