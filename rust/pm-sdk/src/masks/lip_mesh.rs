//! Source-owned lip geometry shared by S6 enhancement and virtual lipstick.
use pm_ai::{anatomy::lm194, Face};
use pm_render_contract::eye_material::LipMesh108;

type Point = [f32; 2];

fn distance(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

// Six Catmull-Rom segments, each divided into thirds. Corner knots occur
// exactly once in the resulting 36-point cycle.
fn ring(upper: [Point; 7], lower: [Point; 7]) -> [Point; 36] {
    std::array::from_fn(|i| {
        let p = if i < 18 { upper } else { lower };
        let j = i % 18 / 3;
        if i % 3 == 0 {
            return p[j];
        }
        let t = (i % 3) as f32 / 3.;
        [0, 1].map(|d| {
            let a = p[j][d];
            let b = p[j + 1][d];
            let m = (b - p[j.saturating_sub(1)][d]) * 0.5;
            let n = (p[(j + 2).min(6)][d] - a) * 0.5;
            a + t * (m + t * (3. * (b - a) - 2. * m - n + t * (2. * (a - b) + m + n)))
        })
    })
}

/// The landmark indices measure from pixel centres. Return edge-based positions
/// at `extent`, so a source UV maps directly to `uv * extent` on every tile.
pub(crate) fn build_lip_mesh(
    face: &Face,
    source: [u32; 2],
    extent: [u32; 2],
) -> Option<LipMesh108> {
    let p = face.landmarks_194.as_deref()?;
    if p.len() != lm194::TOTAL
        || source.contains(&0)
        || extent.contains(&0)
        || !p[lm194::MOUTH].iter().flatten().all(|v| v.is_finite())
    {
        return None;
    }
    let thickness = [distance(p[98], p[78]), distance(p[89], p[104])];
    let reference = (distance(p[83], p[73]) / 4.50001).min(0.5 * (thickness[0] + thickness[1]));
    if !reference.is_finite() || reference <= 0. {
        return None;
    }
    let open = distance(p[104], p[98]) / reference > 0.325;
    let point = |i: usize| p[i];
    let outer = ring(
        [73, 75, 77, 78, 79, 81, 83].map(point),
        [83, 85, 87, 89, 91, 93, 73].map(point),
    );
    let inner = ring(
        [95, 96, 97, 98, 99, 100, 101].map(point),
        [101, 102, 103, 104, 105, 106, 95].map(point),
    );
    let support = std::array::from_fn(|i| {
        let a = outer[i];
        let b = inner[i];
        let length = distance(a, b);
        if length <= f32::EPSILON {
            return a;
        }
        let k = 0.8 * thickness[usize::from(i > 18)] / length;
        [0, 1].map(|d| a[d] + k * (a[d] - b[d]))
    });
    let scale = [0, 1].map(|d| extent[d] as f32 / source[d] as f32);
    let project = |p: Point| [0, 1].map(|d| (p[d] + 0.5) * scale[d]);
    Some(LipMesh108 {
        outer: outer.map(project),
        inner: inner.map(project),
        support: support.map(project),
        open,
    })
}
