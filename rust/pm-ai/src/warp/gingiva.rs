//! RemoveGingiva 1009. Q and P are independent stage-local point sets in
//! full-frame pixels. Neither is a prefix of PM's 106 or 142+52 landmarks.
use super::{add2, mul, sub, subdiv2d};

fn len([x, y]: [f32; 2]) -> f32 {
    (x * x + y * y).sqrt()
}
use anyhow::{ensure, Context, Result};
use pm_render_contract::geometry::{GingivaFace, OralMask};

pub(super) mod source;
mod native;
pub use native::inputs as native_inputs;

#[derive(Debug, Clone)]
pub struct Landmarks {
    pub q: [[f32; 2]; 143],
    pub p: [[f32; 2]; 144],
    pub confidence: i32,
    /// F+73c..764, then F+794..7ac, inclusive.
    pub visibility: [f32; 18],
    /// Pose provider 141f03eb0(F, 0), offset 0x14.
    pub yaw_radians: f32,
    pub oral: Option<OralMask>,
}

/// Legacy PM ABI: bake the linked master and signed trims once, independently.
/// Absolute 240/241 values use a zero master. Do not mutate the saved recipe.
pub fn degrees(master: f32, left: f32, right: f32) -> Result<[f32; 2]> {
    ensure!(
        (0.0..=100.0).contains(&master)
            && [left, right].iter().all(|v| (-100.0..=100.0).contains(v)),
        "invalid RemoveGingiva controls"
    );
    Ok([left, right].map(|side| (master + side).clamp(0.0, 100.0) / 100.0))
}

pub fn validate_size([w, h]: [u32; 2]) -> Result<()> {
    ensure!(
        w != 0
            && h != 0
            && w.checked_mul(16).is_some()
            && (u64::from(w) * u64::from(h))
                .checked_mul(16)
                .is_some_and(|n| n <= isize::MAX as u64),
        "invalid RemoveGingiva RGBA32F dimensions"
    );
    Ok(())
}

/// Validate even unused slots and optional masks before accepting a provider batch.
/// Mask presence is conditional on the actual gated strength.
pub fn validate_input(f: &Landmarks) -> Result<()> {
    ensure!(
        f.q.iter().chain(&f.p).flatten().all(|v| v.is_finite()),
        "non-finite Q/P"
    );
    ensure!(
        f.visibility.iter().all(|v| v.is_finite()),
        "non-finite visibility"
    );
    ensure!(f.yaw_radians.to_degrees().is_finite(), "non-finite yaw");
    if let Some(mask) = &f.oral {
        let [w, h] = mask.size;
        ensure!(
            w != 0
                && h != 0
                && w.checked_mul(4).is_some()
                && (u64::from(w) * u64::from(h)).checked_mul(4) == Some(mask.rgba.len() as u64),
            "invalid oral ROI dimensions or RGBA length"
        );
        let [a, b] = mask.uv_rows;
        let det = a[0] * b[1] - a[1] * b[0];
        ensure!(
            mask.uv_rows.iter().flatten().all(|v| v.is_finite()) && det.is_finite() && det != 0.0,
            "non-finite or singular oral ROI transform"
        );
    }
    Ok(())
}

pub enum FaceOutcome {
    Gated(&'static str),
    Drawable(GingivaFace),
}

fn pose(f: &Landmarks) -> Result<([f32; 3], [f32; 2])> {
    let q = &f.q;
    let p = &f.p;
    let ratios = source::side_ratios(q).map_err(anyhow::Error::msg)?;
    let m = ratios[0].max(ratios[1]);
    let l = len(sub(p[119], p[58]));
    let r = len(sub(p[143], p[58]));
    ensure!(
        m.is_finite() && l.is_finite() && r.is_finite() && l.max(r) > 0.0,
        "invalid pose distances"
    );
    let rho = l.min(r) / l.max(r);
    let attenuation = if m < 3.0 {
        1.0
    } else if m < 5.0 {
        0.5 + 0.5 * rho
    } else if m < 7.0 {
        rho
    } else {
        0.0
    };
    let (g0, g1) = if r > l {
        (attenuation, 1.0)
    } else {
        (1.0, attenuation)
    };
    let theta = 57.295780181884766_f32 * f.yaw_radians;
    ensure!(theta.is_finite(), "non-finite yaw");
    // 143c8ad90: negative yaw writes the unused slot. The consumed slot
    // jumps to zero at +35, goes negative, then jumps back to zero at +50.
    let h = if theta < 35.0 {
        1.0
    } else if theta < 50.0 {
        1.5 - (0.5 + (theta - 15.0) * 0.5 / 10.0)
    } else {
        0.0
    };
    Ok(([g0, g1, h], ratios))
}

// Symmetric half-profiles including the shared centre. These are f32
// control coefficients, not the rounded decimal labels from the UI.
const INNER: [f32; 7] = [
    0.610000014305114746094,
    1.51999998092651367188,
    2.63999986648559570312,
    3.67999982833862304688,
    3.67999982833862304688,
    3.67999982833862304688,
    3.67999982833862304688,
];
const OUTER: [f32; 9] = [
    0.599999964237213134766,
    1.40999996662139892578,
    2.64999985694885253906,
    2.95000004768371582031,
    3.19999980926513671875,
    3.19999980926513671875,
    3.19999980926513671875,
    3.19999980926513671875,
    3.19999980926513671875,
];

fn coefficients(a: f32, b: f32) -> [f32; 90] {
    let mut weights = [0.0; 90];
    for (center, profile) in [(6, INNER.as_slice()), (34, OUTER.as_slice())] {
        for (offset, &w) in profile.iter().rev().enumerate() {
            if offset == 0 {
                weights[center] = 0.5 * (w * a + w * b);
            } else {
                weights[center - offset] = w * a;
                weights[center + offset] = w * b;
            }
        }
    }
    weights
}

pub fn build_face(
    f: &Landmarks,
    [d240, d241]: [f32; 2],
    size: [u32; 2],
) -> Result<Option<GingivaFace>> {
    Ok(match prepare_face(f, [d240, d241], size)? {
        FaceOutcome::Gated(_) => None,
        FaceOutcome::Drawable(face) => Some(face),
    })
}

pub fn prepare_face(f: &Landmarks, [d240, d241]: [f32; 2], size: [u32; 2]) -> Result<FaceOutcome> {
    validate_size(size)?;
    validate_input(f)?;
    ensure!(
        (0.0..=1.0).contains(&d240) && (0.0..=1.0).contains(&d241),
        "invalid RemoveGingiva degree"
    );
    if d240 == 0.0 && d241 == 0.0 {
        return Ok(FaceOutcome::Gated("zero degree"));
    }
    if f.confidence < 20 {
        return Ok(FaceOutcome::Gated("signed confidence below 20"));
    }
    if f.visibility.iter().filter(|&&v| v < 0.85).count() > 10 {
        return Ok(FaceOutcome::Gated("more than 10 low visibility points"));
    }
    let d = |i: usize, j: usize| len(sub(f.q[i], f.q[j]));
    let denom = 0.5 * (d(99, 79) + d(90, 105));
    ensure!(
        denom.is_finite() && denom > 0.0,
        "invalid mouth opening denominator"
    );
    let opening = d(105, 99) / denom;
    ensure!(opening.is_finite(), "invalid mouth opening");
    if f64::from(opening) < 0.2 {
        return Ok(FaceOutcome::Gated("closed mouth"));
    }
    let ([g0, g1, h], ratios) = pose(f)?;
    let a = ((1.5 * d240) * g0) * g1 * h;
    let b = ((1.5 * d241) * g1) * g0 * h;
    let strength = a.abs().max(b.abs());
    if strength == 0.0 {
        return Ok(FaceOutcome::Gated("pose attenuated to zero"));
    }
    ensure!(f.oral.is_some(), "missing selector-1 oral green ROI");
    let v = mul(sub(f.p[105], f.p[99]), 0.05999999865889549_f32);
    ensure!(v != [0.0; 2], "degenerate P opening");
    let src = source::build(&f.p, &f.q, ratios).map_err(anyhow::Error::msg)?;
    // Source points already use full-frame pixels. An identity scale avoids
    // rounding through normalized UV before the Delaunay in-circle test.
    let mesh =
        subdiv2d::triangulate_source_px(&src, [1, 1]).context("1009 source subdivision")?;
    let src = if mesh.duplicates.is_empty() {
        source::stabilize(
            src,
            &mesh.indices,
            v,
            [
                coefficients(1.5 * g0 * g1 * h, 0.0),
                coefficients(0.0, 1.5 * g1 * g0 * h),
            ],
        )
    } else {
        src
    };
    let [sx, sy] = size.map(|n| 1.0 / n as f32);
    let uv = |[x, y]: [f32; 2]| [x * sx, y * sy];
    let source = src.map(uv);
    let weights = coefficients(a, b);
    let destination: [[f32; 2]; 90] = std::array::from_fn(|i| uv(add2(src[i], mul(v, weights[i]))));
    ensure!(
        destination.iter().flatten().all(|v| v.is_finite()),
        "non-finite destination mesh"
    );
    for (i, j) in mesh.duplicates {
        ensure!(
            destination[i as usize] == destination[j as usize],
            "incompatible coincident slots {i}/{j}"
        );
    }
    ensure!(!mesh.indices.is_empty(), "empty 1009 triangulation");
    for tri in mesh.indices.chunks_exact(3) {
        let [i, j, k] = [0, 1, 2].map(|n| tri[n] as usize);
        let area = |p: &[[f32; 2]; 90]| subdiv2d::area2(p[i], p[j], p[k]);
        ensure!(
            area(&source) * area(&destination) > 0.0,
            "collapsed or flipped triangle {tri:?}"
        );
    }
    Ok(FaceOutcome::Drawable(GingivaFace {
        source,
        destination,
        indices: mesh.indices,
        strength,
        oral: f.oral.clone(),
    }))
}
