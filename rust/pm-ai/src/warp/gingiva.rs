//! RemoveGingiva 1009. Q and P are independent stage-local point sets in
//! full-frame pixels. Neither is a prefix of PM's 106 or 142+52 landmarks.
use super::{add2, mul, sub, subdiv2d};

fn len([x, y]: [f32; 2]) -> f32 {
    (x * x + y * y).sqrt()
}
use anyhow::{ensure, Context, Result};
use pm_render_contract::geometry::{GingivaFace, OralMask};

mod source;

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

fn gates(f: &Landmarks) -> Result<([f32; 3], [f32; 2])> {
    ensure!(f.confidence >= 20, "signed confidence below 20");
    ensure!(
        f.visibility.iter().all(|v| v.is_finite()),
        "non-finite visibility"
    );
    ensure!(
        f.visibility.iter().filter(|&&v| v < 0.85).count() <= 10,
        "more than 10 low visibility points"
    );
    let q = &f.q;
    let p = &f.p;
    ensure!(
        q.iter().chain(p).flatten().all(|v| v.is_finite()),
        "non-finite Q/P"
    );
    let d = |i: usize, j: usize| len(sub(q[i], q[j]));
    let denom = 0.5 * (d(99, 79) + d(90, 105));
    ensure!(
        denom.is_finite() && denom > 0.0,
        "invalid mouth opening denominator"
    );
    let opening = d(105, 99) / denom;
    ensure!(
        opening.is_finite() && f64::from(opening) >= 0.2,
        "closed or invalid mouth opening"
    );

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

pub fn build_face(
    f: &Landmarks,
    [d240, d241]: [f32; 2],
    size: [u32; 2],
) -> Result<Option<GingivaFace>> {
    if d240 == 0.0 && d241 == 0.0 {
        return Ok(None);
    }
    ensure!(
        !size.contains(&0) && (0.0..=1.0).contains(&d240) && (0.0..=1.0).contains(&d241),
        "invalid RemoveGingiva dimensions or degree"
    );
    let ([g0, g1, h], ratios) = gates(f)?;
    let a = ((1.5 * d240) * g0) * g1 * h;
    let b = ((1.5 * d241) * g1) * g0 * h;
    let strength = a.abs().max(b.abs());
    if strength == 0.0 {
        return Ok(None);
    }
    let v = mul(sub(f.p[105], f.p[99]), 0.05999999865889549_f32);
    ensure!(v != [0.0; 2], "degenerate P opening");
    let src = source::build(&f.p, &f.q, ratios).map_err(anyhow::Error::msg)?;
    let mut dst = src;
    for (center, profile) in [(6, INNER.as_slice()), (34, OUTER.as_slice())] {
        for (offset, &w) in profile.iter().rev().enumerate() {
            if offset == 0 {
                dst[center] = add2(src[center], mul(v, 0.5 * (w * a + w * b)));
            } else {
                dst[center - offset] = add2(src[center - offset], mul(v, w * a));
                dst[center + offset] = add2(src[center + offset], mul(v, w * b));
            }
        }
    }
    let uv = |[x, y]: [f32; 2]| [x / size[0] as f32, y / size[1] as f32];
    let source = src.map(uv);
    let destination = dst.map(uv);
    let mesh = subdiv2d::triangulate_source_px(&source, size).context("1009 source subdivision")?;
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
    Ok(Some(GingivaFace {
        source,
        destination,
        indices: mesh.indices,
        strength,
        oral: f.oral.clone(),
    }))
}
