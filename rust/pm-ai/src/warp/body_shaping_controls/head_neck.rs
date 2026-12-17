//! Head and neck frame construction, crown/neck sectioning, and control-point builders.

use super::geom::{
    add, center, dot, face_points, fixed, kp, len, mix, mul, normal, sub, unit, variable,
    BuildResult, KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, P,
};
use super::materials::{
    extent, pose_for, section, width_points, Materials, Sample, Section, SEMANTIC_NECK_SKIN,
    SEMANTIC_WHOLE_PERSON,
};
use super::{ControlOwner, FeatureKey};
use crate::warp::body_shaping_mesh::PointKind;

struct HeadFrame {
    c: P,
    down: P,
    n: P,
    top: f32,
    chin: f32,
    width: f32,
}

fn head_frame(m: &Materials<'_>, owner: ControlOwner) -> Result<HeadFrame, &'static str> {
    let face = owner
        .face_index
        .and_then(|i| m.a.context.faces.get(i))
        .ok_or("requires Face106/194 material")?;
    let pts =
        face_points(face, m.dims).ok_or("invalid or missing reliable Face106/194 landmarks")?;
    let n =
        unit(sub(center(face.kps[1]), center(face.kps[0]))).ok_or("degenerate face eye axis")?;
    let mut down = normal(n);
    if down[1] < 0.0 {
        down = mul(down, -1.0);
    }
    let c = center([
        (face.bbox[0] + face.bbox[2]) * 0.5,
        (face.bbox[1] + face.bbox[3]) * 0.5,
    ]);
    let mut top = f32::INFINITY;
    let mut chin = f32::NEG_INFINITY;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for p in pts {
        let p = sub(center(*p), c);
        top = top.min(dot(p, down));
        chin = chin.max(dot(p, down));
        lo = lo.min(dot(p, n));
        hi = hi.max(dot(p, n));
    }
    if hi - lo < 4.0 || chin - top < 4.0 {
        return Err("degenerate face landmarks");
    }
    Ok(HeadFrame {
        c,
        down,
        n,
        top,
        chin,
        width: hi - lo,
    })
}

fn head_sections(
    m: &Materials<'_>,
    owner: ControlOwner,
    f: &HeadFrame,
) -> Result<(Vec<Section>, P), &'static str> {
    if m.bank.is_none() {
        return Err("requires valid visible WholePerson/Hair semantics");
    }
    // Search upward for a confirmed foreground->background transition; the
    // vertical head slice itself joins the torso and need not close below.
    let mut top = None;
    let mut previous = f.c;
    for j in 1..=256 {
        let p = add(f.c, mul(f.down, -j as f32 * (f.width / 64.0).max(m.step)));
        match m.scene_sample(owner, p, SEMANTIC_WHOLE_PERSON) {
            Sample::Inside => previous = p,
            Sample::Outside => {
                if m.scene_sample(owner, previous, SEMANTIC_WHOLE_PERSON) != Sample::Inside {
                    return Err("face center is outside the visible head");
                }
                let mut inside = previous;
                let mut outside = p;
                for _ in 0..10 {
                    let mid = mix(inside, outside, 0.5);
                    match m.scene_sample(owner, mid, SEMANTIC_WHOLE_PERSON) {
                        Sample::Inside => inside = mid,
                        Sample::Outside => outside = mid,
                        Sample::Unknown => return Err("ambiguous crown boundary"),
                    }
                }
                top = Some(dot(sub(mix(inside, outside, 0.5), f.c), f.down));
                break;
            }
            Sample::Unknown => return Err("head crown is cropped or has ambiguous ownership"),
        }
    }
    let top = top.ok_or("no visible closed crown")?;
    if top > f.top + m.step {
        return Err("face landmarks extend beyond the visible head");
    }
    let mut sections = Vec::new();
    for t in [0.18, 0.36, 0.54, 0.72, 0.90] {
        let c = add(f.c, mul(f.down, top + (f.chin - top) * t));
        sections.push(section(c, f.n, extent(m, owner), m.step, |p| {
            m.scene_sample(owner, p, SEMANTIC_WHOLE_PERSON)
        })?);
    }
    Ok((sections, add(f.c, mul(f.down, top))))
}

pub(super) fn head_neck_points(
    m: &Materials<'_>,
    owner: ControlOwner,
    feature: FeatureKey,
) -> BuildResult {
    let f = head_frame(m, owner)?;
    if feature == FeatureKey::LittleHead {
        let (sections, crown) = head_sections(m, owner, &f)?;
        let mut points = vec![variable(crown, mul(sub(f.c, crown), 0.25))];
        for sec in &sections {
            for p in sec.ends {
                points.push(variable(p, mul(sub(f.c, p), 0.25)));
            }
        }
        // Real internal face guides make the head move coherently with its contour.
        let face = &m.a.context.faces[owner.face_index.unwrap()];
        for &p in face_points(face, m.dims).unwrap().iter().step_by(6) {
            let p = center(p);
            points.push(variable(p, mul(sub(f.c, p), 0.25)));
        }
        let base = add(f.c, mul(f.down, f.chin + m.step * 2.0));
        for offset in [-f.width, 0.0, f.width] {
            points.push(fixed(add(base, mul(f.n, offset))));
        }
        return Ok(points);
    }
    let pose = pose_for(m, owner)?;
    let shoulder = mix(
        kp(pose, KP_LEFT_SHOULDER).ok_or("neck requires visible shoulders")?,
        kp(pose, KP_RIGHT_SHOULDER).ok_or("neck requires visible shoulders")?,
        0.5,
    );
    let chin = add(f.c, mul(f.down, f.chin));
    let down = unit(sub(shoulder, chin)).ok_or("no reliable chin-to-shoulder neck axis")?;
    if dot(down, f.down) < 0.5 {
        return Err("chin and shoulders do not define a visible neck");
    }
    let n = normal(down);
    if m.bank.is_none() {
        return Err("requires visible NeckSkin semantics");
    }
    let mut sections: Vec<(f32, Section)> = Vec::new();
    let mut last_neck_err = "no closed, unambiguous mask cross-section";
    for t in [0.16_f32, 0.28, 0.40, 0.52, 0.64, 0.76] {
        let c = mix(chin, shoulder, t);
        match section(c, n, extent(m, owner), m.step, |p| {
            m.scene_sample(owner, p, SEMANTIC_NECK_SKIN)
        }) {
            Ok(sec) => {
                if sections.last().is_some_and(|(_, prev)| {
                    (prev.width / sec.width).max(sec.width / prev.width) > 1.85
                }) {
                    last_neck_err = "neck contour changes too abruptly; possible occlusion";
                    continue;
                }
                sections.push((t, sec));
            }
            Err(err) => {
                last_neck_err = err;
            }
        }
    }
    let neck_span = sections
        .last()
        .zip(sections.first())
        .map_or(0.0, |(hi, lo)| hi.0 - lo.0);
    if sections.len() < 2 || neck_span < 0.20 {
        return Err(last_neck_err);
    }
    let mut points = Vec::new();
    for &(t, sec) in &sections {
        if feature == FeatureKey::NeckLen {
            for p in [sec.ends[0], sec.c, sec.ends[1]] {
                points.push(variable(
                    p,
                    mul(
                        down,
                        -len(sub(shoulder, chin)) * 0.15 * (1.0 - (2.0 * t - 1.0).abs()),
                    ),
                ));
            }
        } else {
            width_points(&mut points, sec, false, 0.15);
            if feature == FeatureKey::SwanNeck {
                for point in points
                    .iter_mut()
                    .rev()
                    .take(3)
                    .filter(|p| p.point_kind == PointKind::Variable)
                {
                    let delta = mul(
                        down,
                        -len(sub(shoulder, chin)) * 0.10 * (1.0 - (2.0 * t - 1.0).abs()),
                    );
                    point.move_to = add(point.move_to, delta);
                    point.move_back = sub(point.move_back, delta);
                }
            }
        }
    }
    for c in [chin, shoulder] {
        for offset in [-f.width * 0.6, 0.0, f.width * 0.6] {
            points.push(fixed(add(c, mul(n, offset))));
        }
    }
    Ok(points)
}
