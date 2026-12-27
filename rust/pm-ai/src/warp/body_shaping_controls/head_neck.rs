//! Head and neck frame construction, crown/neck sectioning, and control-point builders.

use super::geom::{
    add, center, dot, face_points, fixed, mix, mul, normal, sub, unit, variable, BuildResult, P,
};
use super::materials::{
    extent, section, width_points, Materials, Sample, Section, SEMANTIC_WHOLE_PERSON,
};
use super::{ControlOwner, FeatureKey};
use crate::warp::neck_anchors::estimate_neck_anchors_for_face;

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
            Sample::Unknown => {
                // Close-up portraits whose hair crown touches or exits the top frame border still
                // have a valid upper head span above the forehead (`f.top`): clamp to the highest
                // confirmed in-frame head point instead of failing silently with 0px displacement.
                let prev_proj = dot(sub(previous, f.c), f.down);
                if j > 1
                    && m.scene_sample(owner, previous, SEMANTIC_WHOLE_PERSON) == Sample::Inside
                    && prev_proj <= f.top + m.step
                {
                    top = Some(prev_proj);
                    break;
                }
                return Err("head crown is cropped or has ambiguous ownership");
            }
        }
    }
    let top = top.ok_or("no visible closed crown")?;
    if top > f.top + m.step {
        return Err("face landmarks extend beyond the visible head");
    }
    let mut sections = Vec::new();
    for t in [0.18, 0.36, 0.54, 0.72, 0.90] {
        let c = add(f.c, mul(f.down, top + (f.chin - top) * t));
        if let Ok(sec) = section(c, f.n, extent(m, owner), m.step, |p| {
            m.scene_sample(owner, p, SEMANTIC_WHOLE_PERSON)
        }) {
            sections.push(sec);
        }
    }
    if sections.len() < 2 {
        return Err("insufficient visible head contour sections");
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
    let face_index = owner.face_index.ok_or("requires Face106/194 material")?;
    let anc = estimate_neck_anchors_for_face(m.a, face_index)?;
    if anc.overlap_blocked {
        return Err("neck blocked by neighboring face overlap guard");
    }

    let down = anc.u_neck;
    let n = anc.u_lat;
    let neck_top = center(anc.neck_top_c);
    let neck_bot = center(anc.neck_bot_c);
    let mut points = Vec::new();
    let bot_rail = add(neck_bot, mul(down, anc.neck_len * 0.22));
    if feature == FeatureKey::NeckLen {
        // Attenuate upward head lift smoothly when crown is close to the top frame edge
        // so doorframes and hairlines near the top border are never clipped or bent.
        let top_y = (f.c[1] + f.top * f.down[1]).max(0.0);
        let headroom_atten = (top_y / (0.10 * m.dims[1]).max(1.0)).clamp(0.25, 1.0);
        let head_delta = mul(down, -anc.neck_len * 0.14 * headroom_atten);
        for t in [0.22_f32, 0.44, 0.66, 0.88] {
            let c = mix(neck_top, neck_bot, t);
            let hw = anc.half_w_top + (anc.half_w_bot - anc.half_w_top) * t;
            let ramp = (1.0 - t / 1.22).clamp(0.0, 1.0);
            let delta = mul(head_delta, ramp);
            for p in [sub(c, mul(n, hw)), c, add(c, mul(n, hw))] {
                points.push(variable(p, delta));
            }
        }
        // Top of neck moves rigidly with the head; only the lower shoulder rail stays fixed.
        for offset in [-anc.frontal_jaw_w * 0.6, 0.0, anc.frontal_jaw_w * 0.6] {
            points.push(variable(add(neck_top, mul(n, offset)), head_delta));
            points.push(fixed(add(bot_rail, mul(n, offset))));
        }
        // Translate the owner's face and head contour rigidly by the same `head_delta`.
        let face = &m.a.context.faces[face_index];
        if let Some(pts) = face_points(face, m.dims) {
            for &p in pts.iter().step_by(6) {
                points.push(variable(center(p), head_delta));
            }
        }
        if let Ok((sections, crown)) = head_sections(m, owner, &f) {
            points.push(variable(crown, head_delta));
            for sec in &sections {
                for p in sec.ends {
                    points.push(variable(p, head_delta));
                }
            }
        }
        return Ok(points);
    }
    if feature == FeatureKey::SwanNeck {
        let up = mul(down, -1.0);
        let neck_w = (anc.half_w_top + anc.half_w_bot).max(12.0);
        let left_sh = anc.shoulder_left.map(center);
        let right_sh = anc.shoulder_right.map(center);
        let (sh_mid, sh_w_est) = match (left_sh, right_sh) {
            (Some(l), Some(r)) => {
                let d = sub(r, l);
                (mix(l, r, 0.5), d[0].hypot(d[1]).max(neck_w * 1.8))
            }
            (Some(one), None) | (None, Some(one)) => {
                let half_est = dot(sub(one, neck_bot), n).abs().max(neck_w * 0.9);
                (add(neck_bot, mul(down, anc.neck_len * 0.45)), 2.0 * half_est)
            }
            (None, None) => return Err("requires visible shoulder anchors"),
        };
        let k8 = add(sh_mid, mul(down, 0.32 * sh_w_est));
        for (corner, out_dir, sh_opt, side_valid) in [
            (center(anc.kp1), mul(n, -1.0), left_sh, anc.left_valid),
            (center(anc.kp20), n, right_sh, anc.right_valid),
        ] {
            if !side_valid {
                continue;
            }
            let Some(sh) = sh_opt else {
                continue;
            };
            if dot(sub(sh, corner), out_dir) < 0.30 * neck_w {
                continue;
            }
            let span_v = sub(sh, corner);
            let span = span_v[0].hypot(span_v[1]).max(neck_w * 0.55);
            let sh_ridge = add(sh, mul(up, 0.22 * span));
            let p2 = add(mix(corner, sh_ridge, 0.30), mul(up, 0.03 * span));
            let p3 = mix(corner, sh_ridge, 0.62);
            let l_ab = {
                let d = sub(p3, p2);
                d[0].hypot(d[1])
            };
            let Some(pull_dir) = unit(sub(k8, p2)) else {
                continue;
            };
            if l_ab >= 6.0 && dot(pull_dir, down) >= 0.25 {
                let d2 = mul(pull_dir, 0.34 * l_ab);
                let d3 = mul(pull_dir, 0.34 * 0.75 * l_ab);
                points.push(variable(p2, d2));
                points.push(variable(p3, d3));
            }
        }
        if points.is_empty() {
            return Err("no valid trapezius slope anchors");
        }
        for c in [neck_top, neck_bot, bot_rail] {
            for offset in [-anc.frontal_jaw_w * 0.35, 0.0, anc.frontal_jaw_w * 0.35] {
                points.push(fixed(add(c, mul(n, offset))));
            }
        }
        return Ok(points);
    }
    for t in [0.22_f32, 0.44, 0.66, 0.88] {
        let c = mix(neck_top, neck_bot, t);
        let hw = anc.half_w_top + (anc.half_w_bot - anc.half_w_top) * t;
        let sec = Section {
            c,
            ends: [sub(c, mul(n, hw)), add(c, mul(n, hw))],
            width: 2.0 * hw,
        };
        width_points(&mut points, sec, false, 0.15);
    }
    for c in [neck_top, bot_rail] {
        for offset in [-anc.frontal_jaw_w * 0.6, 0.0, anc.frontal_jaw_w * 0.6] {
            points.push(fixed(add(c, mul(n, offset))));
        }
    }
    Ok(points)
}
