//! Limb, shoulder-width, and torso control-point builders.

use super::geom::{
    add, distance_segment, dot, fixed, in_canvas, kp, len, mix, mul, normal, smoothstep_unit, sub,
    unit, variable, BuildResult, KP_LEFT_ANKLE, KP_LEFT_ELBOW, KP_LEFT_HIP, KP_LEFT_KNEE,
    KP_LEFT_SHOULDER, KP_LEFT_WRIST, KP_RIGHT_ANKLE, KP_RIGHT_ELBOW, KP_RIGHT_HIP, KP_RIGHT_KNEE,
    KP_RIGHT_SHOULDER, KP_RIGHT_WRIST, LOCAL_CALF_PAIR, LOCAL_FOREARM_PAIR, LOCAL_THIGH_PAIR,
    LOCAL_UPPER_ARM_PAIR, P,
};
use super::materials::{
    extent, pose_for, rails, section, torso_axis, torso_rail_section, torso_section, width_points,
    Materials, Sample, Section,
};
use super::{ControlOwner, FeatureKey};
use crate::warp::body_shaping_mesh::PointKind;

pub(super) fn limb_points(
    m: &Materials<'_>,
    owner: ControlOwner,
    feature: FeatureKey,
) -> BuildResult {
    let pose = pose_for(m, owner)?;
    let i = owner.pose_index.unwrap();
    let mask =
        m.masks[i].ok_or("requires valid per-pose local limb mask; no proportional fallback")?;
    let bones: &[(usize, usize, [u8; 2])] = match feature {
        FeatureKey::SlimArm => &[
            (KP_LEFT_SHOULDER, KP_LEFT_ELBOW, LOCAL_UPPER_ARM_PAIR),
            (KP_LEFT_ELBOW, KP_LEFT_WRIST, LOCAL_FOREARM_PAIR),
            (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW, LOCAL_UPPER_ARM_PAIR),
            (KP_RIGHT_ELBOW, KP_RIGHT_WRIST, LOCAL_FOREARM_PAIR),
        ],
        FeatureKey::Thigh => &[
            (KP_LEFT_HIP, KP_LEFT_KNEE, LOCAL_THIGH_PAIR),
            (KP_RIGHT_HIP, KP_RIGHT_KNEE, LOCAL_THIGH_PAIR),
        ],
        _ => &[
            (KP_LEFT_KNEE, KP_LEFT_ANKLE, LOCAL_CALF_PAIR),
            (KP_RIGHT_KNEE, KP_RIGHT_ANKLE, LOCAL_CALF_PAIR),
        ],
    };
    let step = mask.source_from_mask[0].max(mask.source_from_mask[1]);
    let mut points = Vec::new();
    let mut successes = 0;
    for &(a, b, pair) in bones {
        let (Some(start), Some(end)) = (kp(pose, a), kp(pose, b)) else {
            continue;
        };
        let Some(down) = unit(sub(end, start)) else {
            continue;
        };
        let n = normal(down);
        let sections =
            ((len(sub(end, start)) / (step * 12.0).max(16.0)).ceil() as usize).clamp(3, 7);
        let mut local = Vec::new();
        for j in 1..=sections {
            let t = 0.15 + 0.70 * j as f32 / (sections + 1) as f32;
            let c = mix(start, end, t);
            let sec = section(c, n, extent(m, owner), step, |p| {
                let Some(label) = m.class(i, p) else {
                    return Sample::Unknown;
                };
                if !pair.contains(&label) {
                    return Sample::Outside;
                }
                if m.owner(p) != Some(i) {
                    return Sample::Unknown;
                }
                // Compare the two actual bones sharing a label pair, including bent limbs.
                let own = distance_segment(p, start, end);
                if bones
                    .iter()
                    .filter(|&&(aa, bb, pp)| pp == pair && (aa, bb) != (a, b))
                    .any(|&(aa, bb, _)| {
                        if let (Some(aa), Some(bb)) = (kp(pose, aa), kp(pose, bb)) {
                            distance_segment(p, aa, bb) <= own + step
                        } else {
                            false
                        }
                    })
                {
                    return Sample::Unknown;
                }
                Sample::Inside
            });
            if let Ok(sec) = sec {
                if sec.ends.iter().any(|&p| m.hand(p) || m.protected_head(p)) {
                    continue;
                }
                width_points(&mut local, sec, false, 0.15);
                for p in sec.ends {
                    let outward = unit(sub(p, sec.c)).unwrap_or(n);
                    let g = add(p, mul(outward, sec.width * 0.65));
                    if in_canvas(g, m.dims) {
                        local.push(fixed(g));
                    }
                }
            }
        }
        if local
            .iter()
            .filter(|p| p.point_kind == PointKind::Variable)
            .count()
            >= 4
        {
            points.extend(local);
            points.push(fixed(start));
            points.push(fixed(end));
            successes += 1;
        }
    }
    if successes == 0 {
        Err("no reliable bone with two closed local-mask sections")
    } else {
        Ok(points)
    }
}

fn shoulder_width_points(
    m: &Materials<'_>,
    owner: ControlOwner,
    s: P,
    h: P,
    n: P,
    length: f32,
) -> BuildResult {
    // Keep ShoulderWidth strictly horizontal (along `n`) and off the `t = 0.0` fixed top rail
    // with smooth ramp-in and inter-slice monotonic/shear guards so slices never cross.
    let top_rail = torso_rail_section(m, owner, s, h, 0.0, n)?;
    let bot_rail = torso_rail_section(m, owner, s, h, 1.0, n)?;

    // Primary shoulder/deltoid slices `[0.06, 0.10, 0.14]` stay above typical arm separation,
    // while optional upper-ribcage transition slices `[0.20, 0.27]` smooth the taper when arm-free.
    let mut sections: Vec<(f32, Section)> = Vec::new();
    let mut last_err = "insufficient unobstructed shoulder slices";
    for (idx, &t) in [0.06_f32, 0.10, 0.14, 0.20, 0.27].iter().enumerate() {
        match torso_section(m, owner, mix(s, h, t), n, true, false) {
            Ok(sec) => {
                if sections.last().is_some_and(|(_, prev)| {
                    (prev.width / sec.width).max(sec.width / prev.width) > 1.85
                }) {
                    last_err = "torso contour changes too abruptly; possible limb/occlusion";
                    if idx >= 3 {
                        break;
                    }
                    continue;
                }
                sections.push((t, sec));
            }
            Err(err) => {
                last_err = err;
                if idx >= 3 {
                    break;
                }
            }
        }
    }
    if sections.len() < 2 {
        return Err(last_err);
    }

    let k = sections.len();
    let mut points = Vec::new();
    let mut side_deltas = [vec![0.0_f32; k], vec![0.0_f32; k]];
    let mut peak_idx = 0usize;
    let mut peak_w = -1.0_f32;

    for (j, &(t, sec)) in sections.iter().enumerate() {
        let ramp_in = smoothstep_unit(0.0, 0.12, t);
        let ramp_out = smoothstep_unit(0.36, 0.14, t);
        let weight = ramp_in * ramp_out;
        if weight > peak_w {
            peak_w = weight;
            peak_idx = j;
        }
        for side in 0..2 {
            let p = sec.ends[side];
            let outward = unit(sub(p, sec.c)).unwrap_or(n);
            let half_w = dot(sub(p, sec.c), outward).max(0.0);
            let raw = (sec.width * 0.15 * weight).min(0.42 * half_w);
            side_deltas[side][j] = raw;
        }
    }

    // Inter-slice Lipschitz/monotonic guard against `t = 0.0` top rail and `t = 1.0` bottom rail.
    for side in 0..2 {
        let d = &mut side_deltas[side];
        let mut prev_t = 0.0_f32;
        let mut prev_d = 0.0_f32;
        for j in 0..k {
            let dy = ((sections[j].0 - prev_t) * length).max(0.0);
            let max_step = 0.85 * dy;
            d[j] = d[j].min(prev_d + max_step).max(0.0);
            if j <= peak_idx {
                d[j] = d[j].max(prev_d);
            }
            prev_t = sections[j].0;
            prev_d = d[j];
        }
        let mut next_t = 1.0_f32;
        let mut next_d = 0.0_f32;
        for j in (0..k).rev() {
            let dy = ((next_t - sections[j].0) * length).max(0.0);
            let max_step = 0.85 * dy;
            d[j] = d[j].min(next_d + max_step).max(0.0);
            if j >= peak_idx {
                d[j] = d[j].max(next_d);
            }
            next_t = sections[j].0;
            next_d = d[j];
        }
    }

    for (j, &(_, sec)) in sections.iter().enumerate() {
        for side in 0..2 {
            let p = sec.ends[side];
            let outward = unit(sub(p, sec.c)).unwrap_or(n);
            points.push(variable(p, mul(outward, side_deltas[side][j])));
        }
        points.push(fixed(sec.c));
    }
    rails(&mut points, top_rail);
    rails(&mut points, bot_rail);
    Ok(points)
}

fn slim_waist_points(
    m: &Materials<'_>,
    owner: ControlOwner,
    s: P,
    h: P,
    n: P,
    length: f32,
) -> BuildResult {
    // Dedicated bell-curve anatomical waist builder with under-bust (`t=0.28`) & pelvis (`t=0.88`)
    // rails, asymmetric `half_w` capping, Lipschitz slope guard, and per-slice outward Fixed anchors.
    let mut raw_sections: Vec<(f32, Section)> = Vec::new();
    let mut last_err = "insufficient unobstructed waist slices";
    for &t in &[0.44_f32, 0.54, 0.62, 0.72] {
        let c = mix(s, h, t);
        if c[1] >= m.dims[1] - m.step * 2.0 || c[1] <= m.step * 2.0 {
            continue;
        }
        match torso_section(m, owner, c, n, false, t >= 0.70) {
            Ok(sec) => raw_sections.push((t, sec)),
            Err(err) => last_err = err,
        }
    }
    if raw_sections.len() < 2 {
        return Err(last_err);
    }
    let mut widths: Vec<f32> = raw_sections.iter().map(|(_, sec)| sec.width).collect();
    widths.sort_by(|a, b| a.total_cmp(b));
    let med_w = widths[widths.len() / 2].max(1.0);
    let sections: Vec<(f32, Section)> = raw_sections
        .into_iter()
        .filter(|(_, sec)| (sec.width / med_w).max(med_w / sec.width) <= 1.65)
        .collect();
    if sections.len() < 2 {
        return Err("torso contour changes too abruptly; possible limb/occlusion");
    }

    let top_rail = torso_rail_section(m, owner, s, h, 0.28, n)
        .or_else(|_| torso_rail_section(m, owner, s, h, 0.20, n))
        .or_else(|_| torso_rail_section(m, owner, s, h, 0.0, n))?;
    let max_t = sections.last().map_or(0.72_f32, |(t, _)| *t);
    let bot_rail = torso_rail_section(m, owner, s, h, 0.88, n)
        .or_else(|_| torso_rail_section(m, owner, s, h, (max_t + 0.10).min(1.0), n))
        .or_else(|_| torso_rail_section(m, owner, s, h, 1.0, n))?;

    let k = sections.len();
    let mut side_deltas = [vec![0.0_f32; k], vec![0.0_f32; k]];
    let mut peak_idx = 0usize;
    let mut peak_w = -1.0_f32;
    for (j, &(t, sec)) in sections.iter().enumerate() {
        let weight = smoothstep_unit(0.28, 0.52, t) * smoothstep_unit(0.88, 0.62, t);
        if weight > peak_w {
            peak_w = weight;
            peak_idx = j;
        }
        for side in 0..2 {
            let p = sec.ends[side];
            let outward = unit(sub(p, sec.c)).unwrap_or(n);
            let half_w = dot(sub(p, sec.c), outward).max(0.0);
            side_deltas[side][j] = (sec.width * 0.115 * weight).min(0.36 * half_w);
        }
    }

    // Inter-slice Lipschitz/monotonic guard against top (`t=0.28`) and bottom (`t=0.88`) rails.
    for side in 0..2 {
        let d = &mut side_deltas[side];
        let mut prev_t = 0.28_f32;
        let mut prev_d = 0.0_f32;
        for j in 0..k {
            let dy = ((sections[j].0 - prev_t) * length).max(0.0);
            let max_step = 0.75 * dy;
            d[j] = d[j].min(prev_d + max_step).max(0.0);
            if j <= peak_idx {
                d[j] = d[j].max(prev_d);
            }
            prev_t = sections[j].0;
            prev_d = d[j];
        }
        let mut next_t = 0.88_f32.max(max_t + 0.08);
        let mut next_d = 0.0_f32;
        for j in (0..k).rev() {
            let dy = ((next_t - sections[j].0) * length).max(0.0);
            let max_step = 0.75 * dy;
            d[j] = d[j].min(next_d + max_step).max(0.0);
            if j >= peak_idx {
                d[j] = d[j].max(next_d);
            }
            next_t = sections[j].0;
            next_d = d[j];
        }
    }

    let mut points = Vec::new();
    for (j, &(_, sec)) in sections.iter().enumerate() {
        for side in 0..2 {
            let p = sec.ends[side];
            let inward = unit(sub(sec.c, p)).unwrap_or([0.0, 0.0]);
            points.push(variable(p, mul(inward, side_deltas[side][j])));
        }
        points.push(fixed(sec.c));
    }
    rails(&mut points, top_rail);
    rails(&mut points, bot_rail);
    Ok(points)
}

pub(super) fn torso_points(
    m: &Materials<'_>,
    owner: ControlOwner,
    feature: FeatureKey,
) -> BuildResult {
    let (s, h, down) = torso_axis(m, owner)?;
    let n = normal(down);
    let length = len(sub(h, s));
    if feature == FeatureKey::ShoulderWidth {
        return shoulder_width_points(m, owner, s, h, n, length);
    }
    if feature == FeatureKey::SlimWaist {
        return slim_waist_points(m, owner, s, h, n, length);
    }
    let mut points = Vec::new();
    let ts: &[f32] = match feature {
        FeatureKey::SlimWaist => &[0.52, 0.64, 0.76],
        FeatureKey::Hips => &[0.86, 0.94],
        FeatureKey::ChestEnlarge | FeatureKey::ChestLift => &[0.22, 0.32, 0.42],
        FeatureKey::RightShoulder => &[0.06, 0.13],
        FeatureKey::BodyFluency => &[0.24, 0.38, 0.52, 0.66, 0.80, 0.94],
        FeatureKey::WaistLen => &[0.38, 0.50, 0.64, 0.78, 0.88],
        _ => &[0.12, 0.28, 0.44, 0.60, 0.78, 0.88],
    };
    let shoulder = feature == FeatureKey::RightShoulder;
    let mut sections: Vec<(f32, Section)> = Vec::new();
    let mut last_err = "insufficient unobstructed torso slices";
    for &t in ts {
        match torso_section(m, owner, mix(s, h, t), n, shoulder, t >= 0.75) {
            Ok(sec) => {
                if sections.last().is_some_and(|(_, prev)| {
                    (prev.width / sec.width).max(sec.width / prev.width) > 1.95
                }) {
                    last_err = "torso contour changes too abruptly; possible limb/occlusion";
                    continue;
                }
                sections.push((t, sec));
            }
            Err(err) => {
                last_err = err;
            }
        }
    }
    let min_slices = if feature == FeatureKey::BodyFluency { 3 } else { 2 };
    let target_span = (ts.last().copied().unwrap_or(0.0) - ts.first().copied().unwrap_or(0.0)).max(1e-4);
    let covered_span = sections
        .last()
        .zip(sections.first())
        .map_or(0.0, |(hi, lo)| hi.0 - lo.0);
    if sections.len() < min_slices || covered_span < target_span * 0.35 {
        return Err(last_err);
    }
    let is_length = matches!(feature, FeatureKey::WaistLen | FeatureKey::UpperBodyLen);
    let mut prev_right_shoulder_lift = 0.0_f32;
    let mut prev_right_shoulder_t = 0.0_f32;
    for (j, &(t, sec)) in sections.iter().enumerate() {
        match feature {
            FeatureKey::ChestLift => {
                for p in sec.ends {
                    points.push(variable(p, mul(down, -sec.width * 0.12)));
                }
                points.push(fixed(sec.c));
            }
            FeatureKey::RightShoulder => {
                let ramp = smoothstep_unit(0.0, 0.12, t);
                let dy = ((t - prev_right_shoulder_t) * length).max(0.0);
                // Keep lifted shoulder slices strictly below the fixed t=0.0 rail and previous slice.
                let lift = (sec.width * 0.12 * ramp)
                    .min(prev_right_shoulder_lift + 0.55 * dy)
                    .max(0.0);
                prev_right_shoulder_lift = lift;
                prev_right_shoulder_t = t;
                for p in sec.ends {
                    points.push(variable(p, mul(down, -lift)));
                }
                points.push(fixed(sec.c));
            }
            FeatureKey::BodyFluency => {
                // Smooth only measured contour deviations, bounded by measured width.
                if j == 0 || j + 1 == sections.len() {
                    rails(&mut points, sec);
                    continue;
                }
                for side in 0..2 {
                    let guide = mix(
                        sections[j - 1].1.ends[side],
                        sections[j + 1].1.ends[side],
                        0.5,
                    );
                    let offset = dot(sub(guide, sec.ends[side]), n)
                        .clamp(-sec.width * 0.15, sec.width * 0.15);
                    points.push(variable(sec.ends[side], mul(n, offset)));
                }
                points.push(fixed(sec.c));
            }
            _ if is_length => {
                let (top, peak) = if feature == FeatureKey::WaistLen {
                    (0.28, 0.64)
                } else {
                    (0.0, 0.44)
                };
                let weight = if t <= peak {
                    (t - top) / (peak - top)
                } else {
                    (1.0 - t) / (1.0 - peak)
                };
                let sign = if feature == FeatureKey::WaistLen {
                    1.0
                } else {
                    -1.0
                };
                let delta = mul(down, sign * length * 0.15 * weight.max(0.0));
                for p in [sec.ends[0], sec.c, sec.ends[1]] {
                    points.push(variable(p, delta));
                }
            }
            _ => width_points(
                &mut points,
                sec,
                matches!(feature, FeatureKey::ChestEnlarge | FeatureKey::Hips),
                0.15,
            ),
        }
    }
    // Local transverse rails close the support before pelvis/legs and neck/head.
    for t in if feature == FeatureKey::WaistLen {
        [0.28, 1.0]
    } else {
        [0.0, 1.0]
    } {
        rails(&mut points, torso_rail_section(m, owner, s, h, t, n)?);
    }
    Ok(points)
}
