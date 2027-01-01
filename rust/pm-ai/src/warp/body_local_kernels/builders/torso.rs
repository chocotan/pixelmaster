//! Hip contours, torso silhouette smoothing and vertical torso stretches.

use super::super::kernels::VerticalTorsoStretch;
use super::{
    add, bounded_radius, dot, in_canvas, len, mix, mul, normalize_cosine_overlaps, sub, AnalyticOp,
    BodyProtectMasks, CosineControl, ForegroundBand, LimbProtection, ProtectFlags, SceneContext,
    KP_CONF, KP_L_ELB, KP_L_HIP, KP_L_SH, KP_NOSE, KP_R_ELB, KP_R_HIP, KP_R_SH, P,
};

/// Hips / Buttock Enhance (`hips`, `[0, 100]`, 2-round self-refresh cosine).
pub(crate) fn build_hips(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut round1 = Vec::new();
    let mut round2 = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        if !in_canvas(hip_mid, ctx.sw, ctx.sh) {
            continue;
        }
        // Greater trochanter sits slightly below hip joint midpoint.
        let trochanter_c = add(hip_mid, mul(down, 0.08 * torso_len));
        let hip_scan_c = if in_canvas(trochanter_c, ctx.sw, ctx.sh) {
            trochanter_c
        } else {
            hip_mid
        };
        let max_scan = (sh_w * 1.15).max(torso_len * 0.75);
        // Treat arm/hand classes (1..=6) as Outside so hanging wrists beside the hips
        // never create triangular wing artifacts or block the true hip contour.
        let is_torso_or_hip = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let hip_l = ctx.march_edge(hip_scan_c, mul(lat, -1.0), max_scan, ctx.step, is_torso_or_hip);
        let hip_r = ctx.march_edge(hip_scan_c, lat, max_scan, ctx.step, is_torso_or_hip);
        let (Some(hl), Some(hr)) = (hip_l, hip_r) else {
            continue;
        };
        let hip_span = len(sub(hr, hl));
        if hip_span < 12.0 {
            continue;
        }
        avail = true;
        if s < 1e-4 {
            continue;
        }

        // Round 1: wide, smooth ±25° outward-downward rounding at left & right hip curves.
        let cos25 = (25.0_f32).to_radians().cos();
        let sin25 = (25.0_f32).to_radians().sin();
        let radius_hip = bounded_radius(0.58 * hip_span, 24.0, ctx.sw.min(ctx.sh) * 0.25);
        let shift_hip = 0.095 * hip_span * s;
        for (edge, out_lat) in [(hl, mul(lat, -1.0)), (hr, lat)] {
            let dir = add(mul(out_lat, cos25), mul(down, sin25));
            if let Some(ctrl) = CosineControl::new(
                edge,
                dir,
                radius_hip,
                shift_hip,
                ProtectFlags {
                    face: true,
                    limbs: LimbProtection::ArmsAndHands,
                    foreground: ForegroundBand::Wide,
                },
            ) {
                round1.push(ctrl);
            }
        }

        // Round 2: subtle complementary waist tuck to preserve natural hourglass silhouette.
        let waist_c = mix(sh_mid, hip_mid, 0.65);
        if in_canvas(waist_c, ctx.sw, ctx.sh) {
            let wl = ctx.march_edge(waist_c, mul(lat, -1.0), max_scan, ctx.step, is_torso_or_hip);
            let wr = ctx.march_edge(waist_c, lat, max_scan, ctx.step, is_torso_or_hip);
            if let (Some(wl), Some(wr)) = (wl, wr) {
                let waist_span = len(sub(wr, wl)).max(12.0);
                let radius_w = bounded_radius(0.42 * waist_span, 18.0, ctx.sw.min(ctx.sh) * 0.18);
                let shift_w = 0.032 * waist_span * s;
                for (edge, in_lat) in [(wl, lat), (wr, mul(lat, -1.0))] {
                    if let Some(ctrl) = CosineControl::new(
                        edge,
                        in_lat,
                        radius_w,
                        shift_w,
                        ProtectFlags {
                            face: true,
                            limbs: LimbProtection::ArmsAndHands,
                            foreground: ForegroundBand::Tight,
                        },
                    ) {
                        round2.push(ctrl);
                    }
                }
            }
        }
    }

    let op = if !round1.is_empty() {
        let rounds = if round2.is_empty() {
            vec![round1]
        } else {
            vec![round1, round2]
        };
        AnalyticOp::cosine_self_refresh(rounds)
    } else {
        None
    };
    let reason = if avail {
        "smooth 2-round self-refresh hip rounding warp"
    } else {
        "requires visible hips and torso mask"
    };
    (op, avail, reason)
}

/// Body Fluency (`body_fluency`, `[0, 100]`, anatomical contour fairing).
pub(crate) fn build_body_fluency(
    ctx: &SceneContext<'_>,
    raw: f32,
    masks: &BodyProtectMasks,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        let is_torso = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let max_scan = (sh_w * 1.15).max(torso_len * 0.75);
        let ts = [0.22_f32, 0.36, 0.50, 0.64, 0.78, 0.92];
        let left_out = mul(lat, -1.0);
        let right_out = lat;
        let mut left_pts: Vec<(usize, P, P)> = Vec::new();
        let mut right_pts: Vec<(usize, P, P)> = Vec::new();
        for (idx, &t) in ts.iter().enumerate() {
            let c = mix(sh_mid, hip_mid, t);
            if !in_canvas(c, ctx.sw, ctx.sh) {
                continue;
            }
            if let Some(el) = ctx.march_edge(c, left_out, max_scan, ctx.step, is_torso) {
                if ctx.is_unoccluded_bg_edge(pose, el, left_out, ctx.step)
                    && masks.arm_hand_at(el[0], el[1]) < 0.05
                {
                    left_pts.push((idx, c, el));
                }
            }
            if let Some(er) = ctx.march_edge(c, right_out, max_scan, ctx.step, is_torso) {
                if ctx.is_unoccluded_bg_edge(pose, er, right_out, ctx.step)
                    && masks.arm_hand_at(er[0], er[1]) < 0.05
                {
                    right_pts.push((idx, c, er));
                }
            }
        }
        let mut person_controls = Vec::new();
        for (pts, in_sign) in [(&left_pts, 1.0_f32), (&right_pts, -1.0_f32)] {
            if pts.len() < 3 {
                continue;
            }
            // Smooth each interior silhouette point toward a gentle anatomical fairing envelope
            // ONLY across strictly contiguous unoccluded slices (never bridging across an occluded
            // arm/hand gap), clamping outward/negative fairing strictly to >= 0 so concavities
            // never inflate into adjacent arms.
            let lat_in = mul(lat, in_sign);
            let out_dir = mul(lat_in, -1.0);
            for j in 1..pts.len() - 1 {
                if pts[j].0 != pts[j - 1].0 + 1 || pts[j + 1].0 != pts[j].0 + 1 {
                    continue;
                }
                let (slice_idx, c, p) = pts[j];
                if masks.arm_hand_at(p[0], p[1]) >= 0.05 {
                    continue;
                }
                avail = true;
                if s < 1e-4 {
                    continue;
                }
                let prev = pts[j - 1].2;
                let next = pts[j + 1].2;
                let smooth_guide = mix(prev, next, 0.5);
                let half_w = len(sub(p, c)).max(8.0);
                // Signed lateral deviation relative to neighbor chord (positive = inward).
                let dev = dot(sub(smooth_guide, p), lat_in);
                // Add a gentle posture-fairing inward tuck at mid-torso if silhouette bulges.
                let grace = if (2..=4).contains(&slice_idx) {
                    0.045 * half_w
                } else {
                    0.0
                };
                // Strictly inward-only fairing: never inflate concavities outward into arms.
                let shift = (dev * 0.85 + grace).clamp(0.0, 0.12 * half_w) * s;
                if shift <= 1e-4 {
                    continue;
                }
                let mut radius = bounded_radius(half_w * 0.72, 16.0, ctx.sw.min(ctx.sh) * 0.12);
                // Cap radius against nearby arm/hand seams or adjacent people along outward and
                // vertical probes so kernel support reaches zero before touching an arm.
                let probe_step = ctx.step.max(2.0);
                // These are perpendicular unit directions, not source-pixel
                // segments. The 1.5 px minimum in unit() rejects both diagonals.
                let diagonal = |slope: f32| {
                    mul(add(out_dir, mul(down, slope)), slope.hypot(1.0).recip())
                };
                let rays = [
                    (out_dir, true),
                    (diagonal(-0.45), true),
                    (diagonal(0.45), true),
                    (down, false),
                    (mul(down, -1.0), false),
                ];
                let mut min_hazard = radius;
                for (dir, check_other_person) in rays {
                    let mut d = probe_step;
                    while d < min_hazard {
                        let q = add(p, mul(dir, d));
                        if !in_canvas(q, ctx.sw, ctx.sh) {
                            break;
                        }
                        let hit_arm =
                            masks.arm_hand_at(q[0], q[1]) >= 0.10 || ctx.is_any_arm_or_hand(q);
                        let hit_other = check_other_person && ctx.is_any_person(q);
                        if hit_arm || hit_other {
                            min_hazard = min_hazard.min(d * 0.85);
                            break;
                        }
                        d += probe_step;
                    }
                }
                radius = radius.min(min_hazard);
                if let Some(slot) = pose.slot {
                    radius = masks.limit_radius_to_owner(slot, p, radius);
                }
                if radius < 10.0 {
                    continue;
                }
                if let Some(ctrl) = CosineControl::new(
                    p,
                    lat_in,
                    radius,
                    shift,
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::ArmsAndHands,
                        foreground: ForegroundBand::Tight,
                    },
                ) {
                    person_controls.push(ctrl);
                }
            }
        }
        normalize_cosine_overlaps(&mut person_controls);
        controls.extend(person_controls);
    }

    let op = AnalyticOp::cosine_additive(controls);
    let reason = if avail {
        "smooth anatomical contour fairing warp"
    } else {
        "requires visible torso silhouette"
    };
    (op, avail, reason)
}

/// Coherent Vertical Torso Lengthening (`upper_body_len` & `waist_len`).
pub(crate) fn build_vertical_torso(
    ctx: &SceneContext<'_>,
    raw: f32,
    is_waist: bool,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    if ctx.poses.is_empty() {
        return (None, false, "requires at least one detected subject");
    }

    let s = (raw / 100.0).clamp(-1.0, 1.0);
    let (base_frac, stretch_top_t, stretch_bot_t) = if is_waist {
        (0.105_f32, 0.50_f32, 0.98_f32)
    } else {
        (0.135_f32, 0.34_f32, 1.00_f32)
    };

    let mut avail = false;
    let mut last_skip_reason = "requires reliable shoulders and hips";
    let mut stretches: Vec<VerticalTorsoStretch> = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            last_skip_reason = "requires reliable shoulders and hips";
            continue;
        };
        if !in_canvas(hip_mid, ctx.sw, ctx.sh) {
            last_skip_reason = "hips must be inside frame";
            continue;
        }

        // Close-up head-ratio gate (`head_h / H <= 0.36`).
        let mut head_top_y = pose.kps[KP_NOSE]
            .map(|n| n[1] - 0.32 * torso_len)
            .unwrap_or_else(|| sh_mid[1] - 0.65 * torso_len);
        if let Some(fi) = pose.face_index {
            if let Some(face) = ctx.analysis.context.faces.get(fi) {
                let fh = (face.bbox[3] - face.bbox[1]).abs();
                if fh / ctx.sh > 0.36 {
                    last_skip_reason = "subject head ratio exceeds close-up limit";
                    continue;
                }
                head_top_y = head_top_y.min(face.bbox[1] - 0.55 * fh);
            }
        }
        let head_top_y = head_top_y.clamp(0.0, sh_mid[1].max(0.0));

        avail = true;
        if s.abs() < 1e-4 {
            continue;
        }

        // Headroom guard when lifting upward so crown is never clipped off the top of the frame.
        let top_margin = head_top_y.max(0.0);
        let headroom_atten = if s > 0.0 {
            (top_margin / (0.08 * ctx.sh).max(1.0)).clamp(0.25, 1.0)
        } else {
            1.0
        };

        // Both `upper_body_len` and `waist_len` lift UPWARD for positive values (`+100` = longer!)
        // and shorten DOWNWARD for negative values (`-100` = shorter!).
        // `upper_body_len` stretches across `[0.34 .. 1.0]` with ~13.5% torso lift;
        // `waist_len` stretches more locally across the waist `[0.50 .. 0.98]` with ~10.5% lift.
        let mut lift_px = torso_len * base_frac * s * headroom_atten;
        if s > 0.0 && top_margin > 2.0 {
            lift_px = lift_px.min(top_margin * 0.72);
        }
        if lift_px.abs() < 0.5 {
            last_skip_reason = "insufficient top headroom for upward lift";
            continue;
        }

        // Measure person half-width across shoulders/arms so the entire upper body + head lifts rigidly.
        let head_span_px = (sh_mid[1] - head_top_y).max(0.55 * torso_len);
        let head_top_t = (head_span_px / torso_len).clamp(0.55, 1.45);
        let crown_fade_t = 0.42_f32;
        let person_w = (pose.bbox[2] - pose.bbox[0]).abs().max(sh_w * 1.4);
        let base_inner = (0.52 * person_w).clamp(0.75 * sh_w, 1.45 * sh_w);
        let base_pad = bounded_radius(0.45 * sh_w, 24.0, ctx.sw * 0.22);

        // Clip lateral envelope independently on `-lat` (left) and `+lat` (right) against all
        // neighboring poses in the scene so multi-person group portraits and `active_face`
        // selection never distort neighboring subjects.
        let mut limit_neg = base_inner + base_pad;
        let mut limit_pos = base_inner + base_pad;
        let my_top_t = -(head_top_t + crown_fade_t);
        let my_bot_t = stretch_bot_t;
        for (other_idx, other) in ctx.analysis.context.poses.iter().enumerate() {
            if other_idx == pose.pose_index || !other.score.is_finite() || other.score < KP_CONF {
                continue;
            }
            // Project other subject's bbox and reliable upper-body keypoints into our torso frame.
            let mut o_min_lat = f32::INFINITY;
            let mut o_max_lat = f32::NEG_INFINITY;
            let mut o_min_t = f32::INFINITY;
            let mut o_max_t = f32::NEG_INFINITY;
            let mut has_upper = false;
            for &ki in &[KP_NOSE, KP_L_SH, KP_R_SH, KP_L_ELB, KP_R_ELB, KP_L_HIP, KP_R_HIP] {
                let kp = other.keypoints[ki];
                if kp[0].is_finite() && kp[1].is_finite() && kp[2].is_finite() && kp[2] >= KP_CONF {
                    let rel = sub([kp[0], kp[1]], sh_mid);
                    let ol = dot(rel, lat);
                    let ot = dot(rel, down) / torso_len;
                    o_min_lat = o_min_lat.min(ol);
                    o_max_lat = o_max_lat.max(ol);
                    o_min_t = o_min_t.min(ot);
                    o_max_t = o_max_t.max(ot);
                    has_upper = true;
                }
            }
            if !has_upper && other.bbox.iter().all(|v| v.is_finite()) {
                for corner in [
                    [other.bbox[0], other.bbox[1]],
                    [other.bbox[2], other.bbox[1]],
                    [other.bbox[0], other.bbox[3]],
                    [other.bbox[2], other.bbox[3]],
                ] {
                    let rel = sub(corner, sh_mid);
                    let ol = dot(rel, lat);
                    let ot = dot(rel, down) / torso_len;
                    o_min_lat = o_min_lat.min(ol);
                    o_max_lat = o_max_lat.max(ol);
                    o_min_t = o_min_t.min(ot);
                    o_max_t = o_max_t.max(ot);
                }
            }
            if !o_min_lat.is_finite() || !o_max_lat.is_finite() {
                continue;
            }
            // Skip neighbors that do not vertically overlap our head+torso band.
            if o_max_t < my_top_t - 0.25 || o_min_t > my_bot_t + 0.25 {
                continue;
            }
            let o_center_lat = 0.5 * (o_min_lat + o_max_lat);
            if o_center_lat > 0.25 * sh_w {
                // Neighbor sits on our `+lat` side: keep total support strictly clear of neighbor's
                // near torso/shoulder edge (falling back to Voronoi midpoint if bboxes touch).
                let safe_edge = o_min_lat.min(o_center_lat * 0.72).max(o_center_lat * 0.45);
                limit_pos = limit_pos.min(safe_edge.max(0.35 * sh_w));
            } else if o_center_lat < -0.25 * sh_w {
                let safe_edge = (-o_max_lat).min((-o_center_lat) * 0.72).max((-o_center_lat) * 0.45);
                limit_neg = limit_neg.min(safe_edge.max(0.35 * sh_w));
            }
        }

        let split_side = |limit: f32| -> (f32, f32) {
            if limit >= base_inner + base_pad {
                (base_inner, base_pad)
            } else {
                let pad = base_pad.min(limit * 0.38).max(8.0).min(limit * 0.5);
                let inner = (limit - pad).max(0.0).min(base_inner);
                (inner, pad)
            }
        };
        let (lateral_inner_neg, lateral_pad_neg) = split_side(limit_neg);
        let (lateral_inner_pos, lateral_pad_pos) = split_side(limit_pos);

        // Conservative axis-aligned bounding box.
        let top_ext = add(sh_mid, mul(down, -(head_top_t + crown_fade_t) * torso_len));
        let bot_ext = add(sh_mid, mul(down, stretch_bot_t * torso_len));
        let span_neg = lateral_inner_neg + lateral_pad_neg;
        let span_pos = lateral_inner_pos + lateral_pad_pos;
        let corners = [
            add(top_ext, mul(lat, -span_neg)),
            add(top_ext, mul(lat, span_pos)),
            add(bot_ext, mul(lat, -span_neg)),
            add(bot_ext, mul(lat, span_pos)),
        ];
        let mut bounds = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for c in corners {
            bounds[0] = bounds[0].min(c[0]);
            bounds[1] = bounds[1].min(c[1]);
            bounds[2] = bounds[2].max(c[0]);
            bounds[3] = bounds[3].max(c[1]);
        }

        stretches.push(VerticalTorsoStretch {
            shoulder_mid: sh_mid,
            down,
            lat,
            torso_len,
            lift_px,
            stretch_top_t,
            stretch_bot_t,
            head_top_t,
            crown_fade_t,
            lateral_inner_neg,
            lateral_inner_pos,
            lateral_pad_neg,
            lateral_pad_pos,
            owner_slot: pose.slot,
            bounds,
            substeps: 1,
        });
    }

    if stretches.is_empty() {
        let reason = if avail && s.abs() < 1e-4 {
            "available for coherent upward torso lengthening"
        } else {
            last_skip_reason
        };
        return (None, avail, reason);
    }

    (
        Some(AnalyticOp::VerticalTorso(stretches)),
        true,
        if is_waist {
            "coherent upward waist-lengthening stretch"
        } else {
            "coherent upward upper-body lengthening stretch"
        },
    )
}
