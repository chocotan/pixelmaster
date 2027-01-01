//! Neck controls use forwarded face anchors and visible shoulder edges.

use super::{
    add, bounded_radius, dot, in_canvas, len, mix, mul, normal, normalize_cosine_overlaps,
    resolve_limb_class, scan_limb_half_edge, sub, unit, AnalyticOp, CosineControl, ForegroundBand,
    LimbProtection, LocalToneSemantic, ProtectFlags, SceneContext, KP_L_ELB, KP_L_HIP, KP_L_SH,
    KP_R_ELB, KP_R_HIP, KP_R_SH, P,
};
use crate::warp::neck_anchors::{estimate_neck_anchors_for_face, forward_anchors_with};
use anyhow::Result;

/// Swan Neck (`swan_neck`, `[0, 100]`).
pub(crate) fn build_swan_neck(
    ctx: &SceneContext<'_>,
    raw: f32,
    active_face: Option<usize>,
    mut forward: impl FnMut(P) -> Result<Option<P>>,
) -> Result<(Option<AnalyticOp>, bool, &'static str)> {
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for fi in 0..ctx.analysis.context.faces.len() {
        if active_face.is_some_and(|af| af != fi) {
            continue;
        }
        let Ok(raw_anc) = estimate_neck_anchors_for_face(ctx.analysis, fi) else {
            continue;
        };
        if raw_anc.overlap_blocked {
            continue;
        }
        let Some(anc) = forward_anchors_with(&raw_anc, &mut forward)? else {
            continue;
        };
        // Tight face-only headshots have no visible shoulder/trapezius slope to sculpt.
        if anc.frontal_jaw_w > 0.45 * ctx.sh {
            continue;
        }

        let down = anc.u_neck;
        let up_dir = mul(down, -1.0);
        let lat = anc.u_lat;
        let neck_w = (anc.half_w_top + anc.half_w_bot).max(12.0);
        if anc.neck_len < 0.10 * neck_w {
            continue;
        }

        let scene_pose = ctx
            .poses
            .iter()
            .filter(|p| p.face_index == Some(fi))
            .max_by_key(|p| {
                usize::from(p.kps_any[KP_L_SH].is_some())
                    + usize::from(p.kps_any[KP_R_SH].is_some())
                    + usize::from(p.mask.is_some())
            });

        // Pair each shoulder with its anatomical elbow BEFORE sorting into viewer-left (-lat)
        // and viewer-right (+lat) so mirrored or back-facing poses never cross shoulders or arms.
        let mut raw_pairs: [Option<(P, Option<P>)>; 2] = [None, None];
        if let Some(pose) = scene_pose {
            raw_pairs[0] = ctx
                .kp_near_canvas(pose, KP_L_SH, 0.12)
                .map(|sh| (sh, pose.kps_any[KP_L_ELB]));
            raw_pairs[1] = ctx
                .kp_near_canvas(pose, KP_R_SH, 0.12)
                .map(|sh| (sh, pose.kps_any[KP_R_ELB]));
        }
        if raw_pairs[0].is_none() && raw_pairs[1].is_none() {
            raw_pairs[0] = anc.shoulder_left.map(|sh| (sh, None));
            raw_pairs[1] = anc.shoulder_right.map(|sh| (sh, None));
        }

        let mut left_side: Option<(P, Option<P>)> = None;
        let mut right_side: Option<(P, Option<P>)> = None;
        let min_sh_offset = anc.half_w_bot + 0.25 * neck_w;
        match (raw_pairs[0], raw_pairs[1]) {
            (Some(a), Some(b)) => {
                let pa = dot(sub(a.0, anc.neck_bot_c), lat);
                let pb = dot(sub(b.0, anc.neck_bot_c), lat);
                let (cand_l, proj_l, cand_r, proj_r) = if pa <= pb {
                    (a, pa, b, pb)
                } else {
                    (b, pb, a, pa)
                };
                if proj_l < -min_sh_offset {
                    left_side = Some(cand_l);
                }
                if proj_r > min_sh_offset {
                    right_side = Some(cand_r);
                }
            }
            (Some(one), None) | (None, Some(one)) => {
                let p = dot(sub(one.0, anc.neck_bot_c), lat);
                if p < -min_sh_offset {
                    left_side = Some(one);
                } else if p > min_sh_offset {
                    right_side = Some(one);
                }
            }
            (None, None) => {}
        }

        if left_side.is_none() && right_side.is_none() {
            continue;
        }

        // Side-profile separation gate: when both shoulders and upper-arm masks are visible,
        // require shoulder span S >= M and |M/S - 1| >= 0.35 (rejects collapsed side profiles).
        let sh_span_both = left_side.zip(right_side).map(|(l, r)| len(sub(r.0, l.0)));
        if let Some(s_span) = sh_span_both {
            if s_span < 1.15 * neck_w {
                continue;
            }
            if let Some(pose) = scene_pose {
                if let Some(mask) = pose.mask {
                    let l_bone = pose.kps[KP_L_SH].zip(pose.kps[KP_L_ELB]);
                    let r_bone = pose.kps[KP_R_SH].zip(pose.kps[KP_R_ELB]);
                    let mut max_arm_w = 0.0_f32;
                    for (bone, other) in [(l_bone, r_bone), (r_bone, l_bone)] {
                        if let Some((a, b)) = bone {
                            if let (Some(cls), Some(u_b)) = (
                                resolve_limb_class(mask, a, b, [1, 3], other),
                                unit(sub(b, a)),
                            ) {
                                let mid = mix(a, b, 0.35);
                                let n = normal(u_b);
                                let scan_lim = bounded_radius(len(sub(b, a)) * 0.75, 16.0, s_span * 0.85);
                                if let (Some(ep), Some(en)) = (
                                    scan_limb_half_edge(mask, mid, n, cls, scan_lim, ctx.sw, ctx.sh),
                                    scan_limb_half_edge(
                                        mask,
                                        mid,
                                        mul(n, -1.0),
                                        cls,
                                        scan_lim,
                                        ctx.sw,
                                        ctx.sh,
                                    ),
                                ) {
                                    max_arm_w = max_arm_w.max(len(sub(ep, en)));
                                }
                            }
                        }
                    }
                    if max_arm_w > 0.0
                        && (s_span < max_arm_w || (max_arm_w / s_span - 1.0).abs() < 0.35)
                    {
                        continue;
                    }
                }
            }
        }

        // Torso axis for the 120-degree raised-arm ceiling gate and sternal-notch anchor K8.
        let (sh_mid, torso_down, sh_w_est) = match (left_side, right_side) {
            (Some(l), Some(r)) => {
                let sm = mix(l.0, r.0, 0.5);
                let sw_est = len(sub(r.0, l.0)).max(neck_w * 1.8);
                let td = scene_pose
                    .and_then(|p| p.kps[KP_L_HIP].zip(p.kps[KP_R_HIP]))
                    .and_then(|(lh, rh)| unit(sub(mix(lh, rh, 0.5), sm)))
                    .filter(|&u| dot(u, down) > 0.5)
                    .unwrap_or(down);
                (sm, td, sw_est)
            }
            (Some(one), None) | (None, Some(one)) => {
                let half_est = dot(sub(one.0, anc.neck_bot_c), lat).abs().max(neck_w * 0.9);
                (
                    add(anc.neck_bot_c, mul(down, anc.neck_len * 0.45)),
                    down,
                    2.0 * half_est,
                )
            }
            (None, None) => continue,
        };
        // Sternal chest reference K8 sits below shoulder midpoint along torso axis so u(K8 - P2)
        // pulls the bulky upper trapezius ridge cleanly down-and-inward (~57-62 deg below horizontal).
        let k8 = add(sh_mid, mul(torso_down, 0.32 * sh_w_est));

        // Semantic bank lookup scoped to this person's slot for clean upper-trapezius ridge marching.
        let owner_slot = scene_pose.and_then(|p| p.slot).or_else(|| {
            ctx.bank.and_then(|bank| {
                ctx.analysis
                    .slot_faces()
                    .iter()
                    .take(bank.slots())
                    .position(|&sfi| sfi >= 0 && sfi as usize == fi)
            })
        });
        let pw = ctx.analysis.proxy_width as usize;
        let ph = ctx.analysis.proxy_height as usize;
        let sample_slot_sem = |q: P, sem: usize, own_only: bool| -> u8 {
            let Some(bank) = ctx.bank else {
                return 0;
            };
            if !in_canvas(q, ctx.sw, ctx.sh) || pw <= 1 || ph <= 1 {
                return 0;
            }
            let x = ((q[0] * (pw - 1) as f32 / (ctx.sw - 1.0).max(1.0)).round() as isize)
                .clamp(0, pw as isize - 1) as usize;
            let y = ((q[1] * (ph - 1) as f32 / (ctx.sh - 1.0).max(1.0)).round() as isize)
                .clamp(0, ph as isize - 1) as usize;
            let cell = y * pw + x;
            if own_only {
                if let Some(slot) = owner_slot {
                    if slot < bank.slots() {
                        return bank.slot(cell, slot)[sem];
                    }
                }
            }
            (0..bank.slots())
                .map(|sl| bank.slot(cell, sl)[sem])
                .max()
                .unwrap_or(0)
        };
        let is_shoulder_body = |q: P| -> bool {
            in_canvas(q, ctx.sw, ctx.sh)
                && sample_slot_sem(q, LocalToneSemantic::WholePerson as usize, true) >= 128
                && sample_slot_sem(q, LocalToneSemantic::Hair as usize, false) < 128
                && sample_slot_sem(q, LocalToneSemantic::AllFace as usize, false) < 128
        };
        let is_clean_bg = |q: P| -> bool {
            in_canvas(q, ctx.sw, ctx.sh)
                && sample_slot_sem(q, LocalToneSemantic::WholePerson as usize, true) < 96
                && sample_slot_sem(q, LocalToneSemantic::Hair as usize, false) < 64
                && sample_slot_sem(q, LocalToneSemantic::AllFace as usize, false) < 64
        };

        // March upward from a seed along the neck-to-shoulder line to locate the true unoccluded
        // upper trapezius / shoulder ridge silhouette (explicitly rejecting hair/face occlusion).
        let min_down_from_top = 0.42 * anc.neck_len;
        let probe_trapezius_ridge = |seed: P, span: f32| -> Option<P> {
            ctx.bank?;
            if !in_canvas(seed, ctx.sw, ctx.sh) {
                return None;
            }
            let step = ctx.step.max(1.0);
            let mut start_pt = None;
            if is_shoulder_body(seed) {
                start_pt = Some(seed);
            } else {
                let max_down = (0.22 * span).max(step * 2.0);
                let n_down = (max_down / step).ceil().clamp(2.0, 64.0) as usize;
                for j in 1..=n_down {
                    let q = add(seed, mul(down, j as f32 * step));
                    if is_shoulder_body(q) {
                        start_pt = Some(q);
                        break;
                    }
                }
            }
            let start = start_pt?;
            let headroom = (dot(sub(start, anc.neck_top_c), down) - min_down_from_top).max(0.0);
            let max_up = headroom.min(0.55 * span);
            if max_up < step {
                return None;
            }
            let edge = ctx.march_edge(start, up_dir, max_up, step, is_shoulder_body)?;
            if dot(sub(edge, anc.neck_top_c), down) < min_down_from_top {
                return None;
            }
            if dot(sub(edge, seed), down) > 0.20 * span {
                return None;
            }
            let above1 = add(edge, mul(up_dir, 1.5 * step));
            let above2 = add(edge, mul(up_dir, 3.0 * step));
            (is_clean_bg(above1) || is_clean_bg(above2)).then_some(edge)
        };

        let mut person_controls = Vec::new();
        let side_specs = [
            (anc.kp1, mul(lat, -1.0), left_side, anc.left_valid),
            (anc.kp20, lat, right_side, anc.right_valid),
        ];

        for (corner, out_dir, side_opt, side_valid) in side_specs {
            if !side_valid {
                continue;
            }
            let Some((sh, elb_opt)) = side_opt else {
                continue;
            };
            let lat_span = dot(sub(sh, corner), out_dir);
            if lat_span < 0.30 * neck_w {
                continue;
            }
            // 120-degree arm/shoulder angle ceiling gate: suppress when arm is raised above 120 deg
            // from the downward torso axis (cos(120 deg) = -0.5).
            if let Some(elb) = elb_opt {
                if len(sub(elb, sh)) >= 0.25 * neck_w {
                    if let Some(u_arm) = unit(sub(elb, sh)) {
                        if dot(u_arm, torso_down) < -0.5 {
                            continue;
                        }
                    }
                }
            }

            let span = len(sub(sh, corner)).max(neck_w * 0.55);
            let t2 = 0.30_f32;
            let t3 = 0.62_f32;
            let seed2 = mix(corner, sh, t2);
            let seed3 = mix(corner, sh, t3);

            let hit2 = probe_trapezius_ridge(seed2, span);
            let hit3 = probe_trapezius_ridge(seed3, span);

            // Anatomical shoulder ridge fallback sits ~0.22*span above humeral joint `sh`,
            // clamped strictly below mid-neck so it never climbs toward the jawline.
            let raw_sh_ridge = add(sh, mul(up_dir, 0.22 * span));
            let sh_ridge_down = dot(sub(raw_sh_ridge, anc.neck_top_c), down).max(0.65 * anc.neck_len);
            let sh_ridge = add(
                anc.neck_top_c,
                add(
                    mul(down, sh_ridge_down),
                    mul(out_dir, dot(sub(raw_sh_ridge, anc.neck_top_c), out_dir)),
                ),
            );

            let (p2, p3) = match (hit2, hit3) {
                (Some(e2), Some(e3)) => (e2, e3),
                (None, Some(e3)) => {
                    // Outer trapezius ridge confirmed, inner slope occluded by hair/collar:
                    // interpolate cleanly along the upper ridge from neck corner to confirmed P3.
                    let interp = mix(corner, e3, t2 / t3);
                    (add(interp, mul(up_dir, 0.03 * span)), e3)
                }
                (Some(e2), None) => {
                    let frac = (t3 - t2) / (1.0 - t2);
                    (e2, mix(e2, sh_ridge, frac))
                }
                (None, None) => (
                    add(mix(corner, sh_ridge, t2), mul(up_dir, 0.03 * span)),
                    mix(corner, sh_ridge, t3),
                ),
            };

            if !in_canvas(p2, ctx.sw, ctx.sh) || p2[1] > ctx.sh * 0.985 {
                continue;
            }
            let l_ab = len(sub(p3, p2));
            if l_ab < 6.0 {
                continue;
            }
            let Some(pull_dir) = unit(sub(k8, p2)) else {
                continue;
            };
            // Pull must have a genuine downward-and-inward trapezius-slimming component.
            if dot(pull_dir, down) < 0.25 || dot(pull_dir, out_dir) > -0.10 {
                continue;
            }

            avail = true;
            if s < 1e-4 {
                continue;
            }

            // Cap inner kernel radius strictly shy of the throat centerline so collar V-neck,
            // necklaces, bows, and center chest straps remain completely undisturbed.
            let lat_from_center = dot(sub(p2, anc.neck_bot_c), out_dir).max(anc.half_w_bot);
            let max_r2_center = (lat_from_center * 0.92).max(12.0);
            let r2 = bounded_radius((1.5 * l_ab).min(max_r2_center), 14.0, ctx.sw.min(ctx.sh) * 0.14);
            let r3 = bounded_radius(l_ab, 12.0, ctx.sw.min(ctx.sh) * 0.10);
            let shift2 = (0.34 * l_ab * s).min(0.32 * r2);
            // Combined with P2's 0.25 cosine overlap at P3 (after overlap normalization), 0.58*shift2
            // delivers ~0.71*shift2 net drop at P3, leveling sloped trapezius cleanly without a scoop.
            let shift3 = (0.58 * shift2).min(0.30 * r3);

            for (anchor, radius, shift) in [(p2, r2, shift2), (p3, r3, shift3)] {
                if !in_canvas(anchor, ctx.sw, ctx.sh) {
                    continue;
                }
                if let Some(ctrl) = CosineControl::new(
                    anchor,
                    pull_dir,
                    radius,
                    shift,
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::Hands,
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
        "smooth meshless trapezius swan-neck warp"
    } else {
        "requires visible shoulder/trapezius anchors"
    };
    Ok((op, avail, reason))
}
