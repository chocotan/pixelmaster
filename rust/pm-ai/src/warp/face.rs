use super::*;

/// Collect Mode B (`EyeRefine_Liquid` / `Local_Warp`) analytic ops for overall scale
/// (`face_small`) and inner organs (`nose`, `mouth`, `eye`). Contour reshaping
/// (`face_slim`, `v_face`, `chin_len`, `chin_sharp`) runs via Rigid MLS Mode A
/// (`collect_mls_contour_pairs`) so cheeks slim smoothly without pinch craters.
fn collect_pixcake_ops(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Vec<WarpOp> {
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let iod = frame.iod;
    let bw = frame.bw;
    let fh = frame.fh;
    let mut ops = Vec::with_capacity(12);

    let push_op = |ops: &mut Vec<WarpOp>, op: WarpOp| {
        ops.push(op);
    };

    // 1. Global `face_small`: gentle wide scale with soft inner feature preservation.
    let small_t = (p.face_small / 100.0).clamp(-1.0, 1.0);
    if small_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.face_center,
                rx: 0.85 * bw,
                ry: 0.80 * fh,
                dx_or_strength: -small_t * 0.105,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SOFT_65,
            },
        );
    }

    // 2. Nose size & alar slimming (`nose_size`).
    let nose_t = (p.nose_size / 100.0).clamp(-1.0, 1.0);
    if nose_t.abs() > 1e-4 {
        let protect = PROTECT_EYES | PROTECT_MOUTH;
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.nose_center,
                rx: 0.92 * frame.nose_w,
                ry: 0.62 * frame.nose_h,
                dx_or_strength: nose_t * 0.14,
                dy: 0.0,
                protect_mask: protect,
            },
        );
        let alar_shift = -nose_t * 0.075 * frame.nose_w;
        let dl = mul(ex, alar_shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[77],
                rx: 0.65 * frame.nose_w,
                ry: 0.48 * frame.nose_w,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: protect,
            },
        );
        let dr = mul(ex, -alar_shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[83],
                rx: 0.65 * frame.nose_w,
                ry: 0.48 * frame.nose_w,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: protect,
            },
        );
    }

    // 7. Mouth size & width (`mouth_size`, `mouth_width`).
    let m_size_t = (p.mouth_size / 100.0).clamp(-1.0, 1.0);
    if m_size_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.mouth_center,
                rx: 1.45 * frame.mouth_half_w,
                ry: (2.10 * frame.mouth_half_h).max(0.65 * frame.mouth_half_w),
                dx_or_strength: m_size_t * 0.16,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            },
        );
    }
    let m_width_t = (p.mouth_width / 100.0).clamp(-1.0, 1.0);
    if m_width_t.abs() > 1e-4 {
        let shift = m_width_t * 0.14 * frame.mouth_half_w;
        let rx_m = 0.85 * frame.mouth_half_w;
        let ry_m = (1.50 * frame.mouth_half_h).max(0.55 * frame.mouth_half_w);
        let dl = mul(ex, -shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[52],
                rx: rx_m,
                ry: ry_m,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            },
        );
        let dr = mul(ex, shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[61],
                rx: rx_m,
                ry: ry_m,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            },
        );
    }

    // 8. Eye distance (`eye_dist`): move eyeball & lids smoothly before eye magnification.
    let ed_t = (p.eye_dist / 100.0).clamp(-1.0, 1.0);
    if ed_t.abs() > 1e-4 {
        let shift = ed_t * 0.055 * iod;
        let dl = mul(ex, -shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: frame.le,
                rx: 0.48 * iod,
                ry: 0.38 * iod,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );
        let dr = mul(ex, shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: frame.re,
                rx: 0.48 * iod,
                ry: 0.38 * iod,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );
    }

    // 9. Eye enlargement (`eye_size`, `EyeRefine_Liquid.frag`) centered on original pupils.
    let es_t = (p.eye_size / 100.0).clamp(-1.0, 1.0);
    if es_t.abs() > 1e-4 {
        let l_hw = 0.5 * len(sub(lm[39], lm[35]));
        let l_brow = mean_pts(lm, &[44, 45]);
        let l_gap = dot(sub(frame.le, l_brow), ey).max(0.5 * l_hw);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.le,
                rx: (1.50 * l_hw).clamp(0.24 * iod, 0.44 * iod),
                ry: (1.18 * l_hw).min(1.02 * l_gap).clamp(0.18 * iod, 0.36 * iod),
                dx_or_strength: es_t * 0.16,
                dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );

        let r_hw = 0.5 * len(sub(lm[93], lm[89]));
        let r_brow = mean_pts(lm, &[98, 99]);
        let r_gap = dot(sub(frame.re, r_brow), ey).max(0.5 * r_hw);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.re,
                rx: (1.50 * r_hw).clamp(0.24 * iod, 0.44 * iod),
                ry: (1.18 * r_hw).min(1.02 * r_gap).clamp(0.18 * iod, 0.36 * iod),
                dx_or_strength: es_t * 0.16,
                dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );
    }

    // 10. Extended Eye Geometry: width, height, tilt, inner/outer corner, lower lid drop.
    let ew_t = (p.eye_width / 100.0).clamp(-1.0, 1.0);
    if ew_t.abs() > 1e-4 {
        let l_hw = (0.5 * len(sub(lm[39], lm[35]))).max(0.16 * iod);
        let r_hw = (0.5 * len(sub(lm[93], lm[89]))).max(0.16 * iod);
        let sh_l = ew_t * 0.14 * l_hw;
        let sh_r = ew_t * 0.14 * r_hw;
        for (pt, dir, hw) in [
            (lm[35], mul(ex, -sh_l), l_hw),
            (lm[39], mul(ex, sh_l), l_hw),
            (lm[89], mul(ex, -sh_r), r_hw),
            (lm[93], mul(ex, sh_r), r_hw),
        ] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.95 * hw, ry: 0.85 * hw,
                dx_or_strength: dir[0], dy: dir[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eh_t = (p.eye_height / 100.0).clamp(-1.0, 1.0);
    if eh_t.abs() > 1e-4 {
        let sh = eh_t * 0.048 * iod;
        for (pt, sign) in [(lm[40], -1.0f32), (lm[33], 1.0), (lm[94], -1.0), (lm[87], 1.0)] {
            let d = mul(ey, sign * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.30 * iod, ry: 0.22 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let et_t = (p.eye_tilt / 100.0).clamp(-1.0, 1.0);
    if et_t.abs() > 1e-4 {
        let sh = et_t * 0.055 * iod;
        for (pt, sign) in [(lm[35], -1.0f32), (lm[39], 0.55), (lm[89], 0.55), (lm[93], -1.0)] {
            let d = mul(ey, sign * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.28 * iod, ry: 0.26 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eci_t = (p.eye_corner_in / 100.0).clamp(0.0, 1.0);
    if eci_t > 1e-4 {
        let sh = eci_t * 0.045 * iod;
        for (pt, sx) in [(lm[39], 1.0f32), (lm[89], -1.0)] {
            let d = add2(mul(ex, sx * sh), mul(ey, 0.20 * sh));
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.22 * iod, ry: 0.18 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eco_t = (p.eye_corner_out / 100.0).clamp(0.0, 1.0);
    if eco_t > 1e-4 {
        let sh = eco_t * 0.050 * iod;
        for (pt, sx) in [(lm[35], -1.0f32), (lm[93], 1.0)] {
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.25 * iod, ry: 0.20 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eld_t = (p.eye_lid_down / 100.0).clamp(0.0, 1.0);
    if eld_t > 1e-4 {
        let sh = eld_t * 0.045 * iod;
        let l_out_lid = mul(add2(lm[33], lm[35]), 0.5);
        let r_out_lid = mul(add2(lm[87], lm[93]), 0.5);
        let d = mul(ey, sh);
        for pt in [l_out_lid, r_out_lid] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.24 * iod, ry: 0.18 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }

    // 11. Extended Nose Geometry: length, tip size, alar wing width, bridge width, nasal root.
    let nl_t = (p.nose_len / 100.0).clamp(-1.0, 1.0);
    if nl_t.abs() > 1e-4 {
        let d = mul(ey, nl_t * 0.075 * frame.nose_h);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: lm[86],
            rx: 0.85 * frame.nose_w, ry: 0.72 * frame.nose_h,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_MOUTH,
        });
    }
    let nt_t = (p.nose_tip / 100.0).clamp(-1.0, 1.0);
    if nt_t.abs() > 1e-4 {
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_SCALE, center: lm[86],
            rx: 0.60 * frame.nose_w, ry: 0.52 * frame.nose_w,
            dx_or_strength: nt_t * 0.18, dy: 0.0,
            protect_mask: PROTECT_EYES | PROTECT_MOUTH,
        });
    }
    let nw_t = (p.nose_wing / 100.0).clamp(-1.0, 1.0);
    if nw_t.abs() > 1e-4 {
        let sh = nw_t * 0.11 * frame.nose_w;
        for (pt, sx) in [(lm[77], -1.0f32), (lm[83], 1.0)] {
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.62 * frame.nose_w, ry: 0.50 * frame.nose_w,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_MOUTH,
            });
        }
    }
    let nb_t = (p.nose_bridge / 100.0).clamp(-1.0, 1.0);
    if nb_t.abs() > 1e-4 {
        let bridge_mid = mul(add2(lm[73], lm[74]), 0.5);
        let half_b = 0.28 * frame.nose_w;
        let sh = nb_t * 0.085 * frame.nose_w;
        for sx in [-1.0f32, 1.0] {
            let pt = add2(bridge_mid, mul(ex, sx * half_b));
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.45 * frame.nose_w, ry: 0.55 * frame.nose_h,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_MOUTH,
            });
        }
    }
    let nr_t = (p.nose_root / 100.0).clamp(-1.0, 1.0);
    if nr_t.abs() > 1e-4 {
        // Positive `nose_root` = "瘦山根" (narrows nasal radix cleanly between inner eyes).
        let half_r = 0.24 * frame.nose_w;
        let sh = -nr_t * 0.085 * frame.nose_w;
        for sx in [-1.0f32, 1.0] {
            let pt = add2(lm[72], mul(ex, sx * half_r));
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.38 * frame.nose_w, ry: 0.36 * frame.nose_h,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_MOUTH,
            });
        }
    }

    // 12. Extended Mouth & Expression: vertical pos, upper/lower lip plump, smile lift.
    let mp_t = (p.mouth_pos / 100.0).clamp(-1.0, 1.0);
    if mp_t.abs() > 1e-4 {
        // Positive lifts mouth toward nose (-ey); negative lowers toward chin (+ey).
        let d = mul(ey, -mp_t * 0.065 * fh);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: frame.mouth_center,
            rx: 1.45 * frame.mouth_half_w, ry: (2.0 * frame.mouth_half_h).max(0.65 * frame.mouth_half_w),
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE,
        });
    }
    let ul_t = (p.upper_lip / 100.0).clamp(-1.0, 1.0);
    if ul_t.abs() > 1e-4 {
        let up_pt = mean_pts(lm, &[63, 71, 67]);
        let d = mul(ey, -ul_t * 0.24 * frame.mouth_half_h);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: up_pt,
            rx: 0.95 * frame.mouth_half_w, ry: 1.35 * frame.mouth_half_h,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE,
        });
    }
    let ll_t = (p.lower_lip / 100.0).clamp(-1.0, 1.0);
    if ll_t.abs() > 1e-4 {
        let d = mul(ey, ll_t * 0.26 * frame.mouth_half_h);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: lm[53],
            rx: 0.95 * frame.mouth_half_w, ry: 1.45 * frame.mouth_half_h,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE,
        });
    }
    let sm_t = (p.smile / 100.0).clamp(0.0, 1.0);
    if sm_t > 1e-4 {
        let lift = sm_t * 0.16 * frame.mouth_half_w;
        let out = sm_t * 0.08 * frame.mouth_half_w;
        for (pt, sx) in [(lm[52], -1.0f32), (lm[61], 1.0)] {
            let d = add2(mul(ex, sx * out), mul(ey, -lift));
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.72 * frame.mouth_half_w, ry: (1.55 * frame.mouth_half_h).max(0.50 * frame.mouth_half_w),
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            });
        }
    }

    // 13. Eyebrow Geometry: height, thickness, length, tilt, tail lift.
    let bh_t = (p.brow_height / 100.0).clamp(-1.0, 1.0);
    if bh_t.abs() > 1e-4 {
        let d = mul(ey, -bh_t * 0.065 * iod);
        for pt in [lm[45], lm[98]] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.42 * iod, ry: 0.24 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bth_t = (p.brow_thick / 100.0).clamp(-1.0, 1.0);
    if bth_t.abs() > 1e-4 {
        for pt in [lm[45], lm[98]] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_SCALE, center: pt,
                rx: 0.36 * iod, ry: 0.16 * iod,
                dx_or_strength: bth_t * 0.18, dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bl_t = (p.brow_len / 100.0).clamp(-1.0, 1.0);
    if bl_t.abs() > 1e-4 {
        let sh = bl_t * 0.075 * iod;
        for (pt, sx) in [(lm[43], -1.0f32), (lm[101], 1.0)] {
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.30 * iod, ry: 0.20 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bti_t = (p.brow_tilt / 100.0).clamp(-1.0, 1.0);
    if bti_t.abs() > 1e-4 {
        let sh = bti_t * 0.055 * iod;
        for (pt, sign) in [(lm[43], -1.0f32), (lm[46], 0.65), (lm[97], 0.65), (lm[101], -1.0)] {
            let d = mul(ey, sign * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.26 * iod, ry: 0.20 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bta_t = (p.brow_tail / 100.0).clamp(-1.0, 1.0);
    if bta_t.abs() > 1e-4 {
        let d = mul(ey, -bta_t * 0.065 * iod);
        for pt in [lm[43], lm[101]] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.28 * iod, ry: 0.22 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }

    // 14. Hairline & Cranial Crown ("发际线", "高颅顶"): strictly protects eyes/brows.
    let eye_mid = mul(add2(frame.le, frame.re), 0.5);
    let hl_t = (p.hairline / 100.0).clamp(-1.0, 1.0);
    if hl_t.abs() > 1e-4 {
        // Positive lowers hairline (+ey) to shorten high forehead; negative raises hairline (-ey).
        let hl_center = add2(eye_mid, mul(ey, -0.56 * fh));
        let d = mul(ey, hl_t * 0.085 * fh);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: hl_center,
            rx: 0.62 * bw, ry: 0.34 * fh,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH,
        });
    }
    let hc_t = (p.hair_crown / 100.0).clamp(0.0, 1.0);
    if hc_t > 1e-4 {
        // Positive lifts cranial top upward (-ey) for natural "高颅顶".
        let crown_center = add2(eye_mid, mul(ey, -0.80 * fh));
        let d = mul(ey, -hc_t * 0.11 * fh);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: crown_center,
            rx: 0.72 * bw, ry: 0.44 * fh,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH,
        });
    }

    ops
}

pub(super) fn encode_pixcake_ops_table(
    ops: &[WarpOp],
    ex: [f32; 2],
    zones: [[f32; 4]; 3],
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    let mut table = [[0.0f32; 4]; 64];
    if ops.is_empty() || source_width == 0 || source_height == 0 {
        return table;
    }
    let sw = source_width as f32;
    let sh = source_height as f32;
    let min_ext = sw.min(sh).max(1.0);

    table[0] = [
        PIXCAKE_MODE_SENTINEL,
        ops.len().min(PIXCAKE_MAX_OPS) as f32,
        ex[0],
        ex[1],
    ];
    for (slot, zone) in zones.into_iter().enumerate() {
        table[1 + slot] = [
            zone[0] / sw,
            zone[1] / sh,
            zone[2] / min_ext,
            zone[3] / min_ext,
        ];
    }

    for (idx, op) in ops.iter().take(PIXCAKE_MAX_OPS).enumerate() {
        let row = PIXCAKE_HEADER_ROWS + idx * 2;
        table[row] = [
            op.kind,
            op.center[0] / sw,
            op.center[1] / sh,
            op.protect_mask as f32,
        ];
        if op.kind < 1.5 {
            table[row + 1] = [
                op.rx / min_ext,
                op.ry / min_ext,
                op.dx_or_strength,
                0.0,
            ];
        } else {
            table[row + 1] = [
                op.rx / min_ext,
                op.ry / min_ext,
                op.dx_or_strength / min_ext,
                op.dy / min_ext,
            ];
        }
    }
    table
}

/// Collect smooth, locally-supported Mode B (`Local_WarpTranslate` `OP_PUSH`)
/// facial contour ops (`face_slim`, `v_face`, `chin_len`, `chin_sharp`, `quangu`,
/// `hegu`, `face_width`, `temple`, `dianxiaba`, `shouxiaba`, `sym_liquify`) with
/// built-in two-sided eye/nose/mouth organ protection (`USE_MASK_SRC_PROTECT`).
///
/// Using overlapping vertically-elongated push kernels instead of Rigid MLS allows
/// true non-rigid horizontal cheek/jaw compression with zero background warping,
/// zero rigid-length-lock bulging, and full organ protection.
fn collect_contour_push_ops(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Vec<WarpOp> {
    if !p.contour_active() {
        return Vec::new();
    }
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let bw = frame.bw;
    let fh = frame.fh;

    let slim_t = (p.face_slim / 100.0).clamp(-1.0, 1.0);
    let v_t = (p.v_face / 100.0).clamp(-1.0, 1.0);
    let cl_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
    let cs_t = (p.chin_sharp / 100.0).clamp(-1.0, 1.0);
    let qg_t = (p.quangu / 100.0).clamp(-1.0, 1.0);
    let hg_t = (p.hegu / 100.0).clamp(-1.0, 1.0);
    let fw_t = (p.face_width / 100.0).clamp(-1.0, 1.0);
    let tp_t = (p.temple / 100.0).clamp(-1.0, 1.0);
    let dxb_t = (p.dianxiaba / 100.0).clamp(-1.0, 1.0);
    let sxb_t = (p.shouxiaba / 100.0).clamp(-1.0, 1.0);
    let sym_t = (p.sym_liquify / 100.0).clamp(0.0, 1.0);

    // Calibrated for smooth constructive overlap across adjacent contour stations along the
    // jawline inward normal: peak inward+upward sculpting sits squarely on the jaw angle &
    // lower mandible (下颌角 + 下颚) while staying smoothly convex even at 100.
    let slim_amp = slim_t * 0.032 * bw;
    let v_amp = v_t * 0.034 * bw;
    let cl_amp = cl_t * 0.052 * fh;
    let cs_amp = cs_t * 0.036 * bw;
    let qg_amp = qg_t * 0.042 * bw;
    let hg_amp = hg_t * 0.040 * bw;
    let fw_amp = -fw_t * 0.044 * bw; // +face_width widens outward => negative inward
    let tp_amp = -tp_t * 0.044 * bw; // +temple fills sunken temple outward => negative inward
    let dxb_amp = dxb_t * 0.054 * fh; // +dianxiaba projects chin downward
    let sxb_amp = sxb_t * 0.046 * bw; // +shouxiaba slims chin width inward

    let inner_mid = mul(add2(lm[39], lm[89]), 0.5);
    let midline = add2(mul(inner_mid, 0.6), mul(lm[73], 0.4));
    let protect = PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH;

    struct Station {
        l_pts: [usize; 2],
        r_pts: [usize; 2],
        l_prev: usize,
        l_next: usize,
        r_prev: usize,
        r_next: usize,
        rx_bw: f32,
        ry_fh: f32,
        normal_blend: f32, // 0 = pure horizontal inward (ex); 1 = true inward contour normal (inward + upward on lower jaw)
        w_slim: f32,
        w_v: f32,
        w_cs: f32,
        w_qg: f32,
        w_hg: f32,
        w_fw: f32,
        w_tp: f32,
        w_sxb: f32,
        w_cl: f32,
    }

    // 7 overlapping anatomical stations along the 106-point face contour (top -> chin):
    // Left:  1,9 (temple) -> 11,12 (cheekbone) -> 13,14 (mid-cheek) -> 15,16 (jaw angle)
    //        -> 2,3 (upper mandible) -> 4,5 (lower jaw / 下颚) -> 6,7 (chin side)
    // Right: 17,25 -> 27,28 -> 29,30 -> 31,32 -> 18,19 -> 20,21 -> 22,23
    const STATIONS: [Station; 7] = [
        Station {
            l_pts: [1, 9], r_pts: [17, 25],
            l_prev: 1, l_next: 10, r_prev: 17, r_next: 26,
            rx_bw: 0.28, ry_fh: 0.22, normal_blend: 0.0,
            w_slim: 0.00, w_v: 0.00, w_cs: 0.00, w_qg: 0.20, w_hg: 0.00, w_fw: 0.48, w_tp: 1.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            l_pts: [11, 12], r_pts: [27, 28],
            l_prev: 10, l_next: 13, r_prev: 26, r_next: 29,
            rx_bw: 0.30, ry_fh: 0.24, normal_blend: 0.0,
            w_slim: 0.00, w_v: 0.00, w_cs: 0.00, w_qg: 1.00, w_hg: 0.00, w_fw: 0.85, w_tp: 0.22, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            l_pts: [13, 14], r_pts: [29, 30],
            l_prev: 12, l_next: 15, r_prev: 28, r_next: 31,
            rx_bw: 0.32, ry_fh: 0.26, normal_blend: 0.35,
            w_slim: 0.25, w_v: 0.06, w_cs: 0.00, w_qg: 0.45, w_hg: 0.35, w_fw: 0.90, w_tp: 0.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            l_pts: [15, 16], r_pts: [31, 32],
            l_prev: 14, l_next: 2, r_prev: 30, r_next: 18,
            rx_bw: 0.35, ry_fh: 0.30, normal_blend: 0.65,
            w_slim: 0.90, w_v: 0.42, w_cs: 0.00, w_qg: 0.00, w_hg: 0.95, w_fw: 0.74, w_tp: 0.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            l_pts: [2, 3], r_pts: [18, 19],
            l_prev: 16, l_next: 4, r_prev: 32, r_next: 20,
            rx_bw: 0.35, ry_fh: 0.30, normal_blend: 0.80,
            w_slim: 1.00, w_v: 0.88, w_cs: 0.16, w_qg: 0.00, w_hg: 1.00, w_fw: 0.50, w_tp: 0.00, w_sxb: 0.28, w_cl: 0.04,
        },
        Station {
            l_pts: [4, 5], r_pts: [20, 21],
            l_prev: 3, l_next: 6, r_prev: 19, r_next: 22,
            rx_bw: 0.33, ry_fh: 0.28, normal_blend: 0.78,
            w_slim: 0.78, w_v: 1.00, w_cs: 0.62, w_qg: 0.00, w_hg: 0.58, w_fw: 0.24, w_tp: 0.00, w_sxb: 0.78, w_cl: 0.24,
        },
        Station {
            l_pts: [6, 7], r_pts: [22, 23],
            l_prev: 5, l_next: 0, r_prev: 21, r_next: 0,
            rx_bw: 0.30, ry_fh: 0.25, normal_blend: 0.65,
            w_slim: 0.30, w_v: 0.78, w_cs: 1.00, w_qg: 0.00, w_hg: 0.15, w_fw: 0.08, w_tp: 0.00, w_sxb: 1.00, w_cl: 0.56,
        },
    ];

    let contour_normal = |p_prev: [f32; 2], p_next: [f32; 2], is_left: bool, blend: f32| -> [f32; 2] {
        let base = if is_left { ex } else { mul(ex, -1.0) };
        if blend <= 1e-4 {
            return base;
        }
        let t = sub(p_next, p_prev);
        let tlen = len(t);
        if !tlen.is_finite() || tlen < 1e-3 {
            return base;
        }
        let tx = t[0] / tlen;
        let ty = t[1] / tlen;
        // Image coords (+x right, +y down): tangent goes top->bottom along contour.
        // Left contour inward normal is (+ty, -tx); right contour inward normal is (-ty, +tx).
        let n_raw = if is_left { [ty, -tx] } else { [-ty, tx] };
        // Ensure inward normal always points toward face interior (dot with base > 0)
        // and never pushes downward on lower jaw.
        let n_in = dot(n_raw, base).max(0.35);
        let n_up = (-dot(n_raw, ey)).clamp(0.0, 0.72);
        let dir = add2(mul(base, n_in), mul(ey, -n_up));
        let blended = add2(mul(base, 1.0 - blend), mul(dir, blend));
        let blen = len(blended);
        if blen > 1e-4 {
            mul(blended, 1.0 / blen)
        } else {
            base
        }
    };

    let mut ops = Vec::with_capacity(16);
    for st in &STATIONS {
        let pt_l = mul(add2(lm[st.l_pts[0]], lm[st.l_pts[1]]), 0.5);
        let pt_r = mul(add2(lm[st.r_pts[0]], lm[st.r_pts[1]]), 0.5);

        let (sym_in_l, sym_in_r) = if sym_t > 1e-4 {
            let d_l = dot(sub(midline, lm[st.l_pts[0]]), ex)
                .max(dot(sub(midline, lm[st.l_pts[1]]), ex));
            let d_r = dot(sub(lm[st.r_pts[0]], midline), ex)
                .max(dot(sub(lm[st.r_pts[1]], midline), ex));
            let target_d = 0.5 * (d_l + d_r);
            let max_shift = 0.08 * bw;
            (
                ((d_l - target_d) * sym_t).clamp(-max_shift, max_shift),
                ((d_r - target_d) * sym_t).clamp(-max_shift, max_shift),
            )
        } else {
            (0.0, 0.0)
        };

        let base_in = slim_amp * st.w_slim
            + v_amp * st.w_v
            + cs_amp * st.w_cs
            + qg_amp * st.w_qg
            + hg_amp * st.w_hg
            + fw_amp * st.w_fw
            + tp_amp * st.w_tp
            + sxb_amp * st.w_sxb;
        let in_l = base_in * frame.left_scale + sym_in_l;
        let in_r = base_in * frame.right_scale + sym_in_r;

        let dy_chin = (cl_amp + dxb_amp * 0.85) * st.w_cl;
        let dir_l = contour_normal(lm[st.l_prev], lm[st.l_next], true, st.normal_blend);
        let dir_r = contour_normal(lm[st.r_prev], lm[st.r_next], false, st.normal_blend);

        let dl = add2(mul(dir_l, in_l), mul(ey, dy_chin));
        if dl[0].hypot(dl[1]) > 0.25 {
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: pt_l,
                rx: st.rx_bw * bw,
                ry: st.ry_fh * fh,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: protect,
            });
        }

        let dr = add2(mul(dir_r, in_r), mul(ey, dy_chin));
        if dr[0].hypot(dr[1]) > 0.25 {
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: pt_r,
                rx: st.rx_bw * bw,
                ry: st.ry_fh * fh,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: protect,
            });
        }
    }

    // Center chin tip (`lm[0]`): vertical sculpting for `chin_len` & `dianxiaba`, subtle V-taper.
    let chin_dy = cl_amp + dxb_amp + v_amp * 0.14 + cs_t * 0.022 * fh;
    if chin_dy.abs() > 0.25 {
        let dc = mul(ey, chin_dy);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: lm[0],
            rx: 0.32 * bw,
            ry: 0.24 * fh,
            dx_or_strength: dc[0],
            dy: dc[1],
            protect_mask: protect,
        });
    }

    // Submental double-chin contour tuck (`double_chin`, 0..100):
    // Gently lifts sagging submental fullness directly beneath the lower jawline & chin tip
    // upward toward the mandible while strictly locking mouth/lips via `PROTECT_MOUTH`.
    let dc_t = (p.double_chin / 100.0).clamp(0.0, 1.0);
    if dc_t > 1e-4 {
        let lift_c = dc_t * 0.062 * fh;
        let sub_c = add2(lm[0], mul(ey, 0.12 * fh));
        let dc_center = mul(ey, -lift_c);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: sub_c,
            rx: 0.36 * bw,
            ry: 0.24 * fh,
            dx_or_strength: dc_center[0],
            dy: dc_center[1],
            protect_mask: protect,
        });
        let sub_l = add2(mul(add2(lm[5], lm[7]), 0.5), mul(ey, 0.09 * fh));
        let sub_r = add2(mul(add2(lm[21], lm[23]), 0.5), mul(ey, 0.09 * fh));
        let dl_sub = add2(mul(ey, -lift_c * 0.78), mul(ex, dc_t * 0.020 * bw));
        let dr_sub = add2(mul(ey, -lift_c * 0.78), mul(ex, -dc_t * 0.020 * bw));
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: sub_l,
            rx: 0.28 * bw,
            ry: 0.20 * fh,
            dx_or_strength: dl_sub[0],
            dy: dl_sub[1],
            protect_mask: protect,
        });
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: sub_r,
            rx: 0.28 * bw,
            ry: 0.20 * fh,
            dx_or_strength: dr_sub[0],
            dy: dr_sub[1],
            protect_mask: protect,
        });
    }

    ops
}

/// Build all 64-row Halide geometry sidecar blocks for one face using Mode B
/// (`EyeRefine_Liquid` / `Local_WarpTranslate` + two-sided organ protection).
pub fn build_geometry_tables(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    if !p.any_active() || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut ops = collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_pixcake_ops(face, &frame, p));
    if ops.is_empty() {
        return Vec::new();
    }
    let mut tables = Vec::with_capacity((ops.len() + PIXCAKE_MAX_OPS - 1) / PIXCAKE_MAX_OPS);
    for chunk in ops.chunks(PIXCAKE_MAX_OPS) {
        tables.push(encode_pixcake_ops_table(
            chunk,
            frame.ex,
            [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
            source_width,
            source_height,
        ));
    }
    tables
}

/// Build the primary 64-row Halide geometry sidecar block (`[f32; 4] x 64`) for one face.
pub fn build_geometry_table(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    build_geometry_tables(face, p, source_width, source_height)
        .into_iter()
        .next()
        .unwrap_or([[0.0f32; 4]; 64])
}

/// Build all 64-row Halide body-contour warp blocks from `PoseInstance` COCO-17
/// keypoints covering full-body slimming (with optional pregnant belly protection),
/// head size, neck length/slimming/swan-neck, right-angle shoulders, arms, waist,
/// hips, thighs, and calves.

pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    if !p.any_active() {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut ops = collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_pixcake_ops(face, &frame, p));
    if ops.is_empty() {
        return Vec::new();
    }

    let lm = &face.landmarks;
    let mut disp = [[0.0f32; 2]; 106];

    let protect_keep = |pt: [f32; 2], mask: u32| -> f32 {
        if mask == 0 {
            return 1.0;
        }
        let mut raw_keep = 1.0f32;
        for (bit, zone) in [
            (PROTECT_EYES, frame.prot_eyes),
            (PROTECT_NOSE, frame.prot_nose),
            (PROTECT_MOUTH, frame.prot_mouth),
        ] {
            if mask & bit == 0 {
                continue;
            }
            let dvec = sub(pt, [zone[0], zone[1]]);
            let lx = dot(dvec, frame.ex);
            let ly = dot(dvec, frame.ey);
            let d2 = (lx / zone[2].max(1e-3)).powi(2) + (ly / zone[3].max(1e-3)).powi(2);
            let t = ((d2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
            raw_keep *= t * t * (3.0 - 2.0 * t);
        }
        let strength = if mask & PROTECT_SOFT_65 != 0 { 0.65 } else { 1.0 };
        1.0 - strength * (1.0 - raw_keep)
    };

    for i in 0..106 {
        let pt = add2(lm[i], disp[i]);
        let mut shifted = pt;
        for op in &ops {
            let dvec = sub(shifted, op.center);
            let lx = dot(dvec, frame.ex);
            let ly = dot(dvec, frame.ey);
            let u = lx / op.rx.max(1e-3);
            let v = ly / op.ry.max(1e-3);
            let r2 = u * u + v * v;
            if r2 >= 1.0 {
                continue;
            }
            let keep = protect_keep(shifted, op.protect_mask);
            if op.kind < 1.5 {
                let edge = 1.0 - r2;
                let forward_s = op.dx_or_strength * edge * edge * keep;
                shifted = add2(shifted, mul(dvec, forward_s));
            } else {
                let d_local = [
                    dot([op.dx_or_strength, op.dy], frame.ex) / op.rx.max(1e-3),
                    dot([op.dx_or_strength, op.dy], frame.ey) / op.ry.max(1e-3),
                ];
                let edge = 1.0 - r2;
                let msq = (u - d_local[0]).powi(2) + (v - d_local[1]).powi(2);
                let factor = (edge / (msq + edge + 1e-6)).powi(2) * keep;
                shifted = add2(shifted, mul([op.dx_or_strength, op.dy], factor));
            }
        }
        disp[i] = sub(shifted, lm[i]);
    }

    let mut pairs = Vec::with_capacity(106);
    for (i, &origin) in lm.iter().enumerate() {
        let d = disp[i];
        if d[0].hypot(d[1]) > 1e-4 {
            pairs.push((origin, add2(origin, d)));
        }
    }
    if pairs.is_empty() {
        pairs.push((frame.face_center, frame.face_center));
    }
    pairs
}

