//! Eye, pupil, and eye-symmetry Mode B warp op builders.

mod mesh;
mod topology;
pub(in crate::warp) use mesh::EyeField;

use super::encode::{
    feature_rotate, lr_signed, op_aniso_scale, op_push, op_rotate, op_scale, signed_gain, FaceMetrics,
    LM_CONTOUR_L_TEMPLE, LM_CONTOUR_R_TEMPLE, LM_L_BROW_HEAD, LM_L_BROW_PEAK, LM_L_EYE_BOT,
    LM_L_EYE_INNER, LM_L_EYE_OUTER, LM_L_EYE_PUPIL, LM_L_EYE_TOP, LM_MOUTH_CORNER_L,
    LM_MOUTH_CORNER_R, LM_NOSE_ALAR_L, LM_NOSE_ALAR_R, LM_NOSE_TIP, LM_R_BROW_HEAD,
    LM_R_BROW_PEAK, LM_R_EYE_BOT, LM_R_EYE_INNER, LM_R_EYE_OUTER, LM_R_EYE_PUPIL, LM_R_EYE_TOP,
};
use crate::anatomy::lm194;
use crate::warp::dense::EyeSymSemanticStats;
use crate::warp::{
    add2, dot, len, mul, sub, FaceFrame, LiquifyParams, WarpOp, NATIVE_OP_EYE, PROTECT_MOUTH, PROTECT_NOSE,
    PROTECT_SEM_BG, PROTECT_SEM_BROWS, PROTECT_SEM_GLASSES, PROTECT_SEM_HEAD,
};

/// Sections 8–10: `eye_dist`, `eye_size`, `eye_width`, `eye_height`, `eye_tilt`,
/// `eye_corner_in`, `eye_corner_out`, and `eye_lid_down` (with L/R splits).
pub(super) fn collect_eye_core_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let iod = frame.iod;
    let yaw_l = frame.yaw_l;
    let yaw_r = frame.yaw_r;
    let protect_eye = PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD | PROTECT_SEM_GLASSES;

    // Use the available lid clearance as the local arc gap for distance and position.
    let [left, right] = crate::warp::absolute_pair(p.eye_dist, p.eye_dist_left, p.eye_dist_right);
    if left.abs() > 1e-4 {
        let dl_amp = (-left * 0.400000989 * m.l_eh * yaw_l).min(0.65 * m.gap_radix_l);
        ops.push(op_push(
            frame.le,
            0.44 * iod,
            (0.34 * iod).min(0.95 * m.l_eye_brow_gap),
            mul(ex, dl_amp),
            protect_eye,
        ));
    }
    if right.abs() > 1e-4 {
        let dr_amp = (right * 0.400000989 * m.r_eh * yaw_r).max(-0.65 * m.gap_radix_r);
        ops.push(op_push(
            frame.re,
            0.44 * iod,
            (0.34 * iod).min(0.95 * m.r_eye_brow_gap),
            mul(ex, dr_amp),
            protect_eye,
        ));
    }

    // 9. Eye enlargement (`eye_size` + left/right split) centered on eye midpoints with per-side yaw taper.
    let (es_l, es_r) = lr_signed(p.eye_size, p.eye_size_left, p.eye_size_right);
    if es_l.abs() > 1e-4 {
        ops.push(op_scale(
            frame.le,
            (1.50 * m.l_hw).clamp(0.24 * iod, 0.44 * iod),
            (1.18 * m.l_hw).min(1.02 * m.l_eye_brow_gap).clamp(0.18 * iod, 0.36 * iod),
            signed_gain(es_l, 1.0, 1.3) * 0.25 * yaw_l,
            protect_eye,
        ));
    }
    if es_r.abs() > 1e-4 {
        ops.push(op_scale(
            frame.re,
            (1.50 * m.r_hw).clamp(0.24 * iod, 0.44 * iod),
            (1.18 * m.r_hw).min(1.02 * m.r_eye_brow_gap).clamp(0.18 * iod, 0.36 * iod),
            signed_gain(es_r, 1.0, 1.3) * 0.25 * yaw_r,
            protect_eye,
        ));
    }

    let (et_l, et_r) = lr_signed(p.eye_tilt, p.eye_tilt_left, p.eye_tilt_right);
    if et_l.abs() > 1e-4 || et_r.abs() > 1e-4 {
        for (et_t, center, hw, bgap, theta) in [
            (et_l, frame.le, m.l_hw, m.l_eye_brow_gap, -et_l * 0.06 * yaw_l),
            (et_r, frame.re, m.r_hw, m.r_eye_brow_gap, et_r * 0.06 * yaw_r),
        ] {
            if et_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(feature_rotate(
                center,
                (1.55 * hw).clamp(0.26 * iod, 0.44 * iod),
                (1.15 * hw).min(0.95 * bgap).clamp(0.20 * iod, 0.34 * iod),
                theta,
                protect_eye,
            ));
        }
    }

    let (eci_l, eci_r) = lr_signed(p.eye_corner_in, p.eye_corner_in_left, p.eye_corner_in_right);
    if eci_l.abs() > 1e-4 || eci_r.abs() > 1e-4 {
        for (eci_t, pt, outer, gap, yaw) in [
            (eci_l, lm[LM_L_EYE_INNER], lm[LM_L_EYE_OUTER], m.gap_radix_l, yaw_l),
            (eci_r, lm[LM_R_EYE_INNER], lm[LM_R_EYE_OUTER], m.gap_radix_r, yaw_r),
        ] {
            if eci_t.abs() <= 1e-4 {
                continue;
            }
            let axis = mul(sub(pt, outer), 0.5);
            let limit = 0.35 * gap / len(axis).max(0.001);
            let d = mul(axis, (eci_t * 0.120000102 * yaw).clamp(-limit, limit));
            ops.push(op_push(
                pt,
                (0.15 * iod).min(0.85 * gap),
                0.14 * iod,
                d,
                PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_GLASSES,
            ));
        }
    }

    let (eco_l, eco_r) = lr_signed(p.eye_corner_out, p.eye_corner_out_left, p.eye_corner_out_right);
    if eco_l.abs() > 1e-4 || eco_r.abs() > 1e-4 {
        for (eco_t, pt, inner, yaw) in [
            (eco_l, lm[LM_L_EYE_OUTER], lm[LM_L_EYE_INNER], yaw_l),
            (eco_r, lm[LM_R_EYE_OUTER], lm[LM_R_EYE_INNER], yaw_r),
        ] {
            if eco_t.abs() <= 1e-4 {
                continue;
            }
            let d = mul(sub(pt, inner), 0.5 * eco_t * 0.120000102 * yaw);
            ops.push(op_push(pt, 0.20 * iod, 0.16 * iod, d, protect_eye));
        }
    }

    let (eld_l, eld_r) = lr_signed(p.eye_lid_down, p.eye_lid_down_left, p.eye_lid_down_right);
    if eld_l.abs() > 1e-4 || eld_r.abs() > 1e-4 {
        let l_out_lid = add2(
            mul(add2(lm[LM_L_EYE_BOT], lm[LM_L_EYE_OUTER]), 0.5),
            mul(ey, 0.25 * m.l_eh),
        );
        let r_out_lid = add2(
            mul(add2(lm[LM_R_EYE_BOT], lm[LM_R_EYE_OUTER]), 0.5),
            mul(ey, 0.25 * m.r_eh),
        );
        for (eld_t, pt, gap, yaw) in [(eld_l, l_out_lid, m.l_eh, yaw_l), (eld_r, r_out_lid, m.r_eh, yaw_r)] {
            if eld_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(op_push(
                pt,
                0.20 * iod,
                0.12 * iod,
                mul(ey, eld_t * 0.600000024 * gap * yaw),
                protect_eye,
            ));
        }
    }
}

// Internal dense operations only. The public 106-point table layout stays unchanged.
pub(in crate::warp) const WIDTH_NEGATIVE_X: f32 = 6.0;
pub(in crate::warp) const WIDTH_POSITIVE_X: f32 = 7.0;

pub(in crate::warp) const HEIGHT_Y: f32 = 8.0;

/// Eye visibility is independent of the face-wide yaw attenuation. The
/// eight lid samples count once, the anchor, two iris extrema and pupil
/// count twice for low-confidence voting. The mean uses all twelve once.
fn eye_factors(face: &crate::Face, pts: &[[f32; 2]], frame: &FaceFrame) -> [f32; 2] {
    let Some(scores) = face.visibility_142.as_deref().filter(|v| {
        v.len() == lm194::BASE_142 && v.iter().all(|s| (0.0..=1.0).contains(s))
    }) else {
        return [frame.yaw_l, frame.yaw_r];
    };
    let mut factors = [lm194::LEFT_EYE_OUTER, lm194::RIGHT_EYE_OUTER].map(|start| {
        let mut sum = 0.;
        let mut low = 0;
        for j in (0..8).chain([8, 9, 13, 17]) {
            let confidence = scores[start + j];
            sum += confidence;
            if confidence < 0.85 {
                low += if j < 8 { 1 } else { 2 };
            }
        }
        let width = len(sub(pts[start], pts[start + 4]));
        let height = len(sub(pts[start + 2], pts[start + 6]));
        let ratio = height / width;
        if low >= 12 || sum / 12. < 0.55 || !(0.14..=1.).contains(&ratio) {
            0.
        } else if f64::from(ratio) > 0.32 && ratio < 0.5 {
            1.
        } else if ratio < 0.45 {
            (2.4 * ratio - 0.08).clamp(0., 1.)
        } else {
            (1.28 - 0.6363 * ratio).clamp(0., 1.)
        }
    });
    // A strongly foreshortened side must not outvote an unavailable near eye.
    let center = mul(add2(pts[21], pts[39]), 0.5);
    let left = len(sub(pts[lm194::LEFT_TEMPLE], center));
    let right = len(sub(pts[lm194::RIGHT_TEMPLE], center));
    if left.min(right) * 3.40001 < left.max(right) {
        let far = usize::from(left >= right);
        if factors[far] > 0.75 && factors[1 - far] < 0.25 {
            factors[far] = factors[1 - far];
        }
    }
    factors
}

/// The dense field samples pixel centres, but the liquid stages rotate *UV* deltas
/// around the glabella/chin axis. All three draw calls share one eye span.
pub(super) fn take_liquid_ops(
    face: &crate::Face,
    frame: &FaceFrame,
    p: &mut LiquifyParams,
    sw: u32,
    sh: u32,
    moved: Option<[[f32; 2]; 2]>,
) -> Vec<WarpOp> {
    let (wl, wr) = lr_signed(p.eye_width, p.eye_width_left, p.eye_width_right);
    let (hl, hr) = lr_signed(p.eye_height, p.eye_height_left, p.eye_height_right);
    let pl = pupil_degree(p.pupil_size + p.pupil_size_left);
    let pr = pupil_degree(p.pupil_size + p.pupil_size_right);
    if [wl, wr, hl, hr, pl, pr].iter().all(|&v| v == 0.0) {
        return Vec::new();
    }
    let Some(points) = face.landmarks_194.as_deref().filter(|pts| {
        pts.len() == lm194::TOTAL && pts.iter().flatten().all(|x| x.is_finite())
    }) else {
        return Vec::new();
    };
    let vertical = sub(points[lm194::CHIN_TIP], points[lm194::GLABELLA_CENTER]);
    let axis_len = len(vertical);
    let factors = eye_factors(face, points, frame);
    let outer = if factors[0] <= 0.01 { lm194::RIGHT_EYE_OUTER } else { lm194::LEFT_EYE_OUTER };
    let span = len(sub(points[outer], points[outer + 4]));
    if axis_len <= 1e-6 || !axis_len.is_finite() || span <= 1e-6 || !span.is_finite() {
        return Vec::new();
    }
    let axis = [vertical[1] / axis_len, -vertical[0] / axis_len];
    let angle = axis[1].atan2(axis[0]);
    let (w, h) = (sw as f32, sh as f32);
    let short = w.min(h);
    let extent = short / w.hypot(h);
    let centers = moved.unwrap_or([points[lm194::LEFT_EYE_ANCHOR], points[lm194::RIGHT_EYE_ANCHOR]]);
    let offsets = [lm194::LEFT_PUPIL, lm194::RIGHT_PUPIL].map(|i| {
        len(sub(points[i], points[i - 8])).min(len(sub(points[i], points[i - 4])))
    });
    let mut ops = Vec::with_capacity(8);
    // Invert both width draws, then height and finally pupil. Within each
    // draw the right eye was rendered last, so sample it first.
    for (kind, degrees, half) in [
        (WIDTH_POSITIVE_X, [wl, wr], 1.0),
        (WIDTH_NEGATIVE_X, [wl, wr], -1.0),
        (HEIGHT_Y, [hl, hr], 0.0),
        (NATIVE_OP_EYE, [pl, pr], 0.0),
    ] {
        for i in [1, 0] {
            let degree = degrees[i];
            if degree == 0.0 || factors[i] == 0.0 {
                continue;
            }
            let offset = if half == 0.0 { 0.0 } else { offsets[i] };
            let radius = 1.5 * degree.abs() * factors[i] * (span - 0.4 * offset) * extent;
            if radius <= 0.0 || !radius.is_finite() {
                // Do not consume the controls if the landmark set is degenerate.
                return Vec::new();
            }
            let shift = half * offset / short;
            let radial = kind == NATIVE_OP_EYE;
            let factor = degree.signum() * if radial { 0.5 } else { 0.6 };
            ops.push(WarpOp {
                kind,
                center: add2(centers[i], [axis[0] * w * shift - 0.5, axis[1] * h * shift - 0.5]),
                rx: radius,
                ry: radius,
                dx_or_strength: factor,
                dy: if radial { factor } else { angle },
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD | PROTECT_SEM_GLASSES,
            });
        }
    }
    p.eye_width = 0.0;
    p.eye_width_left = 0.0;
    p.eye_width_right = 0.0;
    p.eye_height = 0.0;
    p.eye_height_left = 0.0;
    p.eye_height_right = 0.0;
    p.pupil_size = 0.0;
    p.pupil_size_left = 0.0;
    p.pupil_size_right = 0.0;
    ops
}

fn pupil_degree(s: f32) -> f32 {
    // UI +0.2 is an explicit knot, including on fractional SDK inputs.
    let t = (s.clamp(-100.0, 100.0) + 100.0) / 200.0;
    if t <= 0.5 {
        2.0 * t - 1.0
    } else if t <= 0.501 {
        0.15 * ((t - 0.5) / (0.501 - 0.5))
    } else {
        0.15 + (1.3 - 0.15) * ((t - 0.501) / (1.0 - 0.501))
    }
}

/// Eye position and the public table / 106-point fallback for radial/Y/X passes.
pub(super) fn collect_eye_position_ops(
    m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>, extent_ratio: f32,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ey = frame.ey;
    let iod = frame.iod;

    let (ep_l, ep_r) = lr_signed(p.eye_pos, p.eye_pos_left, p.eye_pos_right);
    if ep_l.abs() > 1e-4 || ep_r.abs() > 1e-4 {
        for (ep_t, center, bgap, gap, yaw) in [
            (ep_l, frame.le, m.l_eye_brow_gap, m.l_eh, frame.yaw_l),
            (ep_r, frame.re, m.r_eye_brow_gap, m.r_eh, frame.yaw_r),
        ] {
            if ep_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(op_push(
                center,
                0.42 * iod,
                (0.32 * iod).min(0.95 * bgap),
                mul(ey, -ep_t * 0.450000107 * gap * yaw),
                PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD | PROTECT_SEM_GLASSES,
            ));
        }
    }

    let (h_l, h_r) = lr_signed(p.eye_height, p.eye_height_left, p.eye_height_right);
    let (w_l, w_r) = lr_signed(p.eye_width, p.eye_width_left, p.eye_width_right);
    let lm194 = m
        .face
        .landmarks_194
        .as_deref()
        .filter(|pts| pts.len() == lm194::TOTAL && pts.iter().flatten().all(|v| v.is_finite()));
    let (l_anchor, l_span, r_anchor, r_span) = if let Some(pts) = lm194 {
        (
            pts[lm194::LEFT_EYE_ANCHOR],
            len(sub(pts[lm194::LEFT_EYE.start], pts[lm194::LEFT_EYE.start + 4])),
            pts[lm194::RIGHT_EYE_ANCHOR],
            len(sub(pts[lm194::RIGHT_EYE.start], pts[lm194::RIGHT_EYE.start + 4])),
        )
    } else {
        (lm[LM_L_EYE_PUPIL], 2.0 * m.l_hw, lm[LM_R_EYE_PUPIL], 2.0 * m.r_hw)
    };
    let (l_h_center, r_h_center) = if lm194.is_some() {
        (l_anchor, r_anchor)
    } else {
        (frame.le, frame.re)
    };
    for (side, pupil, center, span, yaw, height, width) in [
        (p.pupil_size_left, l_anchor, l_h_center, l_span, frame.yaw_l, h_l, w_l),
        (p.pupil_size_right, r_anchor, r_h_center, r_span, frame.yaw_r, h_r, w_r),
    ] {
        let zoom = pupil_degree(p.pupil_size + side);
        let base_r = span * extent_ratio;
        // 1:1 EyeRefine_Liquid.frag (0x43): radius = 1.5 * |d| * yaw * base_r,
        // and signed constant factor (±0.5 pupil, ±0.6 height/width) passed into
        // `eye_scale_delta` (which squares `0.5 * factor` internally).
        for (d, center, fx, fy) in [
            (zoom, pupil, 0.5_f32, 0.5_f32),
            (height, center, 0.0_f32, 0.6_f32),
            (width, center, 0.6_f32, 0.0_f32),
        ] {
            if d.abs() <= 1e-4 {
                continue;
            }
            let radius = 1.5 * d.abs() * yaw * base_r;
            if radius > 0.5 {
                let sgn = d.signum();
                ops.push(WarpOp {
                    kind: NATIVE_OP_EYE,
                    center,
                    rx: radius,
                    ry: radius,
                    dx_or_strength: fx * sgn,
                    dy: fy * sgn,
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD | PROTECT_SEM_GLASSES,
                });
            }
        }
    }
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

/// Yaw-invariant facial horizontal & vertical axes from coplanar bilateral horizontal chords.
///
/// Under 3D yaw, vertical nose-root/chin vectors shear by `atan((dz/dy)*sin(yaw))` (up to 12 deg),
/// whereas symmetric horizontal pairs (alar wings, mouth corners, brows, temples) have `dz == 0`
/// and stay parallel to the true anatomical horizontal axis across frontal and 3/4 poses.
fn compute_yaw_invariant_chord_axes(
    lm: &[[f32; 2]],
    lm194: Option<&[[f32; 2]]>,
    frame: &FaceFrame,
) -> ([f32; 2], [f32; 2]) {
    let (chords, eye_dir) = if let Some(p194) = lm194 {
        let brow_l = mul(add2(p194[2], p194[4]), 0.5);
        let brow_r = mul(add2(p194[11], p194[13]), 0.5);
        (
            [
                (sub(p194[70], p194[63]), 1.5f32),    // alar wings
                (sub(p194[83], p194[73]), 1.0),       // mouth corners
                (sub(brow_r, brow_l), 1.2),           // inner/peak brows
                (sub(p194[141], p194[109]), 0.8),     // temples
            ],
            sub(p194[lm194::RIGHT_EYE_ANCHOR], p194[lm194::LEFT_EYE_ANCHOR]),
        )
    } else {
        let brow_l = mul(add2(lm[LM_L_BROW_HEAD], lm[LM_L_BROW_PEAK]), 0.5);
        let brow_r = mul(add2(lm[LM_R_BROW_HEAD], lm[LM_R_BROW_PEAK]), 0.5);
        (
            [
                (sub(lm[LM_NOSE_ALAR_R], lm[LM_NOSE_ALAR_L]), 1.5f32),
                (sub(lm[LM_MOUTH_CORNER_R], lm[LM_MOUTH_CORNER_L]), 1.0),
                (sub(brow_r, brow_l), 1.2),
                (sub(lm[LM_CONTOUR_R_TEMPLE], lm[LM_CONTOUR_L_TEMPLE]), 0.8),
            ],
            sub(lm[LM_R_EYE_PUPIL], lm[LM_L_EYE_PUPIL]),
        )
    };

    let mut vx = [0.0f64; 2];
    for (chord, weight) in chords {
        let nrm = (chord[0] as f64).hypot(chord[1] as f64);
        if nrm > 1e-3 {
            vx[0] += (chord[0] as f64 / nrm) * weight as f64;
            vx[1] += (chord[1] as f64 / nrm) * weight as f64;
        }
    }
    let nrm_v = vx[0].hypot(vx[1]);
    let mut ex = if nrm_v > 1e-6 {
        [(vx[0] / nrm_v) as f32, (vx[1] / nrm_v) as f32]
    } else {
        let ed_len = len(eye_dir);
        if ed_len > 1e-4 {
            [eye_dir[0] / ed_len, eye_dir[1] / ed_len]
        } else {
            frame.ex
        }
    };
    if dot(ex, eye_dir) < 0.0 {
        ex = [-ex[0], -ex[1]];
    }
    let ey = [-ex[1], ex[0]];
    (ex, ey)
}

/// L2 line fit through the nasal base, used only to select the horizontal reference.
/// Orient the principal axis along the face so a head roll cannot swap the eyes.
fn nasal_axis(points: &[[f32; 2]], fallback: [f32; 2]) -> [f32; 2] {
    let base = [63, 64, 65, 58, 72, 71, 70].map(|i| points[i]);
    let mean = mul(base.into_iter().fold([0.0; 2], add2), 1.0 / base.len() as f32);
    let (mut xx_yy, mut xy) = (0.0, 0.0);
    for point in base {
        let [x, y] = sub(point, mean);
        xx_yy += x * x - y * y;
        xy += x * y;
    }
    if xx_yy.abs() + xy.abs() < 1e-5 {
        return fallback;
    }
    let (sin, cos) = (0.5 * (2.0 * xy).atan2(xx_yy)).sin_cos();
    let axis = [cos, sin];
    if dot(axis, fallback) < 0.0 {
        mul(axis, -1.0)
    } else {
        axis
    }
}

/// Section 17a: Eye Symmetry (`eye_sym`) — 3D yaw, border-margin, wink/occlusion, and eyewear
/// gated horizontal level + eye-tilt + anisotropic vertical-aperture harmonization.
pub(super) fn collect_eye_symmetry_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
    sem_stats: Option<EyeSymSemanticStats>,
    ops: &mut Vec<WarpOp>,
) {
    let esym_t = (p.eye_sym / 100.0).clamp(0.0, 1.0);
    if esym_t <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;

    // The measured 3D gate includes 33°. Reserve the nose-offset fallback for older analyses.
    let yaw_guard = if let Some(euler) = m.face.pose_euler {
        if !euler[1].is_finite() || euler[1].abs() > 33.0 {
            return;
        }
        1.0
    } else {
        let nose_off =
            dot(sub(lm[LM_NOSE_TIP], m.eye_mid), frame.ex).abs() / (0.5 * frame.iod).max(1.0);
        1.0 - smoothstep01((nose_off - 0.32) / (0.56 - 0.32))
    };
    if yaw_guard <= 1e-4 {
        return;
    }

    let lm194 = m
        .face
        .landmarks_194
        .as_deref()
        .filter(|pts| pts.len() == lm194::TOTAL && pts.iter().flatten().all(|v| v.is_finite()));

    // 2. Image border margin guard: outer eye corners must clear edges by >= 0.2 * max_eye_w.
    let (p_outer_l, p_outer_r, ew_l_raw, ew_r_raw) = if let Some(p194) = lm194 {
        (
            p194[18],
            p194[36],
            len(sub(p194[18], p194[22])),
            len(sub(p194[36], p194[40])),
        )
    } else {
        (
            lm[LM_L_EYE_OUTER],
            lm[LM_R_EYE_OUTER],
            len(sub(lm[LM_L_EYE_INNER], lm[LM_L_EYE_OUTER])),
            len(sub(lm[LM_R_EYE_OUTER], lm[LM_R_EYE_INNER])),
        )
    };
    if source_width > 0 && source_height > 0 {
        let sw = source_width as f32;
        let sh = source_height as f32;
        let margin = 0.2 * ew_l_raw.max(ew_r_raw);
        let in_bounds = |pt: [f32; 2]| {
            pt[0] >= margin && pt[0] <= sw - margin && pt[1] >= margin && pt[1] <= sh - margin
        };
        if !in_bounds(p_outer_l) || !in_bounds(p_outer_r) {
            return;
        }
    }

    // 3. Yaw-invariant coplanar bilateral horizontal-chord frame + high-sensitivity 194-pt eye geometry.
    let (ex_ch, ey_ch) = compute_yaw_invariant_chord_axes(lm, lm194, frame);
    let (le, re, eh_l_raw, eh_r_raw, vl, vr) = if let Some(p194) = lm194 {
        let le_c = add2(
            mul(p194[lm194::LEFT_EYE_ANCHOR], 0.5),
            mul(
                add2(mul(add2(p194[18], p194[22]), 0.5), mul(add2(p194[20], p194[24]), 0.5)),
                0.25,
            ),
        );
        let re_c = add2(
            mul(p194[lm194::RIGHT_EYE_ANCHOR], 0.5),
            mul(
                add2(mul(add2(p194[36], p194[40]), 0.5), mul(add2(p194[38], p194[42]), 0.5)),
                0.25,
            ),
        );
        (
            le_c,
            re_c,
            len(sub(p194[20], p194[24])),
            len(sub(p194[38], p194[42])),
            sub(p194[22], p194[18]),
            sub(p194[40], p194[36]),
        )
    } else {
        (
            frame.le,
            frame.re,
            dot(sub(lm[LM_L_EYE_BOT], lm[LM_L_EYE_TOP]), ey_ch).abs(),
            dot(sub(lm[LM_R_EYE_BOT], lm[LM_R_EYE_TOP]), ey_ch).abs(),
            sub(lm[LM_L_EYE_INNER], lm[LM_L_EYE_OUTER]),
            sub(lm[LM_R_EYE_INNER], lm[LM_R_EYE_OUTER]),
        )
    };

    // 4. Wink, closed-eye, single-eye occlusion, and false-detection guard combining eyelid
    //    aperture ratio (`>= 0.42`) and canonical 768x768 eye-mask area (`>= 10000`, ratio `<= 5.0`).
    let h_ratio_raw = eh_l_raw.min(eh_r_raw) / eh_l_raw.max(eh_r_raw).max(1e-3);
    let wink_h_keep = smoothstep01((h_ratio_raw - 0.42) / (0.60 - 0.42));
    let (wink_m_keep, wink_a_keep, has_glass_overlap) = if let Some(st) = sem_stats {
        let min_mask = st.sum_l_768.min(st.sum_r_768);
        let max_mask = st.sum_l_768.max(st.sum_r_768);
        let mask_ratio = max_mask / min_mask.max(1.0);
        let m_keep = 1.0 - smoothstep01((mask_ratio - 3.2) / (5.0 - 3.2));
        let a_keep = smoothstep01((min_mask - 10000.0) / (18000.0 - 10000.0));
        (m_keep, a_keep, st.glass_overlap)
    } else {
        (1.0, 1.0, false)
    };
    let wink_guard = wink_h_keep * wink_m_keep * wink_a_keep;

    let sym_w = esym_t * yaw_guard * wink_guard;
    if sym_w <= 1e-4 {
        return;
    }

    let iod = len(sub(re, le)).max(2.0);
    // Drop `PROTECT_SEM_HEAD` (avoids hair-gate cliffs across bangs near eyelids); protect nose,
    // mouth, eyebrows, pure background, and overlapping eyewear rims/lenses.
    let mut protect_eye = PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_BROWS | PROTECT_SEM_BG;
    if has_glass_overlap {
        protect_eye |= PROTECT_SEM_GLASSES;
    }

    // 17a. Horizontal symmetry has its own reference, independent of the size menu.
    // Compare the two mirrored corner angles by their cosines. Both vl and vr point
    // from the outer corner to the inner corner, so their local X axes are opposite.
    let hori_w = sym_w * (p.eye_sym_hori / 100.0).clamp(0.0, 1.0);
    if hori_w > 1e-4 {
        let axis = lm194.map_or(ex_ch, |pts| nasal_axis(pts, ex_ch));
        let ref_left = dot(vl, axis) / ew_l_raw.max(1e-5) >= -dot(vr, axis) / ew_r_raw.max(1e-5);
        let (center, hw, bgap) = if ref_left {
            (re, 0.5 * ew_r_raw, m.r_eye_brow_gap)
        } else {
            (le, 0.5 * ew_l_raw, m.l_eye_brow_gap)
        };
        // Keep the robust bilateral frame for the displacement estimate. The fitted
        // nasal line selects the stationary eye but does not dictate the correction.
        let dy_lr = dot(sub(re, le), ey_ch).clamp(-0.08 * iod, 0.08 * iod);
        if dy_lr.abs() > 0.25 {
            let dv = if ref_left { -dy_lr } else { dy_lr };
            ops.push(op_push(
                center,
                0.40 * iod,
                (0.26 * iod).min(0.72 * bgap),
                mul(ey_ch, dv * hori_w),
                protect_eye,
            ));
        }
        let ang_l = dot(vl, ey_ch).atan2(dot(vl, ex_ch).max(1e-4));
        let ang_r = dot(vr, ey_ch).atan2(dot(vr, mul(ex_ch, -1.0)).max(1e-4));
        let diff_ang = ang_l - ang_r;
        if diff_ang.to_degrees().abs() > 1.2 {
            ops.push(op_rotate(
                center,
                (1.42 * hw).clamp(0.22 * iod, 0.40 * iod),
                hw.min(0.74 * bgap).clamp(0.15 * iod, 0.28 * iod),
                (-diff_ang).clamp(-0.12, 0.12) * hori_w,
                protect_eye,
            ));
        }
    }

    // 17b. Select a single reference by aperture, never independent maxima of
    // aperture and width. In a three-quarter view the taller eye may be narrower.
    let size_w = sym_w * (p.eye_sym_size / 100.0).clamp(0.0, 1.0);
    if size_w > 1e-4 {
        let ref_left = match p.eye_sym_ref.round() as i32 {
            1 => true,
            2 => false,
            _ => eh_l_raw > eh_r_raw,
        };
        let eh_l = eh_l_raw.max(0.06 * iod);
        let eh_r = eh_r_raw.max(0.06 * iod);
        let ew_l = ew_l_raw.max(0.24 * iod);
        let ew_r = ew_r_raw.max(0.24 * iod);
        let (center, bgap, eh, ew, tgt_h, tgt_w) = if ref_left {
            (re, m.r_eye_brow_gap, eh_r, ew_r, eh_l, ew_l)
        } else {
            (le, m.l_eye_brow_gap, eh_l, ew_l, eh_r, ew_r)
        };
        let sy = ((tgt_h / eh - 1.0) * 1.05).clamp(-0.24, 0.24);
        let sx = ((tgt_w / ew - 1.0) * 0.50).clamp(-0.08, 0.08);
        if sx.abs() > 1e-3 || sy.abs() > 1e-3 {
            let hw = 0.5 * ew;
            let rx = (1.40 * hw).clamp(0.22 * iod, 0.38 * iod);
            let ry = (0.98 * hw).min(0.72 * bgap).clamp(0.14 * iod, 0.27 * iod);
            ops.push(op_aniso_scale(center, rx, ry, sx * size_w, sy * size_w, protect_eye));
        }
    }
}
