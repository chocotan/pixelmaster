//! 194-point cranial landmark resolution, preprocessing, and 194->526 vertex expansion.

use super::atlas::NUM_VERTS;
use super::spline::{
    add2, dist2, mul2, point_to_line_dist, resample_polyline,
    spline_piecewise_seg_t_interior, spline_sample_custom_t_interior,
    spline_sample_uniform_interior, spline_subdivide_uniform, sub2,
};
use crate::anatomy::lm194;
use crate::geometry::lerp2;
use crate::warp::FaceFrame;
use crate::Face;
use std::ops::Range;

// Local 194-point canonical facial layout ranges and key anchors.
pub(super) const LM194_COUNT: usize = 194;
const LM194_L_BROW_RANGE: Range<usize> = 0..9;
const LM194_R_BROW_RANGE: Range<usize> = 9..18;
pub(super) const LM194_NOSE_ROOT: usize = 54;
const LM194_NOSE_TIP: usize = 57;
const LM194_NOSE_RANGE: Range<usize> = 54..73;
const LM194_MOUTH_RANGE: Range<usize> = 73..107;
const LM194_JAW_START: usize = 109;
pub(super) const LM194_TEMPLE_L: usize = 109;
const LM194_CHIN_TIP: usize = 125;
pub(super) const LM194_TEMPLE_R: usize = 141;
const LM194_FOREHEAD_START: usize = 142;
const LM194_FOREHEAD_TOP: usize = 153;
const LM194_OUTER_CONTOUR_RANGE: Range<usize> = 109..165;

pub(super) const RING_STEP: f32 = 0.1;
pub(super) const RING_COUNT: usize = 5;
pub(super) const RING_LEN: usize = 56;
pub(super) const RING_START: usize = 246;
const BASE_CONTOUR: usize = 115;

/// Positions grow in the temple frame. Live area measurements keep their
/// separate isotropic expansion around the nose tip.
pub(super) const POSITION_GROWTH: [f32; 2] = [2.75, 1.5];

fn position_matrix(vx: f32, vy: f32) -> [f32; 4] {
    const TEMPLE_AXIS: [f32; 2] = [306., -4.6];
    let [x, y] = TEMPLE_AXIS;
    let vlen = vx.hypot(vy).max(1e-8);
    let angle = ((vx * x + vy * y) / (vlen * x.hypot(y))).clamp(-1., 1.).acos();
    let phi = if vy * x - vx * y < 0. { angle } else { -angle };
    let (sp, cp) = phi.sin_cos();
    let [horizontal, vertical] = POSITION_GROWTH;
    let (x_neg_sin, y_sin, y_cos, x_cos) =
        (-sp * horizontal, sp * vertical, cp * vertical, cp * horizontal);
    // R(-phi) * diag(horizontal, vertical) * R(phi).
    [
        x_cos * cp + y_sin * sp, x_neg_sin * cp + y_cos * sp,
        x_cos * (-sp) + y_sin * cp, x_neg_sin * (-sp) + y_cos * cp,
    ]
}

/// Used for both the live position mesh and the project-authored UV
/// template. The first 246 points contain the original 56-point contour.
pub(super) fn append_position_rings(out: &mut Vec<[f32; 2]>) {
    let contour = |i: usize| out[BASE_CONTOUR + i - LM194_JAW_START];
    let cx = 0.5 * (contour(139)[0] + contour(111)[0]);
    let cy = 0.5 * (contour(LM194_FOREHEAD_TOP)[1] + contour(LM194_CHIN_TIP)[1]);
    let [vx, vy] = sub2(contour(LM194_TEMPLE_R), contour(LM194_TEMPLE_L));
    append_rings(out, [cx, cy], position_matrix(vx, vy));
}

fn append_rings(out: &mut Vec<[f32; 2]>, [cx, cy]: [f32; 2], [m00, m01, m10, m11]: [f32; 4]) {
    debug_assert_eq!(out.len(), RING_START);
    for ring in 1..=RING_COUNT {
        let step = ring as f32 * RING_STEP;
        for j in 0..RING_LEN {
            let c = out[BASE_CONTOUR + j];
            let (dx, dy) = ((c[0] - cx) * step, (c[1] - cy) * step);
            out.push([dx * m00 + dy * m01 + c[0], dx * m10 + dy * m11 + c[1]]);
        }
    }
}

const CHEEK_CUSTOM_T: [&[f64]; 4] = [
    &[0.0, 0.25, 0.55, 0.7, 0.8, 0.9, 1.0],
    &[0.0, 0.25, 0.6, 0.8, 0.9, 1.0],
    &[0.0, 0.25, 0.65, 0.9, 1.0],
    &[0.0, 0.25, 0.65, 0.9, 1.0],
];

/// Resolve dense 194-point cranial landmarks: prefers native `Landmark194` output when present
/// and finite, falling back to anatomical synthesis from 106-point landmarks.
pub(crate) fn resolve_194_points(
    face: &Face,
    frame: Option<&FaceFrame>,
) -> Option<[[f32; 2]; LM194_COUNT]> {
    if let Some(pts) = face.landmarks_194.as_ref() {
        if pts.len() == LM194_COUNT && pts.iter().flatten().all(|v| v.is_finite()) {
            let mut arr = [[0.0f32; 2]; LM194_COUNT];
            arr.copy_from_slice(pts);
            return Some(arr);
        }
    }
    let fr = match frame {
        Some(f) if face.landmarks.len() == 106 => f,
        _ => return None,
    };
    Some(synthesize_194_from_106(face, fr))
}

/// Synthesize canonical 194-point dense facial layout directly from 106-point landmarks.
fn synthesize_194_from_106(face: &Face, frame: &FaceFrame) -> [[f32; 2]; LM194_COUNT] {
    let lm = &face.landmarks;
    let (ex, ey, bw, fh) = (frame.ex, frame.ey, frame.bw.max(8.0), frame.fh.max(8.0));
    let mut p = [[0.0f32; 2]; LM194_COUNT];

    // 1. Eyebrows (0..8 left outer->top->inner->bot, 9..17 right outer->top->inner->bot)
    let lb_thick = (0.042 * frame.iod).max(2.0);
    let build_brow = |b_out: [f32; 2], b_p1: [f32; 2], b_mid: [f32; 2], b_in: [f32; 2]| -> [[f32; 2]; 9] {
        let top = resample_polyline(&[b_out, b_p1, b_mid, lerp2(b_mid, b_in, 0.5), b_in], 5);
        [
            top[0], top[1], top[2], top[3], top[4],
            add2(b_in, mul2(ey, lb_thick)),
            add2(top[3], mul2(ey, lb_thick)),
            add2(top[2], mul2(ey, lb_thick)),
            add2(top[1], mul2(ey, lb_thick * 0.8)),
        ]
    };
    p[LM194_L_BROW_RANGE].copy_from_slice(&build_brow(lm[43], lm[44], lm[45], lm[46]));
    p[LM194_R_BROW_RANGE].copy_from_slice(&build_brow(lm[101], lm[99], lm[98], lm[97]));

    // 2. Synthetic eyes: the existing fills also place lm106 38/88 at lm194 35/53.
    let build_eye = |out_c: [f32; 2], top_c: [f32; 2], in_c: [f32; 2], bot_c: [f32; 2], pupil: [f32; 2]| -> [[f32; 2]; 9] {
        let top5 = resample_polyline(&[out_c, top_c, in_c], 5);
        let bot5 = resample_polyline(&[in_c, bot_c, out_c], 5);
        [top5[0], top5[1], top5[2], top5[3], top5[4], bot5[1], bot5[2], bot5[3], pupil]
    };
    let le9 = build_eye(lm[35], lm[40], lm[39], lm[33], lm[38]);
    p[18..27].copy_from_slice(&le9);
    p[27..36].fill(le9[8]);
    let re9 = build_eye(lm[93], lm[94], lm[89], lm[87], lm[88]);
    p[36..45].copy_from_slice(&re9);
    p[45..54].fill(re9[8]);

    // 3. Nose (54..58 bridge->tip->subnasale, 59..65 left flank/wing/nostril, 66..72 right)
    p[54..59].copy_from_slice(&[lm[72], lm[73], lm[74], lm[86], lm[80]]);
    let nw_half = (0.30 * frame.nose_w).max(3.0);
    let l_flank = resample_polyline(
        &[sub2(lm[72], mul2(ex, nw_half)), sub2(lm[74], mul2(ex, nw_half * 1.15)), lm[77]],
        5,
    );
    p[59..64].copy_from_slice(&l_flank);
    p[64] = lerp2(lm[77], lm[78], 0.55);
    p[65] = lm[78];
    let r_flank = resample_polyline(
        &[add2(lm[72], mul2(ex, nw_half)), add2(lm[74], mul2(ex, nw_half * 1.15)), lm[83]],
        5,
    );
    p[66..71].copy_from_slice(&r_flank);
    p[71] = lerp2(lm[83], lm[84], 0.55);
    p[72] = lm[84];

    // 4. Mouth (73..83 upper outer L->R, 84..94 lower outer R->L, 95..106 inner loop, 107..108 chin dimple)
    let (m_l, m_r, m_u_l, m_u_c, m_u_r, m_b_c) = (lm[52], lm[61], lm[63], lm[71], lm[67], lm[53]);
    let m_in_c = lerp2(m_u_c, m_b_c, 0.45);
    let up_outer = resample_polyline(
        &[m_l, lerp2(m_l, m_u_l, 0.5), m_u_l, m_u_c, m_u_r, lerp2(m_u_r, m_r, 0.5), m_r],
        11,
    );
    p[73..84].copy_from_slice(&up_outer);
    let lo_l = [0.5 * (m_l[0] + m_b_c[0]), m_b_c[1] * 0.72 + m_l[1] * 0.28];
    let lo_r = [0.5 * (m_r[0] + m_b_c[0]), m_b_c[1] * 0.72 + m_r[1] * 0.28];
    let lo_outer = resample_polyline(&[m_r, lo_r, m_b_c, lo_l, m_l], 13);
    p[84..95].copy_from_slice(&lo_outer[1..12]);
    let (in_l, in_r) = (lerp2(m_l, m_in_c, 0.14), lerp2(m_r, m_in_c, 0.14));
    let in_up = resample_polyline(
        &[in_l, lerp2(in_l, m_in_c, 0.5), m_in_c, lerp2(m_in_c, in_r, 0.5), in_r],
        7,
    );
    p[95..102].copy_from_slice(&in_up);
    let in_lo_c = add2(m_in_c, mul2(ey, (0.14 * frame.mouth_half_h).max(1.0)));
    let in_lo = resample_polyline(
        &[in_r, lerp2(in_r, in_lo_c, 0.5), in_lo_c, lerp2(in_lo_c, in_l, 0.5), in_l],
        7,
    );
    p[102..107].copy_from_slice(&in_lo[1..6]);

    // 5. Outer jaw contour (109..141, 33 pts: exact 1:1 with InsightFace 2D-106 contour)
    const JAW_33: [usize; 33] = [
        1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0,
        24, 23, 22, 21, 20, 19, 18, 32, 31, 30, 29, 28, 27, 26, 25, 17,
    ];
    for (k, &idx) in JAW_33.iter().enumerate() {
        p[LM194_JAW_START + k] = lm[idx];
    }
    p[107] = lerp2(p[89], p[LM194_CHIN_TIP], 0.36);
    p[108] = lerp2(p[89], p[LM194_CHIN_TIP], 0.68);

    // 6. Forehead arch (142..164, 23 pts sweeping right temple -> top -> left temple) + midline 191..193
    let (t_r, t_l) = (p[LM194_TEMPLE_R], p[LM194_TEMPLE_L]);
    let t_mid = lerp2(t_l, t_r, 0.5);
    let arch_rx = (0.5 * dist2(t_l, t_r)).max(0.46 * bw);
    let arch_ry = (0.56 * fh).max(0.48 * bw);
    for k in 0..23 {
        let phi = std::f32::consts::PI * (k as f32 / 22.0); // 0=right temple .. pi=left temple
        p[LM194_FOREHEAD_START + k] = add2(
            t_mid,
            add2(mul2(ex, arch_rx * phi.cos()), mul2(ey, -arch_ry * phi.sin())),
        );
    }
    let top_fh = p[LM194_FOREHEAD_TOP];
    let glabella = lerp2(p[5], p[14], 0.5);
    p[165..191].fill(lerp2(glabella, top_fh, 0.5));
    p[191] = lerp2(glabella, top_fh, 0.25);
    p[192] = lerp2(glabella, top_fh, 0.50);
    p[193] = lerp2(glabella, top_fh, 0.75);

    p
}

pub(super) fn preprocess_194(pts_in: &[[f32; 2]; LM194_COUNT]) -> [[f32; 2]; LM194_COUNT] {
    let mut pts = *pts_in;
    let (p57, p109, p141) = (pts[LM194_NOSE_TIP], pts[LM194_TEMPLE_L], pts[LM194_TEMPLE_R]);
    let d = sub2(p109, p141);
    let l = d[0].hypot(d[1]);
    if l < 1e-6 {
        return pts;
    }
    let u = [d[0] / l, d[1] / l];
    let proj = |pt: [f32; 2]| -> f32 { (pt[0] - p141[0]) * u[0] + (pt[1] - p141[1]) * u[1] };
    let proj57 = proj(p57);
    const PAIRS: [(usize, usize); 6] = [(60, 67), (61, 68), (62, 69), (63, 70), (64, 71), (65, 72)];
    if 2.0 * proj57 > l {
        for &(li, ri) in &PAIRS {
            let dl = proj(pts_in[li]) - proj57;
            let dr = (proj57 - proj(pts_in[ri])).max(0.0);
            if dr > 8.0 * dl {
                pts[li] = add2(pts[li], mul2(u, 0.125 * dr - dl));
            }
        }
        let (p63p, p117p) = (proj(pts[63]), proj(pts[117]));
        if p63p > p117p {
            let sh = mul2(u, 2.0 * (p63p - p117p));
            for pt in &mut pts[109..125] { *pt = add2(*pt, sh); }
            for pt in &mut pts[154..165] { *pt = add2(*pt, sh); }
        }
    } else {
        for &(li, ri) in &PAIRS {
            let dr = proj57 - proj(pts_in[ri]);
            let dl = (proj(pts_in[li]) - proj57).max(0.0);
            if dl > 8.0 * dr {
                pts[ri] = sub2(pts[ri], mul2(u, 0.125 * dl - dr));
            }
        }
        let (p70p, p133p) = (proj(pts[70]), proj(pts[133]));
        if p133p > p70p {
            let sh = mul2(u, 2.0 * (p133p - p70p));
            for pt in &mut pts[126..153] { *pt = sub2(*pt, sh); }
        }
    }
    pts
}

fn check_eye_close(pts: &[[f32; 2]; LM194_COUNT], eye_ids: &[usize], a: usize, b: usize, wa: usize, wb: usize) -> bool {
    let thresh = 0.1 * dist2(pts[wa], pts[wb]);
    eye_ids.iter().any(|&i| point_to_line_dist(pts[i], pts[a], pts[b]) <= thresh)
}

struct CheekSpec<'a> {
    temple_eye: (usize, usize),
    outer_ids: [usize; 4],
    inner_ids: [usize; 4],
    use_uniform: bool,
    eye_ids: &'a [usize],
    eye_w: (usize, usize),
    lower_jaw: usize,
    arc_anchor: [f32; 2],
    mouth_jaw: usize,
    mouth_corner: usize,
}

fn expand_cheek(pts: &[[f32; 2]; LM194_COUNT], spec: CheekSpec<'_>, out: &mut Vec<[f32; 2]>) {
    out.push(lerp2(pts[spec.temple_eye.0], pts[spec.temple_eye.1], 0.5));
    let mut mid = [
        lerp2(pts[spec.outer_ids[0]], pts[spec.inner_ids[0]], 0.5),
        lerp2(pts[spec.outer_ids[1]], pts[spec.inner_ids[1]], 0.5),
        lerp2(pts[spec.outer_ids[2]], pts[spec.inner_ids[2]], 0.5),
        lerp2(pts[spec.outer_ids[3]], pts[spec.inner_ids[3]], 0.5),
    ];
    if spec.use_uniform {
        for (k, &cnt) in [5usize, 4, 3, 3].iter().enumerate() {
            let ctrl = [pts[spec.outer_ids[k]], mid[k], pts[spec.inner_ids[k]]];
            spline_sample_uniform_interior(&ctrl, cnt, out);
        }
    } else {
        if check_eye_close(pts, spec.eye_ids, spec.outer_ids[0], spec.inner_ids[0], spec.eye_w.0, spec.eye_w.1) {
            mid[0] = lerp2(mid[0], mid[1], 0.5);
            mid[1] = lerp2(mid[1], mid[2], 0.5);
            mid[2] = lerp2(mid[2], mid[3], 0.5);
        }
        for (k, tv) in CHEEK_CUSTOM_T.iter().enumerate() {
            let ctrl = [pts[spec.outer_ids[k]], mid[k], pts[spec.inner_ids[k]]];
            spline_sample_custom_t_interior(&ctrl, tv, out);
        }
    }
    out.push(lerp2(pts[spec.lower_jaw], spec.arc_anchor, 1.0 / 3.0));
    out.push(lerp2(pts[spec.lower_jaw], spec.arc_anchor, 2.0 / 3.0));
    out.push(lerp2(pts[spec.mouth_jaw], pts[spec.mouth_corner], 1.0 / 3.0));
    out.push(lerp2(pts[spec.mouth_jaw], pts[spec.mouth_corner], 2.0 / 3.0));
}

pub(super) enum MeshExpansion {
    Position,
    Scale,
}

pub(super) fn expand_194_to_526(
    pts: &[[f32; 2]; LM194_COUNT],
    yaw_deg: f32,
    expansion: MeshExpansion,
) -> [[f32; 2]; NUM_VERTS] {
    let mut out = Vec::with_capacity(NUM_VERTS);

    // Block 1: Eyebrows [0..19] (20 verts)
    let ext_brow = |p3: [f32; 2], p4: [f32; 2], p5: [f32; 2], p6: [f32; 2]| -> [f32; 2] {
        let m1 = lerp2(p4, p5, 0.5);
        let mid = lerp2(m1, lerp2(p3, p6, 0.5), 0.5);
        add2(m1, mul2(sub2(m1, mid), 0.5))
    };
    out.extend_from_slice(&pts[0..5]);
    out.push(ext_brow(pts[3], pts[4], pts[5], pts[6]));
    out.extend_from_slice(&pts[5..14]);
    out.push(ext_brow(pts[12], pts[13], pts[14], pts[15]));
    out.extend_from_slice(&pts[14..18]);

    // Block 2 & 3: Left & Right eyes [20..36] and [37..53] (17 + 17 verts)
    let mut tmp = Vec::with_capacity(16);
    for &(start, pupil) in &[
        (lm194::LEFT_EYE.start, lm194::LEFT_PUPIL),
        (lm194::RIGHT_EYE.start, lm194::RIGHT_PUPIL),
    ] {
        tmp.clear();
        spline_subdivide_uniform(&pts[start..start + 5], 1, &mut tmp);
        out.extend_from_slice(&tmp);
        tmp.clear();
        let bot5 = [pts[start + 4], pts[start + 5], pts[start + 6], pts[start + 7], pts[start]];
        spline_subdivide_uniform(&bot5, 1, &mut tmp);
        out.extend_from_slice(&tmp[1..8]);
        out.push(pts[pupil]);
    }

    // Block 4 & 5: Nose [54..73] (20 verts) & Mouth [74..107] (34 verts)
    out.push(lerp2(out[5], out[15], 0.5));
    out.extend_from_slice(&pts[LM194_NOSE_RANGE]);
    out.extend_from_slice(&pts[LM194_MOUTH_RANGE]);

    // Block 6: Nasolabial/philtrum arc (7) + 56 outer contour [108..170]
    let arc_ctrl = [
        lerp2(pts[73], pts[63], 0.5),
        lerp2(pts[78], pts[58], 0.5),
        lerp2(pts[83], pts[70], 0.5),
    ];
    spline_subdivide_uniform(&arc_ctrl, 2, &mut out);
    out.extend_from_slice(&pts[LM194_OUTER_CONTOUR_RANGE]);

    // Block 7 & 8: Left cheek [171..190] & Right cheek [191..210] (20 + 20 verts)
    let (o108, o114) = (out[108], out[114]);
    expand_cheek(pts, CheekSpec {
        temple_eye: (18, 109), outer_ids: [111, 112, 113, 114], inner_ids: [60, 61, 62, 63],
        use_uniform: yaw_deg > -25.0, eye_ids: &[18, 25, 24, 23, 22], eye_w: (18, 22),
        lower_jaw: 116, arc_anchor: o108, mouth_jaw: 118, mouth_corner: 73,
    }, &mut out);
    expand_cheek(pts, CheekSpec {
        temple_eye: (36, 141), outer_ids: [139, 138, 137, 136], inner_ids: [67, 68, 69, 70],
        use_uniform: yaw_deg < 25.0, eye_ids: &[36, 43, 42, 41, 40], eye_w: (36, 40),
        lower_jaw: 134, arc_anchor: o114, mouth_jaw: 132, mouth_corner: 83,
    }, &mut out);

    // Block 9: Chin [211..224] (14 verts)
    let dl = mul2(sub2(pts[92], pts[122]), 0.3333);
    let dr = mul2(sub2(pts[86], pts[128]), 0.3333);
    let chin1 = [out[189], add2(pts[122], dl), pts[108], add2(pts[128], dr), out[209]];
    let chin2 = [out[190], add2(pts[122], mul2(dl, 2.0)), pts[107], add2(pts[128], mul2(dr, 2.0)), out[210]];
    for chin in [&chin1, &chin2] {
        tmp.clear();
        spline_subdivide_uniform(chin, 1, &mut tmp);
        out.extend_from_slice(&tmp[1..8]);
    }

    // Block 10: Forehead [225..245] (21 verts)
    let f_arcs: [([usize; 3], &[f64], &[f64], &[f64], &[f64]); 3] = [
        ([158, 193, 148], &[0.0, 0.33, 0.67], &[0.0, 0.33, 0.67, 1.0], &[0.0, 0.1, 0.5, 1.0], &[0.0, 0.5, 0.9]),
        ([160, 192, 146], &[0.0, 0.25, 0.5, 0.75], &[0.0, 0.25, 0.5, 0.75, 1.0], &[0.0, 0.1, 0.35, 0.7, 1.0], &[0.0, 0.3, 0.65, 0.9]),
        ([162, 191, 144], &[0.0, 0.2, 0.4, 0.6, 0.8], &[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], &[0.0, 0.05, 0.2, 0.5, 0.7, 1.0], &[0.0, 0.3, 0.5, 0.8, 0.95]),
    ];
    for (ids, s0_norm, s1_norm, s1_pos, s0_neg) in f_arcs {
        let ctrl = [pts[ids[0]], pts[ids[1]], pts[ids[2]]];
        let s0 = if yaw_deg <= -25.0 { s0_neg } else { s0_norm };
        let s1 = if yaw_deg >= 25.0 { s1_pos } else { s1_norm };
        spline_piecewise_seg_t_interior(&ctrl, s0, s1, &mut out);
    }

    // Block 11: 5 outer rings × 56 contour vertices [246..525] (280 verts)
    match expansion {
        MeshExpansion::Position => append_position_rings(&mut out),
        MeshExpansion::Scale => append_rings(&mut out, pts[LM194_NOSE_TIP], [1., 0., 0., 1.]),
    }

    debug_assert_eq!(out.len(), NUM_VERTS);
    let mut arr = [[0.0f32; 2]; NUM_VERTS];
    arr.copy_from_slice(&out[..NUM_VERTS]);
    arr
}
