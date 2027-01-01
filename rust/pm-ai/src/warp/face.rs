//! Face Mode B warp orchestrator delegating per-region op collection in canonical order.

mod brow;
mod contour_push;
mod encode;
mod eyes;
pub(super) mod mouth;
pub(super) mod nose;
pub(super) mod smile;

use crate::warp::dense::EyeSymSemanticStats;
use crate::warp::analytic::{
    anchor_tables, ellipse_keep, eye_scale_delta, protected_weight, ROTATION_LIMIT_RAD, STRETCH_LIMIT,
};
use crate::warp::{
    add2, dot, mul, sub, wire, AnalyticWarp, EyeMotion, FaceFrame, LiquifyParams, Motion, Protect,
    WarpOp,
};
use crate::Face;
pub(super) use eyes::EyeField;
use encode::FaceMetrics;

/// Collect Mode B (`EyeRefine_Liquid` / `Local_Warp`) analytic ops for inner organs
/// (`nose`, `mouth`, `eye`, `brow`). Contour reshaping (`face_slim`, `v_face`,
/// `chin_len`, `chin_sharp`) runs via `contour_push::collect_contour_push_ops` or `dense.rs`.
///
/// Sub-collectors are invoked in the exact canonical emission order so chunking at
/// `NATIVE_MAX_OPS` and sequential op composition remain bit-for-bit identical.
fn collect_native_ops(
    face: &Face,
    frame: &FaceFrame,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<WarpOp> {
    let m = FaceMetrics::new(face, frame);
    let mut ops = Vec::with_capacity(24);

    // `face_small` is handled natively by `SmallFaceField` (24-sector closed-contour
    // conformal similarity scale with semantic background/hand/collar protection) in `dense.rs`.
    nose::collect_nose_size_ops(&m, p, &mut ops);
    mouth::collect_mouth_basic_ops(&m, p, &mut ops);
    eyes::collect_eye_core_ops(&m, p, &mut ops);
    nose::collect_nose_extended_ops(&m, p, &mut ops);
    mouth::collect_mouth_extended_ops(&m, p, &mut ops);
    brow::collect_brow_core_ops(&m, p, &mut ops);

    // 14. Hairline & Cranial Crown ("发际线", "高颅顶"): handled natively by `CranialArchField`
    // in `dense.rs` with 27-ray semantic hair/forehead/background protection.
    let _ = (p.hairline, p.hair_crown);

    mouth::collect_negative_m_ops(&m, p, &mut ops);
    // Dimensionless anchor previews have no image extent; assume a square frame.
    let extent_ratio = if source_width == 0 || source_height == 0 {
        std::f32::consts::FRAC_1_SQRT_2
    } else {
        source_width.min(source_height) as f32 / (source_width as f32).hypot(source_height as f32)
    };
    eyes::collect_eye_position_ops(&m, p, &mut ops, extent_ratio);
    nose::collect_nose_shift_ops(&m, p, &mut ops);
    mouth::collect_mouth_shift_tilt_ops(&m, p, &mut ops);
    brow::collect_brow_extended_ops(&m, p, &mut ops);
    // Standalone anchors do not carry semantic eye coverage.
    eyes::collect_eye_symmetry_ops(&m, p, source_width, source_height, None, &mut ops);

    // 18. #58c 3D Face Reshape (Pitch / Yaw / Roll): handled by true 3D perspective Euler
    // projection on the 125-vertex Delaunay mesh (`SmallFaceField` in `dense.rs`).
    let _ = (p.face3d_pitch, p.face3d_yaw, p.face3d_roll);

    smile::collect_ops(&m, p, &mut ops);

    ops
}

/// Prepare the remaining inner-organ operations. The dense path has
/// already resolved eye symmetry on its own set of landmarks.
pub(super) fn prepare_organ_warp(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
    eye_centers: Option<[[f32; 2]; 2]>,
) -> AnalyticWarp {
    if !p.organ_active() || source_width == 0 || source_height == 0 {
        return AnalyticWarp::default();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return AnalyticWarp::default();
    };
    let mut remaining = *p;
    let mut ops = eyes::take_liquid_ops(face, &frame, &mut remaining, source_width, source_height, eye_centers);
    if remaining.organ_active() {
        let other = collect_native_ops(face, &frame, &remaining, source_width, source_height);
        if ops.is_empty() {
            ops = other;
        } else {
            ops.extend(other);
        }
    }
    AnalyticWarp::prepare(ops, &frame, [source_width as f32, source_height as f32])
}

/// Prepare `eye_sym` alone (used on forward-warped
/// post-`sym_liquify` landmarks so `sym_liquify` + `eye_sym` never double-correct).
pub(super) fn prepare_eye_symmetry_warp(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
    eye_sym_stats: Option<EyeSymSemanticStats>,
) -> AnalyticWarp {
    if p.eye_sym <= 0.01 || source_width == 0 || source_height == 0 {
        return AnalyticWarp::default();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return AnalyticWarp::default();
    };
    let m = FaceMetrics::new(face, &frame);
    let mut ops = Vec::with_capacity(6);
    eyes::collect_eye_symmetry_ops(&m, p, source_width, source_height, eye_sym_stats, &mut ops);
    AnalyticWarp::prepare(ops, &frame, [source_width as f32, source_height as f32])
}

/// Build all 64-row geometry sidecar blocks for one face using Mode B
/// (`EyeRefine_Liquid` / `Local_WarpTranslate` + two-sided organ protection).
pub fn build_geometry_tables(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<wire::AnchorTable> {
    if !p.any_active() || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut ops = contour_push::collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_native_ops(face, &frame, p, source_width, source_height));
    anchor_tables(&ops, &frame, [source_width as f32, source_height as f32])
}

/// Build the primary 64-row geometry sidecar block (`[f32; 4] x 64`) for one face.
pub fn build_geometry_table(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> wire::AnchorTable {
    build_geometry_tables(face, p, source_width, source_height)
        .into_iter()
        .next()
        .unwrap_or([[0.0f32; 4]; wire::ROWS_PER_FACE])
}

pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    if !p.any_active() {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut ops = contour_push::collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_native_ops(face, &frame, p, 0, 0));
    if ops.is_empty() {
        return Vec::new();
    }

    let lm = &face.landmarks;
    let mut disp = [[0.0f32; 2]; 106];

    let protect_keep = |pt: [f32; 2], mask: Protect| -> f32 {
        if mask.is_empty() {
            return 1.0;
        }
        let mut raw_keep = 1.0f32;
        for (region, zone) in Protect::ZONES.into_iter().zip(frame.zones()) {
            if !mask.contains(region) {
                continue;
            }
            let dvec = sub(pt, [zone[0], zone[1]]);
            let lx = dot(dvec, frame.ex);
            let ly = dot(dvec, frame.ey);
            let d2 = (lx / zone[2].max(1e-3)).powi(2) + (ly / zone[3].max(1e-3)).powi(2);
            raw_keep *= ellipse_keep(d2);
        }
        protected_weight(mask, raw_keep)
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
            let keep = protect_keep(shifted, op.protect);
            let edge = 1.0 - r2;
            let offset = match op.motion {
                Motion::Scale(strength) => mul(dvec, strength * edge * edge * keep),
                Motion::Rotate(radians) => {
                    let ang = radians.clamp(-ROTATION_LIMIT_RAD, ROTATION_LIMIT_RAD) * edge * edge * keep;
                    let (sa, ca) = ang.sin_cos();
                    let rlx = lx * ca - ly * sa - lx;
                    let rly = lx * sa + ly * ca - ly;
                    add2(mul(frame.ex, rlx), mul(frame.ey, rly))
                }
                Motion::Eye(EyeMotion::Radial([fx, fy])) => {
                    let r = r2.sqrt();
                    let dx = -lx * eye_scale_delta(r, fx) * keep;
                    let dy = -ly * eye_scale_delta(r, fy) * keep;
                    add2(mul(frame.ex, dx), mul(frame.ey, dy))
                }
                // Only the dense path takes the directional 194-point eye pass.
                Motion::Eye(EyeMotion::Directed { .. }) => continue,
                Motion::Stretch([sx, sy]) => {
                    let w = edge * edge * keep;
                    let [mx, my] = STRETCH_LIMIT;
                    let dlx = lx * sx.clamp(-mx, mx) * w;
                    let dly = ly * sy.clamp(-my, my) * w;
                    add2(mul(frame.ex, dlx), mul(frame.ey, dly))
                }
                Motion::Push(delta) => {
                    let d_local = [
                        dot(delta, frame.ex) / op.rx.max(1e-3),
                        dot(delta, frame.ey) / op.ry.max(1e-3),
                    ];
                    let msq = (u - d_local[0]).powi(2) + (v - d_local[1]).powi(2);
                    let factor = (edge / (msq + edge + 1e-6)).powi(2) * keep;
                    mul(delta, factor)
                }
            };
            shifted = add2(shifted, offset);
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
