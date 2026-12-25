//! Face Mode B warp orchestrator delegating per-region op collection in canonical order.

mod brow;
mod contour_push;
mod encode;
mod eyes;
mod mouth;
mod nose;

use crate::warp::dense::EyeSymSemanticStats;
use crate::warp::{
    add2, dot, mul, sub, FaceFrame, LiquifyParams, WarpOp, NATIVE_MAX_OPS, NATIVE_OP_ANISO_SCALE,
    eye_scale_delta, NATIVE_OP_EYE, NATIVE_OP_ROTATE, NATIVE_OP_SCALE, PROTECT_EYES, PROTECT_MOUTH,
    PROTECT_NOSE, PROTECT_SOFT_65,
};
use crate::Face;
pub(super) use encode::encode_native_ops_table;
pub(super) use eyes::{WIDTH_NEGATIVE_X, WIDTH_POSITIVE_X};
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
    eye_sym_stats: Option<EyeSymSemanticStats>,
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
    eyes::collect_eye_symmetry_ops(&m, p, source_width, source_height, eye_sym_stats, &mut ops);

    // 18. #58c 3D Face Reshape (Pitch / Yaw / Roll): handled by true 3D perspective Euler
    // projection on the 125-vertex Delaunay mesh (`SmallFaceField` in `dense.rs`).
    let _ = (p.face3d_pitch, p.face3d_yaw, p.face3d_roll);

    mouth::collect_smile_3d_ops(&m, p, &mut ops);

    ops
}

fn encode_ops_chunks(
    ops: &[WarpOp],
    frame: &FaceFrame,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    if ops.is_empty() {
        return Vec::new();
    }
    let mut tables = Vec::with_capacity(ops.len().div_ceil(NATIVE_MAX_OPS));
    for chunk in ops.chunks(NATIVE_MAX_OPS) {
        tables.push(encode_native_ops_table(
            chunk,
            frame.ex,
            [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
            source_width,
            source_height,
        ));
    }
    tables
}

/// Build 64-row geometry sidecar blocks for inner organ / hair ops only (excluding contour pushes),
/// forwarding semantic eye-symmetry statistics for wink, occlusion, and eyewear gating.
pub(crate) fn build_organ_geometry_tables_with_eye_sym(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
    eye_sym_stats: Option<EyeSymSemanticStats>,
) -> Vec<[[f32; 4]; 64]> {
    if !p.organ_active() || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    // X is the final EyeRefine draw, so invert both halves before Y and pupil.
    let mut remaining = *p;
    let mut ops = eyes::width_ops(face, &frame, p, source_width, source_height).unwrap_or_default();
    if !ops.is_empty() {
        remaining.eye_width = 0.0;
        remaining.eye_width_left = 0.0;
        remaining.eye_width_right = 0.0;
    }
    if remaining.organ_active() {
        let other = collect_native_ops(face, &frame, &remaining, source_width, source_height, eye_sym_stats);
        if ops.is_empty() {
            ops = other;
        } else {
            ops.extend(other);
        }
    }
    encode_ops_chunks(&ops, &frame, source_width, source_height)
}

/// Build standalone 64-row geometry sidecar blocks for `eye_sym` only (used on forward-warped
/// post-`sym_liquify` landmarks so `sym_liquify` + `eye_sym` never double-correct).
pub(crate) fn build_eye_symmetry_geometry_tables(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
    eye_sym_stats: Option<EyeSymSemanticStats>,
) -> Vec<[[f32; 4]; 64]> {
    if p.eye_sym <= 0.01 || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let m = FaceMetrics::new(face, &frame);
    let mut ops = Vec::with_capacity(6);
    eyes::collect_eye_symmetry_ops(&m, p, source_width, source_height, eye_sym_stats, &mut ops);
    encode_ops_chunks(&ops, &frame, source_width, source_height)
}

/// Build 64-row geometry sidecar blocks for inner organ / hair ops only (excluding contour pushes).
/// Used by `warp::dense` so contour reshaping runs on the smooth canonical/neural field without
/// double-applying legacy push circles.
#[allow(dead_code)]
pub(crate) fn build_organ_geometry_tables(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    build_organ_geometry_tables_with_eye_sym(face, p, source_width, source_height, None)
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
    let mut ops = contour_push::collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_native_ops(face, &frame, p, source_width, source_height, None));
    encode_ops_chunks(&ops, &frame, source_width, source_height)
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

pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    if !p.any_active() {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut ops = contour_push::collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_native_ops(face, &frame, p, 0, 0, None));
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
            let edge = 1.0 - r2;
            if (op.kind - NATIVE_OP_SCALE).abs() < 0.5 {
                let forward_s = op.dx_or_strength * edge * edge * keep;
                shifted = add2(shifted, mul(dvec, forward_s));
            } else if (op.kind - NATIVE_OP_ROTATE).abs() < 0.5 {
                let ang = op.dx_or_strength.clamp(-0.22, 0.22) * edge * edge * keep;
                let (sa, ca) = ang.sin_cos();
                let rlx = lx * ca - ly * sa - lx;
                let rly = lx * sa + ly * ca - ly;
                shifted = add2(shifted, add2(mul(frame.ex, rlx), mul(frame.ey, rly)));
            } else if op.kind == NATIVE_OP_EYE {
                let r = r2.sqrt();
                let dx = -lx * eye_scale_delta(r, op.dx_or_strength) * keep;
                let dy = -ly * eye_scale_delta(r, op.dy) * keep;
                shifted = add2(shifted, add2(mul(frame.ex, dx), mul(frame.ey, dy)));
            } else if (op.kind - NATIVE_OP_ANISO_SCALE).abs() < 0.5 {
                let w = edge * edge * keep;
                let dlx = lx * op.dx_or_strength.clamp(-0.32, 0.32) * w;
                let dly = ly * op.dy.clamp(-0.400000989, 0.400000989) * w;
                shifted = add2(shifted, add2(mul(frame.ex, dlx), mul(frame.ey, dly)));
            } else {
                let d_local = [
                    dot([op.dx_or_strength, op.dy], frame.ex) / op.rx.max(1e-3),
                    dot([op.dx_or_strength, op.dy], frame.ey) / op.ry.max(1e-3),
                ];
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
