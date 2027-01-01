use crate::retouch::dsp::{fill_smooth_ellipse, smoothstep};
use crate::retouch::features::{Context, Roi};
use pm_ai::anatomy::{lm106, lm194};

/// Returns `true` when `lm` uses the native `lm194` (`>= 142` pts) layout.
#[inline]
pub(crate) fn is_lm194(lm: &[[f32; 2]]) -> bool {
    lm.len() >= lm194::BASE_142
}

/// Returns `true` when `lm` has a supported facial topology (`lm194` native or `lm106` synthetic fallback).
#[inline]
pub(crate) fn has_supported_landmarks(lm: &[[f32; 2]]) -> bool {
    is_lm194(lm) || lm.len() == lm106::COUNT
}

#[inline]
pub(crate) fn left_eye_outer(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::LEFT_EYE_OUTER] } else { lm[lm106::LEFT_EYE_OUTER] }
}

#[inline]
pub(crate) fn left_eye_inner(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::LEFT_EYE_INNER] } else { lm[lm106::LEFT_EYE_INNER] }
}

#[inline]
pub(crate) fn left_eye_top(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::LEFT_EYE_TOP] } else { lm[lm106::LEFT_EYE_TOP] }
}

#[inline]
pub(crate) fn left_eye_bottom(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::LEFT_EYE_BOTTOM] } else { lm[lm106::LEFT_EYE_BOTTOM] }
}

#[inline]
pub(crate) fn right_eye_outer(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::RIGHT_EYE_OUTER] } else { lm[lm106::RIGHT_EYE_OUTER] }
}

#[inline]
pub(crate) fn right_eye_inner(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::RIGHT_EYE_INNER] } else { lm[lm106::RIGHT_EYE_INNER] }
}

#[inline]
pub(crate) fn right_eye_top(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::RIGHT_EYE_TOP] } else { lm[lm106::RIGHT_EYE_TOP] }
}

#[inline]
pub(crate) fn right_eye_bottom(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::RIGHT_EYE_BOTTOM] } else { lm[lm106::RIGHT_EYE_BOTTOM] }
}

#[inline]
pub(crate) fn nose_bridge_top(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::NOSE_BRIDGE_TOP] } else { lm[lm106::NOSE_BRIDGE_TOP] }
}

#[inline]
pub(crate) fn nose_bridge_lower(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::NOSE_BRIDGE_LOWER] } else { lm[lm106::NOSE_BRIDGE_LOWER] }
}

#[inline]
pub(crate) fn nose_tip(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::NOSE_TIP] } else { lm[lm106::NOSE_TIP] }
}

#[inline]
pub(crate) fn nose_subnasale(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::NOSE_SUBNASALE] } else { lm[lm106::NOSE_SUBNASALE] }
}

#[inline]
pub(crate) fn nose_left_wing(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::NOSE_LEFT_WING] } else { lm[lm106::NOSE_LEFT_WING] }
}

#[inline]
pub(crate) fn nose_right_wing(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::NOSE_RIGHT_WING] } else { lm[lm106::NOSE_RIGHT_WING] }
}

/// `(outer_alar_base, inner_nostril_anchor)` for viewer-left nostril.
#[inline]
pub(crate) fn nose_left_nostril_pair(lm: &[[f32; 2]]) -> ([f32; 2], [f32; 2]) {
    if is_lm194(lm) {
        (lm[lm194::NOSE_LEFT_NOSTRIL_OUTER], lm[lm194::NOSE_LEFT_NOSTRIL_CENTER])
    } else {
        (lm[lm106::NOSE_LEFT_NOSTRIL], lm[lm106::NOSE_LEFT_NOSTRIL + 1])
    }
}

/// `(outer_alar_base, inner_nostril_anchor)` for viewer-right nostril.
#[inline]
pub(crate) fn nose_right_nostril_pair(lm: &[[f32; 2]]) -> ([f32; 2], [f32; 2]) {
    if is_lm194(lm) {
        (lm[lm194::NOSE_RIGHT_NOSTRIL_OUTER], lm[lm194::NOSE_RIGHT_NOSTRIL_CENTER])
    } else {
        (lm[lm106::NOSE_RIGHT_NOSTRIL], lm[lm106::NOSE_RIGHT_NOSTRIL + 1])
    }
}

#[inline]
pub(crate) fn mouth_left_corner(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::MOUTH_LEFT_CORNER] } else { lm[lm106::MOUTH_LEFT_CORNER] }
}

#[inline]
pub(crate) fn mouth_right_corner(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::MOUTH_RIGHT_CORNER] } else { lm[lm106::MOUTH_RIGHT_CORNER] }
}

#[inline]
pub(crate) fn mouth_upper_center(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::MOUTH_UPPER_CENTER] } else { lm[lm106::MOUTH_UPPER_CENTER] }
}

#[inline]
pub(crate) fn chin_tip(lm: &[[f32; 2]]) -> [f32; 2] {
    if is_lm194(lm) { lm[lm194::CHIN_TIP] } else { lm[lm106::CHIN_TIP] }
}

/// Lowest (maximum `v`) vertical coordinate across both eyebrows in `frame`.
#[inline]
pub(crate) fn max_brow_v(lm: &[[f32; 2]], frame: &HeadFrame) -> f32 {
    if is_lm194(lm) {
        lm[lm194::BROWS]
            .iter()
            .map(|&p| frame.proj_v(p))
            .fold(f32::NEG_INFINITY, f32::max)
    } else {
        lm106::BOTH_BROWS
            .iter()
            .map(|&i| frame.proj_v(lm[i]))
            .fold(f32::NEG_INFINITY, f32::max)
    }
}

/// 17-point lower jawline chain: left jaw angle -> chin tip (index 8) -> right jaw angle.
pub(crate) fn jaw_lower_17(lm: &[[f32; 2]]) -> [[f32; 2]; 17] {
    if is_lm194(lm) {
        std::array::from_fn(|k| lm[lm194::JAW_LOWER_17.start + k])
    } else {
        const LM106_JAW_CHAIN: [usize; 17] = [
            16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32,
        ];
        LM106_JAW_CHAIN.map(|idx| lm[idx])
    }
}

/// Project a face's landmarks into the `edge x edge` ROI pixel coordinate frame.
/// Prefers native `face.landmarks_194` (`>= 142` pts) and falls back to `face.landmarks`
/// (`106` pts) only when synthetic test fixtures omit `landmarks_194`.
pub(crate) fn face_landmarks_in_roi(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<Vec<[f32; 2]>> {
    let face_id = context.slot_faces[roi.slot];
    let fid = usize::try_from(face_id).ok()?;
    let face = context.analysis.context.faces.get(fid)?;
    let src_pts: &[[f32; 2]] = if let Some(pts) = face
        .landmarks_194
        .as_deref()
        .filter(|p| p.len() >= lm194::BASE_142)
    {
        pts
    } else if face.landmarks.len() == lm106::COUNT {
        &face.landmarks
    } else {
        return None;
    };
    let [l, t, r, b] = rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let edge_f = edge as f64;
    let ox = (l + context.origin[0]) as f64;
    let oy = (t + context.origin[1]) as f64;
    let mut pts = Vec::with_capacity(src_pts.len());
    for &[sx, sy] in src_pts {
        if !sx.is_finite() || !sy.is_finite() {
            return None;
        }
        let out_uv = context.source_to_output([sx as f64, sy as f64])?;
        let gx = out_uv[0] * context.canvas.0 as f64;
        let gy = out_uv[1] * context.canvas.1 as f64;
        let rx = ((gx - ox) * edge_f / rw) as f32;
        let ry = ((gy - oy) * edge_f / rh) as f32;
        pts.push([rx, ry]);
    }
    Some(pts)
}

/// Head-roll-aware orthonormal 2D coordinate frame in ROI pixels:
/// - `ex`: left-to-right eye axis (unit)
/// - `ey`: downward axis pointing from eyes toward nose/chin (unit)
/// - `inter_eye`: inter-ocular distance in ROI pixels
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeadFrame {
    pub origin: [f32; 2],
    pub ex: [f32; 2],
    pub ey: [f32; 2],
    pub inter_eye: f32,
}

impl HeadFrame {
    /// Construct a head-roll-aware frame anchored at `origin` with `ey` oriented toward `down_ref`.
    pub(crate) fn from_landmarks(lm: &[[f32; 2]], origin: [f32; 2], down_ref: [f32; 2]) -> Option<Self> {
        if !has_supported_landmarks(lm) {
            return None;
        }
        let (lo, li) = (left_eye_outer(lm), left_eye_inner(lm));
        let (ri, ro) = (right_eye_inner(lm), right_eye_outer(lm));
        let eye_l = [(lo[0] + li[0]) * 0.5, (lo[1] + li[1]) * 0.5];
        let eye_r = [(ri[0] + ro[0]) * 0.5, (ri[1] + ro[1]) * 0.5];
        let vx = eye_r[0] - eye_l[0];
        let vy = eye_r[1] - eye_l[1];
        let inter_eye = vx.hypot(vy);
        if !inter_eye.is_finite() || inter_eye < 12.0 {
            return None;
        }
        let ex = [vx / inter_eye, vy / inter_eye];
        let mut ey = [-ex[1], ex[0]];
        if (down_ref[0] - origin[0]) * ey[0] + (down_ref[1] - origin[1]) * ey[1] < 0.0 {
            ey = [-ey[0], -ey[1]];
        }
        Some(Self {
            origin,
            ex,
            ey,
            inter_eye,
        })
    }

    pub(crate) fn eye_mid(lm: &[[f32; 2]]) -> [f32; 2] {
        let (lo, li) = (left_eye_outer(lm), left_eye_inner(lm));
        let (ri, ro) = (right_eye_inner(lm), right_eye_outer(lm));
        let eye_l = [(lo[0] + li[0]) * 0.5, (lo[1] + li[1]) * 0.5];
        let eye_r = [(ri[0] + ro[0]) * 0.5, (ri[1] + ro[1]) * 0.5];
        [(eye_l[0] + eye_r[0]) * 0.5, (eye_l[1] + eye_r[1]) * 0.5]
    }

    #[inline]
    pub(crate) fn proj_v(&self, pt: [f32; 2]) -> f32 {
        (pt[0] - self.origin[0]) * self.ey[0] + (pt[1] - self.origin[1]) * self.ey[1]
    }

    #[inline]
    pub(crate) fn proj_u(&self, pt: [f32; 2]) -> f32 {
        (pt[0] - self.origin[0]) * self.ex[0] + (pt[1] - self.origin[1]) * self.ex[1]
    }
}

/// Reusable head-roll-aware anatomical safety belt (replaces duplicated rotated-line loops).
#[derive(Clone, Copy, Debug)]
pub(crate) enum HeadRollBelt {
    /// Keep pixels strictly below `v_full` (1.0) and smoothly zero above `v_zero` (0.0).
    KeepBelow { v_zero: f32, v_full: f32 },
    /// Keep pixels strictly above `v_full` (1.0) and smoothly zero below `v_zero` (0.0).
    KeepAbove { v_full: f32, v_zero: f32 },
    /// Keep pixels inside a rotated rectangular box `(abs(u) <= u_full, v in [v_top_full, v_bot_full])`.
    KeepBox {
        u_full: f32,
        u_zero: f32,
        v_top_zero: f32,
        v_top_full: f32,
        v_bot_full: f32,
        v_bot_zero: f32,
    },
}

impl HeadRollBelt {
    /// Attenuate `delta_512` in-place according to this head-roll-aware anatomical safety belt.
    pub(crate) fn apply(&self, frame: &HeadFrame, edge: usize, delta_512: &mut [f32]) {
        for y in 0..edge {
            let py = y as f32 + 0.5;
            let row = y * edge;
            for x in 0..edge {
                let pt = [x as f32 + 0.5, py];
                let v = frame.proj_v(pt);
                let keep = match *self {
                    HeadRollBelt::KeepBelow { v_zero, v_full } => {
                        if v >= v_full {
                            continue;
                        }
                        if v <= v_zero {
                            0.0
                        } else {
                            smoothstep(v_zero, v_full, v)
                        }
                    }
                    HeadRollBelt::KeepAbove { v_full, v_zero } => {
                        if v <= v_full {
                            continue;
                        }
                        if v >= v_zero {
                            0.0
                        } else {
                            smoothstep(v_zero, v_full, v)
                        }
                    }
                    HeadRollBelt::KeepBox {
                        u_full,
                        u_zero,
                        v_top_zero,
                        v_top_full,
                        v_bot_full,
                        v_bot_zero,
                    } => {
                        let u = frame.proj_u(pt).abs();
                        let ku = if u <= u_full {
                            1.0
                        } else if u >= u_zero {
                            0.0
                        } else {
                            smoothstep(u_zero, u_full, u)
                        };
                        let kv = if v < v_top_zero || v > v_bot_zero {
                            0.0
                        } else if v < v_top_full {
                            smoothstep(v_top_zero, v_top_full, v)
                        } else if v > v_bot_full {
                            smoothstep(v_bot_zero, v_bot_full, v)
                        } else {
                            1.0
                        };
                        ku * kv
                    }
                };
                if keep < 1.0 {
                    let p = (row + x) * 3;
                    delta_512[p] *= keep;
                    delta_512[p + 1] *= keep;
                    delta_512[p + 2] *= keep;
                }
            }
        }
    }
}

/// Rasterize tight organ-core landmark exclusion zones for `quzhi` (nostrils, septum, radix,
/// eye core + lashes, brow core, and lip interior) so dark anatomical features are never erased
/// while genuine near-eye tear moles and lip-corner moles remain editable.
pub(crate) fn rasterize_strict_mole_landmark_protection(lm: &[[f32; 2]], edge: usize) -> Vec<f32> {
    let mut prot = vec![0.0f32; edge * edge];
    if !has_supported_landmarks(lm) {
        return prot;
    }
    let wl = nose_left_wing(lm);
    let wr = nose_right_wing(lm);
    let nose_w = (wr[0] - wl[0]).hypot(wr[1] - wl[1]).max(10.0);
    let (nl_a, nl_b) = nose_left_nostril_pair(lm);
    let (nr_a, nr_b) = nose_right_nostril_pair(lm);
    let nl = [(nl_a[0] + nl_b[0]) * 0.5, (nl_a[1] + nl_b[1]) * 0.5];
    let nr = [(nr_a[0] + nr_b[0]) * 0.5, (nr_a[1] + nr_b[1]) * 0.5];
    let ns = nose_subnasale(lm);
    let radix = nose_bridge_top(lm);
    let n_rx = (nose_w * 0.22).max(4.0);
    let n_ry = (nose_w * 0.18).max(3.5);
    fill_smooth_ellipse(&mut prot, edge, nl[0], nl[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, nr[0], nr[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, ns[0], ns[1], n_rx * 0.80, n_ry * 0.80, 1.0);
    fill_smooth_ellipse(
        &mut prot,
        edge,
        radix[0],
        radix[1],
        (nose_w * 0.14).max(3.0),
        (nose_w * 0.14).max(3.0),
        1.0,
    );

    let groups: [(&[[f32; 2]], f32, f32); 5] = if is_lm194(lm) {
        [
            (&lm[lm194::LEFT_EYE], 1.00, 1.06),
            (&lm[lm194::RIGHT_EYE], 1.00, 1.06),
            (&lm[lm194::LEFT_BROW], 1.00, 1.04),
            (&lm[lm194::RIGHT_BROW], 1.00, 1.04),
            (&lm[lm194::MOUTH], 1.00, 1.03),
        ]
    } else {
        [
            (&lm[lm106::LEFT_EYE], 1.00, 1.06),
            (&lm[lm106::RIGHT_EYE], 1.00, 1.06),
            (&lm[lm106::LEFT_BROW], 1.00, 1.04),
            (&lm[lm106::RIGHT_BROW], 1.00, 1.04),
            (&lm[lm106::MOUTH], 1.00, 1.03),
        ]
    };
    for (pts, sx, sy) in groups {
        let (mut x0, mut x1, mut y0, mut y1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &[px, py] in pts {
            x0 = x0.min(px);
            x1 = x1.max(px);
            y0 = y0.min(py);
            y1 = y1.max(py);
        }
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let rx = (0.5 * (x1 - x0) * sx).max(6.0);
        let ry = (0.5 * (y1 - y0) * sy).max(5.0);
        fill_smooth_ellipse(&mut prot, edge, cx, cy, rx, ry, 1.0);
    }
    prot
}

/// Protect the end of a smile or a connected eyeliner stroke. Keep this
/// separate from the inference mask so the model can still repair
/// distinct moles near an eye or mouth corner.
pub(crate) fn preserve_mole_contours(
    lm: &[[f32; 2]],
    src: &[f32],
    delta: &mut [f32],
    edge: usize,
    rect: [u32; 4],
) {
    if !is_lm194(lm) || edge == 0 {
        return;
    }
    let disk = |cx: f32, cy: f32, radius: f32| {
        let span = move |c: f32| {
            ((c - radius).floor() as usize).min(edge)..((c + radius).ceil() as usize).min(edge)
        };
        span(cy).flat_map(move |y| {
            span(cx).filter_map(move |x| {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                (dx * dx + dy * dy <= radius * radius).then_some((3 * (y * edge + x), dx, dy))
            })
        })
    };
    let [l, t, r, b] = rect;
    // One bilinear model tap, plus a standard-canvas tap when HD uses
    // the downsampled preview as a second source.
    let tap = if edge > (r - l).max(b - t) as usize {
        1.0 + edge as f32 / (r - l).min(b - t).max(1) as f32
    } else {
        1.0
    };
    // Project one adjacent contour interval along the mouth, using the
    // local lip thickness at each corner for the cross-section.
    let mouth = &lm[lm194::MOUTH_OUTER];
    let [lx, ly] = mouth_left_corner(lm);
    let [rx, ry] = mouth_right_corner(lm);
    let width = (rx - lx).hypot(ry - ly).max(1.0);
    for i in [lm194::MOUTH_LEFT_CORNER, lm194::MOUTH_RIGHT_CORNER] {
        let [x, y] = lm[i];
        let j = i - lm194::MOUTH_OUTER.start;
        let [a, b] = mouth[(j + mouth.len() - 1) % mouth.len()];
        let [c, d] = mouth[j + 1];
        let radius = (a - x).hypot(b - y).max((c - x).hypot(d - y));
        let half_height = 0.5 * (a - c).hypot(b - d);
        for (p, dx, dy) in disk(x, y, radius + tap) {
            if (dx * (ry - ly) - dy * (rx - lx)).abs() <= width * (half_height + tap) {
                delta[p..p + 3].fill(0.0);
            }
        }
    }
    let light = |x: f32, y: f32| {
        crate::retouch::dsp::bilinear(x as f64 - 0.5, y as f64 - 0.5, edge, edge, |ix, iy| {
            let p = 3 * (iy * edge + ix);
            crate::retouch::dsp::luma(src[p], src[p + 1], src[p + 2])
        })
    };
    for eye in [&lm[lm194::LEFT_EYE], &lm[lm194::RIGHT_EYE]] {
        let [x, y] = eye[0];
        let (wx, wy) = (x - eye[4][0], y - eye[4][1]);
        let (hx, hy) = (eye[2][0] - eye[6][0], eye[2][1] - eye[6][1]);
        for (p, dx, dy) in disk(x, y, wx.hypot(wy)) {
            if dx * wx + dy * wy <= 0.0
                || dx * hx + dy * hy <= 0.0
                || delta[p..p + 3].iter().all(|&v| v == 0.0)
            {
                continue;
            }
            // The stroke between the outer corner and the candidate must
            // remain darker than the skin on both sides. A separate mole
            // leaves a skin gap on that path.
            let ridge = |t: f32| {
                let (u, v) = (x + dx * t, y + dy * t);
                let c = light(u, v);
                c < light(u - dy / 3.0, v + dx / 3.0) && c < light(u + dy / 3.0, v - dx / 3.0)
            };
            // Require continuity over the middle half of the path. Two
            // isolated dark samples can be the corners of separate moles.
            if (2..=6).all(|i| ridge(i as f32 / 8.0)) {
                delta[p..p + 3].fill(0.0);
            }
        }
    }
}

fn fill_rotated_smooth_ellipse(
    buf: &mut [f32],
    edge: usize,
    frame: &HeadFrame,
    u_c: f32,
    v_c: f32,
    rx: f32,
    ry: f32,
    inner_r: f32,
) {
    if rx <= 1e-3 || ry <= 1e-3 || edge == 0 {
        return;
    }
    let cx = frame.origin[0] + frame.ex[0] * u_c + frame.ey[0] * v_c;
    let cy = frame.origin[1] + frame.ex[1] * u_c + frame.ey[1] * v_c;
    let bound = rx.max(ry) + 1.5;
    let x0 = ((cx - bound).floor() as isize).clamp(0, edge as isize) as usize;
    let x1 = ((cx + bound).ceil() as isize).clamp(0, edge as isize) as usize;
    let y0 = ((cy - bound).floor() as isize).clamp(0, edge as isize) as usize;
    let y1 = ((cy + bound).ceil() as isize).clamp(0, edge as isize) as usize;
    let inv_rx = 1.0 / rx;
    let inv_ry = 1.0 / ry;
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let row = y * edge;
        for x in x0..x1 {
            let pt = [x as f32 + 0.5, py];
            let du = (frame.proj_u(pt) - u_c) * inv_rx;
            let dv = (frame.proj_v(pt) - v_c) * inv_ry;
            let r2 = du * du + dv * dv;
            if r2 >= 1.0 {
                continue;
            }
            let r = r2.sqrt();
            let val = if r <= inner_r {
                1.0
            } else {
                smoothstep(1.0, inner_r, r)
            };
            let dst = &mut buf[row + x];
            if val > *dst {
                *dst = val;
            }
        }
    }
}

/// Head-roll-aware upper/lower eyelash and eye-rim protection mask for facial blemish removal.
/// Covers flared upper eyelashes and lower lash roots missing from 22-class `FaceParsing`
/// while staying well clear of under-eye tear moles and cheek freckles (`>= 1.5 * eye_height`).
pub(crate) fn rasterize_eyelash_rim_protection(lm: &[[f32; 2]], edge: usize) -> Vec<f32> {
    let mut prot = vec![0.0f32; edge * edge];
    if !has_supported_landmarks(lm) || edge == 0 {
        return prot;
    }
    let Some(frame) = HeadFrame::from_landmarks(lm, HeadFrame::eye_mid(lm), nose_tip(lm)) else {
        return prot;
    };
    let eyes: [&[[f32; 2]]; 2] = if is_lm194(lm) {
        [&lm[lm194::LEFT_EYE], &lm[lm194::RIGHT_EYE]]
    } else {
        [&lm[lm106::LEFT_EYE], &lm[lm106::RIGHT_EYE]]
    };
    for pts in eyes {
        let (mut u0, mut u1, mut v0, mut v1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &pt in pts {
            let u = frame.proj_u(pt);
            let v = frame.proj_v(pt);
            u0 = u0.min(u);
            u1 = u1.max(u);
            v0 = v0.min(v);
            v1 = v1.max(v);
        }
        let u_c = 0.5 * (u0 + u1);
        let v_c = 0.5 * (v0 + v1);
        let ew = (u1 - u0).max(10.0);
        // Clamp eye height for squinted/blinking eyes so lash protection stays physically sized.
        let eh = (v1 - v0).max(ew * 0.28);
        // Upper lid + flared upper lash arc (widened laterally/vertically to cover outer-corner
        // and upward-curled lashes on profiles and small faces).
        fill_rotated_smooth_ellipse(
            &mut prot,
            edge,
            &frame,
            u_c,
            v_c - 0.28 * eh,
            (0.72 * ew).max(6.0),
            (1.08 * eh).max(5.0),
            0.80,
        );
        // Lower lash rim + curled mascara lower lashes (widened laterally while staying clear
        // of under-eye tear moles and cheek freckles).
        fill_rotated_smooth_ellipse(
            &mut prot,
            edge,
            &frame,
            u_c,
            v_c + 0.22 * eh,
            (0.66 * ew).max(5.5),
            (0.74 * eh).max(4.5),
            0.80,
        );
    }
    prot
}

/// Fast point-wise geometric eyelash rim protection in source-image coordinates,
/// matching [`rasterize_eyelash_rim_protection`] without allocating a mask grid.
pub(crate) fn eyelash_rim_protection_at_source_point(lm: &[[f32; 2]], pt: [f32; 2]) -> f32 {
    if !has_supported_landmarks(lm) {
        return 0.0;
    }
    let Some(frame) = HeadFrame::from_landmarks(lm, HeadFrame::eye_mid(lm), nose_tip(lm)) else {
        return 0.0;
    };
    let u = frame.proj_u(pt);
    let v = frame.proj_v(pt);
    let eyes: [&[[f32; 2]]; 2] = if is_lm194(lm) {
        [&lm[lm194::LEFT_EYE], &lm[lm194::RIGHT_EYE]]
    } else {
        [&lm[lm106::LEFT_EYE], &lm[lm106::RIGHT_EYE]]
    };
    let mut best = 0.0f32;
    for pts in eyes {
        let (mut u0, mut u1, mut v0, mut v1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &p in pts {
            let pu = frame.proj_u(p);
            let pv = frame.proj_v(p);
            u0 = u0.min(pu);
            u1 = u1.max(pu);
            v0 = v0.min(pv);
            v1 = v1.max(pv);
        }
        let u_c = 0.5 * (u0 + u1);
        let v_c = 0.5 * (v0 + v1);
        let ew = (u1 - u0).max(1.0);
        let eh = (v1 - v0).max(ew * 0.28);
        for (ev, rx, ry, inner_r) in [
            (v_c - 0.28 * eh, 0.72 * ew, 1.08 * eh, 0.80_f32),
            (v_c + 0.22 * eh, 0.66 * ew, 0.74 * eh, 0.80_f32),
        ] {
            let du = (u - u_c) / rx;
            let dv = (v - ev) / ry;
            let r2 = du * du + dv * dv;
            if r2 >= 1.0 {
                continue;
            }
            let r = r2.sqrt();
            let val = if r <= inner_r {
                1.0
            } else {
                smoothstep(1.0, inner_r, r)
            };
            best = best.max(val);
        }
    }
    best
}
