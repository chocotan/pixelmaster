use crate::retouch::dsp::{fill_smooth_ellipse, smoothstep};
use crate::retouch::features::{Context, Roi};

/// 106-landmark eyebrow index set (both brows).
pub(crate) const BOTH_BROW_LANDMARKS: [usize; 18] = [
    43, 44, 45, 46, 47, 48, 49, 50, 51, 97, 98, 99, 100, 101, 102, 103, 104, 105,
];

/// Project a face's 106 landmarks into the `edge x edge` ROI pixel coordinate frame.
pub(crate) fn face_landmarks_in_roi(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<Vec<[f32; 2]>> {
    let face_id = context.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
    let fid = usize::try_from(face_id).ok()?;
    let face = context.analysis.context.faces.get(fid)?;
    if face.landmarks.len() != 106 {
        return None;
    }
    let [l, t, r, b] = rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let edge_f = edge as f64;
    let ox = (l + context.origin[0]) as f64;
    let oy = (t + context.origin[1]) as f64;
    let mut pts = Vec::with_capacity(106);
    for &[sx, sy] in &face.landmarks {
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
        if lm.len() != 106 {
            return None;
        }
        let eye_l = [(lm[35][0] + lm[39][0]) * 0.5, (lm[35][1] + lm[39][1]) * 0.5];
        let eye_r = [(lm[89][0] + lm[93][0]) * 0.5, (lm[89][1] + lm[93][1]) * 0.5];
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
        let eye_l = [(lm[35][0] + lm[39][0]) * 0.5, (lm[35][1] + lm[39][1]) * 0.5];
        let eye_r = [(lm[89][0] + lm[93][0]) * 0.5, (lm[89][1] + lm[93][1]) * 0.5];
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
    if lm.len() != 106 {
        return prot;
    }
    let nose_w = (lm[83][0] - lm[77][0]).hypot(lm[83][1] - lm[77][1]).max(10.0);
    let nl = [(lm[78][0] + lm[79][0]) * 0.5, (lm[78][1] + lm[79][1]) * 0.5];
    let nr = [(lm[84][0] + lm[85][0]) * 0.5, (lm[84][1] + lm[85][1]) * 0.5];
    let ns = lm[80];
    let n_rx = (nose_w * 0.28).max(5.0);
    let n_ry = (nose_w * 0.22).max(4.0);
    fill_smooth_ellipse(&mut prot, edge, nl[0], nl[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, nr[0], nr[1], n_rx, n_ry, 1.0);
    fill_smooth_ellipse(&mut prot, edge, ns[0], ns[1], n_rx * 0.85, n_ry * 0.85, 1.0);
    fill_smooth_ellipse(
        &mut prot,
        edge,
        lm[72][0],
        lm[72][1],
        (nose_w * 0.20).max(4.0),
        (nose_w * 0.20).max(4.0),
        1.0,
    );

    let groups: [(&[usize], f32, f32); 5] = [
        (&[33, 34, 35, 36, 37, 38, 39, 40, 41, 42], 1.08, 1.25),
        (&[87, 88, 89, 90, 91, 92, 93, 94, 95, 96], 1.08, 1.25),
        (&[43, 44, 45, 46, 47, 48, 49, 50, 51], 1.05, 1.15),
        (&[97, 98, 99, 100, 101, 102, 103, 104, 105], 1.05, 1.15),
        (
            &[
                52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
            ],
            1.04,
            1.08,
        ),
    ];
    for (idxs, sx, sy) in groups {
        let (mut x0, mut x1, mut y0, mut y1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for &i in idxs {
            x0 = x0.min(lm[i][0]);
            x1 = x1.max(lm[i][0]);
            y0 = y0.min(lm[i][1]);
            y1 = y1.max(lm[i][1]);
        }
        let cx = 0.5 * (x0 + x1);
        let cy = 0.5 * (y0 + y1);
        let rx = (0.5 * (x1 - x0) * sx).max(6.0);
        let ry = (0.5 * (y1 - y0) * sy).max(5.0);
        fill_smooth_ellipse(&mut prot, edge, cx, cy, rx, ry, 1.0);
    }
    prot
}
