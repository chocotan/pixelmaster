//! 8033-style corner deformation on the local landmark fit. Both recipe
//! controls move the same vertices once, before the final pose adjustment.
//! PM uses its own local patches and weak-perspective projection.
use super::encode::{op_push, FaceMetrics, LM_MOUTH_CORNER_L, LM_MOUTH_CORNER_R};
use crate::analyzer::PhotoAnalysis;
use crate::warp::{
    add2,
    dense::{cranial_mesh_common::TriangleGridIndex, SemanticWarpGuard},
    dot, len, mul, sub, FaceFrame, LiquifyParams, WarpOp, PROTECT_EYES, PROTECT_NOSE,
    PROTECT_SEM_HEAD, PROTECT_SEM_TEETH,
};
use crate::Face;
use pm_render_contract::semantics::LocalToneSemantic;

type Point = [f32; 2];

fn degrees(p: &LiquifyParams) -> [f32; 2] {
    [p.smile, p.smile_3d].map(|v| {
        let d = 0.9 * (v / 100.).clamp(0., 1.);
        if d > 0.001 {
            d
        } else {
            0.
        }
    })
}

// Intersection of the vertical lip line and the inner commissures, measured
// along the latter. Q starts at index 1, while the native slice starts at 0.
fn lip_ratio(lm: &[Point]) -> f32 {
    let cross = |a: Point, b: Point| a[0] * b[1] - a[1] * b[0];
    let vertical = sub(lm[89], lm[78]);
    let det = cross(sub(lm[101], lm[95]), vertical);
    let num = cross(sub(lm[78], lm[95]), vertical);
    if det.abs() <= 1e-8 || num == det {
        1.
    } else {
        (num / (det - num)).abs()
    }
}

struct Target {
    enabled: [bool; 2],
    basic: Point,
    projected: Point,
    shear: f32,
}

impl Target {
    fn new(face: &Face, [basic, volume]: [f32; 2]) -> Option<Self> {
        if basic == 0. && volume == 0. {
            return None;
        }
        let [pitch, yaw, _] = face.pose_euler.unwrap_or_default();
        if !pitch.is_finite() || !yaw.is_finite() || yaw.abs() >= 45. {
            return None;
        }
        let ratio = if let Some(lm) = face.landmarks_194.as_deref() {
            if lm.len() < 142 || !lm[..142].iter().flatten().all(|v| v.is_finite()) {
                return None;
            }
            let mid = mul(add2(lm[21], lm[39]), 0.5);
            let l = len(sub(lm[109], mid));
            let r = len(sub(lm[141], mid));
            if l.min(r) <= 0. {
                return None;
            }
            let score = 1. - (l.max(r) / l.min(r) - 2.500_01).clamp(0., 1.);
            if score <= 0.01 {
                return None;
            }
            lip_ratio(lm)
        } else {
            1.
        };
        // PM yaw is positive when the nose points towards image left. The
        // visible right commissure then belongs to the negative camera yaw.
        let a = -yaw;
        let enabled = if a > 28.42 {
            [true, false]
        } else if a < -28.42 || ratio >= 5.05 {
            [false, true]
        } else if ratio <= 0.000_999_994 {
            [true, false]
        } else {
            [true, true]
        };
        // The two PM controls retain their distinct gains in half-mouth units.
        // Project the broader target's local (dx,dy,0) with Ry * Rx. The eye
        // basis supplies roll; Z is fixed for this weak-perspective fit.
        let (sp, cp) = pitch.to_radians().sin_cos();
        let (sy, cy) = a.to_radians().sin_cos();
        Some(Self {
            enabled,
            basic: [basic * 0.048, -basic * 0.105],
            projected: [volume * 0.065 * cy, -volume * 0.125 * cp],
            shear: -volume * 0.125 * sy * sp,
        })
    }

    fn delta(&self, frame: &FaceFrame, side: usize, r2: f32) -> Point {
        let sign = if side == 0 { -1. } else { 1. };
        let weight = |radius: f32| (1. - r2 / (radius * radius)).max(0.).powi(3);
        let local = mul(self.basic, weight(0.62));
        let broad = weight(0.9);
        let x = sign * local[0] + broad * (sign * self.projected[0] + self.shear);
        let y = local[1] + broad * self.projected[1];
        add2(mul(frame.ex, x), mul(frame.ey, y))
    }
}

pub(in crate::warp) struct SmileField {
    mesh: TriangleGridIndex,
    lip_center: Point,
    inner_radius: f32,
}

impl SmileField {
    pub(in crate::warp) fn take(
        face: &Face,
        p: &mut LiquifyParams,
        analysis: &PhotoAnalysis,
        face_index: usize,
    ) -> Option<Self> {
        let lm = face.landmarks_194.as_deref()?;
        // A rejected native face must not be retried as a 106-point push.
        let degree = degrees(p);
        p.smile = 0.;
        p.smile_3d = 0.;
        let target = Target::new(face, degree)?;
        let frame = FaceFrame::from_face(face)?;
        let half = 0.5 * len(sub(lm[83], lm[73]));
        let lip_center = mul(add2(lm[98], lm[104]), 0.5);
        let near = len(sub(lm[73], lip_center)).min(len(sub(lm[83], lip_center)));
        if half <= 0. || near <= 0. || !half.is_finite() || !near.is_finite() {
            return None;
        }

        let parsing = analysis.bank().and_then(|bank| {
            let slot = analysis
                .slot_faces()
                .iter()
                .position(|&i| i == face_index as i32)?;
            (slot < bank.slots()).then_some((bank, slot))
        });
        let mask = |[x, y]: Point| {
            let Some((bank, slot)) = parsing else {
                return 1.;
            };
            let w = analysis.proxy_width as i32;
            let h = analysis.proxy_height as i32;
            let i = ((x + 0.5) * w as f32 / analysis.source_width as f32).floor() as i32;
            let j = ((y + 0.5) * h as f32 / analysis.source_height as f32).floor() as i32;
            // Nine sparse taps in the selected face's parsing texture. The
            // eroded coverage scales vertices, never the sampled RGB.
            let mut alpha = 255u8;
            for dy in [-3, 0, 3] {
                for dx in [-3, 0, 3] {
                    let px = (i + dx).clamp(0, w - 1);
                    let py = (j + dy).clamp(0, h - 1);
                    let channels = bank.slot((py * w + px) as usize, slot);
                    alpha = alpha.min(channels[LocalToneSemantic::AllFace as usize]);
                }
            }
            f32::from(alpha) / 255.
        };

        // Two non-overlapping patches, each anchored on the measured corner.
        // The zero-displacement perimeter seals each patch to the source.
        const N: usize = 16;
        let mut src = Vec::with_capacity(2 * (N + 1).pow(2));
        let mut dst = Vec::with_capacity(src.capacity());
        let mut tris = Vec::with_capacity(4 * N * N);
        for (side, origin) in [lm[73], lm[83]].into_iter().enumerate() {
            if !target.enabled[side] {
                continue;
            }
            for j in 0..=N {
                for i in 0..=N {
                    let [u, v] = [i, j].map(|n| 0.9 * (2. * n as f32 / N as f32 - 1.));
                    let offset = add2(mul(frame.ex, u), mul(frame.ey, v));
                    let pt = add2(origin, mul(offset, half));
                    let d = target.delta(&frame, side, u * u + v * v);
                    let mut keep = 1.;
                    if d != [0.; 2] {
                        keep = mask(pt);
                        for [x, y, rx, ry] in [frame.prot_eyes, frame.prot_nose] {
                            let q = sub(pt, [x, y]);
                            let r2 =
                                (dot(q, frame.ex) / rx).powi(2) + (dot(q, frame.ey) / ry).powi(2);
                            let t = ((r2 - 0.8464) / (2.0164 - 0.8464)).clamp(0., 1.);
                            keep *= t * t * (3. - 2. * t);
                        }
                    }
                    let k = src.len() as u16;
                    src.push(pt);
                    dst.push(add2(pt, mul(d, half * keep)));
                    if i > 0 && j > 0 {
                        let a = k - (N + 1) as u16;
                        tris.push([a - 1, a, k]);
                        tris.push([a - 1, k, k - 1]);
                    }
                }
            }
        }
        if dst == src {
            return None;
        }
        Some(Self {
            mesh: TriangleGridIndex::build(&src, &dst, &tris, true),
            lip_center,
            inner_radius: near / 3.,
        })
    }

    pub(in crate::warp) fn bounds(&self) -> [f32; 4] {
        self.mesh.bounds()
    }

    pub(in crate::warp) fn eval(
        &self,
        x: f32,
        y: f32,
        guard: Option<&SemanticWarpGuard>,
        sx: f32,
        sy: f32,
    ) -> Point {
        let dst = [x, y];
        let [l, t, r, b] = self.bounds();
        if x < l || x > r || y < t || y > b {
            return dst;
        }
        let Some(src) = self.mesh.source_of(x, y) else {
            return dst;
        };
        // Closed lips have no teeth mask. Anchor the seam about its measured
        // midpoint, which can be far from the midpoint of the two corners.
        let allow = |[u, v]: Point| {
            let t = (len(sub([u, v], self.lip_center)) / self.inner_radius - 1.).clamp(0., 1.);
            let seam = t * t * (3. - 2. * t);
            let Some(guard) = guard else { return seam };
            let fx = (u + 0.5) * sx - 0.5;
            let fy = (v + 0.5) * sy - 0.5;
            let lock = guard
                .teeth_lock_at(fx, fy)
                .max(guard.solid_occ_at(fx, fy))
                .max(guard.glasses_lock_val_at(fx, fy))
                .max(guard.pure_bg_at(fx, fy));
            seam * guard.small_face_at(fx, fy) * (1. - lock).clamp(0., 1.)
        };
        add2(dst, mul(sub(src, dst), allow(dst).min(allow(src))))
    }
}

// Legacy anchors and 106-only sessions cannot carry the native mesh.
pub(super) fn collect_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let Some(target) = Target::new(m.face, degrees(p)) else {
        return;
    };
    let half = m.frame.mouth_half_w;
    for (side, lm) in [LM_MOUTH_CORNER_L, LM_MOUTH_CORNER_R]
        .into_iter()
        .enumerate()
    {
        if target.enabled[side] {
            ops.push(op_push(
                m.face.landmarks[lm],
                0.75 * half,
                0.75 * half,
                mul(target.delta(m.frame, side, 0.), half),
                PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD,
            ));
        }
    }
}
