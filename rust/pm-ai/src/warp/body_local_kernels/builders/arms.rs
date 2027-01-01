//! Continuous upper-arm and forearm controls.

use super::{
    bounded_radius, mix, mul, normal, normalize_cosine_overlaps, resolve_limb_class,
    scan_limb_half_edge, sub, unit, AnalyticOp, CosineControl, ForegroundBand, LimbProtection,
    LocalBodyShapingMask, ProtectFlags, SceneContext, KP_L_ELB, KP_L_SH, KP_L_WRI, KP_R_ELB,
    KP_R_SH, KP_R_WRI, P,
};
use crate::anatomy::LocalLimbClass;
use crate::warp::kernel::distance;

const UPPER_ARM_SLICES: &[f32] = &[0.22, 0.50, 0.78, 0.96];
const FOREARM_SLICES: &[f32] = &[0.16, 0.44, 0.72];
const UPPER_ARM_CLASSES: [u8; 2] = [
    LocalLimbClass::LeftUpperArm as u8,
    LocalLimbClass::RightUpperArm as u8,
];
const FOREARM_CLASSES: [u8; 2] = [
    LocalLimbClass::LeftLowerArm as u8,
    LocalLimbClass::RightLowerArm as u8,
];

// These scales use the measured mask cross-section. Keep that calibration
// until ordered 69-point body contours provide the six anchor spacings.
const RADIUS_PER_HALF_WIDTH: f32 = 1.55;
const SHIFT_PER_HALF_WIDTH: f32 = 0.17;

struct HeadCircle {
    center: P,
    radius: f32,
}

impl HeadCircle {
    fn from_axis((base, crown): (P, P)) -> Self {
        Self {
            center: mix(base, crown, 0.5),
            radius: 0.25 * distance(base, crown),
        }
    }

    /// P7 reduces support from 3kh to 2kh once. Tangency is allowed.
    /// The target moves with the support radius, preserving the signed gain.
    fn fit(&self, edge: P, radius: f32, shift: f32) -> Option<(f32, f32)> {
        let d = distance(edge, self.center);
        if d >= self.radius + radius {
            return Some((radius, shift));
        }
        const REDUCED_SUPPORT: f32 = 2.0 / 3.0;
        let reduced = radius * REDUCED_SUPPORT;
        (d >= self.radius + reduced).then_some((reduced, shift * REDUCED_SUPPORT))
    }
}

#[derive(Default)]
struct ArmSegment {
    hits: usize,
    controls: Vec<CosineControl>,
}

struct ArmProbe<'a> {
    mask: &'a LocalBodyShapingMask,
    canvas: P,
    strength: f32,
    head: Option<HeadCircle>,
}

type Bone = Option<(P, P)>;

impl ArmProbe<'_> {
    /// Missing bones or contours leave the other segment usable. Only a
    /// persistent head overlap rejects the entire arm.
    fn segment(
        &self,
        bone: Bone,
        other: Bone,
        classes: [u8; 2],
        slices: &[f32],
    ) -> Option<ArmSegment> {
        let mut segment = ArmSegment::default();
        let Some((a, b)) = bone else {
            return Some(segment);
        };
        let Some(cls) = resolve_limb_class(self.mask, a, b, classes, other) else {
            return Some(segment);
        };
        let Some(down) = unit(sub(b, a)) else {
            return Some(segment);
        };
        let n = normal(down);
        let [sw, sh] = self.canvas;
        let short_side = sw.min(sh);
        let max_scan = bounded_radius(distance(a, b) * 0.65, 14.0, short_side * 0.14);
        for &t in slices {
            let center = mix(a, b, t);
            let scan = |dir| scan_limb_half_edge(self.mask, center, dir, cls, max_scan, sw, sh);
            let edges = [scan(n), scan(mul(n, -1.0))];
            let slice_center = match edges {
                [Some(p1), Some(p2)] => mix(p1, p2, 0.5),
                _ => center,
            };
            for edge in edges.into_iter().flatten() {
                segment.hits += 1;
                let Some(inward) = unit(sub(slice_center, edge)) else {
                    continue;
                };
                let half_width = distance(edge, slice_center).max(3.0);
                let radius =
                    bounded_radius(half_width * RADIUS_PER_HALF_WIDTH, 10.0, short_side * 0.10);
                let shift = half_width * SHIFT_PER_HALF_WIDTH * self.strength;
                let (radius, shift) = match &self.head {
                    Some(head) => head.fit(edge, radius, shift)?,
                    None => (radius, shift),
                };
                if self.strength.abs() < 1e-4 {
                    continue;
                }
                let protect = ProtectFlags {
                    face: true,
                    limbs: LimbProtection::Hands,
                    foreground: ForegroundBand::for_direction(self.strength > 0.0),
                };
                if let Some(ctrl) = CosineControl::new(edge, inward, radius, shift, protect) {
                    segment.controls.push(ctrl);
                }
            }
        }
        normalize_cosine_overlaps(&mut segment.controls);
        Some(segment)
    }

    fn arm(&self, [upper, forearm]: [Bone; 2], other: [Bone; 2]) -> Option<[ArmSegment; 2]> {
        Some([
            self.segment(upper, other[0], UPPER_ARM_CLASSES, UPPER_ARM_SLICES)?,
            self.segment(forearm, other[1], FOREARM_CLASSES, FOREARM_SLICES)?,
        ])
    }
}

/// Slim Arm (`slim_arm`, bidirectional `[-100, +100]`, continuous elbow).
pub(crate) fn build_slim_arm(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    let strength = (raw / 100.0).clamp(-1.0, 1.0);
    let mut available = false;
    let mut blocked = false;
    let mut controls = Vec::new();
    for pose in &ctx.poses {
        let Some(mask) = pose.mask else { continue };
        let probe = ArmProbe {
            mask,
            canvas: [ctx.sw, ctx.sh],
            strength,
            head: ctx.head_axis(pose).map(HeadCircle::from_axis),
        };
        let left = [
            pose.kps[KP_L_SH].zip(pose.kps[KP_L_ELB]),
            pose.kps[KP_L_ELB].zip(pose.kps[KP_L_WRI]),
        ];
        let right = [
            pose.kps[KP_R_SH].zip(pose.kps[KP_R_ELB]),
            pose.kps[KP_R_ELB].zip(pose.kps[KP_R_WRI]),
        ];
        let l = probe.arm(left, right);
        let r = probe.arm(right, left);
        blocked |= l.is_none() || r.is_none();
        // Preserve the original floating-point accumulation order.
        let [l_upper, l_forearm] = l.unwrap_or_default();
        let [r_upper, r_forearm] = r.unwrap_or_default();
        for segment in [l_upper, r_upper, l_forearm, r_forearm] {
            available |= segment.hits >= 2;
            controls.extend(segment.controls);
        }
    }
    let reason = if available {
        "smooth meshless cosine arm warp"
    } else if blocked {
        "arm support overlaps head after radius reduction"
    } else {
        "no visible arm mask/keypoints"
    };
    (AnalyticOp::cosine_additive(controls), available, reason)
}
