//! Thigh and calf controls share a knee transition and per-leg contour scans.

use crate::anatomy::LocalLimbClass;
use crate::geometry::orient2d;

use super::{
    add, bounded_radius, dot, len, mix, mul, normal, normalize_cosine_overlaps, resolve_limb_class,
    scan_limb_half_edge, sub, unit, AnalyticOp, CosineControl, ForegroundBand, LimbProtection,
    LocalBodyShapingMask, ProtectFlags, SceneContext, KP_L_ANK, KP_L_HIP, KP_L_KNEE, KP_R_ANK,
    KP_R_HIP, KP_R_KNEE, P,
};

/// Find the farthest pixel of `cls` from `origin` inside the mask (used for cropped seated calves
/// whose ankles sit below the bottom frame border while upper calves are clearly visible).
fn infer_visible_limb_end(mask: &LocalBodyShapingMask, origin: P, cls: u8) -> Option<P> {
    let target_lbl = cls.saturating_mul(LocalLimbClass::ENCODED_LABEL_SCALE);
    let mw = mask.width as usize;
    let mh = mask.height as usize;
    let mut count = 0usize;
    let mut best_d2 = 0.0_f32;
    let mut best_p = origin;
    let mut sum_x = 0.0_f32;
    let mut sum_y = 0.0_f32;
    for y in (0..mh).step_by(2) {
        let row = y * mw;
        let py = mask.roi_origin[1] + (y as f32 + 0.5) * mask.source_from_mask[1];
        for x in (0..mw).step_by(2) {
            if mask.encoded_labels[row + x] != target_lbl {
                continue;
            }
            let px = mask.roi_origin[0] + (x as f32 + 0.5) * mask.source_from_mask[0];
            count += 1;
            sum_x += px;
            sum_y += py;
            let d2 = (px - origin[0]).powi(2) + (py - origin[1]).powi(2);
            if d2 > best_d2 {
                best_d2 = d2;
                best_p = [px, py];
            }
        }
    }
    if count < 45 || best_d2 < 900.0 {
        return None;
    }
    let centroid = [sum_x / count as f32, sum_y / count as f32];
    let dir = unit(sub(centroid, origin))?;
    let proj = dot(sub(best_p, origin), dir).max(len(sub(centroid, origin)) * 1.4);
    Some(add(origin, mul(dir, proj)))
}

type Bone = Option<(P, P)>;

struct Segment<const N: usize> {
    classes: [u8; 2],
    // (fraction along the bone, relative displacement).
    sections: [(f32, f32); N],
    scan_per_length: f32,
    min_scan_px: f32,
    max_scan_per_short_side: f32,
    min_half_width_px: f32,
    radius_per_half_width: f32,
    min_radius_px: f32,
    max_radius_per_short_side: f32,
    shift_per_half_width: f32,
    min_gap_area_ratio: f64,
}

const THIGH: Segment<4> = Segment {
    classes: [
        LocalLimbClass::LeftUpperLeg as u8,
        LocalLimbClass::RightUpperLeg as u8,
    ],
    sections: [(0.18, 0.78), (0.40, 1.0), (0.62, 1.0), (0.84, 0.88)],
    scan_per_length: 0.95,
    min_scan_px: 24.,
    max_scan_per_short_side: 0.30,
    min_half_width_px: 4.,
    radius_per_half_width: 1.45,
    min_radius_px: 14.,
    max_radius_per_short_side: 0.16,
    shift_per_half_width: 0.175,
    min_gap_area_ratio: 0.20,
};

const CALF: Segment<5> = Segment {
    classes: [
        LocalLimbClass::LeftLowerLeg as u8,
        LocalLimbClass::RightLowerLeg as u8,
    ],
    sections: [
        (0.02, 0.70),
        (0.24, 0.96),
        (0.46, 1.),
        (0.68, 0.90),
        (0.88, 0.72),
    ],
    scan_per_length: 0.75,
    min_scan_px: 18.,
    max_scan_per_short_side: 0.22,
    min_half_width_px: 3.5,
    radius_per_half_width: 1.50,
    min_radius_px: 12.,
    max_radius_per_short_side: 0.14,
    shift_per_half_width: 0.18,
    min_gap_area_ratio: 0.30,
};

#[derive(Clone, Copy)]
struct Section {
    center: P,
    normal: P,
    edges: [Option<P>; 2],
}

impl Section {
    // Identify the inward-facing contour from the measured opposite leg,
    // independent of image orientation, joint order and mask label order.
    fn facing(&self, other: &Self) -> Option<usize> {
        let span = dot(sub(other.center, self.center), self.normal);
        (span != 0.).then_some(usize::from(span < 0.))
    }

    fn rail(&self, other: &Self) -> Option<[P; 2]> {
        let i = self.facing(other)?;
        Some([self.edges[1 - i]?, self.edges[i]?])
    }
}

/// Twice the area in source pixels squared. A crossed or folded strip is
/// unsuitable for a gap estimate. Direct mask contacts are still checked.
fn strip_area([a, b]: [P; 2], [d, c]: [P; 2]) -> Option<f64> {
    let [a, b, c, d] = [a, b, c, d].map(|p| p.map(f64::from));
    let first = orient2d(a, b, c);
    let second = orient2d(a, c, d);
    (first * second >= 0.).then_some((first + second).abs())
}

/// The local parser supplies contour scans, not ordered anatomical rails.
/// Use the first and last complete paired sections to compare the gap and
/// leg areas over the same span. A single section cannot establish an area.
fn narrow_gap<const N: usize>(leg: &[Section; N], other: &[Section; N], ratio: f64) -> bool {
    let mut pairs = leg.iter().zip(other).filter_map(|(a, b)| {
        let [outer, inner] = a.rail(b)?;
        let [_, opposite] = b.rail(a)?;
        Some(([outer, inner], [inner, opposite]))
    });
    let (Some((first_leg, first_gap)), Some((last_leg, last_gap))) =
        (pairs.next(), pairs.next_back())
    else {
        return false;
    };
    match (
        strip_area(first_gap, last_gap),
        strip_area(first_leg, last_leg),
    ) {
        (Some(gap), Some(area)) => gap < ratio * area,
        _ => false,
    }
}

/// Probe half a mask cell beyond the scanned edge. Only an observed label
/// belonging to the other leg can veto a contact. The transition between the
/// same leg's thigh and calf remains available at the knee.
fn touches_leg(mask: &LocalBodyShapingMask, edge: P, outward: P, other: [Option<u8>; 2]) -> bool {
    let [dx, dy] = mask.source_from_mask;
    let per_px = (outward[0].abs() / dx).max(outward[1].abs() / dy);
    let [x, y] = add(edge, mul(outward, 0.5 / per_px));
    mask.sample_source_class(x, y)
        .ok()
        .flatten()
        .is_some_and(|class| other.contains(&Some(class)))
}

impl<const N: usize> Segment<N> {
    fn classes_for(&self, mask: &LocalBodyShapingMask, bones: [Bone; 2]) -> [Option<u8>; 2] {
        let labels = [0, 1].map(|i| {
            let (a, b) = bones[i]?;
            resolve_limb_class(mask, a, b, self.classes, bones[1 - i])
        });
        self.distinct(labels)
    }

    fn distinct(&self, labels: [Option<u8>; 2]) -> [Option<u8>; 2] {
        match labels {
            [Some(a), Some(b)] if a == b => self.classes.map(Some),
            _ => labels,
        }
    }

    fn scan(
        &self,
        ctx: &SceneContext<'_>,
        mask: &LocalBodyShapingMask,
        bone: Bone,
        label: Option<u8>,
    ) -> Option<[Section; N]> {
        let ((start, end), class) = (bone?, label?);
        let direction = sub(end, start);
        let n = normal(unit(direction)?);
        let max_scan = bounded_radius(
            len(direction) * self.scan_per_length,
            self.min_scan_px,
            ctx.sw.min(ctx.sh) * self.max_scan_per_short_side,
        );
        Some(self.sections.map(|(t, _)| {
            let joint = mix(start, end, t);
            let edges = [n, mul(n, -1.)]
                .map(|dir| scan_limb_half_edge(mask, joint, dir, class, max_scan, ctx.sw, ctx.sh));
            let center = match edges {
                [Some(a), Some(b)] => mix(a, b, 0.5),
                _ => joint,
            };
            Section {
                center,
                normal: n,
                edges,
            }
        }))
    }

    fn append(
        &self,
        probe: &LegProbe<'_>,
        [leg, other]: [Option<&[Section; N]>; 2],
        first_strength: f32,
        strength: f32,
        controls: &mut Vec<CosineControl>,
    ) -> bool {
        let Some(leg) = leg else { return false };
        let narrow = other.is_some_and(|opposite| narrow_gap(leg, opposite, self.min_gap_area_ratio));
        let mut hits = 0usize;
        for (index, slice) in leg.iter().enumerate() {
            let amount = if index == 0 { first_strength } else { strength };
            let (_, taper) = self.sections[index];
            for (side, edge) in slice.edges.iter().enumerate() {
                let Some(edge) = *edge else { continue };
                if narrow
                    && other.is_some_and(|opposite| slice.facing(&opposite[index]) == Some(side))
                {
                    continue;
                }
                let outward = if side == 0 {
                    slice.normal
                } else {
                    mul(slice.normal, -1.)
                };
                if touches_leg(probe.mask, edge, outward, probe.other_labels) {
                    continue;
                }
                hits += 1;
                if amount.abs() < 1e-4 {
                    continue;
                }
                let Some(inward) = unit(sub(slice.center, edge)) else {
                    continue;
                };
                let half_width = len(sub(edge, slice.center)).max(self.min_half_width_px);
                let radius = bounded_radius(
                    half_width * self.radius_per_half_width,
                    self.min_radius_px,
                    probe.short_side * self.max_radius_per_short_side,
                );
                let shift = half_width * self.shift_per_half_width * taper * amount;
                let protect = ProtectFlags {
                    face: true,
                    limbs: LimbProtection::Hands,
                    foreground: ForegroundBand::for_direction(amount > 0.),
                };
                if let Some(ctrl) = CosineControl::new(edge, inward, radius, shift, protect) {
                    controls.push(ctrl);
                }
            }
        }
        hits >= 2
    }
}

struct LegProbe<'a> {
    mask: &'a LocalBodyShapingMask,
    short_side: f32,
    other_labels: [Option<u8>; 2],
}

/// Unified Slim Legs (thigh + calf, bidirectional [-100, +100]).
pub(crate) fn build_slim_legs(
    ctx: &SceneContext<'_>,
    raw_thigh: f32,
    raw_calf: f32,
) -> (Option<AnalyticOp>, bool, bool, &'static str, &'static str) {
    let thigh = (raw_thigh / 100.).clamp(-1., 1.);
    let calf = (raw_calf / 100.).clamp(-1., 1.);
    let knee = 0.5 * (thigh + calf);
    let mut thigh_avail = false;
    let mut calf_avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some(mask) = pose.mask else { continue };
        let thighs = [
            pose.kps[KP_L_HIP].zip(pose.kps[KP_L_KNEE]),
            pose.kps[KP_R_HIP].zip(pose.kps[KP_R_KNEE]),
        ];
        let mut calves = [
            pose.kps[KP_L_KNEE].zip(pose.kps[KP_L_ANK]),
            pose.kps[KP_R_KNEE].zip(pose.kps[KP_R_ANK]),
        ];
        let thigh_labels = THIGH.classes_for(mask, thighs);
        let mut calf_labels = CALF.classes_for(mask, calves);
        // Keep the visible calf of a seated or cropped subject when its ankle
        // is missing. Do not require the other leg to be visible.
        for (i, joint) in [KP_L_KNEE, KP_R_KNEE].into_iter().enumerate() {
            if calves[i].is_none() {
                if let Some(knee) = pose.kps[joint] {
                    let class = CALF.classes[i];
                    if let Some(end) = infer_visible_limb_end(mask, knee, class) {
                        calves[i] = Some((knee, end));
                        calf_labels[i] = Some(class);
                    }
                }
            }
        }
        let calf_labels = CALF.distinct(calf_labels);
        let upper = [0, 1].map(|i| THIGH.scan(ctx, mask, thighs[i], thigh_labels[i]));
        let lower = [0, 1].map(|i| CALF.scan(ctx, mask, calves[i], calf_labels[i]));
        for i in [0, 1] {
            let other = 1 - i;
            let probe = LegProbe {
                mask,
                short_side: ctx.sw.min(ctx.sh),
                other_labels: [thigh_labels[other], calf_labels[other]],
            };
            let mut leg_controls = Vec::new();
            thigh_avail |= THIGH.append(
                &probe,
                [upper[i].as_ref(), upper[other].as_ref()],
                thigh,
                thigh,
                &mut leg_controls,
            );
            calf_avail |= CALF.append(
                &probe,
                [lower[i].as_ref(), lower[other].as_ref()],
                knee,
                calf,
                &mut leg_controls,
            );
            normalize_cosine_overlaps(&mut leg_controls);
            controls.extend(leg_controls);
        }
    }
    let op = AnalyticOp::cosine_additive(controls);
    let t_reason = if thigh_avail {
        "smooth meshless cosine thigh warp"
    } else {
        "no visible thigh mask/keypoints"
    };
    let c_reason = if calf_avail {
        "smooth meshless cosine calf warp"
    } else {
        "no visible calf mask/keypoints"
    };
    (op, thigh_avail, calf_avail, t_reason, c_reason)
}
