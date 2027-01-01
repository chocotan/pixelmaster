//! Couple thigh and calf once. The sign of the recovered net displacement,
//! including f32 rounding, chooses the budget and strip topology.
use super::{
    clearance::{self, Clearance},
    selection::Segments,
    GeometryError, LegNotApplicable, LegTopology, LongLegBudget, Scene, Stop,
    MAX_BACKGROUND_EXPANSION,
};

const MAX_POSITIVE_STRAIN: f32 = 0.65_f32;
const MIN_NEGATIVE_SPAN_RATIO: f32 = 0.35_f32;

pub(super) struct Plan {
    pub budget: LongLegBudget,
    pub topology: LegTopology,
    strengths: [f32; 2],
    thigh_len: f32,
    total_room: f32,
    clearance: Clearance,
}

pub(super) struct Targets {
    pub hip: f32,
    pub knee: f32,
    pub ankle: f32,
    pub down_shift: f32,
    pub up_shift: f32,
    pub head_band_along: f32,
    pub use_headroom: bool,
    pub has_sole_row: bool,
    pub bounded: bool,
}

pub(super) fn allocate(
    scene: &Scene<'_>,
    segments: &Segments,
    strengths: [f32; 2],
) -> Result<Plan, Stop> {
    let [t_eff, c_eff] = strengths;
    let geometry = segments.geometry;
    let (hip_along, knee_along, ankle_along) = (geometry.hip_y, geometry.knee_y, geometry.ankle_y);
    let ankle_low_along = geometry.lowest_ankle;
    let calf_active = segments.calf_active;
    let r_ref = geometry.torso_length;
    // Segment length proportions (suppressed segment never donates its budget to the other).
    let thigh_len = hip_along - knee_along;
    let calf_len_eff = if calf_active {
        knee_along - ankle_along
    } else {
        (knee_along - ankle_low_along).max(0.0)
    };
    let denominator = thigh_len + calf_len_eff;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(LegNotApplicable::InvalidTopology(GeometryError(
            "long-leg length denominator must be finite and positive",
        ))
        .into());
    }

    // Actual sole clearance (with resolution-scaled safety pad); never bypassed by off-canvas ankles.
    let desired_total = 0.30_f32 * r_ref;
    let clearance = clearance::measure(scene, segments, strengths, desired_total);
    let safe_room = clearance.floor;
    let safe_top_room = clearance.top;
    let total_room = safe_room + safe_top_room;
    let positive_total = desired_total.min(total_room);
    let make_budget = |total: f32| LongLegBudget {
        total,
        thigh: total * thigh_len / denominator,
        calf: total * calf_len_eff / denominator,
    };
    let positive_budget = make_budget(positive_total);
    let signed_budget = make_budget(desired_total);

    let net_probe = if positive_budget.total > 0.0 {
        t_eff * positive_budget.thigh + c_eff * positive_budget.calf
    } else {
        t_eff * signed_budget.thigh + c_eff * signed_budget.calf
    };
    if !net_probe.is_finite() {
        return Err(Stop::Overflow("long-leg net displacement overflow"));
    }

    let signed = net_probe < 0.0;
    let budget = if signed {
        signed_budget
    } else {
        positive_budget
    };
    let topology = if signed {
        LegTopology::SignedFixedBottom
    } else {
        LegTopology::RecoveredExtension
    };
    Ok(Plan {
        budget,
        topology,
        strengths,
        thigh_len,
        total_room,
        clearance,
    })
}

impl Plan {
    pub(super) fn targets(&self, segments: &Segments) -> Result<Targets, Stop> {
        let budget = self.budget;
        let [t_eff, c_eff] = self.strengths;
        let signed = self.topology == LegTopology::SignedFixedBottom;
        if !signed && budget.total <= 0.0 {
            return Err(LegNotApplicable::MarginUnavailable.into());
        }
        let hip_along = segments.geometry.hip_y;
        let knee_along = segments.geometry.knee_y;
        let ankle_along = segments.geometry.ankle_y;
        let thigh_len = self.thigh_len;
        let sole_along = segments.sole_along;
        let axis_len = segments.axis_len;
        let head_band_along = self.clearance.head_band;
        let mut thigh_shift = t_eff * budget.thigh;
        let mut calf_shift = c_eff * budget.calf;
        if !thigh_shift.is_finite() || !calf_shift.is_finite() {
            return Err(Stop::Overflow("long-leg target displacement overflow"));
        }

        let mut bounded = false;
        if !signed {
            let gain = self.extension_gain(segments, thigh_shift, calf_shift);
            if gain < 1.0 {
                thigh_shift *= gain;
                calf_shift *= gain;
                bounded = true;
            }
        }

        let has_sole_row = sole_along > 2.0 && sole_along < ankle_along - 2.0;
        let (down_shift, up_shift) =
            self.split_displacement(segments, thigh_shift + calf_shift, has_sole_row);
        let use_headroom = up_shift.abs() > 1e-4 && head_band_along < axis_len - 1.0;

        let hip_target = hip_along + up_shift;
        let knee_target = knee_along + up_shift - thigh_shift;
        let ankle_target = ankle_along + up_shift - thigh_shift - calf_shift;
        if ![
            thigh_shift,
            calf_shift,
            hip_target,
            knee_target,
            ankle_target,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(Stop::Overflow("long-leg target displacement overflow"));
        }

        // Anti-collapse guard for negative / mixed-sign shortening (guarantees zero folds).
        let actual_calf_span = knee_along - ankle_along;
        if (hip_target - knee_target) < MIN_NEGATIVE_SPAN_RATIO * thigh_len
            || (knee_target - ankle_target) < MIN_NEGATIVE_SPAN_RATIO * actual_calf_span
        {
            return Err(LegNotApplicable::InvalidTopology(GeometryError(
                "long-leg segment compression exceeds fold-free limit",
            ))
            .into());
        }
        Ok(Targets {
            hip: hip_target,
            knee: knee_target,
            ankle: ankle_target,
            down_shift,
            up_shift,
            head_band_along,
            use_headroom,
            has_sole_row,
            bounded,
        })
    }

    fn extension_gain(&self, segments: &Segments, thigh_shift: f32, calf_shift: f32) -> f32 {
        let total_room = self.total_room;
        let thigh_len = self.thigh_len;
        let calf_active = segments.calf_active;
        let knee_along = segments.geometry.knee_y;
        let ankle_along = segments.geometry.ankle_y;
        let mut gain = 1.0_f32;
        let total_shift = thigh_shift + calf_shift;
        if total_shift > total_room && total_shift > 0.0 {
            gain = gain.min(total_room / total_shift);
        }
        // Smooth strain cap preserves positive Jacobian margin standalone and paired with body_slim.
        if thigh_shift > MAX_POSITIVE_STRAIN * thigh_len {
            gain = gain.min((MAX_POSITIVE_STRAIN * thigh_len) / thigh_shift);
        }
        let actual_calf_span = knee_along - ankle_along;
        if calf_active && calf_shift > MAX_POSITIVE_STRAIN * actual_calf_span {
            gain = gain.min((MAX_POSITIVE_STRAIN * actual_calf_span) / calf_shift);
        }
        gain
    }

    fn split_displacement(
        &self,
        segments: &Segments,
        shift: f32,
        has_sole_row: bool,
    ) -> (f32, f32) {
        let sole_along = segments.sole_along;
        let axis_len = segments.axis_len;
        let head_band_along = self.clearance.head_band;
        let safe_room = self.clearance.floor;
        let safe_top_room = self.clearance.top;
        if self.topology == LegTopology::SignedFixedBottom {
            // A fixed bottom and a lifted ankle stretch the shoes when there is
            // no floor below them. Transfer only the excess lift to a rigid
            // downward translation from crown to hip. This keeps both requested
            // leg segment deltas intact, including the single-segment cases.
            let lift = -shift;
            let floor_room = if has_sole_row {
                sole_along * MAX_BACKGROUND_EXPANSION
            } else {
                0.0
            };
            let crown_room = (axis_len - head_band_along) * MAX_BACKGROUND_EXPANSION;
            let lower_torso = (lift - floor_room).clamp(0.0, crown_room);
            (lower_torso - lift, -lower_torso)
        } else {
            let total_shift = shift.max(0.0);
            let down = total_shift.min(safe_room);
            let up = (total_shift - down).clamp(0.0, safe_top_room);
            (down, up)
        }
    }
}
