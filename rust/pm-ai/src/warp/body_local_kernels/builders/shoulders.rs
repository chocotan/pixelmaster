//! Width and angle share a single silhouette scan per pose.
use super::{
    add, bounded_radius, dot, in_canvas, len, mul, normalize_cosine_overlaps, sub, unit,
    AnalyticOp, CosineControl, ForegroundBand, LimbProtection, ProtectFlags, SceneContext,
    ScenePose, KP_L_SH, KP_R_SH, P,
};
use crate::warp::LiquifyParams;

// G87 applies the signed square of the mapped degree (maximum 0.4).
// Our peak shifts already include the endpoint gain. Normalize by 0.4².
const MAX_DEGREE: f32 = 0.4;
const SKIP_DEGREE: f32 = 0.001;

fn response(percent: f32, min: f32) -> f32 {
    let amount = (percent / 100.0).clamp(min, 1.0);
    if (amount * MAX_DEGREE).abs() < SKIP_DEGREE {
        0.0
    } else {
        amount * amount.abs()
    }
}

struct Shoulders {
    midpoint: P,
    down: P,
    span: f32,
    edges: [(P, P); 2],
    short_edge: f32,
}

impl Shoulders {
    fn locate(ctx: &SceneContext<'_>, pose: &ScenePose<'_>) -> Option<Self> {
        let (midpoint, _, down, lat, _, span) = ctx.torso_frame(pose, false)?;
        let a = ctx.kp_near_canvas(pose, KP_L_SH, 0.12)?;
        let b = ctx.kp_near_canvas(pose, KP_R_SH, 0.12)?;
        // Order by the image's lateral axis, independent of the pose's facing.
        let [left, right] = if dot(sub(b, a), lat) >= 0.0 {
            [a, b]
        } else {
            [b, a]
        };
        let edges = [(left, mul(lat, -1.0)), (right, lat)].map(|(point, outward)| {
            let edge = ctx
                .march_edge(point, outward, span * 0.65, ctx.step, |q| {
                    ctx.is_person(pose, q)
                })
                .unwrap_or_else(|| add(point, mul(outward, 0.20 * span)));
            (
                [
                    edge[0].clamp(2.0, (ctx.sw - 3.0).max(2.0)),
                    edge[1].clamp(2.0, (ctx.sh - 3.0).max(2.0)),
                ],
                outward,
            )
        });
        Some(Self {
            midpoint,
            down,
            span,
            edges,
            short_edge: ctx.sw.min(ctx.sh),
        })
    }

    fn angle(
        &self,
        ctx: &SceneContext<'_>,
        side: usize,
        amount: f32,
        out: &mut Vec<CosineControl>,
    ) {
        // Estimate the sternal notch below the shoulder midpoint, along the torso axis.
        let notch = add(self.midpoint, mul(self.down, 0.22 * self.span));
        let (edge, _) = self.edges[side];
        let Some(direction) = unit(sub(edge, notch)) else {
            return;
        };
        let lower = add(edge, mul(self.down, 0.18 * self.span));
        let top_radius = bounded_radius(0.36 * self.span, 16.0, self.short_edge * 0.20);
        let lower_radius = bounded_radius(0.30 * self.span, 14.0, self.short_edge * 0.17);
        for (anchor, radius, weight) in [(edge, top_radius, 1.0_f32), (lower, lower_radius, 0.67)] {
            if in_canvas(anchor, ctx.sw, ctx.sh) {
                out.extend(CosineControl::new(
                    anchor,
                    direction,
                    radius,
                    0.075 * self.span * weight * amount,
                    protection(ForegroundBand::Wide),
                ));
            }
        }
    }

    fn width(
        &self,
        ctx: &SceneContext<'_>,
        side: usize,
        amount: f32,
        out: &mut Vec<CosineControl>,
    ) {
        // Offsets down the torso axis (fractions of shoulder span) and
        // calibrated gains for the project's three deltoid anchors.
        const OFFSETS: [f32; 3] = [-0.04, 0.14, 0.32];
        const EXPAND: [f32; 3] = [0.65, 1.00, 0.72];
        const CONTRACT: [f32; 3] = [0.95, 0.88, 0.75];
        let (edge, outward) = self.edges[side];
        // A static silhouette pins the sleeve during contraction. Let S1
        // reconstruct the exposed background after moving the garment.
        let (weights, foreground) = if amount < 0.0 {
            (CONTRACT, ForegroundBand::None)
        } else {
            (EXPAND, ForegroundBand::Wide)
        };
        let radius = bounded_radius(0.44 * self.span, 18.0, self.short_edge * 0.24);
        let shift = 0.095 * self.span * amount;
        let protect = protection(foreground);
        for (offset, weight) in OFFSETS.into_iter().zip(weights) {
            let anchor = add(edge, mul(self.down, offset * self.span));
            if !in_canvas(anchor, ctx.sw, ctx.sh)
                || len(sub(anchor, self.midpoint)) < 0.25 * self.span
            {
                continue;
            }
            out.extend(CosineControl::new(
                anchor,
                outward,
                radius,
                shift * weight,
                protect,
            ));
        }
    }
}

fn protection(foreground: ForegroundBand) -> ProtectFlags {
    ProtectFlags {
        face: true,
        limbs: LimbProtection::Hands,
        foreground,
    }
}

pub(crate) struct ShoulderOps {
    pub angle: Option<AnalyticOp>,
    pub widths: [Option<AnalyticOp>; 2],
    pub unavailable: Option<&'static str>,
}

pub(crate) fn build_shoulders(ctx: &SceneContext<'_>, p: &LiquifyParams) -> ShoulderOps {
    let angles = p.shoulder_angles().map(|v| response(v, 0.0));
    let widths = p.shoulder_widths().map(|v| response(v, -1.0));
    let mut angular = Vec::new();
    let mut lateral = [Vec::new(), Vec::new()];
    let mut available = false;
    if ctx.bank.is_some() {
        for pose in &ctx.poses {
            let Some(frame) = Shoulders::locate(ctx, pose) else {
                continue;
            };
            available = true;
            let mut local_angles = Vec::new();
            let mut local_widths = [Vec::new(), Vec::new()];
            for side in 0..2 {
                if angles[side] != 0.0 {
                    frame.angle(ctx, side, angles[side], &mut local_angles);
                }
                if widths[side] != 0.0 {
                    // Negative width precedes positive width. Each pass
                    // chooses its own gain and foreground protection band.
                    let pass = usize::from(widths[side] > 0.0);
                    frame.width(ctx, side, widths[side], &mut local_widths[pass]);
                }
            }
            normalize_cosine_overlaps(&mut local_angles);
            angular.extend(local_angles);
            for (output, mut controls) in lateral.iter_mut().zip(local_widths) {
                normalize_cosine_overlaps(&mut controls);
                output.extend(controls);
            }
        }
    }
    let unavailable = if ctx.bank.is_none() {
        Some("requires valid scene WholePerson bank")
    } else if !available {
        Some("missing visible shoulders")
    } else {
        None
    };
    ShoulderOps {
        angle: AnalyticOp::cosine_additive(angular),
        widths: lateral.map(AnalyticOp::cosine_additive),
        unavailable,
    }
}
