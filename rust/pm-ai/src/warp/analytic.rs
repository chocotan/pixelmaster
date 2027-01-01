//! Analytic facial deformation. Geometry is in source pixels throughout a
//! sampling pass. Only the public anchor export needs the old float opcodes.

use super::{wire, FaceFrame, Protect};
use pm_render_contract::math::smoothstep;

type Point = [f32; 2];

pub(super) const ROTATION_LIMIT_RAD: f32 = 0.22;
pub(super) const STRETCH_LIMIT: Point = [0.32, 0.400000989];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EyeAxis {
    WidthNegative,
    WidthPositive,
    Height,
}

#[derive(Clone, Copy)]
pub(super) enum EyeMotion {
    /// Signed X/Y factors in the eye-line frame.
    Radial(Point),
    /// A single signed factor on a rotated axis in normalized image UV.
    Directed {
        axis: EyeAxis,
        factor: f32,
        radians: f32,
    },
}

#[derive(Clone, Copy)]
pub(super) enum Motion {
    Scale(f32),
    Push(Point),
    Rotate(f32), // radians
    Stretch(Point),
    Eye(EyeMotion),
}

#[derive(Clone, Copy)]
pub(super) struct WarpOp {
    pub(super) center: Point,
    pub(super) rx: f32,
    pub(super) ry: f32,
    pub(super) motion: Motion,
    pub(super) protect: Protect,
}

impl WarpOp {
    pub(super) fn new(center: Point, rx: f32, ry: f32, motion: Motion, protect: Protect) -> Self {
        Self {
            center,
            rx,
            ry,
            motion,
            protect,
        }
    }

    /// The legacy wire format divides centres by canvas dimensions. Radii
    /// and translation distances both use the shorter edge.
    fn normalized(mut self, [w, h]: Point) -> Self {
        let short = w.min(h);
        self.center = [self.center[0] / w, self.center[1] / h];
        self.rx /= short;
        self.ry /= short;
        if let Motion::Push([x, y]) = self.motion {
            self.motion = Motion::Push([x / short, y / short]);
        }
        self
    }
}

impl FaceFrame {
    pub(super) fn zones(&self) -> [[f32; 4]; 3] {
        [self.prot_eyes, self.prot_nose, self.prot_mouth]
    }

    fn normalized_zones(&self, [w, h]: Point) -> [[f32; 4]; 3] {
        let short = w.min(h);
        self.zones()
            .map(|[x, y, rx, ry]| [x / w, y / h, rx / short, ry / short])
    }
}

/// One face, one frame. Operations are evaluated in emission order, including
/// when their legacy representation would span several 28-operation blocks.
#[derive(Default)]
pub(super) struct AnalyticWarp {
    pub(super) source: Point,
    pub(super) direction: Point,
    pub(super) zones: [[f32; 4]; 3],
    pub(super) ops: Vec<WarpOp>,
}

impl AnalyticWarp {
    pub(super) fn prepare(mut ops: Vec<WarpOp>, frame: &FaceFrame, source: Point) -> Self {
        let [w, h] = source;
        if ops.is_empty() || w <= 0. || h <= 0. {
            return Self::default();
        }
        let [c, s] = frame.ex;
        let length = c.hypot(s);
        let direction = if length > 1e-4 {
            [c / length, s / length]
        } else {
            [1., 0.]
        };
        let short = w.min(h);
        let zones = frame
            .normalized_zones(source)
            .map(|[x, y, rx, ry]| [x * w, y * h, (rx * short).max(1.), (ry * short).max(1.)]);
        // Keep the original f32 normalization round trip once per face.
        // Converting directly from landmark pixels changes subpixel samples.
        for op in &mut ops {
            *op = op.normalized(source);
            op.center = [op.center[0] * w, op.center[1] * h];
            let min_px = if matches!(op.motion, Motion::Eye(_)) {
                1e-6
            } else {
                1.
            };
            op.rx = (op.rx * short).max(min_px);
            op.ry = (op.ry * short).max(min_px);
            if let Motion::Push([x, y]) = op.motion {
                op.motion = Motion::Push([x * short, y * short]);
            }
        }
        Self {
            source,
            direction,
            zones,
            ops,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
}

#[inline]
pub(super) fn eye_scale_delta(r: f32, factor: f32) -> f32 {
    let k = 1.0 - (1.0 - r) * factor.signum() * (0.5 * factor).powi(2);
    k * k - 1.0
}

#[inline]
pub(super) fn ellipse_keep(radius_sq: f32) -> f32 {
    smoothstep(
        wire::PROTECT_ELLIPSE_INNER_R2,
        wire::PROTECT_ELLIPSE_OUTER_R2,
        radius_sq,
    )
}

#[inline]
pub(super) fn protected_weight(mask: Protect, raw: f32) -> f32 {
    let strength = if mask.contains(Protect::SOFT_65) {
        wire::PROTECT_SOFT_STRENGTH
    } else {
        1.
    };
    1.0 - strength * (1.0 - raw)
}

/// C and Rust raw tables keep the original four-float rows and zero padding.
/// Flags are numeric integers in f32 slots, never bit-casts.
pub(super) fn anchor_tables(
    ops: &[WarpOp],
    frame: &FaceFrame,
    source: Point,
) -> Vec<wire::AnchorTable> {
    let zones = frame.normalized_zones(source);
    ops.chunks(wire::MAX_OPS)
        .map(|chunk| {
            let mut rows = [[0.; 4]; wire::ROWS_PER_FACE];
            rows[0] = [wire::SENTINEL, chunk.len() as f32, frame.ex[0], frame.ex[1]];
            rows[1..wire::HEADER_ROWS].copy_from_slice(&zones);
            for (op, pair) in chunk
                .iter()
                .zip(rows[wire::HEADER_ROWS..].chunks_exact_mut(wire::ROWS_PER_OP))
            {
                let op = op.normalized(source);
                let (kind, [x, y]) = match op.motion {
                    Motion::Scale(strength) => (wire::OP_SCALE, [strength, 0.]),
                    Motion::Push(delta) => (wire::OP_PUSH, delta),
                    Motion::Rotate(radians) => (wire::OP_ROTATE, [radians, 0.]),
                    Motion::Stretch(factors) => (wire::OP_ANISO_SCALE, factors),
                    Motion::Eye(EyeMotion::Radial(factors)) => (5., factors),
                    Motion::Eye(EyeMotion::Directed {
                        axis,
                        factor,
                        radians,
                    }) => {
                        let code = match axis {
                            EyeAxis::WidthNegative => 6.,
                            EyeAxis::WidthPositive => 7.,
                            EyeAxis::Height => 8.,
                        };
                        (code, [factor, radians])
                    }
                };
                pair[0] = [kind, op.center[0], op.center[1], op.protect.bits() as f32];
                pair[1] = [op.rx, op.ry, x, y];
            }
            rows
        })
        .collect()
}
