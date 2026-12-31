//! Recovered CPU geometry only; this module does not infer missing pose geometry.
//!
//! Long-leg coordinates use a bottom-left origin, with `y_bottom = H - y_top`
//! (no `H - 1`). Each horizontal line has endpoints x=0 and x=W, so the inverse
//! is identical across a row. Rendered thigh/calf strengths are supplied directly;
//! parent/child parameter coupling is deliberately outside this module.
//!
//! Height support stops at person length, item selection, margins and ratio.
//! Orientation angles and the three height crop cases still need recovery.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryError(pub &'static str);

impl fmt::Display for GeometryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for GeometryError {}

fn validate_canvas(width: f32, height: f32) -> Result<(), GeometryError> {
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Err(GeometryError(
            "canvas dimensions must be finite and positive",
        ));
    }
    Ok(())
}

/// Already-recovered geometry, in source pixels. No fixed-band fallback is used.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongLegGeometry {
    pub hip_y: f32,
    pub knee_y: f32,
    pub ankle_y: f32,
    /// B, the recovered torso length.
    pub torso_length: f32,
    /// A, the lowest ankle's bottom-up coordinate, not necessarily `ankle_y`.
    pub lowest_ankle: f32,
    /// Calf length from the recovered selected side; do not average both sides.
    pub selected_calf_length: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LongLegBudget {
    pub total: f32,
    pub thigh: f32,
    pub calf: f32,
}

/// Compute D, Dt and Dc without applying rendered strengths.
pub fn long_leg_budget(geometry: LongLegGeometry) -> Result<LongLegBudget, GeometryError> {
    let LongLegGeometry {
        hip_y,
        knee_y,
        ankle_y,
        torso_length,
        lowest_ankle,
        selected_calf_length,
    } = geometry;
    if ![
        hip_y,
        knee_y,
        ankle_y,
        torso_length,
        lowest_ankle,
        selected_calf_length,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(GeometryError("long-leg geometry must be finite"));
    }
    if torso_length < 0.0 || selected_calf_length < 0.0 {
        return Err(GeometryError("recovered lengths must be nonnegative"));
    }
    if hip_y <= knee_y || knee_y <= ankle_y {
        return Err(GeometryError(
            "long-leg source lines require hip > knee > ankle",
        ));
    }
    let thigh_length = (hip_y - knee_y).abs();
    let calf_length = (knee_y - ankle_y).abs();
    let denominator = thigh_length + calf_length;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(GeometryError(
            "long-leg length denominator must be finite and positive",
        ));
    }
    let desired = 0.30_f32 * torso_length;
    let total = if lowest_ankle > 0.0 {
        let reserve = 0.44_f32 * selected_calf_length;
        desired.min(lowest_ankle - reserve).max(0.0)
    } else {
        desired.max(0.0)
    };
    let thigh = total * thigh_length / denominator;
    let calf = total * calf_length / denominator;
    if ![total, thigh, calf].iter().all(|v| v.is_finite()) {
        return Err(GeometryError("long-leg budget overflow"));
    }
    Ok(LongLegBudget { total, thigh, calf })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LongLegScheme {
    /// Source lines [hip, knee, ankle, 0].
    Scheme1,
    /// Source lines [hip, knee, ankle]; there is no bottom strip.
    Scheme2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizontalControlLine {
    pub source_y: f32,
    pub target_y: f32,
}

/// An invertible strip mesh. Lines and dimensions cannot be mutated after validation.
#[derive(Debug, Clone, PartialEq)]
pub struct LongLegMesh {
    width: f32,
    height: f32,
    lines: Vec<HorizontalControlLine>,
    budget: LongLegBudget,
}

impl LongLegMesh {
    /// `thigh` and `calf` are rendered t/c, including any coupling recovered upstream.
    /// Negative strengths are supported whenever every target strip stays ordered.
    /// `Ok(None)` means zero effective displacement; caller keeps its existing UVs.
    pub fn new(
        width: f32,
        height: f32,
        geometry: LongLegGeometry,
        scheme: LongLegScheme,
        thigh: f32,
        calf: f32,
    ) -> Result<Option<Self>, GeometryError> {
        validate_canvas(width, height)?;
        if !thigh.is_finite() || !calf.is_finite() {
            return Err(GeometryError("rendered long-leg strengths must be finite"));
        }
        let budget = long_leg_budget(geometry)?;
        let thigh_shift = thigh * budget.thigh;
        let calf_shift = calf * budget.calf;
        let mut lines = vec![
            HorizontalControlLine {
                source_y: geometry.hip_y,
                target_y: geometry.hip_y,
            },
            HorizontalControlLine {
                source_y: geometry.knee_y,
                target_y: geometry.knee_y - thigh_shift,
            },
            HorizontalControlLine {
                source_y: geometry.ankle_y,
                target_y: geometry.ankle_y - thigh_shift - calf_shift,
            },
        ];
        if scheme == LongLegScheme::Scheme1 {
            lines.push(HorizontalControlLine {
                source_y: 0.0,
                target_y: -thigh_shift - calf_shift,
            });
        }
        if !lines.iter().all(|line| line.target_y.is_finite()) {
            return Err(GeometryError("long-leg target line overflow"));
        }
        for pair in lines.windows(2) {
            let source_span = pair[0].source_y - pair[1].source_y;
            let target_span = pair[0].target_y - pair[1].target_y;
            if !source_span.is_finite()
                || !target_span.is_finite()
                || source_span <= 0.0
                || target_span <= 0.0
            {
                return Err(GeometryError(
                    "long-leg mesh lines cross or form a degenerate strip",
                ));
            }
        }
        if lines.iter().all(|line| line.source_y == line.target_y) {
            return Ok(None);
        }
        Ok(Some(Self {
            width,
            height,
            lines,
            budget,
        }))
    }

    /// Each line spans exactly x=0 to x=`width`; there is no person-X fade.
    pub fn control_lines(&self) -> &[HorizontalControlLine] {
        &self.lines
    }

    pub fn budget(&self) -> LongLegBudget {
        self.budget
    }

    /// Target-to-source map, including strip boundaries. Outside the target mesh,
    /// return None so the caller can keep its existing UV, alpha and background.
    /// Mesh y coordinates may extend outside the canvas and are not clamped here.
    pub fn inverse_bottom_up(&self, destination: [f32; 2]) -> Option<[f32; 2]> {
        self.inverse(destination, false)
    }

    /// Same inverse in continuous top-left pixel coordinates: y_bottom = H-y_top.
    pub fn inverse_top_left(&self, destination: [f32; 2]) -> Option<[f32; 2]> {
        // Convert the lines, since f32 H-(H-y) can move an endpoint outside its strip.
        self.inverse(destination, true)
    }

    fn inverse(&self, destination: [f32; 2], top_left: bool) -> Option<[f32; 2]> {
        let [x, y] = destination;
        if !x.is_finite() || !y.is_finite() || x < 0.0 || x > self.width {
            return None;
        }
        let coordinate = |y| if top_left { self.height - y } else { y };
        for pair in self.lines.windows(2) {
            let target_y = coordinate(pair[0].target_y);
            let target_next = coordinate(pair[1].target_y);
            if y < target_y.min(target_next) || y > target_y.max(target_next) {
                continue;
            }
            let target_span = target_next - target_y;
            let source_y = coordinate(pair[0].source_y);
            let source_span = coordinate(pair[1].source_y) - source_y;
            if !target_span.is_finite()
                || !source_span.is_finite()
                || target_span == 0.0
                || source_span == 0.0
            {
                return None;
            }
            let source_y = source_y + (y - target_y) / target_span * source_span;
            return source_y.is_finite().then_some([x, source_y]);
        }
        None
    }
}

/// Dominant anatomical leg axis orientation in image space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegOrientation {
    /// Upright subject: head toward top (`y = 0`), feet toward bottom (`y = H`).
    VerticalDown,
    /// Inverted subject: head toward bottom (`y = H`), feet toward top (`y = 0`).
    VerticalUp,
    /// Reclining subject: head toward left (`x = 0`), feet toward right (`x = W`).
    HorizontalRight,
    /// Reclining subject: head toward right (`x = W`), feet toward left (`x = 0`).
    HorizontalLeft,
}

impl LegOrientation {
    /// Length of the canvas along the leg-extension axis (`H` for vertical, `W` for horizontal).
    pub fn axis_len(self, canvas: [f32; 2]) -> f32 {
        match self {
            Self::VerticalDown | Self::VerticalUp => canvas[1],
            Self::HorizontalRight | Self::HorizontalLeft => canvas[0],
        }
    }

    /// Length of the canvas perpendicular to the leg-extension axis.
    pub fn cross_len(self, canvas: [f32; 2]) -> f32 {
        match self {
            Self::VerticalDown | Self::VerticalUp => canvas[0],
            Self::HorizontalRight | Self::HorizontalLeft => canvas[1],
        }
    }

    /// Unit vector pointing from head toward feet in top-left image coordinates.
    pub fn head_to_feet_unit(self) -> [f32; 2] {
        match self {
            Self::VerticalDown => [0.0, 1.0],
            Self::VerticalUp => [0.0, -1.0],
            Self::HorizontalRight => [1.0, 0.0],
            Self::HorizontalLeft => [-1.0, 0.0],
        }
    }

    pub fn is_horizontal(self) -> bool {
        matches!(self, Self::HorizontalRight | Self::HorizontalLeft)
    }

    /// Convert a continuous top-left point `[x, y]` into `[cross, along]`, where
    /// `along = 0` is the feet-side border and `along = axis_len` is the head-side border.
    pub fn to_oriented(self, [x, y]: [f32; 2], [w, h]: [f32; 2]) -> [f32; 2] {
        match self {
            Self::VerticalDown => [x, h - y],
            Self::VerticalUp => [x, y],
            Self::HorizontalRight => [y, w - x],
            Self::HorizontalLeft => [y, x],
        }
    }

    /// Convert `[cross, along]` back into continuous top-left coordinates `[x, y]`.
    pub fn from_oriented(self, [cross, along]: [f32; 2], [w, h]: [f32; 2]) -> [f32; 2] {
        match self {
            Self::VerticalDown => [cross, h - along],
            Self::VerticalUp => [cross, along],
            Self::HorizontalRight => [w - along, cross],
            Self::HorizontalLeft => [along, cross],
        }
    }
}

/// Five-row, ten-vertex full-span triangle-strip mesh supporting all four orientations.
///
/// Rows are stored strictly descending along the oriented foot-to-head axis:
/// `[far_edge (= axis_len), hip, knee, ankle, near_edge (= 0)]`.
/// Strip 0 (`far_edge .. hip`) is exact identity; strips 1..3 deform thigh, calf, and
/// translate or contract the foot/floor band continuously with zero folds.
#[derive(Debug, Clone, PartialEq)]
pub struct LongLegStripMesh {
    canvas: [f32; 2],
    orientation: LegOrientation,
    rows: [HorizontalControlLine; 5],
    /// Optional control row above the head crown (between far_edge and hip) for upward-headroom
    /// leg elongation when bottom sole clearance is exhausted or small.
    head_row: Option<HorizontalControlLine>,
    /// Optional 6th control row at the shoe sole (between ankle and near border) so negative
    /// leg shortening translates footwear rigidly and only expands pure floor below the soles.
    sole_row: Option<HorizontalControlLine>,
    budget: LongLegBudget,
}

impl LongLegStripMesh {
    /// Construct and validate a 5-row (10-vertex) oriented triangle-strip mesh.
    pub fn new(
        canvas: [f32; 2],
        orientation: LegOrientation,
        rows: [HorizontalControlLine; 5],
        budget: LongLegBudget,
    ) -> Result<Self, GeometryError> {
        Self::new_with_head_and_sole(canvas, orientation, rows, None, None, budget)
    }

    /// Construct and validate an oriented triangle-strip mesh with an optional rigid-shoe sole row.
    pub fn new_with_sole(
        canvas: [f32; 2],
        orientation: LegOrientation,
        rows: [HorizontalControlLine; 5],
        sole_row: Option<HorizontalControlLine>,
        budget: LongLegBudget,
    ) -> Result<Self, GeometryError> {
        Self::new_with_head_and_sole(canvas, orientation, rows, None, sole_row, budget)
    }

    /// Construct and validate an oriented triangle-strip mesh with optional upward-headroom
    /// crown row and rigid-shoe sole row.
    pub fn new_with_head_and_sole(
        canvas: [f32; 2],
        orientation: LegOrientation,
        rows: [HorizontalControlLine; 5],
        head_row: Option<HorizontalControlLine>,
        sole_row: Option<HorizontalControlLine>,
        budget: LongLegBudget,
    ) -> Result<Self, GeometryError> {
        validate_canvas(canvas[0], canvas[1])?;
        let axis = orientation.axis_len(canvas);
        let mut all_rows: Vec<HorizontalControlLine> = Vec::with_capacity(7);
        all_rows.push(rows[0]);
        if let Some(head) = head_row {
            all_rows.push(head);
        }
        all_rows.extend_from_slice(&rows[1..4]);
        if let Some(sole) = sole_row {
            all_rows.push(sole);
        }
        all_rows.push(rows[4]);
        if !all_rows
            .iter()
            .all(|r| r.source_y.is_finite() && r.target_y.is_finite())
        {
            return Err(GeometryError("long-leg strip rows must be finite"));
        }
        for pair in all_rows.windows(2) {
            let src_span = pair[0].source_y - pair[1].source_y;
            let dst_span = pair[0].target_y - pair[1].target_y;
            let conv_src = (axis - pair[1].source_y) - (axis - pair[0].source_y);
            let conv_dst = (axis - pair[1].target_y) - (axis - pair[0].target_y);
            if !src_span.is_finite()
                || !dst_span.is_finite()
                || src_span <= 0.0
                || dst_span <= 0.0
                || !conv_src.is_finite()
                || !conv_dst.is_finite()
                || conv_src <= 0.0
                || conv_dst <= 0.0
            {
                return Err(GeometryError(
                    "long-leg lines cross or collapse in f32 canvas coordinates",
                ));
            }
        }
        Ok(Self {
            canvas,
            orientation,
            rows,
            head_row,
            sole_row,
            budget,
        })
    }

    fn effective_rows(&self) -> Vec<HorizontalControlLine> {
        let mut v = Vec::with_capacity(7);
        v.push(self.rows[0]);
        if let Some(head) = self.head_row {
            v.push(head);
        }
        v.extend_from_slice(&self.rows[1..4]);
        if let Some(sole) = self.sole_row {
            v.push(sole);
        }
        v.push(self.rows[4]);
        v
    }

    pub fn orientation(&self) -> LegOrientation {
        self.orientation
    }

    /// All five rows `[far_edge, hip, knee, ankle, near_edge]` in oriented axis coordinates.
    pub fn rows(&self) -> &[HorizontalControlLine; 5] {
        &self.rows
    }

    /// The four active control lines `[hip, knee, ankle, near_edge]` in oriented axis coordinates.
    pub fn active_lines(&self) -> &[HorizontalControlLine] {
        &self.rows[1..5]
    }

    pub fn budget(&self) -> LongLegBudget {
        self.budget
    }

    /// Emit the exact 10-vertex 5-row triangle strip `(source_vertices, target_vertices)`
    /// in continuous top-left image coordinates, ordered from near (feet) edge to far (head) edge.
    pub fn strip_vertices(&self) -> ([[f32; 2]; 10], [[f32; 2]; 10]) {
        let cross = self.orientation.cross_len(self.canvas);
        let mut src = [[0.0_f32; 2]; 10];
        let mut dst = [[0.0_f32; 2]; 10];
        for (strip_idx, row) in self.rows.iter().rev().enumerate() {
            src[strip_idx * 2] = self.orientation.from_oriented([0.0, row.source_y], self.canvas);
            src[strip_idx * 2 + 1] = self
                .orientation
                .from_oriented([cross, row.source_y], self.canvas);
            dst[strip_idx * 2] = self.orientation.from_oriented([0.0, row.target_y], self.canvas);
            dst[strip_idx * 2 + 1] = self
                .orientation
                .from_oriented([cross, row.target_y], self.canvas);
        }
        (src, dst)
    }

    /// 1D forward evaluation along the oriented foot-to-head axis.
    pub fn forward_axis(&self, source_along: f32) -> f32 {
        if !source_along.is_finite() {
            return source_along;
        }
        let eff = self.effective_rows();
        if source_along >= eff[0].source_y {
            return source_along + (eff[0].target_y - eff[0].source_y);
        }
        for pair in eff.windows(2) {
            if source_along <= pair[0].source_y && source_along >= pair[1].source_y {
                if pair[0].source_y == pair[0].target_y && pair[1].source_y == pair[1].target_y {
                    return source_along;
                }
                let span = pair[0].source_y - pair[1].source_y;
                if span <= 0.0 {
                    return pair[0].target_y;
                }
                let t = (pair[0].source_y - source_along) / span;
                return pair[0].target_y + t * (pair[1].target_y - pair[0].target_y);
            }
        }
        // Extend below near edge by rigid bottom translation.
        source_along + (self.rows[4].target_y - self.rows[4].source_y)
    }

    /// Source-to-target map in continuous top-left coordinates.
    pub fn forward_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        self.map_top_left(point, false)
    }

    /// Target-to-source map in continuous top-left coordinates.
    pub fn inverse_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        self.map_top_left(point, true)
    }

    fn map_top_left(&self, [x, y]: [f32; 2], inverse: bool) -> Option<[f32; 2]> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let cross_max = self.orientation.cross_len(self.canvas);
        let axis_max = self.orientation.axis_len(self.canvas);
        let [cross, along_query] = self.orientation.to_oriented([x, y], self.canvas);
        if cross < 0.0 || cross > cross_max {
            return None;
        }
        // Transform endpoints in top-left/native axis order to avoid f32 endpoint cancellation.
        let invert_axis = matches!(
            self.orientation,
            LegOrientation::VerticalDown | LegOrientation::HorizontalRight
        );
        let native_coord = |along: f32| if invert_axis { axis_max - along } else { along };
        let q = if invert_axis {
            axis_max - along_query
        } else {
            along_query
        };
        let eff = self.effective_rows();
        for pair in eff.windows(2) {
            let (from0, to0) = if inverse {
                (native_coord(pair[0].target_y), native_coord(pair[0].source_y))
            } else {
                (native_coord(pair[0].source_y), native_coord(pair[0].target_y))
            };
            let (from1, to1) = if inverse {
                (native_coord(pair[1].target_y), native_coord(pair[1].source_y))
            } else {
                (native_coord(pair[1].source_y), native_coord(pair[1].target_y))
            };
            let lo = from0.min(from1);
            let hi = from0.max(from1);
            if q < lo || q > hi {
                continue;
            }
            let mapped = if q == from0 {
                to0
            } else if q == from1 {
                to1
            } else {
                to0 + (q - from0) / (from1 - from0) * (to1 - to0)
            };
            if !mapped.is_finite() {
                return None;
            }
            let out = match self.orientation {
                LegOrientation::VerticalDown | LegOrientation::VerticalUp => [cross, mapped],
                LegOrientation::HorizontalRight | LegOrientation::HorizontalLeft => [mapped, cross],
            };
            return Some(out);
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonBounds {
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
}

impl PersonBounds {
    fn validate(self) -> Result<(), GeometryError> {
        if ![self.min_x, self.max_x, self.min_y, self.max_y]
            .iter()
            .all(|v| v.is_finite())
            || self.min_x > self.max_x
            || self.min_y > self.max_y
        {
            return Err(GeometryError("person bounds must be finite and ordered"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonLength {
    /// Truncated diagonal of the recovered extrema, in pixels.
    pub length: f32,
    pub bounds: PersonBounds,
    pub qualifying_points: usize,
}

/// Reference getPersonLength for finite [y, x, score] points.
///
/// `getPersonLength@1a92038..1a920b5`: BOTH extrema require positive truncated
/// coordinates; only maxima require coordinate < extent. Empty retains the
/// original canvas-diagonal bug, coincidence returns -1. The imul/add at
/// 1a9216d..175 wrap in int32 BEFORE conversion to double sqrt/trunc. A negative
/// wrapped sum produces the x86 cvttsd2si indefinite value (i32::MIN).
/// Use `person_length` to reject nonphysical overflow and empty/single detections.
pub fn person_length_raw_reference(
    width: f32,
    height: f32,
    points_y_x_score: &[[f32; 3]],
) -> Result<PersonLength, GeometryError> {
    validate_canvas(width, height)?;
    if f64::from(width) > f64::from(i32::MAX)
        || f64::from(height) > f64::from(i32::MAX)
        || width < 1.0
        || height < 1.0
    {
        return Err(GeometryError(
            "person canvas must fit positive int32 extents",
        ));
    }
    // cvttss2si returns the indefinite integer for finite out-of-range inputs.
    let source_int = |value: f32| {
        let value = f64::from(value).trunc();
        if value < f64::from(i32::MIN) || value > f64::from(i32::MAX) {
            i32::MIN
        } else {
            value as i32
        }
    };
    let (width, height) = (width as i32, height as i32);
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (width, 0_i32, height, 0_i32);
    let mut qualifying_points = 0;
    for &[y, x, score] in points_y_x_score {
        if ![y, x, score].iter().all(|v| v.is_finite()) {
            return Err(GeometryError(
                "person points must have finite y, x and score",
            ));
        }
        if score < 0.5_f32 {
            continue;
        }
        qualifying_points += 1;
        let (x, y) = (source_int(x), source_int(y));
        if x > 0 {
            if x < width {
                max_x = max_x.max(x);
            }
            min_x = min_x.min(x);
        }
        if y > 0 {
            if y < height {
                max_y = max_y.max(y);
            }
            min_y = min_y.min(y);
        }
    }
    let dx = max_x.wrapping_sub(min_x).wrapping_abs();
    let dy = max_y.wrapping_sub(min_y).wrapping_abs();
    let square = dx.wrapping_mul(dx).wrapping_add(dy.wrapping_mul(dy));
    let length = if dx == 0 && dy == 0 {
        -1
    } else if square < 0 {
        i32::MIN
    } else {
        f64::from(square).sqrt().trunc() as i32
    };
    Ok(PersonLength {
        length: length as f32,
        bounds: PersonBounds {
            min_x: min_x as f32,
            max_x: max_x as f32,
            min_y: min_y as f32,
            max_y: max_y as f32,
        },
        qualifying_points,
    })
}

/// Safe entry point: empty/single-point detections are not real person lengths.
/// Other extrema rules stay identical to the recovered reference.
pub fn person_length(
    width: f32,
    height: f32,
    points_y_x_score: &[[f32; 3]],
) -> Result<PersonLength, GeometryError> {
    person_length_if_available(width, height, points_y_x_score)?.ok_or(GeometryError(
        "person length requires at least two nondegenerate qualifying points",
    ))
}

pub(crate) fn person_length_if_available(
    width: f32,
    height: f32,
    points_y_x_score: &[[f32; 3]],
) -> Result<Option<PersonLength>, GeometryError> {
    let result = person_length_raw_reference(width, height, points_y_x_score)?;
    let dx = f64::from(result.bounds.max_x) - f64::from(result.bounds.min_x);
    let dy = f64::from(result.bounds.max_y) - f64::from(result.bounds.min_y);
    if dx * dx + dy * dy > f64::from(i32::MAX) {
        return Err(GeometryError("person length int32 squared-sum overflow"));
    }
    if points_y_x_score.iter().any(|point| {
        point[..2].iter().any(|&v| {
            f64::from(v).trunc() < f64::from(i32::MIN) || f64::from(v).trunc() > f64::from(i32::MAX)
        })
    }) {
        return Err(GeometryError("person coordinate int32 conversion overflow"));
    }
    if result.qualifying_points < 2 || result.length <= 0.0 {
        return Ok(None);
    }
    result.bounds.validate()?;
    Ok(Some(result))
}

/// Recovered multi-stretch record; orientation is an opaque recovered code.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StretchItem {
    pub start: f32,
    pub end: f32,
    pub orientation: i32,
    pub index: usize,
}

/// Require nonzero people and uniform orientation; select the whole item with
/// largest start, retaining the first item on ties. Never average or union ends.
pub fn select_multi_stretch_item(
    people_count: usize,
    items: &[StretchItem],
) -> Result<&StretchItem, GeometryError> {
    let mut selected = items
        .first()
        .ok_or(GeometryError("multi-stretch needs at least one item"))?;
    if people_count == 0 {
        return Err(GeometryError("multi-stretch needs at least one person"));
    }
    for item in items {
        if !item.start.is_finite() || !item.end.is_finite() {
            return Err(GeometryError("stretch item endpoints must be finite"));
        }
        if item.orientation != selected.orientation {
            return Err(GeometryError("multi-stretch orientations differ"));
        }
        if item.start > selected.start {
            selected = item;
        }
    }
    Ok(selected)
}

/// Reject only when BOTH recovered margins are strictly below their thresholds.
pub fn height_margin_allows(
    width: f32,
    height: f32,
    bounds: PersonBounds,
    person_length: f32,
    bottom_out_edge: bool,
) -> Result<bool, GeometryError> {
    validate_canvas(width, height)?;
    bounds.validate()?;
    if !person_length.is_finite() || person_length <= 0.0 {
        return Err(GeometryError(
            "margin gate requires a finite positive person length",
        ));
    }
    let margin_x = width + bounds.min_x - bounds.max_x;
    let margin_y = height + bounds.min_y
        - if bottom_out_edge {
            height
        } else {
            bounds.max_y
        };
    if !margin_x.is_finite() || !margin_y.is_finite() {
        return Err(GeometryError("height margin overflow"));
    }
    Ok(!(margin_x < 0.18_f32 * person_length && margin_y < 0.30_f32 * person_length))
}

/// Recovered ratio only; this does not infer a crop case or orientation angle.
pub fn height_ratio(strength: f32, valid_people: usize) -> Result<f32, GeometryError> {
    if !strength.is_finite() {
        return Err(GeometryError("height strength must be finite"));
    }
    let mut ratio = 1.0_f32 + strength * 0.00135_f32;
    if valid_people > 2 {
        // runInner@1a92aa4..ab4: subtract/add AFTER the first rounded ratio.
        ratio = (ratio - 1.0_f32) * 0.7_f32 + 1.0_f32;
    }
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(GeometryError("height ratio must be finite and positive"));
    }
    Ok(ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry() -> LongLegGeometry {
        LongLegGeometry {
            hip_y: 400.0,
            knee_y: 300.0,
            ankle_y: 200.0,
            torso_length: 200.0,
            lowest_ankle: 200.0,
            selected_calf_length: 100.0,
        }
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 0.0001,
            "{actual} != {expected}"
        );
    }

    fn mesh(scheme: LongLegScheme, thigh: f32, calf: f32) -> LongLegMesh {
        LongLegMesh::new(600.0, 500.0, geometry(), scheme, thigh, calf)
            .unwrap()
            .unwrap()
    }

    #[test]
    fn recovered_fixture_and_full_width_inverse() {
        let mesh = mesh(LongLegScheme::Scheme1, 1.0, 0.5);
        let budget = mesh.budget();
        close(budget.total, 60.0);
        close(budget.thigh, 30.0);
        close(budget.calf, 30.0);
        for (line, (source, target)) in mesh.control_lines().iter().zip([
            (400.0, 400.0),
            (300.0, 270.0),
            (200.0, 155.0),
            (0.0, -45.0),
        ]) {
            close(line.source_y, source);
            close(line.target_y, target);
        }
        for x in [0.0, 1.0, 73.5, 300.0, 599.5, 600.0] {
            let source = mesh.inverse_bottom_up([x, 212.5]).unwrap();
            assert_eq!(source[0], x);
            close(source[1], 250.0);
        }
        assert_eq!(mesh.inverse_bottom_up([300.0, 400.01]), None);
        assert_eq!(mesh.inverse_bottom_up([300.0, -46.0]), None);
        assert_eq!(mesh.inverse_bottom_up([-0.01, 212.5]), None);
        assert_eq!(mesh.inverse_bottom_up([600.01, 212.5]), None);
    }

    #[test]
    fn scheme_two_does_not_fabricate_a_bottom_strip() {
        let mesh = mesh(LongLegScheme::Scheme2, 1.0, 0.5);
        assert_eq!(mesh.control_lines().len(), 3);
        assert_eq!(mesh.inverse_bottom_up([100.0, 150.0]), None);
        close(mesh.inverse_bottom_up([100.0, 155.0]).unwrap()[1], 200.0);
    }

    #[test]
    fn top_left_conversion_uses_height_not_height_minus_one() {
        let mesh = mesh(LongLegScheme::Scheme1, 1.0, 0.5);
        assert_eq!(mesh.inverse_top_left([42.0, 287.5]), Some([42.0, 250.0]));
        assert_eq!(mesh.inverse_top_left([42.0, 99.0]), None);
        // Bottom mesh line is outside the image, but must still map back to y=H.
        let bottom = mesh.control_lines().last().unwrap().target_y;
        close(
            mesh.inverse_top_left([42.0, 500.0 - bottom]).unwrap()[1],
            500.0,
        );
    }

    #[test]
    fn top_left_keeps_transformed_endpoints_despite_f32_cancellation() {
        for scheme in [LongLegScheme::Scheme1, LongLegScheme::Scheme2] {
            for strength in [-0.02, -0.01, 0.01, 0.02] {
                let mesh = mesh(scheme, strength, 0.0);
                for line in mesh.control_lines() {
                    let source = mesh
                        .inverse_top_left([42.0, 500.0 - line.target_y])
                        .unwrap();
                    close(source[1], 500.0 - line.source_y);
                }
            }
        }
    }

    #[test]
    fn inverse_is_continuous_at_every_control_line() {
        let mesh = mesh(LongLegScheme::Scheme1, 1.0, 0.5);
        for line in mesh.control_lines() {
            close(
                mesh.inverse_bottom_up([0.0, line.target_y]).unwrap()[1],
                line.source_y,
            );
        }
        for line in &mesh.control_lines()[1..3] {
            let above = mesh
                .inverse_bottom_up([41.0, line.target_y + 0.001])
                .unwrap()[1];
            let below = mesh
                .inverse_bottom_up([41.0, line.target_y - 0.001])
                .unwrap()[1];
            assert!(above > line.source_y && below < line.source_y);
            assert!((above - below).abs() < 0.003);
        }
    }

    #[test]
    fn positive_strengths_are_monotone_and_round_trip_each_strip() {
        for scheme in [LongLegScheme::Scheme1, LongLegScheme::Scheme2] {
            for thigh in [0.0, 0.01, 0.5, 1.0, 3.0] {
                for calf in [0.0, 0.01, 0.5, 1.0, 3.0] {
                    if thigh == 0.0 && calf == 0.0 {
                        continue;
                    }
                    let mesh = mesh(scheme, thigh, calf);
                    for pair in mesh.control_lines().windows(2) {
                        assert!(pair[0].target_y > pair[1].target_y);
                        let mut previous = pair[0].source_y;
                        for step in 1..=8 {
                            let fraction = step as f32 / 8.0;
                            let destination = if step == 8 {
                                pair[1].target_y
                            } else {
                                pair[0].target_y + fraction * (pair[1].target_y - pair[0].target_y)
                            };
                            let source = mesh.inverse_bottom_up([321.0, destination]).unwrap()[1];
                            close(
                                source,
                                pair[0].source_y + fraction * (pair[1].source_y - pair[0].source_y),
                            );
                            assert!(source < previous);
                            previous = source;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rendered_strengths_are_independent_and_negative_values_can_invert() {
        let thigh_only = mesh(LongLegScheme::Scheme2, 1.0, 0.0);
        close(thigh_only.control_lines()[1].target_y, 270.0);
        close(thigh_only.control_lines()[2].target_y, 170.0);
        let calf_only = mesh(LongLegScheme::Scheme2, 0.0, 1.0);
        close(calf_only.control_lines()[1].target_y, 300.0);
        close(calf_only.control_lines()[2].target_y, 170.0);
        for (thigh, calf) in [(-1.0, -0.5), (-1.0, 1.0), (1.0, -1.0)] {
            let mesh = mesh(LongLegScheme::Scheme1, thigh, calf);
            for pair in mesh.control_lines().windows(2) {
                let destination = (pair[0].target_y + pair[1].target_y) * 0.5;
                close(
                    mesh.inverse_bottom_up([33.0, destination]).unwrap()[1],
                    (pair[0].source_y + pair[1].source_y) * 0.5,
                );
            }
        }
    }

    #[test]
    fn reserve_and_off_canvas_ankle_branches_follow_the_recovered_formula() {
        let mut geometry = geometry();
        geometry.lowest_ankle = 50.0;
        close(long_leg_budget(geometry).unwrap().total, 6.0);
        geometry.lowest_ankle = 20.0;
        close(long_leg_budget(geometry).unwrap().total, 0.0);
        for lowest_ankle in [0.0, -20.0] {
            geometry.lowest_ankle = lowest_ankle;
            close(long_leg_budget(geometry).unwrap().total, 60.0);
        }
        geometry.lowest_ankle = 200.0;
        geometry.knee_y = 350.0;
        let budget = long_leg_budget(geometry).unwrap();
        close(budget.thigh, 15.0);
        close(budget.calf, 45.0);
    }

    #[test]
    fn zero_effective_displacement_is_not_applied() {
        for scheme in [LongLegScheme::Scheme1, LongLegScheme::Scheme2] {
            assert_eq!(
                LongLegMesh::new(600.0, 500.0, geometry(), scheme, 0.0, 0.0),
                Ok(None)
            );
            let no_reserve = LongLegGeometry {
                lowest_ankle: 20.0,
                ..geometry()
            };
            assert_eq!(
                LongLegMesh::new(600.0, 500.0, no_reserve, scheme, 1.0, 0.5),
                Ok(None)
            );
        }
    }

    #[test]
    fn crossed_degenerate_missing_or_nonfinite_geometry_is_rejected() {
        for bad in [
            LongLegGeometry {
                hip_y: 300.0,
                ..geometry()
            },
            LongLegGeometry {
                knee_y: 199.0,
                ..geometry()
            },
            LongLegGeometry {
                hip_y: 0.0,
                knee_y: 0.0,
                ankle_y: 0.0,
                ..geometry()
            },
            LongLegGeometry {
                torso_length: f32::NAN,
                ..geometry()
            },
            LongLegGeometry {
                selected_calf_length: -1.0,
                ..geometry()
            },
            LongLegGeometry {
                lowest_ankle: f32::INFINITY,
                ..geometry()
            },
            LongLegGeometry {
                hip_y: f32::MAX,
                knee_y: 0.0,
                ankle_y: -f32::MAX,
                ..geometry()
            },
        ] {
            assert!(LongLegMesh::new(600.0, 500.0, bad, LongLegScheme::Scheme2, 1.0, 1.0).is_err());
        }
        let ankle_at_bottom = LongLegGeometry {
            ankle_y: 0.0,
            ..geometry()
        };
        assert!(LongLegMesh::new(
            600.0,
            500.0,
            ankle_at_bottom,
            LongLegScheme::Scheme1,
            1.0,
            1.0
        )
        .is_err());
        assert!(LongLegMesh::new(
            600.0,
            500.0,
            ankle_at_bottom,
            LongLegScheme::Scheme2,
            1.0,
            1.0
        )
        .is_ok());
        let folding = LongLegGeometry {
            hip_y: 500.0,
            knee_y: 350.0,
            ankle_y: 200.0,
            torso_length: 1000.0,
            lowest_ankle: 0.0,
            ..geometry()
        };
        for (thigh, calf) in [(-1.0, 0.0), (-1.1, 0.0), (0.0, -1.0), (0.0, -1.1)] {
            assert!(
                LongLegMesh::new(600.0, 500.0, folding, LongLegScheme::Scheme1, thigh, calf)
                    .is_err()
            );
        }
    }

    #[test]
    fn invalid_canvas_strength_and_samples_do_not_escape_validation() {
        for (width, height) in [
            (0.0, 500.0),
            (600.0, -1.0),
            (f32::NAN, 500.0),
            (600.0, f32::INFINITY),
        ] {
            assert!(
                LongLegMesh::new(width, height, geometry(), LongLegScheme::Scheme1, 1.0, 0.5)
                    .is_err()
            );
            assert!(
                person_length(width, height, &[[20.0, 10.0, 1.0], [180.0, 90.0, 1.0]]).is_err()
            );
        }
        for (thigh, calf) in [(f32::NAN, 0.5), (1.0, f32::INFINITY), (f32::MAX, 0.5)] {
            assert!(LongLegMesh::new(
                600.0,
                500.0,
                geometry(),
                LongLegScheme::Scheme1,
                thigh,
                calf
            )
            .is_err());
        }
        let mesh = mesh(LongLegScheme::Scheme1, 1.0, 0.5);
        assert_eq!(mesh.inverse_bottom_up([f32::NAN, 212.5]), None);
        assert_eq!(mesh.inverse_bottom_up([42.0, f32::INFINITY]), None);
        assert_eq!(mesh.inverse_top_left([42.0, f32::NAN]), None);
    }

    #[test]
    fn person_length_fixture_truncation_and_score_threshold() {
        let expected =
            person_length(100.0, 200.0, &[[20.0, 10.0, 1.0], [180.0, 90.0, 1.0]]).unwrap();
        assert_eq!(expected.length, 178.0);
        assert_eq!(
            expected.bounds,
            PersonBounds {
                min_x: 10.0,
                max_x: 90.0,
                min_y: 20.0,
                max_y: 180.0
            }
        );
        let truncated = person_length(
            100.0,
            200.0,
            &[
                [20.9, 10.9, 0.5],
                [180.9, 90.9, 1.0],
                [-900.0, -900.0, 0.499],
            ],
        )
        .unwrap();
        assert_eq!(truncated, expected);
    }

    #[test]
    fn extrema_min_also_requires_positive_coordinates_and_max_has_strict_canvas_bounds() {
        let result = person_length(
            100.0,
            200.0,
            &[
                [-1.9, -2.9, 1.0],
                [0.9, 0.9, 0.5],
                [20.9, 10.9, 0.5],
                [180.9, 90.9, 1.0],
                [200.0, 100.0, 1.0],
            ],
        )
        .unwrap();
        assert_eq!(
            result.bounds,
            PersonBounds {
                min_x: 10.0,
                max_x: 90.0,
                min_y: 20.0,
                max_y: 180.0
            }
        );
        assert_eq!(result.length, 178.0);
    }

    #[test]
    fn raw_int32_wrap_is_retained_but_safe_length_rejects_it() {
        let points = [[1.0, 1.0, 0.5], [50_001.0, 50_001.0, 0.5]];
        // 2*50000^2 wraps to +705032704, rather than a physical 70710px length.
        let raw = person_length_raw_reference(60_000.0, 60_000.0, &points).unwrap();
        assert_eq!(raw.length, 26_552.0);
        assert_eq!(
            person_length(60_000.0, 60_000.0, &points),
            Err(GeometryError("person length int32 squared-sum overflow"))
        );
        let negative_sum = [[1.0, 1.0, 1.0], [40_001.0, 40_001.0, 1.0]];
        assert_eq!(
            person_length_raw_reference(50_000.0, 50_000.0, &negative_sum)
                .unwrap()
                .length,
            i32::MIN as f32
        );
        assert!(person_length(50_000.0, 50_000.0, &negative_sum).is_err());
        let indefinite = [
            [20.0, 10.0, 1.0],
            [180.0, 90.0, 1.0],
            [f32::MAX, f32::MAX, 1.0],
        ];
        assert_eq!(
            person_length_raw_reference(100.0, 200.0, &indefinite)
                .unwrap()
                .length,
            178.0
        );
        assert!(person_length(100.0, 200.0, &indefinite).is_err());
        assert_eq!(
            person_length_raw_reference(100.0, 200.0, &[[20.0, 10.0, 1.0]])
                .unwrap()
                .length,
            -1.0
        );
    }

    #[test]
    fn raw_empty_bug_is_documented_but_safe_entry_rejects_empty_single_and_degenerate() {
        assert_eq!(
            person_length_raw_reference(100.0, 200.0, &[])
                .unwrap()
                .length,
            223.0
        );
        for points in [
            vec![],
            vec![[20.0, 10.0, 0.49], [180.0, 90.0, 0.49]],
            vec![[20.0, 10.0, 1.0]],
            vec![[20.0, 10.0, 1.0], [20.0, 10.0, 1.0]],
            vec![[200.0, 100.0, 1.0], [201.0, 101.0, 1.0]],
        ] {
            assert!(person_length(100.0, 200.0, &points).is_err());
        }
        assert!(person_length(100.0, 200.0, &[[f32::NAN, 10.0, 0.0]]).is_err());
    }

    #[test]
    fn multi_stretch_retains_whole_max_start_item_and_first_tie() {
        let items = [
            StretchItem {
                start: 20.0,
                end: 190.0,
                orientation: 7,
                index: 41,
            },
            StretchItem {
                start: 40.0,
                end: 80.0,
                orientation: 7,
                index: 9,
            },
            StretchItem {
                start: 40.0,
                end: 200.0,
                orientation: 7,
                index: 3,
            },
        ];
        let selected = select_multi_stretch_item(3, &items).unwrap();
        assert!(std::ptr::eq(selected, &items[1]));
        assert_eq!((selected.end, selected.index), (80.0, 9));
        assert_eq!(
            select_multi_stretch_item(1, &items[..1]).unwrap(),
            &items[0]
        );
        assert!(select_multi_stretch_item(0, &items).is_err());
        assert!(select_multi_stretch_item(1, &[]).is_err());
        let mut mixed = items;
        mixed[2].orientation = 8;
        assert!(select_multi_stretch_item(3, &mixed).is_err());
        mixed[2] = StretchItem {
            start: f32::NAN,
            ..items[2]
        };
        assert!(select_multi_stretch_item(3, &mixed).is_err());
    }

    #[test]
    fn height_margin_gate_requires_both_shortages_and_obeys_bottom_edge() {
        let bounds = PersonBounds {
            min_x: 5.0,
            max_x: 95.0,
            min_y: 5.0,
            max_y: 195.0,
        };
        assert!(!height_margin_allows(100.0, 200.0, bounds, 100.0, false).unwrap());
        let x_room = PersonBounds {
            max_x: 80.0,
            ..bounds
        };
        assert!(height_margin_allows(100.0, 200.0, x_room, 100.0, false).unwrap());
        let y_room = PersonBounds {
            max_y: 170.0,
            ..bounds
        };
        assert!(height_margin_allows(100.0, 200.0, y_room, 100.0, false).unwrap());
        assert!(!height_margin_allows(100.0, 200.0, y_room, 100.0, true).unwrap());
        // L=1000 makes both f32 thresholds exact integers, including margin arithmetic.
        let x_equal = PersonBounds {
            min_x: 180.0,
            max_x: 1000.0,
            min_y: 0.0,
            max_y: 2000.0,
        };
        assert!(height_margin_allows(1000.0, 2000.0, x_equal, 1000.0, false).unwrap());
        let y_equal = PersonBounds {
            min_x: 0.0,
            min_y: 300.0,
            ..x_equal
        };
        assert!(height_margin_allows(1000.0, 2000.0, y_equal, 1000.0, false).unwrap());
        assert!(height_margin_allows(100.0, 200.0, bounds, 0.0, false).is_err());
        assert!(height_margin_allows(
            100.0,
            200.0,
            PersonBounds {
                min_x: 96.0,
                ..bounds
            },
            100.0,
            false
        )
        .is_err());
    }

    #[test]
    fn height_ratio_scales_only_increment_for_more_than_two_valid_people() {
        let strength = 0.075_f32;
        let initial = 1.0_f32 + strength * 0.00135_f32;
        let recovered = (initial - 1.0_f32) * 0.7_f32 + 1.0_f32;
        assert_eq!(
            height_ratio(strength, 3).unwrap().to_bits(),
            recovered.to_bits()
        );
        assert_ne!(
            recovered.to_bits(),
            (1.0_f32 + strength * 0.00135_f32 * 0.7_f32).to_bits()
        );
        close(height_ratio(100.0, 1).unwrap(), 1.135);
        assert_eq!(height_ratio(100.0, 1), height_ratio(100.0, 2));
        close(height_ratio(100.0, 3).unwrap(), 1.0945);
        assert_eq!(height_ratio(100.0, 3), height_ratio(100.0, 20));
        assert_eq!(height_ratio(0.0, 3), Ok(1.0));
        close(height_ratio(-100.0, 1).unwrap(), 0.865);
        assert!(height_ratio(f32::INFINITY, 1).is_err());
        assert!(height_ratio(-1000.0, 1).is_err());
    }
}
