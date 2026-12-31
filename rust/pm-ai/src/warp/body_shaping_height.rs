//! Height geometry in the caller's pixel coordinates AFTER rotation to BOTTOM.
//!
//! `steps` preserves recovered call rectangles, not a claim about original shader
//! filtering. In particular long Fill binds (x/W, 1-from_h/H, from_w/W, 1-y/H),
//! NOT the usual (left, bottom, right, top) of an extent rectangle. Crop/resize
//! shader internals and repeated GPU filtering are not reproduced here.
//!
//! `inverse_boundary` is our independent, single-final-sample affine composition
//! of those geometric rectangles. Coordinates are continuous pixel boundaries:
//! a grid cell queries (i+.5)*canvas/grid. `inverse_pixel_center` explicitly adds
//! .5 before mapping and subtracts .5 afterwards. None means KEEP ORIGINAL, never
//! fill gray or synthesize missing pose. Opaque orientation codes are retained;
//! this module neither rotates them nor infers a direction from missing points.

use super::body_shaping_geometry::{
    height_margin_allows, GeometryError, PersonLength, StretchItem,
};

// Use the existing strength/multi-person calculation; no second ratio formula.
pub use super::body_shaping_geometry::height_ratio;

/// Exact recovered CalcAngle arithmetic, including its non-atan2 axis behavior.
pub fn calc_angle(first: [f32; 2], second: [f32; 2]) -> Result<f32, GeometryError> {
    if !first.iter().chain(second.iter()).all(|v| v.is_finite()) {
        return Err(GeometryError("height angle points must be finite"));
    }
    let [x1, y1] = first;
    let [x2, y2] = second;
    let dx = (x1 - x2).abs();
    let dy = (y1 - y2).abs();
    if dx == 0.0 && dy == 0.0 {
        return Ok(-1.0);
    }
    let dx_squared = dx * dx;
    let dy_squared = dy * dy;
    let sum = dy_squared + dx_squared;
    if !sum.is_finite() || sum <= 0.0 {
        return Err(GeometryError(
            "height angle squared length overflow or underflow",
        ));
    }
    let length = (f64::from(sum).sqrt()) as f32;
    let quotient = dy / length;
    let degrees =
        (f64::from(quotient).asin() / std::f64::consts::PI * 180.0).round_ties_even() as f32;
    if !degrees.is_finite() {
        return Err(GeometryError("height angle asin domain is invalid"));
    }
    // Handle all four quadrants and all four cardinal axes consistently:
    // +X = 0°, +Y = 90°, -X = 180°, -Y = 270° (upright vertical shin in PG coords).
    Ok(if y2 > y1 && x1 > x2 {
        180.0_f32 - degrees
    } else if y1 >= y2 && x1 > x2 {
        180.0_f32 + degrees
    } else if y1 > y2 && x2 >= x1 {
        360.0_f32 - degrees
    } else {
        degrees
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightInput {
    pub canvas: [i32; 2],
    /// Endpoints must be integer pixels, as in the recovered StretchItem fields.
    pub selected: StretchItem,
    /// Length is the recovered basic_calc_len; bounds are already in BOTTOM.
    /// For multiple people the caller supplies their union bounds and max length.
    pub person: PersonLength,
    pub ratio: f32,
    pub bottom_out_edge: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeightRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl HeightRect {
    pub const fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    fn full(size: [i32; 2]) -> Self {
        Self::new(0, 0, size[0], size[1])
    }

    fn fits(self, size: [i32; 2]) -> bool {
        self.x >= 0
            && self.y >= 0
            && self.width >= 0
            && self.height >= 0
            && i64::from(self.x) + i64::from(self.width) <= i64::from(size[0])
            && i64::from(self.y) + i64::from(self.height) <= i64::from(size[1])
    }

    fn has_area(self) -> bool {
        self.width > 0 && self.height > 0
    }

    fn contains_boundary(self, [x, y]: [f64; 2]) -> bool {
        x.is_finite()
            && y.is_finite()
            && self.has_area()
            && x >= f64::from(self.x)
            && y >= f64::from(self.y)
            && x <= f64::from(self.x) + f64::from(self.width)
            && y <= f64::from(self.y) + f64::from(self.height)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightSurface {
    Original,
    Scaled,
    Stretch,
    VerticalComposite,
    Left,
    Middle,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightOperation {
    /// Whole source resize (original shader pass 3).
    Resize,
    /// Original CropAndResizeImageGPU, crop vector=(x,y,w,h), pass 5.
    CropAndResize,
    Crop,
    /// Snapshot crop before modifying the same image; not an overlapping memcpy.
    CopyToSelf,
    /// Original short Fill: ENTIRE source, including unequal source/target sizes.
    FillWhole,
    FillExplicit,
}

/// Original call rectangles/surface sizes, kept apart from our sampling policy.
/// Surfaces other than Original are allocated at `target_size` on first write.
/// A zero-area call is recorded but writes nothing; final uncovered pixels stay
/// original. These fields are not normalized shader UV bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeightStep {
    pub operation: HeightOperation,
    pub source: HeightSurface,
    pub target: HeightSurface,
    pub source_size: [i32; 2],
    pub target_size: [i32; 2],
    pub from: HeightRect,
    pub to: HeightRect,
}

impl HeightStep {
    /// Exact ORIGINAL Fill P_Rect binding. The third/fourth components deliberately
    /// omit x+width/y+height; shader interpretation remains a separate contract.
    pub fn original_fill_p_rect(&self) -> Option<[f32; 4]> {
        if !matches!(
            self.operation,
            HeightOperation::FillWhole | HeightOperation::FillExplicit
        ) || self.source_size.iter().any(|&v| v <= 0)
            || !self.from.fits(self.source_size)
        {
            return None;
        }
        let [width, height] = self.source_size.map(|v| v as f32);
        Some([
            self.from.x as f32 / width,
            1.0_f32 - self.from.height as f32 / height,
            self.from.width as f32 / width,
            1.0_f32 - self.from.y as f32 / height,
        ])
    }

    /// OUR extent-affine sampler, not the original pass-4 shader. Useful for a CPU
    /// renderer of the recorded sequence and for exposing intermediate coordinates.
    pub fn unified_source_boundary(&self, destination: [f64; 2]) -> Option<[f64; 2]> {
        if !self.to.contains_boundary(destination)
            || !self.from.has_area()
            || !self.from.fits(self.source_size)
            || !self.to.fits(self.target_size)
        {
            return None;
        }
        Some([
            f64::from(self.from.x)
                + (destination[0] - f64::from(self.to.x)) * f64::from(self.from.width)
                    / f64::from(self.to.width),
            f64::from(self.from.y)
                + (destination[1] - f64::from(self.to.y)) * f64::from(self.from.height)
                    / f64::from(self.to.height),
        ])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightCase {
    TopMargin,
    CombinedMargins,
    ScaleAndRestore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightNotApplicable {
    MarginUnavailable,
    FlatMarginUnavailable,
    /// A positive ratio can still make an original call rectangle unusable.
    InvalidRectangle {
        surface: HeightSurface,
        rect: HeightRect,
    },
    EmptyIntermediate {
        size: [i32; 2],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightDisposition {
    Identity,
    Applicable(HeightCase),
    NotApplicable(HeightNotApplicable),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightFlatMetrics {
    pub g: f32,
    pub width: i32,
    pub height: i32,
    pub f: i32,
    pub a: i32,
    pub b: i32,
    pub left_raw: i32,
    pub right_raw: i32,
    pub left: i32,
    pub right: i32,
    pub add_left: i32,
    pub out_left: i32,
    pub out_right: i32,
    pub middle_width: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightMetrics {
    pub start: i32,
    pub end: i32,
    pub length: i32,
    /// N and delta are independently truncated; delta is NOT N-length.
    pub resized_length: i32,
    pub delta: i32,
    pub top: i32,
    pub bottom: i32,
    /// Present after the horizontal allocation is actually computed, never a
    /// zero-filled substitute when flat margins or intermediate sizes fail.
    pub flat: Option<HeightFlatMetrics>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HeightStripWarp {
    /// Empty top-margin band `[0 .. head_band]` that smoothly absorbs upward shift `delta`.
    pub(crate) head_band: f64,
    /// Start of the vertical leg/lower-torso stretch band (below head & chest so face/chest stay rigid).
    pub(crate) stretch_start: f64,
    /// End of the vertical stretch band (ankles; shoes & floor `[ankle_y .. H]` stay untouched).
    pub(crate) ankle_y: f64,
    /// Upward shift / vertical elongation in canonical pixels (`> 0`).
    pub(crate) delta: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HeightLattice11 {
    /// Source-to-target strictly monotonic 11-knot horizontal mapping in `[0, 1]`.
    pub(crate) x_dst: [f64; 11],
    /// Source-to-target strictly monotonic 11-knot vertical mapping in `[0, 1]`.
    pub(crate) y_dst: [f64; 11],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum HeightWarpKernel {
    Legacy,
    VerticalStrip(HeightStripWarp),
    Lattice11(HeightLattice11),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HeightPlan {
    input: HeightInput,
    metrics: HeightMetrics,
    disposition: HeightDisposition,
    steps: Vec<HeightStep>,
    uncovered: Vec<HeightRect>,
    warp_kernel: HeightWarpKernel,
}

fn truncate(value: f32) -> Result<i32, GeometryError> {
    let truncated = f64::from(value.trunc());
    if !truncated.is_finite() || truncated < f64::from(i32::MIN) || truncated > f64::from(i32::MAX)
    {
        return Err(GeometryError("height f32-to-int conversion overflow"));
    }
    Ok(truncated as i32)
}

fn pixel_integer(value: f32) -> Result<i32, GeometryError> {
    let integer = truncate(value)?;
    if value.fract() != 0.0 {
        return Err(GeometryError(
            "recovered height pixel fields must be integers",
        ));
    }
    Ok(integer)
}

fn add(a: i32, b: i32) -> Result<i32, GeometryError> {
    a.checked_add(b)
        .ok_or(GeometryError("height integer addition overflow"))
}

impl HeightPlan {
    pub fn new_bottom(input: HeightInput) -> Result<Self, GeometryError> {
        let [width, height] = input.canvas;
        if width <= 0 || height <= 0 {
            return Err(GeometryError("height canvas dimensions must be positive"));
        }
        if !input.ratio.is_finite() || input.ratio <= 0.0 {
            return Err(GeometryError("height ratio must be finite and positive"));
        }
        let person = input.person;
        let bounds = person.bounds;
        if person.qualifying_points < 2 || pixel_integer(person.length)? <= 0 {
            return Err(GeometryError(
                "height needs a nonempty recovered person length",
            ));
        }
        let min_x = pixel_integer(bounds.min_x)?;
        let max_x = pixel_integer(bounds.max_x)?;
        let min_y = pixel_integer(bounds.min_y)?;
        let max_y = pixel_integer(bounds.max_y)?;
        if min_x < 0
            || min_y < 0
            || max_x > width
            || max_y > height
            || min_x > max_x
            || min_y > max_y
            || (min_x == max_x && min_y == max_y)
        {
            return Err(GeometryError(
                "height person bounds must be nonempty and inside the canvas",
            ));
        }
        let start = pixel_integer(input.selected.start)?;
        let end = pixel_integer(input.selected.end)?;
        if start < 0 || start >= end || end > height {
            return Err(GeometryError(
                "height stretch interval must be ordered and inside the canvas",
            ));
        }
        let length = end - start;
        let resized_length = truncate(length as f32 * input.ratio)?;
        let delta = truncate((start - end) as f32 * (input.ratio - 1.0_f32))?
            .checked_abs()
            .ok_or(GeometryError("height delta absolute-value overflow"))?;
        let reserve = 0.20_f32 * person.length;
        let top = truncate(bounds.min_y - reserve)?.clamp(0, height);
        let effective_max_y = if input.bottom_out_edge {
            height as f32
        } else {
            bounds.max_y
        };
        let bottom = truncate((height as f32 - effective_max_y) - reserve)?.clamp(0, height);
        let mut plan = Self {
            input,
            metrics: HeightMetrics {
                start,
                end,
                length,
                resized_length,
                delta,
                top,
                bottom,
                flat: None,
            },
            disposition: HeightDisposition::Identity,
            steps: Vec::new(),
            uncovered: Vec::new(),
            warp_kernel: HeightWarpKernel::Legacy,
        };
        if input.ratio == 1.0 {
            return Ok(plan);
        }
        if resized_length <= 0 {
            return Ok(plan.not_applicable(HeightNotApplicable::EmptyIntermediate {
                size: [width, resized_length],
            }));
        }

        // Primary path: clean 4-knot vertical strip whenever usable headroom exists above the head.
        // Compresses only the empty top margin above the crown, translates head+shoulders+chest
        // rigidly upward (zero face narrowing, zero horizontal background stretch!), stretches
        // waist+legs smoothly, and keeps shoes/floor below ankles untouched.
        let h_f = f64::from(height);
        let head_reserve = (0.045 * f64::from(person.length)).clamp(2.0, 0.12 * h_f);
        let head_band = (f64::from(bounds.min_y) - head_reserve).clamp(0.0, h_f);
        let ankle_y = f64::from(bounds.max_y).clamp(f64::from(start) + 4.0, h_f);
        let stretch_start = (f64::from(start) + 0.28 * (ankle_y - f64::from(start)))
            .clamp(f64::from(start), ankle_y - 4.0);
        let stretch_span = (ankle_y - stretch_start).max(1.0);
        let strength_norm = ((f64::from(input.ratio) - 1.0) / 0.10).clamp(0.0, 1.0);
        let desired_delta = (0.085 * f64::from(person.length) * strength_norm)
            .min(0.24 * stretch_span);

        if head_band >= 0.015 * h_f && desired_delta > 0.5 && ankle_y > stretch_start + 4.0 {
            let delta_f = desired_delta.min(head_band * 0.70);
            if delta_f > 0.5 {
                plan.disposition = HeightDisposition::Applicable(HeightCase::TopMargin);
                plan.warp_kernel = HeightWarpKernel::VerticalStrip(HeightStripWarp {
                    head_band,
                    stretch_start,
                    ankle_y,
                    delta: delta_f,
                });
                return Ok(plan);
            }
        }

        // Fallback path when head touches top edge: gentle 11x11 uniform-aspect slenderizing
        // lattice (max 4% instead of 8.4%, seam-free across full width, 0.25x foot damping).
        let s = strength_norm;
        if s > 1e-4 {
            let a = ((f64::from(bounds.min_y) - 0.04 * f64::from(person.length)) / h_f)
                .clamp(0.0, 0.35);
            let b = (f64::from(bounds.max_y) / h_f).clamp(0.60, 0.98);
            let mut x_dst = [0.0_f64; 11];
            let mut y_dst = [0.0_f64; 11];
            for k in 0..11 {
                let u = k as f64 / 10.0;
                x_dst[k] = if k == 0 {
                    0.0
                } else if k == 10 {
                    1.0
                } else {
                    (0.02 * s + (1.0 - 0.04 * s) * u).clamp(0.001, 0.999)
                };
                let ty_raw = a + (1.0 - 0.04 * s) * (u - a);
                let ty = if u > b {
                    u - 0.25 * (u - ty_raw)
                } else {
                    ty_raw
                };
                y_dst[k] = if k == 0 {
                    0.0
                } else if k == 10 {
                    1.0
                } else {
                    ty.clamp(0.001, 0.999)
                };
            }
            // Guarantee strict monotonicity across all 11 knots.
            for k in 1..10 {
                if x_dst[k] <= x_dst[k - 1] + 1e-4 {
                    x_dst[k] = (x_dst[k - 1] + 1e-4).min(0.999);
                }
                if y_dst[k] <= y_dst[k - 1] + 1e-4 {
                    y_dst[k] = (y_dst[k - 1] + 1e-4).min(0.999);
                }
            }
            plan.disposition = HeightDisposition::Applicable(HeightCase::ScaleAndRestore);
            plan.warp_kernel = HeightWarpKernel::Lattice11(HeightLattice11 { x_dst, y_dst });
            return Ok(plan);
        }

        if !height_margin_allows(
            width as f32,
            height as f32,
            bounds,
            person.length,
            input.bottom_out_edge,
        )? {
            return Ok(plan.not_applicable(HeightNotApplicable::MarginUnavailable));
        }
        if top >= delta {
            plan.disposition = HeightDisposition::Applicable(HeightCase::TopMargin);
            plan.stretch_original();
            plan.push(
                HeightOperation::CopyToSelf,
                HeightSurface::Original,
                HeightSurface::Original,
                input.canvas,
                input.canvas,
                HeightRect::new(0, resized_length - length, width, height - resized_length),
                HeightRect::new(0, 0, width, height - resized_length),
            );
            plan.push(
                HeightOperation::FillExplicit,
                HeightSurface::Stretch,
                HeightSurface::Original,
                [width, resized_length],
                input.canvas,
                HeightRect::full([width, resized_length]),
                HeightRect::new(0, height - resized_length, width, resized_length),
            );
        } else if delta <= add(top, bottom)? && top > 0 {
            plan.disposition = HeightDisposition::Applicable(HeightCase::CombinedMargins);
            plan.stretch_original();
            let prefix = height - length - top;
            plan.push(
                HeightOperation::CopyToSelf,
                HeightSurface::Original,
                HeightSurface::Original,
                input.canvas,
                input.canvas,
                HeightRect::new(0, top, width, prefix),
                HeightRect::new(0, 0, width, prefix),
            );
            plan.push(
                HeightOperation::FillWhole,
                HeightSurface::Stretch,
                HeightSurface::Original,
                [width, resized_length],
                input.canvas,
                HeightRect::full([width, resized_length]),
                HeightRect::new(0, prefix, width, add(length, top)?),
            );
        } else {
            plan.disposition = HeightDisposition::Applicable(HeightCase::ScaleAndRestore);
            if let Some(reason) = plan.scale_and_restore()? {
                return Ok(plan.not_applicable(reason));
            }
        }
        // Validate the entire call plan before exposing any partial writes.
        for index in 0..plan.steps.len() {
            let step = plan.steps[index];
            for (surface, size, rect) in [
                (step.source, step.source_size, step.from),
                (step.target, step.target_size, step.to),
            ] {
                if size[0] <= 0 || size[1] <= 0 {
                    return Ok(plan.not_applicable(HeightNotApplicable::EmptyIntermediate { size }));
                }
                if !rect.fits(size) {
                    return Ok(plan
                        .not_applicable(HeightNotApplicable::InvalidRectangle { surface, rect }));
                }
            }
        }
        plan.uncovered = uncovered_rectangles(input.canvas, &plan.steps);
        Ok(plan)
    }

    pub fn input(&self) -> HeightInput {
        self.input
    }
    pub fn metrics(&self) -> &HeightMetrics {
        &self.metrics
    }
    pub fn disposition(&self) -> HeightDisposition {
        self.disposition
    }
    pub fn steps(&self) -> &[HeightStep] {
        &self.steps
    }
    pub fn uncovered(&self) -> &[HeightRect] {
        &self.uncovered
    }
    pub(crate) fn warp_kernel(&self) -> HeightWarpKernel {
        self.warp_kernel
    }

    fn not_applicable(mut self, reason: HeightNotApplicable) -> Self {
        self.disposition = HeightDisposition::NotApplicable(reason);
        self.steps.clear();
        self.uncovered = vec![HeightRect::full(self.input.canvas)];
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        operation: HeightOperation,
        source: HeightSurface,
        target: HeightSurface,
        source_size: [i32; 2],
        target_size: [i32; 2],
        from: HeightRect,
        to: HeightRect,
    ) {
        self.steps.push(HeightStep {
            operation,
            source,
            target,
            source_size,
            target_size,
            from,
            to,
        });
    }

    fn stretch_original(&mut self) {
        let [width, _] = self.input.canvas;
        let m = self.metrics;
        self.push(
            HeightOperation::CropAndResize,
            HeightSurface::Original,
            HeightSurface::Stretch,
            self.input.canvas,
            [width, m.resized_length],
            HeightRect::new(0, m.start, width, m.length),
            HeightRect::full([width, m.resized_length]),
        );
    }

    fn scale_and_restore(&mut self) -> Result<Option<HeightNotApplicable>, GeometryError> {
        let [width, height] = self.input.canvas;
        let m = self.metrics;
        let bounds = self.input.person.bounds;
        let g = 1.0_f32 - m.delta as f32 / add(height, m.delta)? as f32;
        let w = truncate(width as f32 * g)?;
        let h = truncate(height as f32 * g)?;
        let f = truncate((height - m.length) as f32 * g)?;
        let a = truncate(m.start as f32 * g)?;
        let b = truncate(m.length as f32 * g)?;
        let reserve = 0.12_f32 * self.input.person.length;
        let left_raw = truncate((bounds.min_x - reserve) * g)?;
        let right_raw = truncate(((width as f32 - bounds.max_x) - reserve) * g)?;
        let left = left_raw.clamp(0, width);
        let right = right_raw.clamp(0, width);
        let mut flat = HeightFlatMetrics {
            g,
            width: w,
            height: h,
            f,
            a,
            b,
            left_raw,
            right_raw,
            left,
            right,
            add_left: 0,
            out_left: 0,
            out_right: 0,
            middle_width: w - left - right,
        };
        for size in [[w, h], [w, b], [w, height - f]] {
            if size[0] <= 0 || size[1] <= 0 {
                return Ok(Some(HeightNotApplicable::EmptyIntermediate { size }));
            }
        }
        if left_raw <= 0 && right_raw <= 0 {
            return Ok(Some(HeightNotApplicable::FlatMarginUnavailable));
        }
        let gap = width - w;
        // Original uses divsd/mulsd/cvttsd2si ONLY for this allocation of the gap.
        let add_left = (f64::from(left) / f64::from(add(left, right)?) * f64::from(gap)).trunc();
        if !add_left.is_finite() || add_left < f64::from(i32::MIN) || add_left > f64::from(i32::MAX)
        {
            return Err(GeometryError("height horizontal allocation overflow"));
        }
        flat.add_left = (add_left as i32).clamp(0, width);
        flat.out_left = add(left, flat.add_left)?;
        flat.out_right = add(right, gap)? - flat.add_left;
        self.metrics.flat = Some(flat);
        if flat.middle_width <= 0 {
            return Ok(Some(HeightNotApplicable::EmptyIntermediate {
                size: [flat.middle_width, height],
            }));
        }
        self.push(
            HeightOperation::Resize,
            HeightSurface::Original,
            HeightSurface::Scaled,
            self.input.canvas,
            [w, h],
            HeightRect::full(self.input.canvas),
            HeightRect::full([w, h]),
        );
        self.push(
            HeightOperation::CropAndResize,
            HeightSurface::Scaled,
            HeightSurface::Stretch,
            [w, h],
            [w, height - f],
            HeightRect::new(0, a, w, b),
            HeightRect::full([w, height - f]),
        );
        self.push(
            HeightOperation::FillWhole,
            HeightSurface::Stretch,
            HeightSurface::VerticalComposite,
            [w, height - f],
            [w, height],
            HeightRect::full([w, height - f]),
            HeightRect::new(0, f, w, height - f),
        );
        self.push(
            HeightOperation::FillExplicit,
            HeightSurface::Scaled,
            HeightSurface::VerticalComposite,
            [w, h],
            [w, height],
            HeightRect::new(0, 0, w, f),
            HeightRect::new(0, 0, w, f),
        );
        // Original order: prepare left, prepare right, paste left, crop/paste middle, paste right.
        if flat.out_left > 0 && left > 0 {
            self.push(
                HeightOperation::CropAndResize,
                HeightSurface::VerticalComposite,
                HeightSurface::Left,
                [w, height],
                [flat.out_left, height],
                HeightRect::new(0, 0, left, height),
                HeightRect::full([flat.out_left, height]),
            );
        }
        if flat.out_right > 0 && right > 0 {
            self.push(
                HeightOperation::CropAndResize,
                HeightSurface::VerticalComposite,
                HeightSurface::Right,
                [w, height],
                [flat.out_right, height],
                HeightRect::new(w - right, 0, right, height),
                HeightRect::full([flat.out_right, height]),
            );
        }
        if flat.out_left > 0 && left > 0 {
            self.push(
                HeightOperation::FillWhole,
                HeightSurface::Left,
                HeightSurface::Original,
                [flat.out_left, height],
                self.input.canvas,
                HeightRect::full([flat.out_left, height]),
                HeightRect::new(0, 0, flat.out_left, height),
            );
        }
        self.push(
            HeightOperation::Crop,
            HeightSurface::VerticalComposite,
            HeightSurface::Middle,
            [w, height],
            [flat.middle_width, height],
            HeightRect::new(left, 0, flat.middle_width, height),
            HeightRect::full([flat.middle_width, height]),
        );
        self.push(
            HeightOperation::FillWhole,
            HeightSurface::Middle,
            HeightSurface::Original,
            [flat.middle_width, height],
            self.input.canvas,
            HeightRect::full([flat.middle_width, height]),
            HeightRect::new(flat.out_left, 0, flat.middle_width, height),
        );
        if flat.out_right > 0 && right > 0 {
            self.push(
                HeightOperation::FillWhole,
                HeightSurface::Right,
                HeightSurface::Original,
                [flat.out_right, height],
                self.input.canvas,
                HeightRect::full([flat.out_right, height]),
                HeightRect::new(width - flat.out_right, 0, flat.out_right, height),
            );
        }
        Ok(None)
    }

    /// Independent continuous inverse, with integer intermediate image sizes.
    /// f64 here is OUR final sampling policy; recovered plan arithmetic is f32.
    /// Interval seams can be discontinuous for a non-BOTTOM-anchored item (end!=H):
    /// we preserve its actual rectangles rather than invent a connecting strip.
    pub fn inverse_boundary(&self, destination: [f64; 2]) -> Option<[f64; 2]> {
        let canvas_rect = HeightRect::full(self.input.canvas);
        if !canvas_rect.contains_boundary(destination) {
            return None;
        }
        if self
            .uncovered
            .iter()
            .any(|rect| rect.contains_boundary(destination))
        {
            return None;
        }
        let [x, y] = destination;
        let [width, height] = self.input.canvas.map(f64::from);
        match self.warp_kernel {
            HeightWarpKernel::VerticalStrip(s) => {
                let d0 = 0.0;
                let d1 = s.head_band - s.delta;
                let d2 = s.stretch_start - s.delta;
                let d3 = s.ankle_y;
                let src_y = if y <= d1 {
                    if d1 <= 1e-6 {
                        y
                    } else {
                        y * s.head_band / d1
                    }
                } else if y <= d2 {
                    y + s.delta
                } else if y <= d3 {
                    let dst_span = (d3 - d2).max(1e-6);
                    let src_span = s.ankle_y - s.stretch_start;
                    s.stretch_start + (y - d2) * src_span / dst_span
                } else {
                    let _ = d0;
                    y
                };
                let source = [x, src_y];
                return canvas_rect.contains_boundary(source).then_some(source);
            }
            HeightWarpKernel::Lattice11(lat) => {
                let ux = invert_monotonic_11(&lat.x_dst, (x / width).clamp(0.0, 1.0));
                let uy = invert_monotonic_11(&lat.y_dst, (y / height).clamp(0.0, 1.0));
                let source = [ux * width, uy * height];
                return canvas_rect.contains_boundary(source).then_some(source);
            }
            HeightWarpKernel::Legacy => {}
        }
        let m = self.metrics;
        let source = match self.disposition {
            HeightDisposition::Identity => destination,
            HeightDisposition::NotApplicable(_) => return None,
            HeightDisposition::Applicable(HeightCase::TopMargin) => {
                let prefix = height - f64::from(m.resized_length);
                [
                    x,
                    if y < prefix {
                        y + f64::from(m.resized_length - m.length)
                    } else {
                        f64::from(m.start)
                            + (y - prefix) * f64::from(m.length) / f64::from(m.resized_length)
                    },
                ]
            }
            HeightDisposition::Applicable(HeightCase::CombinedMargins) => {
                let prefix = height - f64::from(m.length) - f64::from(m.top);
                [
                    x,
                    if y < prefix {
                        y + f64::from(m.top)
                    } else {
                        // Full N-row J scales to length+top; N cancels in this composition.
                        f64::from(m.start)
                            + (y - prefix) * f64::from(m.length) / f64::from(m.length + m.top)
                    },
                ]
            }
            HeightDisposition::Applicable(HeightCase::ScaleAndRestore) => {
                let flat = m.flat?;
                let sx = if x < f64::from(flat.out_left) {
                    if flat.left <= 0 || flat.out_left <= 0 {
                        return None;
                    }
                    x * f64::from(flat.left) / f64::from(flat.out_left)
                } else if x < f64::from(flat.out_left + flat.middle_width) {
                    f64::from(flat.left) + x - f64::from(flat.out_left)
                } else {
                    if flat.right <= 0 || flat.out_right <= 0 {
                        // At W a zero-width right strip still has the middle's endpoint.
                        if x == width {
                            f64::from(flat.width)
                        } else {
                            return None;
                        }
                    } else {
                        f64::from(flat.width - flat.right)
                            + (x - (width - f64::from(flat.out_right))) * f64::from(flat.right)
                                / f64::from(flat.out_right)
                    }
                };
                let sy = if y < f64::from(flat.f) {
                    y
                } else {
                    f64::from(flat.a)
                        + (y - f64::from(flat.f)) * f64::from(flat.b) / (height - f64::from(flat.f))
                };
                // Do not divide by g: the actual whole resize dimensions were truncated.
                [
                    sx * width / f64::from(flat.width),
                    sy * height / f64::from(flat.height),
                ]
            }
        };
        canvas_rect.contains_boundary(source).then_some(source)
    }

    /// Pixel centers use integer sample indices; conversion is explicit on BOTH ends.
    /// For a whole resize q -> (q+.5)*source_size/target_size-.5.
    pub fn inverse_pixel_center(&self, destination: [f64; 2]) -> Option<[f64; 2]> {
        let source = self.inverse_boundary([destination[0] + 0.5, destination[1] + 0.5])?;
        Some([source[0] - 0.5, source[1] - 0.5])
    }
}

pub(crate) fn eval_monotonic_11(dst: &[f64; 11], src_u: f64) -> f64 {
    let u = src_u.clamp(0.0, 1.0) * 10.0;
    let i = (u.floor() as usize).min(9);
    let t = u - i as f64;
    dst[i] + (dst[i + 1] - dst[i]) * t
}

fn invert_monotonic_11(dst: &[f64; 11], dst_u: f64) -> f64 {
    let v = dst_u.clamp(0.0, 1.0);
    for i in 0..10 {
        if v <= dst[i + 1] || i == 9 {
            let span = (dst[i + 1] - dst[i]).max(1e-9);
            let t = ((v - dst[i]) / span).clamp(0.0, 1.0);
            return (i as f64 + t) / 10.0;
        }
    }
    1.0
}

/// Subtract actual final write rectangles. Never treat intermediate allocations
/// or zero-area calls as covering the caller's original image.
fn uncovered_rectangles(canvas: [i32; 2], steps: &[HeightStep]) -> Vec<HeightRect> {
    let mut uncovered = vec![HeightRect::full(canvas)];
    for step in steps {
        if step.target != HeightSurface::Original || !step.from.has_area() || !step.to.has_area() {
            continue;
        }
        let cover = step.to;
        let mut next = Vec::new();
        for rect in uncovered {
            let left = rect.x.max(cover.x);
            let top = rect.y.max(cover.y);
            let right = (rect.x + rect.width).min(cover.x + cover.width);
            let bottom = (rect.y + rect.height).min(cover.y + cover.height);
            if left >= right || top >= bottom {
                next.push(rect);
                continue;
            }
            for remainder in [
                HeightRect::new(rect.x, rect.y, rect.width, top - rect.y),
                HeightRect::new(rect.x, bottom, rect.width, rect.y + rect.height - bottom),
                HeightRect::new(rect.x, top, left - rect.x, bottom - top),
                HeightRect::new(right, top, rect.x + rect.width - right, bottom - top),
            ] {
                if remainder.has_area() {
                    next.push(remainder);
                }
            }
        }
        uncovered = next;
    }
    uncovered
}

#[cfg(test)]
mod coverage_tests {
    use super::*;

    #[test]
    fn calc_angle_cardinal_axes_return_exact_directions() {
        // +X (Right) = 0°
        assert_eq!(calc_angle([100.0, 200.0], [200.0, 200.0]).unwrap(), 0.0);
        // +Y (Bottom in PG) = 90°
        assert_eq!(calc_angle([100.0, 200.0], [100.0, 300.0]).unwrap(), 90.0);
        // -X (Left) = 180°
        assert_eq!(calc_angle([200.0, 200.0], [100.0, 200.0]).unwrap(), 180.0);
        // -Y (Top in PG = upright vertical shin in top-left coords) = 270°
        assert_eq!(calc_angle([100.0, 300.0], [100.0, 200.0]).unwrap(), 270.0);
        // Degenerate zero-length vector = -1°
        assert_eq!(calc_angle([100.0, 200.0], [100.0, 200.0]).unwrap(), -1.0);
        // Quadrants near vertical upright axis agree continuously with 270°
        assert_eq!(calc_angle([100.0, 300.0], [99.9, 200.0]).unwrap(), 270.0);
        assert_eq!(calc_angle([100.0, 300.0], [100.1, 200.0]).unwrap(), 270.0);
    }

    #[test]
    fn uncovered_rects_exclude_intermediates_and_zero_area_writes() {
        let step = HeightStep {
            operation: HeightOperation::FillWhole,
            source: HeightSurface::Left,
            target: HeightSurface::Original,
            source_size: [40, 100],
            target_size: [100, 100],
            from: HeightRect::new(0, 0, 40, 100),
            to: HeightRect::new(0, 0, 40, 100),
        };
        let right = HeightStep {
            to: HeightRect::new(60, 0, 40, 100),
            ..step
        };
        let intermediate = HeightStep {
            target: HeightSurface::VerticalComposite,
            from: HeightRect::new(0, 0, 100, 100),
            to: HeightRect::new(0, 0, 100, 100),
            ..step
        };
        let empty = HeightStep {
            from: HeightRect::new(0, 0, 0, 100),
            to: HeightRect::new(40, 0, 20, 100),
            ..step
        };
        assert_eq!(
            uncovered_rectangles([100, 100], &[step, intermediate, empty, right]),
            [HeightRect::new(40, 0, 20, 100)]
        );
    }
}
