//! Independent, single-pass executor and backward flow for `body_shaping_v1`.
//!
//! This module's bilinear projection is not pixel-equivalent to the original
//! native cubic upsample. Final image and boundary qualification requires host
//! calibration; this module does not implement a native shader or image warp.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};

use crate::{
    body_shaping_v1_inputs::{prepare_inputs, PreparedBodyShapingInputs, SIZE},
    pose::PoseInstance,
    session::{pm_session, pm_session_cpu},
};

pub const MODEL_FILENAME: &str = "body_shaping_v1.onnx";
pub const INPUT_VERSION: &str = crate::body_shaping_v1_inputs::VERSION;
const AREA: usize = SIZE * SIZE;
const OUTPUT_SHAPE: [i64; 4] = [1, 2, SIZE as i64, SIZE as i64];

/// Independent raw backward displacement, in flow-grid pixel units.
#[derive(Debug, Clone)]
pub struct BodyShapingFlowField {
    pub width: u32,
    pub height: u32,
    /// Row-major 2x3 source-position -> grid-position affine, including -.25.
    pub flow_from_source: [f32; 6],
    /// Row-major 2x2 grid-vector -> source-vector inverse linear transform.
    pub source_from_flow: [f32; 4],
    /// Categorical model input, never a continuous strength or gain.
    pub condition: i64,
    /// Complete interleaved (dx,dy) grid, exactly 256*256*2 finite values.
    pub interleaved_xy: Vec<f32>,
}

impl BodyShapingFlowField {
    pub fn input_version(&self) -> &'static str {
        INPUT_VERSION
    }

    /// Decode an exact NCHW output without loading a runtime or model.
    /// Prepared image/skeleton buffers are unused here; geometry is preserved.
    pub fn from_planar_output(
        prepared: &PreparedBodyShapingInputs,
        shape: &[i64],
        data: &[f32],
        condition: i64,
    ) -> Result<Self> {
        validate_condition(condition)?;
        ensure!(
            shape == OUTPUT_SHAPE,
            "body_shaping_v1 flow must be F32 {OUTPUT_SHAPE:?}, got {shape:?}"
        );
        ensure!(
            data.len() == 2 * AREA,
            "body_shaping_v1 flow length mismatch"
        );
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "body_shaping_v1 flow contains non-finite values"
        );
        validate_geometry(&prepared.flow_from_source, &prepared.source_from_flow)?;
        let mut interleaved_xy = Vec::with_capacity(2 * AREA);
        for index in 0..AREA {
            interleaved_xy.extend_from_slice(&[data[index], data[AREA + index]]);
        }
        Ok(Self {
            width: SIZE as u32,
            height: SIZE as u32,
            flow_from_source: prepared.flow_from_source,
            source_from_flow: prepared.source_from_flow,
            condition,
            interleaved_xy,
        })
    }

    /// Validate a field at cache ingress, before sampling public mutable data.
    /// No magnitude clipping or ROI mask is applied to otherwise valid flow.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.width == SIZE as u32 && self.height == SIZE as u32,
            "body_shaping_v1 grid dimensions must both equal {SIZE}"
        );
        ensure!(
            self.interleaved_xy.len() == 2 * AREA,
            "body_shaping_v1 interleaved flow length mismatch"
        );
        validate_condition(self.condition)?;
        validate_geometry(&self.flow_from_source, &self.source_from_flow)?;
        ensure!(
            self.interleaved_xy.iter().all(|v| v.is_finite()),
            "body_shaping_v1 interleaved flow contains non-finite values"
        );
        Ok(())
    }

    /// Convert proxy geometry to source pixels; translations and raw flow stay fixed.
    /// Invalid or unrepresentable scales leave the entire field unchanged.
    pub fn scale_to_source(&mut self, sx: f32, sy: f32) -> Result<()> {
        ensure!(
            sx.is_finite() && sy.is_finite() && sx > 0.0 && sy > 0.0,
            "body_shaping_v1 source scales must be finite and positive"
        );
        self.validate()?;
        let mut forward = self.flow_from_source;
        let mut inverse = self.source_from_flow;
        forward[0] /= sx;
        forward[1] /= sy;
        forward[3] /= sx;
        forward[4] /= sy;
        inverse[0] *= sx;
        inverse[1] *= sx;
        inverse[2] *= sy;
        inverse[3] *= sy;
        validate_geometry(&forward, &inverse)?;
        self.flow_from_source = forward;
        self.source_from_flow = inverse;
        Ok(())
    }

    /// Smoothstep taper in `[0, 1]` that is 0 on the 256-grid crop boundary and 1 once the sample
    /// is `band` grid cells inside it (0 outside). Used only by the protected scene lattice; the raw
    /// sampler below keeps its hard-zero border contract.
    pub fn crop_edge_weight(&self, x: f32, y: f32, band: f32) -> f32 {
        let [a, b, tx, c, d, ty] = self.flow_from_source.map(f64::from);
        let u = a * f64::from(x) + b * f64::from(y) + tx;
        let v = c * f64::from(x) + d * f64::from(y) + ty;
        let last = (SIZE - 1) as f64;
        let inside = u.min(last - u).min(v.min(last - v));
        if !inside.is_finite() || inside <= 0.0 {
            return 0.0;
        }
        let t = (inside / f64::from(band.max(1e-3))).min(1.0);
        (t * t * (3.0 - 2.0 * t)) as f32
    }

    /// Source-pixel displacement for top-left-origin backward sampling `image(p+F)`.
    /// Both components retain their model signs. Strength is a signed multiplier.
    /// Grid centers in closed [0,255]^2 are bilinear (last taps repeat at 255);
    /// any position outside that rectangle returns zero, without an edge taper.
    /// Call validate() after constructing or mutating public fields, before sampling.
    #[inline]
    pub fn sample_source_displacement(&self, x: f32, y: f32, strength: f32) -> Result<(f32, f32)> {
        ensure!(
            x.is_finite() && y.is_finite() && strength.is_finite(),
            "body_shaping_v1 sample coordinates and strength must be finite"
        );
        ensure!(
            self.width == SIZE as u32
                && self.height == SIZE as u32
                && self.interleaved_xy.len() == 2 * AREA,
            "body_shaping_v1 sample requires a complete 256x256 field"
        );
        self.sample::<false>(x, y, strength)
    }

    /// RawBodyScene validates geometry and buffer size on construction and checks the point.
    #[inline]
    pub(crate) fn sample_validated(&self, x: f32, y: f32, strength: f32) -> Result<(f32, f32)> {
        self.sample::<true>(x, y, strength)
    }

    #[inline]
    fn sample<const VALIDATED: bool>(&self, x: f32, y: f32, strength: f32) -> Result<(f32, f32)> {
        if strength == 0.0 {
            return Ok((0.0, 0.0));
        }
        let [a, b, tx, c, d, ty] = self.flow_from_source.map(f64::from);
        let u = a * f64::from(x) + b * f64::from(y) + tx;
        let v = c * f64::from(x) + d * f64::from(y) + ty;
        // Products of finite f32 coefficients and coordinates cannot overflow f64.
        ensure!(VALIDATED || (u.is_finite() && v.is_finite()), "body_shaping_v1 invalid sample affine");
        let last = (SIZE - 1) as f64;
        if u < 0.0 || v < 0.0 || u > last || v > last {
            return Ok((0.0, 0.0));
        }
        let (x0, y0) = (u.floor() as usize, v.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(SIZE - 1), (y0 + 1).min(SIZE - 1));
        let (fx, fy) = (u - x0 as f64, v - y0 as f64);
        let tap = |xx: usize, yy: usize| {
            let i = 2 * (yy * SIZE + xx);
            &self.interleaved_xy[i..i + 2]
        };
        let (p00, p10) = (tap(x0, y0), tap(x1, y0));
        let (p01, p11) = (tap(x0, y1), tap(x1, y1));
        let component = |axis: usize| {
            let top = f64::from(p00[axis]) * (1.0 - fx) + f64::from(p10[axis]) * fx;
            let bottom = f64::from(p01[axis]) * (1.0 - fx) + f64::from(p11[axis]) * fx;
            (top * (1.0 - fy) + bottom * fy) * f64::from(strength)
        };
        let (du, dv) = (component(0), component(1));
        let [r0, r1, r2, r3] = self.source_from_flow.map(f64::from);
        let displacement = ((r0 * du + r1 * dv) as f32, (r2 * du + r3 * dv) as f32);
        ensure!(
            displacement.0.is_finite() && displacement.1.is_finite(),
            "body_shaping_v1 source displacement is not finite F32"
        );
        Ok(displacement)
    }
}

pub struct BodyShapingV1 {
    session: Session,
}

impl BodyShapingV1 {
    pub(crate) fn session(&self) -> &Session { &self.session }

    pub fn new(model_path: &str) -> Result<Self> {
        check_filename(model_path)?;
        Self::from_session(pm_session(model_path)?)
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        check_filename(model_path)?;
        Self::from_session(pm_session_cpu(model_path)?)
    }

    pub(crate) fn from_session(session: Session) -> Result<Self> {
        ensure!(
            session.inputs().len() == 3 && session.outputs().len() == 1,
            "body_shaping_v1 requires exactly image, skeleton, condition -> flow"
        );
        for (name, ty, shape) in [
            ("image", TensorElementType::Float32, &[1, 3, 256, 256][..]),
            (
                "skeleton",
                TensorElementType::Float32,
                &[1, 14, 256, 256][..],
            ),
            ("condition", TensorElementType::Int64, &[1][..]),
        ] {
            let outlet = session
                .inputs()
                .iter()
                .find(|outlet| outlet.name() == name)
                .with_context(|| format!("body_shaping_v1 missing input {name}"))?;
            check_tensor(outlet.name(), outlet.dtype(), name, ty, shape)?;
        }
        let outlet = &session.outputs()[0];
        check_tensor(
            outlet.name(),
            outlet.dtype(),
            "flow",
            TensorElementType::Float32,
            &OUTPUT_SHAPE,
        )?;
        Ok(Self { session })
    }

    /// Run once on the caller's RGB proxy and its pose, with an explicit category.
    pub fn infer(
        &mut self,
        image: &image::RgbImage,
        pose: &PoseInstance,
        condition: i64,
    ) -> Result<BodyShapingFlowField> {
        validate_condition(condition)?;
        let prepared = prepare_inputs(
            image.as_raw(),
            image.width() as usize,
            image.height() as usize,
            pose.bbox,
            &pose.keypoints,
        )?;
        self.predict_prepared(prepared, condition)
    }

    /// One prediction only: a future enhancement must prepare a newly warped photo
    /// and call this model again. Reusing/scaling the first flow is not feedback.
    pub fn predict_prepared(
        &mut self,
        prepared: PreparedBodyShapingInputs,
        condition: i64,
    ) -> Result<BodyShapingFlowField> {
        validate_condition(condition)?;
        validate_prepared(&prepared)?;
        let image =
            TensorRef::from_array_view(([1usize, 3, SIZE, SIZE], prepared.image.as_slice()))
                .context("body_shaping_v1 image tensor")?;
        let skeleton =
            TensorRef::from_array_view(([1usize, 14, SIZE, SIZE], prepared.skeleton.as_slice()))
                .context("body_shaping_v1 skeleton tensor")?;
        let condition_values = [condition];
        let category = TensorRef::from_array_view(([1usize], condition_values.as_slice()))
            .context("body_shaping_v1 condition tensor")?;
        crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![
                "image" => image, "skeleton" => skeleton, "condition" => category,
            ],
            |e| anyhow::anyhow!("body_shaping_v1 run: {e:?}"),
            |outputs| {
                ensure!(
                    outputs.len() == 1,
                    "body_shaping_v1 requires exactly one output"
                );
                let (shape, data) = outputs
                    .get("flow")
                    .context("body_shaping_v1 missing flow")?
                    .try_extract_tensor::<f32>()
                    .context("body_shaping_v1 flow must be F32")?;
                BodyShapingFlowField::from_planar_output(&prepared, shape, data, condition)
            },
        )
    }
}

fn check_filename(path: &str) -> Result<()> {
    ensure!(
        Path::new(path).file_name().and_then(|name| name.to_str()) == Some(MODEL_FILENAME),
        "body_shaping_v1 requires {MODEL_FILENAME}"
    );
    Ok(())
}

fn check_tensor(
    name: &str,
    dtype: &ValueType,
    expected_name: &str,
    expected_type: TensorElementType,
    expected_shape: &[i64],
) -> Result<()> {
    ensure!(
        name == expected_name,
        "body_shaping_v1 tensor must be named {expected_name}, got {name}"
    );
    ensure!(
        matches!(dtype, ValueType::Tensor { ty, shape, .. }
            if *ty == expected_type && shape.len() == expected_shape.len()
                && shape.iter().zip(expected_shape).enumerate().all(|(axis, (actual, expected))|
                    actual == expected || (axis == 0 && *actual == -1))),
        "body_shaping_v1 {name} must be {expected_type:?} {expected_shape:?} with only batch dynamic, got {dtype:?}"
    );
    Ok(())
}

fn validate_condition(condition: i64) -> Result<()> {
    ensure!(
        (0..=2).contains(&condition),
        "body_shaping_v1 condition must be 0, 1, or 2"
    );
    Ok(())
}

fn validate_geometry(forward: &[f32; 6], inverse: &[f32; 4]) -> Result<()> {
    ensure!(
        forward.iter().chain(inverse).all(|v| v.is_finite()),
        "body_shaping_v1 matrices must be finite"
    );
    let [a, b, _, c, d, _] = forward.map(f64::from);
    let [e, f, g, h] = inverse.map(f64::from);
    ensure!(
        a * d - b * c != 0.0 && e * h - f * g != 0.0,
        "body_shaping_v1 matrices must have nonzero determinants"
    );
    ensure!(
        (a * e + b * g - 1.0).abs() <= 1e-4
            && (a * f + b * h).abs() <= 1e-4
            && (c * e + d * g).abs() <= 1e-4
            && (c * f + d * h - 1.0).abs() <= 1e-4,
        "body_shaping_v1 vector matrix must invert the affine linear part"
    );
    Ok(())
}

fn validate_prepared(prepared: &PreparedBodyShapingInputs) -> Result<()> {
    ensure!(
        prepared.image.len() == 3 * AREA && prepared.skeleton.len() == 14 * AREA,
        "body_shaping_v1 prepared image/skeleton length mismatch"
    );
    ensure!(
        prepared
            .image
            .iter()
            .chain(&prepared.skeleton)
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "body_shaping_v1 prepared image/skeleton must be finite in [0,1]"
    );
    ensure!(
        prepared.crop.2 > 0,
        "body_shaping_v1 prepared crop side must be positive"
    );
    validate_geometry(&prepared.flow_from_source, &prepared.source_from_flow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ort::value::{Shape, SymbolicDimensions};

    fn prepared() -> PreparedBodyShapingInputs {
        PreparedBodyShapingInputs {
            image: vec![0.0; 3 * AREA],
            skeleton: vec![0.0; 14 * AREA],
            flow_from_source: [1.0, 0.0, -0.25, 0.0, 1.0, -0.25],
            source_from_flow: [1.0, 0.0, 0.0, 1.0],
            crop: (0, 0, 256),
        }
    }

    fn field(dx: f32, dy: f32) -> BodyShapingFlowField {
        let mut planar = vec![dx; 2 * AREA];
        planar[AREA..].fill(dy);
        BodyShapingFlowField::from_planar_output(&prepared(), &OUTPUT_SHAPE, &planar, 1).unwrap()
    }

    fn assert_xy(actual: (f32, f32), expected: (f32, f32)) {
        assert!(
            (actual.0 - expected.0).abs() < 1e-5,
            "{actual:?} != {expected:?}"
        );
        assert!(
            (actual.1 - expected.1).abs() < 1e-5,
            "{actual:?} != {expected:?}"
        );
    }

    fn dtype(ty: TensorElementType, shape: &[i64]) -> ValueType {
        // ValueType is pure metadata; Outlet::new can initialize ORT's editor API.
        ValueType::Tensor {
            ty,
            shape: Shape::new(shape.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(shape.len()),
        }
    }

    #[test]
    fn metadata_requires_exact_names_dtypes_and_only_batch_dynamic() {
        for (name, ty, shape) in [
            ("image", TensorElementType::Float32, &[1, 3, 256, 256][..]),
            (
                "skeleton",
                TensorElementType::Float32,
                &[1, 14, 256, 256][..],
            ),
            ("condition", TensorElementType::Int64, &[1][..]),
            ("flow", TensorElementType::Float32, &OUTPUT_SHAPE[..]),
        ] {
            let value_type = dtype(ty, shape);
            assert!(check_tensor(name, &value_type, name, ty, shape).is_ok());
            assert!(check_tensor("wrong", &value_type, name, ty, shape).is_err());
            assert!(check_tensor(
                name,
                &dtype(TensorElementType::Int32, shape),
                name,
                ty,
                shape
            )
            .is_err());
            let mut dynamic = shape.to_vec();
            dynamic[0] = -1;
            assert!(check_tensor(name, &dtype(ty, &dynamic), name, ty, shape).is_ok());
            let mut wrong = shape.to_vec();
            wrong[0] = 2;
            assert!(check_tensor(name, &dtype(ty, &wrong), name, ty, shape).is_err());
            if shape.len() > 1 {
                wrong = shape.to_vec();
                wrong[1] = -1;
                assert!(check_tensor(name, &dtype(ty, &wrong), name, ty, shape).is_err());
            }
        }
        assert!(check_filename("models/body_shaping_v1.onnx").is_ok());
        assert!(check_filename("models/other.onnx").is_err());
    }

    #[test]
    fn output_rejects_wrong_shape_length_nonfinite_and_condition() {
        let inputs = prepared();
        let mut data = vec![0.0; 2 * AREA];
        for shape in [
            &[1, 256, 256, 2][..],
            &[1, 2, 256, 255][..],
            &[2, 256, 256][..],
            &[-1, 2, 256, 256][..],
        ] {
            assert!(BodyShapingFlowField::from_planar_output(&inputs, shape, &data, 0).is_err());
        }
        assert!(BodyShapingFlowField::from_planar_output(
            &inputs,
            &OUTPUT_SHAPE,
            &data[..data.len() - 1],
            0
        )
        .is_err());
        for condition in [-1, 3, i64::MAX] {
            assert!(BodyShapingFlowField::from_planar_output(
                &inputs,
                &OUTPUT_SHAPE,
                &data,
                condition
            )
            .is_err());
        }
        for condition in 0..=2 {
            let flow =
                BodyShapingFlowField::from_planar_output(&inputs, &OUTPUT_SHAPE, &data, condition)
                    .unwrap();
            assert_eq!(flow.condition, condition);
            assert_eq!(flow.input_version(), INPUT_VERSION);
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            data[2 * AREA - 1] = bad;
            assert!(
                BodyShapingFlowField::from_planar_output(&inputs, &OUTPUT_SHAPE, &data, 0).is_err()
            );
        }
    }

    #[test]
    fn matrices_must_be_finite_nonsingular_and_inverse() {
        let mut inputs = prepared();
        let data = vec![0.0; 2 * AREA];
        for (forward, inverse) in [
            ([0.0; 6], inputs.source_from_flow),
            (inputs.flow_from_source, [0.0; 4]),
            ([1.0, 0.0, f32::NAN, 0.0, 1.0, 0.0], inputs.source_from_flow),
            (inputs.flow_from_source, [f32::INFINITY, 0.0, 0.0, 1.0]),
            (inputs.flow_from_source, [2.0, 0.0, 0.0, 1.0]),
        ] {
            inputs.flow_from_source = forward;
            inputs.source_from_flow = inverse;
            assert!(
                BodyShapingFlowField::from_planar_output(&inputs, &OUTPUT_SHAPE, &data, 0).is_err()
            );
        }
        assert!(
            validate_geometry(&[1e-20, 0.0, 0.0, 0.0, 1e-20, 0.0], &[1e20, 0.0, 0.0, 1e20]).is_ok()
        );
    }

    #[test]
    fn cache_validation_rejects_incomplete_or_invalid_fields_without_clipping() {
        let valid = field(1e20, -1e20);
        assert!(valid.validate().is_ok());
        for size in [0, 255, 257, u32::MAX] {
            let mut bad = valid.clone();
            bad.width = size;
            assert!(bad.validate().is_err());
            bad.width = valid.width;
            bad.height = size;
            assert!(bad.validate().is_err());
        }
        let mut bad = valid.clone();
        bad.interleaved_xy.pop();
        assert!(bad.validate().is_err());
        bad = valid.clone();
        bad.interleaved_xy[0] = f32::NAN;
        assert!(bad.validate().is_err());
        bad = valid.clone();
        bad.condition = 3;
        assert!(bad.validate().is_err());
        bad = valid;
        bad.flow_from_source[4] = 0.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn constant_units_keep_both_backward_sampling_signs_and_strength() {
        for (dx, dy) in [(1.0, 0.0), (0.0, 1.0), (-1.0, -2.0), (1.0, 2.0)] {
            let flow = field(dx, dy);
            assert_eq!(&flow.interleaved_xy[..2], &[dx, dy]);
            assert_eq!(&flow.interleaved_xy[2 * AREA - 2..], &[dx, dy]);
            for strength in [-1.0, 0.5, 1.0, 2.0] {
                assert_xy(
                    flow.sample_source_displacement(100.25, 80.25, strength)
                        .unwrap(),
                    (dx * strength, dy * strength),
                );
            }
        }
    }

    #[test]
    fn bilinear_ramp_uses_prepared_quarter_offset_without_taper() {
        let inputs = prepared();
        let mut data = vec![0.0; 2 * AREA];
        for y in 0..SIZE {
            for x in 0..SIZE {
                data[y * SIZE + x] = x as f32 + 2.0 * y as f32;
                data[AREA + y * SIZE + x] = 3.0 * x as f32 - y as f32;
            }
        }
        let flow =
            BodyShapingFlowField::from_planar_output(&inputs, &OUTPUT_SHAPE, &data, 2).unwrap();
        assert_eq!(flow.flow_from_source, inputs.flow_from_source);
        assert_eq!(flow.source_from_flow, inputs.source_from_flow);
        assert_xy(
            flow.sample_source_displacement(10.75, 20.5, 1.0).unwrap(),
            (51.0, 11.25),
        );
        assert_xy(
            flow.sample_source_displacement(0.25, 0.25, 1.0).unwrap(),
            (0.0, 0.0),
        );
        assert_xy(
            flow.sample_source_displacement(255.25, 255.25, 1.0)
                .unwrap(),
            (765.0, 510.0),
        );
    }

    #[test]
    fn anisotropic_proxy_scaling_updates_columns_and_rows_without_vector_translation() {
        let mut flow = field(2.0, 3.0);
        flow.flow_from_source = [0.5, 0.25, -10.25, 0.25, 0.25, -5.25];
        flow.source_from_flow = [4.0, -4.0, -4.0, 8.0];
        let proxy_sample = flow.sample_source_displacement(100.0, 80.0, 0.5).unwrap();
        let raw = flow.interleaved_xy.clone();
        flow.scale_to_source(2.0, 3.0).unwrap();
        assert_eq!(
            flow.flow_from_source,
            [0.25, 0.25 / 3.0, -10.25, 0.125, 0.25 / 3.0, -5.25]
        );
        assert_eq!(flow.source_from_flow, [8.0, -8.0, -12.0, 24.0]);
        assert_eq!(flow.interleaved_xy, raw);
        assert_xy(
            flow.sample_source_displacement(200.0, 240.0, 0.5).unwrap(),
            (proxy_sample.0 * 2.0, proxy_sample.1 * 3.0),
        );
    }

    #[test]
    fn bad_scales_are_errors_and_leave_geometry_unchanged() {
        let mut flow = field(1.0, 1.0);
        for (sx, sy) in [
            (0.0, 1.0),
            (1.0, -1.0),
            (f32::NAN, 1.0),
            (1.0, f32::INFINITY),
            (f32::from_bits(1), 1.0),
        ] {
            let before = flow.clone();
            assert!(flow.scale_to_source(sx, sy).is_err());
            assert_eq!(flow.flow_from_source, before.flow_from_source);
            assert_eq!(flow.source_from_flow, before.source_from_flow);
            assert_eq!(flow.interleaved_xy, before.interleaved_xy);
        }
    }

    #[test]
    fn outside_is_zero_border_centers_are_supported_and_zero_strength_is_identity() {
        let flow = field(1.0, 2.0);
        for (x, y) in [
            (0.249, 20.0),
            (20.0, 0.249),
            (255.251, 20.0),
            (20.0, 255.251),
            (-1e20, 1e20),
        ] {
            assert_eq!(
                flow.sample_source_displacement(x, y, 1.0).unwrap(),
                (0.0, 0.0)
            );
        }
        for (x, y) in [(0.25, 0.25), (255.25, 255.25)] {
            assert_eq!(
                flow.sample_source_displacement(x, y, 1.0).unwrap(),
                (1.0, 2.0)
            );
            assert_eq!(
                flow.sample_source_displacement(x, y, 0.0).unwrap(),
                (0.0, 0.0)
            );
        }
        assert!(flow.sample_source_displacement(f32::NAN, 1.0, 1.0).is_err());
        assert!(flow
            .sample_source_displacement(1.0, 1.0, f32::INFINITY)
            .is_err());
        let mut invalid = flow;
        invalid.interleaved_xy[0] = f32::NAN;
        assert!(invalid.sample_source_displacement(0.25, 0.25, 1.0).is_err());
    }

    #[test]
    fn finite_extreme_flow_is_preserved_and_unrepresentable_displacement_errors() {
        let flow = field(f32::MAX, -f32::MAX);
        assert!(flow.validate().is_ok());
        assert_eq!(
            flow.sample_source_displacement(10.75, 20.5, 1.0).unwrap(),
            (f32::MAX, -f32::MAX)
        );
        assert!(flow.sample_source_displacement(10.75, 20.5, 2.0).is_err());
    }

    #[test]
    fn prepared_buffers_reject_bad_lengths_ranges_and_nonfinite_values() {
        let mut inputs = prepared();
        assert!(validate_prepared(&inputs).is_ok());
        inputs.image.pop();
        assert!(validate_prepared(&inputs).is_err());
        inputs.image.push(0.0);
        for bad in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            inputs.skeleton[0] = bad;
            assert!(validate_prepared(&inputs).is_err());
        }
        inputs.skeleton[0] = 0.0;
        inputs.crop.2 = 0;
        assert!(validate_prepared(&inputs).is_err());
    }
}
