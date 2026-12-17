//! Own two-logit ordinary-body route executor; successful predictions have no unknown class.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};

use crate::{
    body_condition_inputs::{prepare_inputs, PreparedInputs, SIZE},
    session::{pm_session, pm_session_cpu},
};

pub const MODEL_FILENAME: &str = "body_condition_v1.onnx";
pub const INPUT_VERSION: &str = crate::body_condition_inputs::VERSION;
const INPUT_SHAPE: [i64; 4] = [1, 3, SIZE as i64, SIZE as i64];
const OUTPUT_SHAPE: [i64; 2] = [1, 2];

/// A validated successful prediction, distinct from an absent model or failed run.
/// This selects an ordinary model route and does not describe a person's attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyConditionPrediction {
    raw_class: u8,
}

impl BodyConditionPrediction {
    pub fn from_logits(shape: &[i64], logits: &[f32]) -> Result<Self> {
        ensure!(
            shape == OUTPUT_SHAPE,
            "body_condition_v1 logits must be F32 {OUTPUT_SHAPE:?}, got {shape:?}"
        );
        ensure!(
            logits.len() == 2 && logits.iter().all(|v| v.is_finite()),
            "body_condition_v1 requires exactly two finite logits"
        );
        Ok(Self {
            raw_class: u8::from(logits[1] > logits[0]),
        })
    }

    pub fn raw_class(self) -> u8 {
        self.raw_class
    }

    pub fn normal_condition(self) -> u8 {
        1 - self.raw_class
    }
}

pub struct BodyConditionV1 {
    session: Session,
}

impl BodyConditionV1 {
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
            session.inputs().len() == 1 && session.outputs().len() == 1,
            "body_condition_v1 requires exactly image -> logits"
        );
        let input = &session.inputs()[0];
        check_tensor(input.name(), input.dtype(), "image", &INPUT_SHAPE)?;
        let output = &session.outputs()[0];
        check_tensor(output.name(), output.dtype(), "logits", &OUTPUT_SHAPE)?;
        Ok(Self { session })
    }

    /// Uses RGB8 in the caller's proxy space and five SDK/SCRFD-order f32 points.
    pub fn infer(
        &mut self,
        image: &image::RgbImage,
        points: &[[f32; 2]; 5],
    ) -> Result<BodyConditionPrediction> {
        let prepared = prepare_inputs(
            image.as_raw(),
            image.width() as usize,
            image.height() as usize,
            points,
        )
        .map_err(anyhow::Error::msg)
        .context("body_condition_v1 prepare image")?;
        self.predict_prepared(prepared)
    }

    pub fn predict_prepared(
        &mut self,
        prepared: PreparedInputs,
    ) -> Result<BodyConditionPrediction> {
        validate_prepared(&prepared)?;
        let image =
            TensorRef::from_array_view(([1usize, 3, SIZE, SIZE], prepared.image.as_slice()))
                .context("body_condition_v1 image tensor")?;
        crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["image" => image],
            |e| anyhow::anyhow!("body_condition_v1 run: {e:?}"),
            |outputs| {
                ensure!(
                    outputs.len() == 1,
                    "body_condition_v1 requires exactly one output"
                );
                let (shape, data) = outputs
                    .get("logits")
                    .context("body_condition_v1 missing logits")?
                    .try_extract_tensor::<f32>()
                    .context("body_condition_v1 logits must be F32")?;
                BodyConditionPrediction::from_logits(shape, data)
            },
        )
    }
}

fn check_filename(path: &str) -> Result<()> {
    ensure!(
        Path::new(path).file_name().and_then(|name| name.to_str()) == Some(MODEL_FILENAME),
        "body_condition_v1 requires {MODEL_FILENAME}"
    );
    Ok(())
}

fn check_tensor(
    name: &str,
    dtype: &ValueType,
    expected_name: &str,
    expected_shape: &[i64],
) -> Result<()> {
    ensure!(
        name == expected_name,
        "body_condition_v1 tensor must be named {expected_name}, got {name}"
    );
    ensure!(matches!(dtype, ValueType::Tensor { ty, shape, .. }
        if *ty == TensorElementType::Float32 && shape.len() == expected_shape.len()
            && shape.iter().zip(expected_shape).enumerate().all(|(axis, (actual, expected))|
                actual == expected || (axis == 0 && *actual == -1))),
        "body_condition_v1 {name} must be F32 {expected_shape:?} with only batch dynamic, got {dtype:?}");
    Ok(())
}

fn validate_prepared(prepared: &PreparedInputs) -> Result<()> {
    ensure!(
        prepared.image.len() == 3 * SIZE * SIZE,
        "body_condition_v1 prepared image length mismatch"
    );
    ensure!(
        prepared
            .image
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "body_condition_v1 prepared image must be finite in [0,1]"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ort::value::{Shape, SymbolicDimensions};

    fn dtype(ty: TensorElementType, shape: &[i64]) -> ValueType {
        ValueType::Tensor {
            ty,
            shape: Shape::new(shape.iter().copied()),
            dimension_symbols: SymbolicDimensions::empty(shape.len()),
        }
    }

    #[test]
    fn abi_accepts_only_exact_f32_names_and_batch_dynamic() {
        for (name, shape) in [("image", &INPUT_SHAPE[..]), ("logits", &OUTPUT_SHAPE[..])] {
            assert!(
                check_tensor(name, &dtype(TensorElementType::Float32, shape), name, shape).is_ok()
            );
            assert!(check_tensor(
                "wrong",
                &dtype(TensorElementType::Float32, shape),
                name,
                shape
            )
            .is_err());
            for ty in [TensorElementType::Float16, TensorElementType::Int64] {
                assert!(check_tensor(name, &dtype(ty, shape), name, shape).is_err());
            }
            let mut dynamic = shape.to_vec();
            dynamic[0] = -1;
            assert!(check_tensor(
                name,
                &dtype(TensorElementType::Float32, &dynamic),
                name,
                shape
            )
            .is_ok());
            for axis in 0..shape.len() {
                for bad in [0, 2 * shape[axis], -2, if axis == 0 { 2 } else { -1 }] {
                    let mut wrong = shape.to_vec();
                    wrong[axis] = bad;
                    assert!(check_tensor(
                        name,
                        &dtype(TensorElementType::Float32, &wrong),
                        name,
                        shape
                    )
                    .is_err());
                }
            }
            assert!(check_tensor(
                name,
                &dtype(TensorElementType::Float32, &shape[1..]),
                name,
                shape
            )
            .is_err());
        }
        assert!(check_filename("models/body_condition_v1.onnx").is_ok());
        for wrong in [
            "attribute_v2.mnn",
            "body_condition_v1.onnx.bak",
            "other.onnx",
        ] {
            assert!(check_filename(wrong).is_err());
        }
    }

    #[test]
    fn logits_strictly_select_raw_class_and_inverse_ordinary_route_with_tie_zero() {
        for (logits, raw, route) in [
            ([2.0, 1.0], 0, 1),
            ([1.0, 2.0], 1, 0),
            ([3.0, 3.0], 0, 1),
            ([-0.0, 0.0], 0, 1),
            ([f32::MIN, f32::MAX], 1, 0),
        ] {
            let prediction = BodyConditionPrediction::from_logits(&[1, 2], &logits).unwrap();
            assert_eq!(prediction.raw_class(), raw);
            assert_eq!(prediction.normal_condition(), route);
        }
        for shape in [&[2][..], &[-1, 2], &[2, 2], &[1, 3], &[1, 1, 2]] {
            assert!(BodyConditionPrediction::from_logits(shape, &[0.0, 1.0]).is_err());
        }
        for values in [&[][..], &[1.0], &[1.0, 2.0, 3.0]] {
            assert!(BodyConditionPrediction::from_logits(&[1, 2], values).is_err());
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for values in [[bad, 0.0], [0.0, bad]] {
                assert!(BodyConditionPrediction::from_logits(&[1, 2], &values).is_err());
            }
        }
    }

    #[test]
    fn prepared_input_rejects_length_range_and_nonfinite_before_runtime() {
        let mut prepared = PreparedInputs {
            image: vec![0.0; 3 * SIZE * SIZE],
            image_u8: Vec::new(),
            matrix: [0.0; 6],
        };
        assert!(validate_prepared(&prepared).is_ok());
        for bad in [-0.001, 1.001, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            prepared.image[0] = bad;
            assert!(validate_prepared(&prepared).is_err());
        }
        prepared.image[0] = 1.0;
        assert!(validate_prepared(&prepared).is_ok());
        prepared.image.pop();
        assert!(validate_prepared(&prepared).is_err());
    }
}
