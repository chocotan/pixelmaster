//! Own two-logit ordinary-body route executor; successful predictions have no unknown class.

use anyhow::{ensure, Context, Result};
use crate::body_model;
#[cfg(test)]
use crate::body_model::check_f32 as check_tensor;
#[cfg(test)]
use ort::value::{TensorElementType, ValueType};
use crate::{
    body_condition_inputs::{prepare_inputs, PreparedInputs, SIZE},
};

pub const MODEL_FILENAME: &str = "body_condition.onnx";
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

body_model::executor!(BodyConditionV1, "body_condition_v1", MODEL_FILENAME, |session| {
    body_model::check_logits(session, &INPUT_SHAPE, &OUTPUT_SHAPE)
});

impl BodyConditionV1 {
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
        body_model::run_logits(
            &mut self.session,
            MODEL,
            INPUT_SHAPE,
            &prepared.image,
            BodyConditionPrediction::from_logits,
        )
    }
}

fn validate_prepared(prepared: &PreparedInputs) -> Result<()> {
    body_model::validate_unit_plane(MODEL, "image", &prepared.image, 3 * SIZE * SIZE)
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
        assert!(check_filename("models/body_condition.onnx").is_ok());
        for wrong in [
            "attribute_v2.mnn",
            "body_condition.onnx.bak",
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
