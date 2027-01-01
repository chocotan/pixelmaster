//! Shared ONNX boundary for body analysis. Pooled sessions stay under the
//! existing analysis owner. Model-specific geometry and output interpretation stay with the model.
use crate::session::SessionRunExt;
use anyhow::{ensure, Context, Result};
use ort::{
    session::{Session, SessionInputs},
    value::{TensorElementType, TensorRef, ValueType},
};
use std::path::Path;

/// Keep each public executor a distinct type, including its model-specific
/// `infer` signature. Direct and pooled sessions use the same validation.
macro_rules! executor {
    ($name:ident, $tag:literal, $filename:ident, $validate:expr) => {
        const MODEL: &str = $tag;

        pub struct $name {
            session: ort::session::Session,
        }

        impl $name {
            pub(crate) fn session(&self) -> &ort::session::Session {
                &self.session
            }

            pub fn new(model_path: &str) -> anyhow::Result<Self> {
                check_filename(model_path)?;
                Self::from_session($crate::session::pm_session(model_path)?)
            }

            pub fn new_cpu(model_path: &str) -> anyhow::Result<Self> {
                check_filename(model_path)?;
                Self::from_session($crate::session::pm_session_cpu(model_path)?)
            }

            pub(crate) fn from_session(session: ort::session::Session) -> anyhow::Result<Self> {
                anyhow::Context::context(($validate)(&session), MODEL)?;
                Ok(Self { session })
            }
        }

        fn check_filename(path: &str) -> anyhow::Result<()> {
            $crate::body_model::check_filename(path, MODEL, $filename)
        }
    };
}
pub(crate) use executor;

pub(crate) fn check_filename(path: &str, model: &str, filename: &str) -> Result<()> {
    ensure!(
        Path::new(path).file_name().and_then(|v| v.to_str()) == Some(filename),
        "{model} requires {filename}"
    );
    Ok(())
}

/// Only a -1 on the batch axis is dynamic. In particular, accepting every
/// negative dimension would also admit invalid -2 metadata and dynamic channels.
pub(crate) fn check_tensor(
    name: &str,
    dtype: &ValueType,
    expected_name: &str,
    expected_type: TensorElementType,
    expected_shape: &[i64],
) -> Result<()> {
    ensure!(
        name == expected_name,
        "tensor must be named {expected_name}, got {name}"
    );
    ensure!(
        matches!(dtype, ValueType::Tensor { ty, shape, .. }
            if *ty == expected_type && shape.len() == expected_shape.len()
            && shape.iter().zip(expected_shape).enumerate().all(|(axis, (actual, expected))|
                actual == expected || (axis == 0 && *actual == -1))),
        "{name} must be {expected_type:?} {expected_shape:?} with only batch dynamic, got {dtype:?}"
    );
    Ok(())
}

pub(crate) fn check_f32(
    name: &str,
    dtype: &ValueType,
    expected_name: &str,
    expected_shape: &[i64],
) -> Result<()> {
    check_tensor(
        name,
        dtype,
        expected_name,
        TensorElementType::Float32,
        expected_shape,
    )
}

pub(crate) fn check_logits(session: &Session, image: &[i64], logits: &[i64]) -> Result<()> {
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 1,
        "requires exactly image -> logits"
    );
    let input = &session.inputs()[0];
    check_f32(input.name(), input.dtype(), "image", image)?;
    let output = &session.outputs()[0];
    check_f32(output.name(), output.dtype(), "logits", logits)
}

/// Invoke the decoder while ORT still owns the output. No logits or flow copy.
pub(crate) fn run_f32<'i, 'v: 'i, T>(
    session: &mut Session,
    model: &str,
    inputs: impl Into<SessionInputs<'i, 'v>>,
    output: &str,
    decode: impl FnOnce(&[i64], &[f32]) -> Result<T>,
) -> Result<T> {
    session.run_shrunk::<T, 0>(
        inputs,
        |error| anyhow::anyhow!("{model} run: {error:?}"),
        |outputs| {
            ensure!(outputs.len() == 1, "{model} requires exactly one output");
            let (shape, data) = outputs
                .get(output)
                .with_context(|| format!("{model} missing {output}"))?
                .try_extract_tensor::<f32>()
                .with_context(|| format!("{model} {output} must be F32"))?;
            decode(shape, data)
        },
    )
}

pub(crate) fn run_logits<T>(
    session: &mut Session,
    model: &str,
    shape: [i64; 4],
    image: &[f32],
    decode: impl FnOnce(&[i64], &[f32]) -> Result<T>,
) -> Result<T> {
    let image = TensorRef::from_array_view((shape, image))
        .with_context(|| format!("{model} image tensor"))?;
    run_f32(
        session,
        model,
        ort::inputs!["image" => image],
        "logits",
        decode,
    )
}

pub(crate) fn validate_unit_plane(model: &str, name: &str, data: &[f32], len: usize) -> Result<()> {
    ensure!(data.len() == len, "{model} prepared {name} length mismatch");
    ensure!(
        data.iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "{model} prepared {name} must be finite in [0,1]"
    );
    Ok(())
}
