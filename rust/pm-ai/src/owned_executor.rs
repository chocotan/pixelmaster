//! Explicit inference on an already-created ONNX session, with in-process owned tensors.
//! The caller budgets input copies, ORT/provider allocations and output packing separately.
//! No preprocessing, model loading, registry lookup, IPC or artifact publication occurs here.
use anyhow::{ensure, Context, Result};
use ort::session::{Session, SessionOutputs};
use pm_render_contract::raw_timing::{measure, RawPhase};
pub use pm_gpu_engine::aux::ai_region::{
    OwnedModelExecutor, OwnedPreparedAiInput, OwnedTensorBundle, TensorValues,
};
use pm_render_contract::{
    AiTransaction, ElementType, TensorDirection, TensorModel, TensorSlotDescriptor,
    MAX_MAPPING_BYTES, MAX_TENSOR_SLOTS, TENSOR_ALIGNMENT,
};

/// Single-image models use the existing positional binding; LaMa uses `image` and `mask`.
/// The prepared transaction must be checked against a live HostTensorBridge ticket by caller.
pub fn execute_session(
    session: &mut Session,
    expected_model: TensorModel,
    prepared: OwnedPreparedAiInput,
) -> Result<OwnedTensorBundle> {
    prepared.validate()?;
    ensure!(
        prepared.transaction.model == expected_model,
        "owned input belongs to a different model"
    );
    let transaction = prepared.transaction;
    let bundle = prepared.bundle;
    let raw = expected_model == TensorModel::RawNindBayer;
    let image = if raw { measure(RawPhase::InputCopy, || input_value(&bundle, 0))? } else { input_value(&bundle, 0)? };
    let shrink_ro = crate::session::cuda_shrink_run_options_for_session(session)?;
    let outputs = if expected_model == TensorModel::Lama {
        let mask = input_value(&bundle, 1)?;
        let inputs = ort::inputs!["image" => image, "mask" => mask];
        match shrink_ro.as_ref() {
            Some(ro) => session.run_with_options(inputs, ro),
            None => session.run(inputs),
        }
        .map_err(|e| anyhow::anyhow!("owned LaMa run: {e:?}"))?
    } else if raw {
        let inputs = ort::inputs![image];
        measure(RawPhase::OrtRun, || match shrink_ro.as_ref() {
            Some(ro) => session.run_with_options(inputs, ro),
            None => session.run(inputs),
        })
        .map_err(|e| anyhow::anyhow!("owned model run: {e:?}"))?
    } else {
        let inputs = ort::inputs![image];
        match shrink_ro.as_ref() {
            Some(ro) => session.run_with_options(inputs, ro),
            None => session.run(inputs),
        }
        .map_err(|e| anyhow::anyhow!("owned model run: {e:?}"))?
    };
    if raw {
        measure(RawPhase::OutputCopy, || collect_outputs(&transaction, outputs))
    } else {
        collect_outputs(&transaction, outputs)
    }
}
fn input_value(bundle: &OwnedTensorBundle, slot: u16) -> Result<ort::value::Tensor<f32>> {
    let (shape, values) = bundle.nchw(slot)?;
    let dimensions = shape.map(|d| d as usize);
    // Match the existing ndarray -> owned ORT tensor boundary; this is a copy, not zero-copy.
    let view = ndarray::ArrayView4::from_shape(dimensions, values)
        .context("owned input is not contiguous NCHW")?;
    ort::value::Value::from_array(view.to_owned())
        .map_err(|e| anyhow::anyhow!("owned input value: {e:?}"))
}
fn collect_outputs(
    transaction: &AiTransaction,
    outputs: SessionOutputs<'_>,
) -> Result<OwnedTensorBundle> {
    ensure!(
        outputs.len() > 0 && outputs.len() <= MAX_TENSOR_SLOTS,
        "owned output slot count exceeds contract"
    );
    if transaction.model == TensorModel::RawNindBayer {
        ensure!(
            outputs.len() == 1,
            "RawNIND must return one camera RGB tensor"
        );
    }
    let mut byte_len = 0u64;
    // Validate every runtime shape/type and the combined envelope before copying any outputs.
    let shapes = outputs
        .iter()
        .enumerate()
        .map(|(index, (_, value))| {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("owned output tensor: {e:?}"))?;
            let shape = checked_shape(transaction, u16::try_from(index)?, shape, data.len())?;
            byte_len = byte_len
                .checked_add(TENSOR_ALIGNMENT - 1)
                .context("output alignment overflow")?
                / TENSOR_ALIGNMENT
                * TENSOR_ALIGNMENT;
            byte_len = byte_len
                .checked_add(
                    u64::try_from(data.len())?
                        .checked_mul(4)
                        .context("output size overflow")?,
                )
                .context("output envelope overflow")?;
            ensure!(
                byte_len <= MAX_MAPPING_BYTES,
                "owned output exceeds existing tensor envelope"
            );
            if transaction.model == TensorModel::RawNindBayer {
                ensure!(
                    shape == [1, 3, 1024, 1024],
                    "RawNIND output must be camera RGB f32 [1,3,1024,1024]"
                );
                ensure!(
                    data.iter().all(|v| v.is_finite()),
                    "RawNIND output contains non-finite camera RGB"
                );
            }
            Ok(shape)
        })
        .collect::<Result<Vec<_>>>()?;
    let tensors = outputs
        .iter()
        .zip(shapes)
        .enumerate()
        .map(|(index, ((_, value), shape))| {
            let (_, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("owned output tensor: {e:?}"))?;
            Ok(TensorValues {
                slot: u16::try_from(index)?,
                shape,
                values: data.to_vec(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    // Ordinary NaN/Inf/large values intentionally remain for the existing GPU postprocess.
    // RawNIND's millionfold nominal gain also remains unchanged; it is never finite-cleaned.
    OwnedTensorBundle::pack(transaction, TensorDirection::Output, tensors)
}
fn checked_shape(
    transaction: &AiTransaction,
    slot: u16,
    shape: &[i64],
    values: usize,
) -> Result<Vec<u32>> {
    let shape = shape
        .iter()
        .map(|d| u32::try_from(*d).context("ONNX output dimension does not fit u32"))
        .collect::<Result<Vec<_>>>()?;
    let descriptor = TensorSlotDescriptor {
        model: transaction.model,
        direction: TensorDirection::Output,
        request_id: transaction.request_id,
        slot,
        element_type: ElementType::F32,
        rank: u8::try_from(shape.len())?,
        shape,
        offset: 0,
        length: u64::try_from(values)?
            .checked_mul(4)
            .context("output size overflow")?,
        source_id: transaction.source_id,
        source_revision: transaction.source_revision,
        revision: transaction.tensor_revision,
    };
    descriptor.validate()?;
    Ok(descriptor.shape)
}

#[cfg(test)]
#[path = "owned_executor/large_support.rs"]
pub(crate) mod large_support;
#[cfg(test)]
#[path = "owned_executor/large_tests.rs"]
mod large_tests;
#[cfg(test)]
#[path = "owned_executor/local_tests.rs"]
mod local_tests;
#[cfg(test)]
#[path = "owned_executor/testing.rs"]
pub(crate) mod testing;
#[cfg(test)]
#[path = "owned_executor/validation.rs"]
mod validation;
