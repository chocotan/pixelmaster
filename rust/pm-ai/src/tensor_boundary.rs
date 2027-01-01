use anyhow::{bail, Context, Result};
use ndarray::{ArrayView4, ArrayViewD, Ix4, IxDyn};
use ort::session::Session;
use pm_render_contract::raw_timing::{measure, RawPhase, RawTimer};
use pm_engine::PreparedAiInput;
use pm_render_contract::{
    ElementType, ReadOnlyTensorBundle, SealedTensorBundle,
    TensorBundleDescriptor, TensorDirection, TensorModel, TensorSlotDescriptor, TENSOR_ALIGNMENT,
};

/// Only landmark consumers support legacy positional outputs. A named
/// output with an incompatible type is an error, never a reason to retry.
pub(crate) fn landmark_f32_output(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    fallback_idx: usize,
) -> Result<Vec<f32>> {
    let value = outputs
        .get(name)
        .map(|value| value.view())
        .or_else(|| outputs.values().nth(fallback_idx))
        .with_context(|| format!("missing output {name} (#{fallback_idx})"))?;
    let (_, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|error| anyhow::anyhow!("landmark output {name} expected f32: {error:?}"))?;
    Ok(data.to_vec())
}

pub trait PreparedModelExecutor {
    fn model(&self) -> TensorModel;

    /// Executes ONNX on caller-prepared tensors without resizing or normalization.
    fn execute_prepared(&mut self, prepared: PreparedAiInput) -> Result<SealedTensorBundle>;
}

pub(crate) fn execute_single_input_session(
    session: &mut Session,
    expected_model: TensorModel,
    prepared: PreparedAiInput,
) -> Result<SealedTensorBundle> {
    let transaction = prepared.transaction;
    if transaction.model != expected_model {
        bail!("prepared input belongs to a different model");
    }
    let bundle = ModelTensorBundle::from_mapping(prepared.bundle);
    let input = bundle.nchw_f32(
        expected_model,
        TensorDirection::Input,
        transaction.request_id,
        0,
    )?;
    let raw = expected_model == TensorModel::RawNindBayer;
    let copy = raw.then(|| RawTimer::start(RawPhase::InputCopy));
    let value = ort::value::Value::from_array(input.to_owned())
        .map_err(|error| anyhow::anyhow!("prepared input value: {error:?}"))?;
    if let Some(copy) = copy { copy.finish(true); }
    let shrink_ro = crate::session::cuda_shrink_run_options_for_session(session)?;
    let run_inputs = ort::inputs![value];
    let outputs = if raw {
        measure(RawPhase::OrtRun, || match shrink_ro.as_ref() {
            Some(ro) => session.run_with_options(run_inputs, ro),
            None => session.run(run_inputs),
        })
    } else {
        match shrink_ro.as_ref() {
            Some(ro) => session.run_with_options(run_inputs, ro),
            None => session.run(run_inputs),
        }
    }.map_err(|error| anyhow::anyhow!("prepared model run: {error:?}"))?;
    if raw {
        measure(RawPhase::OutputCopy, || seal_session_outputs(transaction, outputs))
    } else {
        seal_session_outputs(transaction, outputs)
    }
}

pub(crate) fn execute_lama_session(
    session: &mut Session,
    prepared: PreparedAiInput,
) -> Result<SealedTensorBundle> {
    let transaction = prepared.transaction;
    if transaction.model != TensorModel::Lama {
        bail!("prepared input belongs to a different model");
    }
    let bundle = ModelTensorBundle::from_mapping(prepared.bundle);
    let image = bundle.nchw_f32(
        TensorModel::Lama,
        TensorDirection::Input,
        transaction.request_id,
        0,
    )?;
    let mask = bundle.nchw_f32(
        TensorModel::Lama,
        TensorDirection::Input,
        transaction.request_id,
        1,
    )?;
    let image_value = ort::value::Value::from_array(image.to_owned())
        .map_err(|error| anyhow::anyhow!("prepared LaMa image value: {error:?}"))?;
    let mask_value = ort::value::Value::from_array(mask.to_owned())
        .map_err(|error| anyhow::anyhow!("prepared LaMa mask value: {error:?}"))?;
    let shrink_ro = crate::session::cuda_shrink_run_options_for_session(session)?;
    let run_inputs = ort::inputs!["image" => image_value, "mask" => mask_value];
    let outputs = match shrink_ro.as_ref() {
        Some(ro) => session.run_with_options(run_inputs, ro),
        None => session.run(run_inputs),
    }
    .map_err(|error| anyhow::anyhow!("prepared LaMa run: {error:?}"))?;
    seal_session_outputs(transaction, outputs)
}

fn seal_session_outputs(
    transaction: pm_render_contract::AiTransaction,
    outputs: ort::session::SessionOutputs<'_>,
) -> Result<SealedTensorBundle> {
    let mut owned = Vec::new();
    for (_, value) in outputs.iter() {
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow::anyhow!("prepared output tensor: {error:?}"))?;
        owned.push((
            shape
                .iter()
                .map(|dimension| *dimension as u32)
                .collect::<Vec<_>>(),
            data.to_vec(),
        ));
    }
    if owned.is_empty() {
        bail!("prepared model returned no outputs");
    }
    let borrowed = owned
        .iter()
        .enumerate()
        .map(|(slot, (shape, values))| F32TensorOutput {
            model: transaction.model,
            request_id: transaction.request_id,
            slot: slot as u16,
            shape,
            values,
        })
        .collect::<Vec<_>>();
    seal_f32_outputs(
        "pm-ai-prepared-output",
        transaction.source_id,
        transaction.source_revision,
        transaction.tensor_revision,
        &borrowed,
    )
}

pub struct ModelTensorBundle {
    mapping: ReadOnlyTensorBundle,
}

impl ModelTensorBundle {
    pub fn from_mapping(mapping: ReadOnlyTensorBundle) -> Self {
        Self { mapping }
    }

    pub fn f32(
        &self,
        model: TensorModel,
        direction: TensorDirection,
        request_id: u64,
        slot: u16,
    ) -> Result<ArrayViewD<'_, f32>> {
        let descriptor = self
            .mapping
            .descriptor()
            .slots
            .iter()
            .find(|candidate| {
                candidate.model == model
                    && candidate.direction == direction
                    && candidate.request_id == request_id
                    && candidate.slot == slot
            })
            .context("tensor bundle does not contain the requested model slot")?;
        if descriptor.element_type != ElementType::F32
            || usize::from(descriptor.rank) != descriptor.shape.len()
        {
            bail!("requested model tensor is not a valid f32 tensor");
        }
        let start = usize::try_from(descriptor.offset)?;
        let end = usize::try_from(descriptor.offset + descriptor.length)?;
        let bytes = &self.mapping.as_slice()[start..end];
        if !(bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            bail!("f32 tensor payload is not naturally aligned");
        }
        let values =
            unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) };
        let shape = descriptor
            .shape
            .iter()
            .map(|dimension| *dimension as usize)
            .collect::<Vec<_>>();
        ArrayViewD::from_shape(IxDyn(&shape), values)
            .context("tensor payload is not contiguous in its declared shape")
    }

    pub fn nchw_f32(
        &self,
        model: TensorModel,
        direction: TensorDirection,
        request_id: u64,
        slot: u16,
    ) -> Result<ArrayView4<'_, f32>> {
        let tensor = self.f32(model, direction, request_id, slot)?;
        if tensor.ndim() != 4 {
            bail!("requested model tensor is not rank-4 f32 NCHW");
        }
        tensor
            .into_dimensionality::<Ix4>()
            .context("tensor payload is not rank-4 NCHW")
    }
}

pub struct F32TensorOutput<'a> {
    pub model: TensorModel,
    pub request_id: u64,
    pub slot: u16,
    pub shape: &'a [u32],
    pub values: &'a [f32],
}

pub fn seal_f32_outputs(
    name: &str,
    source_id: u64,
    source_revision: u64,
    revision: u64,
    outputs: &[F32TensorOutput<'_>],
) -> Result<SealedTensorBundle> {
    if outputs.is_empty() {
        bail!("model output bundle must contain at least one tensor");
    }
    let mut slots = Vec::with_capacity(outputs.len());
    let mut payload = Vec::new();
    for output in outputs {
        let offset = align_up(payload.len() as u64, TENSOR_ALIGNMENT)?;
        payload.resize(usize::try_from(offset)?, 0);
        let expected = output.shape.iter().try_fold(1usize, |total, dimension| {
            total
                .checked_mul(*dimension as usize)
                .context("model output shape overflow")
        })?;
        if expected != output.values.len() {
            bail!("model output shape does not match its values");
        }
        for value in output.values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        slots.push(TensorSlotDescriptor {
            model: output.model,
            direction: TensorDirection::Output,
            request_id: output.request_id,
            slot: output.slot,
            element_type: ElementType::F32,
            rank: u8::try_from(output.shape.len())?,
            shape: output.shape.to_vec(),
            offset,
            length: u64::try_from(output.values.len() * 4)?,
            source_id,
            source_revision,
            revision,
        });
    }
    let descriptor = TensorBundleDescriptor {
        byte_len: u64::try_from(payload.len())?,
        source_id,
        source_revision,
        revision,
        slots,
    };
    Ok(SealedTensorBundle::create(name, descriptor, &payload)?)
}

fn align_up(value: u64, alignment: u64) -> Result<u64> {
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
        .context("tensor alignment overflow")
}

#[cfg(test)]
fn f32_bytes_for_test(values: &[f32]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pm_render_contract::AiTransform;

    struct FakeExecutor;

    impl PreparedModelExecutor for FakeExecutor {
        fn model(&self) -> TensorModel {
            TensorModel::Scrfd
        }

        fn execute_prepared(&mut self, prepared: PreparedAiInput) -> Result<SealedTensorBundle> {
            let request_id = prepared.transaction.request_id;
            let source_id = prepared.transaction.source_id;
            let source_revision = prepared.transaction.source_revision;
            let revision = prepared.transaction.tensor_revision;
            let input = ModelTensorBundle::from_mapping(prepared.bundle);
            let view = input.nchw_f32(TensorModel::Scrfd, TensorDirection::Input, request_id, 0)?;
            anyhow::ensure!(view.shape() == [1, 3, 2, 2]);
            seal_f32_outputs(
                "pm-ai-fake-executor",
                source_id,
                source_revision,
                revision,
                &[F32TensorOutput {
                    model: TensorModel::Scrfd,
                    request_id,
                    slot: 0,
                    shape: &[1, 1, 1, 1],
                    values: &[0.75],
                }],
            )
        }
    }

    #[test]
    fn prepared_executor_consumes_worker_bundle_and_seals_raw_onnx_output() {
        let values: Vec<f32> = (0..12).map(|value| value as f32 / 12.0).collect();
        let descriptor = TensorBundleDescriptor {
            byte_len: 48,
            source_id: 7,
            source_revision: 3,
            revision: 9,
            slots: vec![TensorSlotDescriptor {
                model: TensorModel::Scrfd,
                direction: TensorDirection::Input,
                request_id: 11,
                slot: 0,
                element_type: ElementType::F32,
                rank: 4,
                shape: vec![1, 3, 2, 2],
                offset: 0,
                length: 48,
                source_id: 7,
                source_revision: 3,
                revision: 9,
            }],
        };
        let sealed = SealedTensorBundle::create(
            "pm-ai-prepared-test",
            descriptor.clone(),
            super::f32_bytes_for_test(&values),
        )
        .unwrap();
        let prepared = PreparedAiInput {
            transaction: pm_render_contract::AiTransaction {
                model: TensorModel::Scrfd,
                request_id: 11,
                source_id: 7,
                source_revision: 3,
                source_analysis_revision: 5,
                tensor_revision: 9,
                ai_revision: 10,
                auxiliary_revision: 12,
                transform: AiTransform {
                    identity: 14,
                    output_width: 2,
                    output_height: 2,
                    source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                },
            },
            bundle: ReadOnlyTensorBundle::from_received(sealed.into_fd(), descriptor).unwrap(),
        };
        let output = FakeExecutor.execute_prepared(prepared).unwrap();
        assert_eq!(
            output.descriptor().slots[0].direction,
            TensorDirection::Output
        );
        assert_eq!(output.descriptor().slots[0].shape, vec![1, 1, 1, 1]);
    }

    #[test]
    fn sealed_model_outputs_round_trip_as_contiguous_nchw() {
        let values: Vec<f32> = (0..12).map(|value| value as f32).collect();
        let sealed = seal_f32_outputs(
            "pm-ai-output-test",
            7,
            3,
            9,
            &[F32TensorOutput {
                model: TensorModel::Scrfd,
                request_id: 11,
                slot: 0,
                shape: &[1, 3, 2, 2],
                values: &values,
            }],
        )
        .unwrap();
        let descriptor = sealed.descriptor().clone();
        let mapping = ReadOnlyTensorBundle::from_received(sealed.into_fd(), descriptor).unwrap();
        let bundle = ModelTensorBundle::from_mapping(mapping);
        let view = bundle
            .nchw_f32(TensorModel::Scrfd, TensorDirection::Output, 11, 0)
            .unwrap();
        assert_eq!(view.shape(), &[1, 3, 2, 2]);
        assert_eq!(view[[0, 2, 1, 1]], 11.0);
    }
}
