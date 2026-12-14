use super::*;
use crate::tensor_boundary::{ModelTensorBundle, PreparedModelExecutor};
use pm_render_contract::{AiTransform, ReadOnlyTensorBundle, SealedTensorBundle};
use std::path::PathBuf;

pub fn qa() -> PathBuf {
    PathBuf::from(
        std::env::var_os("PM_OWNED_EXECUTOR_QA").expect("run ml/tools/verify_owned_executor.sh"),
    )
}
pub fn session(name: &str) -> Result<Session> {
    crate::session::ensure_ort_dylib()?;
    let path = qa().join("fixtures").join(format!("{name}.onnx"));
    // Toy fixtures are test-only, never registered or accepted by production pm_session.
    Ok(Session::builder()?
        .with_no_environment_execution_providers()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .with_intra_threads(1)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .commit_from_file(path)?)
}
pub fn transaction(model: TensorModel) -> AiTransaction {
    let (w, h) = model.input_extent();
    AiTransaction {
        model,
        request_id: 11,
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
        tensor_revision: 9,
        ai_revision: 10,
        auxiliary_revision: 12,
        transform: AiTransform {
            identity: 14,
            output_width: w,
            output_height: h,
            source_from_output: [1.0, 0.0, -0.5, 0.0, 1.0, -0.5],
        },
    }
}
pub fn prepared(model: TensorModel) -> Result<OwnedPreparedAiInput> {
    let t = transaction(model);
    let (w, h) = model.input_extent();
    let c = if model == TensorModel::RawNindBayer {
        4
    } else {
        3
    };
    let values = (0..c * w * h)
        .map(|i| 0.25 + (i % 17) as f32 / 1024.0)
        .collect();
    let mut tensors = vec![TensorValues {
        slot: 0,
        shape: vec![1, c, h, w],
        values,
    }];
    if model == TensorModel::Lama {
        tensors.push(TensorValues {
            slot: 1,
            shape: vec![1, 1, h, w],
            values: (0..w * h)
                .map(|i| if i % 7 == 0 { 1.0 } else { 0.0 })
                .collect(),
        });
    }
    let bundle = OwnedTensorBundle::pack(&t, TensorDirection::Input, tensors)?;
    Ok(OwnedPreparedAiInput {
        transaction: t,
        bundle,
    })
}
pub fn compare<T>(model: TensorModel, mut make: impl FnMut(Session) -> T) -> Result<()>
where
    T: PreparedModelExecutor + OwnedModelExecutor,
{
    let mut owned = make(session(&format!("{model:?}"))?);
    let mut legacy = make(session(&format!("{model:?}"))?);
    compare_executors(&format!("toy-{model:?}"), model, &mut owned, &mut legacy)
}
pub fn compare_executors(
    label: &str,
    model: TensorModel,
    owned: &mut dyn OwnedModelExecutor,
    legacy: &mut dyn PreparedModelExecutor,
) -> Result<()> {
    ensure!(
        owned.model() == model && legacy.model() == model,
        "executor model mismatch"
    );
    let input = prepared(model)?;
    input.validate()?;
    let t = input.transaction.clone();
    // The owned run happens directly, without constructing any sealed input or output.
    let output = owned.execute_owned(input.clone())?;
    t.validate_bundle(output.descriptor(), TensorDirection::Output)?;
    use pm_gpu_engine::aux::ai_region::{HostTensorBridge, SourceEpoch};
    let epoch = SourceEpoch {
        source_id: t.source_id,
        source_revision: t.source_revision,
        source_analysis_revision: t.source_analysis_revision,
    };
    let b = HostTensorBridge::new(epoch)?;
    let ticket = b.begin(t.clone())?;
    b.replace_source(SourceEpoch {
        source_id: 8,
        ..epoch
    })?;
    ensure!(
        b.execute(&ticket, owned, input.clone()).is_err(),
        "source-swap result was not discarded"
    );
    let b = HostTensorBridge::new(epoch)?;
    let ticket = b.begin(t.clone())?;
    b.cancel(&ticket, pm_render_contract::AiDiscardReason::Cancelled)?;
    ensure!(
        b.execute(&ticket, owned, input.clone()).is_err(),
        "cancelled inference was not rejected"
    );
    let sealed = SealedTensorBundle::create(
        "owned-executor-legacy-reference",
        input.bundle.descriptor().clone(),
        bytemuck_free_bytes(input.bundle.values()).as_slice(),
    )?;
    let mapping =
        ReadOnlyTensorBundle::from_received(sealed.into_fd(), input.bundle.descriptor().clone())?;
    let reference = legacy.execute_prepared(pm_engine::PreparedAiInput {
        transaction: t.clone(),
        bundle: mapping,
    })?;
    let descriptor = reference.descriptor().clone();
    let reference = ReadOnlyTensorBundle::from_received(reference.into_fd(), descriptor.clone())?;
    ensure!(
        output.descriptor() == &descriptor,
        "owned/legacy output metadata differs"
    );
    let reference = ModelTensorBundle::from_mapping(reference);
    let mut nonfinite = 0usize;
    for slot in &descriptor.slots {
        let (_, values) = output.slot(slot.slot)?;
        let old = reference.f32(model, TensorDirection::Output, t.request_id, slot.slot)?;
        ensure!(values.len() == old.len(), "output length differs");
        for (&a, &b) in values.iter().zip(old.iter()) {
            ensure!(
                a.to_bits() == b.to_bits(),
                "{label}: owned/legacy bits differ"
            );
            nonfinite += usize::from(!a.is_finite());
        }
    }
    let raw_mean = if model == TensorModel::RawNindBayer {
        ensure!(
            output.nchw(0)?.0 == [1, 3, 1024, 1024],
            "RawNIND output layout changed"
        );
        ensure!(
            output.values().iter().all(|v| v.is_finite()),
            "RawNIND returned invalid camera RGB"
        );
        let mean = output.values().iter().map(|v| f64::from(*v)).sum::<f64>()
            / output.values().len() as f64;
        ensure!(
            mean > 100_000.0 && mean < 400_000.0,
            "RawNIND millionfold gain was cleaned/clipped: {mean}"
        );
        Some(mean)
    } else {
        None
    };
    std::fs::write(
        qa().join(format!("{label}.owned.bin")),
        bytemuck_free_bytes(output.values()),
    )?;
    let old_bytes = output
        .descriptor()
        .slots
        .iter()
        .map(|s| {
            let old = reference.f32(model, TensorDirection::Output, t.request_id, s.slot)?;
            Ok((s.offset, old.iter().copied().collect::<Vec<_>>()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut payload = vec![0; usize::try_from(descriptor.byte_len)?];
    for (offset, values) in old_bytes {
        let bytes = bytemuck_free_bytes(&values);
        let start = usize::try_from(offset)?;
        payload[start..start + bytes.len()].copy_from_slice(&bytes);
    }
    std::fs::write(qa().join(format!("{label}.legacy.bin")), payload)?;
    let record = serde_json::json!({"label":label,"model":format!("{model:?}"),"bit_exact":true,"nonfinite_preserved":nonfinite,"raw_mean":raw_mean,
        "descriptor":descriptor,"transaction":t,"scope":if label.starts_with("toy-") {"toy ORT transport; not model accuracy"} else {"local manifest-verified weights; fixed input transport parity; not image accuracy"}});
    std::fs::write(
        qa().join(format!("{label}.json")),
        serde_json::to_vec_pretty(&record)?,
    )?;
    Ok(())
}
fn bytemuck_free_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
