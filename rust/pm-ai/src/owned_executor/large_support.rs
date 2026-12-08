//! Test-only real-weight evidence; no model/session loader is added to production.
use super::{testing::qa, *};
use crate::tensor_boundary::{ModelTensorBundle, PreparedModelExecutor};
use pm_render_contract::{ReadOnlyTensorBundle, SealedTensorBundle, TensorBundleDescriptor};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};

pub fn path(filename: &str) -> Result<String> {
    ensure!(
        std::env::var("PM_AI_CPU").as_deref() == Ok("1"),
        "CPU opt-in required"
    );
    let root = std::env::var_os("PM_OWNED_EXECUTOR_MODELS").context("models root required")?;
    let path = crate::model_paths::resolve_model_file(&PathBuf::from(root), filename);
    crate::model_manifest::verify_model_path(filename, &path)?;
    Ok(path.to_str().context("non-UTF8 model path")?.to_owned())
}
pub fn write_json(label: &str, record: &Value) -> Result<()> {
    std::fs::write(
        qa().join(format!("{label}.json")),
        serde_json::to_vec_pretty(record)?,
    )?;
    Ok(())
}
pub fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub fn hash(values: &[f32]) -> String {
    format!("{:x}", Sha256::digest(bytes(values)))
}
pub fn memory() -> Result<Value> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let field = |name: &str| -> Result<u64> {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .and_then(|line| line.split_whitespace().next())
            .context("missing Linux memory counter")?
            .parse()
            .context("invalid memory counter")
    };
    Ok(json!({"rss_kib": field("VmRSS:")?, "process_peak_rss_kib": field("VmHWM:")?}))
}
pub fn input(model: TensorModel, mask: bool, reverse: bool) -> Result<OwnedPreparedAiInput> {
    let mut t = super::testing::transaction(model);
    // A non-square destination is transaction metadata, never a request to resize ONNX tensors.
    t.transform.output_width = 683;
    t.transform.output_height = 421;
    t.transform.source_from_output = [0.75, 0.125, -3.5, -0.0625, 1.25, 7.0];
    let (w, h) = model.input_extent();
    let mut tensors = vec![TensorValues {
        slot: 0,
        shape: vec![1, 3, h, w],
        values: image_values(w, h),
    }];
    if model == TensorModel::Lama {
        tensors.push(TensorValues {
            slot: 1,
            shape: vec![1, 1, 512, 512],
            values: (0..512 * 512)
                .map(|i| {
                    if mask && (91..239).contains(&(i % 512)) && (123..311).contains(&(i / 512)) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        });
        if reverse {
            tensors.reverse();
        }
    }
    let bundle = OwnedTensorBundle::pack(&t, TensorDirection::Input, tensors)?;
    Ok(OwnedPreparedAiInput {
        transaction: t,
        bundle,
    })
}
pub fn image_values(width: u32, height: u32) -> Vec<f32> {
    (0..3 * width * height)
        .map(|i| {
            let channel = i / (width * height);
            let x = i % width;
            let y = i / width % height;
            ((x * 17 + y * 29 + channel * 71 + x * y % 97) % 1021) as f32 / 1024.0
        })
        .collect()
}
pub fn sealed(descriptor: &TensorBundleDescriptor, values: &[f32]) -> Result<ReadOnlyTensorBundle> {
    let sealed = SealedTensorBundle::create(
        "owned-large-real-reference",
        descriptor.clone(),
        &bytes(values),
    )?;
    Ok(ReadOnlyTensorBundle::from_received(
        sealed.into_fd(),
        descriptor.clone(),
    )?)
}
pub fn legacy_output(
    executor: &mut dyn PreparedModelExecutor,
    transaction: &AiTransaction,
    descriptor: &TensorBundleDescriptor,
    values: &[f32],
) -> Result<OwnedTensorBundle> {
    let output = executor.execute_prepared(pm_engine::PreparedAiInput {
        transaction: transaction.clone(),
        bundle: sealed(descriptor, values)?,
    })?;
    let descriptor = output.descriptor().clone();
    transaction.validate_bundle(&descriptor, TensorDirection::Output)?;
    let reference = ModelTensorBundle::from_mapping(ReadOnlyTensorBundle::from_received(
        output.into_fd(),
        descriptor.clone(),
    )?);
    let tensors = descriptor
        .slots
        .iter()
        .map(|s| {
            Ok(TensorValues {
                slot: s.slot,
                shape: s.shape.clone(),
                values: reference
                    .f32(
                        transaction.model,
                        TensorDirection::Output,
                        transaction.request_id,
                        s.slot,
                    )?
                    .iter()
                    .copied()
                    .collect(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let output = OwnedTensorBundle::pack(transaction, TensorDirection::Output, tensors)?;
    ensure!(
        output.descriptor() == &descriptor,
        "legacy descriptor changed during inspection"
    );
    Ok(output)
}
pub fn oracle(
    path: &str,
    t: &AiTransaction,
    descriptor: &TensorBundleDescriptor,
    values: &[f32],
) -> Result<(OwnedTensorBundle, Value)> {
    let start = Instant::now();
    let mut session = crate::session::pm_session(path)?;
    ensure!(
        ort::environment::Environment::current()?
            .execution_providers()
            .is_empty(),
        "unexpected environment EP"
    );
    let inputs: Vec<_> = session
        .inputs()
        .iter()
        .map(|v| json!({"name": v.name(), "type": format!("{:?}", v.dtype())}))
        .collect();
    let names: Vec<_> = session
        .outputs()
        .iter()
        .map(|v| v.name().to_owned())
        .collect();
    let value = |slot| -> Result<ort::value::Tensor<f32>> {
        let s = descriptor
            .slots
            .iter()
            .find(|s| s.slot == slot)
            .context("missing slot")?;
        let begin = usize::try_from(s.offset / 4)?;
        let end = begin + usize::try_from(s.length / 4)?;
        let shape: Vec<_> = s.shape.iter().map(|d| *d as usize).collect();
        Ok(ort::value::Value::from_array((
            shape,
            values[begin..end].to_vec(),
        ))?)
    };
    let loaded_ms = start.elapsed().as_secs_f64() * 1000.0;
    let run = Instant::now();
    let output = if t.model == TensorModel::Lama {
        // Opposite named argument order from both adapters proves the real two-slot binding.
        session.run(ort::inputs!["mask" => value(1)?, "image" => value(0)?])?
    } else {
        session.run(ort::inputs![value(0)?])?
    };
    let run_ms = run.elapsed().as_secs_f64() * 1000.0;
    ensure!(output.len() == names.len(), "oracle omitted an output");
    let tensors = output
        .iter()
        .enumerate()
        .map(|(i, (name, v))| {
            ensure!(
                name == names[i],
                "runtime names/order differ from graph declarations"
            );
            let (shape, values) = v.try_extract_tensor::<f32>()?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite real output"
            );
            Ok(TensorValues {
                slot: u16::try_from(i)?,
                shape: shape
                    .iter()
                    .map(|d| u32::try_from(*d))
                    .collect::<std::result::Result<Vec<_>, _>>()?,
                values: values.to_vec(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let output = OwnedTensorBundle::pack(t, TensorDirection::Output, tensors)?;
    let metadata = json!({"inputs": inputs, "output_names_in_slot_order": names,
        "session_load_ms": loaded_ms, "inference_ms": run_ms, "memory": memory()?,
        "provider": "CPUExecutionProvider", "environment_explicit_providers": [],
        "binding": if t.model == TensorModel::Lama {"mask then image by name"} else {"positional image"}});
    Ok((output, metadata))
}
pub fn equal(a: &OwnedTensorBundle, b: &OwnedTensorBundle) -> Result<()> {
    ensure!(
        a.descriptor() == b.descriptor(),
        "all output metadata must match"
    );
    for slot in &a.descriptor().slots {
        let x = a.slot(slot.slot)?.1;
        let y = b.slot(slot.slot)?.1;
        ensure!(x.len() == y.len(), "output length mismatch");
        ensure!(
            x.iter()
                .zip(y)
                .all(|(x, y)| x.is_finite() && y.is_finite() && x.to_bits() == y.to_bits()),
            "real outputs are not finite/bit-exact"
        );
    }
    Ok(())
}
pub fn compare<T>(
    label: &str,
    filename: &str,
    input: OwnedPreparedAiInput,
    make: impl Fn(&str) -> Result<T>,
) -> Result<OwnedTensorBundle>
where
    T: OwnedModelExecutor + PreparedModelExecutor,
{
    let path = path(filename)?;
    input.validate()?;
    let t = input.transaction.clone();
    let (expected, oracle) = oracle(&path, &t, input.bundle.descriptor(), input.bundle.values())?;
    let start = Instant::now();
    let mut owned = make(&path)?;
    let owned_load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let run = Instant::now();
    let output = owned.execute_owned(input.clone())?;
    let owned_ms = run.elapsed().as_secs_f64() * 1000.0;
    equal(&expected, &output)?;
    drop(owned);
    let start = Instant::now();
    let mut legacy = make(&path)?;
    let legacy_load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let run = Instant::now();
    let reference = legacy_output(
        &mut legacy,
        &t,
        input.bundle.descriptor(),
        input.bundle.values(),
    )?;
    let legacy_ms = run.elapsed().as_secs_f64() * 1000.0;
    equal(&output, &reference)?;
    std::fs::write(
        qa().join(format!("{label}.input.bin")),
        bytes(input.bundle.values()),
    )?;
    for (suffix, bundle) in [
        ("owned", &output),
        ("legacy", &reference),
        ("oracle", &expected),
    ] {
        std::fs::write(
            qa().join(format!("{label}.{suffix}.bin")),
            bytes(bundle.values()),
        )?;
    }
    write_json(
        label,
        &json!({"label": label, "filename": filename, "model": format!("{:?}", t.model),
        "bit_exact": true, "finite": true, "all_outputs_checked": true, "oracle": oracle,
        "input_descriptor": input.bundle.descriptor(), "transaction": t, "output_descriptor": output.descriptor(),
        "input_sha256": hash(input.bundle.values()), "output_sha256": hash(output.values()),
        "owned_session_load_ms": owned_load_ms, "owned_inference_and_pack_ms": owned_ms,
        "legacy_session_load_ms": legacy_load_ms, "legacy_inference_seal_and_inspect_ms": legacy_ms,
        "memory": memory()?, "scope": "manifest original weights; tensor/session parity only; no GPU preprocessing or image quality acceptance"}),
    )?;
    Ok(output)
}
