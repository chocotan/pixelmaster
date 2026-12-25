use super::*;
use crate::owned_executor::{testing, OwnedModelExecutor};
use anyhow::{Context, Result};
use pm_render_contract::{ReadOnlyTensorBundle, SealedTensorBundle};
use serde_json::json;
use std::{path::Path, time::Instant};

fn phase(dir: &Path, name: &str, model: Option<&RawNindDenoise>, start: Instant) -> Result<()> {
    let value = json!({"phase":name,"elapsed_ms":start.elapsed().as_secs_f64()*1000.0,
        "proc_status":std::fs::read_to_string("/proc/self/status")?,
        "identity":model.map(|m|m.identity()),"execution_stats":model.map(|m|m.execution_stats()),
        "allocator_observations":model.map(|m|m.allocator_observations())});
    std::fs::write(
        dir.join(format!("{name}.json")),
        serde_json::to_vec_pretty(&value)?,
    )?;
    println!("RAW_RUNTIME_PHASE {name}");
    Ok(())
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn runtime_reservation_arithmetic_rejects_overflow_and_zero_host() {
    use pm_gpu_engine::aux::raw_denoise::job::{ModelRuntimeMemory, OwnedJobPlan};
    let plan = OwnedJobPlan {
        raw_gpu_bytes: 1,
        staging_bytes: 1,
        upload_bytes: 1,
        host_bytes: 1,
    };
    assert!(plan
        .required_gpu_bytes(ModelRuntimeMemory {
            gpu_bytes: u64::MAX,
            host_bytes: 1
        })
        .is_err());
    assert!(plan
        .required_host_bytes(ModelRuntimeMemory {
            gpu_bytes: 0,
            host_bytes: u64::MAX
        })
        .is_err());
    assert!(plan
        .required_host_bytes(ModelRuntimeMemory {
            gpu_bytes: 0,
            host_bytes: 0
        })
        .is_err());
}

#[test]
fn fixed_rawnind_shape_rejects_oversized_owned_input() {
    use crate::owned_executor::{OwnedTensorBundle, TensorValues};
    let transaction = testing::transaction(TensorModel::RawNindBayer);
    assert!(OwnedTensorBundle::pack(
        &transaction,
        pm_render_contract::TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 4, 512, 513],
            values: vec![0.25; 4 * 512 * 513],
        }],
    )
    .is_err());
}

#[test]
#[ignore = "actual local RawNIND only; run ml/tools/verify_raw_runtime_contract.py"]
fn actual_rawnind_runtime_contract() -> Result<()> {
    use sha2::{Digest, Sha256};
    let dir =
        std::path::PathBuf::from(std::env::var_os("PM_RAW_RUNTIME_QA").context("QA dir required")?);
    std::fs::create_dir_all(&dir)?;
    let path = std::env::var("PM_RAWNIND_MODEL")?;
    let start = Instant::now();
    phase(&dir, "before_session", None, start)?;
    let mut model = RawNindDenoise::new(&path)?;
    phase(&dir, "after_session", Some(&model), start)?;
    let identity = serde_json::to_value(model.identity())?;
    assert!(!model.identity().weights_sha256().is_empty());
    assert!(model.identity().runtime_library_verified());
    assert!(model.identity().runtime_version().is_some());
    assert!(
        model.identity().graph_assignment_error().is_none(),
        "actual provider evidence: {identity}"
    );
    assert_eq!(model.identity().input_shape(), [1, 4, 512, 512]);
    assert_eq!(model.identity().element_type(), "f32");
    if model.identity().registered_accelerator() == Some("CUDA") {
        let observations = model.allocator_observations();
        let cuda = observations
            .iter()
            .find(|a| a.scope() == "CUDA EP arena")
            .unwrap();
        assert!(
            cuda.memory_info().unwrap().starts_with("Cuda/"),
            "must read actual allocator metadata"
        );
    }
    assert!(model.runtime_estimate().is_none());
    for _ in 0..2 {
        assert!(matches!(
            model.owned_runtime_memory(),
            Err(RawNindRuntimeBudgetError::UnboundedSessionAllocations)
        ));
    }
    assert_eq!(
        model.execution_stats().attempts(),
        0,
        "hard-budget rejection precedes inference"
    );
    let expected_identity_sha = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(model.identity())?)
    );
    let estimate = model.calibrate_runtime_estimate()?;
    assert_eq!(
        estimate.load_session_id(),
        identity["load_session_id"].as_u64().unwrap()
    );
    assert_eq!(estimate.identity_sha256(), expected_identity_sha);
    assert_eq!(estimate.machine_boot_sha256().len(), 64);
    assert!(estimate.memory().host_bytes > 0);
    if identity["registered_accelerator"] == "CUDA" {
        assert!(estimate.memory().gpu_bytes > 0 && estimate.gpu_uuid().is_some());
    } else if estimate.gpu_uuid().is_some() {
        assert!(
            !identity["accelerator_failures"]
                .as_array()
                .unwrap()
                .is_empty()
                && estimate.memory().gpu_bytes > 0,
            "CPU fallback must account for actual failed-initialization GPU residency"
        );
    } else {
        assert_eq!(estimate.memory().gpu_bytes, 0);
    }
    let estimate_json = serde_json::to_value(estimate)?;
    assert_eq!(estimate_json["prior_execution_attempts"], 0);
    let expected_output_sha = estimate.runs()[0].output_sha256().to_owned();
    for run in estimate.runs() {
        assert_eq!(run.output_sha256(), expected_output_sha);
    }
    std::fs::write(
        dir.join("runtime-estimate.json"),
        serde_json::to_vec_pretty(&estimate_json)?,
    )?;
    assert_eq!(model.execution_stats().completed(), 3);
    let calibrated_stats = model.execution_stats();
    model.calibrate_runtime_estimate()?;
    assert_eq!(
        model.execution_stats(),
        calibrated_stats,
        "shared-session cached estimate must not run NN twice"
    );
    phase(&dir, "after_calibration", Some(&model), start)?;
    let input = testing::prepared(TensorModel::RawNindBayer)?;
    let input_bytes = bytes(input.bundle.values());
    assert_eq!(
        format!("{:x}", Sha256::digest(&input_bytes)),
        estimate_json["input_sha256"].as_str().unwrap()
    );
    std::fs::write(dir.join("input.f32"), input_bytes)?;
    let output = model.execute_owned(input.clone())?;
    assert_eq!(output.nchw(0)?.0, [1, 3, 1024, 1024]);
    assert!(output.values().iter().all(|v| v.is_finite()));
    let mean =
        output.values().iter().map(|v| f64::from(*v)).sum::<f64>() / output.values().len() as f64;
    assert!(
        mean > 100_000.0 && mean < 400_000.0,
        "original millionfold gain changed: {mean}"
    );
    let reference = bytes(output.values());
    assert_eq!(
        format!("{:x}", Sha256::digest(&reference)),
        expected_output_sha,
        "cold/steady/post-calibration owned repeatability"
    );
    std::fs::write(dir.join("output-owned.f32"), &reference)?;
    phase(&dir, "post_calibration_owned", Some(&model), start)?;
    let before_replay = model.execution_stats();
    for _ in 0..3 {
        assert_eq!(bytes(output.values()), reference);
    }
    assert_eq!(before_replay, model.execution_stats());
    phase(&dir, "retained_output_replay_no_nn", Some(&model), start)?;
    let descriptor = input.bundle.descriptor().clone();
    let sealed = SealedTensorBundle::create(
        "raw-runtime-parity",
        descriptor.clone(),
        &bytes(input.bundle.values()),
    )?;
    let prepared = pm_engine::PreparedAiInput {
        transaction: input.transaction.clone(),
        bundle: ReadOnlyTensorBundle::from_received(sealed.into_fd(), descriptor)?,
    };
    let output = model.execute_prepared(prepared)?;
    let descriptor = output.descriptor().clone();
    let mapped = ReadOnlyTensorBundle::from_received(output.into_fd(), descriptor)?;
    let bundle = crate::tensor_boundary::ModelTensorBundle::from_mapping(mapped);
    let values = bundle.nchw_f32(
        TensorModel::RawNindBayer,
        pm_render_contract::TensorDirection::Output,
        input.transaction.request_id,
        0,
    )?;
    let prepared_bytes = bytes(&values.iter().copied().collect::<Vec<_>>());
    assert_eq!(
        prepared_bytes, reference,
        "same-session Prepared/Owned bit-exact, original gain preserved"
    );
    std::fs::write(dir.join("output-prepared.f32"), prepared_bytes)?;
    assert_eq!(model.execution_stats().completed(), 5);
    assert_eq!(model.execution_stats().attempts(), 5);
    assert_eq!(serde_json::to_value(model.identity())?, identity);
    phase(&dir, "prepared_same_session_parity", Some(&model), start)?;
    let invalid = testing::prepared(TensorModel::Pose)?;
    assert!(model.execute_owned(invalid).is_err());
    assert_eq!(
        model.execution_stats().attempts(),
        5,
        "wrong model must not reach ORT"
    );
    let second = RawNindDenoise::new(&path)?;
    assert_ne!(
        model.identity().load_session_id(),
        second.identity().load_session_id()
    );
    assert_eq!(
        model.identity().weights_sha256(),
        second.identity().weights_sha256()
    );
    assert!(
        second.runtime_estimate().is_none(),
        "estimate must not be imported across sessions"
    );
    std::fs::write(
        dir.join("second-session-identity.json"),
        serde_json::to_vec_pretty(second.identity())?,
    )?;
    drop(second);
    phase(&dir, "after_second_session_drop", Some(&model), start)?;
    std::fs::write(
        dir.join("result.json"),
        serde_json::to_vec_pretty(&json!({
        "identity":identity,"runs":estimate_json["runs"],"runtime_estimate":estimate_json,
        "same_session_prepared_owned_bit_exact":true,"retained_output_replay_nn_calls":0,
        "calibration_nn_calls":3,"execution_stats":model.execution_stats(),
        "budget_supported":false,"empirical_estimate_supported":true,"budget_error":model.owned_runtime_memory().unwrap_err().to_string(),
        "scope":"same-session fixed-input empirical process-memory estimate, not an enforced hard bound; tensor replay, not SDK amount replay or image acceptance"}))?,
    )?;
    Ok(())
}
