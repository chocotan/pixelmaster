//! Native SXB v2 decoupled 384x576 double-chin ONNX inference (`FoldNet` pure-A + `ShadowNet` B+C).
use crate::inference_cancellation::InferenceRun;
use crate::session::{
    accelerated_providers_for_device, active_cuda_device_id,
    apply_shared_session_options_for_device, configured_conv_algo_search, ensure_ort_dylib,
    record_session_cuda_shrink_device, standalone_cpu_forced, CudaExecutionPolicy,
};
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};

pub const SXB_V2_H: usize = 384;
pub const SXB_V2_W: usize = 576;
pub const SXB_V2_PIXELS: usize = SXB_V2_H * SXB_V2_W;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Pass 1 (`eff_remap`): pure crease/fold erasure before `JawlineEnhance`.
    Fold = 0,
    /// Pass 2 (`eff_shadow`): sculpted submental shadow after `JawlineEnhance`.
    Shadow = 1,
}

struct RoleSpec {
    filename: &'static str,
    input: &'static str,
    output: &'static str,
}

const SPECS: [RoleSpec; 2] = [
    RoleSpec {
        filename: "double_chin_fold.onnx",
        input: "input",
        output: "delta",
    },
    RoleSpec {
        filename: "double_chin_shadow.onnx",
        input: "input",
        output: "delta",
    },
];

struct CachedSession {
    stamp: [u8; 32],
    provider: &'static str,
    session: Session,
}

static SESSIONS: [Mutex<Option<CachedSession>>; 2] = [const { Mutex::new(None) }; 2];

pub fn provider_label(role: Role) -> &'static str {
    SESSIONS[role as usize]
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|c| c.provider))
        .unwrap_or("CPU")
}

pub fn model_path(models_dir: &Path, role: Role) -> Option<PathBuf> {
    let spec = &SPECS[role as usize];
    let organized = models_dir.join("retouch").join(spec.filename);
    if organized.is_file() {
        return Some(organized);
    }
    let flat = models_dir.join(spec.filename);
    flat.is_file().then_some(flat)
}

pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    for rel in [
        "retouch/double_chin.template.bin",
        "retouch/jawline_enhance.template.bin",
        "double_chin.template.bin",
        "jawline_enhance.template.bin",
    ] {
        let p = models_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn is_installed(models_dir: &Path) -> bool {
    template_path(models_dir).is_some()
        && model_path(models_dir, Role::Fold).is_some()
        && model_path(models_dir, Role::Shadow).is_some()
}

pub fn unload_idle_sessions() -> usize {
    let mut unloaded = 0;
    for slot in &SESSIONS {
        if let Ok(mut guard) = slot.lock() {
            if guard.take().is_some() {
                unloaded += 1;
            }
        }
    }
    unloaded
}

fn validate_io(session: &Session, spec: &RoleSpec) -> Result<()> {
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 1,
        "{}: requires 1 input and 1 output",
        spec.filename
    );
    let inp = &session.inputs()[0];
    ensure!(
        inp.name() == spec.input
            && matches!(inp.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                && shape[..] == [1, 5, SXB_V2_H as i64, SXB_V2_W as i64]),
        "{}: input must be FP32 {} [1,5,384,576]",
        spec.filename,
        spec.input
    );
    let out = &session.outputs()[0];
    ensure!(
        out.name() == spec.output
            && matches!(out.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                && shape[..] == [1, 3, SXB_V2_H as i64, SXB_V2_W as i64]),
        "{}: output must be FP32 {} [1,3,384,576]",
        spec.filename,
        spec.output
    );
    Ok(())
}

fn load_session(path: &Path, spec: &RoleSpec) -> Result<(Session, &'static str)> {
    use ort::session::builder::GraphOptimizationLevel;
    ensure_ort_dylib()?;
    if !standalone_cpu_forced() {
        let policy = CudaExecutionPolicy {
            conv_algo_search: configured_conv_algo_search(),
            conv_max_workspace: false,
            strict_fp32: true,
        };
        for (kind, cuda_dev, ep) in
            accelerated_providers_for_device(policy, active_cuda_device_id(), None)
        {
            let attempt = Session::builder()
                .map_err(|e| anyhow::anyhow!("sxb_v2 builder: {e:?}"))
                .and_then(|b| apply_shared_session_options_for_device(b, cuda_dev))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow::anyhow!("sxb_v2 opt: {e:?}"))
                })
                .and_then(|b| {
                    b.with_intra_threads(1)
                        .map_err(|e| anyhow::anyhow!("sxb_v2 intra: {e:?}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ep])
                        .map_err(|e| anyhow::anyhow!("sxb_v2 EP {}: {e:?}", kind.label()))
                })
                .and_then(|mut b| {
                    b.commit_from_file(path)
                        .map_err(|e| anyhow::anyhow!("sxb_v2 load {}: {e:?}", path.display()))
                });
            if let Ok(session) = attempt {
                if validate_io(&session, spec).is_ok() {
                    record_session_cuda_shrink_device(&session, cuda_dev);
                    return Ok((session, kind.label()));
                }
            }
        }
    }
    let cpu_ep = ort::ep::CPU::default().build().error_on_failure();
    let mut builder = apply_shared_session_options_for_device(
        Session::builder().map_err(|e| anyhow::anyhow!("sxb_v2 CPU builder: {e:?}"))?,
        None,
    )?
    .with_optimization_level(GraphOptimizationLevel::Level3)
    .map_err(|e| anyhow::anyhow!("sxb_v2 CPU opt: {e:?}"))?
    .with_intra_threads(6)
    .map_err(|e| anyhow::anyhow!("sxb_v2 intra threads: {e:?}"))?
    .with_inter_threads(1)
    .map_err(|e| anyhow::anyhow!("sxb_v2 inter threads: {e:?}"))?
    .with_execution_providers([cpu_ep])
    .map_err(|e| anyhow::anyhow!("sxb_v2 CPU EP: {e:?}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("sxb_v2 CPU load {}: {e:?}", path.display()))?;
    validate_io(&session, spec)?;
    record_session_cuda_shrink_device(&session, None);
    Ok((session, "CPU"))
}

/// Run SXB v2 (`Fold` or `Shadow`) on a 5-channel FP32 NCHW `[1,5,384,576]` aligned tensor.
/// Returns NCHW `[3,384,576]` signed residual delta in `[-1, 1]`.
pub fn infer_in(models_dir: &Path, role: Role, input_nchw: &[f32]) -> Result<Vec<f32>> {
    let spec = &SPECS[role as usize];
    ensure!(
        input_nchw.len() == 5 * SXB_V2_PIXELS && input_nchw.iter().all(|v| v.is_finite()),
        "{}: expects finite [1,5,384,576] FP32 input",
        spec.filename
    );
    let path = model_path(models_dir, role)
        .with_context(|| format!("missing SXB v2 model {}", spec.filename))?;
    let stamp = pm_cache::FileStamp::from_path(&path)?.digest();
    let mut slot = SESSIONS[role as usize]
        .lock()
        .map_err(|_| anyhow::anyhow!("sxb_v2 session lock poisoned"))?;
    if slot.as_ref().is_none_or(|c| c.stamp != stamp) {
        let (session, provider) = load_session(&path, spec)?;
        *slot = Some(CachedSession {
            stamp,
            provider,
            session,
        });
    }
    let cached = slot.as_mut().context("missing sxb_v2 session")?;
    let value = TensorRef::from_array_view(([1, 5, SXB_V2_H, SXB_V2_W], input_nchw))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs![spec.input => value], &run.options)
        .with_context(|| format!("{} inference failed", spec.filename))?;
    let (shape, data) = outputs
        .get(spec.output)
        .with_context(|| format!("{} missing {}", spec.filename, spec.output))?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 3, SXB_V2_H as i64, SXB_V2_W as i64]
            && data.len() == 3 * SXB_V2_PIXELS
            && data.iter().all(|v| v.is_finite()),
        "{}: invalid output tensor",
        spec.filename
    );
    Ok(data.iter().map(|&v| v.clamp(-1.0, 1.0)).collect())
}
