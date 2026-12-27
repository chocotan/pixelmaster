//! Native upright lip-wrinkle 1:1 ONNX inference (`lip_wrinkles.onnx`, dynamic `[1,3,H,512]`, H in {384, 512}).
use crate::inference_cancellation::InferenceRun;
use crate::session::{
    accelerated_providers_for_device, active_cuda_device_id,
    apply_shared_session_options_for_device, configured_conv_algo_search, ensure_ort_dylib,
    record_session_cuda_shrink_device, standalone_cpu_forced, CudaExecutionPolicy,
};
use anyhow::{ensure, Context, Result};
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::{TensorElementType, TensorRef, ValueType},
};
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};

pub const CW_V6_W: usize = 512;
pub const CW_V6_H_SHORT: usize = 384;
pub const CW_V6_H_TALL: usize = 512;

struct CachedSession {
    stamp: [u8; 32],
    provider: &'static str,
    session: Session,
}

static SESSION: Mutex<Option<CachedSession>> = Mutex::new(None);

fn resolve_file(models_dir: &Path, filename: &str) -> Option<PathBuf> {
    let organized = models_dir.join("retouch").join(filename);
    if organized.is_file() {
        return Some(organized);
    }
    let flat = models_dir.join(filename);
    flat.is_file().then_some(flat)
}

pub fn model_path(models_dir: &Path) -> Option<PathBuf> {
    resolve_file(models_dir, "lip_wrinkles.onnx")
}

pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    resolve_file(models_dir, "lip_wrinkles.template.bin")
}

pub fn is_installed(models_dir: &Path) -> bool {
    model_path(models_dir).is_some() && template_path(models_dir).is_some()
}

pub fn provider_label() -> &'static str {
    SESSION
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|c| c.provider))
        .unwrap_or("CPU")
}

pub fn unload_idle_sessions() -> usize {
    if let Ok(mut guard) = SESSION.lock() {
        if guard.take().is_some() {
            return 1;
        }
    }
    0
}

fn dim_matches(actual: i64, expected: i64) -> bool {
    actual == expected || actual < 0
}

fn validate_io(session: &Session) -> Result<()> {
    let t6 = session
        .inputs()
        .iter()
        .find(|p| p.name() == "t6")
        .context("lip_wrinkles.onnx: missing input t6")?;
    let t33 = session
        .outputs()
        .iter()
        .find(|p| p.name() == "t33")
        .context("lip_wrinkles.onnx: missing output t33")?;
    ensure!(
        matches!(t6.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[0], 1)
                && dim_matches(shape[1], 3)
                && (shape[2] < 0 || shape[2] == CW_V6_H_SHORT as i64 || shape[2] == CW_V6_H_TALL as i64)
                && dim_matches(shape[3], CW_V6_W as i64)),
        "lip_wrinkles.onnx: invalid t6 contract"
    );
    ensure!(
        matches!(t33.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[0], 1)
                && dim_matches(shape[1], 4)
                && (shape[2] < 0 || shape[2] == CW_V6_H_SHORT as i64 || shape[2] == CW_V6_H_TALL as i64)
                && dim_matches(shape[3], CW_V6_W as i64)),
        "lip_wrinkles.onnx: invalid t33 contract"
    );
    Ok(())
}

fn load_session(path: &Path) -> Result<(Session, &'static str)> {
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
                .map_err(|e| anyhow::anyhow!("cw_v6 builder: {e:?}"))
                .and_then(|b| apply_shared_session_options_for_device(b, cuda_dev))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow::anyhow!("cw_v6 opt: {e:?}"))
                })
                .and_then(|b| {
                    b.with_intra_threads(1)
                        .map_err(|e| anyhow::anyhow!("cw_v6 intra: {e:?}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ep])
                        .map_err(|e| anyhow::anyhow!("cw_v6 EP {}: {e:?}", kind.label()))
                })
                .and_then(|mut b| {
                    b.commit_from_file(path)
                        .map_err(|e| anyhow::anyhow!("cw_v6 load {}: {e:?}", path.display()))
                });
            if let Ok(session) = attempt {
                if validate_io(&session).is_ok() {
                    record_session_cuda_shrink_device(&session, cuda_dev);
                    return Ok((session, kind.label()));
                }
            }
        }
    }
    let cpu_ep = ort::ep::CPU::default().build().error_on_failure();
    let mut builder = apply_shared_session_options_for_device(
        Session::builder().map_err(|e| anyhow::anyhow!("cw_v6 CPU builder: {e:?}"))?,
        None,
    )?
    .with_optimization_level(GraphOptimizationLevel::Level3)
    .map_err(|e| anyhow::anyhow!("cw_v6 CPU opt: {e:?}"))?
    .with_intra_threads(6)
    .map_err(|e| anyhow::anyhow!("cw_v6 intra threads: {e:?}"))?
    .with_inter_threads(1)
    .map_err(|e| anyhow::anyhow!("cw_v6 inter threads: {e:?}"))?
    .with_execution_providers([cpu_ep])
    .map_err(|e| anyhow::anyhow!("cw_v6 CPU EP: {e:?}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("cw_v6 CPU load {}: {e:?}", path.display()))?;
    validate_io(&session)?;
    record_session_cuda_shrink_device(&session, None);
    Ok((session, "CPU"))
}

/// Run `lip_wrinkles.onnx` on signed `[-1, 1]` NCHW `t6 [1, 3, h, 512]` (`h ∈ {384, 512}`).
/// Returns NCHW `[4 * h * 512]` (`t33` in `[-1, 1]`).
pub fn infer_in(models_dir: &Path, h: usize, t6_nchw: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        h == CW_V6_H_SHORT || h == CW_V6_H_TALL,
        "lip_wrinkles height must be 384 or 512, got {h}"
    );
    ensure!(
        t6_nchw.len() == 3 * h * CW_V6_W,
        "lip_wrinkles expects t6 [1, 3, {h}, 512]"
    );
    let path = model_path(models_dir).context("lip_wrinkles.onnx missing")?;
    let stamp = pm_cache::FileStamp::from_path(&path)?.digest();
    let mut slot = SESSION
        .lock()
        .map_err(|_| anyhow::anyhow!("cw_v6 session lock poisoned"))?;
    if slot.as_ref().is_none_or(|c| c.stamp != stamp) {
        let (session, provider) = load_session(&path)?;
        *slot = Some(CachedSession {
            stamp,
            provider,
            session,
        });
    }
    let cached = slot.as_mut().context("missing cw_v6 session")?;
    let v_in = TensorRef::from_array_view(([1, 3, h, CW_V6_W], t6_nchw))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs!["t6" => v_in], &run.options)
        .context("cw_v6 inference")?;
    let (shape, data) = outputs
        .get("t33")
        .context("cw_v6 missing t33")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 4, h as i64, CW_V6_W as i64] && data.iter().all(|v| v.is_finite()),
        "cw_v6 invalid t33 output"
    );
    Ok(data.to_vec())
}
