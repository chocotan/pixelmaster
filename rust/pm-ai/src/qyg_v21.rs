//! Native QYG V2.1 direct signed-RGB residual inference (`rgb_skin [1,4,640,512] -> signed_residual [1,3,640,512]`).
use crate::inference_cancellation::InferenceRun;
use crate::session::{
    accelerated_providers_for_device, active_cuda_device_id,
    apply_shared_session_options_for_device, configured_conv_algo_search, ensure_ort_dylib,
    pm_ai_cpu_enabled, record_session_cuda_shrink_device, CudaExecutionPolicy,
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

pub const QYG_V21_HEIGHT: usize = 640;
pub const QYG_V21_WIDTH: usize = 512;
pub const QYG_V21_PIXELS: usize = QYG_V21_HEIGHT * QYG_V21_WIDTH;

struct CachedSession {
    stamp: [u8; 32],
    provider: &'static str,
    session: Session,
}

static SESSION: Mutex<Option<CachedSession>> = Mutex::new(None);

pub fn provider_label() -> &'static str {
    SESSION
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|c| c.provider))
        .unwrap_or("Cpu")
}

/// Resolve the installed `face_deoil.onnx` model path under `models_dir`.
pub fn model_path(models_dir: &Path) -> Option<PathBuf> {
    let organized = models_dir.join("retouch/face_deoil.onnx");
    if organized.is_file() {
        return Some(organized);
    }
    let flat = models_dir.join("face_deoil.onnx");
    if flat.is_file() {
        return Some(flat);
    }
    None
}

/// Resolve the pinned 142-point binary alignment template (`142 * 8 = 1136` bytes).
pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    let organized = models_dir.join("retouch/face_deoil.template.bin");
    if organized.is_file() {
        return Some(organized);
    }
    let flat = models_dir.join("face_deoil.template.bin");
    flat.is_file().then_some(flat)
}

/// True iff both the pinned 142-point QYG template and a QYG ONNX artifact are installed.
pub fn is_installed(models_dir: &Path) -> bool {
    template_path(models_dir).is_some() && model_path(models_dir).is_some()
}

/// Unload the cached QYG V2.1 ORT session to reclaim CUDA/host memory when idle.
pub fn unload_idle_session() -> bool {
    if let Ok(mut guard) = SESSION.lock() {
        return guard.take().is_some();
    }
    false
}

fn validate_io(session: &Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 1,
        "qyg_v21 requires 1 input (rgb_skin) and 1 output (signed_residual)"
    );
    let inp = &session.inputs()[0];
    ensure!(
        inp.name() == "rgb_skin"
            && matches!(inp.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                && shape[..] == [1, 4, QYG_V21_HEIGHT as i64, QYG_V21_WIDTH as i64]),
        "qyg_v21 input must be FP32 rgb_skin [1,4,640,512]"
    );
    let out = &session.outputs()[0];
    ensure!(
        out.name() == "signed_residual"
            && matches!(out.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                && shape[..] == [1, 3, QYG_V21_HEIGHT as i64, QYG_V21_WIDTH as i64]),
        "qyg_v21 output must be FP32 signed_residual [1,3,640,512]"
    );
    Ok(())
}

fn load_session(path: &Path) -> Result<(Session, &'static str)> {
    use ort::session::builder::GraphOptimizationLevel;
    ensure_ort_dylib()?;
    if !pm_ai_cpu_enabled() {
        let policy = CudaExecutionPolicy {
            conv_algo_search: configured_conv_algo_search(),
            conv_max_workspace: false,
            strict_fp32: true,
        };
        for (kind, cuda_dev, ep) in
            accelerated_providers_for_device(policy, active_cuda_device_id(), None)
        {
            let attempt = Session::builder()
                .map_err(|e| anyhow::anyhow!("qyg_v21 builder: {e:?}"))
                .and_then(|b| apply_shared_session_options_for_device(b, cuda_dev))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow::anyhow!("qyg_v21 opt: {e:?}"))
                })
                .and_then(|b| {
                    b.with_intra_threads(1)
                        .map_err(|e| anyhow::anyhow!("qyg_v21 intra: {e:?}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ep])
                        .map_err(|e| anyhow::anyhow!("qyg_v21 EP {}: {e:?}", kind.label()))
                })
                .and_then(|mut b| {
                    b.commit_from_file(path)
                        .map_err(|e| anyhow::anyhow!("qyg_v21 load {}: {e:?}", path.display()))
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
        Session::builder().map_err(|e| anyhow::anyhow!("qyg_v21 CPU builder: {e:?}"))?,
        None,
    )?
    .with_optimization_level(GraphOptimizationLevel::Level3)
    .map_err(|e| anyhow::anyhow!("qyg_v21 CPU opt: {e:?}"))?
    .with_intra_threads(6)
    .map_err(|e| anyhow::anyhow!("qyg_v21 intra threads: {e:?}"))?
    .with_inter_threads(1)
    .map_err(|e| anyhow::anyhow!("qyg_v21 inter threads: {e:?}"))?
    .with_execution_providers([cpu_ep])
    .map_err(|e| anyhow::anyhow!("qyg_v21 CPU EP: {e:?}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("qyg_v21 CPU load {}: {e:?}", path.display()))?;
    validate_io(&session)?;
    record_session_cuda_shrink_device(&session, None);
    Ok((session, "CPU"))
}

/// Run QYG V2.1 on NCHW `[1, 4, 640, 512]` (`RGB + skin` in `[0, 1]`).
/// Returns interleaved HWC `[640 * 512 * 3]` signed residual `r` where `out = clip(x - s * a * r, 0, 1)`.
pub fn infer_in(models_dir: &Path, rgb_skin_nchw: &[f32]) -> Result<Vec<f32>> {
    ensure!(
        rgb_skin_nchw.len() == 4 * QYG_V21_PIXELS,
        "qyg_v21 expects 4x640x512 NCHW input"
    );
    let path = model_path(models_dir).context("face_deoil.onnx missing")?;
    let stamp = pm_cache::FileStamp::from_path(&path)?.digest();
    let mut slot = SESSION
        .lock()
        .map_err(|_| anyhow::anyhow!("qyg_v21 session lock poisoned"))?;
    if slot.as_ref().is_none_or(|c| c.stamp != stamp) {
        let (session, provider) = load_session(&path)?;
        *slot = Some(CachedSession {
            stamp,
            provider,
            session,
        });
    }
    let cached = slot.as_mut().context("missing qyg_v21 session")?;
    let value = TensorRef::from_array_view((
        [1, 4, QYG_V21_HEIGHT, QYG_V21_WIDTH],
        rgb_skin_nchw,
    ))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs!["rgb_skin" => value], &run.options)
        .context("qyg_v21 inference failed")?;
    let (shape, data) = outputs
        .get("signed_residual")
        .context("qyg_v21 missing signed_residual output")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 3, QYG_V21_HEIGHT as i64, QYG_V21_WIDTH as i64]
            && data.len() == 3 * QYG_V21_PIXELS
            && data.iter().all(|v| v.is_finite()),
        "qyg_v21 returned invalid signed_residual tensor"
    );
    let mut hwc = vec![0.0_f32; 3 * QYG_V21_PIXELS];
    for i in 0..QYG_V21_PIXELS {
        hwc[i * 3] = data[i];
        hwc[i * 3 + 1] = data[QYG_V21_PIXELS + i];
        hwc[i * 3 + 2] = data[2 * QYG_V21_PIXELS + i];
    }
    Ok(hwc)
}
