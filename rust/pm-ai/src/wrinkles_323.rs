//! Native unified facial-wrinkle 1:1 ONNX inference (`face_wrinkles.onnx`).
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

pub const WRINKLES_323_SIDE: usize = 1024;
pub const WRINKLES_323_PIXELS: usize = WRINKLES_323_SIDE * WRINKLES_323_SIDE;
pub const WRINKLES_323_CANON: usize = 1536;
pub const WRINKLES_323_PLANES: usize = 9;

pub struct Wrinkles323Outputs {
    /// `[1024 * 1024]` global wrinkle attention gate `t33`.
    pub gate: Vec<f32>,
    /// NCHW `[9 * 1024 * 1024]` regional zone probability planes `t67` (`c0..c8`).
    pub planes: Vec<f32>,
    /// NCHW `[3 * 1024 * 1024]` clean RGB prediction `t427` in `[0, 255]` float scale.
    pub color: Vec<f32>,
}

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
    resolve_file(models_dir, "face_wrinkles.onnx")
}

pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    resolve_file(models_dir, "face_wrinkles.template.bin")
        .or_else(|| resolve_file(models_dir, "eye_dark_circles.template.bin"))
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
    let t126 = session
        .inputs()
        .iter()
        .find(|p| p.name() == "t126")
        .context("face_wrinkles.onnx: missing input t126")?;
    ensure!(
        matches!(t126.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[0], 1)
                && dim_matches(shape[1], 4)
                && dim_matches(shape[2], WRINKLES_323_SIDE as i64)
                && dim_matches(shape[3], WRINKLES_323_SIDE as i64)),
        "face_wrinkles.onnx: invalid t126 contract"
    );
    for (name, c, side) in [
        ("t33", 1i64, WRINKLES_323_SIDE as i64),
        ("t67", WRINKLES_323_PLANES as i64, WRINKLES_323_SIDE as i64),
        ("t427", 3i64, WRINKLES_323_SIDE as i64),
    ] {
        let out = session
            .outputs()
            .iter()
            .find(|p| p.name() == name)
            .with_context(|| format!("face_wrinkles.onnx: missing output {name}"))?;
        ensure!(
            matches!(out.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                    && shape.len() == 4
                    && dim_matches(shape[0], 1)
                    && dim_matches(shape[1], c)
                    && dim_matches(shape[2], side)
                    && dim_matches(shape[3], side)),
            "face_wrinkles.onnx: invalid {name} contract"
        );
    }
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
                .map_err(|e| anyhow::anyhow!("wrinkles_323 builder: {e:?}"))
                .and_then(|b| apply_shared_session_options_for_device(b, cuda_dev))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow::anyhow!("wrinkles_323 opt: {e:?}"))
                })
                .and_then(|b| {
                    b.with_intra_threads(1)
                        .map_err(|e| anyhow::anyhow!("wrinkles_323 intra: {e:?}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ep])
                        .map_err(|e| anyhow::anyhow!("wrinkles_323 EP {}: {e:?}", kind.label()))
                })
                .and_then(|mut b| {
                    b.commit_from_file(path)
                        .map_err(|e| anyhow::anyhow!("wrinkles_323 load {}: {e:?}", path.display()))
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
        Session::builder().map_err(|e| anyhow::anyhow!("wrinkles_323 CPU builder: {e:?}"))?,
        None,
    )?
    .with_optimization_level(GraphOptimizationLevel::Level3)
    .map_err(|e| anyhow::anyhow!("wrinkles_323 CPU opt: {e:?}"))?
    .with_intra_threads(6)
    .map_err(|e| anyhow::anyhow!("wrinkles_323 intra threads: {e:?}"))?
    .with_inter_threads(1)
    .map_err(|e| anyhow::anyhow!("wrinkles_323 inter threads: {e:?}"))?
    .with_execution_providers([cpu_ep])
    .map_err(|e| anyhow::anyhow!("wrinkles_323 CPU EP: {e:?}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("wrinkles_323 CPU load {}: {e:?}", path.display()))?;
    validate_io(&session)?;
    record_session_cuda_shrink_device(&session, None);
    Ok((session, "CPU"))
}

/// Run `face_wrinkles.onnx` on signed `[-1, 1]` NCHW `t126 [1, 4, 1024, 1024]`.
pub fn infer_in(models_dir: &Path, t126_nchw: &[f32]) -> Result<Wrinkles323Outputs> {
    ensure!(
        t126_nchw.len() == 4 * WRINKLES_323_PIXELS,
        "face_wrinkles expects t126 [1, 4, 1024, 1024]"
    );
    let path = model_path(models_dir).context("face_wrinkles.onnx missing")?;
    let stamp = pm_cache::FileStamp::from_path(&path)?.digest();
    let mut slot = SESSION
        .lock()
        .map_err(|_| anyhow::anyhow!("face_wrinkles session lock poisoned"))?;
    if slot.as_ref().is_none_or(|c| c.stamp != stamp) {
        let (session, provider) = load_session(&path)?;
        *slot = Some(CachedSession {
            stamp,
            provider,
            session,
        });
    }
    let cached = slot.as_mut().context("missing face_wrinkles session")?;
    let v_in = TensorRef::from_array_view((
        [1, 4, WRINKLES_323_SIDE, WRINKLES_323_SIDE],
        t126_nchw,
    ))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs!["t126" => v_in], &run.options)
        .context("face_wrinkles inference")?;
    let (g_shape, gate) = outputs
        .get("t33")
        .context("face_wrinkles missing t33")?
        .try_extract_tensor::<f32>()?;
    let (p_shape, planes) = outputs
        .get("t67")
        .context("face_wrinkles missing t67")?
        .try_extract_tensor::<f32>()?;
    let (c_shape, color) = outputs
        .get("t427")
        .context("face_wrinkles missing t427")?
        .try_extract_tensor::<f32>()?;
    let side = WRINKLES_323_SIDE as i64;
    ensure!(
        g_shape[..] == [1, 1, side, side]
            && p_shape[..] == [1, WRINKLES_323_PLANES as i64, side, side]
            && c_shape[..] == [1, 3, side, side],
        "face_wrinkles output shape mismatch"
    );
    ensure!(
        gate.iter().all(|v| v.is_finite())
            && planes.iter().all(|v| v.is_finite())
            && color.iter().all(|v| v.is_finite()),
        "face_wrinkles nonfinite output"
    );
    Ok(Wrinkles323Outputs {
        gate: gate.to_vec(),
        planes: planes.to_vec(),
        color: color.to_vec(),
    })
}
