//! Native QYG V2.1 direct signed-RGB residual inference (`rgb_skin [1,4,640,512] -> signed_residual [1,3,640,512]`).
use crate::session::standalone::{StandaloneTarget, TargetKey};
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
    target: TargetKey,
    session: Session,
}

static SESSION: Mutex<Option<CachedSession>> = Mutex::new(None);

pub fn provider_label() -> &'static str {
    SESSION
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|c| c.target.label()))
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

/// Run QYG V2.1 on NCHW `[1, 4, 640, 512]` (`RGB + skin` in `[0, 1]`).
/// Returns interleaved HWC `[640 * 512 * 3]` signed residual `r` where `out = clip(x - s * a * r, 0, 1)`.
pub fn infer_in(models_dir: &Path, rgb_skin_nchw: &[f32]) -> Result<Vec<f32>> {
    StandaloneTarget::automatic(|target| infer_on(models_dir, rgb_skin_nchw, target))
}

pub fn infer_on(
    models_dir: &Path,
    rgb_skin_nchw: &[f32],
    target: &mut StandaloneTarget,
) -> Result<Vec<f32>> {
    ensure!(
        rgb_skin_nchw.len() == 4 * QYG_V21_PIXELS,
        "qyg_v21 expects 4x640x512 NCHW input"
    );
    let path = model_path(models_dir).context("face_deoil.onnx missing")?;
    let mut slot = SESSION
        .lock()
        .map_err(|_| anyhow::anyhow!("qyg_v21 session lock poisoned"))?;
    let stamp = pm_cache::FileStamp::from_path(&path)?.digest();
    if slot
        .as_ref()
        .is_none_or(|c| c.stamp != stamp || c.target != target.key)
    {
        *slot = None;
        let session = target.load(&path)?;
        validate_io(&session)?;
        ensure!(
            pm_cache::FileStamp::from_path(&path)?.digest() == stamp,
            "model changed during load"
        );
        *slot = Some(CachedSession {
            stamp,
            target: target.key.clone(),
            session,
        });
    }
    let cached = slot.as_mut().context("missing qyg_v21 session")?;
    let value = TensorRef::from_array_view((
        [1, 4, QYG_V21_HEIGHT, QYG_V21_WIDTH],
        rgb_skin_nchw,
    ))?;
    let run = target.begin_run()?;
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
