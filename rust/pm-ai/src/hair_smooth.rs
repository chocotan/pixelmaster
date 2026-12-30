//! Raw Hair Smooth v4.1 heads. The caller owns RGBG normalization and byte replay.
use crate::{
    inference_cancellation::InferenceRun, model_manifest, model_paths::ModelCatalogSnapshot,
};
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};
use std::{path::Path, sync::Mutex};

struct CachedSession {
    stamp: [u8; 32],
    provider: &'static str,
    session: Session,
    byte_zero: f32,
}

static SESSIONS: [Mutex<Option<CachedSession>>; 2] = [const { Mutex::new(None) }; 2];

pub fn provider_label() -> &'static str {
    for slot in &SESSIONS {
        if let Ok(guard) = slot.lock() {
            if let Some(cached) = guard.as_ref() {
                return cached.provider;
            }
        }
    }
    "CPU"
}

/// Run M0 (448², RGB+alpha) or M1 (384², detail+aux) in flat NCHW FP32.
pub fn infer_in(models_dir: &Path, stage: usize, input: &[f32]) -> Result<Vec<f32>> {
    Ok(infer_with_byte_zero_in(models_dir, stage, input)?.0)
}

/// Return the byte center from the same session as the raw heads, even across model reloads.
pub fn infer_with_byte_zero_in(
    models_dir: &Path,
    stage: usize,
    input: &[f32],
) -> Result<(Vec<f32>, f32)> {
    let (id, side, channels) = match stage {
        0 => ("hair_smooth_coarse", 448, 4),
        1 => ("hair_smooth_detail", 384, 2),
        _ => anyhow::bail!("invalid Hair Smooth stage {stage}"),
    };
    ensure!(
        input.len() == 4 * side * side && input.iter().all(|x| x.abs() <= 1.0),
        "{id}: expected normalized [1,4,{side},{side}] RGBG in [-1,1]"
    );
    let catalog = ModelCatalogSnapshot::capture_runtime()?;
    let path = &catalog.hair_smooth_paths(models_dir)?[stage];
    let stamp = pm_cache::FileStamp::from_path(path)?.digest();
    let mut slot = SESSIONS[stage]
        .lock()
        .map_err(|_| anyhow::anyhow!("{id}: session lock poisoned"))?;
    if slot.as_ref().is_none_or(|c| c.stamp != stamp) {
        let (session, provider) = load(path, id, channels)?;
        let metadata = session.metadata()?.custom("hair_smooth_detail_zero");
        let byte_zero = match metadata.as_deref() {
            None | Some("") => 127.5, // Untagged models (ort 2.0.0-rc.13 returns Some("") when key is absent).
            Some("128") if stage == 1 => 128.,
            Some(other) => anyhow::bail!("{id}: unsupported detail zero {other}"),
        };
        *slot = Some(CachedSession {
            stamp,
            provider,
            session,
            byte_zero,
        });
    }
    let cached = slot.as_mut().context("missing Hair Smooth session")?;
    let value = TensorRef::from_array_view(([1, 4, side, side], input))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs!["t30" => value], &run.options)
        .with_context(|| format!("{id}: inference"))?;
    let (shape, data) = outputs
        .get("t12")
        .context("missing Hair Smooth t12")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, channels, side as i64, side as i64]
            && data.iter().all(|x| f64::from(x.abs()) <= 1.00001),
        "{id}: invalid t12 shape or tanh values"
    );
    Ok((data.to_vec(), cached.byte_zero))
}

fn load(path: &Path, id: &str, channels: i64) -> Result<(Session, &'static str)> {
    let model = model_manifest::find_by_filename(&format!("{id}.onnx"))?;
    let meta = path
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?;
    ensure!(
        meta.is_file() && meta.len() > 0,
        "{id}: invalid or empty model file"
    );
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (session, selection) = crate::session::pm_session_with_selection(
        &model.filename,
        Some(&bytes),
        crate::session::pm_ai_cpu_enabled(),
    )?;
    let provider = selection
        .registered_accelerator
        .map_or("CPU", |kind| kind.label());
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 1,
        "{id}: expected one input and one output"
    );
    for (port, name, c) in [
        (&session.inputs()[0], "t30", 4),
        (&session.outputs()[0], "t12", channels),
    ] {
        ensure!(
            port.name() == name
                && matches!(port.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32 && shape[..] == [1, c, -1, -1]),
            "{id}: invalid {name} tensor contract"
        );
    }
    Ok((session, provider))
}
