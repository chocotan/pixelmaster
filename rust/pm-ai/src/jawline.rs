//! Byte-pinned Jawline v4.1 RGB3 roles with named mask and unclamped RGB heads.
use crate::{
    inference_cancellation::InferenceRun, model_manifest, model_paths::ModelCatalogSnapshot,
};
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};
use sha2::{Digest, Sha256};
use std::{path::Path, sync::Mutex};

/// Native-sized outputs; RGB is interleaved HWC in unclamped byte units.
pub struct Heads {
    pub rgb: Vec<f32>,
    pub mask: Vec<f32>,
}

struct Role {
    id: &'static str,
    height: usize,
    width: usize,
    input: &'static str,
    mask: &'static str,
    rgb: &'static str,
    batch: i64,
}

const ROLES: [Role; 3] = [
    Role {
        id: "jawline_front",
        height: 512,
        width: 768,
        input: "t264",
        mask: "t380",
        rgb: "t206",
        batch: 1,
    },
    Role {
        id: "jawline_side",
        height: 256,
        width: 256,
        input: "input",
        mask: "mask",
        rgb: "rgb",
        batch: -1,
    },
    Role {
        id: "jawline_side_hd",
        height: 768,
        width: 512,
        input: "t264",
        mask: "t380",
        rgb: "t206",
        batch: 1,
    },
];

struct CachedSession {
    stamp: [u8; 32],
    provider: &'static str,
    session: Session,
}

static SESSIONS: [Mutex<Option<CachedSession>>; 3] = [const { Mutex::new(None) }; 3];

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

/// Run front_155 (0), side_318 (1), or side_377 (2) on native-sized interleaved RGB8.
pub fn infer_in(models_dir: &Path, role: usize, input: &[u8]) -> Result<Heads> {
    let spec = ROLES.get(role).context("invalid Jawline role")?;
    let id = spec.id;
    let pixels = spec.height * spec.width;
    ensure!(
        input.len() == pixels * 3,
        "{id}: expected RGB8 at {}x{}",
        spec.width,
        spec.height
    );
    let catalog = ModelCatalogSnapshot::capture_runtime()?;
    let path = &catalog.jawline_paths(models_dir)?[role];
    let stamp = pm_cache::FileStamp::from_path(path)?.digest();
    let mut slot = SESSIONS[role]
        .lock()
        .map_err(|_| anyhow::anyhow!("{id}: session lock poisoned"))?;
    if slot.as_ref().is_none_or(|c| c.stamp != stamp) {
        let (session, provider) = load(path, spec)?;
        *slot = Some(CachedSession {
            stamp,
            provider,
            session,
        });
    }
    let cached = slot.as_mut().context("missing Jawline session")?;
    let mut normalized = vec![0.0_f32; input.len()];
    for (i, pixel) in input.chunks_exact(3).enumerate() {
        for c in 0..3 {
            normalized[c * pixels + i] = (f32::from(pixel[c]) - 127.5) * 0.007843137718737125_f32;
        }
    }
    let value =
        TensorRef::from_array_view(([1, 3, spec.height, spec.width], normalized.as_slice()))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs![spec.input => value], &run.options)
        .with_context(|| format!("{id}: inference"))?;
    let (mask_shape, mask) = outputs
        .get(spec.mask)
        .with_context(|| format!("{id}: missing {}", spec.mask))?
        .try_extract_tensor::<f32>()?;
    let (rgb_shape, rgb) = outputs
        .get(spec.rgb)
        .with_context(|| format!("{id}: missing {}", spec.rgb))?
        .try_extract_tensor::<f32>()?;
    let h = spec.height as i64;
    let w = spec.width as i64;
    ensure!(
        mask_shape[..] == [1, 1, h, w]
            && mask
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "{id}: invalid mask shape or values"
    );
    ensure!(
        rgb_shape[..] == [1, 3, h, w] && rgb.iter().all(|v| v.is_finite()),
        "{id}: invalid RGB shape or values"
    );
    let mut interleaved = vec![0.0_f32; pixels * 3];
    for (i, pixel) in interleaved.chunks_exact_mut(3).enumerate() {
        for c in 0..3 {
            pixel[c] = rgb[c * pixels + i];
        }
    }
    Ok(Heads {
        rgb: interleaved,
        mask: mask.to_vec(),
    })
}

fn load(path: &Path, spec: &Role) -> Result<(Session, &'static str)> {
    let id = spec.id;
    let model = model_manifest::find_by_filename(&format!("{id}.onnx"))?;
    ensure!(
        path.metadata()?.len() == model.artifact.bytes,
        "{id}: wrong file size"
    );
    // Commit the verified bytes so a concurrent replacement cannot change what ORT loads.
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        bytes.len() as u64 == model.artifact.bytes
            && model.artifact.matches_sha(&Sha256::digest(&bytes).into()),
        "{id}: weight integrity mismatch at {}",
        path.display()
    );
    let (session, selection) = crate::session::pm_session_with_selection(
        &model.filename,
        Some(&bytes),
        crate::session::pm_ai_cpu_enabled(),
    )?;
    let provider = selection
        .registered_accelerator
        .map_or("CPU", |kind| kind.label());
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 2,
        "{id}: expected one input and two outputs"
    );
    let mask = session
        .outputs()
        .iter()
        .find(|p| p.name() == spec.mask)
        .with_context(|| format!("{id}: missing {} port", spec.mask))?;
    let rgb = session
        .outputs()
        .iter()
        .find(|p| p.name() == spec.rgb)
        .with_context(|| format!("{id}: missing {} port", spec.rgb))?;
    for (port, name, channels) in [
        (&session.inputs()[0], spec.input, 3),
        (mask, spec.mask, 1),
        (rgb, spec.rgb, 3),
    ] {
        ensure!(
            port.name() == name
                && matches!(port.dtype(), ValueType::Tensor { ty, shape, .. }
                    if *ty == TensorElementType::Float32
                        && shape[..] == [spec.batch, channels, spec.height as i64, spec.width as i64]),
            "{id}: invalid {name} tensor contract"
        );
    }
    Ok((session, provider))
}
