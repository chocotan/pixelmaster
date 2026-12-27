//! Native Two-Stage Eyelid Enhancement ONNX inference:
//! - Stage 1 (`Role::Remover`): `eyelid_remover.onnx` (`rgb [1,3,512,512] -> delta [1,3,512,512]`)
//! - Stage 2 (`Role::Generator`): `eyelid_generator.onnx` (`rgb [1,3,256,256], guide [1,1,256,256] -> delta [1,3,256,256]`)
//!
//! Both stages are 100% native FP32 RGB in `[0, 1]` and use `StandaloneTarget` for
//! cross-platform CUDA / DirectML / CoreML / CPU execution and automatic VRAM shrinking.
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

pub const REMOVER_SIZE: usize = 512;
pub const REMOVER_PIXELS: usize = REMOVER_SIZE * REMOVER_SIZE;
pub const GENERATOR_SIZE: usize = 256;
pub const GENERATOR_PIXELS: usize = GENERATOR_SIZE * GENERATOR_SIZE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Remover = 0,
    Generator = 1,
}

impl Role {
    pub const fn filename(self) -> &'static str {
        match self {
            Self::Remover => "eyelid_remover.onnx",
            Self::Generator => "eyelid_generator.onnx",
        }
    }
}

struct CachedSession {
    stamp: [u8; 32],
    target: TargetKey,
    session: Session,
}

static SESSIONS: [Mutex<Option<CachedSession>>; 2] = [const { Mutex::new(None) }; 2];

pub fn provider_label(role: Role) -> &'static str {
    SESSIONS[role as usize]
        .lock()
        .ok()
        .and_then(|g| g.as_ref().map(|c| c.target.label()))
        .unwrap_or("CPU")
}

pub fn target_is_cpu(target: &StandaloneTarget) -> bool {
    target.key.label().eq_ignore_ascii_case("CPU")
}

pub fn model_path(models_dir: &Path, role: Role) -> Option<PathBuf> {
    let name = role.filename();
    let organized = models_dir.join("retouch").join(name);
    if organized.is_file() {
        return Some(organized);
    }
    let flat = models_dir.join(name);
    flat.is_file().then_some(flat)
}

pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    for rel in ["retouch/eyelid_gen.template.bin", "eyelid_gen.template.bin"] {
        let p = models_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn is_installed(models_dir: &Path) -> bool {
    template_path(models_dir).is_some()
        && model_path(models_dir, Role::Remover).is_some()
        && model_path(models_dir, Role::Generator).is_some()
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

fn validate_io(session: &Session, role: Role) -> Result<()> {
    let name = role.filename();
    match role {
        Role::Remover => {
            ensure!(
                session.inputs().len() == 1 && !session.outputs().is_empty(),
                "{name}: requires 1 input (rgb) and delta output"
            );
            let inp = &session.inputs()[0];
            ensure!(
                inp.name() == "rgb"
                    && matches!(inp.dtype(), ValueType::Tensor { ty, shape, .. }
                        if *ty == TensorElementType::Float32
                        && shape[..] == [1, 3, REMOVER_SIZE as i64, REMOVER_SIZE as i64]),
                "{name}: input must be FP32 rgb [1,3,512,512]"
            );
            let out = session
                .outputs()
                .iter()
                .find(|o| o.name() == "delta")
                .with_context(|| format!("{name}: missing output 'delta'"))?;
            ensure!(
                matches!(out.dtype(), ValueType::Tensor { ty, shape, .. }
                    if *ty == TensorElementType::Float32
                    && shape[..] == [1, 3, REMOVER_SIZE as i64, REMOVER_SIZE as i64]),
                "{name}: output 'delta' must be FP32 [1,3,512,512]"
            );
        }
        Role::Generator => {
            ensure!(
                session.inputs().len() == 2 && !session.outputs().is_empty(),
                "{name}: requires 2 inputs (rgb, guide) and delta output"
            );
            let rgb = session
                .inputs()
                .iter()
                .find(|i| i.name() == "rgb")
                .with_context(|| format!("{name}: missing input 'rgb'"))?;
            ensure!(
                matches!(rgb.dtype(), ValueType::Tensor { ty, shape, .. }
                    if *ty == TensorElementType::Float32
                    && shape[..] == [1, 3, GENERATOR_SIZE as i64, GENERATOR_SIZE as i64]),
                "{name}: input 'rgb' must be FP32 [1,3,256,256]"
            );
            let guide = session
                .inputs()
                .iter()
                .find(|i| i.name() == "guide")
                .with_context(|| format!("{name}: missing input 'guide'"))?;
            ensure!(
                matches!(guide.dtype(), ValueType::Tensor { ty, shape, .. }
                    if *ty == TensorElementType::Float32
                    && shape[..] == [1, 1, GENERATOR_SIZE as i64, GENERATOR_SIZE as i64]),
                "{name}: input 'guide' must be FP32 [1,1,256,256]"
            );
            let out = session
                .outputs()
                .iter()
                .find(|o| o.name() == "delta")
                .with_context(|| format!("{name}: missing output 'delta'"))?;
            ensure!(
                matches!(out.dtype(), ValueType::Tensor { ty, shape, .. }
                    if *ty == TensorElementType::Float32
                    && shape[..] == [1, 3, GENERATOR_SIZE as i64, GENERATOR_SIZE as i64]),
                "{name}: output 'delta' must be FP32 [1,3,256,256]"
            );
        }
    }
    Ok(())
}

fn ensure_session<'a>(
    slot: &'a mut Option<CachedSession>,
    path: &Path,
    role: Role,
    target: &StandaloneTarget,
) -> Result<&'a mut CachedSession> {
    let stamp = pm_cache::FileStamp::from_path(path)?.digest();
    if slot
        .as_ref()
        .is_none_or(|c| c.stamp != stamp || c.target != target.key)
    {
        *slot = None;
        let session = target.load(path)?;
        validate_io(&session, role)?;
        ensure!(
            pm_cache::FileStamp::from_path(path)?.digest() == stamp,
            "model changed during load"
        );
        *slot = Some(CachedSession {
            stamp,
            target: target.key.clone(),
            session,
        });
    }
    slot.as_mut().context("missing eyelid_v2 session")
}

/// Run Stage 1 Remover on NCHW `[1, 3, 512, 512]` RGB in `[0, 1]`.
/// Returns interleaved HWC `[512 * 512 * 3]` signed delta in `[-1, 1]`.
pub fn infer_remover_on(
    models_dir: &Path,
    rgb_512_nchw: &[f32],
    target: &mut StandaloneTarget,
) -> Result<Vec<f32>> {
    ensure!(
        rgb_512_nchw.len() == 3 * REMOVER_PIXELS && rgb_512_nchw.iter().all(|v| v.is_finite()),
        "eyelid_remover expects finite [1,3,512,512] FP32 input"
    );
    let path = model_path(models_dir, Role::Remover).context("eyelid_remover.onnx missing")?;
    let mut slot = SESSIONS[Role::Remover as usize]
        .lock()
        .map_err(|_| anyhow::anyhow!("eyelid_v2 remover session lock poisoned"))?;
    let cached = ensure_session(&mut slot, &path, Role::Remover, target)?;
    let value = TensorRef::from_array_view(([1, 3, REMOVER_SIZE, REMOVER_SIZE], rgb_512_nchw))?;
    let run = target.begin_run()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs!["rgb" => value], &run.options)
        .context("eyelid_remover inference failed")?;
    let (shape, data) = outputs
        .get("delta")
        .context("eyelid_remover missing delta output")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 3, REMOVER_SIZE as i64, REMOVER_SIZE as i64]
            && data.len() == 3 * REMOVER_PIXELS
            && data.iter().all(|v| v.is_finite()),
        "eyelid_remover returned invalid delta tensor"
    );
    let mut hwc = vec![0.0_f32; 3 * REMOVER_PIXELS];
    for i in 0..REMOVER_PIXELS {
        hwc[i * 3] = data[i].clamp(-1.0, 1.0);
        hwc[i * 3 + 1] = data[REMOVER_PIXELS + i].clamp(-1.0, 1.0);
        hwc[i * 3 + 2] = data[2 * REMOVER_PIXELS + i].clamp(-1.0, 1.0);
    }
    Ok(hwc)
}

/// Run Stage 2 Generator on NCHW `rgb [1, 3, 256, 256]` + `guide [1, 1, 256, 256]` in `[0, 1]`.
/// Returns interleaved HWC `[256 * 256 * 3]` signed delta in `[-1, 1]`.
pub fn infer_generator_on(
    models_dir: &Path,
    rgb_256_nchw: &[f32],
    guide_256_nchw: &[f32],
    target: &mut StandaloneTarget,
) -> Result<Vec<f32>> {
    ensure!(
        rgb_256_nchw.len() == 3 * GENERATOR_PIXELS && rgb_256_nchw.iter().all(|v| v.is_finite()),
        "eyelid_generator expects finite [1,3,256,256] rgb input"
    );
    ensure!(
        guide_256_nchw.len() == GENERATOR_PIXELS && guide_256_nchw.iter().all(|v| v.is_finite()),
        "eyelid_generator expects finite [1,1,256,256] guide input"
    );
    let path =
        model_path(models_dir, Role::Generator).context("eyelid_generator.onnx missing")?;
    let mut slot = SESSIONS[Role::Generator as usize]
        .lock()
        .map_err(|_| anyhow::anyhow!("eyelid_v2 generator session lock poisoned"))?;
    let cached = ensure_session(&mut slot, &path, Role::Generator, target)?;
    let rgb_val =
        TensorRef::from_array_view(([1, 3, GENERATOR_SIZE, GENERATOR_SIZE], rgb_256_nchw))?;
    let guide_val =
        TensorRef::from_array_view(([1, 1, GENERATOR_SIZE, GENERATOR_SIZE], guide_256_nchw))?;
    let run = target.begin_run()?;
    let outputs = cached
        .session
        .run_with_options(
            ort::inputs!["rgb" => rgb_val, "guide" => guide_val],
            &run.options,
        )
        .context("eyelid_generator inference failed")?;
    let (shape, data) = outputs
        .get("delta")
        .context("eyelid_generator missing delta output")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 3, GENERATOR_SIZE as i64, GENERATOR_SIZE as i64]
            && data.len() == 3 * GENERATOR_PIXELS
            && data.iter().all(|v| v.is_finite()),
        "eyelid_generator returned invalid delta tensor"
    );
    let mut hwc = vec![0.0_f32; 3 * GENERATOR_PIXELS];
    for i in 0..GENERATOR_PIXELS {
        hwc[i * 3] = data[i].clamp(-1.0, 1.0);
        hwc[i * 3 + 1] = data[GENERATOR_PIXELS + i].clamp(-1.0, 1.0);
        hwc[i * 3 + 2] = data[2 * GENERATOR_PIXELS + i].clamp(-1.0, 1.0);
    }
    Ok(hwc)
}

/// Run Stage 2 Generator during interactive style/slider re-application using cached Stage 1 clean
/// tiles, honoring explicit CPU mode or falling back cleanly across platform providers.
pub fn infer_generator_with_policy(
    models_dir: &Path,
    rgb_256_nchw: &[f32],
    guide_256_nchw: &[f32],
    cpu_only: bool,
) -> Result<Vec<f32>> {
    if cpu_only || crate::session::standalone_cpu_forced() {
        let mut target = StandaloneTarget::for_device(true, "CPU", None, "cpu", 0)?;
        return infer_generator_on(models_dir, rgb_256_nchw, guide_256_nchw, &mut target);
    }
    StandaloneTarget::automatic(|target| {
        infer_generator_on(models_dir, rgb_256_nchw, guide_256_nchw, target)
    })
}
