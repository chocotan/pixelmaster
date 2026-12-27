//! Native SkinDB V2 (`flat_768` & `stereo_768`, 1:1 teacher model ABI) ONNX inference.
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

pub const SKIN_DB_SIDE: usize = 768;
pub const SKIN_DB_PIXELS: usize = SKIN_DB_SIDE * SKIN_DB_SIDE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// 2.1 Flat smoothing (`t364 [1,3,768,768] -> t277 [1,4,768,768]`).
    Flat768 = 0,
    /// 2.2 Stereoscopic DB (`t111 [1,3,768,768] -> t459 [1,5,768,768]`).
    Stereo768 = 1,
}

struct RoleSpec {
    filename: &'static str,
    input: &'static str,
    output: &'static str,
    out_channels: i64,
}

const SPECS: [RoleSpec; 2] = [
    RoleSpec {
        filename: "face_neutral_gray_flat.onnx",
        input: "t364",
        output: "t277",
        out_channels: 4,
    },
    RoleSpec {
        filename: "face_neutral_gray_stereo.onnx",
        input: "t111",
        output: "t459",
        out_channels: 5,
    },
];

/// Decoded SkinDB V2 head tensors at 768x768.
pub struct SkinDbOutput {
    /// Interleaved HWC RGB residual in `[-1, 1]`.
    pub rgb: Vec<f32>,
    /// Flat alpha or Stereo facial (`wg`) weight in `[0, 1]`.
    pub weight_a: Vec<f32>,
    /// Stereo contour (`lk`) weight in `[0, 1]` (`None` for `Flat768`).
    pub weight_b: Option<Vec<f32>>,
}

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
    let organized = models_dir.join("retouch/face_neutral_gray.template.bin");
    if organized.is_file() {
        return Some(organized);
    }
    let flat = models_dir.join("face_neutral_gray.template.bin");
    flat.is_file().then_some(flat)
}

pub fn is_installed(models_dir: &Path, role: Role) -> bool {
    template_path(models_dir).is_some() && model_path(models_dir, role).is_some()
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
                && shape[..] == [1, 3, SKIN_DB_SIDE as i64, SKIN_DB_SIDE as i64]),
        "{}: input must be FP32 {} [1,3,768,768]",
        spec.filename,
        spec.input
    );
    let out = &session.outputs()[0];
    ensure!(
        out.name() == spec.output
            && matches!(out.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                && shape[..] == [1, spec.out_channels, SKIN_DB_SIDE as i64, SKIN_DB_SIDE as i64]),
        "{}: output must be FP32 {} [1,{},768,768]",
        spec.filename,
        spec.output,
        spec.out_channels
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
                .map_err(|e| anyhow::anyhow!("skin_db builder: {e:?}"))
                .and_then(|b| apply_shared_session_options_for_device(b, cuda_dev))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow::anyhow!("skin_db opt: {e:?}"))
                })
                .and_then(|b| {
                    b.with_intra_threads(1)
                        .map_err(|e| anyhow::anyhow!("skin_db intra: {e:?}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ep])
                        .map_err(|e| anyhow::anyhow!("skin_db EP {}: {e:?}", kind.label()))
                })
                .and_then(|mut b| {
                    b.commit_from_file(path)
                        .map_err(|e| anyhow::anyhow!("skin_db load {}: {e:?}", path.display()))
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
        Session::builder().map_err(|e| anyhow::anyhow!("skin_db CPU builder: {e:?}"))?,
        None,
    )?
    .with_optimization_level(GraphOptimizationLevel::Level3)
    .map_err(|e| anyhow::anyhow!("skin_db CPU opt: {e:?}"))?
    .with_intra_threads(6)
    .map_err(|e| anyhow::anyhow!("skin_db intra threads: {e:?}"))?
    .with_inter_threads(1)
    .map_err(|e| anyhow::anyhow!("skin_db inter threads: {e:?}"))?
    .with_execution_providers([cpu_ep])
    .map_err(|e| anyhow::anyhow!("skin_db CPU EP: {e:?}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("skin_db CPU load {}: {e:?}", path.display()))?;
    validate_io(&session, spec)?;
    record_session_cuda_shrink_device(&session, None);
    Ok((session, "CPU"))
}

/// Run SkinDB V2 (`Flat768` or `Stereo768`) on a 768x768 interleaved RGB8 aligned face crop.
pub fn infer_in(models_dir: &Path, role: Role, rgb_u8: &[u8]) -> Result<SkinDbOutput> {
    let spec = &SPECS[role as usize];
    ensure!(
        rgb_u8.len() == SKIN_DB_PIXELS * 3,
        "{}: expects 768x768 RGB8 crop",
        spec.filename
    );
    let path = model_path(models_dir, role)
        .with_context(|| format!("missing SkinDB V2 model {}", spec.filename))?;
    let stamp = pm_cache::FileStamp::from_path(&path)?.digest();
    let mut slot = SESSIONS[role as usize]
        .lock()
        .map_err(|_| anyhow::anyhow!("skin_db session lock poisoned"))?;
    if slot.as_ref().is_none_or(|c| c.stamp != stamp) {
        let (session, provider) = load_session(&path, spec)?;
        *slot = Some(CachedSession {
            stamp,
            provider,
            session,
        });
    }
    let cached = slot.as_mut().context("missing skin_db session")?;
    let mut normalized = vec![0.0_f32; SKIN_DB_PIXELS * 3];
    for (i, px) in rgb_u8.chunks_exact(3).enumerate() {
        for c in 0..3 {
            normalized[c * SKIN_DB_PIXELS + i] =
                (f32::from(px[c]) - 127.5) * (2.0_f32 / 255.0_f32);
        }
    }
    let value = TensorRef::from_array_view((
        [1, 3, SKIN_DB_SIDE, SKIN_DB_SIDE],
        normalized.as_slice(),
    ))?;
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
        shape[..] == [1, spec.out_channels, SKIN_DB_SIDE as i64, SKIN_DB_SIDE as i64]
            && data.len() == (spec.out_channels as usize) * SKIN_DB_PIXELS
            && data.iter().all(|v| v.is_finite()),
        "{}: invalid output tensor",
        spec.filename
    );
    let mut rgb = vec![0.0_f32; 3 * SKIN_DB_PIXELS];
    for i in 0..SKIN_DB_PIXELS {
        rgb[i * 3] = data[i].clamp(-1.0, 1.0);
        rgb[i * 3 + 1] = data[SKIN_DB_PIXELS + i].clamp(-1.0, 1.0);
        rgb[i * 3 + 2] = data[2 * SKIN_DB_PIXELS + i].clamp(-1.0, 1.0);
    }
    let weight_a: Vec<f32> = data[3 * SKIN_DB_PIXELS..4 * SKIN_DB_PIXELS]
        .iter()
        .map(|v| v.clamp(0.0, 1.0))
        .collect();
    let weight_b = if role == Role::Stereo768 {
        Some(
            data[4 * SKIN_DB_PIXELS..5 * SKIN_DB_PIXELS]
                .iter()
                .map(|v| v.clamp(0.0, 1.0))
                .collect(),
        )
    } else {
        None
    };
    Ok(SkinDbOutput {
        rgb,
        weight_a,
        weight_b,
    })
}
