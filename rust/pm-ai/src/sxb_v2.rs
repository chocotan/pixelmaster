//! Native SXB v2 decoupled 384x576 double-chin ONNX inference (`FoldNet` pure-A + `ShadowNet` B+C).
use crate::inference_cancellation::InferenceRun;
use crate::session::{native::load_native, slots::ManagedOrtSession};
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};
use std::path::{Path, PathBuf};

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

static SESSIONS: [ManagedOrtSession; 2] = [const { ManagedOrtSession::new() }; 2];

pub fn provider_label(role: Role) -> &'static str {
    SESSIONS[role as usize].provider().unwrap_or("CPU")
}

pub fn model_path(models_dir: &Path, role: Role) -> Option<PathBuf> {
    let key = match role {
        Role::Fold => "double_chin",
        Role::Shadow => "double_chin_shadow",
    };
    crate::model_paths::native_model(models_dir, key, SPECS[role as usize].filename)
}

pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    crate::model_paths::native_file_by_directory(
        models_dir,
        &["double_chin.template.bin", "jawline_enhance.template.bin"],
    )
}

/// Resolve Fold, Shadow and the alignment template in execution order.
pub fn installed_files(models_dir: &Path) -> Option<[PathBuf; 3]> {
    Some([
        model_path(models_dir, Role::Fold)?,
        model_path(models_dir, Role::Shadow)?,
        template_path(models_dir)?,
    ])
}

pub fn is_installed(models_dir: &Path) -> bool {
    installed_files(models_dir).is_some()
}

pub fn unload_idle_sessions() -> usize {
    crate::session::slots::unload_idle_sessions(&SESSIONS)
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
    let mut slot = SESSIONS[role as usize].acquire(&path, "sxb_v2", || {
        load_native(&path, "sxb_v2", |session| validate_io(session, spec))
    })?;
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
