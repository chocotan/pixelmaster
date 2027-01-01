//! Native upright lip-wrinkle 1:1 ONNX inference (`lip_wrinkles.onnx`, dynamic `[1,3,H,512]`, H in {384, 512}).
use crate::inference_cancellation::InferenceRun;
use crate::session::{native::{dim_matches, load_native}, slots::ManagedOrtSession};
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};
use std::path::{Path, PathBuf};

pub const CW_V6_W: usize = 512;
pub const CW_V6_H_SHORT: usize = 384;
pub const CW_V6_H_TALL: usize = 512;

static SESSION: ManagedOrtSession = ManagedOrtSession::new();

pub fn model_path(models_dir: &Path) -> Option<PathBuf> {
    crate::model_paths::native_model(models_dir, "lip_wrinkles", "lip_wrinkles.onnx")
}

pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    crate::model_paths::native_file(models_dir, "lip_wrinkles.template.bin")
}

pub fn installed_files(models_dir: &Path) -> Option<[PathBuf; 2]> {
    Some([model_path(models_dir)?, template_path(models_dir)?])
}

pub fn is_installed(models_dir: &Path) -> bool {
    installed_files(models_dir).is_some()
}

pub fn provider_label() -> &'static str {
    SESSION.provider().unwrap_or("CPU")
}

pub fn unload_idle_sessions() -> usize {
    usize::from(SESSION.unload_idle())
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
    let mut slot = SESSION.acquire(&path, "cw_v6", || {
        load_native(&path, "cw_v6", validate_io)
    })?;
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
