//! Native unified facial-wrinkle 1:1 ONNX inference (`face_wrinkles.onnx`).
use crate::inference_cancellation::InferenceRun;
use crate::session::{native::{dim_matches, load_native}, slots::ManagedOrtSession};
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};
use std::path::{Path, PathBuf};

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

static SESSION: ManagedOrtSession = ManagedOrtSession::new();

pub fn model_path(models_dir: &Path) -> Option<PathBuf> {
    crate::model_paths::native_model(models_dir, "face_wrinkles", "face_wrinkles.onnx")
}

pub fn template_path(models_dir: &Path) -> Option<PathBuf> {
    crate::model_paths::native_file(models_dir, "face_wrinkles.template.bin")
        .or_else(|| crate::model_paths::native_file(models_dir, "eye_dark_circles.template.bin"))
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

/// Run `face_wrinkles.onnx` on signed `[-1, 1]` NCHW `t126 [1, 4, 1024, 1024]`.
pub fn infer_in(models_dir: &Path, t126_nchw: &[f32]) -> Result<Wrinkles323Outputs> {
    ensure!(
        t126_nchw.len() == 4 * WRINKLES_323_PIXELS,
        "face_wrinkles expects t126 [1, 4, 1024, 1024]"
    );
    let path = model_path(models_dir).context("face_wrinkles.onnx missing")?;
    let mut slot = SESSION.acquire(&path, "face_wrinkles", || {
        load_native(&path, "wrinkles_323", validate_io)
    })?;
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
