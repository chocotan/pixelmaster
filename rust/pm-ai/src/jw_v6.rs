//! Native dual-stage neck-wrinkle 1:1 ONNX inference (`neck_wrinkles_coarse.onnx` + `neck_wrinkles_detail.onnx`).
use crate::inference_cancellation::InferenceRun;
use crate::session::{native::{dim_matches, load_native}, slots::ManagedOrtSession};
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, TensorRef, ValueType},
};
use std::path::{Path, PathBuf};

pub const JW_M1_H: usize = 640;
pub const JW_M1_W: usize = 768;
pub const JW_M1_PIXELS: usize = JW_M1_H * JW_M1_W;
pub const JW_HD_H: usize = 1280;
pub const JW_HD_W: usize = 1536;
pub const JW_ROUTE_H: usize = 10;
pub const JW_ROUTE_W: usize = 12;
pub const JW_ROUTE_THR: f32 = 0.01;
pub const JW_M2_TILE: usize = 128;
pub const JW_M2_ATT: usize = 64;

pub struct JwM1Outputs {
    /// `[640 * 768]` attention in `[0, 1]`.
    pub att: Vec<f32>,
    /// NCHW `[3 * 640 * 768]` unclipped clean RGB in `[0, 255]` units.
    pub col: Vec<f32>,
    /// `[10 * 12]` route heatmap for sparse `jw_m2` tile dispatch.
    pub route: Vec<f32>,
}

static M1_SESSION: ManagedOrtSession = ManagedOrtSession::new();
static M2_SESSION: ManagedOrtSession = ManagedOrtSession::new();

pub fn m1_path(models_dir: &Path) -> Option<PathBuf> {
    crate::model_paths::native_model(models_dir, "neck_wrinkles", "neck_wrinkles_coarse.onnx")
}

pub fn m2_path(models_dir: &Path) -> Option<PathBuf> {
    crate::model_paths::native_file(models_dir, "neck_wrinkles_detail.onnx")
}

pub fn installed_files(models_dir: &Path) -> Option<[PathBuf; 2]> {
    Some([m1_path(models_dir)?, m2_path(models_dir)?])
}

pub fn is_installed(models_dir: &Path) -> bool {
    installed_files(models_dir).is_some()
}

pub fn provider_label() -> &'static str {
    M1_SESSION.provider().unwrap_or("CPU")
}

pub fn unload_idle_sessions() -> usize {
    usize::from(M1_SESSION.unload_idle()) + usize::from(M2_SESSION.unload_idle())
}

fn validate_m1_io(session: &Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 2 && session.outputs().len() == 3,
        "neck_wrinkles_coarse.onnx: expected 2 inputs (t100, t34) and 3 outputs (t14, t59, t18)"
    );
    let t100 = session
        .inputs()
        .iter()
        .find(|p| p.name() == "t100")
        .context("neck_wrinkles_coarse.onnx: missing t100")?;
    let t34 = session
        .inputs()
        .iter()
        .find(|p| p.name() == "t34")
        .context("neck_wrinkles_coarse.onnx: missing t34")?;
    ensure!(
        matches!(t100.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[0], 1)
                && dim_matches(shape[1], 3)
                && dim_matches(shape[2], JW_M1_H as i64)
                && dim_matches(shape[3], JW_M1_W as i64)),
        "neck_wrinkles_coarse.onnx: invalid t100 contract"
    );
    ensure!(
        matches!(t34.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[0], 1)
                && dim_matches(shape[1], 1)
                && dim_matches(shape[2], JW_M1_H as i64)
                && dim_matches(shape[3], JW_M1_W as i64)),
        "neck_wrinkles_coarse.onnx: invalid t34 contract"
    );
    for (name, c, h, w) in [
        ("t14", 1, JW_M1_H as i64, JW_M1_W as i64),
        ("t59", 3, JW_M1_H as i64, JW_M1_W as i64),
        ("t18", 1, JW_ROUTE_H as i64, JW_ROUTE_W as i64),
    ] {
        let out = session
            .outputs()
            .iter()
            .find(|p| p.name() == name)
            .with_context(|| format!("neck_wrinkles_coarse.onnx: missing {name}"))?;
        ensure!(
            matches!(out.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                    && shape.len() == 4
                    && dim_matches(shape[0], 1)
                    && dim_matches(shape[1], c)
                    && dim_matches(shape[2], h)
                    && dim_matches(shape[3], w)),
            "neck_wrinkles_coarse.onnx: invalid {name} contract"
        );
    }
    Ok(())
}

fn validate_m2_io(session: &Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 2 && session.outputs().len() == 1,
        "neck_wrinkles_detail.onnx: expected 2 inputs (t11, t2) and 1 output (t12)"
    );
    let t11 = session
        .inputs()
        .iter()
        .find(|p| p.name() == "t11")
        .context("neck_wrinkles_detail.onnx: missing t11")?;
    let t2 = session
        .inputs()
        .iter()
        .find(|p| p.name() == "t2")
        .context("neck_wrinkles_detail.onnx: missing t2")?;
    let t12 = session
        .outputs()
        .iter()
        .find(|p| p.name() == "t12")
        .context("neck_wrinkles_detail.onnx: missing t12")?;
    ensure!(
        matches!(t11.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[1], 3)
                && dim_matches(shape[2], JW_M2_TILE as i64)
                && dim_matches(shape[3], JW_M2_TILE as i64)),
        "neck_wrinkles_detail.onnx: invalid t11 contract"
    );
    ensure!(
        matches!(t2.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[1], 1)
                && dim_matches(shape[2], JW_M2_ATT as i64)
                && dim_matches(shape[3], JW_M2_ATT as i64)),
        "neck_wrinkles_detail.onnx: invalid t2 contract"
    );
    ensure!(
        matches!(t12.dtype(), ValueType::Tensor { ty, shape, .. }
            if *ty == TensorElementType::Float32
                && shape.len() == 4
                && dim_matches(shape[1], 3)
                && dim_matches(shape[2], JW_M2_TILE as i64)
                && dim_matches(shape[3], JW_M2_TILE as i64)),
        "neck_wrinkles_detail.onnx: invalid t12 contract"
    );
    Ok(())
}

/// Run Stage 1 `neck_wrinkles_coarse.onnx` on signed `[-1, 1]` NCHW `t100 [1,3,640,768]` and `t34 [1,1,640,768]`.
pub fn infer_m1(models_dir: &Path, t100_nchw: &[f32], t34_nchw: &[f32]) -> Result<JwM1Outputs> {
    ensure!(
        t100_nchw.len() == 3 * JW_M1_PIXELS && t34_nchw.len() == JW_M1_PIXELS,
        "neck_wrinkles_coarse expects t100 [1,3,640,768] and t34 [1,1,640,768]"
    );
    let path = m1_path(models_dir).context("neck_wrinkles_coarse.onnx missing")?;
    let mut slot = M1_SESSION.acquire(&path, "jw_m1", || {
        load_native(&path, "jw_m1", validate_m1_io)
    })?;
    let cached = slot.as_mut().context("missing jw_m1 session")?;
    let v_img = TensorRef::from_array_view(([1, 3, JW_M1_H, JW_M1_W], t100_nchw))?;
    let v_mask = TensorRef::from_array_view(([1, 1, JW_M1_H, JW_M1_W], t34_nchw))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs!["t100" => v_img, "t34" => v_mask], &run.options)
        .context("jw_m1 inference")?;
    let (att_shape, att) = outputs
        .get("t14")
        .context("jw_m1 missing t14")?
        .try_extract_tensor::<f32>()?;
    let (col_shape, col) = outputs
        .get("t59")
        .context("jw_m1 missing t59")?
        .try_extract_tensor::<f32>()?;
    let (route_shape, route) = outputs
        .get("t18")
        .context("jw_m1 missing t18")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        att_shape[..] == [1, 1, JW_M1_H as i64, JW_M1_W as i64]
            && col_shape[..] == [1, 3, JW_M1_H as i64, JW_M1_W as i64]
            && route_shape[..] == [1, 1, JW_ROUTE_H as i64, JW_ROUTE_W as i64],
        "jw_m1 output shape mismatch"
    );
    ensure!(
        att.iter().all(|v| v.is_finite())
            && col.iter().all(|v| v.is_finite())
            && route.iter().all(|v| v.is_finite()),
        "jw_m1 nonfinite output"
    );
    Ok(JwM1Outputs {
        att: att.to_vec(),
        col: col.to_vec(),
        route: route.to_vec(),
    })
}

/// Run Stage 2 `neck_wrinkles_detail.onnx` batched across `batch` active `128x128` tiles.
/// Returns NCHW `[batch, 3, 128, 128]` u8-scale HF deltas.
pub fn infer_m2_batch(
    models_dir: &Path,
    batch: usize,
    t11_nchw: &[f32],
    t2_nchw: &[f32],
) -> Result<Vec<f32>> {
    if batch == 0 {
        return Ok(Vec::new());
    }
    ensure!(
        t11_nchw.len() == batch * 3 * JW_M2_TILE * JW_M2_TILE
            && t2_nchw.len() == batch * JW_M2_ATT * JW_M2_ATT,
        "neck_wrinkles_detail expects t11 [B,3,128,128] and t2 [B,1,64,64]"
    );
    let path = m2_path(models_dir).context("neck_wrinkles_detail.onnx missing")?;
    let mut slot = M2_SESSION.acquire(&path, "jw_m2", || {
        load_native(&path, "jw_m2", validate_m2_io)
    })?;
    let cached = slot.as_mut().context("missing jw_m2 session")?;
    let v_tile = TensorRef::from_array_view(([batch, 3, JW_M2_TILE, JW_M2_TILE], t11_nchw))?;
    let v_att = TensorRef::from_array_view(([batch, 1, JW_M2_ATT, JW_M2_ATT], t2_nchw))?;
    let run = InferenceRun::new()?;
    let outputs = cached
        .session
        .run_with_options(ort::inputs!["t11" => v_tile, "t2" => v_att], &run.options)
        .context("jw_m2 inference")?;
    let (shape, data) = outputs
        .get("t12")
        .context("jw_m2 missing t12")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [batch as i64, 3, JW_M2_TILE as i64, JW_M2_TILE as i64]
            && data.iter().all(|v| v.is_finite()),
        "jw_m2 invalid t12 output"
    );
    Ok(data.to_vec())
}
