//! Fixed RGB8 eye band and optional clear-glasses classifier, alongside legacy RGB+mask.
use super::{
    inference::tensor_shape_f32, RetouchEndpointModel, RetouchExecutionProvider, RetouchPaths,
    RetouchPreset, SessionContract,
};
use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use ort::{
    session::Session,
    value::{TensorElementType, ValueType},
};
use std::path::{Path, PathBuf};

#[cfg(feature = "local-retouch")]
pub fn select_candidate(key: &str, path: &Path) -> Result<()> {
    ensure!(
        matches!(key, "glasses_glare" | "glasses_gate"),
        "invalid glasses override: {key}"
    );
    super::candidate::select(key, path)
}

#[cfg(feature = "local-retouch")]
fn run_gate(repair: &Path) -> Result<Option<PathBuf>> {
    let Some(run) = repair.parent().and_then(Path::parent) else {
        return Ok(None);
    };
    let entries = match std::fs::read_dir(run.join("gate")) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    // Match the evaluator's last sorted epoch export, never an arbitrary checkpoint.
    let mut latest = None;
    for entry in entries {
        let entry = entry?;
        if entry
            .file_name()
            .to_str()
            .is_some_and(|s| s.starts_with("yjfg_gate_ep") && s.ends_with("_ema.onnx"))
        {
            latest = latest.max(Some(entry.path()));
        }
    }
    Ok(latest)
}

/// One resolver for SDK cache identity and inference. Only evaluation looks outside the bundle.
pub fn gate_path(repair: &Path) -> Result<Option<PathBuf>> {
    #[cfg(feature = "local-retouch")]
    {
        use super::candidate;
        static DISCOVERY: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = DISCOVERY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(path) = candidate::path("glasses_gate") {
            return Ok(Some(path.to_owned()));
        }
        if candidate::path("glasses_glare") == Some(repair) {
            let path = match run_gate(repair)? {
                Some(path) => path,
                None => match sibling_gate(repair)? {
                    Some(path) => path,
                    None => return Ok(None),
                },
            };
            // Freeze the discovered pair across pool retries, even as more epochs finish.
            candidate::select("glasses_gate", &path)?;
            return Ok(candidate::path("glasses_gate").map(Path::to_owned));
        }
    }
    sibling_gate(repair)
}

fn sibling_gate(repair: &Path) -> Result<Option<PathBuf>> {
    let path = repair.with_file_name("glasses_gate.onnx");
    match path.symlink_metadata() {
        Ok(_) => Ok(Some(path)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub(super) fn validate_session(session: &Session) -> Result<()> {
    ensure!(session.inputs().len() == 1, "expected one glasses input");
    let input = &session.inputs()[0];
    let shape = tensor_shape_f32(input, input.name())?;
    if shape[1] == 4 {
        return SessionContract::Endpoint.validate(session);
    }
    let outputs = session.outputs();
    ensure!(
        matches!(input.name(), "band" | "t465") && shape == [1, 3, 384, 768] && outputs.len() == 2,
        "expected glasses band or t465 [1,3,384,768] and two heads"
    );
    let a = tensor_shape_f32(&outputs[0], outputs[0].name())?;
    let b = tensor_shape_f32(&outputs[1], outputs[1].name())?;
    ensure!(
        (a == [1, 1, 384, 768] && b == shape) || (b == [1, 1, 384, 768] && a == shape),
        "expected glasses aux [1,1,384,768] and RGB [1,3,384,768]"
    );
    Ok(())
}

pub(super) fn validate_gate(session: &Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 1,
        "expected one glasses gate input and one output"
    );
    let face = &session.inputs()[0];
    let scores = &session.outputs()[0];
    ensure!(
        face.name() == "face"
            && tensor_shape_f32(face, "face")? == [1, 3, 256, 256]
            && scores.name() == "scores"
            && matches!(scores.dtype(), ValueType::Tensor { ty: TensorElementType::Float32, shape, .. } if shape[..] == [1, 5]),
        "expected glasses gate FP32 face [1,3,256,256] -> scores [1,5]"
    );
    Ok(())
}

fn pack(rgb: &[u8], height: usize, width: usize) -> Result<Array4<f32>> {
    ensure!(
        rgb.len() == height * width * 3,
        "expected {width}x{height} glasses RGB8"
    );
    Ok(Array4::from_shape_fn(
        (1, 3, height, width),
        |(_, c, y, x)| (f32::from(rgb[(y * width + x) * 3 + c]) - 127.5) / 127.5,
    ))
}

impl RetouchEndpointModel {
    pub(super) fn native_glasses_input(&self) -> Option<&'static str> {
        if self.preset != RetouchPreset::GlassesGlare {
            return None;
        }
        let session = self.session.as_ref()?;
        let input = &session.inputs()[0];
        if session.outputs().len() != 2 || tensor_shape_f32(input, input.name()).ok()?[1] != 3 {
            return None;
        }
        match input.name() {
            "band" => Some("band"),
            "t465" => Some("t465"),
            _ => None,
        }
    }

    /// Inspect the validated session without running a dummy repair.
    pub fn is_native_glasses(&mut self) -> Result<bool> {
        if self.preset != RetouchPreset::GlassesGlare {
            return Ok(false);
        }
        self.session()?;
        Ok(self.native_glasses_input().is_some())
    }

    pub fn has_glasses_gate(&mut self) -> Result<bool> {
        if !self.is_native_glasses()? {
            return Ok(false);
        }
        if let Some(gate) = &self.warmed_shapes.glasses_gate {
            gate.verified_model
                .as_ref()
                .context("missing glasses gate digest")?
                .ensure_current(gate.model_path())?;
            return Ok(true);
        }
        let Some(path) = gate_path(self.model_path())? else {
            return Ok(false);
        };
        let mut gate = Self::new_research(self.preset, RetouchPaths::from_model(path))?;
        gate.prefer_cuda = self.execution_provider != Some(RetouchExecutionProvider::Cpu);
        gate.cuda_device_override = self.cuda_device_id();
        gate.strict_gpu = self.strict_gpu;
        gate.cache_dir = self.cache_dir.clone();
        if let Err(error) = gate.session_for(SessionContract::GlassesGate) {
            self.unload_session();
            return Err(error);
        }
        self.warmed_shapes.glasses_gate = Some(Box::new(gate));
        Ok(true)
    }

    /// Classify a 256x256 aligned interleaved RGB8 face. Ties favor the first class.
    pub fn infer_glasses_gate(&mut self, rgb: &[u8]) -> Result<&'static str> {
        let tensor = pack(rgb, 256, 256)?;
        ensure!(self.has_glasses_gate()?, "missing glasses gate");
        let gate = self
            .warmed_shapes
            .glasses_gate
            .as_mut()
            .context("missing glasses gate")?;
        let start = gate.inference_ms;
        let result = gate.run_with_oom_fallback(
            SessionContract::GlassesGate,
            "face",
            tensor,
            "glasses gate inference",
            |outputs| {
                let (shape, scores) = outputs
                    .get("scores")
                    .context("missing glasses scores")?
                    .try_extract_tensor::<f32>()?;
                ensure!(
                    shape[..] == [1, 5]
                        && scores.len() == 5
                        && scores.iter().all(|s| (0.0..=1.0).contains(s))
                        && (scores.iter().sum::<f32>() - 1.0).abs() <= 1e-4,
                    "invalid glasses gate probabilities"
                );
                let mut best = 0;
                for i in 1..5 {
                    if scores[i] > scores[best] {
                        best = i;
                    }
                }
                Ok(match best {
                    0 => "CLEAR",
                    2 => "SUNGLASS",
                    _ => "NONE",
                })
            },
        );
        self.inference_ms += gate.inference_ms - start;
        if !gate.session_loaded() {
            self.unload_session();
        }
        result
    }

    /// Interleaved 768x384 RGB8 in, full-strength HWC residual in byte units out.
    pub fn infer_glasses_band(&mut self, rgb: &[u8]) -> Result<Vec<f32>> {
        let tensor = pack(rgb, 384, 768)?;
        ensure!(
            self.is_native_glasses()?,
            "expected a native glasses band model"
        );
        self.run_with_oom_fallback(
            SessionContract::Glasses,
            self.runtime_input_name(),
            tensor,
            "glasses band inference",
            |outputs| {
                ensure!(outputs.len() == 2, "expected two glasses heads");
                let a = outputs[0].try_extract_tensor::<f32>()?;
                let b = outputs[1].try_extract_tensor::<f32>()?;
                let ((aux_shape, aux), (rgb_shape, pred)) = if a.0.get(1) == Some(&1) {
                    (a, b)
                } else {
                    (b, a)
                };
                let pixels = 384 * 768;
                ensure!(
                    aux_shape[..] == [1, 1, 384, 768]
                        && aux.len() == pixels
                        && rgb_shape[..] == [1, 3, 384, 768]
                        && pred.len() == rgb.len()
                        && aux.iter().chain(pred).all(|v| v.is_finite()),
                    "invalid glasses head shapes or values"
                );
                let byte = |v: f32| ((v + 1.) * 127.5).round_ties_even() as u8;
                let mut delta = Vec::with_capacity(rgb.len());
                for (i, src) in rgb.chunks_exact(3).enumerate() {
                    // Keep the trained weak-signal range continuous until
                    // projection. Integer division would push even a tiny
                    // negative correction down by one full code.
                    let coverage = ((aux[i] + 1.) * 0.5).clamp(0., 1.);
                    let raw = [0, 1, 2].map(|c| {
                        let y = ((pred[c * pixels + i] + 1.) * 127.5).clamp(0., 255.);
                        (y - f32::from(src[c])) * coverage
                    });
                    if raw.iter().all(|d| d.abs() < 3.) {
                        delta.extend(raw);
                        continue;
                    }
                    // Blend signed RGB/alpha heads on the byte grid before
                    // computing the signed difference for inverse projection.
                    let alpha = u32::from(byte(aux[i]));
                    for c in 0..3 {
                        let color = u32::from(byte(pred[c * pixels + i]));
                        let mixed = (color * alpha + u32::from(src[c]) * (255 - alpha)) / 255;
                        delta.push(mixed as f32 - f32::from(src[c]));
                    }
                }
                Ok(delta)
            },
        )
    }
}
