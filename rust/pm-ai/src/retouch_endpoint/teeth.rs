//! Dynamic RGB8 dental strips alongside the deployed masked endpoint contract.
use super::{inference::tensor_shape_f32, RetouchEndpointModel, SessionContract};
use anyhow::{ensure, Result};
use ndarray::Array4;
use ort::session::Session;
#[cfg(feature = "local-retouch")]
use std::path::Path;

/// Pin one evaluation candidate per feature before opening any SDK sessions.
#[cfg(feature = "local-retouch")]
pub fn select_candidate(key: &str, path: &Path) -> Result<()> {
    ensure!(
        matches!(key, "teeth_blemish" | "teeth_edge"),
        "invalid teeth override: {key}"
    );
    super::candidate::select(key, path)
}

pub(super) fn validate_session(session: &Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 1,
        "teeth model requires one input"
    );
    let input = &session.inputs()[0];
    let shape = tensor_shape_f32(input, input.name())?;
    let outputs = session.outputs();
    if shape[1] == 4 {
        return SessionContract::Endpoint.validate(session);
    }
    ensure!(
        matches!(input.name(), "rgb" | "t42")
            && matches!(shape[0], -1 | 1)
            && shape[1..] == [3, -1, -1]
            && outputs.len() == 2,
        "expected dynamic teeth strip rgb or t42 [1,3,H,W] and two heads"
    );
    let a = tensor_shape_f32(&outputs[0], outputs[0].name())?;
    let b = tensor_shape_f32(&outputs[1], outputs[1].name())?;
    ensure!(
        matches!((a[1], b[1]), (1, 3) | (3, 1))
            && [a, b]
                .iter()
                .all(|s| matches!(s[0], -1 | 1) && s[2..] == [-1, -1]),
        "teeth strip requires dynamic mask and RGB heads"
    );
    Ok(())
}

pub(super) fn check_size(width: usize, height: usize) -> Result<()> {
    ensure!(
        (64..=1024).contains(&width)
            && (64..=768).contains(&height)
            && width % 64 == 0
            && height % 64 == 0,
        "invalid teeth strip {width}x{height}: expected multiples of 64 within 1024x768"
    );
    Ok(())
}

impl RetouchEndpointModel {
    pub(super) fn native_teeth_input(&self) -> Option<&'static str> {
        if !self.preset.supports_teeth_strip() {
            return None;
        }
        let session = self.session.as_ref()?;
        let input = &session.inputs()[0];
        if session.outputs().len() != 2 || tensor_shape_f32(input, input.name()).ok()?[1] != 3 {
            return None;
        }
        match input.name() {
            "rgb" => Some("rgb"),
            "t42" => Some("t42"),
            _ => None,
        }
    }

    /// Resolve the actual ONNX contract lazily, independent of the file name or override.
    pub fn is_native_teeth(&mut self) -> Result<bool> {
        if !self.preset.supports_teeth_strip() {
            return Ok(false);
        }
        self.session()?;
        Ok(self.native_teeth_input().is_some())
    }

    /// Interleaved RGB8 in, unclipped HWC byte-unit residual out, before SDK guards and strength.
    pub fn infer_teeth_strip(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>> {
        check_size(width, height)?;
        let pixels = width * height;
        ensure!(rgb.len() == pixels * 3, "teeth strip RGB8 length mismatch");
        ensure!(
            self.is_native_teeth()?,
            "expected a native teeth strip model"
        );
        let input = self.runtime_input_name();
        let tensor = Array4::from_shape_fn((1, 3, height, width), |(_, c, y, x)| {
            (f32::from(rgb[(y * width + x) * 3 + c]) - 127.5) / 127.5
        });
        self.run_with_oom_fallback(
            SessionContract::Teeth,
            input,
            tensor,
            "teeth strip inference",
            |outputs| {
                ensure!(outputs.len() == 2, "expected two teeth heads");
                let a = outputs[0].try_extract_tensor::<f32>()?;
                let b = outputs[1].try_extract_tensor::<f32>()?;
                let ((mask_shape, mask), (rgb_shape, pred)) = if a.0.get(1) == Some(&1) {
                    (a, b)
                } else {
                    (b, a)
                };
                let (h, w) = (height as i64, width as i64);
                ensure!(
                    mask_shape[..] == [1, 1, h, w]
                        && rgb_shape[..] == [1, 3, h, w]
                        && mask.len() == pixels
                        && pred.len() == rgb.len()
                        && mask.iter().all(|m| m.is_finite()),
                    "invalid teeth head shape or mask values"
                );
                let mut delta = Vec::with_capacity(rgb.len());
                for (i, src) in rgb.chunks_exact(3).enumerate() {
                    let alpha = mask[i].clamp(0.0, 1.0);
                    for c in 0..3 {
                        let color = (pred[c * pixels + i] + 1.0) * 127.5;
                        delta.push((color - f32::from(src[c])) * alpha);
                    }
                }
                ensure!(
                    delta.iter().all(|v| v.is_finite()),
                    "nonfinite teeth strip delta"
                );
                Ok(delta)
            },
        )
    }
}
