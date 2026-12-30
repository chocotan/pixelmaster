use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, ValueType},
};
use serde::{de::DeserializeOwned, Deserialize};
use sha2::{Digest, Sha256};

use super::{INPUT_H, INPUT_W, MEAN, STD};

pub const PAD_RGB: [u8; 3] = [124, 116, 104];
pub const OUTPUT_HW: [u32; 2] = [512, 384];

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Calibration {
    pub a: [f32; 4],
    pub b: [f32; 4],
}

impl Calibration {
    pub(super) fn probability(self, task: usize, logit: f32) -> Result<f32> {
        let z = self.a[task] * logit + self.b[task];
        ensure!(z.is_finite(), "body v5 calibrated logit is not finite");
        let e = (-z.abs()).exp();
        Ok(if z >= 0.0 {
            1.0 / (1.0 + e)
        } else {
            e / (1.0 + e)
        })
    }
}

pub(super) fn read_contract(session: &Session) -> Result<Calibration> {
    let metadata = session
        .metadata()
        .map_err(|e| anyhow::anyhow!("body v5 metadata: {e:?}"))?;
    let read = |key: &str| -> Result<serde_json::Value> {
        let text = metadata
            .custom(key)
            .with_context(|| format!("body v5 metadata missing {key}"))?;
        serde_json::from_str(&text).with_context(|| format!("body v5 metadata {key} must be JSON"))
    };
    fn decode<T: DeserializeOwned>(value: serde_json::Value) -> Result<T> {
        serde_json::from_value(value).context("invalid body v5 metadata value")
    }
    for (key, expected) in [
        ("schema_version", "retouch-mask-v1"),
        ("layout", "NCHW"),
        ("dtype", "float32"),
        ("rgb_order", "RGB"),
        ("finalization", "inverse_warp_logits->sigmoid/Platt->owned_face_neck->Person_projection; calibration not baked into logits"),
    ] {
        ensure!(decode::<String>(read(key)?)? == expected, "body v5 metadata {key} mismatch");
    }
    ensure!(
        decode::<[u32; 2]>(read("input_hw")?)? == [INPUT_H, INPUT_W],
        "body v5 input_hw mismatch"
    );
    ensure!(
        decode::<[u32; 2]>(read("output_hw")?)? == OUTPUT_HW,
        "body v5 output_hw mismatch"
    );
    ensure!(
        decode::<[f32; 3]>(read("mean")?)? == MEAN,
        "body v5 mean mismatch"
    );
    ensure!(
        decode::<[f32; 3]>(read("std")?)? == STD,
        "body v5 std mismatch"
    );
    ensure!(
        decode::<[u8; 3]>(read("pad_rgb_u8")?)? == PAD_RGB,
        "body v5 padding mismatch"
    );
    ensure!(
        decode::<[String; 4]>(read("task_order")?)? == ["BodySkin", "Clothes", "Hair", "Person"],
        "body v5 task order mismatch"
    );
    let expected = BTreeMap::from([
        (
            "goliath29".to_string(),
            format!(
                "{:x}",
                Sha256::digest(include_bytes!(
                    "../../../../ml/config/body_parsing/goliath29_v1.json"
                ))
            ),
        ),
        (
            "retouch_mask".to_string(),
            format!(
                "{:x}",
                Sha256::digest(include_bytes!(
                    "../../../../ml/config/body_parsing/retouch_mask_v1.json"
                ))
            ),
        ),
    ]);
    ensure!(
        decode::<BTreeMap<String, String>>(read("contract_sha256")?)? == expected,
        "body v5 semantic contract hashes mismatch"
    );
    for key in [
        "checkpoint_sha256",
        "training_manifest_sha256",
        "geometry_sha256",
        "calibration_sha256",
    ] {
        let digest: String = decode(read(key)?)?;
        ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "body v5 metadata {key} is not a SHA-256 digest"
        );
    }
    if metadata
        .custom("strict_fp32_required")
        .is_some_and(|s| !s.is_empty())
    {
        ensure!(
            decode::<bool>(read("strict_fp32_required")?)?,
            "body v5 strict_fp32_required must be true"
        );
    }
    if metadata.custom("geometry").is_some_and(|s| !s.is_empty()) {
        let geometry: BTreeMap<String, serde_json::Value> = decode(read("geometry")?)?;
        ensure!(
            geometry.get("resize_kernel").and_then(|v| v.as_str()) == Some("linear")
                && geometry.get("input_hw") == Some(&serde_json::json!([INPUT_H, INPUT_W]))
                && geometry
                    .get("version")
                    .and_then(|v| v.as_str())
                    .is_some_and(|v| !v.is_empty()),
            "body v5 geometry metadata mismatch"
        );
        let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&geometry)?));
        ensure!(
            decode::<String>(read("geometry_sha256")?)? == digest,
            "body v5 geometry digest mismatch"
        );
    }
    let calibration: Calibration = decode(read("calibration")?)?;
    ensure!(
        calibration.a.iter().all(|a| a.is_finite() && *a > 0.0)
            && calibration.b.iter().all(|b| b.is_finite()),
        "body v5 requires four finite positive-slope Platt parameters"
    );
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 2,
        "body v5 requires one input and two outputs"
    );
    let check = |outlet: &ort::value::Outlet, name: &str, expected: &[i64]| -> Result<()> {
        ensure!(
            outlet.name() == name,
            "body v5 tensor name mismatch: expected {name}"
        );
        ensure!(
            matches!(outlet.dtype(), ValueType::Tensor { ty, shape, .. } if *ty == TensorElementType::Float32 && shape.iter().copied().eq(expected.iter().copied())),
            "body v5 {name} must be fixed-shape F32 {expected:?}"
        );
        Ok(())
    };
    check(&session.inputs()[0], "rgb", &[1, 3, INPUT_H as i64, INPUT_W as i64])?;
    check(&session.outputs()[0], "semantic_logits", &[1, 29, OUTPUT_HW[0] as i64, OUTPUT_HW[1] as i64])?;
    check(&session.outputs()[1], "task_logits", &[1, 4, OUTPUT_HW[0] as i64, OUTPUT_HW[1] as i64])?;
    Ok(calibration)
}

#[derive(Debug, Clone, Copy)]
pub struct CropGeometry {
    pub resized_hw: [u32; 2],
    pub pad_ltrb: [u32; 4],
}

impl CropGeometry {
    pub fn new(width: u32, height: u32) -> Result<Self> {
        ensure!(width > 0 && height > 0, "body v5 crop must be nonempty");
        let scale = (INPUT_W as f64 / width as f64).min(INPUT_H as f64 / height as f64);
        let rw = ((width as f64 * scale + 0.5).floor() as u32).clamp(1, INPUT_W);
        let rh = ((height as f64 * scale + 0.5).floor() as u32).clamp(1, INPUT_H);
        let (pw, ph) = (INPUT_W - rw, INPUT_H - rh);
        let result = Self {
            resized_hw: [rh, rw],
            pad_ltrb: [pw / 2, ph / 2, pw - pw / 2, ph - ph / 2],
        };
        result.output_axis(0, 1, OUTPUT_HW[1], false)?;
        result.output_axis(0, 1, OUTPUT_HW[0], true)?;
        Ok(result)
    }

    /// Clamp both interpolation taps to output centers inside the unpadded rect.
    pub(super) fn output_axis(
        self,
        pixel: u32,
        destination: u32,
        output: u32,
        vertical: bool,
    ) -> Result<(usize, usize, f32)> {
        let (input, resized, pad) = if vertical {
            (INPUT_H, self.resized_hw[0], self.pad_ltrb[1])
        } else {
            (INPUT_W, self.resized_hw[1], self.pad_ltrb[0])
        };
        ensure!(
            destination > 0 && output > 0,
            "body v5 inverse extent must be positive"
        );
        let lo = ((pad as f64 * output as f64 / input as f64 - 0.5).ceil() as i64).max(0);
        let hi = (((pad + resized) as f64 * output as f64 / input as f64 - 0.5).ceil() as i64 - 1)
            .min(output as i64 - 1);
        ensure!(
            lo <= hi,
            "body v5 has no valid output center; use a whole-image ROI or higher output resolution"
        );
        let scale = resized as f32 / destination as f32;
        let q = (((pixel as f32 + 0.5) * scale + pad as f32) * (output as f32 / input as f32)
            - 0.5)
            .clamp(lo as f32, hi as f32);
        let first = q.floor() as usize;
        Ok((first, (first + 1).min(hi as usize), q - first as f32))
    }
}

pub(super) fn bilinear(
    data: &[f32],
    width: usize,
    plane: usize,
    channel: usize,
    x: (usize, usize, f32),
    y: (usize, usize, f32),
) -> f32 {
    let at = |xx, yy| data[channel * plane + yy * width + xx];
    let top = at(x.0, y.0) + (at(x.1, y.0) - at(x.0, y.0)) * x.2;
    let bottom = at(x.0, y.1) + (at(x.1, y.1) - at(x.0, y.1)) * x.2;
    top + (bottom - top) * y.2
}
