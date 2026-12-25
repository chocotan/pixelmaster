//! Fixed-size Qyd dual heads and the independent Wocan probability strip.
use super::{RetouchEndpointModel, RetouchPreset, SessionContract};
use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use ort::{
    session::Session,
    value::{TensorElementType, ValueType},
};

const QYD_HEIGHT: usize = 384;
const QYD_WIDTH: usize = 512;
const WOCAN_HEIGHT: usize = 128;
const WOCAN_WIDTH: usize = 384;

pub(super) fn validate_session(session: &Session, wocan: bool) -> Result<()> {
    let (input, height, width, heads): (&str, i64, i64, &[(&str, i64)]) = if wocan {
        ("t126", 128, 384, &[("t28", 1)])
    } else {
        ("t39", 384, 512, &[("t15", 1), ("t41", 3)])
    };
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == heads.len(),
        "{input} requires one RGB input and {} separate outputs",
        heads.len()
    );
    let check = |node: &ort::value::Outlet, name: &str, channels: i64| -> Result<i64> {
        ensure!(node.name() == name, "expected named tensor {name}");
        let ValueType::Tensor { ty, shape, .. } = node.dtype() else {
            anyhow::bail!("{name} must be an FP32 tensor");
        };
        ensure!(
            *ty == TensorElementType::Float32
                && shape.len() == 4
                && shape[1..] == [channels, height, width]
                && if wocan {
                    shape[0] == 1
                } else {
                    matches!(shape[0], -1 | 1 | 2)
                },
            "{name} must be FP32 [B,{channels},{height},{width}] with {}",
            if wocan { "B=1" } else { "dynamic B or B=1/2" }
        );
        Ok(shape[0])
    };
    let batch = check(&session.inputs()[0], input, 3)?;
    for &(name, channels) in heads {
        let node = session
            .outputs()
            .iter()
            .find(|out| out.name() == name)
            .with_context(|| format!("missing output {name}"))?;
        ensure!(
            check(node, name, channels)? == batch,
            "{name} batch mismatch"
        );
    }
    Ok(())
}

/// Separate, unblended Qyd heads, ordered by input crop then row-major pixel.
pub struct QydHeads {
    /// Interleaved t41 RGB in the model's [-1,1] scale, with unbounded excursions.
    /// The SDK owns conversion to RGB bytes; no clipping or color conversion occurs here.
    pub rgb: Vec<f32>,
    /// Single-channel t15 probability in [0,1].
    pub mask: Vec<f32>,
}

fn pack(rgb: &[u8], batch: usize, height: usize, width: usize) -> Array4<f32> {
    let plane = height * width;
    let mut tensor = Array4::zeros((batch, 3, height, width));
    let data = tensor.as_slice_mut().expect("owned contiguous tensor");
    for (b, crop) in rgb.chunks_exact(3 * plane).enumerate() {
        for (i, pixel) in crop.chunks_exact(3).enumerate() {
            for c in 0..3 {
                data[(b * 3 + c) * plane + i] = (pixel[c] as f32 - 127.5) * (2.0_f32 / 255.0);
            }
        }
    }
    tensor
}

fn head<'a>(
    outputs: &'a ort::session::SessionOutputs<'_>,
    name: &str,
    expected: [i64; 4],
    probability: bool,
) -> Result<&'a [f32]> {
    let (shape, data) = outputs
        .get(name)
        .with_context(|| format!("missing output {name}"))?
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{name} tensor: {e:?}"))?;
    ensure!(
        shape[..] == expected
            && data.len() == expected.iter().product::<i64>() as usize
            && data.iter().all(|v| v.is_finite()),
        "invalid {name} shape or values"
    );
    ensure!(
        !probability || data.iter().all(|v| (0.0..=1.0).contains(v)),
        "{name} probability outside [0,1]"
    );
    Ok(data)
}

impl RetouchEndpointModel {
    /// One or two concatenated upright 512x384 interleaved RGB8 crops.
    /// Alignment, padding, compositing and output byte conversion belong to the caller.
    pub fn infer_qyd(&mut self, rgb: &[u8]) -> Result<QydHeads> {
        ensure!(self.preset == RetouchPreset::EyeBag, "expected EyeBag preset");
        let crop_bytes = 3 * QYD_HEIGHT * QYD_WIDTH;
        ensure!(
            rgb.len() == crop_bytes || rgb.len() == 2 * crop_bytes,
            "Qyd requires one or two 512x384 RGB8 crops"
        );
        self.run_qyd(pack(rgb, rgb.len() / crop_bytes, QYD_HEIGHT, QYD_WIDTH))
    }

    fn run_qyd(&mut self, tensor: Array4<f32>) -> Result<QydHeads> {
        let batch = tensor.dim().0;
        self.run_with_oom_fallback(
            SessionContract::QydDualHead,
            "t39",
            tensor,
            "Qyd dual-head inference",
            |outputs| {
                ensure!(outputs.len() == 2, "invalid Qyd output count");
                let mask = head(outputs, "t15", [batch as i64, 1, 384, 512], true)?;
                let planar = head(outputs, "t41", [batch as i64, 3, 384, 512], false)?;
                let plane = QYD_HEIGHT * QYD_WIDTH;
                let mut rgb = Vec::with_capacity(planar.len());
                for crop in planar.chunks_exact(3 * plane) {
                    for i in 0..plane {
                        rgb.extend_from_slice(&[crop[i], crop[plane + i], crop[2 * plane + i]]);
                    }
                }
                Ok(QydHeads {
                    rgb,
                    mask: mask.to_vec(),
                })
            },
        )
    }

    /// One upright 384x128 interleaved RGB8 strip; returns the raw row-major t28 probability.
    pub fn infer_wocan_seg(&mut self, rgb: &[u8]) -> Result<Vec<f32>> {
        ensure!(
            self.preset == RetouchPreset::EyeAegyosalSeg,
            "expected EyeAegyosalSeg preset"
        );
        ensure!(
            rgb.len() == 3 * WOCAN_HEIGHT * WOCAN_WIDTH,
            "WocanSeg requires one 384x128 RGB8 strip"
        );
        self.run_wocan(pack(rgb, 1, WOCAN_HEIGHT, WOCAN_WIDTH))
    }

    fn run_wocan(&mut self, tensor: Array4<f32>) -> Result<Vec<f32>> {
        self.run_with_oom_fallback(
            SessionContract::WocanSeg,
            "t126",
            tensor,
            "WocanSeg inference",
            |outputs| {
                ensure!(outputs.len() == 1, "invalid WocanSeg output count");
                Ok(head(outputs, "t28", [1, 1, 128, 384], true)?.to_vec())
            },
        )
    }

    pub(super) fn prewarm_qyd_wocan(&mut self, height: usize, width: usize) -> Result<()> {
        ensure!(
            (height, width) == self.canonical_prewarm_shape(),
            "{} requires its fixed prewarm shape {:?}",
            self.preset.key(),
            self.canonical_prewarm_shape()
        );
        if self.is_shape_warmed(height, width) {
            return Ok(());
        }
        let last = self.warmed_shapes.last_inferred_shape;
        let elapsed = self.inference_ms;
        let tensor = Array4::zeros((1, 3, height, width));
        let result = if self.preset == RetouchPreset::EyeBag {
            self.run_qyd(tensor).map(|_| ())
        } else {
            self.run_wocan(tensor).map(|_| ())
        };
        self.inference_ms = elapsed;
        if result.is_err() {
            self.unload_session();
        } else {
            self.warmed_shapes.last_inferred_shape = last;
        }
        result
    }
}
