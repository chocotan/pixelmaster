//! Per-face parsing for Textured, independent of the product's 22-class semantic bank.
use anyhow::{ensure, Context, Result};
use ort::{
    session::Session,
    value::{TensorElementType, ValueType},
};
use std::path::Path;

const EDGE: usize = 384;
const AREA: usize = EDGE * EDGE;

pub struct TexturedParser(Session);

impl TexturedParser {
    pub fn open(root: &Path) -> Result<Self> {
        let name = "face_parsing_17.onnx";
        let record = crate::model_manifest::find_by_filename(name)
            .context("Textured requires a registered self-trained 17-class face parser. SegNeXt22 is diagnostic only")?;
        let path = crate::model_paths::ModelCatalogSnapshot::current_runtime()?
            .verified_runtime_path(root, name)?;
        crate::model_manifest::verify_file_integrity(&record, &path)?;
        let session =
            crate::session::pm_session_cpu(path.to_str().context("invalid parser path")?)?;
        ensure!(
            session.inputs().len() == 1 && session.outputs().len() == 1,
            "invalid Textured parser arity"
        );
        for (port, name, channels) in [
            (&session.inputs()[0], "t11", 3),
            (&session.outputs()[0], "t81", 17),
        ] {
            ensure!(
                port.name() == name
                    && matches!(port.dtype(),ValueType::Tensor {ty,shape,..}
                if *ty==TensorElementType::Float32 && shape[..]==[1,channels,384,384]),
                "invalid Textured parser port {name}"
            );
        }
        Ok(Self(session))
    }

    /// Input is a roll-aligned RGB888 crop sampled at floating-point pixel centers.
    pub fn face_plane(&mut self, rgb: &[[f32; 3]]) -> Result<Vec<u8>> {
        ensure!(
            rgb.len() == AREA
                && rgb
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite() && (0.0..=255.0001).contains(x)),
            "invalid parser crop"
        );
        let input = ndarray::Array4::from_shape_fn((1, 3, EDGE, EDGE), |(_, c, y, x)| {
            (rgb[y * EDGE + x][c] - super::MEAN[c]) * [0.017124753_f32, 0.017507004, 0.017429193][c]
        });
        let value = ort::value::Value::from_array(input)
            .map_err(|e| anyhow::anyhow!("parser input: {e}"))?;
        crate::session::SessionRunExt::run_shrunk(
            &mut self.0,
            ort::inputs!["t11"=>value],
            |e| anyhow::anyhow!("Textured parser inference: {e}"),
            |outputs| {
                let (shape, data) = outputs
                    .get("t81")
                    .context("missing parser probabilities")?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("parser probabilities: {e}"))?;
                ensure!(
                    shape[..] == [1, 17, 384, 384]
                        && data.len() == 17 * AREA
                        && data.iter().all(|x| (0.0..=1.0).contains(x)),
                    "invalid 17-class probabilities"
                );
                let mut merged = vec![0u8; AREA];
                for c in [2, 6, 7, 11, 12] {
                    for (byte, &p) in merged.iter_mut().zip(&data[c * AREA..][..AREA]) {
                        *byte |= (p * 255.) as u8;
                    }
                }
                let taps = |i: usize| {
                    [
                        i.abs_diff(1),
                        i,
                        if i == EDGE - 1 { EDGE - 2 } else { i + 1 },
                    ]
                };
                let mut blurred = vec![0; AREA];
                for (i, out) in blurred.iter_mut().enumerate() {
                    let mut sum = 0u16;
                    for y in taps(i / EDGE) {
                        for x in taps(i % EDGE) {
                            sum += merged[y * EDGE + x] as u16;
                        }
                    }
                    *out = ((sum + 4) / 9) as u8;
                }
                Ok(blurred)
            },
        )
    }
}
