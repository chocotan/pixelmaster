//! BiSeNet face parsing (CelebAMask-HQ 19 classes, yakhyo/face-parsing resnet18).
//! Per-face crop -> 512x512 -> class map; caller composites into a full-image
//! mask texture. Classes used: 1=skin, 4/5=eyes, 10=nose, 11=mouth interior,
//! 12/13=lips, 17=hair.

use anyhow::Result;
use ndarray::Array4;
use ort::session::Session;

pub const CLS_SKIN: u8 = 1;
pub const CLS_BROW_L: u8 = 2;
pub const CLS_BROW_R: u8 = 3;
pub const CLS_EYE_L: u8 = 4;
pub const CLS_EYE_R: u8 = 5;
pub const CLS_NOSE: u8 = 10;
pub const CLS_TEETH: u8 = 11; // mouth interior (teeth/tongue)
pub const CLS_LIP_U: u8 = 12;
pub const CLS_LIP_L: u8 = 13;
pub const CLS_HAIR: u8 = 17;

const SIZE: u32 = 512;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct FaceParser {
    session: Session,
}

pub struct FaceMask {
    /// crop rect in the analysis image (x, y, size) — square
    pub rect: [u32; 3],
    /// 512x512 class ids
    pub classes: Vec<u8>,
}

impl FaceParser {
    pub fn new(model_path: &str) -> Result<Self> {
        let builder = Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let session = builder
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("load face-parsing model {model_path}: {e:?}"))?;
        Ok(Self { session })
    }

    /// Parse one face. bbox in image pixels.
    pub fn parse(&mut self, img: &image::RgbImage, bbox: &[f32; 4]) -> Result<FaceMask> {
        let (iw, ih) = (img.width(), img.height());
        let bw = bbox[2] - bbox[0];
        let bh = bbox[3] - bbox[1];
        let side = (bw.max(bh) * 1.6) as u32;
        let cx = (bbox[0] + bbox[2]) / 2.0;
        let cy = (bbox[1] + bbox[3]) / 2.0;
        let x0 = (cx - side as f32 / 2.0).max(0.0) as u32;
        let y0 = (cy - side as f32 / 2.0).max(0.0) as u32;
        let side = side.min(iw - x0).min(ih - y0).max(8);

        let crop = image::imageops::crop_imm(img, x0, y0, side, side).to_image();
        let resized =
            image::imageops::resize(&crop, SIZE, SIZE, image::imageops::FilterType::Triangle);

        let mut input = Array4::<f32>::zeros((1, 3, SIZE as usize, SIZE as usize));
        for y in 0..SIZE {
            for x in 0..SIZE {
                let p = resized.get_pixel(x, y).0;
                for ch in 0..3 {
                    input[[0, ch, y as usize, x as usize]] =
                        (p[ch] as f32 / 255.0 - MEAN[ch]) / STD[ch];
                }
            }
        }
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|e| anyhow::anyhow!("parse run: {e:?}"))?;
        let (_, value) = outputs.iter().next().context("no output")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        // expect [1, 19, 512, 512]
        anyhow::ensure!(
            dims.len() == 4 && dims[1] >= 13,
            "unexpected parsing output {dims:?}"
        );
        let (nc, sh, sw) = (dims[1], dims[2], dims[3]);
        let mut classes = vec![0u8; sh * sw];
        for i in 0..sh * sw {
            let mut best = 0usize;
            let mut best_v = f32::MIN;
            for c in 0..nc {
                let v = data[c * sh * sw + i];
                if v > best_v {
                    best_v = v;
                    best = c;
                }
            }
            classes[i] = best as u8;
        }
        Ok(FaceMask {
            rect: [x0, y0, side],
            classes,
        })
    }
}

impl crate::tensor_boundary::PreparedModelExecutor for FaceParser {
    fn model(&self) -> pm_render_contract::TensorModel {
        pm_render_contract::TensorModel::FaceParser
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<pm_render_contract::SealedTensorBundle> {
        crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            pm_render_contract::TensorModel::FaceParser,
            prepared,
        )
    }
}

use anyhow::Context;
