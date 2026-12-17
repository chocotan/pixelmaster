//! XSeg soft all-face mask, aligned from SCRFD five-point landmarks.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

use crate::landmark::{estimate, sample_bilinear, ARCFACE_DST};

const SIZE: u32 = 256;

pub struct XSeg {
    session: Session,
}

impl XSeg {
    pub fn new(model_path: &str) -> Result<Self> {
        Ok(Self {
            session: crate::session::pm_session(model_path)?,
        })
    }

    /// Run XSeg once, then sample its aligned soft mask onto a BiSeNet crop grid.
    pub fn gate_for_rect(
        &mut self,
        img: &image::RgbImage,
        keypoints: &[[f32; 2]; 5],
        rect: [u32; 3],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        // UniFace/DeepFaceLab's 256 alignment uses the 128-multiple ArcFace
        // convention: reference * 2 with a 16px horizontal offset.
        let dst = ARCFACE_DST.map(|point| [point[0] * 2.0 + 16.0, point[1] * 2.0]);
        let transform = estimate(keypoints, &dst);
        let mut input = Array4::<f32>::zeros((1, SIZE as usize, SIZE as usize, 3));
        for y in 0..SIZE {
            for x in 0..SIZE {
                let source = transform.inv([x as f32, y as f32]);
                let rgb = sample_bilinear(img, source[0], source[1]);
                // The released XSeg graph consumes OpenCV BGR in NHWC layout.
                input[[0, y as usize, x as usize, 0]] = rgb[2] / 255.0;
                input[[0, y as usize, x as usize, 1]] = rgb[1] / 255.0;
                input[[0, y as usize, x as usize, 2]] = rgb[0] / 255.0;
            }
        }
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let data = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![value],
            |e| anyhow::anyhow!("xseg run: {e:?}"),
            |outputs| {
                let (_, value) = outputs.iter().next().context("xseg has no output")?;
                let (shape, data) = value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let dims: Vec<usize> = shape.iter().map(|dim| *dim as usize).collect();
                anyhow::ensure!(
                    dims.len() == 4 && dims[1] == SIZE as usize && dims[2] == SIZE as usize,
                    "unexpected xseg output {dims:?}"
                );
                Ok(data.to_vec())
            },
        )?;
        let sample = |x: f32, y: f32| {
            if x < 0.0 || y < 0.0 || x > (SIZE - 1) as f32 || y > (SIZE - 1) as f32 {
                return 0.0;
            }
            let x0 = x.floor() as usize;
            let y0 = y.floor() as usize;
            let x1 = (x0 + 1).min(SIZE as usize - 1);
            let y1 = (y0 + 1).min(SIZE as usize - 1);
            let tx = x - x0 as f32;
            let ty = y - y0 as f32;
            let at = |xx: usize, yy: usize| data[yy * SIZE as usize + xx];
            let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
            let bottom = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
            top * (1.0 - ty) + bottom * ty
        };
        let [x0, y0, side] = rect;
        let mut gate = vec![0u8; width as usize * height as usize];
        for y in 0..height {
            for x in 0..width {
                let source = [
                    x0 as f32 + (x as f32 + 0.5) * side as f32 / width as f32,
                    y0 as f32 + (y as f32 + 0.5) * side as f32 / height as f32,
                ];
                let aligned = transform.fwd(source);
                gate[(y * width + x) as usize] =
                    (sample(aligned[0], aligned[1]).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        Ok(gate)
    }
}
