//! 106-point facial landmarks (insightface landmark_106 / 2d106det).
//! Pipeline: 1.5x SCRFD bbox crop -> 192x192 raw RGB -> ONNX ->
//! 106x2 in [-1,1] -> source pixels. The shipped graph normalizes RGB internally.

use anyhow::Result;
use ndarray::Array4;
use ort::session::Session;

const SIZE: u32 = 192;

// InsightFace2D106 topology, also documented by DeepFaceLive's 106-to-68 mapping.
pub(crate) const OUTLINE: std::ops::Range<usize> = 0..33;
pub(crate) const LEFT_EYE: std::ops::Range<usize> = 33..43;
pub(crate) const MOUTH: std::ops::Range<usize> = 52..72;
pub(crate) const NOSE: std::ops::Range<usize> = 72..87;
pub(crate) const RIGHT_EYE: std::ops::Range<usize> = 87..97;

/// arcface reference 5-kps template (112x112) — same reference insightface uses.
pub(crate) const ARCFACE_DST: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Similarity transform params: dst = w * src + t, w = a + bi (complex).
pub(crate) struct Sim {
    a: f32,
    b: f32,
    tx: f32,
    ty: f32,
}

impl Sim {
    pub(crate) fn inv(&self, p: [f32; 2]) -> [f32; 2] {
        // w^-1 = conj(w)/|w|^2 ; t' = -w^-1 t
        let d = (self.a * self.a + self.b * self.b).max(1e-12);
        let ia = self.a / d;
        let ib = -self.b / d;
        let q = [p[0] - self.tx, p[1] - self.ty];
        [ia * q[0] - ib * q[1], ib * q[0] + ia * q[1]]
    }
    pub(crate) fn fwd(&self, p: [f32; 2]) -> [f32; 2] {
        [
            self.a * p[0] - self.b * p[1] + self.tx,
            self.b * p[0] + self.a * p[1] + self.ty,
        ]
    }
}

/// Umeyama similarity estimate src -> dst (no reflection).
pub(crate) fn estimate(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> Sim {
    let mean = |pts: &[[f32; 2]; 5]| {
        let mut m = [0.0f32; 2];
        for p in pts {
            m[0] += p[0] / 5.0;
            m[1] += p[1] / 5.0;
        }
        m
    };
    let ms = mean(src);
    let md = mean(dst);
    let (mut re, mut im, mut denom) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..5 {
        let sx = src[i][0] - ms[0];
        let sy = src[i][1] - ms[1];
        let dx = dst[i][0] - md[0];
        let dy = dst[i][1] - md[1];
        // z_dst * conj(z_src) = (dx+idy)(sx-isy)
        re += dx * sx + dy * sy;
        im += dy * sx - dx * sy;
        denom += sx * sx + sy * sy;
    }
    let a = re / denom.max(1e-12);
    let b = im / denom.max(1e-12);
    Sim {
        a,
        b,
        tx: md[0] - (a * ms[0] - b * ms[1]),
        ty: md[1] - (b * ms[0] + a * ms[1]),
    }
}

pub(crate) fn sample_bilinear(img: &image::RgbImage, x: f32, y: f32) -> [f32; 3] {
    let x0 = x.floor().max(0.0) as u32;
    let y0 = y.floor().max(0.0) as u32;
    let x1 = (x0 + 1).min(img.width() - 1);
    let y1 = (y0 + 1).min(img.height() - 1);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);
    let p = |xx: u32, yy: u32| {
        img.get_pixel(xx.min(img.width() - 1), yy.min(img.height() - 1))
            .0
    };
    let [p00, p10, p01, p11] = [p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1)];
    let mut out = [0.0f32; 3];
    for (c, value) in out.iter_mut().enumerate() {
        *value = p00[c] as f32 * (1.0 - fx) * (1.0 - fy)
            + p10[c] as f32 * fx * (1.0 - fy)
            + p01[c] as f32 * (1.0 - fx) * fy
            + p11[c] as f32 * fx * fy;
    }
    out
}

pub struct Landmark106 {
    session: Session,
}

impl Landmark106 {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Ok(Self { session })
    }

    /// Infer 106 landmarks in `img` pixel coordinates from its SCRFD bbox.
    pub fn infer(&mut self, img: &image::RgbImage, bbox: &[f32; 4]) -> Result<Vec<[f32; 2]>> {
        let (input, m) = prepare_input(img, bbox)?;
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|e| anyhow::anyhow!("landmark run: {e:?}"))?;
        let (_, value) = outputs.iter().next().context("no output")?;
        let (_, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        anyhow::ensure!(
            data.len() == 212 && data.iter().all(|value| value.is_finite()),
            "unexpected landmark output {}",
            data.len()
        );
        let mut out = Vec::with_capacity(106);
        for i in 0..106 {
            let lx = (data[i * 2] + 1.0) * (SIZE as f32 / 2.0);
            let ly = (data[i * 2 + 1] + 1.0) * (SIZE as f32 / 2.0);
            out.push(m.inv([lx, ly]));
        }
        Ok(out)
    }
}

impl crate::tensor_boundary::PreparedModelExecutor for Landmark106 {
    fn model(&self) -> pm_render_contract::TensorModel {
        pm_render_contract::TensorModel::Landmark
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<pm_render_contract::SealedTensorBundle> {
        crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            pm_render_contract::TensorModel::Landmark,
            prepared,
        )
    }
}

fn prepare_input(img: &image::RgbImage, bbox: &[f32; 4]) -> Result<(Array4<f32>, Sim)> {
    anyhow::ensure!(img.width() > 0 && img.height() > 0 && bbox.iter().all(|v| v.is_finite())
        && bbox[2] > bbox[0] && bbox[3] > bbox[1], "invalid landmark image or face box");
    let scale = SIZE as f32 / ((bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) * 1.5);
    let m = Sim { a: scale, b: 0.0,
        tx: SIZE as f32 * 0.5 - (bbox[0] + bbox[2]) * 0.5 * scale,
        ty: SIZE as f32 * 0.5 - (bbox[1] + bbox[3]) * 0.5 * scale };
    let mut input = Array4::<f32>::zeros((1, 3, SIZE as usize, SIZE as usize));
    for y in 0..SIZE {
        for x in 0..SIZE {
            let [sx, sy] = m.inv([x as f32, y as f32]);
            let ix = sx.floor() as i32;
            let iy = sy.floor() as i32;
            let tx = sx - sx.floor();
            let ty = sy - sy.floor();
            let at = |xx: i32, yy: i32, channel: usize| {
                if xx < 0 || yy < 0 || xx >= img.width() as i32 || yy >= img.height() as i32 {
                    0.0
                } else { img.get_pixel(xx as u32, yy as u32)[channel] as f32 }
            };
            for channel in 0..3 {
                let top = at(ix, iy, channel) * (1.0 - tx) + at(ix + 1, iy, channel) * tx;
                let bottom = at(ix, iy + 1, channel) * (1.0 - tx) + at(ix + 1, iy + 1, channel) * tx;
                // landmark_2d106.onnx starts with Sub(127.5), Mul(1/128).
                input[[0, channel, y as usize, x as usize]] = top * (1.0 - ty) + bottom * ty;
            }
        }
    }
    Ok((input, m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbox_crop_keeps_raw_rgb_and_maps_model_center_to_face_center() {
        let image = image::RgbImage::from_fn(256, 256, |x, y| image::Rgb([x as u8, y as u8, 200]));
        let (input, transform) = prepare_input(&image, &[64.0, 48.0, 192.0, 176.0]).unwrap();
        assert_eq!(transform.inv([96.0, 96.0]), [128.0, 112.0]);
        assert_eq!(transform.inv([0.0, 0.0]), [32.0, 16.0]);
        assert_eq!(input[[0, 0, 96, 96]], 128.0);
        assert_eq!(input[[0, 1, 96, 96]], 112.0);
        assert_eq!(input[[0, 2, 96, 96]], 200.0);
        assert_eq!(transform.inv([32.0, 32.0]), [64.0, 48.0]);
        let (edge, _) = prepare_input(&image, &[0.0, 0.0, 128.0, 128.0]).unwrap();
        assert_eq!(edge[[0, 2, 0, 0]], 0.0, "crop outside image uses black border");
        assert_eq!(edge[[0, 2, 32, 32]], 200.0);
        assert!(prepare_input(&image, &[0.0, 0.0, 0.0, 128.0]).is_err());
        assert!(prepare_input(&image, &[f32::NAN, 0.0, 128.0, 128.0]).is_err());
    }
}

use anyhow::Context;
