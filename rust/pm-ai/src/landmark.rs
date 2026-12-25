//! 106-point facial landmarks (insightface landmark_106 / 2d106det).
//! Pipeline: 1.5x SCRFD bbox crop -> 192x192 raw RGB -> ONNX ->
//! 106x2 in [-1,1] -> source pixels. The shipped graph normalizes RGB internally.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

use crate::anatomy::{lm106, lm194};

const SIZE: u32 = 192;
const EXT52_SIZE: u32 = 128;
const STAGE1_BBOX_SCALE: f32 = 1.48;
const STAGE1_MIN_BASE_SIDE: f32 = 8.0;
const LM106_BBOX_SCALE: f32 = 1.5;
const POSE_EULER_CLAMP_DEG: f32 = 90.0;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Exact 33-point jawline contour template in `128x128` normalized coordinates.
const EXT_TARGET_33: [[f64; 2]; lm194::JAW_CONTOUR_COUNT] = [
    [34.023041, 65.647354],
    [34.208061, 69.642899],
    [34.305069, 73.635300],
    [34.434853, 77.630623],
    [34.805428, 81.631516],
    [35.516388, 85.582306],
    [36.591240, 89.439621],
    [38.084366, 93.141983],
    [39.999321, 96.634003],
    [42.269722, 99.889366],
    [44.823410, 102.924408],
    [47.610008, 105.753052],
    [50.521919, 108.416794],
    [53.497128, 110.943405],
    [56.643589, 113.149384],
    [60.171165, 114.671249],
    [64.000015, 115.199997],
    [67.828865, 114.671371],
    [71.356400, 113.149414],
    [74.502953, 110.943367],
    [77.478043, 108.416916],
    [80.390015, 105.752998],
    [83.176552, 102.924377],
    [85.730392, 99.889374],
    [88.000679, 96.633926],
    [89.915833, 93.142120],
    [91.408768, 89.439674],
    [92.483749, 85.582352],
    [93.194450, 81.631546],
    [93.565338, 77.630615],
    [93.695068, 73.635284],
    [93.792091, 69.642876],
    [93.976898, 65.647331],
];

// InsightFace2D106 topology, re-exported from `crate::anatomy::lm106`.
pub(crate) const LEFT_EYE: std::ops::Range<usize> = lm106::LEFT_EYE;
pub(crate) const MOUTH: std::ops::Range<usize> = lm106::MOUTH;
pub(crate) const RIGHT_EYE: std::ops::Range<usize> = lm106::RIGHT_EYE;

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
}

pub struct Landmark106 {
    session: Session,
}

impl Landmark106 {
    pub(crate) fn from_session(session: Session) -> Self { Self { session } }

    pub(crate) fn session(&self) -> &Session { &self.session }

    pub fn new(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session(model_path)?;
        Ok(Self { session })
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        let session = crate::session::pm_session_cpu(model_path)?;
        Ok(Self { session })
    }

    /// Infer 106 landmarks in `img` pixel coordinates from its SCRFD bbox.
    pub fn infer(&mut self, img: &image::RgbImage, bbox: &[f32; 4]) -> Result<Vec<[f32; 2]>> {
        let (input, m) = prepare_input(img, bbox)?;
        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs![value],
            |e| anyhow::anyhow!("landmark run: {e:?}"),
            |outputs| {
                let (_, value) = outputs.iter().next().context("no output")?;
                let (_, data) = value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                anyhow::ensure!(
                    data.len() == lm106::FLAT_FLOATS && data.iter().all(|value| value.is_finite()),
                    "unexpected landmark output {}",
                    data.len()
                );
                let mut out = Vec::with_capacity(lm106::COUNT);
                for i in 0..lm106::COUNT {
                    let lx = (data[i * 2] + 1.0) * (SIZE as f32 / 2.0);
                    let ly = (data[i * 2 + 1] + 1.0) * (SIZE as f32 / 2.0);
                    out.push(m.inv([lx, ly]));
                }
                Ok(out)
            },
        )
    }
}

/// 2-stage 194-point facial & cranial landmark detector + per-point visibility + 3D Euler pose.
#[derive(Debug, Clone)]
pub struct Landmark194Output {
    pub landmarks_194: Vec<[f32; 2]>,
    pub visibility_142: Vec<f32>,
    pub pose_euler: [f32; 3],
}

pub struct Landmark194 {
    stage1: Session,
    stage2: Session,
}

impl Landmark194 {
    pub fn new(stage1_path: &str, stage2_path: &str) -> Result<Self> {
        let stage1 = crate::session::pm_session(stage1_path)?;
        let stage2 = crate::session::pm_session(stage2_path)?;
        Ok(Self { stage1, stage2 })
    }

    pub fn new_cpu(stage1_path: &str, stage2_path: &str) -> Result<Self> {
        let stage1 = crate::session::pm_session_cpu(stage1_path)?;
        let stage2 = crate::session::pm_session_cpu(stage2_path)?;
        Ok(Self { stage1, stage2 })
    }

    /// Infer 194 landmarks (`142 primary + 52 forehead/temple extension`), visibility, and pose.
    pub fn infer(&mut self, img: &image::RgbImage, bbox: &[f32; 4]) -> Result<Landmark194Output> {
        Self::infer_sessions(&mut self.stage1, &mut self.stage2, img, bbox)
    }

    pub(crate) fn infer_sessions(stage1: &mut Session, stage2: &mut Session, img: &image::RgbImage, bbox: &[f32; 4]) -> Result<Landmark194Output> {
        let (x1, sim1) = prepare_stage1_input(img, bbox)?;
        let val1 = ort::value::Value::from_array(x1).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let (coords142, vis_raw, pose_raw) = crate::session::SessionRunExt::run_shrunk(
            stage1,
            ort::inputs![val1],
            |e| anyhow::anyhow!("landmark142 run: {e:?}"),
            |out1| {
                let coords142 = extract_f32_vec(out1, "landmarks_142", 0)?;
                anyhow::ensure!(
                    coords142.len() == lm194::FLAT_142 && coords142.iter().all(|v| v.is_finite()),
                    "unexpected landmarks_142 len {}",
                    coords142.len()
                );

                let vis_raw = extract_f32_vec(out1, "visibility_142", 1)?;
                anyhow::ensure!(
                    vis_raw.len() == lm194::BASE_142 && vis_raw.iter().all(|v| v.is_finite()),
                    "unexpected visibility_142 len {}",
                    vis_raw.len()
                );

                let pose_raw = extract_f32_vec(out1, "pose_euler", 2)?;
                anyhow::ensure!(
                    pose_raw.len() == lm194::POSE_EULER_LEN && pose_raw.iter().all(|v| v.is_finite()),
                    "unexpected pose_euler len {}",
                    pose_raw.len()
                );
                Ok((coords142, vis_raw, pose_raw))
            },
        )?;

        let mut pts142 = Vec::with_capacity(lm194::BASE_142);
        for i in 0..lm194::BASE_142 {
            let lx = coords142[i * 2] * SIZE as f32;
            let ly = coords142[i * 2 + 1] * SIZE as f32;
            pts142.push(sim1.inv([lx, ly]));
        }
        let visibility_142: Vec<f32> = vis_raw.iter().map(|v| v.clamp(0.0, 1.0)).collect();
        let pose_euler = [
            pose_raw[0].clamp(-POSE_EULER_CLAMP_DEG, POSE_EULER_CLAMP_DEG),
            pose_raw[1].clamp(-POSE_EULER_CLAMP_DEG, POSE_EULER_CLAMP_DEG),
            pose_raw[2].clamp(-POSE_EULER_CLAMP_DEG, POSE_EULER_CLAMP_DEG),
        ];

        let sim2 = fit_umeyama_33(&pts142[lm194::JAW])
            .context("degenerate 33-point contour for Umeyama ext52 stage")?;
        let x2 = sample_bilinear_rgb(img, EXT52_SIZE, |ox, oy| sim2.inv([ox, oy]), true);
        let val2 = ort::value::Value::from_array(x2).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let ext_raw = crate::session::SessionRunExt::run_shrunk(
            stage2,
            ort::inputs![val2],
            |e| anyhow::anyhow!("landmark_ext52 run: {e:?}"),
            |out2| {
                let ext_raw = extract_f32_vec(out2, "landmarks_ext52", 0)?;
                anyhow::ensure!(
                    ext_raw.len() == lm194::FLAT_52 && ext_raw.iter().all(|v| v.is_finite()),
                    "unexpected landmarks_ext52 len {}",
                    ext_raw.len()
                );
                Ok(ext_raw)
            },
        )?;

        let mut landmarks_194 = Vec::with_capacity(lm194::TOTAL);
        landmarks_194.extend_from_slice(&pts142);
        for i in 0..lm194::EXTRA_52 {
            landmarks_194.push(sim2.inv([ext_raw[i * 2], ext_raw[i * 2 + 1]]));
        }

        Ok(Landmark194Output {
            landmarks_194,
            visibility_142,
            pose_euler,
        })
    }
}

fn extract_f32_vec(
    outputs: &ort::session::SessionOutputs<'_>,
    name: &str,
    fallback_idx: usize,
) -> Result<Vec<f32>> {
    if let Some(val) = outputs.get(name) {
        let (_, data) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        return Ok(data.to_vec());
    }
    let (_, val) = outputs
        .iter()
        .nth(fallback_idx)
        .with_context(|| format!("missing output {name} (#{fallback_idx})"))?;
    let (_, data) = val
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(data.to_vec())
}

#[derive(Debug, Clone, Copy)]
struct UmeyamaSim {
    a: f64,
    b: f64,
    tx: f64,
    ty: f64,
}

impl UmeyamaSim {
    #[inline]
    fn inv(&self, p: [f32; 2]) -> [f32; 2] {
        let det = (self.a * self.a + self.b * self.b).max(1e-12);
        let dx = p[0] as f64 - self.tx;
        let dy = p[1] as f64 - self.ty;
        [
            ((self.a * dx + self.b * dy) / det) as f32,
            ((-self.b * dx + self.a * dy) / det) as f32,
        ]
    }
}

fn fit_umeyama_33(src33: &[[f32; 2]]) -> Option<UmeyamaSim> {
    if src33.len() != lm194::JAW_CONTOUR_COUNT || src33.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let mut pmx = 0.0f64;
    let mut pmy = 0.0f64;
    let mut qmx = 0.0f64;
    let mut qmy = 0.0f64;
    for (s, q) in src33.iter().zip(EXT_TARGET_33.iter()) {
        pmx += s[0] as f64;
        pmy += s[1] as f64;
        qmx += q[0];
        qmy += q[1];
    }
    let count = lm194::JAW_CONTOUR_COUNT as f64;
    pmx /= count;
    pmy /= count;
    qmx /= count;
    qmy /= count;

    let mut var = 0.0f64;
    let mut num_a = 0.0f64;
    let mut num_b = 0.0f64;
    for (s, q) in src33.iter().zip(EXT_TARGET_33.iter()) {
        let x = s[0] as f64 - pmx;
        let y = s[1] as f64 - pmy;
        let u = q[0] - qmx;
        let v = q[1] - qmy;
        var += x * x + y * y;
        num_a += x * u + y * v;
        num_b += x * v - y * u;
    }
    if var <= 1e-6 || !var.is_finite() {
        return None;
    }
    let a = num_a / var;
    let b = num_b / var;
    if !(a * a + b * b).is_finite() || a * a + b * b < 1e-12 {
        return None;
    }
    Some(UmeyamaSim {
        a,
        b,
        tx: qmx - a * pmx + b * pmy,
        ty: qmy - b * pmx - a * pmy,
    })
}

fn sample_bilinear_rgb(
    img: &image::RgbImage,
    side: u32,
    inv_fn: impl Fn(f32, f32) -> [f32; 2],
    imagenet: bool,
) -> Array4<f32> {
    let mut input = Array4::<f32>::zeros((1, 3, side as usize, side as usize));
    let w = img.width() as i32;
    let h = img.height() as i32;
    let at = |xx: i32, yy: i32, channel: usize| -> f32 {
        if xx < 0 || yy < 0 || xx >= w || yy >= h {
            0.0
        } else {
            img.get_pixel(xx as u32, yy as u32)[channel] as f32
        }
    };
    for y in 0..side {
        for x in 0..side {
            let [sx, sy] = inv_fn(x as f32, y as f32);
            let fx = sx.floor();
            let fy = sy.floor();
            let ix = fx as i32;
            let iy = fy as i32;
            let tx = sx - fx;
            let ty = sy - fy;
            for channel in 0..3 {
                let top = at(ix, iy, channel) * (1.0 - tx) + at(ix + 1, iy, channel) * tx;
                let bottom =
                    at(ix, iy + 1, channel) * (1.0 - tx) + at(ix + 1, iy + 1, channel) * tx;
                let rgb = top * (1.0 - ty) + bottom * ty;
                input[[0, channel, y as usize, x as usize]] = if imagenet {
                    (rgb / 255.0 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]
                } else {
                    rgb
                };
            }
        }
    }
    input
}

fn prepare_stage1_input(img: &image::RgbImage, bbox: &[f32; 4]) -> Result<(Array4<f32>, Sim)> {
    anyhow::ensure!(
        img.width() > 0
            && img.height() > 0
            && bbox.iter().all(|v| v.is_finite())
            && bbox[2] > bbox[0]
            && bbox[3] > bbox[1],
        "invalid landmark142 image or face box"
    );
    let bw = bbox[2] - bbox[0];
    let bh = bbox[3] - bbox[1];
    let cx = (bbox[0] + bbox[2]) * 0.5;
    let cy = (bbox[1] + bbox[3]) * 0.5;
    let base_side = (bw.max(bh) * STAGE1_BBOX_SCALE).max(STAGE1_MIN_BASE_SIDE);
    let scale = SIZE as f32 / base_side;
    let m = Sim {
        a: scale,
        b: 0.0,
        tx: SIZE as f32 * 0.5 - cx * scale,
        ty: SIZE as f32 * 0.5 - cy * scale,
    };
    let input = sample_bilinear_rgb(img, SIZE, |x, y| m.inv([x, y]), true);
    Ok((input, m))
}

mod executor;

fn prepare_input(img: &image::RgbImage, bbox: &[f32; 4]) -> Result<(Array4<f32>, Sim)> {
    anyhow::ensure!(img.width() > 0 && img.height() > 0 && bbox.iter().all(|v| v.is_finite())
        && bbox[2] > bbox[0] && bbox[3] > bbox[1], "invalid landmark image or face box");
    let scale = SIZE as f32 / ((bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) * LM106_BBOX_SCALE);
    let m = Sim { a: scale, b: 0.0,
        tx: SIZE as f32 * 0.5 - (bbox[0] + bbox[2]) * 0.5 * scale,
        ty: SIZE as f32 * 0.5 - (bbox[1] + bbox[3]) * 0.5 * scale };
    // landmark_2d106.onnx starts with Sub(127.5), Mul(1/128).
    let input = sample_bilinear_rgb(img, SIZE, |x, y| m.inv([x, y]), false);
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

    #[test]
    fn stage1_and_umeyama_33_match_194_landmark_contract() {
        let image = image::RgbImage::from_fn(256, 256, |_, _| image::Rgb([128, 64, 32]));
        let (inp, sim1) = prepare_stage1_input(&image, &[64.0, 48.0, 192.0, 176.0]).unwrap();
        assert!((sim1.inv([96.0, 96.0])[0] - 128.0).abs() < 1e-4);
        assert!((sim1.inv([96.0, 96.0])[1] - 112.0).abs() < 1e-4);
        let expected_r = (128.0 / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        assert!((inp[[0, 0, 96, 96]] - expected_r).abs() < 1e-5);

        // Rotate + scale EXT_TARGET_33 and recover exact inverse mapping via fit_umeyama_33.
        let angle = 0.25f64;
        let scale = 3.2f64;
        let (sa, ca) = angle.sin_cos();
        let src: Vec<[f32; 2]> = EXT_TARGET_33
            .iter()
            .map(|&[ux, uy]| {
                [
                    (scale * (ca * ux - sa * uy) + 420.0) as f32,
                    (scale * (sa * ux + ca * uy) + 180.0) as f32,
                ]
            })
            .collect();
        let sim2 = fit_umeyama_33(&src).expect("valid contour");
        for (i, &q) in EXT_TARGET_33.iter().enumerate() {
            let rec = sim2.inv([q[0] as f32, q[1] as f32]);
            assert!(
                (rec[0] - src[i][0]).abs() < 1e-3 && (rec[1] - src[i][1]).abs() < 1e-3,
                "umeyama mismatch at {i}: got {rec:?} vs {:?}",
                src[i]
            );
        }
    }
}
