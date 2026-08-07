//! SCRFD face detector (insightface) — ONNX CPU inference.
//! Post-process per insightface scrfd.py: strides 8/16/32, distance-decoded
//! bboxes, optional 5-point landmarks, NMS 0.4.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;

use crate::Face;

const INPUT: u32 = 640;
const SCORE_THRESH: f32 = 0.5;
const NMS_THRESH: f32 = 0.4;

pub struct Scrfd {
    session: Session,
}

impl Scrfd {
    pub fn new(model_path: &str) -> Result<Self> {
        let builder = Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let session = builder
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("load SCRFD {model_path}: {e:?}"))?;
        Ok(Self { session })
    }

    /// Detect faces in an RGB image. Returns boxes in original-image pixels.
    pub fn detect(&mut self, img: &image::RgbImage) -> Result<Vec<Face>> {
        let (w, h) = (img.width() as f32, img.height() as f32);
        // scrfd.py: scale so max side <= INPUT, pad bottom/right to multiple of 32
        let ratio = (INPUT as f32 / w).min(INPUT as f32 / h).min(1.0);
        let (nw, nh) = ((w * ratio) as u32, (h * ratio) as u32);
        let resized = image::imageops::resize(img, nw, nh, image::imageops::FilterType::Triangle);
        let pw = nw.div_ceil(32) * 32;
        let ph = nh.div_ceil(32) * 32;

        let mut input = Array4::<f32>::zeros((1, 3, ph as usize, pw as usize));
        for y in 0..nh {
            for x in 0..nw {
                let p = resized.get_pixel(x, y);
                // (x - 127.5) / 128, RGB order (insightface feeds RGB)
                input[[0, 0, y as usize, x as usize]] = (p[0] as f32 - 127.5) / 128.0;
                input[[0, 1, y as usize, x as usize]] = (p[1] as f32 - 127.5) / 128.0;
                input[[0, 2, y as usize, x as usize]] = (p[2] as f32 - 127.5) / 128.0;
            }
        }

        let value = ort::value::Value::from_array(input).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let outputs = self
            .session
            .run(ort::inputs![value])
            .map_err(|e| anyhow::anyhow!("run: {e:?}"))?;
        // collect tensors: (scores, bboxes, kps) per stride; identify by channel dim
        let mut scores: Vec<Vec<f32>> = Vec::new();
        let mut bboxes: Vec<Vec<f32>> = Vec::new();
        let mut kpss: Vec<Vec<f32>> = Vec::new();
        for (_, value) in outputs.iter() {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
            let c = dims.last().copied().unwrap_or(0);
            let flat: Vec<f32> = data.to_vec();
            match c {
                1 => scores.push(flat),
                4 => bboxes.push(flat),
                10 => kpss.push(flat),
                _ => {}
            }
        }
        anyhow::ensure!(
            scores.len() == 3 && bboxes.len() == 3,
            "unexpected SCRFD outputs"
        );

        // order strides by anchor count (stride 8 has most anchors)
        let mut order: Vec<usize> = (0..3).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(scores[i].len()));
        let strides = [8u32, 16, 32];

        let mut faces: Vec<Face> = Vec::new();
        for (rank, &si) in order.iter().enumerate() {
            let stride = strides[rank];
            let fh = (ph / stride) as usize;
            let fw = (pw / stride) as usize;
            let sc = &scores[si];
            // find matching bbox/kps tensor by element count
            let bb = bboxes
                .iter()
                .find(|b| b.len() == sc.len() * 4)
                .context("bbox tensor mismatch")?;
            let kp = kpss.iter().find(|k| k.len() == sc.len() * 10);
            for ay in 0..fh {
                for ax in 0..fw {
                    for a in 0..2usize {
                        let idx = (ay * fw + ax) * 2 + a;
                        let score = sc[idx];
                        if score < SCORE_THRESH {
                            continue;
                        }
                        let cx = (ax as f32 + 0.5) * stride as f32;
                        let cy = (ay as f32 + 0.5) * stride as f32;
                        let d = &bb[idx * 4..idx * 4 + 4];
                        let x1 = (cx - d[0] * stride as f32) / ratio;
                        let y1 = (cy - d[1] * stride as f32) / ratio;
                        let x2 = (cx + d[2] * stride as f32) / ratio;
                        let y2 = (cy + d[3] * stride as f32) / ratio;
                        let mut kps = [[0.0f32; 2]; 5];
                        if let Some(kp) = kp {
                            for k in 0..5 {
                                kps[k] = [
                                    (cx + kp[idx * 10 + k * 2] * stride as f32) / ratio,
                                    (cy + kp[idx * 10 + k * 2 + 1] * stride as f32) / ratio,
                                ];
                            }
                        }
                        faces.push(Face {
                            bbox: [x1.max(0.0), y1.max(0.0), x2.min(w), y2.min(h)],
                            score,
                            kps,
                            landmarks: Vec::new(),
                            skin_tone: [0.0; 3],
                            regions: None,
                            person_id: None,
                            instance_id: None,
                        });
                    }
                }
            }
        }
        Ok(nms(faces, NMS_THRESH))
    }
}

fn nms(mut faces: Vec<Face>, thresh: f32) -> Vec<Face> {
    faces.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    let mut keep: Vec<Face> = Vec::new();
    'outer: for f in faces {
        for k in &keep {
            if iou(&f.bbox, &k.bbox) > thresh {
                continue 'outer;
            }
        }
        keep.push(f);
    }
    keep
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area = |r: &[f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    inter / (area(a) + area(b) - inter).max(1e-6)
}
