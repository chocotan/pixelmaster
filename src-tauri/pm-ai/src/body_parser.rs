//! SCHP ATR-18 human parsing (INT8 ONNX).
//! Produces an exposed-body-skin mask from face/arm/leg classes. The face
//! parser mask is subtracted later in the shader, leaving neck/body skin.

use anyhow::{Context, Result};
use ndarray::Array4;
use ort::session::Session;
use std::collections::VecDeque;

const SIZE: u32 = 512;
const MEAN: [f32; 3] = [0.406, 0.456, 0.485];
const STD: [f32; 3] = [0.225, 0.224, 0.229];

const CLS_FACE: u8 = 11;

pub struct BodyParser {
    session: Session,
}

impl BodyParser {
    pub fn new(model_path: &str) -> Result<Self> {
        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("load body-parsing model {model_path}: {e:?}"))?;
        Ok(Self { session })
    }

    /// Parse the full analysis image and return an 8-bit mask at image size.
    pub fn parse(&mut self, img: &image::RgbImage) -> Result<Vec<u8>> {
        let (iw, ih) = img.dimensions();
        let resized = image::imageops::resize(img, SIZE, SIZE, image::imageops::FilterType::Triangle);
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
            .map_err(|e| anyhow::anyhow!("body parse run: {e:?}"))?;
        let (_, value) = outputs.iter().next().context("body parser has no output")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        anyhow::ensure!(dims.len() == 4 && dims[1] >= 16, "unexpected body parsing output {dims:?}");
        if std::env::var("PM_AI_DEBUG").is_ok() {
            eprintln!("[body] output={dims:?}");
        }
        let (nc, sh, sw) = (dims[1], dims[2], dims[3]);
        let mut classes = vec![0u8; sh * sw];
        let mut small = vec![0u8; sh * sw];
        let mut histogram = vec![0usize; nc];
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
            let class = best as u8;
            classes[i] = class;
            histogram[best] += 1;
        }
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let present: Vec<_> = histogram
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(c, n)| (c, *n))
                .collect();
            eprintln!("[body] classes={present:?}");
        }
        // Use the detected face as an adaptive chroma reference. SCHP can
        // occasionally classify pale sleeves as arms; the chroma gate removes
        // those false positives while tolerating scene-specific lighting.
        let mut ref_cb = 0.0f32;
        let mut ref_cr = 0.0f32;
        let mut ref_n = 0usize;
        for (i, class) in classes.iter().enumerate() {
            if *class != CLS_FACE {
                continue;
            }
            let p = resized.get_pixel((i % sw) as u32, (i / sw) as u32).0;
            let (cb, cr) = chroma(p);
            ref_cb += cb;
            ref_cr += cr;
            ref_n += 1;
        }
        if ref_n > 0 {
            ref_cb /= ref_n as f32;
            ref_cr /= ref_n as f32;
        } else {
            (ref_cb, ref_cr) = (0.42, 0.60);
        }
        // Seed skin components from face and parsed arms/legs, then grow only
        // through connected, face-color-compatible pixels inside the person.
        // This recovers a forearm mislabeled as clothing without selecting all
        // skin-colored garments and ornaments.
        let mut candidate = vec![false; sh * sw];
        let mut near_limb = vec![false; sh * sw];
        let radius = 14i32;
        for i in 0..sh * sw {
            let class = classes[i];
            let p = resized.get_pixel((i % sw) as u32, (i / sw) as u32).0;
            candidate[i] = !matches!(class, 0 | 1 | 2 | 3) && skin_score(p, ref_cb, ref_cr) > 0.06;
            if matches!(class, 12 | 13 | 14 | 15) {
                let x = (i % sw) as i32;
                let y = (i / sw) as i32;
                for yy in (y - radius).max(0)..=(y + radius).min(sh as i32 - 1) {
                    for xx in (x - radius).max(0)..=(x + radius).min(sw as i32 - 1) {
                        if (xx - x).pow(2) + (yy - y).pow(2) <= radius.pow(2) {
                            near_limb[yy as usize * sw + xx as usize] = true;
                        }
                    }
                }
            }
        }
        let mut queue = VecDeque::new();
        for i in 0..sh * sw {
            if candidate[i] && (classes[i] == CLS_FACE || near_limb[i]) {
                small[i] = 255;
                queue.push_back(i);
            }
        }
        while let Some(i) = queue.pop_front() {
            let x = i % sw;
            let y = i / sw;
            for (nx, ny) in [
                (x.wrapping_sub(1), y), (x + 1, y),
                (x, y.wrapping_sub(1)), (x, y + 1),
            ] {
                if nx >= sw || ny >= sh {
                    continue;
                }
                let ni = ny * sw + nx;
                if candidate[ni] && small[ni] == 0 {
                    small[ni] = 255;
                    queue.push_back(ni);
                }
            }
        }
        let mut out = vec![0u8; (iw * ih) as usize];
        for y in 0..ih {
            let sy = (y as usize * sh / ih as usize).min(sh - 1);
            for x in 0..iw {
                let sx = (x as usize * sw / iw as usize).min(sw - 1);
                let source_mask = small[sy * sw + sx] as f32 / 255.0;
                if source_mask <= 0.0 {
                    continue;
                }
                let pixel = img.get_pixel(x, y).0;
                let score = skin_score(pixel, ref_cb, ref_cr);
                out[(y * iw + x) as usize] = (255.0 * source_mask * score) as u8;
            }
        }
        Ok(out)
    }
}

fn chroma(p: [u8; 3]) -> (f32, f32) {
    let [r, g, b] = p.map(|v| v as f32 / 255.0);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    (0.564 * (b - y) + 0.5, 0.713 * (r - y) + 0.5)
}

fn skin_score(p: [u8; 3], ref_cb: f32, ref_cr: f32) -> f32 {
    let (cb, cr) = chroma(p);
    let [r, g, b] = p.map(|v| v as f32 / 255.0);
    let adaptive = (1.0 - smoothstep(0.08, 0.16, (cb - ref_cb).abs()))
        * (1.0 - smoothstep(0.06, 0.14, (cr - ref_cr).abs()));
    let skin_gate = smoothstep(0.53, 0.56, cr)
        * (1.0 - smoothstep(0.69, 0.74, cr))
        * smoothstep(0.31, 0.37, cb)
        * (1.0 - smoothstep(0.49, 0.53, cb))
        * smoothstep(0.025, 0.065, r - g)
        * smoothstep(-0.025, 0.025, g - b);
    adaptive * skin_gate
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
