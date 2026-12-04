//! SAM 2 Hiera-Tiny ONNX interactive & promptable segmentation (Apache-2.0).
//!
//! Runs the vision encoder once per photo (`1024x1024`, cached in `Sam2Embeddings`)
//! and executes the lightweight prompt/mask decoder in ~25 ms per click or box prompt.

use anyhow::{Context, Result};
use image::{GrayImage, RgbImage};
use ndarray::{Array1, Array2, Array3, Array4};
use ort::session::Session;
use serde::{Deserialize, Serialize};

const ENC_SIZE: u32 = 1024;
const MASK_SIZE: usize = 256;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Normalized `[0, 1]` point prompt for SAM 2.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Sam2Point {
    pub x: f32,
    pub y: f32,
    /// `true` = foreground click (label 1.0), `false` = background exclude click (label 0.0).
    #[serde(default = "default_positive")]
    pub positive: bool,
}

fn default_positive() -> bool {
    true
}

/// Cached per-photo SAM 2 vision encoder embeddings.
#[derive(Clone)]
pub struct Sam2Embeddings {
    pub source_width: u32,
    pub source_height: u32,
    pub high_res_feats_0: Array4<f32>,
    pub high_res_feats_1: Array4<f32>,
    pub image_embeddings: Array4<f32>,
}

/// Decoded binary mask in original image space plus quality & bbox metadata.
#[derive(Debug, Clone)]
pub struct Sam2MaskResult {
    pub mask: GrayImage,
    pub iou: f32,
    /// Normalized `[x1, y1, x2, y2]` bounding box of non-zero mask pixels.
    pub bbox_norm: [f32; 4],
    pub coverage: f32,
}

pub struct Sam2Segmenter {
    encoder: Session,
    decoder: Session,
}

impl Sam2Segmenter {
    pub fn new(encoder_path: &str, decoder_path: &str) -> Result<Self> {
        let encoder = crate::session::pm_session(encoder_path)
            .with_context(|| format!("load SAM2 encoder {encoder_path}"))?;
        let decoder = crate::session::pm_session(decoder_path)
            .with_context(|| format!("load SAM2 decoder {decoder_path}"))?;
        Ok(Self { encoder, decoder })
    }

    /// Encode an RGB image once (`1024x1024`) into reusable multi-scale SAM 2 embeddings.
    pub fn encode(&mut self, image: &RgbImage) -> Result<Sam2Embeddings> {
        anyhow::ensure!(image.width() > 0 && image.height() > 0, "empty image for SAM2");
        let resized = image::imageops::resize(
            image,
            ENC_SIZE,
            ENC_SIZE,
            image::imageops::FilterType::Triangle,
        );
        let mut input = Array4::<f32>::zeros((1, 3, ENC_SIZE as usize, ENC_SIZE as usize));
        for y in 0..ENC_SIZE as usize {
            for x in 0..ENC_SIZE as usize {
                let px = resized.get_pixel(x as u32, y as u32).0;
                for c in 0..3 {
                    input[[0, c, y, x]] = (px[c] as f32 / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }
        let val = ort::value::Value::from_array(input)
            .map_err(|e| anyhow::anyhow!("SAM2 encoder input: {e:?}"))?;
        let outputs = self
            .encoder
            .run(ort::inputs!["pixel_values" => val])
            .map_err(|e| anyhow::anyhow!("SAM2 encoder run: {e:?}"))?;

        let extract4 = |name: &str| -> Result<Array4<f32>> {
            let v = outputs
                .get(name)
                .with_context(|| format!("SAM2 encoder missing output {name}"))?;
            let (shape, data) = v
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow::anyhow!("extract {name}: {e:?}"))?;
            anyhow::ensure!(shape.len() == 4, "SAM2 {name} expected 4D, got {shape:?}");
            Array4::from_shape_vec(
                (shape[0] as usize, shape[1] as usize, shape[2] as usize, shape[3] as usize),
                data.to_vec(),
            )
            .context("reshape SAM2 encoder feature")
        };

        Ok(Sam2Embeddings {
            source_width: image.width(),
            source_height: image.height(),
            high_res_feats_0: extract4("high_res_feats_0")?,
            high_res_feats_1: extract4("high_res_feats_1")?,
            image_embeddings: extract4("image_embeddings")?,
        })
    }

    /// Decode a mask from normalized `[0, 1]` point prompts and/or a normalized `[x1, y1, x2, y2]` box.
    /// Returns a binary mask resized to `(out_width, out_height)`.
    pub fn segment(
        &mut self,
        emb: &Sam2Embeddings,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        out_width: u32,
        out_height: u32,
    ) -> Result<Sam2MaskResult> {
        let mut pts: Vec<[f32; 2]> = Vec::with_capacity(points.len() + 2);
        let mut lbls: Vec<f32> = Vec::with_capacity(points.len() + 2);

        if let Some([x1, y1, x2, y2]) = box_norm {
            let (lx, rx) = (x1.min(x2).clamp(0.0, 1.0), x1.max(x2).clamp(0.0, 1.0));
            let (ty, by) = (y1.min(y2).clamp(0.0, 1.0), y1.max(y2).clamp(0.0, 1.0));
            pts.push([lx * ENC_SIZE as f32, ty * ENC_SIZE as f32]);
            lbls.push(2.0); // box top-left
            pts.push([rx * ENC_SIZE as f32, by * ENC_SIZE as f32]);
            lbls.push(3.0); // box bottom-right
        }
        for p in points {
            pts.push([
                p.x.clamp(0.0, 1.0) * ENC_SIZE as f32,
                p.y.clamp(0.0, 1.0) * ENC_SIZE as f32,
            ]);
            lbls.push(if p.positive { 1.0 } else { 0.0 });
        }
        anyhow::ensure!(!pts.is_empty(), "SAM2 requires at least one point or box prompt");

        let n = pts.len();
        let mut pts_arr = Array3::<f32>::zeros((1, n, 2));
        let mut lbl_arr = Array2::<f32>::zeros((1, n));
        for i in 0..n {
            pts_arr[[0, i, 0]] = pts[i][0];
            pts_arr[[0, i, 1]] = pts[i][1];
            lbl_arr[[0, i]] = lbls[i];
        }
        let masks_in = Array4::<f32>::zeros((1, 1, MASK_SIZE, MASK_SIZE));
        let has_mask = Array1::<f32>::from_vec(vec![0.0]);

        let emb_v = ort::value::Value::from_array(emb.image_embeddings.clone())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let hr0_v = ort::value::Value::from_array(emb.high_res_feats_0.clone())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let hr1_v = ort::value::Value::from_array(emb.high_res_feats_1.clone())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let pts_v = ort::value::Value::from_array(pts_arr).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let lbl_v = ort::value::Value::from_array(lbl_arr).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let msk_v = ort::value::Value::from_array(masks_in).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let has_v = ort::value::Value::from_array(has_mask).map_err(|e| anyhow::anyhow!("{e:?}"))?;

        let outputs = self
            .decoder
            .run(ort::inputs![
                "image_embeddings" => emb_v,
                "high_res_feats_0" => hr0_v,
                "high_res_feats_1" => hr1_v,
                "input_points" => pts_v,
                "input_labels" => lbl_v,
                "input_masks" => msk_v,
                "has_input_masks" => has_v,
            ])
            .map_err(|e| anyhow::anyhow!("SAM2 decoder run: {e:?}"))?;

        let (m_shape, m_data) = outputs
            .get("pred_masks")
            .context("SAM2 missing pred_masks")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let (i_shape, i_data) = outputs
            .get("iou_scores")
            .context("SAM2 missing iou_scores")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;

        let num_masks = i_shape.last().copied().unwrap_or(1) as usize;
        let mh = m_shape.get(2).copied().unwrap_or(MASK_SIZE as i64) as usize;
        let mw = m_shape.get(3).copied().unwrap_or(MASK_SIZE as i64) as usize;
        let mut best_idx = 0usize;
        let mut best_iou = f32::NEG_INFINITY;
        for k in 0..num_masks {
            let s = i_data.get(k).copied().unwrap_or(0.0);
            if s > best_iou {
                best_iou = s;
                best_idx = k;
            }
        }
        let plane = mh * mw;
        let offset = best_idx * plane;

        // Upsample logits smoothly via bilinear interpolation to (out_width, out_height) before thresholding
        let ow = out_width.max(1);
        let oh = out_height.max(1);
        let mut out = GrayImage::new(ow, oh);
        let mut min_x = ow;
        let mut min_y = oh;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut fg_count = 0u64;

        for y in 0..oh {
            let fy = ((y as f32 + 0.5) * mh as f32 / oh as f32 - 0.5).clamp(0.0, (mh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(mh - 1);
            let ty = fy - y0 as f32;
            for x in 0..ow {
                let fx =
                    ((x as f32 + 0.5) * mw as f32 / ow as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(mw - 1);
                let tx = fx - x0 as f32;

                let v00 = m_data[offset + y0 * mw + x0];
                let v10 = m_data[offset + y0 * mw + x1];
                let v01 = m_data[offset + y1 * mw + x0];
                let v11 = m_data[offset + y1 * mw + x1];
                let top = v00 * (1.0 - tx) + v10 * tx;
                let bot = v01 * (1.0 - tx) + v11 * tx;
                let logit = top * (1.0 - ty) + bot * ty;
                if logit > 0.0 {
                    out.put_pixel(x, y, image::Luma([255]));
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                    fg_count += 1;
                }
            }
        }

        let bbox_norm = if fg_count > 0 {
            [
                min_x as f32 / ow as f32,
                min_y as f32 / oh as f32,
                (max_x + 1) as f32 / ow as f32,
                (max_y + 1) as f32 / oh as f32,
            ]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };

        Ok(Sam2MaskResult {
            mask: out,
            iou: best_iou.clamp(0.0, 1.0),
            bbox_norm,
            coverage: fg_count as f32 / (ow as f32 * oh as f32),
        })
    }
}
