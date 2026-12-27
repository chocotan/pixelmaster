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
        let (hr0_dims, hr0_data, hr1_dims, hr1_data, emb_dims, emb_data) =
            crate::session::SessionRunExt::run_shrunk(
                &mut self.encoder,
                ort::inputs!["pixel_values" => val],
                |e| anyhow::anyhow!("SAM2 encoder run: {e:?}"),
                |outputs| {
                    let extract4 = |name: &str| -> Result<((usize, usize, usize, usize), Vec<f32>)> {
                        let v = outputs
                            .get(name)
                            .with_context(|| format!("SAM2 encoder missing output {name}"))?;
                        let (shape, data) = v
                            .try_extract_tensor::<f32>()
                            .map_err(|e| anyhow::anyhow!("extract {name}: {e:?}"))?;
                        anyhow::ensure!(shape.len() == 4, "SAM2 {name} expected 4D, got {shape:?}");
                        Ok((
                            (shape[0] as usize, shape[1] as usize, shape[2] as usize, shape[3] as usize),
                            data.to_vec(),
                        ))
                    };
                    let (hr0_dims, hr0_data) = extract4("high_res_feats_0")?;
                    let (hr1_dims, hr1_data) = extract4("high_res_feats_1")?;
                    let (emb_dims, emb_data) = extract4("image_embeddings")?;
                    Ok((hr0_dims, hr0_data, hr1_dims, hr1_data, emb_dims, emb_data))
                },
            )?;

        Ok(Sam2Embeddings {
            source_width: image.width(),
            source_height: image.height(),
            high_res_feats_0: Array4::from_shape_vec(hr0_dims, hr0_data)
                .context("reshape SAM2 encoder feature")?,
            high_res_feats_1: Array4::from_shape_vec(hr1_dims, hr1_data)
                .context("reshape SAM2 encoder feature")?,
            image_embeddings: Array4::from_shape_vec(emb_dims, emb_data)
                .context("reshape SAM2 encoder feature")?,
        })
    }

    /// Decode a mask from normalized `[0, 1]` point prompts and/or a normalized `[x1, y1, x2, y2]` box.
    pub const DEFAULT_LOGIT_THRESH: f32 = -0.35;

    /// Returns a binary mask resized to `(out_width, out_height)`.
    pub fn segment(
        &mut self,
        emb: &Sam2Embeddings,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        out_width: u32,
        out_height: u32,
    ) -> Result<Sam2MaskResult> {
        self.segment_with_threshold(
            emb,
            points,
            box_norm,
            out_width,
            out_height,
            Self::DEFAULT_LOGIT_THRESH,
        )
    }

    /// Returns a binary mask resized to `(out_width, out_height)` using a caller-supplied
    /// logit threshold (e.g. `-0.35` for sharp subjects, down to `-1.20` for heavy optical bokeh).
    pub fn segment_with_threshold(
        &mut self,
        emb: &Sam2Embeddings,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        out_width: u32,
        out_height: u32,
        logit_thresh: f32,
    ) -> Result<Sam2MaskResult> {
        let (logits, filled_interior, mw, mh, best_iou, logit_thresh) =
            self.decode_best_logits(emb, points, box_norm, logit_thresh)?;

        // Upsample logits smoothly via bilinear interpolation, unioned ONLY with filled interior holes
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
            let yn = fy.round() as usize;
            for x in 0..ow {
                let fx =
                    ((x as f32 + 0.5) * mw as f32 / ow as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(mw - 1);
                let tx = fx - x0 as f32;

                let v00 = logits[y0 * mw + x0];
                let v10 = logits[y0 * mw + x1];
                let v01 = logits[y1 * mw + x0];
                let v11 = logits[y1 * mw + x1];
                let top = v00 * (1.0 - tx) + v10 * tx;
                let bot = v01 * (1.0 - tx) + v11 * tx;
                let logit = top * (1.0 - ty) + bot * ty;
                let xn = fx.round() as usize;
                if logit > logit_thresh || filled_interior[yn * mw + xn] > 127 {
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

    /// Decode a soft alpha mask aligned tightly to RGB boundaries via bilinear logit upsampling
    /// followed by Fast 3-channel RGB Guided Filter (`eps = 1.5e-3`).
    pub fn segment_with_guide(
        &mut self,
        emb: &Sam2Embeddings,
        guide_rgb: &RgbImage,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        logit_thresh: f32,
    ) -> Result<Sam2MaskResult> {
        self.segment_with_guide_eps(emb, guide_rgb, points, box_norm, logit_thresh, 1.5e-3)
    }

    /// Decode a soft RGB-guided alpha mask with explicit guided-filter regularization `eps`.
    pub fn segment_with_guide_eps(
        &mut self,
        emb: &Sam2Embeddings,
        guide_rgb: &RgbImage,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        logit_thresh: f32,
        eps: f32,
    ) -> Result<Sam2MaskResult> {
        let (logits, filled_interior, mw, mh, best_iou, logit_thresh) =
            self.decode_best_logits(emb, points, box_norm, logit_thresh)?;

        let ow = guide_rgb.width().max(1);
        let oh = guide_rgb.height().max(1);
        let (ow_u, oh_u) = (ow as usize, oh as usize);
        let mut coarse_prob = vec![0.0_f32; ow_u * oh_u];

        for y in 0..oh_u {
            let fy = ((y as f32 + 0.5) * mh as f32 / oh as f32 - 0.5).clamp(0.0, (mh - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(mh - 1);
            let ty = fy - y0 as f32;
            let yn = fy.round() as usize;
            let dst_row = y * ow_u;
            for x in 0..ow_u {
                let fx =
                    ((x as f32 + 0.5) * mw as f32 / ow as f32 - 0.5).clamp(0.0, (mw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(mw - 1);
                let tx = fx - x0 as f32;
                let xn = fx.round() as usize;
                if filled_interior[yn * mw + xn] > 127 {
                    coarse_prob[dst_row + x] = 1.0;
                    continue;
                }
                let v00 = logits[y0 * mw + x0];
                let v10 = logits[y0 * mw + x1];
                let v01 = logits[y1 * mw + x0];
                let v11 = logits[y1 * mw + x1];
                let top = v00 + (v10 - v00) * tx;
                let bot = v01 + (v11 - v01) * tx;
                let logit = top + (bot - top) * ty;
                let delta = ((logit - logit_thresh) * 2.0).clamp(-16.0, 16.0);
                coarse_prob[dst_row + x] = 1.0 / (1.0 + (-delta).exp());
            }
        }

        let cell = (ow.max(oh) as f32 / mw.max(mh) as f32).max(1.0);
        let gf_r = (cell * 1.5).round().clamp(4.0, 14.0) as usize;
        let refined = crate::guided_filter::fast_guided_filter_mask(guide_rgb, &coarse_prob, gf_r, eps);

        let mut out = GrayImage::new(ow, oh);
        let mut min_x = ow;
        let mut min_y = oh;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        let mut fg_count = 0u64;

        for y in 0..oh {
            let row = y as usize * ow_u;
            for x in 0..ow {
                let v = (refined[row + x as usize] * 255.0).round().clamp(0.0, 255.0) as u8;
                out.put_pixel(x, y, image::Luma([v]));
                if v > 127 {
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

    fn decode_best_logits(
        &mut self,
        emb: &Sam2Embeddings,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
        logit_thresh: f32,
    ) -> Result<(Vec<f32>, Vec<u8>, usize, usize, f32, f32)> {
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

        let emb_v = ort::value::TensorRef::from_array_view(emb.image_embeddings.view())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let hr0_v = ort::value::TensorRef::from_array_view(emb.high_res_feats_0.view())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let hr1_v = ort::value::TensorRef::from_array_view(emb.high_res_feats_1.view())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let pts_v = ort::value::TensorRef::from_array_view(pts_arr.view())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let lbl_v = ort::value::TensorRef::from_array_view(lbl_arr.view())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let msk_v = ort::value::TensorRef::from_array_view(masks_in.view())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let has_v = ort::value::TensorRef::from_array_view(has_mask.view())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;

        let (m_shape, m_data, i_shape, i_data) = crate::session::SessionRunExt::run_shrunk(
            &mut self.decoder,
            ort::inputs![
                "image_embeddings" => emb_v,
                "high_res_feats_0" => hr0_v,
                "high_res_feats_1" => hr1_v,
                "input_points" => pts_v,
                "input_labels" => lbl_v,
                "input_masks" => msk_v,
                "has_input_masks" => has_v,
            ],
            |e| anyhow::anyhow!("SAM2 decoder run: {e:?}"),
            |outputs| {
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
                Ok((
                    m_shape.iter().copied().collect::<Vec<_>>(),
                    m_data.to_vec(),
                    i_shape.iter().copied().collect::<Vec<_>>(),
                    i_data.to_vec(),
                ))
            },
        )?;

        let num_masks = i_shape.last().copied().unwrap_or(1) as usize;
        let mh = m_shape.get(2).copied().unwrap_or(MASK_SIZE as i64) as usize;
        let mw = m_shape.get(3).copied().unwrap_or(MASK_SIZE as i64) as usize;
        let plane = mh * mw;
        let logit_thresh = if logit_thresh.is_finite() {
            logit_thresh
        } else {
            Self::DEFAULT_LOGIT_THRESH
        };

        let mut best_iou = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        let mut mask_ious = Vec::with_capacity(num_masks);
        let mut mask_areas = Vec::with_capacity(num_masks);
        for k in 0..num_masks {
            let s = i_data.get(k).copied().unwrap_or(0.0);
            mask_ious.push(s);
            let off = k * plane;
            let area = m_data[off..off + plane]
                .iter()
                .filter(|&&v| v > logit_thresh)
                .count();
            mask_areas.push(area);
            if s > best_iou {
                best_iou = s;
                best_idx = k;
            }
        }

        // For single-click selection (no box, single positive point), SAM 2 outputs
        // [sub-part, part, whole-object]. Prefer the largest coherent object whose IoU
        // is close to `best_iou` and doesn't swallow the entire background (< 65% of image).
        let single_pos_click = box_norm.is_none()
            && points.len() == 1
            && points[0].positive
            && num_masks > 1;
        if single_pos_click {
            let max_reasonable = (plane as f32 * 0.65) as usize;
            let mut chosen_area = 0usize;
            for k in 0..num_masks {
                let iou = mask_ious[k];
                let area = mask_areas[k];
                if iou >= best_iou - 0.06 && area > 0 && area <= max_reasonable && area > chosen_area {
                    chosen_area = area;
                    best_idx = k;
                }
            }
            best_iou = mask_ious[best_idx];
        }

        let offset = best_idx * plane;
        let logits = m_data[offset..offset + plane].to_vec();
        let mut bin_small = vec![0u8; plane];
        for i in 0..plane {
            if logits[i] > logit_thresh {
                bin_small[i] = 255;
            }
        }
        let cleaned_small = clean_small_mask(&bin_small, mw, mh);
        let mut filled_interior = vec![0u8; plane];
        for i in 0..plane {
            if cleaned_small[i] > 127 && bin_small[i] <= 127 {
                filled_interior[i] = 255;
            }
        }
        Ok((logits, filled_interior, mw, mh, best_iou, logit_thresh))
    }
}

/// 1-cell morphological closing + flood-fill of small enclosed holes (< 3% of foreground area)
/// on the 256x256 SAM 2 mask grid so interior gaps don't leak raw object pixels into LaMa.
fn clean_small_mask(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    if w == 0 || h == 0 || src.len() != w * h {
        return src.to_vec();
    }
    // 1. Morphological close (3x3 dilate then 3x3 erode)
    let mut dilated = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut any = false;
            'scan: for ny in y0..=y1 {
                for nx in x0..=x1 {
                    if src[ny * w + nx] > 127 {
                        any = true;
                        break 'scan;
                    }
                }
            }
            if any {
                dilated[y * w + x] = 255;
            }
        }
    }
    let mut closed = vec![0u8; w * h];
    let mut fg_area = 0usize;
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut all = true;
            'scan2: for ny in y0..=y1 {
                for nx in x0..=x1 {
                    if dilated[ny * w + nx] <= 127 {
                        all = false;
                        break 'scan2;
                    }
                }
            }
            if all {
                closed[y * w + x] = 255;
                fg_area += 1;
            }
        }
    }
    if fg_area == 0 {
        return closed;
    }

    // 2. Flood-fill background connected to image border
    let mut outside = vec![false; w * h];
    let mut queue = std::collections::VecDeque::new();
    let push_bg = |x: usize, y: usize, out: &mut [bool], q: &mut std::collections::VecDeque<(usize, usize)>| {
        let idx = y * w + x;
        if closed[idx] <= 127 && !out[idx] {
            out[idx] = true;
            q.push_back((x, y));
        }
    };
    for x in 0..w {
        push_bg(x, 0, &mut outside, &mut queue);
        push_bg(x, h - 1, &mut outside, &mut queue);
    }
    for y in 0..h {
        push_bg(0, y, &mut outside, &mut queue);
        push_bg(w - 1, y, &mut outside, &mut queue);
    }
    while let Some((cx, cy)) = queue.pop_front() {
        for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                push_bg(nx as usize, ny as usize, &mut outside, &mut queue);
            }
        }
    }

    // 3. Fill enclosed holes whose component area <= max(3% of fg_area, 36 cells)
    let max_hole = ((fg_area as f32 * 0.03) as usize).max(36);
    let mut hole_visited = vec![false; w * h];
    let mut comp = Vec::new();
    for sy in 0..h {
        for sx in 0..w {
            let si = sy * w + sx;
            if closed[si] > 127 || outside[si] || hole_visited[si] {
                continue;
            }
            comp.clear();
            hole_visited[si] = true;
            queue.push_back((sx, sy));
            while let Some((cx, cy)) = queue.pop_front() {
                let ci = cy * w + cx;
                comp.push(ci);
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let ni = ny as usize * w + nx as usize;
                        if closed[ni] <= 127 && !outside[ni] && !hole_visited[ni] {
                            hole_visited[ni] = true;
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
            if comp.len() <= max_hole {
                for &idx in &comp {
                    closed[idx] = 255;
                }
            }
        }
    }
    closed
}
