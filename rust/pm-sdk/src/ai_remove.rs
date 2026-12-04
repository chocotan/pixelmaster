//! AI Object Removal & One-Click Passerby Removal runtime orchestrator for `pm-sdk`.
//!
//! Lazily loads open-source Apache-2.0 ONNX models on demand:
//! - SAM 2 Hiera-Tiny (`sam2_hiera_tiny_encoder.onnx` + `sam2_hiera_tiny_decoder.onnx`)
//! - Depth Anything V2 Small (`depth_anything_v2_small.onnx`)
//! - Big-LaMa 512 (`lama_fp32_512.onnx`)
//! - YOLOv8n-Pose (`yolov8n_pose.onnx`) for multi-person detection (up to 24 people)

use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::{GrayImage, ImageFormat, RgbImage, RgbaImage};
use pm_ai::{
    depth::DepthEstimator,
    inpaint::LamaInpaint,
    model_paths::resolve_model_file,
    passerby::{classify_passersby, combine_passerby_masks, PersonDetection, ScoredPerson},
    pose::PoseEstimator,
    sam2::{Sam2Embeddings, Sam2Point, Sam2Segmenter},
    AIContext,
};

use crate::repair::AiInpaintPatch;

#[derive(Default)]
pub(crate) struct AiRemoveRuntime {
    cached_photo_key: Option<(PathBuf, u64)>,
    sam2_emb: Option<Sam2Embeddings>,
    sam2: Option<Sam2Segmenter>,
    depth: Option<DepthEstimator>,
    lama: Option<LamaInpaint>,
    pose: Option<PoseEstimator>,
    last_object_mask: Option<GrayImage>,
    last_passersby: Vec<(ScoredPerson, GrayImage)>,
}

impl AiRemoveRuntime {
    pub fn reset_photo(&mut self) {
        self.cached_photo_key = None;
        self.sam2_emb = None;
        self.last_object_mask = None;
        self.last_passersby.clear();
        // Release heavy transient GPU models on photo switch while keeping SAM2 ready if needed.
        self.depth = None;
        self.pose = None;
    }

    /// Drop heavy GPU sessions (LaMa/Depth/Pose) when VRAM is needed by other pipelines.
    pub fn unload_heavy_models(&mut self) {
        self.lama = None;
        self.depth = None;
        self.pose = None;
    }

    /// Release all cached state and all ONNX Runtime sessions (used on `Session::close`).
    pub fn reset_all(&mut self) {
        self.reset_photo();
        self.sam2 = None;
        self.lama = None;
        self.depth = None;
        self.pose = None;
    }

    pub fn clear_selection(&mut self) {
        self.last_object_mask = None;
    }

    pub fn capabilities(models_dir: Option<&Path>) -> serde_json::Value {
        let has = |key: &str| {
            models_dir
                .map(|d| resolve_model_file(d, key).is_file())
                .unwrap_or(false)
        };
        let lama = has("lama_inpaint");
        let sam2 = has("sam2_encoder") && has("sam2_decoder");
        let depth = has("depth_anything_v2");
        let pose = has("yolov8n_pose");
        serde_json::json!({
            "ready": lama && sam2,
            "lama": lama,
            "sam2": sam2,
            "depth": depth,
            "passerbyReady": lama && sam2 && pose,
        })
    }

    fn ensure_sam2(&mut self, models_dir: &Path) -> Result<&mut Sam2Segmenter> {
        if self.sam2.is_none() {
            let enc = resolve_model_file(models_dir, "sam2_encoder");
            let dec = resolve_model_file(models_dir, "sam2_decoder");
            anyhow::ensure!(
                enc.is_file() && dec.is_file(),
                "SAM 2 models missing ({}, {}). Run `python3 scripts/download-models.py`.",
                enc.display(),
                dec.display()
            );
            self.sam2 = Some(Sam2Segmenter::new(
                &enc.to_string_lossy(),
                &dec.to_string_lossy(),
            )?);
        }
        self.sam2.as_mut().context("SAM2 segmenter unavailable")
    }

    fn ensure_lama(&mut self, models_dir: &Path) -> Result<&mut LamaInpaint> {
        if self.lama.is_none() {
            let p = resolve_model_file(models_dir, "lama_inpaint");
            anyhow::ensure!(
                p.is_file(),
                "LaMa inpaint model missing ({}).",
                p.display()
            );
            self.lama = Some(LamaInpaint::new(&p.to_string_lossy())?);
        }
        self.lama.as_mut().context("LaMa inpaint unavailable")
    }

    fn ensure_depth(&mut self, models_dir: &Path) -> Option<&mut DepthEstimator> {
        if self.depth.is_none() {
            let p = resolve_model_file(models_dir, "depth_anything_v2");
            if p.is_file() {
                if let Ok(est) = DepthEstimator::new(&p.to_string_lossy()) {
                    self.depth = Some(est);
                }
            }
        }
        self.depth.as_mut()
    }

    fn ensure_pose(&mut self, models_dir: &Path) -> Result<&mut PoseEstimator> {
        if self.pose.is_none() {
            let p = resolve_model_file(models_dir, "yolov8n_pose");
            anyhow::ensure!(p.is_file(), "YOLOv8n-Pose model missing ({}).", p.display());
            self.pose = Some(PoseEstimator::new(&p.to_string_lossy())?);
        }
        self.pose.as_mut().context("YOLOv8n-Pose unavailable")
    }

    fn ensure_embeddings(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
    ) -> Result<()> {
        let key = (photo_path.to_path_buf(), repair_rev);
        if self.cached_photo_key.as_ref() == Some(&key) && self.sam2_emb.is_some() {
            return Ok(());
        }
        let sam2 = self.ensure_sam2(models_dir)?;
        let emb = sam2.encode(rgb)?;
        self.sam2_emb = Some(emb);
        self.cached_photo_key = Some(key);
        Ok(())
    }

    /// Interactive point/box SAM 2 segmentation -> returns overlay PNG data URL & mask metadata.
    pub fn segment_object(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
    ) -> Result<serde_json::Value> {
        self.ensure_embeddings(models_dir, photo_path, repair_rev, rgb)?;
        let emb = self.sam2_emb.as_ref().context("missing SAM2 embeddings")?.clone();
        let sam2 = self.ensure_sam2(models_dir)?;
        let res = sam2.segment(&emb, points, box_norm, rgb.width(), rgb.height())?;
        let overlay = mask_to_overlay_data_url(&res.mask, [238, 43, 91, 130], [255, 110, 150, 235])?;
        self.last_object_mask = Some(res.mask);
        Ok(serde_json::json!({
            "overlayDataUrl": overlay,
            "bbox": res.bbox_norm,
            "iou": res.iou,
            "coverage": res.coverage,
        }))
    }

    /// Erase the currently segmented object mask using adaptive connected-component LaMa.
    pub fn erase_object(
        &mut self,
        models_dir: &Path,
        rgb: &RgbImage,
        dilate_px: Option<u32>,
    ) -> Result<Vec<AiInpaintPatch>> {
        let mask = self
            .last_object_mask
            .take()
            .context("请先点击或框选需要消除的杂物")?;
        let default_dil = ((rgb.width().min(rgb.height()) as f32) * 0.011)
            .round()
            .clamp(6.0, 18.0) as u32;
        let dil = dilate_px.unwrap_or(default_dil);
        let lama = self.ensure_lama(models_dir)?;
        let adaptive = lama.inpaint_adaptive(rgb, &mask, None, dil)?;
        self.sam2_emb = None; // background changed; next click re-encodes fresh pixels
        Ok(adaptive
            .into_iter()
            .map(|p| AiInpaintPatch {
                rect_norm: p.rect_norm,
                width: p.rgba.width(),
                height: p.rgba.height(),
                rgba: p.rgba.into_raw(),
            })
            .collect())
    }

    /// Detect all people (up to 24), separate foreground main subjects from background passersby
    /// using Depth Anything V2 + sharpness + area + framing + face cues, and segment each person with SAM 2.
    pub fn detect_passersby(
        &mut self,
        models_dir: &Path,
        photo_path: &Path,
        repair_rev: u64,
        rgb: &RgbImage,
        ai_ctx: Option<&AIContext>,
    ) -> Result<serde_json::Value> {
        let (w, h) = (rgb.width() as f32, rgb.height() as f32);
        let poses = self.ensure_pose(models_dir)?.detect_with_limit(rgb, 24, 0.22)?;

        let faces = ai_ctx.map(|c| c.faces.as_slice()).unwrap_or(&[]);
        let mut detections: Vec<PersonDetection> = poses
            .iter()
            .map(|p| {
                let bx = [
                    (p.bbox[0] / w).clamp(0.0, 1.0),
                    (p.bbox[1] / h).clamp(0.0, 1.0),
                    (p.bbox[2] / w).clamp(0.0, 1.0),
                    (p.bbox[3] / h).clamp(0.0, 1.0),
                ];
                let has_face = faces.iter().any(|f| {
                    let fcx = 0.5 * (f.bbox[0] + f.bbox[2]) / w;
                    let fcy = 0.5 * (f.bbox[1] + f.bbox[3]) / h;
                    fcx >= bx[0] && fcx <= bx[2] && fcy >= bx[1] && fcy <= bx[3]
                });
                PersonDetection {
                    bbox_norm: bx,
                    confidence: p.score,
                    has_face,
                }
            })
            .collect();

        // Also include any face not covered by YOLOv8n-Pose (e.g., tight close-up hero)
        for f in faces {
            let fcx = 0.5 * (f.bbox[0] + f.bbox[2]) / w;
            let fcy = 0.5 * (f.bbox[1] + f.bbox[3]) / h;
            let covered = detections.iter().any(|d| {
                fcx >= d.bbox_norm[0]
                    && fcx <= d.bbox_norm[2]
                    && fcy >= d.bbox_norm[1]
                    && fcy <= d.bbox_norm[3]
            });
            if !covered {
                let fw = (f.bbox[2] - f.bbox[0]) / w;
                let fh = (f.bbox[3] - f.bbox[1]) / h;
                detections.push(PersonDetection {
                    bbox_norm: [
                        (f.bbox[0] / w - fw * 0.7).clamp(0.0, 1.0),
                        (f.bbox[1] / h - fh * 0.4).clamp(0.0, 1.0),
                        (f.bbox[2] / w + fw * 0.7).clamp(0.0, 1.0),
                        (f.bbox[3] / h + fh * 3.0).clamp(0.0, 1.0),
                    ],
                    confidence: f.score,
                    has_face: true,
                });
            }
        }

        let depth_map = self
            .ensure_depth(models_dir)
            .and_then(|d| d.estimate(rgb).ok());
        // Release one-shot Depth & Pose sessions immediately to keep VRAM free for SAM 2 & LaMa.
        self.depth = None;
        self.pose = None;
        let scored = classify_passersby(rgb, &detections, depth_map.as_ref());

        self.last_passersby.clear();
        if scored.is_empty() {
            return Ok(serde_json::json!({
                "candidates": [],
                "overlayDataUrl": null,
            }));
        }

        self.ensure_embeddings(models_dir, photo_path, repair_rev, rgb)?;
        let emb = self.sam2_emb.as_ref().context("missing SAM2 embeddings")?.clone();
        let sam2 = self.ensure_sam2(models_dir)?;

        let mut results = Vec::with_capacity(scored.len());
        for person in scored {
            let b = person.bbox_norm;
            let pt = Sam2Point {
                x: 0.5 * (b[0] + b[2]),
                y: b[1] + 0.42 * (b[3] - b[1]),
                positive: true,
            };
            let seg = sam2.segment(&emb, &[pt], Some(b), rgb.width(), rgb.height())?;
            results.push((person, seg.mask));
        }

        let overlay = passersby_overlay_data_url(rgb.width(), rgb.height(), &results, None)?;
        let candidates_json: Vec<_> = results.iter().map(|(p, _)| p).collect();
        let payload = serde_json::json!({
            "candidates": candidates_json,
            "overlayDataUrl": overlay,
        });
        self.last_passersby = results;
        Ok(payload)
    }

    /// Re-render passerby highlight overlay after user toggles which candidate IDs to erase.
    pub fn render_passerby_overlay(&self, width: u32, height: u32, selected_ids: &[usize]) -> Result<Option<String>> {
        if self.last_passersby.is_empty() {
            return Ok(None);
        }
        Ok(Some(passersby_overlay_data_url(
            width,
            height,
            &self.last_passersby,
            Some(selected_ids),
        )?))
    }

    /// Erase selected passerby candidates with foot-shadow extension while strictly protecting
    /// all unselected (main-subject) person masks.
    pub fn erase_passersby(
        &mut self,
        models_dir: &Path,
        rgb: &RgbImage,
        selected_ids: &[usize],
        dilate_px: Option<u32>,
    ) -> Result<Vec<AiInpaintPatch>> {
        anyhow::ensure!(!self.last_passersby.is_empty(), "请先运行「检测路人」");
        let mut to_erase: Vec<(GrayImage, [f32; 4])> = Vec::new();
        let mut protected: Vec<GrayImage> = Vec::new();
        for (person, mask) in &self.last_passersby {
            if selected_ids.contains(&person.id) {
                to_erase.push((mask.clone(), person.bbox_norm));
            } else {
                protected.push(mask.clone());
            }
        }
        anyhow::ensure!(!to_erase.is_empty(), "未选择需要消除的路人");

        let (w, h) = rgb.dimensions();
        let combined_erase = combine_passerby_masks(w, h, &to_erase, &protected);
        let mut combined_protect = GrayImage::new(w, h);
        for pm in &protected {
            for y in 0..h.min(pm.height()) {
                for x in 0..w.min(pm.width()) {
                    if pm.get_pixel(x, y)[0] > 127 {
                        combined_protect.put_pixel(x, y, image::Luma([255]));
                    }
                }
            }
        }

        let default_dil = ((w.min(h) as f32) * 0.011).round().clamp(6.0, 16.0) as u32;
        let dil = dilate_px.unwrap_or(default_dil);
        let lama = self.ensure_lama(models_dir)?;
        let adaptive = lama.inpaint_adaptive(rgb, &combined_erase, Some(&combined_protect), dil)?;
        self.sam2_emb = None;
        self.last_passersby.clear();
        Ok(adaptive
            .into_iter()
            .map(|p| AiInpaintPatch {
                rect_norm: p.rect_norm,
                width: p.rgba.width(),
                height: p.rgba.height(),
                rgba: p.rgba.into_raw(),
            })
            .collect())
    }
}

/// Convert a binary mask into a compact (max 768px) translucent RGBA overlay PNG data URL
/// with a crisp 2px outline for snappy React canvas rendering.
fn mask_to_overlay_data_url(mask: &GrayImage, fill: [u8; 4], border: [u8; 4]) -> Result<String> {
    let (mw, mh) = mask.dimensions();
    let max_edge = 768u32;
    let scale = (max_edge as f32 / mw.max(mh).max(1) as f32).min(1.0);
    let ow = ((mw as f32 * scale).round() as u32).max(1);
    let oh = ((mh as f32 * scale).round() as u32).max(1);
    let small = if ow == mw && oh == mh {
        mask.clone()
    } else {
        image::imageops::resize(mask, ow, oh, image::imageops::FilterType::Nearest)
    };
    let mut rgba = RgbaImage::new(ow, oh);
    for y in 0..oh {
        for x in 0..ow {
            if small.get_pixel(x, y)[0] <= 127 {
                continue;
            }
            let is_edge = x == 0
                || y == 0
                || x + 1 == ow
                || y + 1 == oh
                || small.get_pixel(x - 1, y)[0] <= 127
                || small.get_pixel(x + 1, y)[0] <= 127
                || small.get_pixel(x, y - 1)[0] <= 127
                || small.get_pixel(x, y + 1)[0] <= 127;
            rgba.put_pixel(x, y, image::Rgba(if is_edge { border } else { fill }));
        }
    }
    encode_rgba_png_data_url(&rgba)
}

fn passersby_overlay_data_url(
    w: u32,
    h: u32,
    items: &[(ScoredPerson, GrayImage)],
    override_selected: Option<&[usize]>,
) -> Result<String> {
    let max_edge = 768u32;
    let scale = (max_edge as f32 / w.max(h).max(1) as f32).min(1.0);
    let ow = ((w as f32 * scale).round() as u32).max(1);
    let oh = ((h as f32 * scale).round() as u32).max(1);
    let mut rgba = RgbaImage::new(ow, oh);

    for (person, mask) in items {
        let is_erase = override_selected
            .map(|ids| ids.contains(&person.id))
            .unwrap_or(person.is_passerby);
        let (fill, border) = if is_erase {
            ([238, 43, 91, 135], [255, 105, 145, 240]) // crimson = passerby to erase
        } else {
            ([46, 204, 113, 35], [64, 232, 138, 210]) // subtle emerald outline = protected hero
        };
        let small = image::imageops::resize(mask, ow, oh, image::imageops::FilterType::Nearest);
        for y in 0..oh {
            for x in 0..ow {
                if small.get_pixel(x, y)[0] <= 127 {
                    continue;
                }
                let is_edge = x == 0
                    || y == 0
                    || x + 1 == ow
                    || y + 1 == oh
                    || small.get_pixel(x - 1, y)[0] <= 127
                    || small.get_pixel(x + 1, y)[0] <= 127
                    || small.get_pixel(x, y - 1)[0] <= 127
                    || small.get_pixel(x, y + 1)[0] <= 127;
                rgba.put_pixel(x, y, image::Rgba(if is_edge { border } else { fill }));
            }
        }
    }
    encode_rgba_png_data_url(&rgba)
}

fn encode_rgba_png_data_url(rgba: &RgbaImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(rgba.clone())
        .write_to(&mut buf, ImageFormat::Png)
        .context("encode overlay PNG")?;
    Ok(format!("data:image/png;base64,{}", base64_encode(buf.get_ref())))
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}
