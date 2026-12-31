//! Lightweight 12-class Scene & Pet semantic segmentation (`scene_pet_seg.onnx`).
//!
//! Covers non-portrait background regions and pets cleanly orthogonal to `BodyParser`:
//! `Background`, `Sky`, `Vegetation`, `Architecture`, `Water`, `GroundFloor`,
//! `RoadPavement`, `InteriorWall`, `Vehicle`, `FoodTabletop`, `Cat`, `Dog`.
//!
//! Model contract (`scene-pet-12-v1`):
//! - Input:  `rgb`    FP32 `[1, 3, 512, 512]` (aspect-preserving letterbox, `pad_rgb=[124,116,104]`,
//!   ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).
//! - Output: `logits` FP32 `[1, 12, 256, 256]` (12-class logits at stride 2).
//!
//! Combines exact inverse-letterbox bilinear upsampling with
//! `crate::guided_filter::fast_guided_filter_mask` for razor-sharp foliage, architecture,
//! and furry pet mask boundaries.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use image::{GrayImage, RgbImage};
use ndarray::Array4;
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::{TensorElementType, ValueType},
};
use serde::{Deserialize, Serialize};

use crate::guided_filter::fast_guided_filter_mask;

pub const MODEL_FILENAME: &str = "scene_pet_seg.onnx";
pub const SCHEMA_VERSION: &str = "scene-pet-12-v1";
pub const INPUT_W: u32 = 512;
pub const INPUT_H: u32 = 512;
pub const OUTPUT_W: u32 = 256;
pub const OUTPUT_H: u32 = 256;
pub const NUM_CLASSES: usize = 12;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const PAD_RGB: [u8; 3] = [124, 116, 104];

/// Default Guided Filter radius/regularization tuned for fine foliage, architecture, and pet fur.
pub const DEFAULT_GUIDED_RADIUS: usize = 8;
pub const DEFAULT_GUIDED_EPS: f32 = 1e-3;

/// Fixed 12-class semantic taxonomy matching `ml/config/scene_pet_seg/scene_pet_12_v1.json`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SceneClass {
    Background = 0,
    Sky = 1,
    Vegetation = 2,
    Architecture = 3,
    Water = 4,
    GroundFloor = 5,
    RoadPavement = 6,
    InteriorWall = 7,
    Vehicle = 8,
    FoodTabletop = 9,
    Cat = 10,
    Dog = 11,
}

impl SceneClass {
    pub const COUNT: usize = NUM_CLASSES;

    pub const ALL: [Self; NUM_CLASSES] = [
        Self::Background,
        Self::Sky,
        Self::Vegetation,
        Self::Architecture,
        Self::Water,
        Self::GroundFloor,
        Self::RoadPavement,
        Self::InteriorWall,
        Self::Vehicle,
        Self::FoodTabletop,
        Self::Cat,
        Self::Dog,
    ];

    /// All non-background selectable scene & pet classes (1..12).
    pub const SELECTABLE: [Self; NUM_CLASSES - 1] = [
        Self::Sky,
        Self::Vegetation,
        Self::Architecture,
        Self::Water,
        Self::GroundFloor,
        Self::RoadPavement,
        Self::InteriorWall,
        Self::Vehicle,
        Self::FoodTabletop,
        Self::Cat,
        Self::Dog,
    ];

    /// Convenience preset combining both pet classes (`Cat` + `Dog`).
    pub const PETS: [Self; 2] = [Self::Cat, Self::Dog];

    #[inline]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_u8(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::Background),
            1 => Some(Self::Sky),
            2 => Some(Self::Vegetation),
            3 => Some(Self::Architecture),
            4 => Some(Self::Water),
            5 => Some(Self::GroundFloor),
            6 => Some(Self::RoadPavement),
            7 => Some(Self::InteriorWall),
            8 => Some(Self::Vehicle),
            9 => Some(Self::FoodTabletop),
            10 => Some(Self::Cat),
            11 => Some(Self::Dog),
            _ => None,
        }
    }

    #[inline]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::Sky => "sky",
            Self::Vegetation => "vegetation",
            Self::Architecture => "architecture",
            Self::Water => "water",
            Self::GroundFloor => "ground_floor",
            Self::RoadPavement => "road_pavement",
            Self::InteriorWall => "interior_wall",
            Self::Vehicle => "vehicle",
            Self::FoodTabletop => "food_tabletop",
            Self::Cat => "cat",
            Self::Dog => "dog",
        }
    }

    #[inline]
    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Background => "背景/其他",
            Self::Sky => "天空",
            Self::Vegetation => "植物",
            Self::Architecture => "建筑",
            Self::Water => "水体",
            Self::GroundFloor => "地面/地板",
            Self::RoadPavement => "道路/路面",
            Self::InteriorWall => "室内墙面",
            Self::Vehicle => "车辆",
            Self::FoodTabletop => "美食/桌面",
            Self::Cat => "猫咪",
            Self::Dog => "狗狗",
        }
    }

    #[inline]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Background => "Background / Other",
            Self::Sky => "Sky",
            Self::Vegetation => "Vegetation",
            Self::Architecture => "Architecture",
            Self::Water => "Water",
            Self::GroundFloor => "Ground / Floor",
            Self::RoadPavement => "Road / Pavement",
            Self::InteriorWall => "Interior Wall",
            Self::Vehicle => "Vehicle",
            Self::FoodTabletop => "Food / Tabletop",
            Self::Cat => "Cat",
            Self::Dog => "Dog",
        }
    }
}

/// Exact aspect-preserving letterbox geometry between source image and `512x512` input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LetterboxGeometry {
    pub src_width: u32,
    pub src_height: u32,
    pub pad_left: u32,
    pub pad_top: u32,
    pub resized_width: u32,
    pub resized_height: u32,
}

impl LetterboxGeometry {
    pub fn compute(src_width: u32, src_height: u32) -> Result<Self> {
        ensure!(
            src_width > 0 && src_height > 0,
            "scene_seg requires non-empty source image"
        );
        let scale = (INPUT_W as f64 / src_width as f64).min(INPUT_H as f64 / src_height as f64);
        let resized_width = ((src_width as f64 * scale).round() as u32).clamp(1, INPUT_W);
        let resized_height = ((src_height as f64 * scale).round() as u32).clamp(1, INPUT_H);
        let pad_left = (INPUT_W - resized_width) / 2;
        let pad_top = (INPUT_H - resized_height) / 2;
        Ok(Self {
            src_width,
            src_height,
            pad_left,
            pad_top,
            resized_width,
            resized_height,
        })
    }
}

/// Dense 12-class probability output at `256x256` with exact source letterbox geometry.
#[derive(Clone, Debug)]
pub struct SceneSegOutput {
    /// Class-major softmax probabilities `[12, OUTPUT_H, OUTPUT_W]` in `[0, 1]`.
    pub probs: Vec<f32>,
    /// Per-class fractional area coverage `[0, 1]` inside the valid (unpadded) image region.
    pub class_coverage: [f32; NUM_CLASSES],
    pub out_width: u32,
    pub out_height: u32,
    pub geometry: LetterboxGeometry,
}

impl SceneSegOutput {
    /// Return all non-background classes whose valid image coverage meets `min_coverage`.
    pub fn detected_classes(&self, min_coverage: f32) -> Vec<(SceneClass, f32)> {
        let mut found: Vec<(SceneClass, f32)> = SceneClass::SELECTABLE
            .iter()
            .copied()
            .filter_map(|cls| {
                let cov = self.class_coverage[cls.as_usize()];
                (cov >= min_coverage).then_some((cls, cov))
            })
            .collect();
        found.sort_by(|a, b| b.1.total_cmp(&a.1));
        found
    }

    /// Project a single class (or additive union of classes) back to `(dst_w, dst_h)` using
    /// exact center-aligned inverse-letterbox bilinear interpolation (`[0, 1]` f32 plane).
    pub fn project_classes_f32(&self, classes: &[SceneClass], dst_w: u32, dst_h: u32) -> Vec<f32> {
        let (dw, dh) = (dst_w as usize, dst_h as usize);
        if dw == 0 || dh == 0 || classes.is_empty() {
            return vec![0.0_f32; dw * dh];
        }
        let ow = self.out_width as usize;
        let oh = self.out_height as usize;
        let plane = ow * oh;

        // Combine requested class probabilities on the compact 256x256 output grid first.
        let mut combined = vec![0.0_f32; plane];
        for &cls in classes {
            let offset = cls.as_usize() * plane;
            let src = &self.probs[offset..offset + plane];
            for i in 0..plane {
                combined[i] = (combined[i] + src[i]).min(1.0);
            }
        }
        // Suppress false sky reflections on water in the lower half when selecting Sky without Water.
        if classes.contains(&SceneClass::Sky) && !classes.contains(&SceneClass::Water) {
            suppress_water_reflection_sky(
                &mut combined,
                &self.probs[SceneClass::Water.as_usize() * plane
                    ..SceneClass::Water.as_usize() * plane + plane],
                ow,
                oh,
            );
        }

        let sx_out = self.out_width as f32 / INPUT_W as f32;
        let sy_out = self.out_height as f32 / INPUT_H as f32;
        let ox0 = self.geometry.pad_left as f32 * sx_out;
        let oy0 = self.geometry.pad_top as f32 * sy_out;
        let ow_valid = (self.geometry.resized_width as f32 * sx_out).max(1.0);
        let oh_valid = (self.geometry.resized_height as f32 * sy_out).max(1.0);
        let max_ox = (ow - 1) as f32;
        let max_oy = (oh - 1) as f32;

        let mut out = vec![0.0_f32; dw * dh];
        for y in 0..dh {
            let fy = (oy0 + ((y as f32 + 0.5) / dh as f32) * oh_valid - 0.5).clamp(0.0, max_oy);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(oh - 1);
            let ty = fy - y0 as f32;
            let r0 = y0 * ow;
            let r1 = y1 * ow;
            let dst_row = y * dw;
            for x in 0..dw {
                let fx =
                    (ox0 + ((x as f32 + 0.5) / dw as f32) * ow_valid - 0.5).clamp(0.0, max_ox);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(ow - 1);
                let tx = fx - x0 as f32;
                let top = combined[r0 + x0] + (combined[r0 + x1] - combined[r0 + x0]) * tx;
                let bot = combined[r1 + x0] + (combined[r1 + x1] - combined[r1 + x0]) * tx;
                out[dst_row + x] = (top + (bot - top) * ty).clamp(0.0, 1.0);
            }
        }
        out
    }

    /// Produce a Guided-Filter refined soft alpha plane (`[0, 1]` f32) aligned to `guide_rgb`.
    pub fn classes_mask_refined_f32(
        &self,
        guide_rgb: &RgbImage,
        classes: &[SceneClass],
        radius: usize,
        eps: f32,
    ) -> Vec<f32> {
        let (w, h) = guide_rgb.dimensions();
        let coarse = self.project_classes_f32(classes, w, h);
        fast_guided_filter_mask(guide_rgb, &coarse, radius, eps)
    }

    /// Produce a Guided-Filter refined 8-bit soft alpha `GrayImage` for one scene/pet class.
    pub fn class_mask_refined(
        &self,
        guide_rgb: &RgbImage,
        class: SceneClass,
        radius: usize,
        eps: f32,
    ) -> GrayImage {
        self.classes_mask_refined(guide_rgb, &[class], radius, eps)
    }

    /// Produce a Guided-Filter refined 8-bit soft alpha `GrayImage` for a union of scene/pet classes.
    pub fn classes_mask_refined(
        &self,
        guide_rgb: &RgbImage,
        classes: &[SceneClass],
        radius: usize,
        eps: f32,
    ) -> GrayImage {
        let (w, h) = guide_rgb.dimensions();
        let refined = self.classes_mask_refined_f32(guide_rgb, classes, radius, eps);
        let raw: Vec<u8> = refined
            .into_iter()
            .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
            .collect();
        GrayImage::from_raw(w, h, raw).unwrap_or_else(|| GrayImage::new(w, h))
    }
}

/// ONNX Runtime inference wrapper for `scene_pet_seg.onnx`.
pub struct SceneSegmenter {
    session: Session,
}

impl SceneSegmenter {
    /// Load `scene_pet_seg.onnx` using the ultra-light 6-thread CPU ONNX Runtime session
    /// (`<= 10 MB`, `0 MB` GPU VRAM, `< 25 ms` on 6T CPU).
    pub fn new(model_path: &str) -> Result<Self> {
        Self::new_cpu(model_path)
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        Self::check_filename(model_path)?;
        let path = Path::new(model_path);
        ensure!(path.is_file(), "scene_pet_seg model missing: {model_path}");
        crate::session::ensure_ort_dylib()?;
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, 6);
        let session = Session::builder()?
            .with_no_environment_execution_providers()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_file(path)
            .with_context(|| format!("load scene_pet_seg ONNX {model_path}"))?;
        Self::from_session(session)
    }

    fn check_filename(path: &str) -> Result<()> {
        ensure!(
            Path::new(path).file_name().and_then(|s| s.to_str()) == Some(MODEL_FILENAME),
            "scene segmenter requires {MODEL_FILENAME}"
        );
        Ok(())
    }

    fn from_session(session: Session) -> Result<Self> {
        ensure!(
            session.inputs().len() == 1 && session.outputs().len() == 1,
            "scene_pet_seg expects 1 input ('rgb') and 1 output ('logits')"
        );
        let check = |outlet: &ort::value::Outlet, name: &str, expected: &[i64]| -> Result<()> {
            ensure!(
                outlet.name() == name,
                "scene_pet_seg tensor name mismatch: expected {name}, got {}",
                outlet.name()
            );
            ensure!(
                matches!(
                    outlet.dtype(),
                    ValueType::Tensor { ty, shape, .. }
                        if *ty == TensorElementType::Float32
                            && shape.iter().copied().eq(expected.iter().copied())
                ),
                "scene_pet_seg {name} must be fixed-shape FP32 {expected:?}"
            );
            Ok(())
        };
        check(
            &session.inputs()[0],
            "rgb",
            &[1, 3, INPUT_H as i64, INPUT_W as i64],
        )?;
        check(
            &session.outputs()[0],
            "logits",
            &[1, NUM_CLASSES as i64, OUTPUT_H as i64, OUTPUT_W as i64],
        )?;
        Ok(Self { session })
    }

    /// Segment a full image into 12 calibrated scene & pet probability planes (`256x256`).
    pub fn segment(&mut self, img: &RgbImage) -> Result<SceneSegOutput> {
        let geometry = LetterboxGeometry::compute(img.width(), img.height())?;
        let input = prepare_letterbox_input(img, geometry);
        let value = ort::value::Value::from_array(input)
            .map_err(|e| anyhow::anyhow!("scene_pet_seg input tensor: {e:?}"))?;

        let logits = crate::session::SessionRunExt::run_shrunk(
            &mut self.session,
            ort::inputs!["rgb" => value],
            |e| anyhow::anyhow!("scene_pet_seg inference: {e:?}"),
            |outputs| {
                let out_val = outputs
                    .get("logits")
                    .context("scene_pet_seg missing 'logits' output")?;
                let (shape, data) = out_val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("scene_pet_seg extract logits: {e:?}"))?;
                ensure!(
                    shape.iter().copied().eq([
                        1,
                        NUM_CLASSES as i64,
                        OUTPUT_H as i64,
                        OUTPUT_W as i64
                    ]),
                    "scene_pet_seg logits shape mismatch: {shape:?}"
                );
                ensure!(
                    data.iter().all(|v| v.is_finite()),
                    "scene_pet_seg logits contain non-finite values"
                );
                Ok(data.to_vec())
            },
        )?;

        let plane = (OUTPUT_W * OUTPUT_H) as usize;
        let mut probs = vec![0.0_f32; NUM_CLASSES * plane];

        // Numerically stable per-pixel softmax over 12 classes.
        for p in 0..plane {
            let mut max_v = f32::NEG_INFINITY;
            for c in 0..NUM_CLASSES {
                max_v = max_v.max(logits[c * plane + p]);
            }
            let mut sum = 0.0_f32;
            let mut exp_buf = [0.0_f32; NUM_CLASSES];
            for c in 0..NUM_CLASSES {
                let e = (logits[c * plane + p] - max_v).exp();
                exp_buf[c] = e;
                sum += e;
            }
            let inv = if sum > 1e-12 { 1.0 / sum } else { 0.0 };
            for c in 0..NUM_CLASSES {
                probs[c * plane + p] = exp_buf[c] * inv;
            }
        }

        // Compute valid-region coverage statistics (excluding letterbox bars).
        let sx = OUTPUT_W as f32 / INPUT_W as f32;
        let sy = OUTPUT_H as f32 / INPUT_H as f32;
        let ox0 = (geometry.pad_left as f32 * sx).round() as usize;
        let oy0 = (geometry.pad_top as f32 * sy).round() as usize;
        let ox1 = ((geometry.pad_left + geometry.resized_width) as f32 * sx)
            .round()
            .clamp((ox0 + 1) as f32, OUTPUT_W as f32) as usize;
        let oy1 = ((geometry.pad_top + geometry.resized_height) as f32 * sy)
            .round()
            .clamp((oy0 + 1) as f32, OUTPUT_H as f32) as usize;

        let mut class_counts = [0.0_f64; NUM_CLASSES];
        let mut valid_total = 0.0_f64;
        for y in oy0..oy1 {
            let row = y * OUTPUT_W as usize;
            for x in ox0..ox1 {
                let px = row + x;
                let mut best_c = 0usize;
                let mut best_p = probs[px];
                for c in 1..NUM_CLASSES {
                    let v = probs[c * plane + px];
                    if v > best_p {
                        best_p = v;
                        best_c = c;
                    }
                }
                class_counts[best_c] += 1.0;
                valid_total += 1.0;
            }
        }
        let mut class_coverage = [0.0_f32; NUM_CLASSES];
        if valid_total > 0.0 {
            for c in 0..NUM_CLASSES {
                class_coverage[c] = (class_counts[c] / valid_total) as f32;
            }
        }

        Ok(SceneSegOutput {
            probs,
            class_coverage,
            out_width: OUTPUT_W,
            out_height: OUTPUT_H,
            geometry,
        })
    }

    /// Convenience helper: segment and immediately extract a Guided-Filter refined mask for `class`.
    pub fn segment_class_mask(
        &mut self,
        img: &RgbImage,
        class: SceneClass,
    ) -> Result<GrayImage> {
        let out = self.segment(img)?;
        Ok(out.class_mask_refined(img, class, DEFAULT_GUIDED_RADIUS, DEFAULT_GUIDED_EPS))
    }
}

fn suppress_water_reflection_sky(sky: &mut [f32], water: &[f32], w: usize, h: usize) {
    if w == 0 || h == 0 || sky.len() != w * h || water.len() != w * h {
        return;
    }
    // Flood connected sky pixels seeded from the top 30% rows so contiguous true sky down
    // to a low horizon is never suppressed, while isolated lower water pockets are attenuated.
    let mut connected = vec![false; w * h];
    let mut queue = std::collections::VecDeque::new();
    let seed_rows = ((h * 30) / 100).max(1);
    for y in 0..seed_rows {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if sky[idx] >= 0.30 && !connected[idx] {
                connected[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx < w && ny < h {
                let nidx = ny * w + nx;
                if !connected[nidx] && sky[nidx] >= 0.35 && water[nidx] < 0.25 {
                    connected[nidx] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }
    let half_y = h / 2;
    for y in half_y..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if connected[idx] {
                continue;
            }
            let mut max_water = water[idx];
            if x > 0 {
                max_water = max_water.max(water[idx - 1]);
            }
            if x + 1 < w {
                max_water = max_water.max(water[idx + 1]);
            }
            if y > 0 {
                max_water = max_water.max(water[idx - w]);
            }
            let atten = (1.0 - max_water * 1.6).clamp(0.0, 1.0);
            sky[idx] *= atten * 0.5;
        }
    }
}

fn prepare_letterbox_input(img: &RgbImage, geom: LetterboxGeometry) -> Array4<f32> {
    let resized = if img.width() == geom.resized_width && img.height() == geom.resized_height {
        img.clone()
    } else {
        image::imageops::resize(
            img,
            geom.resized_width,
            geom.resized_height,
            image::imageops::FilterType::Triangle,
        )
    };

    let pad_norm = [
        (PAD_RGB[0] as f32 / 255.0 - MEAN[0]) / STD[0],
        (PAD_RGB[1] as f32 / 255.0 - MEAN[1]) / STD[1],
        (PAD_RGB[2] as f32 / 255.0 - MEAN[2]) / STD[2],
    ];
    let mut tensor = Array4::<f32>::zeros((1, 3, INPUT_H as usize, INPUT_W as usize));
    for c in 0..3 {
        tensor
            .slice_mut(ndarray::s![0, c, .., ..])
            .fill(pad_norm[c]);
    }
    let pl = geom.pad_left as usize;
    let pt = geom.pad_top as usize;
    let rw = geom.resized_width as usize;
    let rh = geom.resized_height as usize;
    let raw = resized.as_raw();
    for y in 0..rh {
        let dst_y = pt + y;
        let row = y * rw;
        for x in 0..rw {
            let dst_x = pl + x;
            let off = (row + x) * 3;
            tensor[[0, 0, dst_y, dst_x]] = (raw[off] as f32 / 255.0 - MEAN[0]) / STD[0];
            tensor[[0, 1, dst_y, dst_x]] = (raw[off + 1] as f32 / 255.0 - MEAN[1]) / STD[1];
            tensor[[0, 2, dst_y, dst_x]] = (raw[off + 2] as f32 / 255.0 - MEAN[2]) / STD[2];
        }
    }
    tensor
}
