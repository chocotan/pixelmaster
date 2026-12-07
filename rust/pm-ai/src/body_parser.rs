//! Sapiens2 body-part segmentation (Goliath 29 classes, 768x1024 input).
//! Per-person crop parsing: every detected person box is parsed on its own
//! crop at 1K-class resolution, which yields instance separation and fine
//! edges in a single step — no pose-ownership voting, no chroma skin growing.

use std::collections::VecDeque;

use anyhow::{Context, Result};
use image::RgbImage;
use ndarray::Array4;
use ort::session::Session;

use crate::{pose::PoseInstance, Face};

const INPUT_W: u32 = 768;
const INPUT_H: u32 = 1024;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

// Sapiens2 Goliath-29 classes: 0 background, 1 apparel, 2 eyeglass,
// 3 face_neck, 4 hair, 5..23 body/clothing, 24/25 lips, 26/27 teeth,
// 28 tongue.
const CLS_FACE_NECK: u8 = 3;
const CLS_HAIR: u8 = 4;
const TEETH_CLASSES: &[u8] = &[26, 27];
const MOUTH_CLASSES: &[u8] = &[24, 25, 26, 27, 28];
const BACKGROUND_CHANNEL: usize = 11;
/// Skin = face_neck + torso + hands + arms + legs + feet.
const SKIN_CLASSES: &[u8] = &[5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 20, 21, 22];
/// Clothes = apparel + upper/lower clothing + shoes + socks.
const CLOTHES_CLASSES: &[u8] = &[1, 9, 10, 13, 18, 19, 23];

pub const LOCAL_TONE_PERSON_SLOTS: usize = 4;
pub const LOCAL_TONE_SEMANTICS: usize = 17;
pub const LOCAL_TONE_CHANNELS: usize = LOCAL_TONE_PERSON_SLOTS * LOCAL_TONE_SEMANTICS;

/// Stable ABI order. New semantics append so persisted indices keep meaning.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(usize)]
pub enum LocalToneSemantic {
    WholePerson = 0,
    Clothes = 1,
    AllSkin = 2,
    FaceSkin = 3,
    BodySkin = 4,
    Hair = 5,
    Brows = 6,
    Eyes = 7,
    Lips = 8,
    Teeth = 9,
    Mouth = 10,
    Background = 11,
    AllFace = 12,
    NeckSkin = 13,
    OralCavity = 14,
    EyeWhite = 15,
    Iris = 16,
}

/// One parsed person crop: class map at model output resolution plus the
/// crop rect in source-image pixels.
#[derive(Debug)]
pub struct PersonCrop {
    pub rect: [u32; 4], // x0, y0, x1, y1
    pub classes: Vec<u8>,
    /// Class-major logits at out_width x out_height. Semantic masks interpolate
    /// these continuous values before argmax, matching the official pipeline.
    pub logits: Vec<f32>,
    pub out_width: u32,
    pub out_height: u32,
}

pub struct BodyParser {
    session: Session,
    cached_frame: Option<PersonCrop>,
}

impl BodyParser {
    pub fn new(model_path: &str) -> Result<Self> {
        Ok(Self {
            session: crate::session::pm_session(model_path)?,
            cached_frame: None,
        })
    }

    /// Parse one person crop. bbox in image pixels (expanded + aspect-padded).
    pub fn parse_crop(&mut self, img: &RgbImage, bbox: [f32; 4]) -> Result<PersonCrop> {
        let rect = person_rect(bbox, img.width(), img.height());
        let (x0, y0, x1, y1) = (rect[0], rect[1], rect[2], rect[3]);
        let crop = image::imageops::crop_imm(img, x0, y0, x1 - x0, y1 - y0).to_image();
        let resized = image::imageops::resize(
            &crop,
            INPUT_W,
            INPUT_H,
            image::imageops::FilterType::Triangle,
        );
        let mut input = Array4::<f32>::zeros((1, 3, INPUT_H as usize, INPUT_W as usize));
        for y in 0..INPUT_H {
            for x in 0..INPUT_W {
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
            .map_err(|e| anyhow::anyhow!("sapiens seg run: {e:?}"))?;
        let (_, value) = outputs.iter().next().context("sapiens seg has no output")?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        anyhow::ensure!(
            dims.len() == 4 && dims[1] == 29,
            "unexpected sapiens seg output {dims:?}"
        );
        let (oh, ow) = (dims[2], dims[3]);
        let mut classes = vec![0u8; oh * ow];
        for i in 0..oh * ow {
            let mut best = 0usize;
            let mut best_v = f32::MIN;
            for c in 0..29 {
                let v = data[c * oh * ow + i];
                if v > best_v {
                    best_v = v;
                    best = c;
                }
            }
            classes[i] = best as u8;
        }
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let mut histogram = [0usize; 29];
            for class in &classes {
                histogram[*class as usize] += 1;
            }
            let present: Vec<_> = histogram
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(c, n)| (c, *n))
                .collect();
            eprintln!("[sapiens] classes={present:?}");
        }
        Ok(PersonCrop {
            rect,
            classes,
            logits: data.to_vec(),
            out_width: ow as u32,
            out_height: oh as u32,
        })
    }

    /// Detect person boxes from the Sapiens2 foreground map for top-down pose.
    pub fn person_boxes(&mut self, img: &RgbImage) -> Result<Vec<[f32; 4]>> {
        let crop = self.parse_frame(img)?;
        let [x0, y0, x1, y1] = crop.rect;
        let (ow, oh) = (crop.out_width as usize, crop.out_height as usize);
        let min_area = (ow * oh / 500).max(64);
        let mut seen = vec![false; crop.classes.len()];
        let mut boxes = Vec::new();
        for start in 0..crop.classes.len() {
            if seen[start] || crop.classes[start] == 0 {
                continue;
            }
            seen[start] = true;
            let mut queue = VecDeque::from([start]);
            let (mut min_x, mut min_y, mut max_x, mut max_y, mut area) =
                (start % ow, start / ow, start % ow, start / ow, 0usize);
            while let Some(index) = queue.pop_front() {
                area += 1;
                let (x, y) = (index % ow, index / ow);
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx >= ow || ny >= oh {
                        continue;
                    }
                    let next = ny * ow + nx;
                    if !seen[next] && crop.classes[next] != 0 {
                        seen[next] = true;
                        queue.push_back(next);
                    }
                }
            }
            if area < min_area {
                continue;
            }
            let sx = (x1 - x0) as f32 / ow as f32;
            let sy = (y1 - y0) as f32 / oh as f32;
            boxes.push([
                x0 as f32 + min_x as f32 * sx,
                y0 as f32 + min_y as f32 * sy,
                x0 as f32 + (max_x + 1) as f32 * sx,
                y0 as f32 + (max_y + 1) as f32 * sy,
            ]);
        }
        boxes.sort_by(|left, right| {
            let la = (left[2] - left[0]) * (left[3] - left[1]);
            let ra = (right[2] - right[0]) * (right[3] - right[1]);
            ra.total_cmp(&la)
        });
        boxes.truncate(LOCAL_TONE_PERSON_SLOTS);
        self.cached_frame = Some(crop);
        Ok(boxes)
    }

    /// Whole-frame parse (debug tooling and the no-pose fallback).
    pub fn parse_frame(&mut self, img: &RgbImage) -> Result<PersonCrop> {
        self.parse_crop(img, [0.0, 0.0, img.width() as f32, img.height() as f32])
    }

    /// Parse every face-associated pose on its own crop and compose the
    /// person-major tone bank (4 slots x 5 semantics) plus the RGBA all-skin
    /// compatibility view. With no usable poses, slot 0 holds the whole frame.
    pub fn parse_persons(
        &mut self,
        img: &RgbImage,
        poses: &[PoseInstance],
        faces: &[Face],
    ) -> BodyInstances {
        let (iw, ih) = img.dimensions();
        let pixel_count = iw as usize * ih as usize;
        let mut bank = vec![0u8; pixel_count * LOCAL_TONE_CHANNELS];
        let mut rgba = vec![0u8; pixel_count * LOCAL_TONE_PERSON_SLOTS];
        let mut slot_face_indices = [-1; LOCAL_TONE_PERSON_SLOTS];

        let mut selected: Vec<&PoseInstance> = poses
            .iter()
            .filter(|pose| {
                pose.face_index.is_some_and(|index| {
                    index < faces.len() && faces[index].person_id == Some(pose.person_id)
                })
            })
            .collect();
        selected.sort_by_key(|pose| pose.person_id);
        selected.truncate(LOCAL_TONE_PERSON_SLOTS);

        if selected.is_empty() {
            let crop = self
                .cached_frame
                .take()
                .filter(|crop| crop.rect == [0, 0, iw, ih])
                .map(Ok)
                .unwrap_or_else(|| self.parse_frame(img));
            if let Ok(crop) = crop {
                compose_crop(&mut bank, &mut rgba, 0, iw, ih, &crop, Some(img));
            }
            finalize_background(&mut bank, iw, ih);
            return BodyInstances {
                rgba,
                local_tone_bank: bank,
                slot_face_indices,
                legacy: true,
            };
        }

        if selected.len() == 1 {
            slot_face_indices[0] = selected[0].face_index.unwrap() as i32;
            let crop = self
                .cached_frame
                .take()
                .filter(|crop| crop.rect == [0, 0, iw, ih])
                .map(Ok)
                .unwrap_or_else(|| self.parse_frame(img));
            if let Ok(crop) = crop {
                compose_crop(&mut bank, &mut rgba, 0, iw, ih, &crop, Some(img));
            }
            finalize_background(&mut bank, iw, ih);
            return BodyInstances {
                rgba,
                local_tone_bank: bank,
                slot_face_indices,
                legacy: false,
            };
        }

        self.cached_frame.take();
        for (slot, pose) in selected.iter().enumerate() {
            slot_face_indices[slot] = pose.face_index.unwrap() as i32;
            if let Ok(crop) = self.parse_crop(img, pose.bbox) {
                compose_crop(&mut bank, &mut rgba, slot, iw, ih, &crop, Some(img));
            }
        }
        finalize_background(&mut bank, iw, ih);
        BodyInstances {
            rgba,
            local_tone_bank: bank,
            slot_face_indices,
            legacy: false,
        }
    }
}

impl crate::tensor_boundary::PreparedModelExecutor for BodyParser {
    fn model(&self) -> pm_render_contract::TensorModel {
        pm_render_contract::TensorModel::BodyParser
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> Result<pm_render_contract::SealedTensorBundle> {
        crate::tensor_boundary::execute_single_input_session(
            &mut self.session,
            pm_render_contract::TensorModel::BodyParser,
            prepared,
        )
    }
}

#[derive(Debug, Clone)]
pub struct BodyInstances {
    /// Interleaved RGBA all-skin mask; each channel is one person slot.
    pub rgba: Vec<u8>,
    /// Interleaved person-major local-tone semantic bank (4 people x 5 semantics).
    pub local_tone_bank: Vec<u8>,
    /// Face index associated with each channel, or -1 when unused.
    pub slot_face_indices: [i32; 4],
    /// True when no pose association exists and slot 0 holds the whole frame.
    pub legacy: bool,
}

/// Expand a person bbox by an 8% margin and pad to the 3:4 model aspect,
/// clamped to image bounds.
fn person_rect(bbox: [f32; 4], iw: u32, ih: u32) -> [u32; 4] {
    let (iw, ih) = (iw as f32, ih as f32);
    let margin_x = (bbox[2] - bbox[0]) * 0.08;
    let margin_y = (bbox[3] - bbox[1]) * 0.08;
    let mut x0 = (bbox[0] - margin_x).max(0.0);
    let mut y0 = (bbox[1] - margin_y).max(0.0);
    let mut x1 = (bbox[2] + margin_x).min(iw);
    let mut y1 = (bbox[3] + margin_y).min(ih);
    // Pad to 3:4 (w:h) around the centre, staying inside the image.
    let (w, h) = (x1 - x0, y1 - y0);
    if w * 4.0 < h * 3.0 {
        let target = (h * 0.75).min(iw);
        let cx = (x0 + x1) * 0.5;
        x0 = (cx - target * 0.5).max(0.0);
        x1 = (x0 + target).min(iw);
        x0 = (x1 - target).max(0.0);
    } else {
        let target = (w / 0.75).min(ih);
        let cy = (y0 + y1) * 0.5;
        y0 = (cy - target * 0.5).max(0.0);
        y1 = (y0 + target).min(ih);
        y0 = (y1 - target).max(0.0);
    }
    let rect = [x0.floor(), y0.floor(), x1.ceil(), y1.ceil()];
    [
        rect[0] as u32,
        rect[1] as u32,
        (rect[2] as u32).max(rect[0] as u32 + 8).min(iw as u32),
        (rect[3] as u32).max(rect[1] as u32 + 8).min(ih as u32),
    ]
}

fn class_plane(classes: &[u8], keep: &[u8]) -> Vec<u8> {
    classes
        .iter()
        .map(|class| u8::from(keep.contains(class)) * 255)
        .collect()
}

/// Match the official Sapiens2 order: bilinearly sample all logits at the
/// destination coordinate, then choose the winning class.

fn semantic_probability_planes(crop: &PersonCrop, width: u32, height: u32) -> [Vec<u8>; 7] {
    let source_width = crop.out_width as usize;
    let source_height = crop.out_height as usize;
    let source_plane = source_width * source_height;
    let classes = [
        (1..29).collect::<Vec<_>>(),
        CLOTHES_CLASSES.to_vec(),
        SKIN_CLASSES.to_vec(),
        vec![CLS_FACE_NECK],
        vec![CLS_HAIR],
        TEETH_CLASSES.to_vec(),
        MOUTH_CLASSES.to_vec(),
    ];
    if crop.logits.len() != 29 * source_plane {
        return classes.map(|classes| {
            upsample_mask_nearest(
                &class_plane(&crop.classes, &classes),
                source_width,
                source_height,
                width,
                height,
            )
        });
    }

    // Match model-eval: interpolate continuous logits first, then choose the
    // winning class. This gives a high-resolution boundary without adding any
    // expansion, feathering, or inward shrink.
    let mut output =
        std::array::from_fn::<_, 7, _>(|_| vec![0u8; width as usize * height as usize]);
    for y in 0..height as usize {
        let sy = ((y as f32 + 1.5) * source_height as f32 / height as f32 - 0.5)
            .clamp(0.0, source_height.saturating_sub(1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(source_height - 1);
        let ty = sy - y0 as f32;
        for x in 0..width as usize {
            let sx = ((x as f32 + 1.5) * source_width as f32 / width as f32 - 0.5)
                .clamp(0.0, source_width.saturating_sub(1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(source_width - 1);
            let tx = sx - x0 as f32;
            let sample = |class: usize| {
                let base = class * source_plane;
                let top = crop.logits[base + y0 * source_width + x0] * (1.0 - tx)
                    + crop.logits[base + y0 * source_width + x1] * tx;
                let bottom = crop.logits[base + y1 * source_width + x0] * (1.0 - tx)
                    + crop.logits[base + y1 * source_width + x1] * tx;
                top * (1.0 - ty) + bottom * ty
            };
            let mut winner = 0usize;
            let mut maximum = f32::NEG_INFINITY;
            for class in 0..29 {
                let value = sample(class);
                if value > maximum {
                    maximum = value;
                    winner = class;
                }
            }
            let pixel = y * width as usize + x;
            for (part, classes) in classes.iter().enumerate() {
                output[part][pixel] = u8::from(classes.contains(&(winner as u8))) * 255;
            }
        }
    }
    output
}

fn chamfer_distance(
    mask: &[u8],
    width: usize,
    height: usize,
    seed_inside: bool,
    limit: u16,
) -> Vec<u16> {
    let mut distance = mask
        .iter()
        .map(|value| {
            let inside = *value >= 128;
            if inside == seed_inside {
                0
            } else {
                limit
            }
        })
        .collect::<Vec<_>>();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let mut best = distance[index];
            if x > 0 {
                best = best.min(distance[index - 1].saturating_add(3));
            }
            if y > 0 {
                best = best.min(distance[index - width].saturating_add(3));
                if x > 0 {
                    best = best.min(distance[index - width - 1].saturating_add(4));
                }
                if x + 1 < width {
                    best = best.min(distance[index - width + 1].saturating_add(4));
                }
            }
            distance[index] = best;
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let index = y * width + x;
            let mut best = distance[index];
            if x + 1 < width {
                best = best.min(distance[index + 1].saturating_add(3));
            }
            if y + 1 < height {
                best = best.min(distance[index + width].saturating_add(3));
                if x > 0 {
                    best = best.min(distance[index + width - 1].saturating_add(4));
                }
                if x + 1 < width {
                    best = best.min(distance[index + width + 1].saturating_add(4));
                }
            }
            distance[index] = best;
        }
    }
    distance
}

/// Feather across the original boundary: `outward` pixels outside and
/// `inward` pixels inside. No pixel farther than `outward` receives coverage.
pub fn feather_mask(
    mask: &[u8],
    width: usize,
    height: usize,
    outward: usize,
    inward: usize,
) -> Vec<u8> {
    if mask.len() != width * height || width == 0 || height == 0 {
        return mask.to_vec();
    }
    let total = outward + inward;
    if total == 0 {
        return mask.to_vec();
    }
    let limit = ((total + 2) * 4).min(u16::MAX as usize) as u16;
    let distance_to_inside = chamfer_distance(mask, width, height, true, limit);
    let distance_to_outside = chamfer_distance(mask, width, height, false, limit);
    mask.iter()
        .enumerate()
        .map(|(index, original)| {
            let level = if *original >= 128 {
                outward as f32 * 3.0 + distance_to_outside[index] as f32
            } else {
                outward as f32 * 3.0 - distance_to_inside[index] as f32 + 3.0
            };
            (level / (total as f32 * 3.0) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect()
}

/// Normalized Cb/Cr of an sRGB pixel.
fn chroma(p: [u8; 3]) -> (f32, f32) {
    let r = p[0] as f32 / 255.0;
    let g = p[1] as f32 / 255.0;
    let b = p[2] as f32 / 255.0;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    ((b - y) * 0.5 + 0.5, (r - y) * 0.5 + 0.5)
}

/// Gaussian chroma distance to the face reference, 0..1.
fn skin_score(p: [u8; 3], ref_cb: f32, ref_cr: f32) -> f32 {
    let (cb, cr) = chroma(p);
    let d2 = (cb - ref_cb).powi(2) + (cr - ref_cr).powi(2);
    (-d2 / (2.0 * 0.09f32.powi(2))).exp()
}

/// Write one parsed crop into slot `slot` of the tone bank (max-composite so
/// overlapping persons keep their strongest claim). When the source image is
/// given, AllSkin is gated by chroma compatibility with the face_neck pixels
/// of this crop — dark tights and skin-toned prints are not skin.
fn compose_crop(
    bank: &mut [u8],
    rgba: &mut [u8],
    slot: usize,
    iw: u32,
    ih: u32,
    crop: &PersonCrop,
    img: Option<&RgbImage>,
) {
    let [x0, y0, x1, y1] = crop.rect;
    let (rw, rh) = (x1 - x0, y1 - y0);
    if rw == 0 || rh == 0 {
        return;
    }
    let (ow, oh) = (crop.out_width, crop.out_height);
    // Face chroma reference for the skin gate, sampled at face_neck pixels.
    let skin_ref = img.and_then(|img| {
        let mut cb_sum = 0.0f32;
        let mut cr_sum = 0.0f32;
        let mut n = 0usize;
        for (i, class) in crop.classes.iter().enumerate() {
            if *class != CLS_FACE_NECK {
                continue;
            }
            let mx = (i % ow as usize) as u32;
            let my = (i / ow as usize) as u32;
            let px = x0 + (mx * rw / ow).min(rw - 1);
            let py = y0 + (my * rh / oh).min(rh - 1);
            let (cb, cr) = chroma(img.get_pixel(px.min(iw - 1), py.min(ih - 1)).0);
            cb_sum += cb;
            cr_sum += cr;
            n += 1;
        }
        (n > 8).then_some((cb_sum / n as f32, cr_sum / n as f32))
    });
    let base = semantic_probability_planes(crop, rw, rh);
    // Interpret the requested 2px outward + 3px inward transition at the
    // Sapiens 1024px reference resolution, then scale to this source crop.
    // A 7008px source therefore uses roughly 14px outward and 21px inward.
    let width = rw as usize;
    let height = rh as usize;
    let scale = width.max(height) as f32 / INPUT_H as f32;
    let outward = (2.0 * scale).round().max(1.0) as usize;
    let inward = (3.0 * scale).round().max(1.0) as usize;
    let whole = feather_mask(&base[0], width, height, outward, inward);
    let clothes = feather_mask(&base[1], width, height, outward, inward);
    let body_skin = feather_mask(&base[2], width, height, outward, inward);
    let all_skin = body_skin.clone();
    let hair = feather_mask(&base[4], width, height, outward, inward);
    let zero = vec![0u8; width * height];
    let planes: [&[u8]; LOCAL_TONE_SEMANTICS] = [
        &whole,     // 0 整个人
        &clothes,   // 1 全部衣服
        &all_skin,  // 2 全部皮肤
        &zero,      // 3 面部皮肤：由 SegNeXt 写入
        &body_skin, // 4 身体皮肤
        &hair,      // 5 头发
        &zero,      // 6 眉毛：由 SegNeXt 写入
        &zero,      // 7 眼睛：由 SegNeXt 写入
        &zero,      // 8 嘴唇：由 SegNeXt 写入
        &zero,      // 9 牙齿：由 SegNeXt 写入
        &zero,      // 10 全部嘴巴：由 SegNeXt 写入
        &zero,      // 11 slot0 暂存人物并集，完成后替换为背景
        &zero,      // 12 全部面部：由 SegNeXt 写入
        &zero,      // 13 保留兼容槽；颈部由 SegNeXt 并入身体皮肤
        &zero,      // 14 全部口腔：由 SegNeXt 写入
        &zero,      // 15 眼白：由 SegNeXt 写入
        &zero,      // 16 虹膜：由 SegNeXt 写入
    ];
    for yy in 0..rh {
        for xx in 0..rw {
            let source = (yy * rw + xx) as usize;
            let pixel = ((y0 + yy) * iw + x0 + xx) as usize;
            let bank_base = pixel * LOCAL_TONE_CHANNELS + slot * LOCAL_TONE_SEMANTICS;
            for semantic in 0..LOCAL_TONE_SEMANTICS {
                let mut value = planes[semantic][source];
                if (semantic == LocalToneSemantic::AllSkin as usize
                    || semantic == LocalToneSemantic::BodySkin as usize)
                    && value > 0
                {
                    if let Some((ref_cb, ref_cr)) = skin_ref {
                        let score = skin_score(
                            img.expect("skin gate requires image")
                                .get_pixel(x0 + xx, y0 + yy)
                                .0,
                            ref_cb,
                            ref_cr,
                        );
                        value = if score >= 0.5 { value } else { 0 };
                    }
                }
                let channel = &mut bank[bank_base + semantic];
                *channel = (*channel).max(value);
                if semantic == LocalToneSemantic::AllSkin as usize {
                    let skin = &mut rgba[pixel * LOCAL_TONE_PERSON_SLOTS + slot];
                    *skin = (*skin).max(value);
                }
            }
            let seed = pixel * LOCAL_TONE_CHANNELS + BACKGROUND_CHANNEL;
            bank[seed] = bank[seed].max(base[0][source]);
        }
    }
    let _ = ih;
}

/// Overlay self-trained 22-class SegNeXt semantics onto one Sapiens person slot.
/// SegNeXt is authoritative for every face-domain class, including teeth.
pub fn compose_face_details(
    bank: &mut [u8],
    slot: usize,
    image_width: u32,
    image_height: u32,
    face: &crate::parser::FaceMask,
) {
    if slot >= LOCAL_TONE_PERSON_SLOTS
        || bank.len() != image_width as usize * image_height as usize * LOCAL_TONE_CHANNELS
        || face.soft_parts.len() != face.width as usize * face.height as usize
    {
        return;
    }
    let owned = [
        LocalToneSemantic::FaceSkin,
        LocalToneSemantic::Brows,
        LocalToneSemantic::Eyes,
        LocalToneSemantic::Lips,
        LocalToneSemantic::Teeth,
        LocalToneSemantic::Mouth,
        LocalToneSemantic::AllFace,
        LocalToneSemantic::NeckSkin,
        LocalToneSemantic::OralCavity,
        LocalToneSemantic::EyeWhite,
        LocalToneSemantic::Iris,
    ];
    for pixel in bank.chunks_exact_mut(LOCAL_TONE_CHANNELS) {
        let base = slot * LOCAL_TONE_SEMANTICS;
        for semantic in owned {
            pixel[base + semantic as usize] = 0;
        }
    }

    let [x0, y0, side] = face.rect;
    let width = side.min(image_width.saturating_sub(x0));
    let height = side.min(image_height.saturating_sub(y0));
    if width == 0 || height == 0 {
        return;
    }
    let source_width = face.width as usize;
    let source_height = face.height as usize;
    let parts: [Vec<u8>; crate::parser::SOFT_PARTS] =
        std::array::from_fn(|part| face.soft_parts.iter().map(|pixel| pixel[part]).collect());
    let parts =
        parts.map(|plane| upsample_mask(&plane, source_width, source_height, width, height));
    for y in 0..height {
        for x in 0..width {
            let source = (y * width + x) as usize;
            let pixel = ((y0 + y) * image_width + x0 + x) as usize;
            let base = pixel * LOCAL_TONE_CHANNELS + slot * LOCAL_TONE_SEMANTICS;
            let face_skin = parts[crate::parser::SOFT_FACE_SKIN][source];
            let neck_skin = parts[crate::parser::SOFT_NECK][source];
            let brows = parts[crate::parser::SOFT_BROWS][source];
            let eye_white = parts[crate::parser::SOFT_EYE_WHITE][source];
            let iris = parts[crate::parser::SOFT_IRIS][source];
            let eyes = eye_white.max(iris);
            let lips = parts[crate::parser::SOFT_LIPS][source];
            let oral_cavity = parts[crate::parser::SOFT_MOUTH][source];
            let all_face = parts[crate::parser::SOFT_ALL_FACE][source];
            let teeth = parts[crate::parser::SOFT_TEETH][source];
            let all_mouth = lips.max(oral_cavity).max(teeth);
            let body_skin = bank[base + LocalToneSemantic::BodySkin as usize].max(neck_skin);
            for (semantic, value) in [
                (LocalToneSemantic::FaceSkin, face_skin),
                (LocalToneSemantic::BodySkin, body_skin),
                (LocalToneSemantic::NeckSkin, neck_skin),
                (LocalToneSemantic::Brows, brows),
                (LocalToneSemantic::Eyes, eyes),
                (LocalToneSemantic::EyeWhite, eye_white),
                (LocalToneSemantic::Iris, iris),
                (LocalToneSemantic::Lips, lips),
                (LocalToneSemantic::Teeth, teeth),
                (LocalToneSemantic::Mouth, all_mouth),
                (LocalToneSemantic::AllFace, all_face),
                (LocalToneSemantic::OralCavity, oral_cavity),
            ] {
                bank[base + semantic as usize] = value;
            }
            bank[base + LocalToneSemantic::AllSkin as usize] = body_skin.max(face_skin);
        }
    }
}

fn finalize_background(bank: &mut [u8], width: u32, height: u32) {
    let pixels = width as usize * height as usize;
    if bank.len() != pixels * LOCAL_TONE_CHANNELS || pixels == 0 {
        return;
    }
    let hard_background = (0..pixels)
        .map(|pixel| 255 - bank[pixel * LOCAL_TONE_CHANNELS + BACKGROUND_CHANNEL])
        .collect::<Vec<_>>();
    let scale = width.max(height) as f32 / INPUT_H as f32;
    let outward = (2.0 * scale).round().max(1.0) as usize;
    let inward = (3.0 * scale).round().max(1.0) as usize;
    let background = feather_mask(
        &hard_background,
        width as usize,
        height as usize,
        outward,
        inward,
    );
    for (pixel, value) in background.into_iter().enumerate() {
        bank[pixel * LOCAL_TONE_CHANNELS + BACKGROUND_CHANNEL] = value;
    }
}

/// Nearest-neighbor upsample for hard class masks. It preserves the model's
/// argmax boundary without adding coverage between neighboring labels.
pub fn upsample_mask_nearest(plane: &[u8], sw: usize, sh: usize, iw: u32, ih: u32) -> Vec<u8> {
    if iw as usize == sw && ih as usize == sh {
        return plane.to_vec();
    }
    let image = image::GrayImage::from_raw(sw as u32, sh as u32, plane.to_vec())
        .expect("mask plane dimensions match");
    image::imageops::resize(&image, iw, ih, image::imageops::FilterType::Nearest).into_raw()
}

/// Bilinear upsample for continuous masks such as matting alpha.
pub fn upsample_mask(plane: &[u8], sw: usize, sh: usize, iw: u32, ih: u32) -> Vec<u8> {
    if iw as usize == sw && ih as usize == sh {
        return plane.to_vec();
    }
    let image = image::GrayImage::from_raw(sw as u32, sh as u32, plane.to_vec())
        .expect("mask plane dimensions match");
    image::imageops::resize(&image, iw, ih, image::imageops::FilterType::Triangle).into_raw()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn person_rect_expands_to_model_aspect_within_bounds() {
        // Tall thin person box in the middle of a wide image.
        let rect = person_rect([400.0, 100.0, 500.0, 900.0], 1600, 1000);
        let w = (rect[2] - rect[0]) as f32;
        let h = (rect[3] - rect[1]) as f32;
        assert!((w / h - 0.75).abs() < 0.02, "aspect {w}x{h}");
        assert!(rect[2] <= 1600 && rect[3] <= 1000);
    }

    #[test]
    fn person_rect_clamps_at_image_edges() {
        let rect = person_rect([0.0, 0.0, 100.0, 1000.0], 100, 1000);
        assert_eq!(rect[0], 0);
        assert!(rect[2] <= 100);
        assert!(rect[2] > rect[0]);
    }

    #[test]
    fn feather_mask_uses_two_pixels_outward_and_three_inward() {
        let mut plane = vec![0u8; 15 * 15];
        for y in 4..11 {
            for x in 4..11 {
                plane[y * 15 + x] = 255;
            }
        }
        let out = feather_mask(&plane, 15, 15, 2, 3);
        let row = 7 * 15;
        assert_eq!(out[row + 1], 0); // farther than two pixels outside
        assert!(out[row + 2] > 0); // second outside pixel
        assert!(out[row + 3] > out[row + 2]);
        assert!(out[row + 4] > out[row + 3]); // original boundary, softened inward
        assert!(out[row + 5] > out[row + 4]);
        assert_eq!(out[row + 6], 255); // three pixels inside
    }

    #[test]
    fn background_has_its_own_outward_and_inward_feather() {
        let width = 1024usize;
        let mut bank = vec![0u8; width * LOCAL_TONE_CHANNELS];
        for x in 200..800 {
            bank[x * LOCAL_TONE_CHANNELS + BACKGROUND_CHANNEL] = 255;
        }
        finalize_background(&mut bank, width as u32, 1);
        let value = |x: usize| bank[x * LOCAL_TONE_CHANNELS + BACKGROUND_CHANNEL];
        assert_eq!(value(196), 255);
        assert!(value(197) > value(198));
        assert!(value(198) > value(199));
        assert!(value(199) > value(200));
        assert!(value(200) > value(201));
        assert_eq!(value(202), 0);
    }

    #[test]
    fn removed_segface_channels_remain_zero() {
        let mut bank = vec![0u8; 4 * LOCAL_TONE_CHANNELS];
        let mut rgba = vec![0u8; 4 * LOCAL_TONE_PERSON_SLOTS];
        let crop = PersonCrop {
            rect: [0, 0, 2, 2],
            classes: vec![CLS_FACE_NECK; 4],
            logits: Vec::new(),
            out_width: 2,
            out_height: 2,
        };
        compose_crop(&mut bank, &mut rgba, 0, 2, 2, &crop, None);
        for semantic in [
            LocalToneSemantic::FaceSkin,
            LocalToneSemantic::Brows,
            LocalToneSemantic::Eyes,
            LocalToneSemantic::Lips,
        ] {
            assert_eq!(bank[semantic as usize], 0);
        }
        assert_eq!(bank[LocalToneSemantic::AllSkin as usize], 0);
        assert_eq!(bank[LocalToneSemantic::BodySkin as usize], 0);
    }

    #[test]
    fn segnext_is_authoritative_for_face_parts() {
        let mut bank = vec![0u8; LOCAL_TONE_CHANNELS];
        bank[LocalToneSemantic::Teeth as usize] = 128;
        let face = crate::parser::FaceMask {
            rect: [0, 0, 1],
            soft_parts: vec![[200, 180, 160, 140, 200, 220, 230, 240, 100, 80]],
            width: 1,
            height: 1,
        };
        compose_face_details(&mut bank, 0, 1, 1, &face);
        assert_eq!(bank[LocalToneSemantic::AllFace as usize], 230);
        assert_eq!(bank[LocalToneSemantic::FaceSkin as usize], 200);
        assert_eq!(bank[LocalToneSemantic::NeckSkin as usize], 180);
        assert_eq!(bank[LocalToneSemantic::BodySkin as usize], 180);
        assert_eq!(bank[LocalToneSemantic::Brows as usize], 160);
        assert_eq!(bank[LocalToneSemantic::Eyes as usize], 100);
        assert_eq!(bank[LocalToneSemantic::EyeWhite as usize], 100);
        assert_eq!(bank[LocalToneSemantic::Iris as usize], 80);
        assert_eq!(bank[LocalToneSemantic::Lips as usize], 200);
        assert_eq!(bank[LocalToneSemantic::Teeth as usize], 240);
        assert_eq!(bank[LocalToneSemantic::Mouth as usize], 240);
        assert_eq!(bank[LocalToneSemantic::OralCavity as usize], 220);
        assert_eq!(bank[LocalToneSemantic::AllSkin as usize], 200);
    }

    #[test]
    fn sapiens_face_parts_do_not_populate_local_face_channels() {
        for class in [24, 25, 26, 27, 28] {
            let mut bank = vec![0u8; 4 * LOCAL_TONE_CHANNELS];
            let mut rgba = vec![0u8; 4 * LOCAL_TONE_PERSON_SLOTS];
            let crop = PersonCrop {
                rect: [0, 0, 2, 2],
                classes: vec![class; 4],
                logits: Vec::new(),
                out_width: 2,
                out_height: 2,
            };
            compose_crop(&mut bank, &mut rgba, 0, 2, 2, &crop, None);
            assert_eq!(bank[LocalToneSemantic::Mouth as usize], 0);
            assert_eq!(bank[LocalToneSemantic::Teeth as usize], 0);
        }
    }

    #[test]
    fn compose_crop_max_composites_into_slot_channels() {
        let (iw, ih) = (8, 8);
        let pixel_count = 64;
        let mut bank = vec![0u8; pixel_count * LOCAL_TONE_CHANNELS];
        let mut rgba = vec![0u8; pixel_count * LOCAL_TONE_PERSON_SLOTS];
        // Crop covering the left half; every pixel is hair.
        let crop = PersonCrop {
            rect: [0, 0, 4, 8],
            classes: vec![CLS_HAIR; 4],
            logits: Vec::new(),
            out_width: 2,
            out_height: 2,
        };
        compose_crop(&mut bank, &mut rgba, 1, iw, ih, &crop, None);
        let pixel = 3 + 4 * iw as usize; // inside the crop, bottom row
        let base = pixel * LOCAL_TONE_CHANNELS + LOCAL_TONE_SEMANTICS;
        assert!(bank[base + LocalToneSemantic::WholePerson as usize] > 200);
        assert!(bank[base + LocalToneSemantic::Hair as usize] > 200);
        assert_eq!(bank[base + LocalToneSemantic::Clothes as usize], 0);
        let outside = 6 + 4 * iw as usize;
        assert_eq!(
            bank[outside * LOCAL_TONE_CHANNELS
                + LOCAL_TONE_SEMANTICS
                + LocalToneSemantic::Hair as usize],
            0
        );
    }
}
