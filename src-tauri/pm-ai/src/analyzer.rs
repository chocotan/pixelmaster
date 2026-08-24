//! Reusable native photo analysis over an engine-decoded image.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::{
    body_parser::{self, BodyParser},
    landmark::Landmark106,
    matting::{self, Matting},
    parser::{self, FaceParser},
    pose::{self, PoseEstimator, PoseInstance},
    scrfd::Scrfd,
    AIContext, Face,
};

const ANALYSIS_MAX_EDGE: u32 = 1024;
const SCRFD_MODEL: &str = "scrfd_2.5g_bnkps.onnx";
const LANDMARK_MODEL: &str = "landmark_2d106.onnx";
const POSE_MODEL: &str = "yolov8n_pose.onnx";
const FACE_PARSER_MODEL: &str = "face_parsing_resnet18.onnx";
const BODY_PARSER_MODELS: [&str; 2] = ["fashn_human_parser.onnx", "schp_atr18_int8.onnx"];
const MATTING_MODELS: [&str; 2] = ["birefnet_portrait.onnx", "modnet_portrait_matting.onnx"];
const MODEL_REVISION: &str = "scrfd_2.5g+lm106+pose17+person-mask-v4+fashn+birefnet";

/// Complete native analysis payload for one decoded photo.
#[derive(Debug, Clone)]
pub struct PhotoAnalysis {
    /// Geometry metadata in source-image coordinates.
    pub context: AIContext,
    pub source_width: u32,
    pub source_height: u32,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub person_count: u32,
    /// Proxy-sized interleaved RGBA face semantics.
    pub face_mask_rgba: Option<Vec<u8>>,
    /// Proxy-sized interleaved person-major bank: 4 people x 5 semantics.
    pub local_tone_bank: Option<Vec<u8>>,
    /// Person slot -> face index, -1 when the slot is unused.
    pub slot_faces: [i32; 4],
}

enum OptionalModel<T> {
    Unloaded,
    Ready(T),
    Unavailable,
}

/// Lazily loaded native model set rooted at an explicit model directory.
pub struct NativePhotoAnalyzer {
    models_dir: PathBuf,
    scrfd: Option<Scrfd>,
    landmark: OptionalModel<Landmark106>,
    pose: OptionalModel<PoseEstimator>,
    face_parser: OptionalModel<FaceParser>,
    body_parser: OptionalModel<BodyParser>,
    matting: OptionalModel<Matting>,
}

impl NativePhotoAnalyzer {
    pub fn new(models_dir: impl Into<PathBuf>) -> Self {
        Self {
            models_dir: models_dir.into(),
            scrfd: None,
            landmark: OptionalModel::Unloaded,
            pose: OptionalModel::Unloaded,
            face_parser: OptionalModel::Unloaded,
            body_parser: OptionalModel::Unloaded,
            matting: OptionalModel::Unloaded,
        }
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    /// Analyze one immutable decoded photo. SCRFD is required; all other models are optional.
    pub fn analyze(&mut self, decoded: &pm_engine::DecodedImage) -> Result<PhotoAnalysis> {
        let proxy = analysis_proxy(decoded)?;
        let (proxy_width, proxy_height) = proxy.dimensions();
        let transform =
            ProxyTransform::new(decoded.width, decoded.height, proxy_width, proxy_height);

        let mut faces = self.scrfd()?.detect(&proxy).context("run SCRFD")?;
        let mut poses = self
            .pose()
            .and_then(|model| model.detect(&proxy).ok())
            .unwrap_or_default();
        pose::associate_faces(&mut faces, &mut poses);

        let face_mask_rgba = if faces.is_empty() {
            None
        } else {
            self.face_parser()
                .and_then(|model| build_face_mask(model, &proxy, &faces).ok())
        };
        if let Some(mask) = face_mask_rgba.as_deref() {
            for face in &mut faces {
                face.skin_tone = estimate_skin_tone(&proxy, mask, &face.bbox);
            }
        }

        let mut slot_faces = [-1; 4];
        let (mut local_tone_bank, person_count) = self
            .body_parser()
            .and_then(|model| model.parse(&proxy).ok())
            .map(|semantics| {
                let instances = body_parser::split_body_semantics(
                    proxy_width,
                    proxy_height,
                    &semantics,
                    &poses,
                    &faces,
                );
                slot_faces = instances.slot_face_indices;
                let person_count = slot_faces.iter().filter(|index| **index >= 0).count() as u32;
                (Some(instances.local_tone_bank), person_count)
            })
            .unwrap_or((None, 0));

        // Refine the person masks with MODNet alpha: replace the whole-person
        // channel with the matting alpha (hair-level edges) and clip the other
        // semantics to the (dilated) alpha so parsing spill beyond the
        // silhouette disappears.
        if let Some(bank) = local_tone_bank.as_mut() {
            if let Some(model) = self.matting() {
                if let Ok((aw, ah, alpha_small)) = model.matte(&proxy) {
                    let alpha = body_parser::upsample_mask(
                        &alpha_small,
                        aw as usize,
                        ah as usize,
                        proxy_width,
                        proxy_height,
                    );
                    let dilated = matting::dilate_max(
                        &alpha,
                        proxy_width as usize,
                        proxy_height as usize,
                        4,
                    );
                    refine_tone_bank(bank, &alpha, &dilated);
                }
            }
        }

        if let Some(model) = self.landmark() {
            for face in &mut faces {
                face.landmarks = model.infer(&proxy, &face.kps).unwrap_or_default();
                face.regions = crate::derive_regions(face);
            }
        }
        for face in &mut faces {
            transform.face_to_source(face);
        }
        for pose in &mut poses {
            transform.pose_to_source(pose);
        }

        Ok(PhotoAnalysis {
            context: AIContext {
                faces,
                poses,
                model: MODEL_REVISION.into(),
                source_key: None,
                identity_ledger: Vec::new(),
            },
            source_width: decoded.width,
            source_height: decoded.height,
            proxy_width,
            proxy_height,
            person_count,
            face_mask_rgba,
            local_tone_bank,
            slot_faces,
        })
    }

    fn scrfd(&mut self) -> Result<&mut Scrfd> {
        if self.scrfd.is_none() {
            let path = self.models_dir.join(SCRFD_MODEL);
            self.scrfd = Some(
                Scrfd::new(&path.to_string_lossy())
                    .with_context(|| format!("load required SCRFD model {}", path.display()))?,
            );
        }
        Ok(self.scrfd.as_mut().expect("SCRFD initialized above"))
    }

    fn landmark(&mut self) -> Option<&mut Landmark106> {
        load_optional_model(
            &self.models_dir,
            LANDMARK_MODEL,
            &mut self.landmark,
            |path| Landmark106::new(path),
        )
    }

    fn pose(&mut self) -> Option<&mut PoseEstimator> {
        load_optional_model(&self.models_dir, POSE_MODEL, &mut self.pose, |path| {
            PoseEstimator::new(path)
        })
    }

    fn face_parser(&mut self) -> Option<&mut FaceParser> {
        load_optional_model(
            &self.models_dir,
            FACE_PARSER_MODEL,
            &mut self.face_parser,
            FaceParser::new,
        )
    }

    fn body_parser(&mut self) -> Option<&mut BodyParser> {
        load_first_model(
            &self.models_dir,
            &BODY_PARSER_MODELS,
            &mut self.body_parser,
            BodyParser::new,
        )
    }

    fn matting(&mut self) -> Option<&mut Matting> {
        load_first_model(&self.models_dir, &MATTING_MODELS, &mut self.matting, Matting::new)
    }
}

fn load_optional_model<'a, T>(
    models_dir: &Path,
    filename: &str,
    slot: &'a mut OptionalModel<T>,
    load: impl FnOnce(&str) -> Result<T>,
) -> Option<&'a mut T> {
    if matches!(slot, OptionalModel::Unloaded) {
        let path = models_dir.join(filename);
        *slot = if path.is_file() {
            load(&path.to_string_lossy())
                .map(OptionalModel::Ready)
                .unwrap_or(OptionalModel::Unavailable)
        } else {
            OptionalModel::Unavailable
        };
    }
    match slot {
        OptionalModel::Ready(model) => Some(model),
        OptionalModel::Unloaded | OptionalModel::Unavailable => None,
    }
}

/// Like load_optional_model, but tries several filenames in priority order.
fn load_first_model<'a, T>(
    models_dir: &Path,
    filenames: &[&str],
    slot: &'a mut OptionalModel<T>,
    load: impl FnOnce(&str) -> Result<T>,
) -> Option<&'a mut T> {
    if matches!(slot, OptionalModel::Unloaded) {
        let path = filenames
            .iter()
            .map(|name| models_dir.join(name))
            .find(|path| path.is_file());
        *slot = match path {
            Some(path) => load(&path.to_string_lossy())
                .map(OptionalModel::Ready)
                .unwrap_or(OptionalModel::Unavailable),
            None => OptionalModel::Unavailable,
        };
    }
    match slot {
        OptionalModel::Ready(model) => Some(model),
        OptionalModel::Unloaded | OptionalModel::Unavailable => None,
    }
}

/// Refine a person-major tone bank (4 slots x 5 semantics) with matting alpha.
/// Whole-person becomes the alpha itself where the slot owns the pixel; the
/// other semantics are clipped by the dilated alpha to cut silhouette spill.
fn refine_tone_bank(bank: &mut [u8], alpha: &[u8], dilated: &[u8]) {
    const CHANNELS: usize = 20;
    for (pixel, chunk) in bank.chunks_exact_mut(CHANNELS).enumerate() {
        let a = alpha[pixel];
        let d = dilated[pixel] as u16;
        for slot in 0..4 {
            let base = slot * 5;
            if chunk[base] == 0 {
                continue;
            }
            chunk[base] = a;
            for semantic in 1..5 {
                chunk[base + semantic] =
                    ((chunk[base + semantic] as u16 * d) / 255) as u8;
            }
        }
    }
}

fn decoded_rgb_channel(decoded: &pm_engine::DecodedImage, x: u32, y: u32, channel: usize) -> f32 {
    let offset = (y as usize * decoded.width as usize + x as usize) * 8 + channel * 2;
    let mut value =
        half::f16::from_le_bytes([decoded.pixels_f16[offset], decoded.pixels_f16[offset + 1]])
            .to_f32()
            .clamp(0.0, 1.0);
    if decoded.is_linear() {
        value = pm_engine::linear_to_srgb(value);
    }
    value
}

fn proxy_dimensions(source_width: u32, source_height: u32) -> Result<(u32, u32)> {
    anyhow::ensure!(
        source_width > 0 && source_height > 0,
        "analysis source dimensions must be non-zero"
    );
    let longest = source_width.max(source_height);
    Ok(if longest <= ANALYSIS_MAX_EDGE {
        (source_width, source_height)
    } else {
        (
            ((source_width as u64 * ANALYSIS_MAX_EDGE as u64 + longest as u64 / 2) / longest as u64)
                .max(1) as u32,
            ((source_height as u64 * ANALYSIS_MAX_EDGE as u64 + longest as u64 / 2)
                / longest as u64)
                .max(1) as u32,
        )
    })
}

fn analysis_proxy(decoded: &pm_engine::DecodedImage) -> Result<image::RgbImage> {
    let (source_width, source_height) = (decoded.width, decoded.height);
    let (width, height) = proxy_dimensions(source_width, source_height)?;
    let expected_bytes = (source_width as usize)
        .checked_mul(source_height as usize)
        .and_then(|pixels| pixels.checked_mul(8))
        .context("analysis source byte length overflow")?;
    anyhow::ensure!(
        decoded.pixels_f16.len() >= expected_bytes,
        "decoded pixel buffer is truncated"
    );
    let source_coordinate = |destination: u32, destination_len: u32, source_len: u32| {
        if destination_len <= 1 {
            source_len.saturating_sub(1) as f32 * 0.5
        } else {
            destination as f32 * source_len.saturating_sub(1) as f32
                / destination_len.saturating_sub(1) as f32
        }
    };
    let mut rgb = image::RgbImage::new(width, height);
    for y in 0..height {
        let source_y = source_coordinate(y, height, source_height);
        let y0 = source_y.floor() as u32;
        let y1 = (y0 + 1).min(source_height - 1);
        let ty = source_y - y0 as f32;
        for x in 0..width {
            let source_x = source_coordinate(x, width, source_width);
            let x0 = source_x.floor() as u32;
            let x1 = (x0 + 1).min(source_width - 1);
            let tx = source_x - x0 as f32;
            let mut pixel = [0u8; 3];
            for (channel, output) in pixel.iter_mut().enumerate() {
                let top = decoded_rgb_channel(decoded, x0, y0, channel) * (1.0 - tx)
                    + decoded_rgb_channel(decoded, x1, y0, channel) * tx;
                let bottom = decoded_rgb_channel(decoded, x0, y1, channel) * (1.0 - tx)
                    + decoded_rgb_channel(decoded, x1, y1, channel) * tx;
                *output = ((top * (1.0 - ty) + bottom * ty) * 255.0).round() as u8;
            }
            rgb.put_pixel(x, y, image::Rgb(pixel));
        }
    }
    Ok(rgb)
}

#[derive(Debug, Clone, Copy)]
struct ProxyTransform {
    scale_x: f32,
    scale_y: f32,
    offset_x: f32,
    offset_y: f32,
}

impl ProxyTransform {
    fn new(source_width: u32, source_height: u32, proxy_width: u32, proxy_height: u32) -> Self {
        let axis = |source: u32, proxy: u32| {
            if proxy <= 1 {
                (0.0, source.saturating_sub(1) as f32 * 0.5)
            } else {
                (
                    source.saturating_sub(1) as f32 / proxy.saturating_sub(1) as f32,
                    0.0,
                )
            }
        };
        let (scale_x, offset_x) = axis(source_width, proxy_width);
        let (scale_y, offset_y) = axis(source_height, proxy_height);
        Self {
            scale_x,
            scale_y,
            offset_x,
            offset_y,
        }
    }

    fn source_x(self, value: f32) -> f32 {
        value * self.scale_x + self.offset_x
    }

    fn source_y(self, value: f32) -> f32 {
        value * self.scale_y + self.offset_y
    }

    fn face_to_source(self, face: &mut Face) {
        transform_bbox(&mut face.bbox, |x| self.source_x(x), |y| self.source_y(y));
        for point in &mut face.kps {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
        for point in &mut face.landmarks {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
        if let Some(regions) = face.regions.as_mut() {
            regions.eye_l[0] = self.source_x(regions.eye_l[0]);
            regions.eye_l[1] = self.source_y(regions.eye_l[1]);
            regions.eye_l[2] *= self.scale_x;
            regions.eye_r[0] = self.source_x(regions.eye_r[0]);
            regions.eye_r[1] = self.source_y(regions.eye_r[1]);
            regions.eye_r[2] *= self.scale_x;
            regions.mouth[0] = self.source_x(regions.mouth[0]);
            regions.mouth[1] = self.source_y(regions.mouth[1]);
            regions.mouth[2] *= self.scale_x;
            regions.mouth[3] *= self.scale_y;
        }
    }

    fn pose_to_source(self, pose: &mut PoseInstance) {
        transform_bbox(&mut pose.bbox, |x| self.source_x(x), |y| self.source_y(y));
        for point in &mut pose.keypoints {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
    }
}

fn transform_bbox(
    bbox: &mut [f32; 4],
    transform_x: impl Fn(f32) -> f32,
    transform_y: impl Fn(f32) -> f32,
) {
    bbox[0] = transform_x(bbox[0]);
    bbox[1] = transform_y(bbox[1]);
    bbox[2] = transform_x(bbox[2]);
    bbox[3] = transform_y(bbox[3]);
}

fn build_face_mask(
    parser: &mut FaceParser,
    image: &image::RgbImage,
    faces: &[Face],
) -> Result<Vec<u8>> {
    let (width, height) = image.dimensions();
    let mut mask = vec![0u8; width as usize * height as usize * 4];
    for face in faces {
        let parsed = parser.parse(image, &face.bbox)?;
        let [origin_x, origin_y, side] = parsed.rect;
        let parsed_side = (parsed.classes.len() as f32).sqrt() as u32;
        anyhow::ensure!(
            parsed_side > 0 && parsed_side as usize * parsed_side as usize == parsed.classes.len(),
            "face parser returned a non-square class map"
        );
        for y in 0..side {
            let source_y = ((y * parsed_side) / side) as usize;
            for x in 0..side {
                let source_x = ((x * parsed_side) / side) as usize;
                let class = parsed.classes[source_y * parsed_side as usize + source_x];
                let index = (((origin_y + y) * width + origin_x + x) * 4) as usize;
                match class {
                    parser::CLS_SKIN | parser::CLS_NOSE => mask[index] = 255,
                    parser::CLS_TEETH => mask[index + 1] = 255,
                    parser::CLS_EYE_L
                    | parser::CLS_EYE_R
                    | parser::CLS_BROW_L
                    | parser::CLS_BROW_R => mask[index + 2] = 255,
                    parser::CLS_LIP_U | parser::CLS_LIP_L => mask[index + 3] = 255,
                    parser::CLS_HAIR => mask[index + 3] = 128,
                    _ => {}
                }
            }
        }
    }
    Ok(mask)
}

fn estimate_skin_tone(image: &image::RgbImage, mask: &[u8], bbox: &[f32; 4]) -> [f32; 3] {
    let (width, height) = image.dimensions();
    let x0 = bbox[0].max(0.0) as u32;
    let y0 = bbox[1].max(0.0) as u32;
    let x1 = bbox[2].min(width as f32) as u32;
    let y1 = bbox[3].min(height as f32) as u32;
    let step = (x1.saturating_sub(x0) / 160).max(1) as usize;
    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            let mask_index = ((y * width + x) * 4) as usize;
            if mask.get(mask_index).copied().unwrap_or(0) < 192 {
                continue;
            }
            let pixel = image.get_pixel(x, y).0;
            let luma =
                (0.2126 * pixel[0] as f32 + 0.7152 * pixel[1] as f32 + 0.0722 * pixel[2] as f32)
                    / 255.0;
            if !(0.16..=0.92).contains(&luma) {
                continue;
            }
            for channel in 0..3 {
                channels[channel].push(pixel[channel] as f32 / 255.0);
            }
        }
    }
    if channels[0].len() < 32 {
        return [0.0; 3];
    }
    let mut result = [0.0; 3];
    for channel in 0..3 {
        channels[channel].sort_by(f32::total_cmp);
        let lower = channels[channel].len() / 5;
        let upper = channels[channel].len() - lower;
        result[channel] =
            channels[channel][lower..upper].iter().sum::<f32>() / (upper - lower) as f32;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FaceRegions;
    use pm_engine::{DecodedImage, ExifInfo, SourceEncoding};

    fn decoded(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [f32; 4]) -> DecodedImage {
        let mut pixels_f16 = Vec::with_capacity(width as usize * height as usize * 8);
        for y in 0..height {
            for x in 0..width {
                for value in pixel(x, y) {
                    pixels_f16.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
                }
            }
        }
        DecodedImage {
            width,
            height,
            pixels_f16,
            encoding: SourceEncoding::GammaSrgb,
            as_shot_wb: None,
            format: "fixture".into(),
            exif: ExifInfo::default(),
        }
    }

    #[test]
    fn proxy_dimensions_bound_long_edge_without_upscaling() {
        assert_eq!(proxy_dimensions(6000, 4000).unwrap(), (1024, 683));
        assert_eq!(proxy_dimensions(4000, 6000).unwrap(), (683, 1024));
        assert_eq!(proxy_dimensions(640, 480).unwrap(), (640, 480));
        assert!(proxy_dimensions(0, 480).is_err());
    }

    #[test]
    fn proxy_sampling_covers_endpoints_and_blends_interior() {
        let image = decoded(1025, 1, |x, _| {
            let value = x as f32 / 1024.0;
            [value, value, value, 1.0]
        });
        let proxy = analysis_proxy(&image).unwrap();
        assert_eq!(proxy.dimensions(), (1024, 1));
        assert_eq!(proxy.get_pixel(0, 0).0, [0, 0, 0]);
        assert_eq!(proxy.get_pixel(1023, 0).0, [255, 255, 255]);
        let middle = proxy.get_pixel(512, 0).0[0];
        assert!((127..=129).contains(&middle));
    }

    #[test]
    fn proxy_transform_maps_geometry_to_source_extent() {
        let transform = ProxyTransform::new(4001, 2001, 1001, 501);
        let mut face = Face {
            bbox: [0.0, 0.0, 1000.0, 500.0],
            score: 1.0,
            kps: [[250.0, 125.0]; 5],
            landmarks: vec![[750.0, 375.0]],
            skin_tone: [0.0; 3],
            regions: Some(FaceRegions {
                eye_l: [250.0, 125.0, 10.0],
                eye_r: [750.0, 125.0, 10.0],
                mouth: [500.0, 375.0, 20.0, 10.0],
            }),
            person_id: None,
            instance_id: None,
        };
        transform.face_to_source(&mut face);
        assert_eq!(face.bbox, [0.0, 0.0, 4000.0, 2000.0]);
        assert_eq!(face.kps[0], [1000.0, 500.0]);
        assert_eq!(face.landmarks[0], [3000.0, 1500.0]);
        let regions = face.regions.unwrap();
        assert_eq!(regions.eye_l, [1000.0, 500.0, 40.0]);
        assert_eq!(regions.mouth, [2000.0, 1500.0, 80.0, 40.0]);
    }
}
