//! Same-point body scene mathematics and PixelMaster's portable RGB feedback.
//!
//! Raw singleton source vectors are added at the same point, in pose order, with
//! float32 `value * .01` gains and no person/ROI denominator or extra protection.
//! The field sampler retains its existing bilinear centers and zero border.
//! A scene may instead carry a [`SceneDisplacementLattice`]: the same fields after
//! the original reshape post-processing (head/hand protection, overlap `remap`
//! composition, frame feather, Jacobian guard), built by `warp::dense::body_field`.
//! `bilinear-rgb8-v1` below is our own image reconstruction, NOT the original
//! shader's 13-fetch reconstruction or a whole-photo bitexact implementation.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};

use crate::{
    body_shaping_materials::{BodyShapingPersonMaterial, ScopedBodyFeedback, MAX_PERSON_MATERIALS},
    body_shaping_v1::BodyShapingFlowField,
    pose::PoseInstance,
};

pub const RGB_RECONSTRUCTION_VERSION: &str = "bilinear-rgb8-v1";

/// Exact selection and categorical routes for one shared first-stage photograph.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SceneKey {
    pub pose_indices: Vec<usize>,
    pub condition_codes: Vec<u8>,
    /// SHA256 of the actual unwarped proxy RGB bytes; dimensions live in analysis.
    pub source_rgb_sha256: String,
}

pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub fn rgb_sha256(image: &image::RgbImage) -> String {
    format!("{:x}", Sha256::digest(image.as_raw()))
}

impl SceneKey {
    pub fn validate(&self, poses_len: usize) -> Result<()> {
        ensure!(poses_len <= MAX_PERSON_MATERIALS
            && !self.pose_indices.is_empty()
            && self.pose_indices.len() <= poses_len
            && self.pose_indices.len() == self.condition_codes.len()
            && self.pose_indices.windows(2).all(|pair| pair[0] < pair[1])
            && self.pose_indices.iter().all(|&index| index < poses_len)
            && self.condition_codes.iter().all(|&code| code <= 2),
            "invalid body scene selection/conditions");
        ensure!(is_sha256_hex(&self.source_rgb_sha256), "invalid body scene source SHA256");
        Ok(())
    }

    /// None explicitly means this ordinary scope cannot be built: a selected
    /// person has no successful associated-face condition. Pregnant uses code 2.
    pub fn for_materials(
        pose_indices: Vec<usize>,
        materials: &[BodyShapingPersonMaterial],
        pregnant: bool,
        source_rgb_sha256: String,
    ) -> Result<Option<Self>> {
        let mut key = Self {
            condition_codes: vec![2; pose_indices.len()],
            pose_indices,
            source_rgb_sha256,
        };
        key.validate(materials.len())?;
        if !pregnant {
            for (code, &index) in key.condition_codes.iter_mut().zip(&key.pose_indices) {
                let Some(condition) = materials[index].normal_condition else { return Ok(None); };
                ensure!(condition <= 1, "invalid ordinary body condition");
                *code = condition;
            }
        }
        Ok(Some(key))
    }
}

/// Dense backward displacement (source pixels) of one AI stage on a coarse lattice that spans the
/// whole source canvas. Cell centers sit at `(i + .5) * source / lattice - .5`.
#[derive(Debug, Clone)]
pub struct SceneDisplacementLattice {
    pub width: usize,
    pub height: usize,
    pub source_width: u32,
    pub source_height: u32,
    /// Interleaved `(dx, dy)`, exactly `width * height * 2` finite values.
    pub xy: Vec<f32>,
}

impl SceneDisplacementLattice {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.width >= 2 && self.height >= 2 && self.source_width > 0 && self.source_height > 0
            && self.xy.len() == self.width * self.height * 2 && self.xy.iter().all(|v| v.is_finite()),
            "invalid body scene displacement lattice");
        Ok(())
    }

    /// Bilinear sample at a source pixel-center coordinate; the lattice border is clamped.
    pub fn sample(&self, x: f32, y: f32) -> (f32, f32) {
        let fx = ((x + 0.5) * self.width as f32 / self.source_width as f32 - 0.5).clamp(0.0, (self.width - 1) as f32);
        let fy = ((y + 0.5) * self.height as f32 / self.source_height as f32 - 0.5).clamp(0.0, (self.height - 1) as f32);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let at = |xx: usize, yy: usize, axis: usize| self.xy[2 * (yy * self.width + xx) + axis];
        let lerp = |axis: usize| {
            let top = at(x0, y0, axis) + (at(x1, y0, axis) - at(x0, y0, axis)) * tx;
            let bottom = at(x0, y1, axis) + (at(x1, y1, axis) - at(x0, y1, axis)) * tx;
            top + (bottom - top) * ty
        };
        (lerp(0), lerp(1))
    }
}

/// Validated once before a pixel loop. Each value is the UI percentage, not a
/// category; each field is sampled in original source coordinates, never p+F_i.
pub struct RawBodyScene<'a> {
    fields: Vec<(&'a BodyShapingFlowField, f32)>,
    lattice: Option<SceneDisplacementLattice>,
}

impl<'a> RawBodyScene<'a> {
    pub fn new(fields: impl IntoIterator<Item = (&'a BodyShapingFlowField, f32)>) -> Result<Self> {
        let mut weighted = Vec::new();
        for (field, value) in fields {
            ensure!(weighted.len() < MAX_PERSON_MATERIALS, "too many body scene fields");
            field.validate()?;
            ensure!(value.is_finite(), "body scene value must be finite");
            let gain = value * 0.01_f32;
            ensure!(gain.is_finite(), "body scene gain overflow");
            weighted.push((field, gain));
        }
        Ok(Self { fields: weighted, lattice: None })
    }

    /// Replace the raw same-point sum by the post-processed per-stage lattice.
    pub fn with_lattice(mut self, lattice: SceneDisplacementLattice) -> Result<Self> {
        lattice.validate()?;
        self.lattice = Some(lattice);
        Ok(self)
    }

    pub fn base(materials: &'a [BodyShapingPersonMaterial], key: &SceneKey) -> Result<Self> {
        key.validate(materials.len())?;
        let mut fields = Vec::with_capacity(key.pose_indices.len());
        for (&index, &code) in key.pose_indices.iter().zip(&key.condition_codes) {
            let material = &materials[index];
            ensure!(material.pose_index == index, "body scene pose order mismatch");
            let field = &material.base_fields.as_ref().context("body scene missing base fields")?[code as usize];
            ensure!(field.condition == i64::from(code), "body scene base condition mismatch");
            fields.push((field, 100.0));
        }
        Self::new(fields)
    }

    pub fn sample_raw_sum(&self, x: f32, y: f32) -> Result<(f32, f32)> {
        ensure!(x.is_finite() && y.is_finite(), "body scene point must be finite");
        if let Some(lattice) = &self.lattice {
            return Ok(lattice.sample(x, y));
        }
        let (mut dx, mut dy) = (0.0_f32, 0.0_f32);
        for &(field, gain) in &self.fields {
            let (fx, fy) = field.sample_validated(x, y, 1.0)?;
            // Original canvas addition dispatch is CV32F; retain singleton order.
            dx += fx * gain;
            dy += fy * gain;
        }
        ensure!(dx.is_finite() && dy.is_finite(), "body scene sum is not finite F32");
        Ok((dx, dy))
    }

    /// Output point whose backward sample `p + F(p)` lands on `source` (Newton with checked
    /// backtracking). `None` when the map is locally non-invertible or does not converge.
    pub fn forward(&self, source: [f32; 2]) -> Result<Option<[f32; 2]>> {
        let evaluate = |p: [f32; 2]| -> Result<[f32; 2]> {
            let (dx, dy) = self.sample_raw_sum(p[0], p[1])?;
            let residual = [p[0] + dx - source[0], p[1] + dy - source[1]];
            ensure!(residual.iter().all(|v| v.is_finite()), "body forward residual overflows F32");
            Ok(residual)
        };
        let norm = |p: [f32; 2]| p[0].abs().max(p[1].abs());
        let mut p = source;
        for _ in 0..40 {
            let r = evaluate(p)?;
            if norm(r) <= 0.002 {
                return Ok(Some(p));
            }
            let h = 0.125_f32;
            let rx = evaluate([p[0] + h, p[1]])?;
            let lx = evaluate([p[0] - h, p[1]])?;
            let ry = evaluate([p[0], p[1] + h])?;
            let ly = evaluate([p[0], p[1] - h])?;
            let [a, c] = [(rx[0] - lx[0]) / (2.0 * h), (rx[1] - lx[1]) / (2.0 * h)];
            let [b, d] = [(ry[0] - ly[0]) / (2.0 * h), (ry[1] - ly[1]) / (2.0 * h)];
            let det = a * d - b * c;
            ensure!(det.is_finite(), "body forward Jacobian overflows F32");
            if det <= 1e-6 {
                return Ok(None);
            }
            let step = [(d * r[0] - b * r[1]) / det, (a * r[1] - c * r[0]) / det];
            ensure!(step.iter().all(|v| v.is_finite()), "body forward step overflows F32");
            let mut accepted = None;
            let mut gain = 1.0;
            for _ in 0..12 {
                let next = [p[0] - step[0] * gain, p[1] - step[1] * gain];
                if next.iter().all(|v| v.is_finite()) && norm(evaluate(next)?) < norm(r) {
                    accepted = Some(next);
                    break;
                }
                gain *= 0.5;
            }
            let Some(next) = accepted else { return Ok(None) };
            p = next;
        }
        Ok(None)
    }

    pub fn source_address(&self, x: f32, y: f32, width: u32, height: u32) -> Result<(f32, f32)> {
        let (dx, dy) = self.sample_raw_sum(x, y)?;
        clamped_source_address(x, y, dx, dy, width, height)
    }
}

/// Positive backward sample p+F, with saturation only at the final scene address.
pub fn clamped_source_address(x: f32, y: f32, dx: f32, dy: f32, width: u32, height: u32) -> Result<(f32, f32)> {
    ensure!(width > 0 && height > 0 && [x, y, dx, dy].iter().all(|v| v.is_finite()),
        "invalid body scene address");
    Ok(((f64::from(x) + f64::from(dx)).clamp(0.0, f64::from(width - 1)) as f32,
        (f64::from(y) + f64::from(dy)).clamp(0.0, f64::from(height - 1)) as f32))
}

/// Project-owned RGB8 bilinear reconstruction: integer pixel centers, round to
/// nearest byte, repeated final taps. It is independent of the raw field math.
/// Exact buffer lengths prevent writing guard bytes or accepting truncated RGB.
pub fn warp_rgb_bilinear_v1_into(source: &[u8], width: u32, height: u32, scene: &RawBodyScene<'_>, output: &mut [u8]) -> Result<()> {
    use rayon::prelude::*;
    let length = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(3));
    ensure!(width > 0 && height > 0 && length == Some(source.len()) && source.len() == output.len(),
        "body feedback RGB buffer dimensions mismatch");
    let stride = width as usize;
    let h_max = height as usize - 1;
    output
        .par_chunks_exact_mut(3 * stride)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let (u, v) = scene.source_address(x as f32, y as f32, width, height)?;
                let (x0, y0) = (u.floor() as usize, v.floor() as usize);
                let (x1, y1) = ((x0 + 1).min(stride - 1), (y0 + 1).min(h_max));
                let (fx, fy) = (f64::from(u) - x0 as f64, f64::from(v) - y0 as f64);
                let tap = |xx: usize, yy: usize| {
                    let i = 3 * (yy * stride + xx);
                    &source[i..i + 3]
                };
                if fx == 0.0 && fy == 0.0 {
                    pixel.copy_from_slice(tap(x0, y0));
                    continue;
                }
                let (p00, p10) = (tap(x0, y0), tap(x1, y0));
                let (p01, p11) = (tap(x0, y1), tap(x1, y1));
                for channel in 0..3 {
                    let top = f64::from(p00[channel]) * (1.0 - fx) + f64::from(p10[channel]) * fx;
                    let bottom = f64::from(p01[channel]) * (1.0 - fx) + f64::from(p11[channel]) * fx;
                    pixel[channel] = (top * (1.0 - fy) + bottom * fy).round() as u8;
                }
            }
            Ok(())
        })
}

/// Reachable current UI selections: all poses, or all poses associated with one
/// face, each in ordinary/pregnant mode. One-person duplicates collapse by key.
pub fn reachable_scene_keys(poses: &[PoseInstance], materials: &[BodyShapingPersonMaterial], source_rgb_sha256: &str) -> Result<Vec<SceneKey>> {
    ensure!(poses.len() == materials.len() && poses.len() <= MAX_PERSON_MATERIALS, "body scene pose count mismatch");
    if poses.is_empty() { return Ok(Vec::new()); }
    let mut by_face = BTreeMap::<usize, Vec<usize>>::new();
    for (index, pose) in poses.iter().enumerate() {
        if let Some(face) = pose.face_index { by_face.entry(face).or_default().push(index); }
    }
    let mut keys = BTreeSet::new();
    for indices in std::iter::once((0..poses.len()).collect()).chain(by_face.into_values()) {
        for pregnant in [false, true] {
            if let Some(key) = SceneKey::for_materials(indices.clone(), materials, pregnant, source_rgb_sha256.to_owned())? {
                keys.insert(key);
            }
        }
    }
    Ok(keys.into_iter().collect())
}

/// Original skeleton carried into O1: every confident keypoint moves to where stage 1 draws it
/// (`scene.forward`); an unreliable inverse keeps the original joint. The bbox, and therefore
/// the model crop and flow geometry, stay exactly the original pose's.
fn pose_in_stage_space(scene: &RawBodyScene<'_>, pose: &PoseInstance) -> Result<PoseInstance> {
    let mut mapped = pose.clone();
    for keypoint in &mut mapped.keypoints {
        if keypoint[2] <= 0.0 {
            continue;
        }
        if let Some([x, y]) = scene.forward([keypoint[0], keypoint[1]])? {
            keypoint[0] = x;
            keypoint[1] = y;
        }
    }
    Ok(mapped)
}

/// Build O1 once per scope from the same proxy, then call the actual predictor
/// for every selected original pose (its skeleton forwarded into O1 space). The closure keeps
/// this CPU-testable without loading an ONNX runtime. Existing scopes are replaced only on
/// complete success.
pub fn infer_feedback_scopes(
    proxy: &image::RgbImage,
    poses: &[PoseInstance],
    materials: &mut [BodyShapingPersonMaterial],
    mut infer: impl FnMut(&image::RgbImage, &PoseInstance, i64) -> Result<BodyShapingFlowField>,
) -> Result<()> {
    let source_hash = if poses.is_empty() { String::new() } else { rgb_sha256(proxy) };
    let keys = reachable_scene_keys(poses, materials, &source_hash)?;
    let mut feedback = vec![Vec::new(); materials.len()];
    if keys.is_empty() { return Ok(()); }
    let mut stage = image::RgbImage::new(proxy.width(), proxy.height());
    for key in keys {
        let scene = RawBodyScene::base(materials, &key)?;
        warp_rgb_bilinear_v1_into(proxy.as_raw(), proxy.width(), proxy.height(), &scene, stage.as_mut())?;
        let stage_rgb_sha256 = if stage.as_raw() == proxy.as_raw() {
            source_hash.clone()
        } else {
            rgb_sha256(&stage)
        };
        for (&index, &code) in key.pose_indices.iter().zip(&key.condition_codes) {
            let stage_pose = pose_in_stage_space(&scene, &poses[index])?;
            let field = infer(&stage, &stage_pose, i64::from(code))
                .with_context(|| format!("body feedback pose {index} condition {code}"))?;
            field.validate()?;
            let base = &materials[index].base_fields.as_ref().context("body feedback missing base")?[code as usize];
            ensure!(field.condition == i64::from(code)
                && field.flow_from_source == base.flow_from_source
                && field.source_from_flow == base.source_from_flow,
                "body feedback must preserve original pose crop and condition");
            feedback[index].push(ScopedBodyFeedback { key: key.clone(), stage_rgb_sha256: stage_rgb_sha256.clone(), field });
        }
    }
    for (material, scopes) in materials.iter_mut().zip(feedback) { material.feedback_scopes = scopes; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(dx: f32, dy: f32) -> BodyShapingFlowField {
        BodyShapingFlowField {
            width: 256, height: 256, condition: 0,
            flow_from_source: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            source_from_flow: [1.0, 0.0, 0.0, 1.0],
            interleaved_xy: (0..256 * 256).flat_map(|_| [dx, dy]).collect(),
        }
    }

    #[test]
    fn raw_sum_samples_the_same_point_instead_of_composing_people() {
        let a = field(1.0, -2.0);
        let mut b = field(0.0, 0.0);
        for y in 0..256 { for x in 0..256 { b.interleaved_xy[2 * (y * 256 + x)] = x as f32 * 0.5; } }
        let scene = RawBodyScene::new([(&a, 100.0), (&b, 100.0)]).unwrap();
        assert_eq!(scene.sample_raw_sum(10.0, 20.0).unwrap(), (6.0, -2.0));
        let wrong_composition = 1.0 + b.sample_source_displacement(11.0, 18.0, 1.0).unwrap().0;
        assert_eq!(wrong_composition, 6.5);
        assert_ne!(scene.sample_raw_sum(10.0, 20.0).unwrap().0, wrong_composition);

        let mut scaled = field(3.0, 4.0);
        scaled.flow_from_source = [0.5, 0.0, 0.0, 0.0, 0.25, 0.0];
        scaled.source_from_flow = [2.0, 0.0, 0.0, 4.0];
        assert_eq!(RawBodyScene::new([(&a, 100.0), (&scaled, 100.0)]).unwrap()
            .sample_raw_sum(10.0, 20.0).unwrap(), (7.0, 14.0));
    }

    #[test]
    fn disjoint_people_are_not_divided_by_total_count_and_gain_is_f32_percent() {
        let a = field(40.0, -20.0);
        let mut b = field(200.0, 100.0);
        b.flow_from_source[2] = -300.0;
        let value = 33.333336_f32;
        let scene = RawBodyScene::new([(&a, value), (&b, 100.0)]).unwrap();
        let expected = (40.0 * (value * 0.01_f32), -20.0 * (value * 0.01_f32));
        assert_eq!(scene.sample_raw_sum(20.0, 20.0).unwrap(), expected);
        assert_eq!(scene.sample_raw_sum(320.0, 20.0).unwrap(), (200.0, 100.0));
        assert_eq!(scene.sample_raw_sum(600.0, 20.0).unwrap(), (0.0, 0.0));
    }

    #[test]
    fn positive_backward_address_clamps_only_the_final_scene_and_keeps_field_centers() {
        let a = field(10.0, -20.0);
        let b = field(-9.0, 19.0);
        let scene = RawBodyScene::new([(&a, 100.0), (&b, 100.0)]).unwrap();
        assert_eq!(scene.source_address(2.0, 2.0, 5, 5).unwrap(), (3.0, 1.0));
        assert_eq!(scene.source_address(4.0, 0.0, 5, 5).unwrap(), (4.0, 0.0));
        assert_eq!(scene.sample_raw_sum(255.0, 255.0).unwrap(), (1.0, -1.0));
        assert_eq!(scene.sample_raw_sum(255.00003, 255.0).unwrap(), (0.0, 0.0));
        assert_eq!(scene.sample_raw_sum(-0.00003, 2.0).unwrap(), (0.0, 0.0));
        assert!(scene.sample_raw_sum(f32::NAN, 0.0).is_err());
        assert!(clamped_source_address(0.0, 0.0, f32::INFINITY, 0.0, 5, 5).is_err());
        assert!(scene.source_address(0.0, 0.0, 0, 5).is_err());
    }

    #[test]
    fn portable_rgb_sampler_has_positive_sign_fractional_centers_and_guard_buffers() {
        let source = image::RgbImage::from_fn(5, 3, |x, y| image::Rgb([x as u8 * 20, y as u8 * 40, 7]));
        let a = field(0.5, -1.0);
        let scene = RawBodyScene::new([(&a, 100.0)]).unwrap();
        let mut guarded = vec![193; source.as_raw().len() + 8];
        let length = source.as_raw().len();
        warp_rgb_bilinear_v1_into(source.as_raw(), 5, 3, &scene, &mut guarded[4..4 + length]).unwrap();
        assert_eq!(&guarded[..4], &[193; 4]);
        assert_eq!(&guarded[4 + length..], &[193; 4]);
        let result = image::RgbImage::from_raw(5, 3, guarded[4..4 + length].to_vec()).unwrap();
        assert_eq!(result.get_pixel(1, 2).0, [30, 40, 7]);
        assert_eq!(result.get_pixel(4, 0).0, [80, 0, 7]);
        assert!(warp_rgb_bilinear_v1_into(source.as_raw(), 5, 3, &scene, &mut guarded[..length - 1]).is_err());
        assert!(warp_rgb_bilinear_v1_into(&source.as_raw()[..length - 1], 5, 3, &scene, &mut guarded[..length]).is_err());
        assert!(warp_rgb_bilinear_v1_into(&[], u32::MAX, u32::MAX, &scene, &mut []).is_err());
        let mut bad = a.clone();
        bad.interleaved_xy[12] = f32::NAN;
        assert!(RawBodyScene::new([(&bad, 100.0)]).is_err());
        bad = a.clone();
        bad.interleaved_xy.pop();
        assert!(RawBodyScene::new([(&bad, 100.0)]).is_err());
        assert!(RawBodyScene::new([(&a, f32::NAN)]).is_err());
    }

    fn scene_fixture() -> (image::RgbImage, Vec<PoseInstance>, Vec<BodyShapingPersonMaterial>) {
        let proxy = image::RgbImage::from_fn(12, 9, |x, y| image::Rgb([x as u8 * 20, y as u8 * 25, 13]));
        let poses: Vec<_> = (0..2).map(|index| PoseInstance {
            person_id: index as u8, instance_id: None,
            bbox: [1.0, 1.0, 11.0, 8.0], score: 1.0,
            keypoints: [[index as f32, 2.0, 1.0]; 17], face_index: Some(index), reliability: 1.0,
        }).collect();
        let materials = poses.iter().enumerate().map(|(index, pose)| {
            let prepared = crate::body_shaping_v1_inputs::prepare_inputs(proxy.as_raw(), 12, 9, pose.bbox, &pose.keypoints).unwrap();
            let fields = std::array::from_fn(|condition| {
                BodyShapingFlowField::from_planar_output(&prepared, &[1, 2, 256, 256],
                    &vec![8.0 + index as f32 + condition as f32; 2 * 256 * 256], condition as i64).unwrap()
            });
            BodyShapingPersonMaterial {
                pose_index: index, source_bbox: pose.bbox, proxy_bbox: pose.bbox,
                normal_condition: Some(index as u8), base_fields: Some(fields), feedback_scopes: Vec::new(), local_mask: None,
            }
        }).collect();
        (proxy, poses, materials)
    }

    #[test]
    fn feedback_people_read_one_common_scope_o1_and_f2_is_an_independent_prediction() {
        let (proxy, poses, mut materials) = scene_fixture();
        let keys = reachable_scene_keys(&poses, &materials, &rgb_sha256(&proxy)).unwrap();
        assert_eq!(keys.len(), 6);
        let mut expected = Vec::new();
        for key in &keys {
            let scene = RawBodyScene::base(&materials, key).unwrap();
            let mut stage = image::RgbImage::new(12, 9);
            warp_rgb_bilinear_v1_into(proxy.as_raw(), 12, 9, &scene, stage.as_mut()).unwrap();
            for (&index, &condition) in key.pose_indices.iter().zip(&key.condition_codes) {
                let stage_pose = pose_in_stage_space(&scene, &poses[index]).unwrap();
                expected.push((key.clone(), index, condition, stage.clone(), stage_pose));
            }
        }
        let mut call = 0;
        let mut shared_pointers = BTreeMap::<SceneKey, usize>::new();
        infer_feedback_scopes(&proxy, &poses, &mut materials, |stage, pose, condition| {
            let (key, index, code, expected_stage, expected_pose) = &expected[call];
            assert_eq!(stage, expected_stage);
            assert_eq!(pose.bbox, poses[*index].bbox);
            assert_eq!(pose.keypoints, expected_pose.keypoints);
            assert_eq!(condition, i64::from(*code));
            if let Some(pointer) = shared_pointers.get(key) { assert_eq!(*pointer, stage.as_raw().as_ptr() as usize); }
            else { shared_pointers.insert(key.clone(), stage.as_raw().as_ptr() as usize); }
            let prepared = crate::body_shaping_v1_inputs::prepare_inputs(stage.as_raw(), 12, 9, pose.bbox, &pose.keypoints)?;
            call += 1;
            BodyShapingFlowField::from_planar_output(&prepared, &[1, 2, 256, 256],
                &vec![-100.0 - call as f32; 2 * 256 * 256], condition)
        }).unwrap();
        assert_eq!(call, 8);
        crate::body_shaping_materials::validate_materials(&materials, &poses, 12, 9, 12, 9).unwrap();
        for material in &materials {
            assert_eq!(material.feedback_scopes.len(), 4);
            for feedback in &material.feedback_scopes {
                assert!(feedback.field.interleaved_xy.iter().all(|&v| v < -100.0));
                assert_eq!(feedback.key.source_rgb_sha256, rgb_sha256(&proxy));
                for &index in &feedback.key.pose_indices {
                    let peer = materials[index].feedback_scopes.iter().find(|peer| peer.key == feedback.key).unwrap();
                    assert_eq!(peer.stage_rgb_sha256, feedback.stage_rgb_sha256);
                }
            }
        }
        let all = keys.iter().find(|key| key.pose_indices == [0, 1] && key.condition_codes == [0, 1]).unwrap();
        let one = keys.iter().find(|key| key.pose_indices == [0] && key.condition_codes == [0]).unwrap();
        assert_ne!(materials[0].feedback_scopes.iter().find(|f| f.key == *all).unwrap().stage_rgb_sha256,
            materials[0].feedback_scopes.iter().find(|f| f.key == *one).unwrap().stage_rgb_sha256);
        let hashes: Vec<_> = materials.iter().flat_map(|material| material.feedback_scopes.iter()
            .map(|feedback| (feedback.key.clone(), feedback.stage_rgb_sha256.clone()))).collect();
        let mut source_poses = poses.clone();
        for (material, pose) in materials.iter_mut().zip(&mut source_poses) {
            pose.bbox = [pose.bbox[0] * 3.0, pose.bbox[1] * 2.0, pose.bbox[2] * 3.0, pose.bbox[3] * 2.0];
            material.source_bbox = pose.bbox;
            for field in material.base_fields.iter_mut().flatten()
                .chain(material.feedback_scopes.iter_mut().map(|feedback| &mut feedback.field)) {
                let raw_bits: Vec<_> = field.interleaved_xy.iter().map(|v| v.to_bits()).collect();
                field.scale_to_source(3.0, 2.0).unwrap();
                assert_eq!(raw_bits, field.interleaved_xy.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
        }
        crate::body_shaping_materials::validate_materials(&materials, &source_poses, 34, 17, 12, 9).unwrap();
        assert_eq!(hashes, materials.iter().flat_map(|material| material.feedback_scopes.iter()
            .map(|feedback| (feedback.key.clone(), feedback.stage_rgb_sha256.clone()))).collect::<Vec<_>>());
    }

    #[test]
    fn reachable_scopes_dedup_single_person_and_missing_normal_stays_unavailable() {
        let (proxy, mut poses, mut materials) = scene_fixture();
        let hash = rgb_sha256(&proxy);
        assert_eq!(reachable_scene_keys(&poses[..1], &materials[..1], &hash).unwrap().len(), 2);
        materials[1].normal_condition = None;
        let keys = reachable_scene_keys(&poses, &materials, &hash).unwrap();
        assert_eq!(keys.len(), 4);
        assert!(SceneKey::for_materials(vec![0, 1], &materials, false, hash.clone()).unwrap().is_none());
        assert!(SceneKey::for_materials(vec![0, 1], &materials, true, hash.clone()).unwrap().is_some());
        poses[1].face_index = Some(0);
        let keys = reachable_scene_keys(&poses, &materials, &hash).unwrap();
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].pose_indices, [0, 1]);
    }

    #[test]
    fn feedback_scope_source_and_routes_are_exact_keys_and_errors_never_fall_back_to_f1() {
        let (mut proxy, poses, mut materials) = scene_fixture();
        let key = SceneKey::for_materials(vec![0, 1], &materials, false, rgb_sha256(&proxy)).unwrap().unwrap();
        materials[0].normal_condition = Some(1);
        assert_ne!(key, SceneKey::for_materials(vec![0, 1], &materials, false, rgb_sha256(&proxy)).unwrap().unwrap());
        assert_ne!(key, SceneKey::for_materials(vec![0], &materials, false, rgb_sha256(&proxy)).unwrap().unwrap());
        proxy.get_pixel_mut(0, 0).0[0] = 1;
        assert_ne!(key.source_rgb_sha256, rgb_sha256(&proxy));
        let error = infer_feedback_scopes(&proxy, &poses, &mut materials, |_, _, _| anyhow::bail!("real second prediction failed")).unwrap_err();
        assert!(format!("{error:#}").contains("real second prediction failed"));
        assert!(materials.iter().all(|material| material.feedback_scopes.is_empty()));
        assert!(infer_feedback_scopes(&proxy, &poses, &mut materials, |_, _, condition| {
            let mut wrong = field(3.0, 4.0);
            wrong.condition = condition;
            Ok(wrong)
        }).is_err(), "a different crop is never feedback for this pose");
        assert!(materials.iter().all(|material| material.feedback_scopes.is_empty()));
    }
}
