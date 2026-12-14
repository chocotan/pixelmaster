//! Owned per-pose materials; categories are explicit model inputs, not attributes.

use anyhow::{ensure, Context, Result};

use crate::{
    body_shaping_local_v1::LocalBodyShapingMask, body_shaping_v1::BodyShapingFlowField,
    pose::PoseInstance,
};

pub use crate::body_shaping_scene::SceneKey;

/// A real second prediction on this scope's common O1, retaining raw model output.
#[derive(Debug, Clone)]
pub struct ScopedBodyFeedback {
    pub key: SceneKey,
    /// SHA256 of the common, project-reconstructed proxy RGB photograph.
    pub stage_rgb_sha256: String,
    pub field: BodyShapingFlowField,
}

pub const MAX_FEEDBACK_SCOPES: usize = 4;
pub const MAX_PERSON_MATERIALS: usize = 64;

#[derive(Debug, Clone)]
pub struct BodyShapingPersonMaterial {
    /// Index in PhotoAnalysis.context.poses, preserving detector order.
    pub pose_index: usize,
    /// The associated pose bbox in the decoded source coordinate system.
    pub source_bbox: [f32; 4],
    /// Original analysis-proxy bbox, retained to validate integer crop provenance.
    pub proxy_bbox: [f32; 4],
    /// Ordinary route 0/1, from a successful associated-face prediction or the
    /// SDK no-face profile-0 policy. A route default is not an attribute result;
    /// None retains an associated face whose model/result is unavailable.
    pub normal_condition: Option<u8>,
    /// Complete raw fields ordered by categorical condition [0, 1, 2].
    pub base_fields: Option<[BodyShapingFlowField; 3]>,
    /// At most four reachable selection/mode scopes; never derived from base fields.
    pub feedback_scopes: Vec<ScopedBodyFeedback>,
    /// Independent per-person 11-ID rectangle; class 0 also includes body parts.
    pub local_mask: Option<LocalBodyShapingMask>,
}

impl BodyShapingPersonMaterial {
    pub fn validate(
        &self,
        pose: &PoseInstance,
        source_width: u32,
        source_height: u32,
    ) -> Result<()> {
        let [x1, y1, x2, y2] = self.source_bbox;
        ensure!(
            source_width > 0
                && source_height > 0
                && self.source_bbox.iter().all(|v| v.is_finite())
                && x2 > x1
                && y2 > y1
                && x1 < source_width as f32
                && y1 < source_height as f32
                && x2 > 0.0
                && y2 > 0.0
                && self.source_bbox == pose.bbox,
            "body shaping pose {} requires its own nonempty source bbox",
            self.pose_index
        );
        ensure!(
            self.normal_condition.is_none_or(|condition| condition <= 1),
            "body shaping ordinary condition must be absent, 0, or 1"
        );
        ensure!(
            self.feedback_scopes.len() <= MAX_FEEDBACK_SCOPES
                && (self.feedback_scopes.is_empty() || self.base_fields.is_some()),
            "body shaping feedback requires base fields and at most four scopes"
        );
        if let Some(fields) = &self.base_fields {
            for (condition, field) in fields.iter().enumerate() {
                field.validate().with_context(|| {
                    format!(
                        "body shaping pose {} condition {condition}",
                        self.pose_index
                    )
                })?;
                ensure!(
                    field.condition == condition as i64,
                    "body shaping condition slot mismatch"
                );
                ensure!(
                    field.flow_from_source == fields[0].flow_from_source
                        && field.source_from_flow == fields[0].source_from_flow,
                    "body shaping three conditions must share source matrices"
                );
            }
        }
        let mut keys = std::collections::BTreeSet::new();
        for feedback in &self.feedback_scopes {
            feedback.key.validate(MAX_PERSON_MATERIALS)?;
            ensure!(keys.insert(&feedback.key), "duplicate body feedback scope");
            let position = feedback.key.pose_indices.binary_search(&self.pose_index)
                .ok().context("body feedback scope must include its material pose")?;
            ensure!(crate::body_shaping_scene::is_sha256_hex(&feedback.stage_rgb_sha256),
                "invalid body feedback O1 SHA256");
            feedback.field.validate()?;
            let code = feedback.key.condition_codes[position];
            let base = &self.base_fields.as_ref().context("body feedback missing base")?[code as usize];
            ensure!(feedback.field.condition == i64::from(code)
                && feedback.field.flow_from_source == base.flow_from_source
                && feedback.field.source_from_flow == base.source_from_flow,
                "body feedback condition/crop must match its original base field");
        }
        if let Some(mask) = &self.local_mask {
            mask.validate()?;
            ensure!(
                mask.source_width == source_width && mask.source_height == source_height,
                "body shaping local mask source dimensions mismatch"
            );
            ensure!(
                mask.roi_origin[0] >= 0.0
                    && mask.roi_origin[1] >= 0.0
                    && mask.roi_origin[0] < source_width as f32
                    && mask.roi_origin[1] < source_height as f32
                    && (f64::from(mask.roi_origin[0])
                        + f64::from(mask.source_from_mask[0]) * f64::from(mask.width))
                    .is_finite()
                    && (f64::from(mask.roi_origin[1])
                        + f64::from(mask.source_from_mask[1]) * f64::from(mask.height))
                    .is_finite(),
                "body shaping local rectangle must start inside its source"
            );
        }
        Ok(())
    }
}

/// Empty means no supplied materials; a populated list covers every pose exactly once.
pub fn validate_materials(
    materials: &[BodyShapingPersonMaterial],
    poses: &[PoseInstance],
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
) -> Result<()> {
    ensure!(
        materials.len() <= MAX_PERSON_MATERIALS && poses.len() <= MAX_PERSON_MATERIALS,
        "too many body shaping materials"
    );
    ensure!(
        materials.is_empty() || materials.len() == poses.len(),
        "body shaping pose count mismatch"
    );
    for (index, material) in materials.iter().enumerate() {
        ensure!(
            material.pose_index == index,
            "body shaping pose indices must be unique and in context order"
        );
        material.validate(&poses[index], source_width, source_height)?;
        ensure!(proxy_width > 1 && proxy_height > 1 && proxy_width <= 2048 && proxy_height <= 2048,
            "body shaping requires a nondegenerate 2D analysis proxy of at most 2048 pixels per side");
        let sx = (source_width - 1) as f32 / (proxy_width - 1) as f32;
        let sy = (source_height - 1) as f32 / (proxy_height - 1) as f32;
        let source_bbox = [
            material.proxy_bbox[0] * sx,
            material.proxy_bbox[1] * sy,
            material.proxy_bbox[2] * sx,
            material.proxy_bbox[3] * sy,
        ];
        ensure!(
            source_bbox == material.source_bbox,
            "body shaping proxy/source bbox mismatch"
        );
        let (x, y, side) = crate::body_shaping_v1_inputs::crop_for_bbox(
            proxy_width as usize,
            proxy_height as usize,
            material.proxy_bbox,
        )
        .with_context(|| format!("body shaping pose {index} crop"))?;
        let scale = (256.0 / f64::from(side)) as f32;
        let inverse = (f64::from(side) / 256.0) as f32;
        let forward = [
            scale / sx,
            0.0,
            (-f64::from(x) * 256.0 / f64::from(side) - 0.25) as f32,
            0.0,
            scale / sy,
            (-f64::from(y) * 256.0 / f64::from(side) - 0.25) as f32,
        ];
        let inverse = [inverse * sx, 0.0, 0.0, inverse * sy];
        if let Some(fields) = &material.base_fields {
            ensure!(
                fields[0].flow_from_source == forward && fields[0].source_from_flow == inverse,
                "body shaping pose {index} matrices do not match its source crop"
            );
        }
        if let Some(mask) = &material.local_mask {
            let [x1, y1, x2, y2] = material.proxy_bbox.map(|v| v as i32);
            let (x1, x2) = (
                x1.clamp(0, proxy_width as i32),
                x2.clamp(0, proxy_width as i32),
            );
            let (y1, y2) = (
                y1.clamp(0, proxy_height as i32),
                y2.clamp(0, proxy_height as i32),
            );
            let (width, height) = (x2 - x1, y2 - y1);
            let (mw, mh) = crate::body_shaping_local_v1_inputs::mask_dimensions(width, height);
            let origin = [
                (f64::from(x1 as f32) * f64::from(sx)) as f32,
                (f64::from(y1 as f32) * f64::from(sy)) as f32,
            ];
            let steps = [
                (f64::from((f64::from(width) / mw as f64) as f32) * f64::from(sx)) as f32,
                (f64::from((f64::from(height) / mh as f64) as f32) * f64::from(sy)) as f32,
            ];
            ensure!(
                mask.width as usize == mw
                    && mask.height as usize == mh
                    && mask.roi_origin == origin
                    && mask.source_from_mask == steps,
                "body shaping pose {index} local geometry does not match its independent rectangle"
            );
        }
    }
    let mut source_hash = None;
    for material in materials {
        for feedback in &material.feedback_scopes {
            let key = &feedback.key;
            key.validate(poses.len())?;
            ensure!(source_hash.is_none_or(|hash| hash == &key.source_rgb_sha256),
                "body feedback scopes must share their source RGB SHA256");
            source_hash = Some(&key.source_rgb_sha256);
            let first = key.pose_indices[0];
            let all_people = key.pose_indices.iter().copied().eq(0..poses.len());
            let face_scope = poses[first].face_index.is_some_and(|face| {
                key.pose_indices.iter().copied().eq(poses.iter().enumerate()
                    .filter_map(|(index, pose)| (pose.face_index == Some(face)).then_some(index)))
            });
            ensure!(all_people || face_scope, "unreachable body feedback selection");
            let pregnant = key.condition_codes.iter().all(|&code| code == 2);
            for (&index, &code) in key.pose_indices.iter().zip(&key.condition_codes) {
                ensure!(pregnant || materials[index].normal_condition == Some(code) && code <= 1,
                    "body feedback ordinary scope lacks its current condition");
                let peer = materials[index].feedback_scopes.iter().find(|peer| peer.key == *key)
                    .context("body feedback scope missing selected person")?;
                ensure!(peer.stage_rgb_sha256 == feedback.stage_rgb_sha256,
                    "body feedback scope has inconsistent common O1 SHA256");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        body_shaping_local_v1_inputs::prepare_local_inputs, body_shaping_v1_inputs::prepare_inputs,
    };

    #[test]
    fn source_validation_matches_real_square_and_rectangle_preprocessing() {
        let image = image::RgbImage::new(17, 13);
        let (source_width, source_height) = (73, 59);
        let (sx, sy) = (72.0 / 16.0, 58.0 / 12.0);
        for proxy_bbox in [
            [1.9, 2.9, 15.8, 11.3],
            [-4.9, -8.1, 19.7, 16.8],
            [16.0, 0.0, 17.0, 13.0],
            [2.0, 12.0, 15.0, 13.0],
        ] {
            let prepared =
                prepare_inputs(image.as_raw(), 17, 13, proxy_bbox, &[[0.0; 3]; 17]).unwrap();
            let planar = vec![0.12345679; 256 * 256 * 2];
            let mut field =
                BodyShapingFlowField::from_planar_output(&prepared, &[1, 2, 256, 256], &planar, 0)
                    .unwrap();
            field.scale_to_source(sx, sy).unwrap();
            assert!(field
                .interleaved_xy
                .iter()
                .all(|value| value.to_bits() == 0.12345679f32.to_bits()));
            let local_inputs = prepare_local_inputs(image.as_raw(), 17, 13, proxy_bbox).unwrap();
            let mut mask = LocalBodyShapingMask::from_logits(
                &local_inputs,
                &[1, 11, 512, 384],
                &vec![0.0; 11 * 512 * 384],
            )
            .unwrap();
            mask.scale_to_source(sx, sy).unwrap();
            mask.source_width = source_width;
            mask.source_height = source_height;
            let bbox = [
                proxy_bbox[0] * sx,
                proxy_bbox[1] * sy,
                proxy_bbox[2] * sx,
                proxy_bbox[3] * sy,
            ];
            let pose = PoseInstance {
                person_id: 0,
                instance_id: None,
                bbox,
                score: 1.0,
                keypoints: [[0.0; 3]; 17],
                face_index: None,
                reliability: 1.0,
            };
            let material = BodyShapingPersonMaterial {
                pose_index: 0,
                source_bbox: bbox,
                proxy_bbox,
                normal_condition: None,
                base_fields: Some(std::array::from_fn(|condition| {
                    let mut field = field.clone();
                    field.condition = condition as i64;
                    field
                })),
                feedback_scopes: Vec::new(),
                local_mask: Some(mask),
            };
            validate_materials(&[material], &[pose], source_width, source_height, 17, 13).unwrap();
        }
    }
}
