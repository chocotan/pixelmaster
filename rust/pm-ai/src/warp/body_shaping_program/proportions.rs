//! Forward measured controls into the leg and height coordinate systems.
use super::*;
use crate::warp::{
    body_shaping_height_items::{HeightPrepareErrorKind, OrientedHeightStatus},
    body_shaping_legs::{measure_sole, prepare_long_legs_with_soles, LegDisposition},
};
use crate::Face;

#[derive(Clone, Copy)]
enum Bounds {
    /// A detector can report the whole frame or no useful bounding box.
    Pose { canvas: [u32; 2] },
    /// Every corner of an actual face must be reliable to permit leg stretching.
    FaceGuard,
}

impl PreparedBodyProgram<'_> {
    pub(super) fn prepare_proportions(
        &mut self,
        a: &PhotoAnalysis,
        p: &LiquifyParams,
        active_face: Option<usize>,
        selected: &[usize],
    ) -> Result<()> {
        let canvas = [a.source_width, a.source_height];
        let mut poses = Vec::new();
        if p.long_legs != 0.0 || p.body_height != 0.0 {
            poses = a.context.poses.clone();
            self.prepare_legs(a, p, active_face, &mut poses, canvas)?;
        } else {
            self.report.add(
                "longLegs",
                0.0,
                false,
                true,
                "zero parent disables both leg children",
            );
        }
        self.prepare_height_from_legs(&poses, selected, p.body_height, canvas)?;

        let parent = self
            .report
            .feature("longLegs")
            .context("missing leg support")?
            .clone();
        for (key, raw) in [
            ("longLegsThigh", p.long_legs_thigh),
            ("longLegsCalf", p.long_legs_calf),
        ] {
            self.report.add(
                key,
                raw,
                parent.applied && p.long_legs != 0.0,
                parent.applied,
                if p.long_legs == 0.0 {
                    "zero parent disables child offsets"
                } else {
                    &parent.reason
                },
            );
        }
        Ok(())
    }

    fn prepare_legs(
        &mut self,
        a: &PhotoAnalysis,
        p: &LiquifyParams,
        active_face: Option<usize>,
        poses: &mut [PoseInstance],
        canvas: [u32; 2],
    ) -> Result<()> {
        // Measure each sole in the original owner's mask before forwarding any
        // points on that pose. The measured sole is already a boundary point.
        let mut sole_points = Vec::with_capacity(poses.len());
        let bank = a.bank();
        for (index, pose) in poses.iter_mut().enumerate() {
            let sole = bank.and_then(|bank| {
                measure_sole(
                    pose,
                    bank,
                    Some(a.owner_for_pose(index)?),
                    [a.proxy_width, a.proxy_height],
                    canvas,
                )
            });
            sole_points.push(match sole {
                Some(point) => self.forward_before_legs(point)?,
                None => None,
            });
            for [x, y, score] in &mut pose.keypoints {
                let boundary = center_to_boundary([*x, *y]);
                [*x, *y] = match self.forward_before_legs(boundary)? {
                    Some(mapped) => mapped,
                    None => {
                        *score = 0.0;
                        boundary
                    }
                };
            }
            if let Some(mapped) = self.forward_bounds(pose.bbox, Bounds::Pose { canvas })? {
                pose.bbox = mapped;
            }
        }
        let mut faces = a.context.faces.clone();
        let mut faces_reliable = true;
        for face in &mut faces {
            faces_reliable &= self.forward_face(face)?;
        }
        if !faces_reliable {
            self.report.add(
                "longLegs",
                p.long_legs,
                false,
                false,
                "face guard could not be forwarded reliably through AI/local stages",
            );
            return Ok(());
        }
        let legs = prepare_long_legs_with_soles(
            poses,
            &faces,
            p,
            active_face,
            canvas.map(|size| size as f32),
            &sole_points,
        )?;
        let applied = matches!(legs.disposition, LegDisposition::Applicable(_));
        self.report.add(
            "longLegs",
            p.long_legs,
            applied,
            applied || matches!(legs.disposition, LegDisposition::Identity),
            legs.reason(),
        );
        self.legs = Some(legs);
        Ok(())
    }

    fn prepare_height_from_legs(
        &mut self,
        poses: &[PoseInstance],
        indices: &[usize],
        strength: f32,
        canvas: [u32; 2],
    ) -> Result<()> {
        if strength == 0.0 {
            self.report
                .add("bodyHeight", 0.0, false, true, "zero height parameter");
            return Ok(());
        }
        if indices.is_empty() {
            self.report.add(
                "bodyHeight",
                strength,
                false,
                false,
                "no selected real height pose",
            );
            return Ok(());
        }
        // Only the selected poses feed the height stage. The leg stage needed
        // all subjects above to reason about overlap and face guards.
        let mut selected: Vec<_> = indices.iter().map(|&i| poses[i].clone()).collect();
        if let Some(legs) = &self.legs {
            for pose in &mut selected {
                for [x, y, _] in &mut pose.keypoints {
                    if let Some(q) = legs.forward_top_left([*x, *y]) {
                        [*x, *y] = q;
                    }
                }
            }
        }
        match prepare_height(&selected, strength, canvas) {
            Ok(height) => {
                self.report.add(
                    "bodyHeight",
                    strength,
                    matches!(height.status, OrientedHeightStatus::Applicable(_)),
                    !matches!(height.status, OrientedHeightStatus::NotApplicable),
                    height.reason(),
                );
                self.height = Some(height);
            }
            Err(error) if error.kind == HeightPrepareErrorKind::Unavailable => {
                self.report
                    .add("bodyHeight", strength, false, false, error.reason)
            }
            Err(error) => return Err(error).context("bodyHeight geometry"),
        }
        Ok(())
    }

    fn forward_bounds(&self, bbox: [f32; 4], kind: Bounds) -> Result<Option<[f32; 4]>> {
        let [x0, y0, x1, y1] = bbox;
        let valid = bbox.iter().all(|v| v.is_finite()) && x0 <= x1 && y0 <= y1;
        match kind {
            Bounds::FaceGuard => ensure!(valid, "invalid body face guard bbox"),
            Bounds::Pose {
                canvas: [width, height],
            } => {
                let full =
                    x0 <= 0.5 && y0 <= 0.5 && x1 >= width as f32 - 0.5 && y1 >= height as f32 - 0.5;
                if full || !valid {
                    return Ok(None);
                }
            }
        }
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut complete = true;
        for corner in [[x0, y0], [x1, y0], [x0, y1], [x1, y1]] {
            let Some([x, y]) = self.forward_before_legs(center_to_boundary(corner))? else {
                if matches!(kind, Bounds::FaceGuard) {
                    return Ok(None);
                }
                // Still propagate hard errors from the remaining pose corners.
                complete = false;
                continue;
            };
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].min(y);
            bounds[2] = bounds[2].max(x);
            bounds[3] = bounds[3].max(y);
        }
        Ok(complete.then_some(bounds))
    }

    fn forward_face(&self, face: &mut Face) -> Result<bool> {
        let Some(bbox) = self.forward_bounds(face.bbox, Bounds::FaceGuard)? else {
            return Ok(false);
        };
        face.bbox = bbox;
        for point in face
            .kps
            .iter_mut()
            .chain(&mut face.landmarks)
            .chain(face.landmarks_194.iter_mut().flatten())
        {
            let Some(mapped) = self.forward_before_legs(center_to_boundary(*point))? else {
                return Ok(false);
            };
            *point = mapped;
        }
        Ok(true)
    }
}
