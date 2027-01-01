//! Resolve stable face slots first, then append unassociated poses in input order.
use super::*;
use instance_partition::SlotAnchor;

const PERSON_ROI_MARGIN_RATIO: f64 = 0.08;
const SINGLE_PERSON_CROP_AREA_THRESHOLD: f64 = 0.35;
const SINGLE_PERSON_CROP_MIN_SIDE_PX: f64 = 16.0;

type BoxPair = ([f32; 4], [f32; 4]);

struct OwnerPoses<'a> {
    matched: Vec<(usize, &'a PoseInstance)>,
    headless: Vec<&'a PoseInstance>,
    face_count: usize,
}

impl<'a> OwnerPoses<'a> {
    fn select(poses: &'a [PoseInstance], faces: &[Face]) -> Result<Self> {
        let mut matched: Vec<_> = poses
            .iter()
            .filter_map(|pose| {
                let index = pose.face_index?;
                (faces.get(index)?.person_id == Some(pose.person_id)).then_some((index, pose))
            })
            .collect();
        // Keep the first pose per person before sorting by face (the bank's public order).
        matched.sort_by_key(|(_, pose)| pose.person_id);
        matched.dedup_by_key(|(_, pose)| pose.person_id);
        matched.sort_by_key(|(index, _)| *index);
        let headless: Vec<_> = poses
            .iter()
            .filter(|pose| pose.face_index.is_none())
            .collect();
        let face_count = faces.len();
        ensure!(
            face_count + headless.len() <= LOCAL_TONE_PERSON_SLOTS,
            "too many logical owners"
        );
        Ok(Self {
            matched,
            headless,
            face_count,
        })
    }

    fn ordered(&self) -> impl Iterator<Item = (usize, &'a PoseInstance)> + '_ {
        self.matched.iter().copied().chain(
            self.headless
                .iter()
                .enumerate()
                .map(move |(i, pose)| (self.face_count + i, *pose)),
        )
    }
}

fn garment_for(pose: &PoseInstance, garments: &[BoxPair]) -> [f32; 4] {
    garments
        .iter()
        .find(|(body, _)| *body == pose.bbox)
        .map_or(pose.bbox, |(_, garment)| *garment)
}

impl ParsedPersons {
    fn claim_face(&mut self, slot: usize) {
        self.slot_face_indices[slot] = slot as i32;
        self.neck_owned[slot] = true;
    }

    fn anchor_pose(&mut self, slot: usize, pose: &PoseInstance, faces: &[Face]) {
        self.slot_anchors[slot] = Some(SlotAnchor {
            pose_bbox: Some(pose.bbox),
            keypoints: Some(pose.keypoints),
            face_bbox: pose
                .face_index
                .and_then(|index| faces.get(index))
                .map(|f| f.bbox),
        });
    }
}

impl BodyParser {
    pub(crate) fn parse_persons_soft(
        &mut self,
        img: &RgbImage,
        poses: &[PoseInstance],
        faces: &[Face],
        frame: Option<PersonCrop>,
        garments: &[([f32; 4], [f32; 4])],
    ) -> Result<ParsedPersons> {
        let (iw, ih) = img.dimensions();
        let mut parsed = ParsedPersons::empty(iw, ih);
        let owners = OwnerPoses::select(poses, faces)?;
        parsed.legacy = owners.matched.is_empty();
        if self.is_clean() {
            for (slot, pose) in owners.ordered() {
                if pose.face_index.is_some() {
                    parsed.claim_face(slot);
                }
                parsed.clean[slot] = Some(self.parse_clean_crop(img, pose.bbox)?);
            }
        } else if faces.len() + owners.headless.len() <= 1 {
            let pose = owners.ordered().next().map(|(_, pose)| pose);
            self.parse_single(img, pose, faces, frame, garments, &mut parsed)?;
        } else {
            parsed.proxy_rgb = Some(instance_partition::ProxyRgb::from_image(img));
            for (slot, pose) in owners.ordered() {
                if pose.face_index.is_some() {
                    parsed.claim_face(slot);
                }
                parsed.anchor_pose(slot, pose, faces);
                self.parse_slot_crop(
                    img,
                    pose.bbox,
                    garment_for(pose, garments),
                    slot,
                    &mut parsed,
                )?;
            }
            self.claim_unmatched_faces(img, faces, frame.as_ref(), &mut parsed)?;
        }
        Ok(parsed)
    }

    fn parse_single(
        &mut self,
        img: &RgbImage,
        pose: Option<&PoseInstance>,
        faces: &[Face],
        frame: Option<PersonCrop>,
        garments: &[BoxPair],
        parsed: &mut ParsedPersons,
    ) -> Result<()> {
        let (iw, ih) = img.dimensions();
        // Only zoom a lone small subject when the garment fits the small ROI too.
        let small_roi = pose.and_then(|pose| {
            let garment_bbox = garment_for(pose, garments);
            (should_crop_single_person(pose.bbox, iw, ih)
                && should_crop_single_person(garment_bbox, iw, ih))
            .then_some((pose, garment_bbox))
        });
        if let Some((pose, garment_bbox)) = small_roi {
            parsed.anchor_pose(0, pose, faces);
            self.parse_slot_crop(img, pose.bbox, garment_bbox, 0, parsed)?;
        } else {
            parsed.crops[0] = Some(match frame {
                Some(crop) if crop.rect == [0, 0, iw, ih] => crop,
                _ => self.parse_frame(img)?,
            });
        }
        if faces.len() == 1 {
            parsed.claim_face(0);
        }
        Ok(())
    }

    fn claim_unmatched_faces(
        &mut self,
        img: &RgbImage,
        faces: &[Face],
        frame: Option<&PersonCrop>,
        parsed: &mut ParsedPersons,
    ) -> Result<()> {
        let unmatched: Vec<_> = (0..faces.len())
            .filter(|&index| !parsed.slot_face_indices.contains(&(index as i32)))
            .collect();
        if unmatched.is_empty() {
            return Ok(());
        }
        let boxes = match frame {
            Some(crop) => crop.component_boxes()?,
            None => self.person_boxes(img)?,
        };
        let mut claimed = vec![false; boxes.len()];
        for slot in unmatched {
            let face = &faces[slot];
            let component = boxes.iter().enumerate().find(|(i, rect)| {
                !claimed[*i]
                    && contains_center(rect, face)
                    && !parsed.slot_face_indices.iter().any(|&assigned| {
                        usize::try_from(assigned)
                            .ok()
                            .and_then(|i| faces.get(i))
                            .is_some_and(|other| contains_center(rect, other))
                    })
            });
            let bbox = match component {
                Some((index, &rect)) => {
                    claimed[index] = true;
                    rect
                }
                None => {
                    let Some(rect) = head_and_torso(face, img.dimensions()) else {
                        continue;
                    };
                    rect
                }
            };
            parsed.claim_face(slot);
            parsed.slot_anchors[slot] = Some(SlotAnchor {
                pose_bbox: Some(bbox),
                keypoints: None,
                face_bbox: Some(face.bbox),
            });
            self.parse_slot_crop(img, bbox, bbox, slot, parsed)?;
        }
        Ok(())
    }

    fn parse_slot_crop(
        &mut self,
        img: &RgbImage,
        bbox: [f32; 4],
        garment_bbox: [f32; 4],
        slot: usize,
        parsed: &mut ParsedPersons,
    ) -> Result<()> {
        let (iw, ih) = img.dimensions();
        let crop = self
            .parse_crop(img, bbox)
            .with_context(|| format!("parse body v5 person slot {slot}"))?;
        // A seated pose or wide dress/ballgown can extend past the pose bbox. Reparse once
        // on the expanded region when clothing or outstretched limbs cross a crop boundary.
        let bounds = person_rect(garment_bbox, iw, ih)?;
        let mut crossed = crop.clipped_edges(iw, ih)?;
        crossed.include(crop.rect, bounds);
        if crossed.any() {
            let wider = if bbox == garment_bbox {
                garment::expanded_rect(crop.rect, crossed, iw, ih)
            } else {
                bounds
            };
            if wider != crop.rect {
                crate::portrait_trace::event("garment_roi", || {
                    serde_json::json!({
                        "slot": slot,
                        "pose": bbox,
                        "before": crop.rect,
                        "after": wider,
                        "edges": { "left": crossed.left, "top": crossed.top, "right": crossed.right, "bottom": crossed.bottom },
                    })
                });
                let extra = self
                    .parse_rect(img, wider)
                    .with_context(|| format!("extend garment for person slot {slot}"))?;
                parsed.garments.push((slot, crossed, extra));
            }
        }
        parsed.crops[slot] = Some(crop);
        Ok(())
    }
}

fn contains_center(rect: &[f32; 4], face: &Face) -> bool {
    let x = 0.5 * (face.bbox[0] + face.bbox[2]);
    let y = 0.5 * (face.bbox[1] + face.bbox[3]);
    x >= rect[0] && x <= rect[2] && y >= rect[1] && y <= rect[3]
}

// Touching people can share a foreground component. A face-local crop lets the
// geodesic partition assign that person without claiming the entire component.
fn head_and_torso(face: &Face, (iw, ih): (u32, u32)) -> Option<[f32; 4]> {
    let [l, t, r, b] = face.bbox;
    let (dx, dy) = (0.7 * (r - l), b - t);
    let synth = [
        (l - dx).max(0.0),
        (t - 0.4 * dy).max(0.0),
        (r + dx).min(iw as f32),
        (b + 3.0 * dy).min(ih as f32),
    ];
    (synth[2] - synth[0] >= 2.0 && synth[3] - synth[1] >= 2.0).then_some(synth)
}

pub(super) fn should_crop_single_person(bbox: [f32; 4], iw: u32, ih: u32) -> bool {
    if iw == 0
        || ih == 0
        || !bbox.iter().all(|v| v.is_finite())
        || bbox[2] <= bbox[0]
        || bbox[3] <= bbox[1]
    {
        return false;
    }
    let fw = iw as f64;
    let fh = ih as f64;
    let x0 = (bbox[0] as f64).clamp(0.0, fw);
    let y0 = (bbox[1] as f64).clamp(0.0, fh);
    let x1 = (bbox[2] as f64).clamp(0.0, fw);
    let y1 = (bbox[3] as f64).clamp(0.0, fh);
    let bw = x1 - x0;
    let bh = y1 - y0;
    bw >= SINGLE_PERSON_CROP_MIN_SIDE_PX
        && bh >= SINGLE_PERSON_CROP_MIN_SIDE_PX
        && (bw * bh) / (fw * fh) < SINGLE_PERSON_CROP_AREA_THRESHOLD
}

pub(super) fn person_rect(bbox: [f32; 4], iw: u32, ih: u32) -> Result<[u32; 4]> {
    ensure!(
        iw > 0
            && ih > 0
            && bbox.iter().all(|v| v.is_finite())
            && bbox[2] > bbox[0]
            && bbox[3] > bbox[1],
        "invalid body v5 person ROI"
    );
    let mx = (bbox[2] as f64 - bbox[0] as f64) * PERSON_ROI_MARGIN_RATIO;
    let my = (bbox[3] as f64 - bbox[1] as f64) * PERSON_ROI_MARGIN_RATIO;
    let rect = [
        (bbox[0] as f64 - mx).floor().clamp(0.0, iw as f64) as u32,
        (bbox[1] as f64 - my).floor().clamp(0.0, ih as f64) as u32,
        (bbox[2] as f64 + mx).ceil().clamp(0.0, iw as f64) as u32,
        (bbox[3] as f64 + my).ceil().clamp(0.0, ih as f64) as u32,
    ];
    ensure!(
        rect[0] < rect[2] && rect[1] < rect[3],
        "body v5 person ROI is outside the image"
    );
    Ok(rect)
}
