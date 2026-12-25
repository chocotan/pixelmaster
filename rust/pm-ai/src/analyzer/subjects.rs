use crate::{
    person_detector::{DetectionSource, PersonBox},
    pose::{PoseInstance, MAX_PERSONS},
    subject_ranking::{area, covers, rank, AnalysisRankingPolicy, Candidate, FaceLink},
    Face,
};
use image::RgbImage;

fn protect_faces(people: &mut Vec<PersonBox>, faces: &[Face], w: f32, h: f32) {
    let mut by_area: Vec<_> = (0..faces.len()).collect();
    by_area.sort_by(|&a, &b| area(faces[b].bbox).total_cmp(&area(faces[a].bbox)));
    let cutoff = by_area.first().map_or(0.0, |&i| area(faces[i].bbox) * 0.25);
    by_area.truncate(MAX_PERSONS);
    for (i, face) in faces.iter().enumerate() {
        if (!by_area.contains(&i) && area(face.bbox) < cutoff)
            || people.iter().any(|p| covers(p.bbox, face.bbox))
        {
            continue;
        }
        let [l, t, r, b] = face.bbox;
        let (dx, dy) = (0.7 * (r - l), b - t);
        let bbox = [
            (l - dx).max(0.0),
            (t - 0.4 * dy).max(0.0),
            (r + dx).min(w),
            (b + 3.0 * dy).min(h),
        ];
        if bbox[2] - bbox[0] >= 2.0 && bbox[3] - bbox[1] >= 2.0 {
            people.push(PersonBox {
                bbox,
                score: face.score,
                source: DetectionSource::FaceSynthesis,
            });
        }
    }
}

fn ranked_boxes(
    image: &RgbImage,
    faces: &[Face],
    boxes: &[PersonBox],
    associated: Option<&[PoseInstance]>,
    group: Option<bool>,
) -> (Vec<PersonBox>, bool) {
    let (w, h) = (image.width().max(1) as f32, image.height().max(1) as f32);
    let norm = |[l, t, r, b]: [f32; 4]| [l / w, t / h, r / w, b / h];
    let norm_faces: Vec<_> = faces.iter().map(|f| (norm(f.bbox), f.score)).collect();
    let candidates: Vec<_> = boxes
        .iter()
        .map(|p| Candidate {
            bbox: norm(p.bbox),
            confidence: p.score,
            link: match associated {
                None => FaceLink::ByCenter,
                Some(poses) => FaceLink::Associated(
                    poses
                        .iter()
                        .find(|pose| pose.bbox == p.bbox)
                        .and_then(|pose| pose.face_index),
                ),
            },
        })
        .collect();
    let (ranked, group) = rank(
        image,
        &candidates,
        &norm_faces,
        &AnalysisRankingPolicy,
        group,
    );
    (
        ranked
            .into_iter()
            .take(MAX_PERSONS)
            .map(|p| boxes[p.index])
            .collect(),
        group,
    )
}

/// Select body crops before pose inference. Face and garment indices stay in proxy space.
pub fn primary_subjects(image: &RgbImage, faces: &[Face], boxes: &[PersonBox]) -> Vec<PersonBox> {
    let mut people = boxes.to_vec();
    protect_faces(
        &mut people,
        faces,
        image.width() as f32,
        image.height() as f32,
    );
    if people.len() <= 1 {
        return people;
    }
    ranked_boxes(image, faces, &people, None, None).0
}

/// Re-score the selected crops using their one-to-one pose associations before assigning slots.
pub(super) fn order_faces_with_image(
    image: &RgbImage,
    faces: &mut [Face],
    poses: &mut [PoseInstance],
    subjects: &Subjects,
) {
    let ranked = &subjects.bodies;
    if faces.len() < 2 || ranked.len() < 2 {
        return order_faces(faces, poses, ranked);
    }
    let (associated, _) = ranked_boxes(image, faces, ranked, Some(poses), Some(subjects.group));
    order_faces(faces, poses, &associated);
}

/// Keep spatial person IDs stable while prioritizing matched faces in crop order.
pub(super) fn order_faces(faces: &mut [Face], poses: &mut [PoseInstance], ranked: &[PersonBox]) {
    if faces.len() < 2 {
        return;
    }
    faces.sort_by_key(|face| {
        face.person_id
            .and_then(|id| poses.iter().find(|p| p.person_id == id))
            .and_then(|pose| ranked.iter().position(|p| p.bbox == pose.bbox))
            .unwrap_or(usize::MAX)
    });
    for pose in poses {
        pose.face_index = faces
            .iter()
            .position(|f| f.person_id == Some(pose.person_id));
    }
}

#[derive(Clone)]
pub(crate) struct Subjects {
    pub group: bool,
    pub faces: Vec<Face>,
    pub bodies: Vec<PersonBox>,
    pub garments: Vec<PersonBox>,
}

pub(super) fn prepare(
    image: &RgbImage,
    detected: &[Face],
    boxes: &[PersonBox],
    frame: Option<&crate::body_parser::PersonCrop>,
    retry: impl FnOnce([f32; 4]) -> anyhow::Result<Vec<Face>>,
) -> anyhow::Result<Subjects> {
    use crate::subject_ranking::{box_sharpness, rank_faces};
    let (w, h) = (image.width() as f32, image.height() as f32);
    let mut faces = detected.to_vec();
    let mut people = boxes.to_vec();
    protect_faces(&mut people, &faces, w, h);
    let mut expanded = people.clone();
    let mut retry = Some(retry);
    let regions = frame
        .map(|crop| crop.foreground())
        .transpose()?
        .unwrap_or_default();
    for region in regions {
        let [l, t, r, b] = region.bbox;
        let owners = region.owners(&people);
        if let Some(&i) = owners.first() {
            let face_boxes: Vec<_> = faces.iter().map(|f| f.bbox).collect();
            if let Some(garment) = region.garment_bbox(&people, &owners, &face_boxes) {
                expanded[i].bbox = garment;
            }
        } else if retry.is_some()
            && region.fraction >= 0.15
            && people
                .iter()
                .all(|p| crate::scrfd::iou(&region.bbox, &p.bbox) < 0.15)
        {
            let sharp = box_sharpness(image, [l / w, t / h, r / w, b / h]);
            if sharp > 0.0 && sharp >= box_sharpness(image, [0.0, 0.0, 1.0, 1.0]) {
                let person = PersonBox {
                    bbox: region.bbox,
                    score: 0.5,
                    source: DetectionSource::SemanticRescue,
                };
                for face in retry.take().unwrap()(region.bbox)? {
                    if faces
                        .iter()
                        .all(|f| crate::scrfd::iou(&f.bbox, &face.bbox) < 0.4)
                    {
                        faces.push(face);
                    }
                }
                rank_faces(&mut faces);
                people.push(person);
                expanded.push(person);
            }
        }
    }
    let (bodies, group) = ranked_boxes(image, &faces, &people, None, None);
    let garments = bodies
        .iter()
        .map(|p| expanded[people.iter().position(|q| q.bbox == p.bbox).unwrap()])
        .collect();
    Ok(Subjects {
        group,
        faces,
        bodies,
        garments,
    })
}
