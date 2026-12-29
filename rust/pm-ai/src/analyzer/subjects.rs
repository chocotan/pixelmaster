use crate::{
    person_detector::{DetectionSource, PersonBox},
    pose::{PoseInstance, MAX_PERSONS},
    subject_ranking::{area, covers, rank, AnalysisRankingPolicy, Candidate, FaceLink},
    Face,
};
use image::RgbImage;

fn intersection_area(a: [f32; 4], b: [f32; 4]) -> f32 {
    area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ])
}

/// Remove redundant multi-face composite detector boxes when every covered face already
/// has a strictly cleaner, tighter box covering fewer faces (or when a smaller higher-score
/// detector box covering the exact same multi-face set is enclosed inside the wrapper).
/// Single-person images and genuine multi-face boxes that uniquely cover at least one face
/// are never pruned.
fn prune_redundant_composite_boxes(people: &mut Vec<PersonBox>, faces: &[Face]) {
    if faces.len() < 2 || people.len() < 2 {
        return;
    }
    let covered: Vec<Vec<usize>> = people
        .iter()
        .map(|p| {
            faces
                .iter()
                .enumerate()
                .filter(|(_, f)| covers(p.bbox, f.bbox))
                .map(|(fi, _)| fi)
                .collect()
        })
        .collect();
    let areas: Vec<f32> = people.iter().map(|p| area(p.bbox)).collect();

    let mut drop_flags = vec![false; people.len()];
    for i in 0..people.len() {
        if people[i].source != DetectionSource::Detector || covered[i].len() < 2 {
            continue;
        }
        // Case A: Every face covered by composite box `i` already has a smaller box covering
        // strictly fewer faces (e.g. a 3-person wrapper box overlapping 3 individual boxes).
        let every_face_has_tighter_box = covered[i].iter().all(|&fi| {
            (0..people.len()).any(|j| {
                j != i
                    && !drop_flags[j]
                    && covered[j].len() < covered[i].len()
                    && covered[j].contains(&fi)
                    && areas[j] < areas[i]
            })
        });
        // Case B: Exact same multi-face set covered by a smaller, higher-score detector box
        // that sits >= 85% inside wrapper `i` (e.g. full-height stretched duplicate of a standing subject).
        let dominated_same_set = (0..people.len()).any(|j| {
            j != i
                && !drop_flags[j]
                && people[j].source == DetectionSource::Detector
                && covered[j] == covered[i]
                && areas[j] < areas[i] * 0.85
                && people[j].score >= people[i].score
                && intersection_area(people[j].bbox, people[i].bbox) >= 0.85 * areas[j]
        });
        if every_face_has_tighter_box || dominated_same_set {
            drop_flags[i] = true;
        }
    }
    if drop_flags.iter().any(|&d| d) {
        let mut idx = 0usize;
        people.retain(|_| {
            let keep = !drop_flags[idx];
            idx += 1;
            keep
        });
    }
}

/// Ensure every prominent face has its own dedicated `PersonBox` (1-to-1 coverage),
/// synthesizing a tight head-and-torso ROI whenever a composite detector box covers
/// multiple faces without providing separate individual boxes.
fn protect_faces(people: &mut Vec<PersonBox>, faces: &[Face], w: f32, h: f32) {
    prune_redundant_composite_boxes(people, faces);
    if faces.is_empty() {
        return;
    }

    let mut by_area: Vec<usize> = (0..faces.len()).collect();
    by_area.sort_by(|&a, &b| area(faces[b].bbox).total_cmp(&area(faces[a].bbox)));
    let cutoff = by_area.first().map_or(0.0, |&i| area(faces[i].bbox) * 0.25);
    let top_by_area: Vec<usize> = by_area.iter().copied().take(MAX_PERSONS).collect();

    let eligible: Vec<usize> = (0..faces.len())
        .filter(|&i| top_by_area.contains(&i) || area(faces[i].bbox) >= cutoff)
        .collect();
    if eligible.is_empty() {
        return;
    }

    // Count how many eligible faces each existing box covers, and which boxes cover each face.
    let box_face_counts: Vec<usize> = people
        .iter()
        .map(|p| {
            eligible
                .iter()
                .filter(|&&fi| covers(p.bbox, faces[fi].bbox))
                .count()
        })
        .collect();
    let face_covering_boxes: Vec<Vec<usize>> = eligible
        .iter()
        .map(|&fi| {
            people
                .iter()
                .enumerate()
                .filter(|(_, p)| covers(p.bbox, faces[fi].bbox))
                .map(|(bi, _)| bi)
                .collect()
        })
        .collect();

    // Process most-constrained faces first (fewest covering boxes), breaking ties by larger face.
    let mut order: Vec<usize> = (0..eligible.len()).collect();
    order.sort_by(|&a, &b| {
        face_covering_boxes[a]
            .len()
            .cmp(&face_covering_boxes[b].len())
            .then_with(|| area(faces[eligible[b]].bbox).total_cmp(&area(faces[eligible[a]].bbox)))
    });

    let mut box_claimed = vec![false; people.len()];
    let mut face_has_box = vec![false; faces.len()];
    for ord_idx in order {
        let fi = eligible[ord_idx];
        let face = &faces[fi];
        let fcy = 0.5 * (face.bbox[1] + face.bbox[3]);
        // Pick the cleanest unclaimed covering box: prefer upper-body placement, fewest covered faces,
        // and tightest box area.
        let best_box = face_covering_boxes[ord_idx]
            .iter()
            .copied()
            .filter(|&bi| !box_claimed[bi])
            .min_by(|&a, &b| {
                let upper = |bi: usize| {
                    let bb = people[bi].bbox;
                    let bh = (bb[3] - bb[1]).max(1.0);
                    let rel_y = (fcy - bb[1]) / bh;
                    u8::from(rel_y > 0.60)
                };
                upper(a)
                    .cmp(&upper(b))
                    .then_with(|| box_face_counts[a].cmp(&box_face_counts[b]))
                    .then_with(|| area(people[a].bbox).total_cmp(&area(people[b].bbox)))
            });
        if let Some(bi) = best_box {
            box_claimed[bi] = true;
            face_has_box[fi] = true;
        }
    }

    for &fi in &eligible {
        if face_has_box[fi] {
            continue;
        }
        let face = &faces[fi];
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_face(bbox: [f32; 4], score: f32) -> Face {
        Face {
            bbox,
            score,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.5; 3],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    fn mk_box(bbox: [f32; 4], score: f32) -> PersonBox {
        PersonBox {
            bbox,
            score,
            source: DetectionSource::Detector,
        }
    }

    #[test]
    fn protect_faces_synthesizes_second_box_when_composite_covers_two_faces() {
        // Reproduces DSC09588: B3 covers both F1 and F7; F7 must receive a FaceSynthesis box.
        let faces = vec![
            mk_face([683.7, 453.4, 764.4, 550.7], 0.88),
            mk_face([612.8, 465.9, 681.0, 553.7], 0.79),
        ];
        let mut people = vec![mk_box([475.7, 350.2, 832.1, 1308.1], 0.77)];
        protect_faces(&mut people, &faces, 2048.0, 1365.0);
        assert_eq!(people.len(), 2);
        assert_eq!(people[1].source, DetectionSource::FaceSynthesis);
        assert!(covers(people[1].bbox, faces[1].bbox));
    }

    #[test]
    fn prune_redundant_composite_drops_wrapper_but_keeps_unique_multi_face_box() {
        // Reproduces DSC04626: B3 wraps [0,1,2] while B0=[0], B1=[1], B2=[0,2] are tighter.
        let faces = vec![
            mk_face([900.8, 881.1, 997.7, 1026.0], 0.78),
            mk_face([437.5, 488.7, 539.4, 610.1], 0.82),
            mk_face([760.0, 570.0, 860.0, 690.0], 0.80),
        ];
        let mut people = vec![
            mk_box([622.6, 819.8, 1181.6, 1869.7], 0.89),
            mk_box([17.1, 412.4, 689.0, 1334.3], 0.75),
            mk_box([556.1, 432.1, 1144.9, 1129.5], 0.49),
            mk_box([369.5, 436.0, 1172.1, 1676.6], 0.45),
        ];
        prune_redundant_composite_boxes(&mut people, &faces);
        assert_eq!(people.len(), 3);
        assert!((people[2].score - 0.49).abs() < 1e-6);
    }
}
