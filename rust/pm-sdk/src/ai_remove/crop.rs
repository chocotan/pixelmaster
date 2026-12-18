//! ROI bounding-box normalization, crop-frame projection, padding, and resize helpers
//! for AI Object & Passerby Removal.

use image::GrayImage;
use pm_ai::passerby::PersonDetection;

const OVERLAY_MAX_EDGE: u32 = 768;
const BRUSH_RADIUS_NORM_MIN: f32 = 0.003;
const BRUSH_RADIUS_NORM_MAX: f32 = 0.35;
const BRUSH_RADIUS_PX_MIN: f32 = 2.0;
const POLYLINE_SEG_LEN_EPSILON: f32 = 1e-6;
const KEYPOINT_VISIBLE_CONFIDENCE: f32 = 0.30;
const MIN_POSE_SCORE_WITHOUT_FACE: f32 = 0.45;
const MIN_VISIBLE_KEYPOINTS: usize = 3;
const MIN_POSE_RELIABILITY: f32 = 0.18;
const FALLBACK_FACE_PAD_X: f32 = 0.7;
const FALLBACK_FACE_PAD_TOP: f32 = 0.4;
const FALLBACK_FACE_PAD_BOTTOM: f32 = 3.0;

pub(super) fn overlay_scaled_dimensions(width: u32, height: u32) -> (u32, u32, f32) {
    let scale = (OVERLAY_MAX_EDGE as f32 / width.max(height).max(1) as f32).min(1.0);
    let ow = ((width as f32 * scale).round() as u32).max(1);
    let oh = ((height as f32 * scale).round() as u32).max(1);
    (ow, oh, scale)
}

pub(super) fn resize_mask_nearest(mask: &GrayImage, width: u32, height: u32) -> GrayImage {
    if mask.dimensions() == (width, height) {
        mask.clone()
    } else {
        image::imageops::resize(mask, width, height, image::imageops::FilterType::Nearest)
    }
}

/// Paint a smooth circular-capped polyline onto a binary `GrayImage`.
pub(super) fn paint_polyline_mask(
    mask: &mut GrayImage,
    points: &[[f32; 2]],
    radius_norm: f32,
    val: u8,
) {
    let (w, h) = mask.dimensions();
    if w == 0 || h == 0 || points.is_empty() {
        return;
    }
    let fw = w as f32;
    let fh = h as f32;
    let r = (radius_norm.clamp(BRUSH_RADIUS_NORM_MIN, BRUSH_RADIUS_NORM_MAX) * fw.min(fh))
        .max(BRUSH_RADIUS_PX_MIN);
    let r2 = r * r;

    let pts: Vec<[f32; 2]> = points
        .iter()
        .map(|p| [p[0].clamp(0.0, 1.0) * fw, p[1].clamp(0.0, 1.0) * fh])
        .collect();

    let (x0, y0, x1, y1) = polyline_pixel_bounds(&pts, r, w, h);

    for y in y0..=y1 {
        let py = y as f32 + 0.5;
        for x in x0..=x1 {
            let px = x as f32 + 0.5;
            if dist_sq_to_polyline(px, py, &pts) <= r2 {
                mask.put_pixel(x, y, image::Luma([val]));
            }
        }
    }
}

fn polyline_pixel_bounds(pts: &[[f32; 2]], radius: f32, w: u32, h: u32) -> (u32, u32, u32, u32) {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in pts {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    let x0 = ((min_x - radius).floor() as i32).clamp(0, w as i32 - 1) as u32;
    let y0 = ((min_y - radius).floor() as i32).clamp(0, h as i32 - 1) as u32;
    let x1 = ((max_x + radius).ceil() as i32).clamp(0, w as i32 - 1) as u32;
    let y1 = ((max_y + radius).ceil() as i32).clamp(0, h as i32 - 1) as u32;
    (x0, y0, x1, y1)
}

fn dist_sq_to_polyline(px: f32, py: f32, pts: &[[f32; 2]]) -> f32 {
    if pts.len() == 1 {
        let dx = px - pts[0][0];
        let dy = py - pts[0][1];
        return dx * dx + dy * dy;
    }
    let mut best = f32::INFINITY;
    for seg in pts.windows(2) {
        let [ax, ay] = seg[0];
        let [bx, by] = seg[1];
        let abx = bx - ax;
        let aby = by - ay;
        let len2 = abx * abx + aby * aby;
        let t = if len2 <= POLYLINE_SEG_LEN_EPSILON {
            0.0
        } else {
            (((px - ax) * abx + (py - ay) * aby) / len2).clamp(0.0, 1.0)
        };
        let cx = ax + t * abx;
        let cy = ay + t * aby;
        let dx = px - cx;
        let dy = py - cy;
        let d2 = dx * dx + dy * dy;
        if d2 < best {
            best = d2;
        }
    }
    best
}

fn map_face_box_to_output(
    bbox: [f32; 4],
    face_w: f32,
    face_h: f32,
    crop_frame: Option<pm_engine::crop::CropFrame>,
) -> [f32; 4] {
    if let Some(frame) = crop_frame {
        let corners = [
            frame.source_to_output([bbox[0] as f64, bbox[1] as f64]),
            frame.source_to_output([bbox[2] as f64, bbox[1] as f64]),
            frame.source_to_output([bbox[0] as f64, bbox[3] as f64]),
            frame.source_to_output([bbox[2] as f64, bbox[3] as f64]),
        ];
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for [cx, cy] in corners {
            x0 = x0.min(cx as f32);
            y0 = y0.min(cy as f32);
            x1 = x1.max(cx as f32);
            y1 = y1.max(cy as f32);
        }
        [x0, y0, x1, y1]
    } else {
        [
            bbox[0] / face_w,
            bbox[1] / face_h,
            bbox[2] / face_w,
            bbox[3] / face_h,
        ]
    }
}

#[cfg(test)]
pub(super) fn build_person_detections(
    poses: &[pm_ai::pose::PoseInstance],
    faces: &[pm_ai::Face],
    rgb_size: (u32, u32),
    analysis_source_size: Option<(u32, u32)>,
    crop_frame: Option<pm_engine::crop::CropFrame>,
) -> Vec<PersonDetection> {
    let (w, h) = (rgb_size.0.max(1) as f32, rgb_size.1.max(1) as f32);
    let (face_w, face_h) = match analysis_source_size {
        Some((sw, sh)) if sw > 0 && sh > 0 => (sw as f32, sh as f32),
        _ => (w, h),
    };
    let norm_faces: Vec<([f32; 4], f32)> = faces
        .iter()
        .map(|f| (map_face_box_to_output(f.bbox, face_w, face_h, crop_frame), f.score))
        .collect();
    build_person_detections_from_norm_faces(poses, &norm_faces, rgb_size)
}

/// Project faces using full `OutputToSourceMapper` (covers optical LUT, distortion, keystone,
/// crop/rotate/flip, and dense portrait warp) before pairing with pose detections.
pub(crate) fn project_faces_with_mapper(
    faces: &[pm_ai::Face],
    mapper: Option<&crate::masks::OutputToSourceMapper>,
    rgb_size: (u32, u32),
    analysis_source_size: Option<(u32, u32)>,
    crop_frame: Option<pm_engine::crop::CropFrame>,
) -> Vec<([f32; 4], f32)> {
    let (w, h) = (rgb_size.0.max(1) as f32, rgb_size.1.max(1) as f32);
    let (face_w, face_h) = match analysis_source_size {
        Some((sw, sh)) if sw > 0 && sh > 0 => (sw as f32, sh as f32),
        _ => (w, h),
    };
    faces
        .iter()
        .filter_map(|f| {
            if let Some(m) = mapper {
                let rect = [
                    f.bbox[0] as f64,
                    f.bbox[1] as f64,
                    f.bbox[2] as f64,
                    f.bbox[3] as f64,
                ];
                if let Ok(Some(proj)) = m.project_source_rect(rect) {
                    return Some((
                        [proj[0] as f32, proj[1] as f32, proj[2] as f32, proj[3] as f32],
                        f.score,
                    ));
                }
            }
            Some((map_face_box_to_output(f.bbox, face_w, face_h, crop_frame), f.score))
        })
        .collect()
}

pub(super) fn build_person_detections_from_norm_faces(
    poses: &[pm_ai::pose::PoseInstance],
    norm_faces: &[([f32; 4], f32)],
    rgb_size: (u32, u32),
) -> Vec<PersonDetection> {
    let (w, h) = (rgb_size.0.max(1) as f32, rgb_size.1.max(1) as f32);
    let mut detections: Vec<PersonDetection> = poses
        .iter()
        .filter_map(|p| {
            let bx = [
                (p.bbox[0] / w).clamp(0.0, 1.0),
                (p.bbox[1] / h).clamp(0.0, 1.0),
                (p.bbox[2] / w).clamp(0.0, 1.0),
                (p.bbox[3] / h).clamp(0.0, 1.0),
            ];
            let has_face = norm_faces.iter().any(|(fb, _)| {
                let fcx = 0.5 * (fb[0] + fb[2]);
                let fcy = 0.5 * (fb[1] + fb[3]);
                fcx >= bx[0] && fcx <= bx[2] && fcy >= bx[1] && fcy <= bx[3]
            });
            let visible_kps = p
                .keypoints
                .iter()
                .filter(|kp| kp[2] >= KEYPOINT_VISIBLE_CONFIDENCE)
                .count();
            if !has_face
                && p.score < MIN_POSE_SCORE_WITHOUT_FACE
                && (visible_kps < MIN_VISIBLE_KEYPOINTS || p.reliability < MIN_POSE_RELIABILITY)
            {
                return None;
            }
            Some(PersonDetection {
                bbox_norm: bx,
                confidence: p.score,
                has_face,
            })
        })
        .collect();

    for &(fb, score) in norm_faces {
        let fcx = 0.5 * (fb[0] + fb[2]);
        let fcy = 0.5 * (fb[1] + fb[3]);
        if !(0.0..=1.0).contains(&fcx) || !(0.0..=1.0).contains(&fcy) {
            continue;
        }
        let covered = detections.iter().any(|d| {
            fcx >= d.bbox_norm[0]
                && fcx <= d.bbox_norm[2]
                && fcy >= d.bbox_norm[1]
                && fcy <= d.bbox_norm[3]
        });
        if !covered {
            let fw = (fb[2] - fb[0]).abs();
            let fh = (fb[3] - fb[1]).abs();
            detections.push(PersonDetection {
                bbox_norm: [
                    (fb[0] - fw * FALLBACK_FACE_PAD_X).clamp(0.0, 1.0),
                    (fb[1] - fh * FALLBACK_FACE_PAD_TOP).clamp(0.0, 1.0),
                    (fb[2] + fw * FALLBACK_FACE_PAD_X).clamp(0.0, 1.0),
                    (fb[3] + fh * FALLBACK_FACE_PAD_BOTTOM).clamp(0.0, 1.0),
                ],
                confidence: score,
                has_face: true,
            });
        }
    }
    detections
}
