//! Automatic Main-Subject vs. Passerby classification & mask synthesis.
//!
//! Combines five complementary cues to reliably distinguish foreground hero portrait
//! subjects from unwanted background passersby:
//!   1. Bounding-box area ratio (larger = more likely main subject)
//!   2. Relative depth proximity from Depth Anything V2 (closer = main subject)
//!   3. Local focus sharpness via Laplacian variance (in-focus = main subject; bokeh = passerby)
//!   4. Framing centrality (centered = main subject; clipped at edge = passerby)
//!   5. Frontal face detection match (detected face boosts subject score)

use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};

pub use crate::subject_ranking::{box_sharpness, covers as covers_face_center};
use crate::{
    depth::DepthMap,
    person_detector::MAX_DETECTIONS,
    subject_ranking::{rank, Candidate, FaceLink, PasserbyRankingPolicy},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersonDetection {
    /// Normalized `[x1, y1, x2, y2]` bounding box in `[0, 1]`.
    pub bbox_norm: [f32; 4],
    pub confidence: f32,
    pub has_face: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScoredPerson {
    pub id: usize,
    pub bbox_norm: [f32; 4],
    pub subject_score: f32,
    pub is_passerby: bool,
    pub depth_score: f32,
    pub sharpness_score: f32,
    pub area_ratio: f32,
    pub center_score: f32,
    pub has_face: bool,
}

/// Classify detections when only a yes/no face match is available.
pub fn classify_passersby(
    rgb: &RgbImage,
    persons: &[PersonDetection],
    depth: Option<&DepthMap>,
) -> Vec<ScoredPerson> {
    classify_passersby_with_faces(rgb, persons, depth, &[])
}

/// Rank with the same normalized xyxy face boxes and confidences used to build detections.
pub fn classify_passersby_with_faces(
    rgb: &RgbImage,
    persons: &[PersonDetection],
    depth: Option<&DepthMap>,
    norm_faces: &[([f32; 4], f32)],
) -> Vec<ScoredPerson> {
    let candidates: Vec<_> = persons
        .iter()
        .map(|p| Candidate {
            bbox: p.bbox_norm,
            confidence: p.confidence,
            link: if norm_faces.is_empty() {
                FaceLink::Presence(p.has_face)
            } else {
                FaceLink::ByCenter
            },
        })
        .collect();
    let policy = PasserbyRankingPolicy(depth);
    let (mut ranked, _) = rank(rgb, &candidates, norm_faces, &policy, None);
    ranked.truncate(MAX_DETECTIONS);
    let Some(best) = ranked.first() else {
        return Vec::new();
    };
    let mut scored = Vec::with_capacity(ranked.len());
    for p in &ranked {
        scored.push(ScoredPerson {
            id: p.index,
            bbox_norm: persons[p.index].bbox_norm,
            subject_score: p.score,
            is_passerby: !policy.protect(p, best, ranked.len()),
            depth_score: p.depth,
            sharpness_score: p.sharpness,
            area_ratio: p.area_ratio,
            center_score: p.center,
            has_face: p.face > 0.0,
        });
    }
    // Keep stable visual IDs independent of prominence.
    scored.sort_by(|a, b| {
        a.bbox_norm[0]
            .total_cmp(&b.bbox_norm[0])
            .then(a.id.cmp(&b.id))
    });
    for (i, s) in scored.iter_mut().enumerate() {
        s.id = i;
    }
    scored
}

/// Smooth bokeh blur factor in `[0, 1]` derived from `sharpness_score`.
/// Sharp passersby (`sharpness_score >= 0.55`) stay `0.0`; heavily defocused bokeh approaches `1.0`.
#[inline]
pub fn bokeh_blur_factor(sharpness_score: f32) -> f32 {
    if !sharpness_score.is_finite() {
        return 0.0;
    }
    ((0.55 - sharpness_score) / 0.35).clamp(0.0, 1.0)
}

/// Combine selected passerby masks, gently extend the foot-shadow strip, and strictly subtract
/// protected main-subject masks so hero subjects are never eroded.
pub fn combine_passerby_masks(
    width: u32,
    height: u32,
    passerby_masks: &[(GrayImage, [f32; 4])],
    protected_masks: &[GrayImage],
) -> GrayImage {
    let with_sharpness: Vec<(GrayImage, [f32; 4], f32)> = passerby_masks
        .iter()
        .map(|(m, b)| (m.clone(), *b, 1.0))
        .collect();
    combine_passerby_masks_with_bokeh(width, height, &with_sharpness, protected_masks)
}

/// Bokeh-aware passerby mask composition: expands soft optical bokeh halos (`+0..+14px @ 1024px`)
/// strictly for out-of-focus passersby (`sharpness_score < 0.55`).
///
/// Only excludes the eroded deep hero interior (leaving the outer boundary transition intact so
/// downstream soft-alpha boundary refinement + LaMa Seam Shield cleanly erase touching rims and
/// composite the refined hero back without leaving unremovable fringes).
pub fn combine_passerby_masks_with_bokeh(
    width: u32,
    height: u32,
    passerby_masks: &[(GrayImage, [f32; 4], f32)],
    protected_masks: &[GrayImage],
) -> GrayImage {
    let mut combined = GrayImage::new(width, height);
    let min_edge = width.min(height) as f32;
    for (m, bbox, sharpness_score) in passerby_masks {
        let mut aligned: std::borrow::Cow<'_, GrayImage> = if m.dimensions() == (width, height) {
            std::borrow::Cow::Borrowed(m)
        } else {
            std::borrow::Cow::Owned(crate::guided_filter::resize_mask_bilinear(m, width, height))
        };
        let blur_t = bokeh_blur_factor(*sharpness_score);
        if blur_t > 0.01 {
            let extra_r = (blur_t * 18.0 * (min_edge / 1024.0)).round() as u32;
            if extra_r > 0 {
                aligned = std::borrow::Cow::Owned(crate::inpaint::dilate_disk_mask(
                    aligned.as_ref(),
                    extra_r,
                ));
            }
        }
        let shadow_extra_y = (((bbox[3] - bbox[1]) * height as f32) * 0.06)
            .round()
            .clamp(4.0, 28.0) as u32;
        let shadow_extra_x = (((bbox[2] - bbox[0]) * width as f32) * 0.03)
            .round()
            .clamp(3.0, 14.0) as u32;
        let foot_start = ((bbox[1] + (bbox[3] - bbox[1]) * 0.85) * height as f32) as u32;
        for y in 0..height {
            for x in 0..width {
                if aligned.get_pixel(x, y)[0] > 127 {
                    combined.put_pixel(x, y, image::Luma([255]));
                    // Extend downward and slightly sideways along feet/ground contact for cast shadows
                    if y >= foot_start {
                        let y_end = (y + shadow_extra_y).min(height - 1);
                        let x_lo = x.saturating_sub(shadow_extra_x);
                        let x_hi = (x + shadow_extra_x).min(width - 1);
                        for sy in (y + 1)..=y_end {
                            for sx in x_lo..=x_hi {
                                combined.put_pixel(sx, sy, image::Luma([255]));
                            }
                        }
                    }
                }
            }
        }
    }
    // Exclude only the eroded deep hero core (keeping the outer boundary transition band erasable
    // so touching passerby rims are never locked outside LaMa before Seam Shield refines hero_alpha).
    if !protected_masks.is_empty() && width > 0 && height > 0 {
        let mut inv_solid = GrayImage::from_pixel(width, height, image::Luma([255]));
        let mut any_solid = false;
        for pm in protected_masks {
            let aligned: std::borrow::Cow<'_, GrayImage> = if pm.dimensions() == (width, height) {
                std::borrow::Cow::Borrowed(pm)
            } else {
                std::borrow::Cow::Owned(crate::guided_filter::resize_mask_bilinear(
                    pm, width, height,
                ))
            };
            for y in 0..height {
                for x in 0..width {
                    if aligned.get_pixel(x, y)[0] >= 235 {
                        inv_solid.put_pixel(x, y, image::Luma([0]));
                        any_solid = true;
                    }
                }
            }
        }
        if any_solid {
            let d_in_sq = crate::geometry::edt_sq_2d(&inv_solid);
            let core_erode = (min_edge * 0.008).clamp(4.0, 12.0);
            let core_erode_sq = core_erode * core_erode;
            let wu = width as usize;
            for y in 0..height {
                let row = y as usize * wu;
                for x in 0..width {
                    if d_in_sq[row + x as usize] > core_erode_sq {
                        combined.put_pixel(x, y, image::Luma([0]));
                    }
                }
            }
        }
    }
    combined
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hero_and_distant_passerby_are_separated_cleanly() {
        let img = RgbImage::from_fn(200, 200, |x, y| {
            // Crisp checkerboard on hero (center), smooth blur on edges (passersby)
            if (60..140).contains(&x) && (30..190).contains(&y) {
                let v = if ((x / 2) + (y / 2)) % 2 == 0 {
                    220
                } else {
                    40
                };
                image::Rgb([v, v, v])
            } else {
                image::Rgb([120, 120, 120])
            }
        });
        let mut dvals = vec![0.2f32; 100 * 100];
        for y in 15..95 {
            for x in 30..70 {
                dvals[y * 100 + x] = 0.92;
            }
        }
        let depth = DepthMap {
            width: 100,
            height: 100,
            values: dvals,
        };
        let dets = vec![
            PersonDetection {
                bbox_norm: [0.30, 0.15, 0.70, 0.95],
                confidence: 0.95,
                has_face: true,
            },
            PersonDetection {
                bbox_norm: [0.02, 0.35, 0.14, 0.75],
                confidence: 0.78,
                has_face: false,
            },
            PersonDetection {
                bbox_norm: [0.82, 0.40, 0.94, 0.78],
                confidence: 0.75,
                has_face: false,
            },
        ];
        let out = classify_passersby(&img, &dets, Some(&depth));
        assert_eq!(out.len(), 3);
        let passersby: Vec<_> = out.iter().filter(|p| p.is_passerby).collect();
        let heroes: Vec<_> = out.iter().filter(|p| !p.is_passerby).collect();
        assert_eq!(heroes.len(), 1);
        assert_eq!(passersby.len(), 2);
        assert!(heroes[0].bbox_norm[0] > 0.25 && heroes[0].bbox_norm[2] < 0.75);
    }
}
