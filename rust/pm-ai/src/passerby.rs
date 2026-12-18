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

use crate::depth::DepthMap;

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

/// Compute local focus sharpness (normalized Laplacian energy) inside a normalized bbox.
fn box_sharpness(rgb: &RgbImage, bbox_norm: [f32; 4]) -> f32 {
    let w = rgb.width();
    let h = rgb.height();
    if w < 4 || h < 4 {
        return 0.0;
    }
    let x0 = ((bbox_norm[0].clamp(0.0, 1.0) * w as f32) as u32).clamp(1, w - 2);
    let y0 = ((bbox_norm[1].clamp(0.0, 1.0) * h as f32) as u32).clamp(1, h - 2);
    let x1 = ((bbox_norm[2].clamp(0.0, 1.0) * w as f32) as u32).clamp(x0 + 1, w - 1);
    let y1 = ((bbox_norm[3].clamp(0.0, 1.0) * h as f32) as u32).clamp(y0 + 1, h - 1);

    let step_x = ((x1 - x0) / 36).max(1);
    let step_y = ((y1 - y0) / 36).max(1);
    let luma = |x: u32, y: u32| -> f32 {
        let p = rgb.get_pixel(x, y).0;
        0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
    };
    let mut sum_sq = 0.0f64;
    let mut cnt = 0u64;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let c = luma(x, y);
            let lap = luma(x - 1, y) + luma(x + 1, y) + luma(x, y - 1) + luma(x, y + 1) - 4.0 * c;
            sum_sq += (lap * lap) as f64;
            cnt += 1;
            x += step_x;
        }
        y += step_y;
    }
    if cnt == 0 {
        0.0
    } else {
        (sum_sq / cnt as f64).sqrt() as f32
    }
}

/// Score all detected people and classify main subjects (`is_passerby = false`) vs. passersby (`true`).
pub fn classify_passersby(
    rgb: &RgbImage,
    persons: &[PersonDetection],
    depth: Option<&DepthMap>,
) -> Vec<ScoredPerson> {
    if persons.is_empty() {
        return Vec::new();
    }

    let areas: Vec<f32> = persons
        .iter()
        .map(|p| {
            ((p.bbox_norm[2] - p.bbox_norm[0]).max(0.0)
                * (p.bbox_norm[3] - p.bbox_norm[1]).max(0.0))
            .max(1e-6)
        })
        .collect();
    let max_area = areas.iter().copied().fold(1e-6f32, f32::max);

    let raw_sharp: Vec<f32> = persons
        .iter()
        .map(|p| box_sharpness(rgb, p.bbox_norm))
        .collect();
    let max_sharp = raw_sharp.iter().copied().fold(1e-3f32, f32::max);

    let raw_depth: Vec<f32> = persons
        .iter()
        .map(|p| depth.map_or(0.5, |d| d.median_in_box(p.bbox_norm)))
        .collect();
    let max_depth = raw_depth.iter().copied().fold(1e-3f32, f32::max);

    let mut scored: Vec<ScoredPerson> = persons
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let area_ratio = areas[idx];
            let area_s = (area_ratio / max_area).sqrt().clamp(0.0, 1.0);
            let depth_s = if depth.is_some() {
                (raw_depth[idx] / max_depth).clamp(0.0, 1.0)
            } else {
                area_s
            };
            let sharp_s = (raw_sharp[idx] / max_sharp).clamp(0.0, 1.0);
            let cx = 0.5 * (p.bbox_norm[0] + p.bbox_norm[2]);
            let cy = 0.5 * (p.bbox_norm[1] + p.bbox_norm[3]);
            let edge_dist = ((cx - 0.5).abs() * 1.35 + (cy - 0.52).abs() * 0.55).clamp(0.0, 1.0);
            let center_s = (1.0 - edge_dist).clamp(0.0, 1.0);
            let face_s = if p.has_face { 1.0 } else { 0.0 };

            let subject_score = if depth.is_some() {
                0.34 * area_s + 0.28 * depth_s + 0.18 * sharp_s + 0.12 * center_s + 0.08 * face_s
            } else {
                0.44 * area_s + 0.24 * sharp_s + 0.20 * center_s + 0.12 * face_s
            };

            ScoredPerson {
                id: idx,
                bbox_norm: p.bbox_norm,
                subject_score,
                is_passerby: false,
                depth_score: depth_s,
                sharpness_score: sharp_s,
                area_ratio,
                center_score: center_s,
                has_face: p.has_face,
            }
        })
        .collect();

    if scored.len() >= 2 {
        let top_score = scored
            .iter()
            .map(|s| s.subject_score)
            .fold(0.0f32, f32::max);
        let top_area = scored
            .iter()
            .filter(|s| (s.subject_score - top_score).abs() < 1e-4)
            .map(|s| s.area_ratio)
            .fold(0.0f32, f32::max);
        let top_depth = scored
            .iter()
            .filter(|s| (s.subject_score - top_score).abs() < 1e-4)
            .map(|s| s.depth_score)
            .fold(0.0f32, f32::max);
        let top_sharp = scored
            .iter()
            .filter(|s| (s.subject_score - top_score).abs() < 1e-4)
            .map(|s| s.sharpness_score)
            .fold(0.0f32, f32::max);
        let multi_group = scored.len() >= 3 && depth.is_some();

        for s in &mut scored {
            // Keep main hero subject + co-subjects (e.g., couples/friends at similar depth & size).
            // For group portraits (>= 3 people with depth), also protect peers standing on the
            // same foreground depth plane and focus plane so side/back-row companions aren't flagged.
            let is_primary =
                s.subject_score >= top_score * 0.72 && s.area_ratio >= top_area * 0.35;
            let is_same_plane_companion = multi_group
                && s.depth_score >= top_depth * 0.84
                && s.sharpness_score >= top_sharp * 0.72
                && s.area_ratio >= top_area * 0.22;
            s.is_passerby = !(is_primary || is_same_plane_companion);
        }
    }

    // Sort: passersby first (descending area) or keep deterministic visual left-to-right order
    scored.sort_by(|a, b| a.bbox_norm[0].total_cmp(&b.bbox_norm[0]));
    for (i, s) in scored.iter_mut().enumerate() {
        s.id = i;
    }
    scored
}

/// Combine selected passerby masks, gently extend the foot-shadow strip, and strictly subtract
/// protected main-subject masks so hero subjects are never eroded.
pub fn combine_passerby_masks(
    width: u32,
    height: u32,
    passerby_masks: &[(GrayImage, [f32; 4])],
    protected_masks: &[GrayImage],
) -> GrayImage {
    let mut combined = GrayImage::new(width, height);
    for (m, bbox) in passerby_masks {
        let aligned: std::borrow::Cow<'_, GrayImage> = if m.dimensions() == (width, height) {
            std::borrow::Cow::Borrowed(m)
        } else {
            std::borrow::Cow::Owned(image::imageops::resize(
                m,
                width,
                height,
                image::imageops::FilterType::Nearest,
            ))
        };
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
    // Strictly subtract protected main-subject masks (with a 2px safety margin)
    for pm in protected_masks {
        let aligned: std::borrow::Cow<'_, GrayImage> = if pm.dimensions() == (width, height) {
            std::borrow::Cow::Borrowed(pm)
        } else {
            std::borrow::Cow::Owned(image::imageops::resize(
                pm,
                width,
                height,
                image::imageops::FilterType::Nearest,
            ))
        };
        for y in 0..height {
            for x in 0..width {
                if aligned.get_pixel(x, y)[0] > 127 {
                    let y0 = y.saturating_sub(2);
                    let y1 = (y + 2).min(height - 1);
                    let x0 = x.saturating_sub(2);
                    let x1 = (x + 2).min(width - 1);
                    for py in y0..=y1 {
                        for px in x0..=x1 {
                            combined.put_pixel(px, py, image::Luma([0]));
                        }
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
                let v = if ((x / 2) + (y / 2)) % 2 == 0 { 220 } else { 40 };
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
        let depth = DepthMap { width: 100, height: 100, values: dvals };
        let dets = vec![
            PersonDetection { bbox_norm: [0.30, 0.15, 0.70, 0.95], confidence: 0.95, has_face: true },
            PersonDetection { bbox_norm: [0.02, 0.35, 0.14, 0.75], confidence: 0.78, has_face: false },
            PersonDetection { bbox_norm: [0.82, 0.40, 0.94, 0.78], confidence: 0.75, has_face: false },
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
