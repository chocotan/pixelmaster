//! Depth-guided sky selection with connected coverage and foreground exclusion.
use super::{
    f32_to_u8_alpha, sample_depth, smoothstep, summarize_alpha, LocalAiMaskResult, RasterMaskOrigin,
};
use crate::Session;
use anyhow::Result;
use image::RgbImage;
use pm_ai::{depth::DepthMap, guided_filter::fast_guided_filter_mask};
use std::collections::VecDeque;

/// Multi-cue AI Sky segmentation:
/// 1. `Depth Anything V2` far-plane prior (`depth` near 0 = infinity).
/// 2. Upper-frame luminance/chromaticity seed modeling (blue sky, overcast bright sky, sunset).
/// 3. Top-border connected-component flood + high-confidence far sky openings between foliage.
/// 4. Person/foreground subtraction (when `person_alpha` is present).
/// 5. 2-stage RGB Guided Filter (`radius=12, eps=4e-3` -> `radius=4, eps=6e-4`) so sky hugs
///    trees, buildings, and hair without haloing.
fn compute_refined_sky_alpha(
    guide: &RgbImage,
    depth: &DepthMap,
    person_alpha: Option<&[f32]>,
) -> Vec<u8> {
    let (w, h) = (guide.width() as usize, guide.height() as usize);
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    // 1. Sample depth & compute far-plane threshold from upper frame.
    let mut depth_grid = vec![0.0_f32; n];
    let top_h = (h / 4).max(1);
    let mut top_depths = Vec::with_capacity((w / 2).max(1) * (top_h / 2).max(1));
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let row = y * w;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let d = sample_depth(depth, u, v);
            depth_grid[row + x] = d;
            if y < top_h && x % 2 == 0 && y % 2 == 0 {
                let not_person = person_alpha.is_none_or(|p| p[row + x] < 0.3);
                if not_person {
                    top_depths.push(d);
                }
            }
        }
    }
    top_depths.sort_by(|a, b| a.total_cmp(b));
    let top_far_cut = if top_depths.is_empty() {
        0.25
    } else {
        top_depths[(top_depths.len() * 45) / 100].clamp(0.12, 0.42)
    };

    // 2. Estimate upper-frame sky color statistics from far non-person pixels in top 25%.
    let raw = guide.as_raw();
    let (mut sr, mut sg, mut sb, mut scnt) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for y in 0..top_h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let not_person = person_alpha.is_none_or(|p| p[idx] < 0.25);
            if !not_person || depth_grid[idx] > top_far_cut {
                continue;
            }
            let r = f32::from(raw[idx * 3]) / 255.0;
            let g = f32::from(raw[idx * 3 + 1]) / 255.0;
            let b = f32::from(raw[idx * 3 + 2]) / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = if max_c > 1e-4 { (max_c - min_c) / max_c } else { 0.0 };
            // Sky seed heuristic: bright overcast, cool/blue sky, or bright sunset upper sky.
            let blue_sky = b >= r - 0.03 && b >= g * 0.85 && luma > 0.22;
            let overcast_sky = luma > 0.58 && sat < 0.28;
            let sunset_sky = luma > 0.45 && r > b && g > b * 0.85 && y < top_h / 2;
            if blue_sky || overcast_sky || sunset_sky {
                sr += f64::from(r);
                sg += f64::from(g);
                sb += f64::from(b);
                scnt += 1.0;
            }
        }
    }
    let has_seed = scnt >= (w * top_h) as f64 * 0.015;
    let seed = if has_seed {
        [(sr / scnt) as f32, (sg / scnt) as f32, (sb / scnt) as f32]
    } else {
        [0.65, 0.75, 0.88]
    };

    // 3. Per-pixel raw sky probability combining depth far-plane + color/chromaticity cue + vertical prior.
    let seed_rb = seed[0] - seed[2];
    let cool_or_neutral_sky = seed_rb <= 0.04;
    let mut sky_prob = vec![0.0_f32; n];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let vert_prior = smoothstep(0.88, 0.22, v);
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let d = depth_grid[idx];
            // Far-plane probability: 1.0 when very far (d <= top_far_cut * 0.7), 0.0 when close.
            let far_p = smoothstep((top_far_cut + 0.16).min(0.58), (top_far_cut * 0.50).max(0.05), d);
            if far_p <= 1e-4 {
                continue;
            }
            let r = f32::from(raw[idx * 3]) / 255.0;
            let g = f32::from(raw[idx * 3 + 1]) / 255.0;
            let b = f32::from(raw[idx * 3 + 2]) / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = if max_c > 1e-4 { (max_c - min_c) / max_c } else { 0.0 };

            // Color match to upper sky seed + general sky chromaticity/luminance prior.
            let dr = r - seed[0];
            let dg = g - seed[1];
            let db = b - seed[2];
            let dist = (dr * dr + dg * dg + db * db).sqrt();
            let seed_match = if has_seed {
                smoothstep(0.28, 0.07, dist)
            } else {
                0.0
            };
            let blue_cue = smoothstep(-0.03, 0.08, b - r) * smoothstep(0.20, 0.45, luma);
            let bright_cue = smoothstep(0.62, 0.88, luma) * smoothstep(0.24, 0.08, sat);
            let color_cue = seed_match.max(blue_cue * 0.92).max(bright_cue * 0.88);

            // Reject warm sandstone/rock/brick/foliage when upper sky is cool/neutral.
            let chroma_gate = if cool_or_neutral_sky {
                smoothstep(0.10, 0.01, r - b) * smoothstep(0.14, 0.03, g - b)
            } else {
                1.0
            };

            // Suppress clearly dark foliage/buildings even if depth is far.
            let luma_gate = smoothstep(0.16, 0.36, luma);
            let person_keep = person_alpha.map_or(1.0, |p| (1.0 - p[idx]).clamp(0.0, 1.0));
            sky_prob[idx] = (far_p * color_cue * chroma_gate * luma_gate * (0.35 + 0.65 * vert_prior) * person_keep)
                .clamp(0.0, 1.0);
        }
    }

    // 4. Connected-component flood from top 15% of frame to drop disconnected ground/table blobs,
    //    while still preserving far sky openings peaking through upper tree canopies.
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let seed_rows = ((h as f32 * 0.15).ceil() as usize).clamp(1, h);
    for y in 0..seed_rows {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if sky_prob[idx] >= 0.38 && !visited[idx] {
                visited[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((cx, cy)) = queue.pop_front() {
        let neighbors = [
            (cx.wrapping_sub(1), cy),
            (cx + 1, cy),
            (cx, cy.wrapping_sub(1)),
            (cx, cy + 1),
        ];
        for (nx, ny) in neighbors {
            if nx < w && ny < h {
                let nidx = ny * w + nx;
                if !visited[nidx] && sky_prob[nidx] >= 0.28 {
                    visited[nidx] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }

    let mut coarse = vec![0.0_f32; n];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if visited[idx] {
                coarse[idx] = smoothstep(0.28, 0.62, sky_prob[idx]);
            } else if v < 0.55 && sky_prob[idx] >= 0.70 {
                // Allow high-confidence far sky patches seen through tree branch gaps.
                coarse[idx] = smoothstep(0.62, 0.84, sky_prob[idx]);
            }
        }
    }

    // 5. 2-stage RGB Guided Filter: coarse structure snapping -> fine foliage/hair matting.
    let stage1 = fast_guided_filter_mask(guide, &coarse, 12, 2.0e-3);
    let mut stage2 = fast_guided_filter_mask(guide, &stage1, 4, 4.0e-4);

    // Re-apply person foreground exclusion cleanly after guided filtering.
    if let Some(person) = person_alpha {
        for (s, &p) in stage2.iter_mut().zip(person.iter()) {
            *s = (*s * (1.0 - p).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        }
    }
    f32_to_u8_alpha(&stage2)
}

impl Session {
    /// Refined AI Sky mask (`Sky`):
    /// Upper-frame sky luminance/chromaticity + `Depth Anything V2` far-plane prior +
    /// top-connected component flood + person subtraction + 2-stage RGB Guided Filter so sky masks
    /// hug trees, buildings, and hair cleanly.
    pub fn compute_sky_mask(&mut self) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        {
            let guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(plane_id) = guard.cached_sky {
                if let Some(plane) = guard.get_plane(plane_id) {
                    let (coverage, bbox_norm) =
                        summarize_alpha(plane.width, plane.height, &plane.alpha);
                    return Ok(LocalAiMaskResult {
                        plane_id,
                        origin: RasterMaskOrigin::Sky,
                        width: plane.width,
                        height: plane.height,
                        alpha: plane.alpha.to_vec(),
                        coverage,
                        bbox_norm,
                        used_person_semantics: self.doc.analysis.is_some(),
                        used_depth_sam2: false,
                    });
                }
            }
        }

        self.ensure_base_analysis_for_local_masks()?;

        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();
        let depth = self.ensure_local_depth_map(&guide)?;
        let person_alpha = self.refined_person_alpha(&guide)?;
        let used_person = person_alpha.is_some();
        let sky_alpha = compute_refined_sky_alpha(&guide, &depth, person_alpha.as_deref());
        let (coverage, bbox_norm) = summarize_alpha(gw, gh, &sky_alpha);
        let plane_id = self.register_custom_raster_mask(
            gw,
            gh,
            sky_alpha.clone(),
            Some(RasterMaskOrigin::Sky),
        )?;
        {
            let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            guard.cached_sky = Some(plane_id);
        }
        Ok(LocalAiMaskResult {
            plane_id,
            origin: RasterMaskOrigin::Sky,
            width: gw,
            height: gh,
            alpha: sky_alpha,
            coverage,
            bbox_norm,
            used_person_semantics: used_person,
            used_depth_sam2: false,
        })
    }
}
