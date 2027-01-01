//! Portrait or depth-guided subject selection and the corresponding background.
use super::{
    f32_to_u8_alpha, sample_depth, smoothstep, summarize_alpha, LocalAiMaskResult, RasterMaskOrigin,
};
use crate::Session;
use anyhow::Result;
use image::RgbImage;
use pm_ai::{
    depth::DepthMap,
    matting_refine::{refine_mask_auto_with_config, MattingRefineConfig},
    sam2::{Sam2Point, Sam2Segmenter},
};

/// Derive positive/negative SAM 2 prompts and a foreground bounding box for a non-portrait photo
/// from `Depth Anything V2` relative proximity + border-color contrast + center saliency prior.
fn derive_non_portrait_subject_prompts(
    guide: &RgbImage,
    depth: &DepthMap,
) -> (Vec<Sam2Point>, Option<[f32; 4]>) {
    let gw = 96usize;
    let gh = ((96.0 * guide.height() as f32 / guide.width().max(1) as f32).round() as usize).clamp(32, 128);
    let small = image::imageops::resize(guide, gw as u32, gh as u32, image::imageops::FilterType::Triangle);

    // 1. Estimate border RGB mean (top/left/right edges) for color contrast saliency.
    let mut br = 0.0_f32;
    let mut bg = 0.0_f32;
    let mut bb = 0.0_f32;
    let mut bcnt = 0.0_f32;
    for y in 0..gh {
        for x in 0..gw {
            if x < 4 || x >= gw - 4 || y < 4 {
                let p = small.get_pixel(x as u32, y as u32).0;
                br += f32::from(p[0]) / 255.0;
                bg += f32::from(p[1]) / 255.0;
                bb += f32::from(p[2]) / 255.0;
                bcnt += 1.0;
            }
        }
    }
    let border_rgb = [br / bcnt.max(1.0), bg / bcnt.max(1.0), bb / bcnt.max(1.0)];

    // 2. Compute per-cell depth, color contrast, and center saliency.
    let mut depth_vals = vec![0.0_f32; gw * gh];
    let mut scores = vec![0.0_f32; gw * gh];
    let mut d_min = 1.0_f32;
    let mut d_max = 0.0_f32;
    for y in 0..gh {
        let v = (y as f32 + 0.5) / gh as f32;
        for x in 0..gw {
            let u = (x as f32 + 0.5) / gw as f32;
            let d = sample_depth(depth, u, v);
            depth_vals[y * gw + x] = d;
            d_min = d_min.min(d);
            d_max = d_max.max(d);
        }
    }
    let depth_span = d_max - d_min;
    let (w_depth, w_color, w_center) = if depth_span > 0.12 {
        (0.42_f32, 0.34_f32, 0.24_f32)
    } else {
        // Flat studio/tabletop scene where depth contrast is subtle: lean on color contrast + center.
        (0.20_f32, 0.52_f32, 0.28_f32)
    };

    let mut peak_score = -1.0_f32;
    let mut peak_uv = [0.5_f32, 0.48_f32];
    for y in 0..gh {
        let v = (y as f32 + 0.5) / gh as f32;
        // Gently dampen foreground ground/table edges near the bottom border so landscape
        // dirt/floors do not hijack the primary subject peak from central objects.
        let ground_damp = smoothstep(0.98, 0.66, v);
        for x in 0..gw {
            let u = (x as f32 + 0.5) / gw as f32;
            let d = depth_vals[y * gw + x] * (0.35 + 0.65 * ground_damp);
            let p = small.get_pixel(x as u32, y as u32).0;
            let dr = f32::from(p[0]) / 255.0 - border_rgb[0];
            let dg = f32::from(p[1]) / 255.0 - border_rgb[1];
            let db = f32::from(p[2]) / 255.0 - border_rgb[2];
            let cdist = ((dr * dr + dg * dg + db * db) / 3.0).sqrt().clamp(0.0, 1.0);
            let center = (-(((u - 0.5) * (u - 0.5)) / 0.14 + ((v - 0.45) * (v - 0.45)) / 0.14)).exp();
            let s = w_depth * d + w_color * cdist + w_center * center;
            scores[y * gw + x] = s;
            if (0.14..=0.86).contains(&u) && (0.14..=0.74).contains(&v) && s > peak_score {
                peak_score = s;
                peak_uv = [u, v];
            }
        }
    }

    // 3. Threshold high-confidence foreground blob for bounding box & secondary positive prompt.
    let mut sorted_s = scores.clone();
    sorted_s.sort_by(|a, b| a.total_cmp(b));
    let p80 = sorted_s[(sorted_s.len() * 80) / 100];
    let p20 = sorted_s[(sorted_s.len() * 20) / 100];
    let fg_thresh = (peak_score * 0.72).max(p80);

    let (mut min_u, mut min_v, mut max_u, mut max_v) = (1.0_f32, 1.0_f32, 0.0_f32, 0.0_f32);
    let (mut sum_u, mut sum_v, mut sum_w) = (0.0_f32, 0.0_f32, 0.0_f32);
    for y in 0..gh {
        let v = (y as f32 + 0.5) / gh as f32;
        for x in 0..gw {
            let u = (x as f32 + 0.5) / gw as f32;
            let s = scores[y * gw + x];
            if s >= fg_thresh {
                min_u = min_u.min(u);
                min_v = min_v.min(v);
                max_u = max_u.max(u);
                max_v = max_v.max(v);
                let w = s - fg_thresh + 0.01;
                sum_u += u * w;
                sum_v += v * w;
                sum_w += w;
            }
        }
    }

    let mut points = vec![Sam2Point {
        x: peak_uv[0],
        y: peak_uv[1],
        positive: true,
    }];
    let fg_box = if sum_w > 0.0 && max_u > min_u + 0.04 && max_v > min_v + 0.04 {
        let cu = (sum_u / sum_w).clamp(0.05, 0.95);
        let cv = (sum_v / sum_w).clamp(0.05, 0.95);
        if (cu - peak_uv[0]).hypot(cv - peak_uv[1]) > 0.07 {
            points.push(Sam2Point {
                x: cu,
                y: cv,
                positive: true,
            });
        }
        // Pad bounding box slightly so SAM 2 doesn't clip edges of the subject.
        let pad_x = ((max_u - min_u) * 0.14).clamp(0.03, 0.10);
        let pad_y = ((max_v - min_v) * 0.14).clamp(0.03, 0.10);
        Some([
            (min_u - pad_x).clamp(0.02, 0.94),
            (min_v - pad_y).clamp(0.02, 0.94),
            (max_u + pad_x).clamp(0.06, 0.98),
            (max_v + pad_y).clamp(0.06, 0.98),
        ])
    } else {
        None
    };

    // 4. Add background negative anchors from far-plane border corners outside the foreground box.
    for &[cu, cv] in &[
        [0.04_f32, 0.04_f32],
        [0.96, 0.04],
        [0.04, 0.96],
        [0.96, 0.96],
        [0.50, 0.03],
    ] {
        let cx = ((cu * gw as f32) as usize).min(gw - 1);
        let cy = ((cv * gh as f32) as usize).min(gh - 1);
        let in_box = fg_box.is_some_and(|b| cu >= b[0] && cu <= b[2] && cv >= b[1] && cv <= b[3]);
        if !in_box && scores[cy * gw + cx] <= p20 + 0.10 {
            points.push(Sam2Point {
                x: cu,
                y: cv,
                positive: false,
            });
        }
    }

    (points, fg_box)
}

impl Session {
    /// Universal Auto-Subject mask (`Subject`):
    /// - Portrait photos (persons detected): RGB Guided-Filter-refined whole-person mask.
    /// - Non-portrait photos (pets, products, food, still-life, architecture):
    ///   `Depth Anything V2` foreground peak + center/color saliency prompts -> `SAM 2` -> RGB Guided Filter!
    pub fn compute_subject_mask(&mut self) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        // Return cached subject for the current photo immediately if already computed.
        {
            let guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((plane_id, used_person, used_depth_sam2)) = guard.cached_subject {
                if let Some(plane) = guard.get_plane(plane_id) {
                    let (coverage, bbox_norm) =
                        summarize_alpha(plane.width, plane.height, &plane.alpha);
                    return Ok(LocalAiMaskResult {
                        plane_id,
                        origin: RasterMaskOrigin::Subject,
                        width: plane.width,
                        height: plane.height,
                        alpha: plane.alpha.to_vec(),
                        coverage,
                        bbox_norm,
                        used_person_semantics: used_person,
                        used_depth_sam2,
                    });
                }
            }
        }

        // Ensure portrait/scene Base analysis succeeds before deciding portrait vs Depth+SAM2.
        // Errors propagate cleanly so failed portrait analysis NEVER silently falls back to Depth+SAM2.
        self.ensure_base_analysis_for_local_masks()?;

        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();

        // Branch 1: Portrait / person photo -> Guided-Filter refined whole-person mask.
        if let Some(person_f32) = self.refined_person_alpha(&guide)? {
            let alpha = f32_to_u8_alpha(&person_f32);
            let (coverage, bbox_norm) = summarize_alpha(gw, gh, &alpha);
            let plane_id = self.register_custom_raster_mask(
                gw,
                gh,
                alpha.clone(),
                Some(RasterMaskOrigin::Subject),
            )?;
            {
                let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
                guard.cached_subject = Some((plane_id, true, false));
            }
            return Ok(LocalAiMaskResult {
                plane_id,
                origin: RasterMaskOrigin::Subject,
                width: gw,
                height: gh,
                alpha,
                coverage,
                bbox_norm,
                used_person_semantics: true,
                used_depth_sam2: false,
            });
        }

        // Branch 2: Non-portrait universal subject -> Depth Anything V2 + saliency -> SAM 2 + Guided Filter!
        let depth = self.ensure_local_depth_map(&guide)?;
        let (prompts, fg_box) = derive_non_portrait_subject_prompts(&guide, &depth);
        let emb = self.ensure_local_sam2_embeddings(&guide)?;
        let models_dir = self.config.models()?.to_path_buf();

        let sam = self.tools.local_ai_models.sam2(&models_dir)?;
        let mut decode = |bounds| {
            sam.segment_with_guide_eps(
                &emb,
                &guide,
                &prompts,
                bounds,
                Sam2Segmenter::DEFAULT_LOGIT_THRESH,
                1.5e-3,
            )
        };
        let mut sam_res = decode(fg_box)?;
        let valid_area = 0.015..=0.94;
        let invalid_area = !valid_area.contains(&sam_res.coverage);
        // A saliency box can span several depth planes and include distant scenery
        // even at normal coverage. Retry only the decoder, keeping all point prompts.
        if fg_box.is_some() && (invalid_area || sam_res.iou < 0.5) {
            if let Ok(retry) = decode(None) {
                // Keep the original area fallback. For a plausible-sized mask require
                // a confident, tighter alternative that respects every inclusion/exclusion.
                let tighter = retry.iou >= 0.8
                    && retry.coverage < sam_res.coverage
                    && prompts.iter().all(|p| {
                        let x = ((p.x * gw as f32) as u32).min(gw - 1);
                        let y = ((p.y * gh as f32) as u32).min(gh - 1);
                        (retry.mask[(x, y)][0] > 127) == p.positive
                    });
                if valid_area.contains(&retry.coverage) && (invalid_area || tighter) {
                    sam_res = retry;
                }
            }
        }
        // Fine neural boundary matting (with RGB Guided Filter fallback) to tighten fur/micro-edges.
        let coarse: Vec<f32> = sam_res.mask.as_raw().iter().map(|&v| f32::from(v) / 255.0).collect();
        let cfg = MattingRefineConfig {
            fallback_radius: 4,
            fallback_eps: 8.0e-4,
            ..MattingRefineConfig::default()
        };
        let refiner = self.tools.local_ai_models.matting_refine(&models_dir);
        let (refined, _stats) = refine_mask_auto_with_config(refiner, &guide, &coarse, &cfg);
        let alpha = f32_to_u8_alpha(&refined);
        let (coverage, bbox_norm) = summarize_alpha(gw, gh, &alpha);
        let plane_id = self.register_custom_raster_mask(
            gw,
            gh,
            alpha.clone(),
            Some(RasterMaskOrigin::Subject),
        )?;
        {
            let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            guard.cached_subject = Some((plane_id, false, true));
        }
        Ok(LocalAiMaskResult {
            plane_id,
            origin: RasterMaskOrigin::Subject,
            width: gw,
            height: gh,
            alpha,
            coverage,
            bbox_norm,
            used_person_semantics: false,
            used_depth_sam2: true,
        })
    }

    /// Smart Background mask (`Background = 1 - Subject`), working on BOTH portraits AND
    /// non-portrait photos (pets, products, food, still-life, architecture).
    pub fn compute_background_mask(&mut self) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        {
            let guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(plane_id) = guard.cached_background {
                if let Some(plane) = guard.get_plane(plane_id) {
                    let (used_person, used_depth_sam2) =
                        guard.cached_subject.map_or((false, false), |(_, p, d)| (p, d));
                    let (coverage, bbox_norm) =
                        summarize_alpha(plane.width, plane.height, &plane.alpha);
                    return Ok(LocalAiMaskResult {
                        plane_id,
                        origin: RasterMaskOrigin::Background,
                        width: plane.width,
                        height: plane.height,
                        alpha: plane.alpha.to_vec(),
                        coverage,
                        bbox_norm,
                        used_person_semantics: used_person,
                        used_depth_sam2,
                    });
                }
            }
        }

        let subject = self.compute_subject_mask()?;
        let bg_alpha: Vec<u8> = subject.alpha.iter().map(|&v| 255u8.saturating_sub(v)).collect();
        let (coverage, bbox_norm) = summarize_alpha(subject.width, subject.height, &bg_alpha);
        let plane_id = self.register_custom_raster_mask(
            subject.width,
            subject.height,
            bg_alpha.clone(),
            Some(RasterMaskOrigin::Background),
        )?;
        {
            let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            guard.cached_background = Some(plane_id);
        }
        Ok(LocalAiMaskResult {
            plane_id,
            origin: RasterMaskOrigin::Background,
            width: subject.width,
            height: subject.height,
            alpha: bg_alpha,
            coverage,
            bbox_norm,
            used_person_semantics: subject.used_person_semantics,
            used_depth_sam2: subject.used_depth_sam2,
        })
    }
}
