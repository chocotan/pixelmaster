//! Bounded line-orientation analysis for Crop Auto. This produces geometry
//! metadata only; the proxy pixels and corrected image are rendered by Halide.
//! Uses LightCraft upright.rs's Sobel/relative-threshold and horizontal/vertical
//! consensus approach (b70ae174, MIT); segment/RANSAC Upright is a separate tool.
//! Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
use anyhow::{bail, ensure, Context, Result};
pub fn straighten_angle(rgba: &[u8], width: u32, height: u32) -> Result<f64> {
    ensure!(
        width >= 16 && height >= 16 && u64::from(width) * u64::from(height) <= 1_048_576,
        "auto geometry proxy outside limits"
    );
    let (w, h) = (width as usize, height as usize);
    ensure!(rgba.len() == w * h * 4, "invalid auto geometry frame");
    let mut lum = Vec::with_capacity(w * h);
    for pixel in rgba.chunks_exact(4) {
        lum.push(
            (f32::from(pixel[0]) * 0.2126
                + f32::from(pixel[1]) * 0.7152
                + f32::from(pixel[2]) * 0.0722)
                / 255.0,
        );
    }
    // Smooth the analysis plane at the upstream 0.8 px support so raster
    // stair-steps do not vote for a false zero-degree horizon.
    let mut weights = [0.0f32; 5];
    for (i, weight) in weights.iter_mut().enumerate() {
        let x = i as f32 - 2.0;
        *weight = (-x * x / (2.0 * 0.8 * 0.8)).exp();
    }
    let sum = weights.iter().sum::<f32>();
    for weight in &mut weights {
        *weight /= sum;
    }
    let mut horizontal = vec![0.0f32; w * h];
    let mut smoothed = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            for (i, weight) in weights.iter().enumerate() {
                horizontal[y * w + x] +=
                    lum[y * w + (x as i64 + i as i64 - 2).clamp(0, w as i64 - 1) as usize] * weight;
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            for (i, weight) in weights.iter().enumerate() {
                smoothed[y * w + x] += horizontal
                    [(y as i64 + i as i64 - 2).clamp(0, h as i64 - 1) as usize * w + x]
                    * weight;
            }
        }
    }
    lum = smoothed;
    let mut edges = Vec::new();
    let mut magnitudes = vec![0.0f32; w * h];
    let mut angles = vec![0.0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at = |x, y| lum[y * w + x];
            let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x - 1, y)
                - at(x - 1, y + 1);
            let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x, y - 1)
                - at(x + 1, y - 1);
            let magnitude = gx.hypot(gy) / 8.0;
            if magnitude > 1e-4 {
                let angle = (gy.atan2(gx).to_degrees() + 90.0).rem_euclid(180.0);
                magnitudes[y * w + x] = magnitude;
                angles[y * w + x] = angle;
                edges.push((y * w + x, magnitude));
            }
        }
    }
    ensure!(edges.len() >= 32, "没有可靠的地平线或垂直线");
    let mut sorted = edges.iter().map(|e| e.1).collect::<Vec<_>>();
    sorted.sort_by(f32::total_cmp);
    let threshold = (*sorted
        .get(sorted.len() * 9 / 10)
        .context("missing edge percentile")?
        * 0.35)
        .max(0.008);
    let mut hist = [[0.0f64; 161]; 2];
    let mut seen = vec![false; w * h];
    edges.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (seed, magnitude) in edges {
        if magnitude < threshold || seen[seed] {
            continue;
        }
        let angle = angles[seed];
        let mut queue = vec![seed];
        seen[seed] = true;
        let (mut mass, mut sx, mut sy, mut sxx, mut syy, mut sxy, mut n) =
            (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
        while let Some(index) = queue.pop() {
            let (x, y) = (index % w, index / w);
            let weight = f64::from(magnitudes[index]);
            let (fx, fy) = (x as f64, y as f64);
            mass += weight;
            sx += weight * fx;
            sy += weight * fy;
            sxx += weight * fx * fx;
            syy += weight * fy * fy;
            sxy += weight * fx * fy;
            n += 1;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                    if xx <= 0 || yy <= 0 || xx >= w as i64 - 1 || yy >= h as i64 - 1 {
                        continue;
                    }
                    let next = yy as usize * w + xx as usize;
                    let difference = (angles[next] - angle).abs();
                    let difference = difference.min(180.0 - difference);
                    if !seen[next] && magnitudes[next] >= threshold && difference <= 22.5 {
                        seen[next] = true;
                        queue.push(next);
                    }
                }
            }
        }
        if n < 16 || mass <= 0.0 {
            continue;
        }
        let (vx, vy, cov) = (
            sxx / mass - (sx / mass).powi(2),
            syy / mass - (sy / mass).powi(2),
            sxy / mass - sx * sy / (mass * mass),
        );
        let difference = ((vx - vy).powi(2) + 4.0 * cov * cov).sqrt();
        let major = (vx + vy + difference) * 0.5;
        let minor = (vx + vy - difference) * 0.5;
        if major < 25.0 || major / minor.max(0.25) < 8.0 {
            continue;
        }
        let direction = (0.5 * (2.0 * cov).atan2(vx - vy))
            .to_degrees()
            .rem_euclid(180.0);
        let (horizontal, tilt) = if direction <= 45.0 {
            (true, direction)
        } else if direction >= 135.0 {
            (true, direction - 180.0)
        } else {
            (false, direction - 90.0)
        };
        if tilt.abs() <= 20.0 {
            let index = ((tilt + 20.0) * 4.0).round() as usize;
            if let Some(bin) = hist[usize::from(!horizontal)].get_mut(index) {
                *bin += major.sqrt() * mass;
            }
        }
    }
    let peak = |bins: &[f64; 161]| -> Option<(f64, f64)> {
        let total = bins.iter().sum::<f64>();
        if total < 0.5 {
            return None;
        }
        let index = (0..161).max_by(|a, b| bins[*a].total_cmp(&bins[*b]))?;
        let mut mass = 0.0;
        let mut weighted = 0.0;
        for (i, value) in bins
            .iter()
            .enumerate()
            .take((index + 6).min(160) + 1)
            .skip(index.saturating_sub(6))
        {
            mass += value;
            weighted += value * (i as f64 / 4.0 - 20.0);
        }
        (mass >= total * 0.25).then_some((weighted / mass, mass))
    };
    let angle = match (peak(&hist[0]), peak(&hist[1])) {
        (Some((a, wa)), Some((b, wb))) if (a - b).abs() <= 3.0 => (a * wa + b * wb) / (wa + wb),
        (Some((a, wa)), Some((_, wb))) if wa > wb * 3.0 => a,
        (Some((_, wa)), Some((b, wb))) if wb > wa * 3.0 => b,
        (Some((a, _)), None) | (None, Some((a, _))) => a,
        _ => bail!("线条方向不一致，请使用画线拉直"),
    };
    Ok(-angle)
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoPerspective {
    pub straighten: f64,
    pub keystone_v: f64,
    pub keystone_h: f64,
}

/// Estimate horizon tilt and vertical/horizontal perspective convergence from dominant
/// structural edges. Matches `tone_color.cpp` keystone projection:
/// `lens_kv = clamp(keystone_v / 100, -1, 1) * 0.35`,
/// `lens_kh = clamp(keystone_h / 100, -1, 1) * 0.35`.
pub fn estimate_perspective(
    rgba: &[u8],
    width: u32,
    height: u32,
    mode: &str,
) -> Result<AutoPerspective> {
    ensure!(
        width >= 16 && height >= 16 && u64::from(width) * u64::from(height) <= 1_048_576,
        "auto geometry proxy outside limits"
    );
    let (w, h) = (width as usize, height as usize);
    ensure!(rgba.len() == w * h * 4, "invalid auto geometry frame");

    let mut lum = Vec::with_capacity(w * h);
    for pixel in rgba.chunks_exact(4) {
        lum.push(
            (f32::from(pixel[0]) * 0.2126
                + f32::from(pixel[1]) * 0.7152
                + f32::from(pixel[2]) * 0.0722)
                / 255.0,
        );
    }
    let mut weights = [0.0f32; 5];
    for (i, weight) in weights.iter_mut().enumerate() {
        let x = i as f32 - 2.0;
        *weight = (-x * x / (2.0 * 0.8 * 0.8)).exp();
    }
    let wsum = weights.iter().sum::<f32>();
    for weight in &mut weights {
        *weight /= wsum;
    }
    let mut horiz = vec![0.0f32; w * h];
    let mut smoothed = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            for (i, weight) in weights.iter().enumerate() {
                horiz[y * w + x] +=
                    lum[y * w + (x as i64 + i as i64 - 2).clamp(0, w as i64 - 1) as usize] * weight;
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            for (i, weight) in weights.iter().enumerate() {
                smoothed[y * w + x] += horiz
                    [(y as i64 + i as i64 - 2).clamp(0, h as i64 - 1) as usize * w + x]
                    * weight;
            }
        }
    }
    lum = smoothed;

    let mut edges = Vec::new();
    let mut magnitudes = vec![0.0f32; w * h];
    let mut angles = vec![0.0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let at = |x, y| lum[y * w + x];
            let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x - 1, y)
                - at(x - 1, y + 1);
            let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x, y - 1)
                - at(x + 1, y - 1);
            let magnitude = gx.hypot(gy) / 8.0;
            if magnitude > 1e-4 {
                let angle = (gy.atan2(gx).to_degrees() + 90.0).rem_euclid(180.0);
                magnitudes[y * w + x] = magnitude;
                angles[y * w + x] = angle;
                edges.push((y * w + x, magnitude));
            }
        }
    }
    ensure!(edges.len() >= 32, "未检测到足够的结构参考线");
    let mut sorted = edges.iter().map(|e| e.1).collect::<Vec<_>>();
    sorted.sort_by(f32::total_cmp);
    let threshold = (*sorted
        .get(sorted.len() * 9 / 10)
        .context("missing edge percentile")?
        * 0.35)
        .max(0.008);

    // Collect (normalized_coord, slope, weight) for near-vertical and near-horizontal segments.
    let mut vert_segs: Vec<(f64, f64, f64)> = Vec::new();
    let mut horiz_segs: Vec<(f64, f64, f64)> = Vec::new();
    let mut seen = vec![false; w * h];
    edges.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (seed, magnitude) in edges {
        if magnitude < threshold || seen[seed] {
            continue;
        }
        let angle = angles[seed];
        let mut queue = vec![seed];
        seen[seed] = true;
        let (mut mass, mut sx, mut sy, mut sxx, mut syy, mut sxy, mut n) =
            (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
        while let Some(index) = queue.pop() {
            let (x, y) = (index % w, index / w);
            let weight = f64::from(magnitudes[index]);
            let (fx, fy) = (x as f64, y as f64);
            mass += weight;
            sx += weight * fx;
            sy += weight * fy;
            sxx += weight * fx * fx;
            syy += weight * fy * fy;
            sxy += weight * fx * fy;
            n += 1;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                    if xx <= 0 || yy <= 0 || xx >= w as i64 - 1 || yy >= h as i64 - 1 {
                        continue;
                    }
                    let next = yy as usize * w + xx as usize;
                    let diff = (angles[next] - angle).abs();
                    let diff = diff.min(180.0 - diff);
                    if !seen[next] && magnitudes[next] >= threshold && diff <= 22.5 {
                        seen[next] = true;
                        queue.push(next);
                    }
                }
            }
        }
        if n < 18 || mass <= 0.0 {
            continue;
        }
        let cx = sx / mass;
        let cy = sy / mass;
        let (vx, vy, cov) = (sxx / mass - cx * cx, syy / mass - cy * cy, sxy / mass - cx * cy);
        let diff = ((vx - vy).powi(2) + 4.0 * cov * cov).sqrt();
        let major = (vx + vy + diff) * 0.5;
        let minor = (vx + vy - diff) * 0.5;
        if major < 30.0 || major / minor.max(0.25) < 8.0 {
            continue;
        }
        let dir = (0.5 * (2.0 * cov).atan2(vx - vy)).to_degrees().rem_euclid(180.0);
        let seg_weight = major.sqrt() * mass;
        if dir <= 30.0 || dir >= 150.0 {
            let tilt_deg = if dir <= 30.0 { dir } else { dir - 180.0 };
            let ny = (cy / h as f64) * 2.0 - 1.0;
            // dy / dx = tan(tilt_deg)
            horiz_segs.push((ny, tilt_deg.to_radians().tan(), seg_weight));
        } else if (60.0..=120.0).contains(&dir) {
            let tilt_deg = dir - 90.0;
            let nx = (cx / w as f64) * 2.0 - 1.0;
            // dx / dy = -tan(tilt_deg) in screen coords (y downward, dir=90 is pure vertical)
            vert_segs.push((nx, -tilt_deg.to_radians().tan(), seg_weight));
        }
    }

    // Weighted linear regression: slope_val = a * pos + b, with spread check so we only
    // fit perspective when lines span both sides of the frame.
    let fit_linear = |segs: &[(f64, f64, f64)]| -> Option<(f64, f64)> {
        if segs.len() < 2 {
            return None;
        }
        let mut sw = 0.0;
        let mut sp = 0.0;
        let mut sv = 0.0;
        for &(p, v, wt) in segs {
            sw += wt;
            sp += wt * p;
            sv += wt * v;
        }
        if sw <= 1e-6 {
            return None;
        }
        let mp = sp / sw;
        let mv = sv / sw;
        let mut spp = 0.0;
        let mut spv = 0.0;
        for &(p, v, wt) in segs {
            let dp = p - mp;
            spp += wt * dp * dp;
            spv += wt * dp * (v - mv);
        }
        if spp / sw < 0.04 {
            return None;
        }
        let a = spv / spp;
        let b = mv - a * mp;
        Some((a, b))
    };

    let wf = w as f64;
    let hf = h as f64;
    let kv_est = fit_linear(&vert_segs).map(|(slope, _)| {
        let lens_kv = (hf / wf) * slope;
        (lens_kv / 0.35 * 100.0).clamp(-65.0, 65.0)
    });
    let kh_est = fit_linear(&horiz_segs).map(|(slope, _)| {
        let lens_kh = (wf / hf) * slope;
        (lens_kh / 0.35 * 100.0).clamp(-65.0, 65.0)
    });
    let level_est = straighten_angle(rgba, width, height)
        .unwrap_or(0.0)
        .clamp(-15.0, 15.0);

    let (straighten, keystone_v, keystone_h) = match mode {
        "vertical" => {
            let kv = kv_est.context("未检测到足够的竖向建筑线条，无法自动竖向透视校正")?;
            (0.0, (kv * 10.0).round() / 10.0, 0.0)
        }
        "horizontal" => {
            let kh = kh_est.context("未检测到足够的横向结构线条，无法自动横向透视校正")?;
            ((level_est * 10.0).round() / 10.0, 0.0, (kh * 10.0).round() / 10.0)
        }
        _ => {
            // Balanced auto: apply vertical + damped horizontal + horizon level
            let kv = kv_est.unwrap_or(0.0);
            let kh = kh_est.unwrap_or(0.0) * 0.75;
            if kv.abs() < 0.3 && kh.abs() < 0.3 && level_est.abs() < 0.15 {
                bail!("未检测到明显的倾斜或透视变形");
            }
            (
                (level_est * 10.0).round() / 10.0,
                (kv * 10.0).round() / 10.0,
                (kh * 10.0).round() / 10.0,
            )
        }
    };

    Ok(AutoPerspective {
        straighten,
        keystone_v,
        keystone_h,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flat_images_refuse_auto_and_sloped_horizon_levels() {
        assert!(straighten_angle(&[128u8; 64 * 64 * 4], 64, 64).is_err());
        let mut image = vec![255; 128 * 96 * 4];
        for y in 0..96 {
            for x in 0..128 {
                let c = if y as f64 > 36.0 + x as f64 * 0.15 {
                    220
                } else {
                    30
                };
                image[(y * 128 + x) * 4..(y * 128 + x) * 4 + 3].fill(c);
            }
        }
        let angle = straighten_angle(&image, 128, 96).unwrap();
        assert!(angle < -3.0 && angle > -15.0, "{angle}");
    }

    #[test]
    fn converging_verticals_produce_positive_keystone_v() {
        let (w, h) = (160usize, 120usize);
        let mut image = vec![255u8; w * h * 4];
        for y in 0..h {
            let t = y as f64 / h as f64;
            // Left wall leans right toward top; right wall leans left toward top (upward tilt)
            let left_x = 34.0 - 12.0 * t;
            let right_x = 126.0 + 12.0 * t;
            for x in 0..w {
                let inside = (x as f64) > left_x && (x as f64) < right_x;
                let c = if inside { 210 } else { 40 };
                image[(y * w + x) * 4..(y * w + x) * 4 + 3].fill(c);
            }
        }
        let est = estimate_perspective(&image, w as u32, h as u32, "vertical").unwrap();
        assert!(est.keystone_v > 15.0 && est.keystone_v < 65.0, "est={est:?}");
    }
}
