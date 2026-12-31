//! Defective and hot pixel detection and edge-aware mosaic repair (#2B).
//!
//! Combines zero/dead photosite detection, darktable-style 8x same-CFA-channel
//! hot pixel detection (`> 0.05` above black and `> 8x` all four nearest
//! neighbors of the same CFA channel), and RawTherapee's 12-pair inverse
//! gradient-weighted Bayer/X-Trans interpolation.

use rayon::prelude::*;

const HOT_PIXEL_THRESHOLD: f32 = 0.05;
const HOT_PIXEL_SHARE: f32 = 0.125;
const REPAIR_EPSILON: f32 = 1.0 / 65_535.0;

const NEIGHBOUR_SEARCH: [(isize, isize); 20] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-2, -1),
    (-2, 1),
    (2, -1),
    (2, 1),
    (-1, -2),
    (1, -2),
    (-1, 2),
    (1, 2),
];

const REPAIR_PAIRS: [(isize, isize); 12] = [
    (1, 0),
    (2, 0),
    (-2, 1),
    (-1, 1),
    (0, 1),
    (1, 1),
    (2, 1),
    (-2, 2),
    (-1, 2),
    (0, 2),
    (1, 2),
    (2, 2),
];

/// Detect photosites whose normalized value exceeds `0.05` and is more than 8x brighter
/// than all 4 nearest same-CFA neighbors. `cfa_at(x, y)` returns `0..=3` (splitting Bayer G1/G2
/// or mapping X-Trans channels).
pub fn detect_hot_pixels(
    samples: &[u16],
    width: usize,
    height: usize,
    cfa_period: usize,
    cfa_at: &(impl Fn(usize, usize) -> u8 + Sync),
    channel_black: [f32; 4],
    channel_white: [f32; 4],
) -> Vec<usize> {
    if width < 2 * cfa_period + 2
        || height < 2 * cfa_period + 2
        || samples.len() < width * height
        || cfa_period == 0
    {
        return Vec::new();
    }

    let neighbours: Option<Vec<[(isize, isize); 4]>> = (0..cfa_period * cfa_period)
        .map(|cell| {
            let x = cell % cfa_period + cfa_period;
            let y = cell / cfa_period + cfa_period;
            let ch = cfa_at(x, y).min(3);
            let mut found = NEIGHBOUR_SEARCH.into_iter().filter(|&(dx, dy)| {
                let nx = x.wrapping_add_signed(dx);
                let ny = y.wrapping_add_signed(dy);
                cfa_at(nx, ny).min(3) == ch
            });
            Some([found.next()?, found.next()?, found.next()?, found.next()?])
        })
        .collect();
    let Some(neighbours) = neighbours else {
        return Vec::new();
    };

    let norm = |x: usize, y: usize| -> f32 {
        let ch = usize::from(cfa_at(x, y).min(3));
        let black = channel_black[ch];
        let white = channel_white[ch].max(black + 1.0);
        (f32::from(samples[y * width + x]) - black) / (white - black)
    };

    let rows: Vec<usize> = (2..height - 2).collect();
    rows.into_par_iter()
        .flat_map_iter(|y| {
            let mut row_hot = Vec::new();
            for x in 2..width - 2 {
                let v = norm(x, y);
                if v <= HOT_PIXEL_THRESHOLD {
                    continue;
                }
                let share = v * HOT_PIXEL_SHARE;
                let cell = (y % cfa_period) * cfa_period + (x % cfa_period);
                let brighter = neighbours[cell].iter().all(|&(dx, dy)| {
                    let nx = x.wrapping_add_signed(dx);
                    let ny = y.wrapping_add_signed(dy);
                    share > norm(nx, ny)
                });
                if brighter {
                    row_hot.push(y * width + x);
                }
            }
            row_hot
        })
        .collect()
}

/// Detect exact zero/dead photosites plus darktable 8x hot pixels, returning deduplicated indices.
pub fn find_all_defects(
    samples: &[u16],
    width: usize,
    height: usize,
    cfa_period: usize,
    cfa_at: &(impl Fn(usize, usize) -> u8 + Sync),
    channel_black: [f32; 4],
    channel_white: [f32; 4],
) -> Vec<usize> {
    let mut defects: Vec<usize> = samples
        .par_iter()
        .enumerate()
        .filter_map(|(i, &s)| (s == 0).then_some(i))
        .collect();
    let hot = detect_hot_pixels(
        samples,
        width,
        height,
        cfa_period,
        cfa_at,
        channel_black,
        channel_white,
    );
    defects.extend(hot);
    defects.sort_unstable();
    defects.dedup();
    defects
}

/// Repair listed defective photosite indices using edge-aware opposite-pair interpolation
/// on the same color (`0..=2`, combining Bayer greens) without reading from other defects.
pub fn repair_mosaic_defects(
    samples: &mut [u16],
    width: usize,
    height: usize,
    cfa_at: &(impl Fn(usize, usize) -> u8 + Sync),
    defects: &[usize],
    channel_black: [f32; 4],
    channel_white: [f32; 4],
) -> usize {
    if defects.is_empty() || width == 0 || height == 0 || samples.len() < width * height {
        return 0;
    }
    let mut defect_bits = vec![0u64; (width * height).div_ceil(64)];
    for &idx in defects {
        if idx < width * height {
            defect_bits[idx / 64] |= 1u64 << (idx % 64);
        }
    }
    let is_defect = |idx: usize| -> bool {
        defect_bits
            .get(idx / 64)
            .is_some_and(|w| (w & (1u64 << (idx % 64))) != 0)
    };
    let color_of = |x: usize, y: usize| -> u8 {
        match cfa_at(x, y) {
            3 => 1,
            c => c.min(2),
        }
    };
    let norm = |idx: usize, ch: usize| -> f32 {
        let b = channel_black[ch];
        let w = channel_white[ch].max(b + 1.0);
        (f32::from(samples[idx]) - b) / (w - b)
    };

    let replacements: Vec<(usize, u16)> = defects
        .par_iter()
        .filter_map(|&idx| {
            if idx >= width * height {
                return None;
            }
            let x = idx % width;
            let y = idx / width;
            let color = color_of(x, y);
            let sound = |dx: isize, dy: isize| -> Option<f32> {
                let nx = x.checked_add_signed(dx).filter(|&v| v < width)?;
                let ny = y.checked_add_signed(dy).filter(|&v| v < height)?;
                let nidx = ny * width + nx;
                let nc = cfa_at(nx, ny);
                let ncol = if nc == 3 { 1 } else { nc.min(2) };
                (ncol == color && !is_defect(nidx)).then(|| norm(nidx, usize::from(nc.min(3))))
            };

            let mut weighted = 0.0f32;
            let mut weights = 0.0f32;
            for (dx, dy) in REPAIR_PAIRS {
                let (Some(a), Some(b)) = (sound(dx, dy), sound(-dx, -dy)) else {
                    continue;
                };
                let dist = ((dx * dx + dy * dy) as f32).sqrt();
                let w = 1.0 / (dist * ((a - b).abs() + REPAIR_EPSILON));
                weighted += w * (a + b);
                weights += w;
            }
            let est = if weights > 0.0 {
                weighted / (2.0 * weights)
            } else {
                let mut sum = 0.0f32;
                let mut cnt = 0u32;
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        if let Some(v) = sound(dx, dy) {
                            sum += v;
                            cnt += 1;
                        }
                    }
                }
                if cnt == 0 {
                    return None;
                }
                sum / cnt as f32
            };
            let ch = usize::from(cfa_at(x, y).min(3));
            let b = channel_black[ch];
            let w = channel_white[ch].max(b + 1.0);
            let code = (b + est * (w - b)).round().clamp(0.0, 65535.0) as u16;
            Some((idx, code))
        })
        .collect();

    let count = replacements.len();
    for (idx, code) in replacements {
        samples[idx] = code;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repairs_zero_and_hot_pixels_while_preserving_smooth_gradient_and_edges() {
        // 16x16 RGGB sensor mosaic with uniform base signal ~4000, one zero dead pixel, and one hot spike.
        let (w, h) = (16usize, 16usize);
        let cfa = |x: usize, y: usize| -> u8 {
            match (y % 2, x % 2) {
                (0, 0) => 0,
                (0, 1) => 1,
                (1, 0) => 3,
                _ => 2,
            }
        };
        let mut samples = vec![4000u16; w * h];
        // Make right half brighter (8000) to test step edge preservation
        for y in 0..h {
            for x in 8..w {
                samples[y * w + x] = 8000;
            }
        }
        let dead_idx = 6 * w + 4; // R site on left side -> value 0
        samples[dead_idx] = 0;
        let hot_idx = 6 * w + 12; // R site on right side -> hot spike 65000 (> 8x above 8000)
        samples[hot_idx] = 65_000;

        let blacks = [512.0; 4];
        let whites = [65535.0; 4];
        let defects = find_all_defects(&samples, w, h, 2, &cfa, blacks, whites);
        assert!(defects.contains(&dead_idx), "zero pixel must be detected");
        assert!(defects.contains(&hot_idx), "8x hot pixel must be detected");
        assert_eq!(defects.len(), 2, "clean step edge should not trigger hot-pixel false positive");

        let repaired = repair_mosaic_defects(&mut samples, w, h, &cfa, &defects, blacks, whites);
        assert_eq!(repaired, 2);
        assert!((samples[dead_idx] as i32 - 4000).abs() <= 50, "dead={}, got {}", 4000, samples[dead_idx]);
        assert!((samples[hot_idx] as i32 - 8000).abs() <= 50, "hot={}, got {}", 8000, samples[hot_idx]);
    }
}
