//! Highlight detection works in the source mini-image. The histogram and
//! output clip deliberately have different support at the forehead.
use super::{feather, plane, Regions, SkinPlane, AREA, N};
use anyhow::Result;
use std::sync::LazyLock;

struct Detector {
    fraction: f32,
    radius: usize,
}

// SkinTextureFace::highlights order. Each target is a fraction of the whole
// square, independent of how many pixels survive the exclusions.
const DETECTORS: [Detector; 4] = [
    Detector {
        fraction: 0.04,
        radius: 68,
    }, // gloss A
    Detector {
        fraction: 0.01,
        radius: 32,
    }, // gloss B
    Detector {
        fraction: 0.02,
        radius: 31,
    }, // matte
    Detector {
        fraction: 0.14,
        radius: 40,
    }, // surface
];

static TONE: LazyLock<[u8; 256]> = LazyLock::new(|| std::array::from_fn(|i| tone_u8(i as u8)));

fn tone_u8(i: u8) -> u8 {
    let i = i as f32;
    let z = i / 255.;
    if i < 128. {
        ((255. - 2. * i) * (z * z) + i * i / 128.) as u8
    } else {
        ((2. * i - 255.) * z.sqrt() + (255. - i) * i / 128.) as u8
    }
}

pub(super) fn resize_tone(
    img: &image::RgbImage,
    [x, y, right, bottom]: [f32; 4],
    source_width: f32,
) -> Option<Vec<u8>> {
    // Truncate scaled edges separately before computing the crop size.
    let scale = img.width() as f32 / source_width;
    let [x, y, r, b] = [x, y, right, bottom].map(|v| (v * scale) as u32);
    if r <= x || b <= y || r > img.width() || b > img.height() {
        return None;
    }
    let w = (r - x) as usize;
    let h = (b - y) as usize;
    // Integer RGB to gray and fixed-point bilinear interpolation. The 11-bit
    // weights, ties-to-even rounding and intermediate shifts affect histogram bins.
    const RESIZE_ONE: u32 = 1 << 11;
    const RGB_TO_GRAY: [u32; 3] = [9798, 19235, 3735];
    const GRAY_SHIFT: u32 = 15;
    const GRAY_ROUNDING: u32 = 1 << (GRAY_SHIFT - 1);
    let mut gray = Vec::with_capacity(w * h);
    for row in y..b {
        for col in x..r {
            let [r, g, b] = img.get_pixel(col, row).0.map(u32::from);
            let luma = RGB_TO_GRAY[0] * r + RGB_TO_GRAY[1] * g + RGB_TO_GRAY[2] * b;
            gray.push((luma + GRAY_ROUNDING) >> GRAY_SHIFT);
        }
    }
    let axis = |size: usize| {
        (0..N)
            .map(|i| {
                let f = ((i as f64 + 0.5) * size as f64 / N as f64 - 0.5) as f32;
                let a = f.floor() as i32;
                let t = ((f - a as f32) * RESIZE_ONE as f32).round_ties_even() as u32;
                (a.max(0) as usize, ((a + 1) as usize).min(size - 1), t)
            })
            .collect::<Vec<_>>()
    };
    let xs = axis(w);
    let lut = &*TONE;
    let mut tone = Vec::with_capacity(AREA);
    for (y0, y1, ty) in axis(h) {
        for &(x0, x1, tx) in &xs {
            let sample =
                |j: usize| (gray[j * w + x0] * (RESIZE_ONE - tx) + gray[j * w + x1] * tx) >> 4;
            let value =
                (((sample(y0) * (RESIZE_ONE - ty)) >> 16) + ((sample(y1) * ty) >> 16) + 2) >> 2;
            tone.push(lut[value as usize]);
        }
    }
    Some(tone)
}

impl Detector {
    fn cutoff(&self, histogram: &[u32; 256]) -> u8 {
        let target = (AREA as f32 * self.fraction) as u32;
        let mut total = 0;
        for (level, count) in histogram.iter().enumerate().rev() {
            total += count;
            if total >= target {
                return level as u8;
            }
        }
        // Small support can exhaust the histogram before reaching the target.
        u8::MAX
    }
}

pub(super) fn highlight_masks(
    tone: &[u8],
    regions: &Regions,
    needs: [bool; 4],
    check: &impl Fn() -> Result<()>,
) -> Result<[Option<SkinPlane>; 4]> {
    let mut histogram = [0u32; 256];
    for (k, &value) in tone.iter().enumerate() {
        if regions.histogram_support[k] != 0 && regions.holes[k] == 0 {
            histogram[value as usize] += 1;
        }
    }
    let mut masks: [Option<SkinPlane>; 4] = Default::default();
    for ((slot, needed), detector) in masks.iter_mut().zip(needs).zip(DETECTORS) {
        if !needed {
            continue;
        }
        check()?;
        let cutoff = detector.cutoff(&histogram);
        let binary = tone
            .iter()
            .zip(&regions.outline)
            .map(|(&value, &mask)| if value >= cutoff { mask } else { 0 })
            .collect::<Vec<_>>();
        *slot = Some(plane(feather(&binary, detector.radius)));
    }
    Ok(masks)
}
