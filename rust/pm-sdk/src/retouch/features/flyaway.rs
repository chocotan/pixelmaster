//! Repair narrow strands against smooth background in canonical image coordinates.
//! Keep the coverage so projection can also remove the strand's native-resolution detail.
use super::*;
use crate::retouch::dsp::smoothstep;

#[derive(Clone, Copy, Default)]
struct Sample {
    person: f32,
    allow: f32,
    owner: u16,
}

#[derive(Clone, Copy, Default)]
struct Flank {
    rgb: [f32; 3],
    noise: f32,
}

#[derive(Clone, Copy, Default)]
struct Repair {
    weight: u8,
    color: [u8; 3],
}

fn light([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn color(src: &[u8], i: usize) -> [f32; 3] {
    let p = &src[4 * i..];
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

// Several strand widths and normals, in pixels on the bounded working canvas.
const NORMALS: [(isize, isize); 16] = [
    (3, 0),
    (2, 2),
    (0, 3),
    (-2, 2),
    (5, 0),
    (4, 3),
    (0, 5),
    (-4, 3),
    (8, 0),
    (6, 6),
    (0, 8),
    (-6, 6),
    (11, 0),
    (8, 8),
    (0, 11),
    (-8, 8),
];

fn flank(src: &[u8], i: usize, w: usize) -> Flank {
    let mut rgb = [0.; 3];
    let mut squares = 0.;
    for row in [i - w, i, i + w] {
        for x in row - 1..=row + 1 {
            let c = color(src, x);
            squares += light(c).powi(2);
            for k in 0..3 {
                rgb[k] += c[k] / 9.;
            }
        }
    }
    Flank {
        rgb,
        noise: (squares / 9. - light(rgb).powi(2)).max(0.).sqrt(),
    }
}

fn repair(src: &[u8], samples: &[Sample], flanks: &[Flank], i: usize, w: usize) -> Repair {
    let mut person = 0.;
    let mut wide = 0.;
    for y in 0..7 {
        let start = i + y * w - 3 * w - 3;
        for p in start..start + 7 {
            person += samples[p].person;
            wide += light(color(src, p));
        }
    }
    // Dense hair and the interior of the subject are left to the neural model.
    let support = samples[i].allow * smoothstep(0.78, 0.10, person / 49.);
    if support <= 0. {
        return Repair::default();
    }
    let center = light(color(src, i));
    let soft = light(flanks[i].rgb) * 0.75 + center * 0.25;
    let mut best = 0.;
    let mut target = [0.; 3];
    for (dx, dy) in NORMALS {
        let offset = dx + dy * w as isize;
        let a = i.wrapping_add_signed(offset);
        let b = i.wrapping_add_signed(-offset);
        let subject = samples[a].person.max(samples[b].person);
        if subject >= 0.50 {
            continue;
        }
        let (left, right) = (flanks[a], flanks[b]);
        let noise = left.noise.max(right.noise);
        if noise >= 9. {
            continue;
        }
        let mut mid = [0.; 3];
        let mut gap = 0.0_f32;
        for k in 0..3 {
            mid[k] = (left.rgb[k] + right.rgb[k]) * 0.5;
            gap = gap.max((left.rgb[k] - right.rgb[k]).abs());
        }
        if gap >= 13. {
            continue;
        }
        let bg = light(mid);
        let d = bg - soft;
        let peak = (bg - center) * d.signum();
        if d.abs() <= 1. || peak <= 0.5 {
            continue;
        }
        // A broad lock stays dark (or bright) even after averaging across the ridge.
        let thickness = (bg - wide / 49.).abs() / (peak + 1.);
        let protect = smoothstep(0.40, 0.88, thickness) * smoothstep(8., 32., d.abs());
        let score = (1. - protect)
            * smoothstep(0.50, 0.08, subject)
            * smoothstep(9., 3., noise)
            * smoothstep(13., 3., gap)
            * smoothstep(1., 3.5, d.abs())
            * smoothstep(0.5, 2.5, peak);
        if score > best {
            best = score;
            target = mid;
        }
    }
    Repair {
        weight: (best * support * 255.).round() as u8,
        color: target.map(|v| v.round() as u8),
    }
}

/// Both fresh inference and restored feature deltas reach this point after tile
/// normalization. Keep the original endpoints immutable for all other consumers.
pub(in crate::retouch) fn refine_flyaways(
    cache: &mut Cache,
    patches: &mut [SparseDeltaPatch],
    cancel: &CancellationToken,
) -> Result<Option<Box<[u8]>>> {
    let (w, h) = (cache.base.width as usize, cache.base.height as usize);
    if patches.is_empty() || w < 25 || h < 25 {
        return Ok(None);
    }
    let Some(context) = cache.features.as_ref() else {
        return Ok(None);
    };
    let rois = context.rois(StageId::HairFlyaway.index()).to_vec();
    let mut samples = vec![
        Sample {
            person: 1.,
            ..Default::default()
        };
        w * h
    ];
    for roi in rois {
        cancel.check()?;
        let [l, t, r, b] = roi.rect;
        let Some(owner) = patches.iter().position(|p| p.rect == roi.rect) else {
            continue;
        };
        let mask = mask_cache::roi_mask_cached_with_gate(cache, roi, roi.rect, 512, false)?;
        if !mask.any_nonzero {
            continue;
        }
        let context = cache.features.as_ref().unwrap();
        let (rw, rh) = ((r - l) as usize, (b - t) as usize);
        let grid = mask.mask_512.pixels();
        samples[t as usize * w..b as usize * w]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (2 * y + 1) * 256 / rh;
                for (x, s) in row[l as usize..r as usize].iter_mut().enumerate() {
                    let u = (2 * x + 1) * 256 / rw;
                    let gate = smoothstep(0.30, 0.85, grid[v * 512 + u]);
                    if gate <= s.allow {
                        continue;
                    }
                    let p = context.semantic_point(l as f64 + x as f64, t as f64 + y as f64);
                    let person = p.mask(roi.slot, 0);
                    let protected = (person - p.mask(roi.slot, 5)).max(p.mask(roi.slot, 2));
                    let allow = gate * smoothstep(0.40, 0.04, protected);
                    if allow > s.allow {
                        *s = Sample {
                            person,
                            allow,
                            owner: owner as u16,
                        };
                    }
                }
            });
    }
    cache.features.as_ref().unwrap().check_projection()?;
    let src = &cache.base.rgba;
    let mut flanks = vec![Flank::default(); w * h];
    flanks
        .par_chunks_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            cancel.check()?;
            if y > 0 && y + 1 < h {
                for x in 1..w - 1 {
                    let i = y * w + x;
                    if samples[i].allow > 0. {
                        row[x] = flank(src, i, w);
                    }
                }
            }
            Ok(())
        })?;
    let mut repairs = vec![Repair::default(); w * h];
    repairs
        .par_chunks_mut(w)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            cancel.check()?;
            if y >= 12 && y + 12 < h {
                for x in 12..w - 12 {
                    let i = y * w + x;
                    if samples[i].allow > 0. {
                        row[x] = repair(src, &samples, &flanks, i, w);
                    }
                }
            }
            Ok(())
        })?;
    // Attenuate overlapping endpoint contributions equally, add each replacement once.
    for (index, patch) in patches.iter_mut().enumerate() {
        cancel.check()?;
        let [l, t, r, _] = patch.rect;
        patch
            .delta
            .par_chunks_mut((r - l) as usize * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let start = (t as usize + y) * w + l as usize;
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    let i = start + x;
                    let fix = repairs[i];
                    if fix.weight == 0 {
                        continue;
                    }
                    let a = fix.weight as f32 / 255.;
                    for k in 0..3 {
                        rgb[k] *= 1. - a;
                        if samples[i].owner as usize == index {
                            rgb[k] += a * (fix.color[k] as f32 - src[4 * i + k] as f32) / 255.;
                        }
                    }
                }
            });
    }
    Ok(Some(repairs.iter().map(|r| r.weight).collect()))
}
