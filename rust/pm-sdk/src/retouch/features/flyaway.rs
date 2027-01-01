//! Repair narrow strands against smooth background in canonical image coordinates.
//! Keep the coverage so projection can also remove the strand's native-resolution detail.
use super::*;
use crate::retouch::dsp::blur::{box_blur_gray_2d, morph_extrema_2d};
use crate::retouch::dsp::{bilinear, smoothstep};
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};

/// Both removal passes sample the same nominal face-scaled head crop.
pub(super) const HEAD_TO_FACE_RATIO: f64 = 1.45;

/// Grayscale 5x5 opening removes thin strands from the subject silhouette.
/// Both endpoint masks and the final person/background split use this field.
pub(super) fn open_person(person: &[f32], edge: usize) -> Vec<f32> {
    let eroded = morph_extrema_2d(person, edge, 2, false);
    morph_extrema_2d(&eroded, edge, 2, true)
}

/// The RGB-only repair can mistake grout, window dividers and studio seams
/// for dark hair. Protect long, straight ridges with consistent contrast on
/// *both* flanks in clear background. A single step edge is not a ridge.
fn background_lines(
    w: usize,
    h: usize,
    luma: &[f32],
    background: impl Fn(usize) -> bool,
) -> Vec<u8> {
    let mut centers = vec![false; w * h];
    // 17 taps cover 64 pixels. Allow two gaps at e.g. grid intersections.
    // Swap scan axes for steep lines and use symmetric offsets for mirrors.
    let mut ridge = vec![0i8; w * h];
    for (along, normal) in [(w, 1), (1, w)] {
        for i in 4 * w..(h.saturating_sub(4) * w) {
            let x = i % w;
            if x < 4 || x + 4 >= w || !background(i) {
                ridge[i] = 0;
                continue;
            }
            let a = luma[i - 4 * normal] - luma[i];
            let b = luma[i + 4 * normal] - luma[i];
            ridge[i] = if a.min(b) >= 1.5 {
                1
            } else if a.max(b) <= -1.5 {
                -1
            } else {
                0
            };
        }
        let slopes: Vec<[isize; 17]> = (-8isize..=8)
            .map(|m| {
                std::array::from_fn(|j| {
                    let t = 4 * (j as isize - 8);
                    t * along as isize + (t * m) / 8 * normal as isize
                })
            })
            .collect();
        for y in 32..h.saturating_sub(32) {
            for x in 32..w.saturating_sub(32) {
                let i = y * w + x;
                let sign = ridge[i];
                let (axis, extent) = if along == w { (y, h) } else { (x, w) };
                if sign == 0 || (axis % 8 != 3 && (extent - 1 - axis) % 8 != 3) {
                    continue;
                }
                'slope: for offsets in &slopes {
                    let mut gaps = 0;
                    for &off in offsets {
                        if ridge[i.wrapping_add_signed(off)] != sign {
                            gaps += 1;
                            if gaps > 2 {
                                continue 'slope;
                            }
                        }
                    }
                    for &off in offsets {
                        centers[i.wrapping_add_signed(off)] = true;
                    }
                }
            }
        }
    }
    // A flank can land on the line even when the edited pixel is off
    // its axis. Expand each joined run once by the longest normal below.
    const RIM: usize = 11;
    let mut keep = vec![0; w * h];
    for (y, row) in centers.chunks_exact(w).enumerate() {
        let mut x = 0;
        while x < w {
            if !row[x] {
                x += 1;
                continue;
            }
            let start = x.saturating_sub(RIM);
            while x < w && row[x] {
                x += 1;
            }
            let end = (x + RIM).min(w);
            for v in y.saturating_sub(RIM)..=(y + RIM).min(h - 1) {
                keep[v * w + start..v * w + end].fill(255);
            }
        }
    }
    if !keep.contains(&255) {
        return keep;
    }
    // Keep the line itself intact. Blend at the outer limit to avoid
    // visible rectangular cutoffs where a strand crosses a straight line.
    crate::masks::hlf::box_blur_reflect101(&keep, w, h, 5)
}

fn line_protection(coverage: u8) -> f32 {
    smoothstep(0., 0.5, f32::from(coverage) / 255.)
}

fn hand(p: &rois::SemanticPoint<'_>, slot: usize) -> f32 {
    p.fine_mask(slot, FineSemantic::LeftHand)
        .max(p.fine_mask(slot, FineSemantic::RightHand))
}

impl Context {
    /// The models take their training halos and return RGB endpoints. A nonzero
    /// halo alone does not apply the soft region split. Apply it once to the
    /// deltas in canvas space, before caching and overlap normalization.
    pub(in crate::retouch) fn split_flyaway_delta(
        &self,
        roi: Roi,
        [l, t, r, b]: [u32; 4],
        edge: usize,
        input: &[f32],
        delta: &mut [f32],
    ) {
        let background = roi.mode == MaskMode::HairHalo;
        let sx = (r - l) as f64 / edge as f64;
        let sy = (b - t) as f64 / edge as f64;
        let mut person = vec![0.; edge * edge];
        let mut core = vec![0.; edge * edge];
        // Only the person branch needs a second pass over the unfiltered hair plane.
        let mut person_hair = (!background).then(|| vec![0.; edge * edge]);
        let sample_row = |y: usize,
                          (split, row): (&mut [f32], &mut [f32]),
                          mut hair_row: Option<&mut [f32]>| {
            let py = (t + self.origin[1]) as f64 + (y as f64 + 0.5) * sy - 0.5;
            for (x, veto) in row.iter_mut().enumerate() {
                let px = (l + self.origin[0]) as f64 + (x as f64 + 0.5) * sx - 0.5;
                let p = self.semantic_point(px, py);
                split[x] = p.mask(roi.slot, Sem::WholePerson as usize);
                let hair = p.mask(roi.slot, Sem::Hair as usize);
                let occlusion = smoothstep(0.04, 0.40, hand(&p, roi.slot));
                if let Some(hair_row) = hair_row.as_deref_mut() {
                    // Erosion alone can leave a residual at the hairline.
                    hair_row[x] = hair;
                    *veto = smoothstep(0.80, 0.95, hair).max(occlusion);
                } else {
                    let skin = p.mask(roi.slot, Sem::AllSkin as usize);
                    *veto = smoothstep(0.25, 0.80, hair.max(skin)).max(occlusion);
                }
            }
        };
        let rows = person.par_chunks_exact_mut(edge).zip(core.par_chunks_exact_mut(edge));
        if let Some(hair) = &mut person_hair {
            rows.zip(hair.par_chunks_exact_mut(edge))
                .enumerate()
                .for_each(|(y, (row, hair))| sample_row(y, row, Some(hair)));
        } else {
            rows.enumerate().for_each(|(y, row)| sample_row(y, row, None));
        }
        let split = open_person(&person, edge);
        if let Some(hair) = person_hair {
            // Merge the eroded core, the hairline and hands before weighting.
            // Multiplying independent guards would square their soft edges.
            let eroded = morph_extrema_2d(&hair, edge, (edge / 128).clamp(2, 4), false);
            for (veto, c) in core.iter_mut().zip(box_blur_gray_2d(&eroded, edge, 2)) {
                *veto = veto.max(smoothstep(0.25, 0.75, c));
            }
        }
        let lines = background.then(|| {
            let luma: Vec<_> = input
                .chunks_exact(3)
                .map(|p| light([p[0], p[1], p[2]]) * 255.)
                .collect();
            background_lines(edge, edge, &luma, |i| person[i] < 0.1)
        });
        for (i, rgb) in delta.chunks_exact_mut(3).enumerate() {
            // WholePerson already contains Hair. Intersect with the core
            // veto using min coverage, so a soft silhouette is applied once.
            let weight = match &lines {
                Some(keep) => 1. - split[i].max(core[i]).max(line_protection(keep[i])),
                None => split[i].min(1. - core[i]),
            };
            for v in rgb {
                *v *= weight;
            }
        }
    }
}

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

fn repair(
    src: &[u8],
    samples: &[Sample],
    flanks: &[Flank],
    i: usize,
    w: usize,
    offsets: &[isize],
) -> Repair {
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
    for &offset in offsets {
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
    // Preserve both the search directions and the tie order on rotated
    // previews. The asymmetric (4, 3) probes otherwise become (3, 4).
    let orientation = context.orientation();
    let offsets = NORMALS.map(|(x, y)| {
        let (dx, dy) = orientation.canvas_vector(x, y);
        dx + dy * w as isize
    });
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
                let v = (y as f64 + 0.5) * 512. / rh as f64 - 0.5;
                for (x, s) in row[l as usize..r as usize].iter_mut().enumerate() {
                    let u = (x as f64 + 0.5) * 512. / rw as f64 - 0.5;
                    let m = bilinear(u, v, 512, 512, |x, y| grid[y * 512 + x]);
                    let gate = smoothstep(0.30, 0.85, m);
                    if gate <= s.allow {
                        continue;
                    }
                    let p = context.semantic_point(l as f64 + x as f64, t as f64 + y as f64);
                    let person = p.mask(roi.slot, Sem::WholePerson as usize);
                    let protected = (person - p.mask(roi.slot, Sem::Hair as usize))
                        .max(p.mask(roi.slot, Sem::AllSkin as usize))
                        .max(hand(&p, roi.slot));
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
    let luma: Vec<_> = (0..w * h).map(|i| light(color(src, i))).collect();
    let lines = background_lines(w, h, &luma, |i| samples[i].person < 0.1);
    for (sample, keep) in samples.iter_mut().zip(lines) {
        if keep > 0 {
            let protection = line_protection(keep);
            sample.allow *= 1. - protection;
            sample.person = sample.person.max(protection);
        }
    }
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
                        row[x] = repair(src, &samples, &flanks, i, w, &offsets);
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
