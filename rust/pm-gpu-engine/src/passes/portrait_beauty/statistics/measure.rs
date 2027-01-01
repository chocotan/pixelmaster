use super::{
    skin_owners::SkinOwners, PortraitStatistics, StatisticsKey, StatisticsMask, StatisticsSource,
};
use crate::{
    passes::skin_tone::{is_grey_source_mip, SkinMeanPixels},
    uniforms::skin::SkinToneStats,
    SourceEncoding,
};
use anyhow::{ensure, Result};
use pm_render_contract::semantics::{
    body_unification_coverage, Bank, FaceMaskChannel, LocalToneSemantic, FACE_MASK_CHANNELS,
    FACE_PROTECTION, PERSON_SLOTS,
};
use pm_render_contract::MAX_SOURCE_DIMENSION;

fn unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0., 1.)
    } else {
        0.
    }
}

fn linear_to_unit_srgb(value: f32) -> f32 {
    pm_render_contract::color::linear_to_srgb_unbounded(unit(value))
}

fn srgb_to_unit_linear(value: f32) -> f32 {
    pm_render_contract::color::srgb_to_linear_unbounded(unit(value))
}

fn linear_rgb_to_lab(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(unit);
    let xn = (0.412453 * r + 0.357580 * g + 0.180423 * b) * (1.0f32 / 0.950456);
    let yn = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let zn = (0.019334 * r + 0.119193 * g + 0.950227 * b) * (1.0f32 / 1.088754);
    let f = |v: f32| {
        let t = v.max(0.);
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0f32 / 116.
        }
    };
    let (x, y, z) = (f(xn), f(yn), f(zn));
    [116. * y - 16., 500. * (x - y), 200. * (y - z)]
}

#[derive(Default)]
struct Samples {
    face: [Vec<f32>; 3],
    body: [Vec<f32>; 3],
}
fn median(values: &mut [f32]) -> f32 {
    let mid = values.len() / 2;
    values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    values[mid]
}
fn validate_mask(mask: StatisticsMask<'_>, channels: u32) -> Result<()> {
    ensure!(
        mask.channels == channels
            && mask.extent[0] > 0
            && mask.extent[1] > 0
            && mask.extent[0].max(mask.extent[1]) <= MAX_SOURCE_DIMENSION,
        "portrait statistics invalid mask shape/channels"
    );
    ensure!(
        mask.bytes.len() as u64
            == u64::from(mask.extent[0]) * u64::from(mask.extent[1]) * u64::from(channels),
        "portrait statistics mask byte count mismatch"
    );
    Ok(())
}
fn at(mask: StatisticsMask<'_>, nx: f32, ny: f32) -> usize {
    let x = ((nx * mask.extent[0] as f32) as usize).min(mask.extent[0] as usize - 1);
    let y = ((ny * mask.extent[1] as f32) as usize).min(mask.extent[1] as usize - 1);
    y * mask.extent[0] as usize + x
}
fn add(samples: &mut Samples, is_face: bool, value: [f32; 3]) {
    let vectors = if is_face {
        &mut samples.face
    } else {
        &mut samples.body
    };
    for c in 0..3 {
        vectors[c].push(value[c]);
    }
}
pub fn measure_portrait_statistics(
    source: StatisticsSource<'_>,
    face: Option<StatisticsMask<'_>>,
    semantics: Option<StatisticsMask<'_>>,
    key: StatisticsKey,
) -> Result<Option<PortraitStatistics>> {
    key.validate()?;
    ensure!(
        source.origin.amount()?.to_bits() == key.denoise_bits,
        "portrait statistics source blend provenance mismatch"
    );
    let [w, h] = source.pixels.extent;
    ensure!(
        w > 0 && h > 0 && w.max(h) <= 512,
        "portrait statistics require original <=512 linear source mip"
    );
    let n = (w * h) as usize;
    match &source.pixels.pixels {
        SkinMeanPixels::LinearF32(p) => {
            ensure!(p.len() == n, "portrait statistics source count mismatch")
        }
        SkinMeanPixels::EncodedF16 { rgba, .. } => ensure!(
            rgba.len() == n * 8,
            "portrait statistics f16 source count mismatch"
        ),
    }
    if let Some(m) = face {
        validate_mask(m, FACE_MASK_CHANNELS as u32)?;
        ensure!(
            key.mask_revision > 0,
            "portrait statistics unrevisioned face mask"
        );
    } else {
        ensure!(
            key.mask_revision == 0,
            "portrait statistics face data missing for its revision"
        );
    }
    let bank = if let Some(m) = semantics {
        let [mw, mh] = m.extent;
        let bank = Bank::new(m.bytes, mw as usize, mh as usize)
            .ok_or_else(|| anyhow::anyhow!("invalid portrait semantic bank"))?;
        ensure!(
            mw.max(mh) <= MAX_SOURCE_DIMENSION
                && m.channels == bank.channels()
                && key.semantic_revision > 0,
            "portrait statistics invalid semantic mask metadata or revision"
        );
        Some((m, bank))
    } else {
        ensure!(
            key.semantic_revision == 0,
            "portrait statistics semantic data missing for its revision"
        );
        None
    };
    let semantic_layout = bank.map(|(m, b)| {
        (
            m.extent,
            m.bytes.len().div_ceil(4) as u64 * 4,
            b.slots() as u32,
        )
    });
    if face.is_none() && semantics.is_none() {
        return Ok(None);
    }
    let face = face.filter(|m| m.extent[0] > 1 || m.extent[1] > 1);
    // The global mask already includes the SDK's selection and protection.
    // A semantic page may refine attribution only on the same source grid.
    let owner_bank = bank
        .filter(|(m, _)| key.active_face < 0 && face.is_some_and(|f| f.extent == m.extent))
        .map(|(_, bank)| bank);
    let mut owners = SkinOwners::default();
    // Reuse one median workspace across owners, even for overlapping source ROIs.
    let mut samples = Samples::default();
    let mut counts = [[0; 2]; PERSON_SLOTS + 1];
    let mut face_medians = [None; PERSON_SLOTS + 1];
    let mut body_medians = [None; PERSON_SLOTS + 1];
    let mut finish = |i: usize, group: &mut Samples| {
        counts[i] = [group.face[0].len() as u32, group.body[0].len() as u32];
        if counts[i][0] >= 16 {
            face_medians[i] = Some(std::array::from_fn::<_, 3, _>(|c| {
                median(&mut group.face[c])
            }));
        }
        if counts[i][1] >= 16 {
            body_medians[i] = Some(std::array::from_fn::<_, 3, _>(|c| {
                median(&mut group.body[c])
            }));
        }
        for values in group.face.iter_mut().chain(&mut group.body) {
            values.clear();
        }
    };
    let mut source_samples = Vec::with_capacity(if bank.is_some() { n } else { 0 });
    let mut mean_sum = 0f64;
    let mut eligible = 0u32;
    for y in 0..h {
        let ny = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let nx = (x as f32 + 0.5) / w as f32;
            let index = (y * w + x) as usize;
            let rgb = match &source.pixels.pixels {
                SkinMeanPixels::LinearF32(p) => [p[index][0], p[index][1], p[index][2]],
                SkinMeanPixels::EncodedF16 { rgba, encoding } => std::array::from_fn(|c| {
                    let o = index * 8 + c * 2;
                    let v = half::f16::from_bits(u16::from_le_bytes(
                        rgba[o..o + 2].try_into().unwrap(),
                    ))
                    .to_f32();
                    if *encoding == SourceEncoding::GammaSrgb {
                        srgb_to_unit_linear(v)
                    } else {
                        v
                    }
                }),
            };
            let mut pixel_lab = None;
            if let Some(mask) = face {
                let mask_pixel = at(mask, nx, ny);
                let i = mask_pixel * FACE_MASK_CHANNELS;
                let f = mask.bytes[i + FaceMaskChannel::FaceSkinAndNeck.as_usize()] as f32
                    * (1.0f32 / 255.);
                let protection =
                    mask.bytes[i + FaceMaskChannel::Protection.as_usize()] as f32 * (1.0f32 / 255.);
                let b =
                    mask.bytes[i + FaceMaskChannel::BodySkin.as_usize()] as f32 * (1.0f32 / 255.);
                let fw = f * (1. - protection);
                let bw = b * (1. - protection);
                if fw.max(bw) > 0.5 {
                    let [r, g, b] = rgb.map(|v| linear_to_unit_srgb(v) * 255.);
                    let value = f64::from(r.max(g).max(b));
                    mean_sum += value;
                    eligible += 1;
                    if let Some(bank) = owner_bank {
                        owners.add(bank, mask_pixel, value);
                    }
                    let lab = linear_rgb_to_lab(rgb);
                    pixel_lab = Some(lab);
                    add(&mut samples, fw > 0.5, lab);
                }
            }
            if let Some((m, _)) = bank {
                source_samples.push((at(m, nx, ny), rgb, pixel_lab));
            }
        }
    }
    finish(PERSON_SLOTS, &mut samples);
    if let Some((_, bank)) = bank {
        for person in 0..bank.slots() {
            for (pixel, rgb, lab) in &mut source_samples {
                let slot = bank.slot(*pixel, person);
                let f = slot[LocalToneSemantic::FaceSkin.as_usize()];
                let b = body_unification_coverage(
                    slot[LocalToneSemantic::BodySkin.as_usize()],
                    slot[LocalToneSemantic::NeckSkin.as_usize()],
                );
                if f <= 127 && b <= 127 {
                    continue;
                }
                if FACE_PROTECTION
                    .into_iter()
                    .any(|sem| slot[sem.as_usize()] >= 64)
                {
                    continue;
                }
                add(
                    &mut samples,
                    f > 127,
                    *lab.get_or_insert_with(|| linear_rgb_to_lab(*rgb)),
                );
            }
            finish(person, &mut samples);
        }
    }
    let mut deltas = [[0.; 4]; PERSON_SLOTS + 1];
    for i in 0..PERSON_SLOTS + 1 {
        if let (Some(f), Some(b)) = (
            face_medians[i].or(face_medians[PERSON_SLOTS]),
            body_medians[i],
        ) {
            deltas[i] = [
                ((f[0] - b[0]) * 0.72).clamp(-14.12, 14.12),
                ((f[1] - b[1]) * 0.85).clamp(-18., 18.),
                ((f[2] - b[2]) * 0.85).clamp(-22., 22.),
                1.,
            ];
        }
    }
    let is_grey = is_grey_source_mip(&source.pixels);
    let mut mean = SkinToneStats::from_samples(mean_sum, eligible, is_grey)?;
    mean.owner_means = owners.means(mean.mean_luma());
    Ok(Some(PortraitStatistics {
        key,
        mean,
        deltas,
        counts,
        semantic_layout,
        eligible_skin_samples: eligible,
        has_semantics: semantics.is_some(),
    }))
}
