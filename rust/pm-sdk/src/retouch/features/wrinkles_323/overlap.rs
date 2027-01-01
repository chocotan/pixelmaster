//! Aligned selector support for the shared signed wrinkle correction.
use super::{
    partition::{build_anatomical_pou_1024, cheek_evidence, glabella_share, refine_zone_ownership},
    selectors::Selectors,
    Wrinkle323Zone, POU_IDX_CZW, POU_IDX_FLW_L, POU_IDX_FLW_R, POU_IDX_LJW, POU_IDX_MOW,
    POU_IDX_TTW, POU_ZONE_COUNT,
};
use anyhow::{ensure, Result};
use pm_ai::wrinkles_323::{WRINKLES_323_PIXELS, WRINKLES_323_SIDE};
use rayon::prelude::*;
use std::ops::Range;

/// Keep the exact f32 samples between each row's first and last nonzero values.
/// The two fold halves have disjoint column ranges and share one selector pass.
struct Span {
    start: usize,
    len: usize,
}

#[derive(Default)]
struct Plane {
    spans: Vec<Span>,
    samples: Box<[f32]>,
}

impl Plane {
    fn crop(field: &[f32], columns: Range<usize>) -> Self {
        let mut spans = Vec::new();
        let mut samples = Vec::new();
        for (y, row) in field.chunks_exact(WRINKLES_323_SIDE).enumerate() {
            let values = &row[columns.clone()];
            let Some(left) = values.iter().position(|&v| v != 0.0) else {
                continue;
            };
            let right = values.iter().rposition(|&v| v != 0.0).unwrap_or(left);
            spans.push(Span {
                start: y * WRINKLES_323_SIDE + columns.start + left,
                len: right + 1 - left,
            });
            samples.extend_from_slice(&values[left..=right]);
        }
        Self {
            spans,
            samples: samples.into_boxed_slice(),
        }
    }

    fn merge(&self, output: &mut [f32], gain: f32) {
        if gain == 0.0 {
            return;
        }
        let mut source = &self.samples[..];
        for &Span { start, len } in &self.spans {
            let (values, rest) = source.split_at(len);
            source = rest;
            for (dst, &value) in output[start..start + len].iter_mut().zip(values) {
                *dst = dst.max(gain * value);
            }
        }
    }
}

pub(super) struct SoftMasks {
    fields: [Plane; POU_ZONE_COUNT],
    organ_allow: Vec<f32>,
}

/// The deployed model can put a cheek line wholly in the fold response and
/// divide one forehead line between the two upper-face heads. Use the existing
/// anatomical corridors to reconcile those competing responses before gating.
/// Only geometry is relative to its strongest neighbour. A tied boundary
/// gives both controls full access, and weak model evidence stays weak.
fn supported_fields(inputs: &Selectors<'_>) -> ([Vec<f32>; POU_ZONE_COUNT], Vec<f32>) {
    let (mut support, organ_allow) = build_anatomical_pou_1024(inputs.points);
    let mut raw = std::array::from_fn::<_, POU_ZONE_COUNT, _>(|_| Vec::new());
    for &zone in Wrinkle323Zone::ALL {
        raw[zone.mask_indices().0] = inputs.select(zone);
    }
    let glabella = glabella_share(&inputs.pixels, &raw[POU_IDX_TTW], &raw[POU_IDX_CZW]);
    let cheek = cheek_evidence(inputs);
    for (i, &confidence) in cheek.iter().enumerate() {
        if support[POU_IDX_LJW][i] > 0.1 {
            raw[POU_IDX_LJW][i] = raw[POU_IDX_LJW][i].max(confidence * inputs.gate[i]);
        }
    }
    refine_zone_ownership(
        &mut support,
        &inputs.pixels,
        &glabella,
        &raw[POU_IDX_FLW_L],
        inputs.gate,
    );
    // Build one continuous fold corridor. Its left/right split uses the
    // aligned ten-point column below, independently of the contour midline.
    let right = std::mem::take(&mut support[POU_IDX_FLW_R]);
    for (left, right) in support[POU_IDX_FLW_L].iter_mut().zip(right) {
        *left += right;
    }
    let mut strongest = vec![0.0_f32; WRINKLES_323_PIXELS];
    for plane in &support {
        for (peak, &weight) in strongest.iter_mut().zip(plane) {
            *peak = peak.max(weight);
        }
    }
    for i in 0..WRINKLES_323_PIXELS {
        let upper = raw[POU_IDX_TTW][i].max(raw[POU_IDX_CZW][i]);
        let lateral = raw[POU_IDX_FLW_L][i]
            .max(raw[POU_IDX_LJW][i])
            .max(raw[POU_IDX_MOW][i]);
        for index in [POU_IDX_TTW, POU_IDX_CZW] {
            raw[index][i] = upper;
        }
        for index in [POU_IDX_FLW_L, POU_IDX_LJW, POU_IDX_MOW] {
            raw[index][i] = lateral;
        }
    }
    for (selector, corridor) in raw.iter_mut().zip(support) {
        for ((value, weight), &peak) in selector.iter_mut().zip(corridor).zip(&strongest) {
            *value *= (weight / peak.max(f32::EPSILON)).clamp(0., 1.);
        }
    }
    (raw, organ_allow)
}

impl SoftMasks {
    pub fn build(inputs: &Selectors<'_>) -> Result<Self> {
        // Work in aligned image coordinates. Each point is scaled before
        // taking the mean, with truncation only at the final column.
        const FOLD_MIDLINE: [usize; 10] = [54, 55, 56, 57, 58, 98, 104, 89, 107, 108];
        let split = (FOLD_MIDLINE
            .iter()
            .map(|&i| inputs.points[i][0] / 1.5)
            .sum::<f32>()
            / FOLD_MIDLINE.len() as f32)
            .trunc();
        ensure!(
            split > 0.0 && split < WRINKLES_323_SIDE as f32,
            "WrinklesMain323 fold boundary outside aligned image"
        );
        let split = split as usize;
        let (mut selectors, organ_allow) = supported_fields(inputs);
        let mut fields = std::array::from_fn(|_| Plane::default());
        for &zone in Wrinkle323Zone::ALL {
            let (index, other) = zone.mask_indices();
            let selector = std::mem::take(&mut selectors[index]);
            if let Some(right) = other {
                fields[index] = Plane::crop(&selector, 0..split);
                fields[right] = Plane::crop(&selector, split..WRINKLES_323_SIDE);
            } else {
                fields[index] = Plane::crop(&selector, 0..WRINKLES_323_SIDE);
            }
        }
        Ok(Self {
            fields,
            organ_allow,
        })
    }

    pub fn bytes(&self) -> u64 {
        let mut bytes = std::mem::size_of_val(self.organ_allow.as_slice());
        for field in &self.fields {
            bytes += std::mem::size_of_val(field.samples.as_ref())
                + field.spans.capacity() * std::mem::size_of::<Span>();
        }
        bytes as u64
    }

    /// All selectors already include the network gate. Apply the common
    /// anatomical guard and the existing u16 mask conversion once after max.
    pub fn combined(&self, gains: &[f32; POU_ZONE_COUNT]) -> Vec<u16> {
        let mut mask = vec![0.0; WRINKLES_323_PIXELS];
        for (field, &gain) in self.fields.iter().zip(gains) {
            field.merge(&mut mask, gain);
        }
        mask.into_par_iter()
            .zip(&self.organ_allow)
            .map(|(m, &allow)| ((m * allow).clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect()
    }
}
