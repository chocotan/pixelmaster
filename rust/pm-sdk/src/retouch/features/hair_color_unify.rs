//! Both color endpoints already apply soft hair support to the affine field.
//! Exclude competing materials from the result, leaving the RGBM input intact.
use super::{
    hair_bounds::{hair_bounds, union},
    resize::resize_u8,
    Context, MaskMode, Roi,
};
use crate::retouch::dsp::{bilinear, smoothstep};
use crate::retouch::guards::{face_landmarks_in_roi, rasterize_eyelash_rim_protection};
use anyhow::{Context as _, Result};
use pm_ai::body_parser::{FineSemantic, LocalToneSemantic as Sem};
use rayon::prelude::*;

const EDGE: usize = 512;

#[derive(Default)]
pub(super) struct HairColor {
    rois: Vec<Roi>,
    guides: Vec<Guide>,
}

struct Guide {
    source: [f64; 4],
    bytes: Vec<u8>,
}

impl Context {
    fn hair_color_inputs(&self) -> &HairColor {
        self.hair_color.get_or_init(|| {
            let mut inputs = HairColor::default();
            let a = &self.analysis;
            let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
            if w == 0 || h == 0 || a.source_width == 0 || a.source_height == 0 {
                return inputs;
            }
            let sx = w as f32 / a.source_width as f32;
            let sy = h as f32 / a.source_height as f32;
            let ids = &self.slot_faces[..self.slot_count()];
            let faces = &a.context.faces;
            let paired = ids
                .iter()
                .filter(|&&id| faces.get(id as usize).is_some())
                .count()
                == faces.len();
            for (slot, &id) in ids.iter().enumerate() {
                if !self.face_selected(id) || self.raw_bounds[slot][3][2] == 0 {
                    continue;
                }
                let [x0, y0, x1, y1] = self.slots[slot].rect;
                // The merged face parser can label foreground props as hair.
                // A body-owned guide is available only on newer, non-face-only slots.
                let owner = a.fine_masks.body_hair_owner(slot);
                let mut raw = vec![0u8; w * h];
                for y in y0..y1 {
                    for x in x0..x1 {
                        let i = y * w + x;
                        let p = self.slot_pixel(i, slot);
                        let mut m = p[Sem::Hair as usize] & p[Sem::WholePerson as usize];
                        if let Some(fine) = owner {
                            let [l, t, r, b] = fine.rect;
                            if m > 0 && (l..r).contains(&(x as u32)) && (t..b).contains(&(y as u32))
                            {
                                m = m.min(fine.sample(
                                    x as u32,
                                    y as u32,
                                    FineSemantic::BodyHairOwner,
                                ));
                            }
                        }
                        raw[i] = m;
                    }
                }
                if !raw.iter().any(|&m| m > 0) {
                    continue;
                }
                // Only the contour search sees a threshold. Neither its filled
                // components nor the face rectangle should replace the soft guide.
                let binary: Vec<_> = raw.iter().map(|&v| if v > 20 { 255 } else { 0 }).collect();
                let face = faces.get(id as usize).filter(|_| paired).and_then(|f| {
                    let [l, t, r, b] = f.bbox;
                    let (x, y) = ((l * sx) as usize, (t * sy) as usize);
                    let u = x.saturating_add(((r - l) * sx) as usize).min(w);
                    let v = y.saturating_add(((b - t) * sy) as usize).min(h);
                    (x < u && y < v).then_some([x, y, u, v])
                });
                let Some(bounds) = hair_bounds(&binary, w, h)
                    .into_iter()
                    .chain(face)
                    .reduce(union)
                else {
                    continue;
                };
                let [l, t, r, b] = bounds;
                let pad = ((r - l) as f32 * 0.2) as usize;
                if (r - l + pad + l.min(pad)).min(w) <= 19
                    || (b - t + pad + t.min(pad)).min(h) <= 19
                {
                    continue;
                }
                let Some(frame) = self.project_hair_crop(bounds, [w, h]) else {
                    continue;
                };
                let [x, y, cw, ch] = frame.mask_xywh;
                let mut crop = Vec::with_capacity(cw * ch);
                for row in y..y + ch {
                    crop.extend_from_slice(&raw[row * w + x..row * w + x + cw]);
                }
                inputs.rois.push(Roi {
                    rect: frame.rect,
                    slot,
                    semantic: Sem::Hair as usize,
                    iris: false,
                    mode: MaskMode::HairColorUnify,
                });
                inputs.guides.push(Guide {
                    source: frame.source,
                    bytes: resize_u8::<1>(&crop, cw, ch, EDGE, EDGE),
                });
            }
            inputs
        })
    }

    pub(super) fn hair_color_rois(&self) -> &[Roi] {
        &self.hair_color_inputs().rois
    }

    pub(super) fn hair_color_mask(
        &self,
        roi: Roi,
        [l, t, r, b]: [u32; 4],
        edge: usize,
    ) -> Result<Vec<f32>> {
        let inputs = self.hair_color_inputs();
        let idx = inputs
            .rois
            .iter()
            .position(|r| r.slot == roi.slot)
            .context("missing hair color guide")?;
        let guide = &inputs.guides[idx];
        let [x0, y0, x1, y1] = guide.source;
        let sx = f64::from(r - l) / edge as f64;
        let sy = f64::from(b - t) / edge as f64;
        let mut mask = vec![0.; edge * edge];
        mask.par_chunks_exact_mut(edge)
            .enumerate()
            .for_each(|(y, row)| {
                let py = f64::from(t + self.origin[1]) + (y as f64 + 0.5) * sy - 0.5;
                for (x, m) in row.iter_mut().enumerate() {
                    let px = f64::from(l + self.origin[0]) + (x as f64 + 0.5) * sx - 0.5;
                    let [u, v] = self.output_to_warped_source(px, py);
                    if u < x0 || u >= x1 || v < y0 || v >= y1 {
                        continue;
                    }
                    let sample = bilinear(
                        (u - x0) / (x1 - x0) * EDGE as f64 - 0.5,
                        (v - y0) / (y1 - y0) * EDGE as f64 - 0.5,
                        EDGE,
                        EDGE,
                        |i, j| f32::from(guide.bytes[j * EDGE + i]),
                    );
                    *m = sample.round() / 255.;
                }
            });
        Ok(mask)
    }

    pub(super) fn protect_hair_color(
        &self,
        roi: Roi,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
    ) {
        let [l, t, r, b] = rect;
        let slot = roi.slot;
        let sx = f64::from(r - l) / edge as f64;
        let sy = f64::from(b - t) / edge as f64;
        let hat = self.analysis.hat_mask.as_deref();
        // A dark upper lash crossing the fringe can score as hair in both
        // parsers. Anchor the eyelid veto in the same projected ROI.
        let lashes = face_landmarks_in_roi(self, roi, rect, edge)
            .map(|lm| rasterize_eyelash_rim_protection(&lm, edge));
        delta
            .par_chunks_exact_mut(edge * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let py = f64::from(t + self.origin[1]) + (y as f64 + 0.5) * sy - 0.5;
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    if rgb == [0.; 3] {
                        continue;
                    }
                    let px = f64::from(l + self.origin[0]) + (x as f64 + 0.5) * sx - 0.5;
                    let point = self.semantic_point(px, py);
                    let mask = |s: Sem| point.mask(slot, s as usize);
                    let mut veto = point
                        .protection(slot)
                        .max(lashes.as_ref().map_or(0., |m| m[y * edge + x]))
                        .max(point.others(slot))
                        .max(1. - mask(Sem::WholePerson))
                        .max(mask(Sem::AllSkin))
                        .max(mask(Sem::Clothes));
                    if let Some(hat) = hat {
                        veto = veto.max(point.face_occlusion(
                            &|i| f32::from(hat.get(i).copied().unwrap_or_default()) / 255.,
                            [0.; 2],
                        ));
                    }
                    for part in [
                        FineSemantic::EyeGlasses,
                        FineSemantic::LeftHand,
                        FineSemantic::RightHand,
                    ] {
                        veto = veto.max(point.fine_mask(slot, part));
                    }
                    let keep = 1. - smoothstep(0.25, 0.5, veto);
                    for c in rgb {
                        *c *= keep;
                    }
                }
            });
    }
}
