//! Prepare the per-person gray-hair crop and the separate dark-tail histogram.
//! The installed model consumes a 512² RGBM crop and returns a composited RGB image.
use super::{
    hair_bounds::{hair_bounds, union},
    resize::resize_u8,
    Context, MaskMode, Roi,
};
use crate::retouch::dsp::{bilinear, dilate_blur_2d};
use anyhow::{Context as _, Result};
use pm_ai::body_parser::{FineSemantic, LocalToneSemantic as Sem};
use rayon::prelude::*;

pub(super) const HIST: usize = 128;
const EDGE: usize = 512;

#[derive(Default)]
pub(super) struct HairGray {
    rois: Vec<Roi>,
    guides: Vec<Guide>,
}

struct Guide {
    source: [f64; 4],
    hair: Vec<u8>,
    support: Vec<u8>,
}

impl Guide {
    fn sample(&self, [x, y]: [f64; 2], grid: &[u8], edge: usize) -> f32 {
        let [l, t, r, b] = self.source;
        if x < l || y < t || x >= r || y >= b {
            return 0.;
        }
        bilinear(
            (x - l) / (r - l) * edge as f64 - 0.5,
            (y - t) / (b - t) * edge as f64 - 0.5,
            edge,
            edge,
            |u, v| grid[v * edge + u] as f32,
        )
    }
}

impl Context {
    fn gray_inputs(&self) -> &HairGray {
        self.hair_gray.get_or_init(|| {
            let mut inputs = HairGray::default();
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
            let (sw, sh) = (a.source_width as usize, a.source_height as usize);
            if pw == 0 || ph == 0 || sw == 0 || sh == 0 {
                return inputs;
            }
            let (sx, sy) = (pw as f32 / sw as f32, ph as f32 / sh as f32);
            let faces = &a.context.faces;
            let mapped = &self.slot_faces[..self.slot_count()];
            let paired = faces.len()
                == mapped
                    .iter()
                    .filter(|&&id| faces.get(id as usize).is_some())
                    .count();
            for (slot, &id) in mapped.iter().enumerate() {
                // No faces: only the first person mask participates. With faces,
                // ignore unassigned poses instead of applying a second recolor.
                let face = faces.get(id as usize);
                let mapped = if faces.is_empty() {
                    slot == 0
                } else {
                    face.is_some()
                };
                if !self.face_selected(id) || !mapped {
                    continue;
                }
                let [x0, y0, x1, y1] = self.slots[slot].rect;
                if x0 >= x1 || y0 >= y1 || self.raw_bounds[slot][3][2] == 0 {
                    continue;
                }
                // A partial face behind another subject can inherit foreground
                // bangs from the face parser. Check the independent body owner
                // only when there are competing faces and an owner map exists.
                let ownership = if faces.len() > 1 {
                    a.fine_masks.body_hair_owner(slot)
                } else {
                    None
                };
                let mut mask = vec![0; pw * ph];
                for y in y0..y1 {
                    for x in x0..x1 {
                        let p = self.slot_pixel(y * pw + x, slot);
                        let mut m = p[Sem::Hair as usize] & p[Sem::WholePerson as usize];
                        if let Some(owner) = ownership.filter(|_| m > 0) {
                            let [l, t, r, b] = owner.rect;
                            if (l..r).contains(&(x as u32)) && (t..b).contains(&(y as u32)) {
                                m = m.min(owner.sample(
                                    x as u32,
                                    y as u32,
                                    FineSemantic::BodyHairOwner,
                                ));
                            }
                        }
                        mask[y * pw + x] = m;
                    }
                }
                if !mask.iter().any(|&m| m != 0) {
                    continue;
                }
                let face = face.filter(|_| paired).and_then(|f| {
                    let [x, y, r, b] = f.bbox;
                    let (l, t) = ((x * sx) as usize, (y * sy) as usize);
                    let right = l.saturating_add(((r - x) * sx) as usize).min(pw);
                    let bottom = t.saturating_add(((b - y) * sy) as usize).min(ph);
                    (l < right && t < bottom).then_some([l, t, right, bottom])
                });
                // Filter only the bounds. Keep the soft, unfiltered per-person mask.
                let Some(bounds) = hair_bounds(&mask, pw, ph)
                    .into_iter()
                    .chain(face)
                    .reduce(union)
                else {
                    continue;
                };
                let Some(frame) = self.project_hair_crop(bounds, [pw, ph]) else {
                    continue;
                };
                let [mx, my, mw, mh] = frame.mask_xywh;
                let (source, rect) = (frame.source, frame.rect);
                let mut crop = Vec::with_capacity(mw * mh);
                for v in my..my + mh {
                    crop.extend_from_slice(&mask[v * pw + mx..v * pw + mx + mw]);
                }
                let hair = resize_u8::<1>(&crop, mw, mh, EDGE, EDGE);
                // The face rectangle may affect the decision and framing only.
                if let Some([l, t, r, b]) = face {
                    let x0 = l.saturating_sub(mx).min(mw);
                    let x1 = r.saturating_sub(mx).min(mw);
                    for j in t.max(my)..b.min(my + mh) {
                        let row = (j - my) * mw;
                        crop[row + x0..row + x1].fill(255);
                    }
                }
                let support = resize_u8::<1>(&crop, mw, mh, HIST, HIST);
                inputs.rois.push(Roi {
                    rect,
                    slot,
                    semantic: Sem::Hair as usize,
                    iris: false,
                    mode: MaskMode::HairGray,
                });
                inputs.guides.push(Guide {
                    source,
                    hair,
                    support,
                });
            }
            inputs
        })
    }

    pub(super) fn hair_gray_rois(&self) -> &[Roi] {
        &self.gray_inputs().rois
    }

    fn gray_guide(&self, slot: usize) -> Result<&Guide> {
        let inputs = self.gray_inputs();
        let i = inputs
            .rois
            .iter()
            .position(|r| r.slot == slot)
            .context("missing gray hair guide")?;
        Ok(&inputs.guides[i])
    }

    pub(super) fn hair_gray_bypass(
        &self,
        slot: usize,
        [l, t, r, b]: [u32; 4],
        rgb: &[f32],
    ) -> Result<bool> {
        let guide = self.gray_guide(slot)?;
        let mut dark = 0usize;
        let mut n = 0usize;
        for (i, p) in rgb.chunks_exact(3).enumerate() {
            let x = f64::from(l + self.origin[0])
                + ((i % HIST) as f64 + 0.5) * f64::from(r - l) / HIST as f64
                - 0.5;
            let y = f64::from(t + self.origin[1])
                + ((i / HIST) as f64 + 0.5) * f64::from(b - t) / HIST as f64
                - 0.5;
            if guide
                .sample(self.output_to_warped_source(x, y), &guide.support, HIST)
                .round()
                == 0.
            {
                continue;
            }
            let [r, g, b] =
                [0, 1, 2].map(|c| (255. * p[c]).round_ties_even().clamp(0., 255.) as u32);
            // BGR2GRAY on unswapped RGB bytes. The 3% bin is >=93 iff
            // the cumulative count through bin 92 does not reach the rank.
            let gray = (3735 * r + 19235 * g + 9798 * b + 16384) >> 15;
            dark += usize::from(gray < 93);
            n += 1;
        }
        Ok(dark < (0.03 * n as f32).round() as usize)
    }

    pub(super) fn hair_gray_mask(
        &self,
        roi: Roi,
        [l, t, r, b]: [u32; 4],
        edge: usize,
    ) -> Result<Vec<f32>> {
        let guide = self.gray_guide(roi.slot)?;
        let sx = f64::from(r - l) / edge as f64;
        let sy = f64::from(b - t) / edge as f64;
        let mut hair = vec![0.; edge * edge];
        let mut excluded = vec![0.; edge * edge];
        hair.par_chunks_exact_mut(edge)
            .zip(excluded.par_chunks_exact_mut(edge))
            .enumerate()
            .for_each(|(y, (row, veto))| {
                let py = f64::from(t + self.origin[1]) + (y as f64 + 0.5) * sy - 0.5;
                for (x, m) in row.iter_mut().enumerate() {
                    let px = f64::from(l + self.origin[0]) + (x as f64 + 0.5) * sx - 0.5;
                    *m = guide
                        .sample(self.output_to_warped_source(px, py), &guide.hair, EDGE)
                        .round()
                        / 255.;
                    let p = self.semantic_point(px, py);
                    let hat = self.analysis.hat_mask.as_deref().map_or(0., |plane| {
                        p.face_occlusion(
                            &|i| f32::from(plane.get(i).copied().unwrap_or_default()) / 255.,
                            [0.; 2],
                        )
                    });
                    let at = |sem: Sem| p.mask(roi.slot, sem as usize);
                    let fine = |sem| p.fine_mask(roi.slot, sem);
                    veto[x] = p
                        .protection(roi.slot)
                        .max(hat)
                        .max(at(Sem::AllSkin))
                        .max(at(Sem::Clothes))
                        .max(fine(FineSemantic::EyeGlasses))
                        .max(fine(FineSemantic::LeftHand))
                        .max(fine(FineSemantic::RightHand))
                        .max(p.others(roi.slot));
                }
            });
        // The deployed endpoint was trained with a 5x5 max/box guard. It
        // already applies the resulting soft mask, so do not blend it twice.
        let guard = dilate_blur_2d(&excluded, edge, 2, 2);
        for (m, g) in hair.iter_mut().zip(guard) {
            *m *= (1. - 1.35 * g).max(0.);
            if *m < 1. / 255. {
                *m = 0.
            }
        }
        Ok(hair)
    }
}
