//! Hair gloss uses a rectangular per-person crop and a signed brightness
//! correction. The deployed endpoint returns the already masked RGB result.

use super::{
    hair_bounds::{hair_bounds, protect_occlusion, union},
    resize::resize_u8,
    Context, MaskMode, Roi,
};
use pm_ai::body_parser::{FineSemantic, LocalToneSemantic as Sem};

const GRID: usize = 1024;
const EDGE: usize = 512;

#[derive(Default)]
pub(super) struct HairGloss {
    rois: Vec<Roi>,
    masks: Vec<Guide>,
}

struct Guide {
    source: [f64; 4],
    bytes: Vec<u8>,
}

impl Context {
    // A parser may label veils, hands, clips or an intervening object as
    // hair as well. Keep a separate support map for these overlaps. Its
    // two-pixel margin covers resampling back to the original picture.
    fn hair_gloss_support(&self, slot: usize, face: Option<[f32; 4]>) -> Vec<u8> {
        let a = &self.analysis;
        let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
        let mut support = vec![0; w * h];
        let [l, t, r, b] = self.slots[slot].rect;
        for y in t..b {
            for x in l..r {
                let i = y * w + x;
                let px = self.slot_pixel(i, slot);
                if px[Sem::WholePerson as usize] < 128
                    || px[Sem::Hair as usize] == 0
                    || [Sem::AllSkin, Sem::AllFace, Sem::Clothes]
                        .iter()
                        .any(|&sem| px[sem as usize] >= 128)
                    || a.hat_mask
                        .as_ref()
                        .is_some_and(|m| m.get(i).is_some_and(|&v| v >= 128))
                {
                    continue;
                }
                if let Some(fine) = &a.fine_masks[slot] {
                    if [
                        FineSemantic::LeftHand,
                        FineSemantic::RightHand,
                        FineSemantic::EyeGlasses,
                    ]
                    .iter()
                    .any(|&part| fine.sample(x as u32, y as u32, part) >= 128)
                    {
                        continue;
                    }
                }
                support[i] = 255;
            }
        }
        if let (Some(bank), Some([x, y, r, b])) = (a.bank(), face) {
            let sx = w as f32 / a.source_width as f32;
            let sy = h as f32 / a.source_height as f32;
            let (l, t) = ((x * sx) as usize, (y * sy) as usize);
            protect_occlusion(
                bank,
                &mut support,
                w,
                [
                    l,
                    t,
                    l + ((r - x) * sx) as usize,
                    t + ((b - y) * sy) as usize,
                ],
            );
        }
        crate::masks::hlf::erode_rect_5x5(&support, w, h)
    }

    fn hair_gloss_inputs(&self) -> &HairGloss {
        self.hair_gloss.get_or_init(|| {
            let mut inputs = HairGloss::default();
            let a = &self.analysis;
            let (pw, ph) = (a.proxy_width as usize, a.proxy_height as usize);
            let (sw, sh) = (a.source_width as usize, a.source_height as usize);
            if pw == 0 || ph == 0 || sw == 0 || sh == 0 {
                return inputs;
            }
            let (sx, sy) = (GRID as f32 / sw as f32, GRID as f32 / sh as f32);
            for slot in 0..self.slot_count() {
                let id = self.slot_faces[slot];
                let [l, t, r, b] = self.slots[slot].rect;
                if !self.face_selected(id) || r <= l || b <= t || self.raw_bounds[slot][3][2] == 0 {
                    continue;
                }
                // Resize independently before the byte AND. The parser already
                // partitions the hair channel by owner.
                let plane = |kind: Sem| {
                    let mut raw = vec![0; pw * ph];
                    for y in t..b {
                        for x in l..r {
                            raw[y * pw + x] = self.slot_pixel(y * pw + x, slot)[kind as usize];
                        }
                    }
                    resize_u8::<1>(&raw, pw, ph, GRID, GRID)
                };
                let mut mask = plane(Sem::Hair);
                for (m, p) in mask.iter_mut().zip(plane(Sem::WholePerson)) {
                    *m &= p;
                }
                if !mask.iter().any(|&v| v > 0) {
                    continue;
                }
                let face_box = a
                    .context
                    .faces
                    .get(id as usize)
                    .filter(|_| {
                        self.slot_faces[..self.slot_count()]
                            .iter()
                            .filter(|&&v| v == id)
                            .count()
                            == 1
                    })
                    .map(|f| f.bbox);
                let face = face_box.and_then(|[x, y, r, b]| {
                    let (l, t) = ((x * sx) as usize, (y * sy) as usize);
                    let (w, h) = (((r - x) * sx) as usize, ((b - y) * sy) as usize);
                    (w > 0 && h > 0 && l < GRID && t < GRID).then_some([
                        l,
                        t,
                        l + w.min(GRID),
                        t + h.min(GRID),
                    ])
                });
                let hair = hair_bounds(&mask, GRID, GRID);
                let Some([l, t, r, b]) = hair.into_iter().chain(face).reduce(union) else {
                    continue;
                };
                let Some(frame) = self.project_hair_crop([l, t, r, b], [GRID, GRID]) else {
                    continue;
                };
                let [mx, my, mw, mh] = frame.mask_xywh;
                let (source, rect) = (frame.source, frame.rect);
                let support = self.hair_gloss_support(slot, face_box);
                let support = resize_u8::<1>(&support, pw, ph, GRID, GRID);
                let mut crop = Vec::with_capacity(mw * mh);
                for v in my..my + mh {
                    for i in v * GRID + mx..v * GRID + mx + mw {
                        crop.push(if support[i] == 255 { mask[i] } else { 0 });
                    }
                }
                inputs.rois.push(Roi {
                    rect,
                    slot,
                    semantic: Sem::Hair as usize,
                    iris: false,
                    mode: MaskMode::HairGloss,
                });
                inputs.masks.push(Guide {
                    source,
                    bytes: resize_u8::<1>(&crop, mw, mh, EDGE, EDGE),
                });
            }
            inputs
        })
    }

    pub(super) fn hair_gloss_rois(&self) -> &[Roi] {
        &self.hair_gloss_inputs().rois
    }

    pub(super) fn hair_gloss_mask(
        &self,
        roi: Roi,
        rect: [u32; 4],
        edge: usize,
    ) -> anyhow::Result<Vec<f32>> {
        use crate::retouch::dsp::bilinear;
        use rayon::prelude::*;
        let inputs = self.hair_gloss_inputs();
        let i = inputs
            .rois
            .iter()
            .position(|r| r.slot == roi.slot)
            .ok_or_else(|| anyhow::anyhow!("missing per-person hair gloss mask"))?;
        let guide = &inputs.masks[i];
        let [x0, y0, x1, y1] = guide.source;
        let [l, t, r, b] = rect;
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
                    if u < x0 || v < y0 || u >= x1 || v >= y1 {
                        continue;
                    }
                    let sample = bilinear(
                        (u - x0) / (x1 - x0) * EDGE as f64 - 0.5,
                        (v - y0) / (y1 - y0) * EDGE as f64 - 0.5,
                        EDGE,
                        EDGE,
                        |a, b| guide.bytes[b * EDGE + a] as f32,
                    );
                    *m = sample.round() / 255.;
                }
            });
        Ok(mask)
    }
}

/// Each deployed channel represents clamp(source + one signed increment).
/// A clipped channel can only lose magnitude. Recover the largest surviving
/// increment before resampling and let the native destination clip once.
pub(super) fn restore_luma(delta: &mut [f32]) {
    for rgb in delta.chunks_exact_mut(3) {
        let mut d = rgb[0];
        for &x in &rgb[1..] {
            if x.abs() > d.abs() {
                d = x;
            }
        }
        rgb.fill(d);
    }
}
