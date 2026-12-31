use super::{
    bilinear, quantize, LocalToneSemantic, PersonCrop, BankWriter,
};
use anyhow::Result;
use std::collections::VecDeque;

type Tap = (usize, usize, f32);
const BODY_SKIN: usize = LocalToneSemantic::BodySkin as usize;
const ALL_SKIN: usize = LocalToneSemantic::AllSkin as usize;
const CLOTHES: usize = LocalToneSemantic::Clothes as usize;
const HAIR: usize = LocalToneSemantic::Hair as usize;
const PERSON: usize = LocalToneSemantic::WholePerson as usize;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ClippedEdges {
    pub left: bool,
    pub top: bool,
    pub right: bool,
    pub bottom: bool,
}

impl ClippedEdges {
    pub(super) fn include(&mut self, body: [u32; 4], garment: [u32; 4]) {
        self.left |= garment[0] < body[0];
        self.top |= garment[1] < body[1];
        self.right |= garment[2] > body[2];
        self.bottom |= garment[3] > body[3];
    }

    pub(super) fn any(self) -> bool {
        self.left || self.top || self.right || self.bottom
    }

    /// True when side or top edges clipped (requires whole-person / hair / limb growth, not only bottom garment).
    pub(super) fn has_person_clip(self) -> bool {
        self.left || self.top || self.right
    }
}

pub(super) fn expanded_rect(
    original: [u32; 4],
    crossed: ClippedEdges,
    image_w: u32,
    image_h: u32,
) -> [u32; 4] {
    let [left, top, right, bottom] = original;
    let w = right.saturating_sub(left);
    let h = bottom.saturating_sub(top);
    let expand_left = if crossed.left {
        w
    } else if crossed.bottom {
        w / 3
    } else {
        0
    };
    let expand_top = if crossed.top { h.div_ceil(3) } else { 0 };
    let expand_right = if crossed.right {
        w
    } else if crossed.bottom {
        w / 3
    } else {
        0
    };
    let expand_bottom = if crossed.bottom {
        h
    } else if crossed.left || crossed.right {
        h / 4
    } else {
        0
    };
    [
        left.saturating_sub(expand_left),
        top.saturating_sub(expand_top),
        right.saturating_add(expand_right).min(image_w),
        bottom.saturating_add(expand_bottom).min(image_h),
    ]
}

impl PersonCrop {
    pub(crate) fn foreground(&self) -> Result<Vec<super::foreground::Region>> {
        let [_, _, width, height] = self.rect;
        let [rh, rw] = self.geometry.resized_hw.map(|v| v.div_ceil(2));
        let mut mask = image::GrayImage::new(rw, rh);
        let xs = (0..rw).map(|x| self.geometry.output_axis(x, rw, self.out_width, false))
            .collect::<Result<Vec<_>>>()?;
        for row in 0..rh {
            let y = self.geometry.output_axis(row, rh, self.out_height, true)?;
            for (col, &x) in xs.iter().enumerate() {
                if self.person_coverage(x, y)? >= super::PERSON_BOX_PROB_THRESHOLD {
                    mask.put_pixel(col as u32, row, image::Luma([255]));
                }
            }
        }
        Ok(super::foreground::regions(&mask, width as f32, height as f32))
    }

    pub(super) fn component_boxes(&self) -> Result<Vec<[f32; 4]>> {
        Ok(self.foreground()?.into_iter().take(super::LOCAL_TONE_PERSON_SLOTS)
            .map(|region| region.bbox).collect())
    }

    // The four task heads are ordered differently from the local tone bank:
    // 0 = BodySkin, 1 = Clothes, 2 = Hair, 3 = Person.
    fn task_coverage(&self, task: usize, x: Tap, y: Tap) -> Result<f32> {
        let width = self.out_width as usize;
        let plane = width * self.out_height as usize;
        let value = bilinear(&self.task_logits, width, plane, task, x, y);
        self.calibration.probability(task, value)
    }

    fn person_coverage(&self, x: Tap, y: Tap) -> Result<f32> {
        self.task_coverage(3, x, y)
    }

    fn garment_coverage(&self, x: Tap, y: Tap) -> Result<f32> {
        Ok(self.task_coverage(1, x, y)?.min(self.task_coverage(3, x, y)?))
    }

    fn body_skin_coverage(&self, x: Tap, y: Tap) -> Result<f32> {
        Ok(self.task_coverage(0, x, y)?.min(self.task_coverage(3, x, y)?))
    }

    fn hair_coverage(&self, x: Tap, y: Tap) -> Result<f32> {
        Ok(self.task_coverage(2, x, y)?.min(self.task_coverage(3, x, y)?))
    }

    /// Detect when a person's garment, hair/headdress, or outstretched limbs exit the tight pose crop on
    /// top, bottom (seated dress/skirt), or left/right edges (wide ballgown, cape, extended arms).
    pub(super) fn clipped_edges(&self, image_w: u32, image_h: u32) -> Result<ClippedEdges> {
        let [left, top, right, bottom] = self.rect;
        let (w, h) = (right - left, bottom - top);
        let mut crossed = ClippedEdges::default();

        if top > 0 {
            let y = self.geometry.output_axis(0, h, self.out_height, true)?;
            let mut run = 0;
            let needed = w.div_ceil(6);
            for col in 0..w {
                let x = self.geometry.output_axis(col, w, self.out_width, false)?;
                if self.person_coverage(x, y)? >= 0.5 {
                    run += 1;
                    if run >= needed {
                        crossed.top = true;
                        break;
                    }
                } else {
                    run = 0;
                }
            }
        }

        if bottom < image_h {
            let y = self.geometry.output_axis(h - 1, h, self.out_height, true)?;
            let mut run = 0;
            let needed = w.div_ceil(4);
            for col in 0..w {
                let x = self.geometry.output_axis(col, w, self.out_width, false)?;
                if self.garment_coverage(x, y)? >= 0.5 {
                    run += 1;
                    if run >= needed {
                        crossed.bottom = true;
                        break;
                    }
                } else {
                    run = 0;
                }
            }
        }

        let side_needed = h.div_ceil(6);
        if left > 0 {
            let x = self.geometry.output_axis(0, w, self.out_width, false)?;
            let mut run = 0;
            for row in 0..h {
                let y = self.geometry.output_axis(row, h, self.out_height, true)?;
                if self.person_coverage(x, y)? >= 0.5 {
                    run += 1;
                    if run >= side_needed {
                        crossed.left = true;
                        break;
                    }
                } else {
                    run = 0;
                }
            }
        }
        if right < image_w {
            let x = self.geometry.output_axis(w - 1, w, self.out_width, false)?;
            let mut run = 0;
            for row in 0..h {
                let y = self.geometry.output_axis(row, h, self.out_height, true)?;
                if self.person_coverage(x, y)? >= 0.5 {
                    run += 1;
                    if run >= side_needed {
                        crossed.right = true;
                        break;
                    }
                } else {
                    run = 0;
                }
            }
        }

        Ok(crossed)
    }

    pub(super) fn extend_garment(
        &self,
        slot: usize,
        original: [u32; 4],
        crossed: ClippedEdges,
        stride: u32,
        ownership: Option<&super::instance_partition::OwnershipMap>,
        bank: &mut BankWriter,
        background: &mut [f32],
    ) -> Result<()> {
        let [left, top, right, bottom] = self.rect;
        let [x0, y0, x1, edge] = original;
        let has_side_clip = crossed.has_person_clip();
        let start = if has_side_clip {
            top
        } else {
            edge - (edge - y0).div_ceil(4)
        };
        let w = (right - left) as usize;
        let h = (bottom - start) as usize;
        let competing = |bank: &BankWriter, pixel| {
            let view = bank.view();
            (0..view.slots()).filter(|&s| s != slot)
                .map(|s| view.slot(pixel, s)[PERSON]).max().unwrap_or(0)
        };
        let mut pending = VecDeque::new();
        let mut candidate = vec![0u8; w * h];
        let xs = (0..right - left)
            .map(|x| self.geometry.output_axis(x, right - left, self.out_width, false))
            .collect::<Result<Vec<_>>>()?;
        let ys = (start..bottom)
            .map(|row| self.geometry.output_axis(row - top, bottom - top, self.out_height, true))
            .collect::<Result<Vec<_>>>()?;

        for (r_idx, (&y, row)) in ys.iter().zip(start..bottom).enumerate() {
            for (col, &x) in xs.iter().enumerate() {
                let px = left + col as u32;
                let pixel = (row * stride + px) as usize;
                let masks = bank.view().slot(pixel, slot);
                let other = competing(bank, pixel);
                if other >= 128 {
                    continue;
                }
                let own_w = ownership.map_or(1.0, |o| o.sample_weight(slot, px, row));
                if own_w <= 0.0 {
                    continue;
                }
                let i = r_idx * w + col;
                let cov = if has_side_clip {
                    self.person_coverage(x, y)?
                } else {
                    self.garment_coverage(x, y)?
                } * own_w;
                let alpha = quantize(cov).saturating_sub(other);
                candidate[i] = alpha;
                if alpha < 128 {
                    continue;
                }
                let on_bottom = crossed.bottom
                    && row + 1 == edge
                    && px >= x0
                    && px < x1
                    && masks[CLOTHES] >= 128;
                let on_top = crossed.top
                    && row == y0
                    && px >= x0
                    && px < x1
                    && masks[PERSON] >= 128;
                let on_left = crossed.left
                    && px == x0
                    && row >= y0
                    && row < edge
                    && masks[PERSON] >= 128;
                let on_right = crossed.right
                    && px + 1 == x1
                    && row >= y0
                    && row < edge
                    && masks[PERSON] >= 128;
                if on_bottom || on_top || on_left || on_right {
                    pending.push_back(i);
                }
            }
        }

        // Grow only from the clipped border(s). Weak pixels soften the contour but cannot bridge
        // separate people or garments. Never replace the primary skin, hair or face predictions
        // inside the original crop.
        let fade = ((x1 - x0) / 12).max(1);
        while let Some(i) = pending.pop_front() {
            let alpha = std::mem::take(&mut candidate[i]);
            if alpha == 0 {
                continue;
            }
            let (col, r_idx) = (i % w, i / w);
            let (x, y) = (left + col as u32, start + r_idx as u32);
            let pixel = (y * stride + x) as usize;
            let own_w = ownership.map_or(1.0, |o| o.sample_weight(slot, x, y));
            if own_w <= 0.0 {
                continue;
            }
            let other = competing(bank, pixel);
            let bank = bank.slot_mut(pixel, slot);
            let base = 0;
            let inside_original = x >= x0 && x < x1 && y >= y0 && y < edge;
            if inside_original {
                let garment_alpha = quantize(self.garment_coverage(xs[col], ys[r_idx])? * own_w)
                    .saturating_sub(other);
                if garment_alpha > 0 {
                    let inset = x
                        .saturating_sub(x0)
                        .min(x1.saturating_sub(x + 1))
                        .min(edge.saturating_sub(y + 1));
                    let protected = bank[base + ALL_SKIN]
                        .max(bank[base + LocalToneSemantic::Hair as usize])
                        .max(bank[base + LocalToneSemantic::AllFace as usize]);
                    let confidence = (garment_alpha.saturating_sub(128) as f32 / 64.0).min(1.0);
                    let interior = confidence * (1.0 - protected as f32 / 128.0).max(0.0);
                    let border = 1.0 - inset.min(fade) as f32 / fade as f32;
                    let top_fade = if has_side_clip {
                        1.0
                    } else {
                        (y - start).min(fade) as f32 / fade as f32
                    };
                    let weight = top_fade * border.max(interior);
                    let add = (garment_alpha as f32 * weight).round() as u8;
                    bank[base + PERSON] = bank[base + PERSON].max(add);
                    bank[base + CLOTHES] = bank[base + CLOTHES].max(add);
                    background[pixel] = background[pixel].min(1.0 - add as f32 / 255.0);
                }
                if has_side_clip {
                    let side_inset = x.saturating_sub(x0).min(x1.saturating_sub(x + 1));
                    if side_inset < fade {
                        let border = 1.0 - side_inset as f32 / fade as f32;
                        let skin_raw = quantize(self.body_skin_coverage(xs[col], ys[r_idx])? * own_w)
                            .saturating_sub(other);
                        let skin_add = ((skin_raw as f32 * border).round() as u8).min(alpha);
                        if skin_add > 0 {
                            bank[base + PERSON] = bank[base + PERSON].max(skin_add);
                            bank[base + BODY_SKIN] = bank[base + BODY_SKIN].max(skin_add);
                            bank[base + ALL_SKIN] = bank[base + ALL_SKIN].max(skin_add);
                            background[pixel] =
                                background[pixel].min(1.0 - skin_add as f32 / 255.0);
                        }
                    }
                }
            } else {
                let top_fade = if has_side_clip {
                    1.0
                } else {
                    (y - start).min(fade) as f32 / fade as f32
                };
                let person_add = (alpha as f32 * top_fade).round() as u8;
                let clothes_raw = quantize(self.garment_coverage(xs[col], ys[r_idx])? * own_w)
                    .saturating_sub(other);
                let clothes_add = ((clothes_raw as f32 * top_fade).round() as u8).min(person_add);
                bank[base + PERSON] = bank[base + PERSON].max(person_add);
                bank[base + CLOTHES] = bank[base + CLOTHES].max(clothes_add);
                if has_side_clip {
                    let skin_raw = quantize(self.body_skin_coverage(xs[col], ys[r_idx])? * own_w)
                        .saturating_sub(other);
                    let skin_add = ((skin_raw as f32 * top_fade).round() as u8).min(person_add);
                    bank[base + BODY_SKIN] = bank[base + BODY_SKIN].max(skin_add);
                    bank[base + ALL_SKIN] = bank[base + ALL_SKIN].max(skin_add);
                    if crossed.top {
                        let hair_raw = quantize(self.hair_coverage(xs[col], ys[r_idx])? * own_w)
                            .saturating_sub(other);
                        let hair_add = ((hair_raw as f32 * top_fade).round() as u8).min(person_add);
                        bank[base + HAIR] = bank[base + HAIR].max(hair_add);
                    }
                }
                background[pixel] = background[pixel].min(1.0 - person_add as f32 / 255.0);
            }
            if alpha < 32 {
                continue;
            }
            for (nx, ny) in [
                (col.wrapping_sub(1), r_idx),
                (col + 1, r_idx),
                (col, r_idx.wrapping_sub(1)),
                (col, r_idx + 1),
            ] {
                if nx < w && ny < h && candidate[ny * w + nx] != 0 {
                    pending.push_back(ny * w + nx);
                }
            }
        }
        Ok(())
    }
}
