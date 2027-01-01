//! Build one owner's rows in parallel, then write them in stable slot and scanline order.
use super::*;
use channels::{finalize_pixel, merge_face, sample_crop, sample_face};
use instance_partition::OwnershipMap;
use neck::{extend_lower_neck_from_body_skin, neck_visibility};
use rayon::prelude::*;

const FINE_MASK_BUDGET_BYTES: usize = 512 << 20;
type AxisTap = (usize, usize, f32);

struct CropAxes {
    xs: Vec<AxisTap>,
    ys: Vec<AxisTap>,
}

impl CropAxes {
    fn new(c: &PersonCrop) -> Result<Self> {
        let xs = (0..c.rect[2] - c.rect[0])
            .map(|x| {
                c.geometry
                    .output_axis(x, c.rect[2] - c.rect[0], c.out_width, false)
            })
            .collect::<Result<Vec<_>>>()?;
        let ys = (0..c.rect[3] - c.rect[1])
            .map(|y| {
                c.geometry
                    .output_axis(y, c.rect[3] - c.rect[1], c.out_height, true)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { xs, ys })
    }
}

struct OwnerSampler<'a> {
    slot: usize,
    width: u32,
    crop: Option<(&'a PersonCrop, CropAxes)>,
    face: Option<&'a crate::parser::FaceMask>,
    clean: Option<&'a CleanCrop>,
    winners: &'a [u8],
    ownership: Option<&'a OwnershipMap>,
    neck_owned: bool,
}

struct OwnerRow {
    fine: Vec<u8>,
    channels: Vec<[u8; LOCAL_TONE_SEMANTICS]>,
    hat: Vec<u8>,
    background: Vec<f32>,
}

impl OwnerSampler<'_> {
    fn body_channels(
        &self,
        x: u32,
        y: u32,
        fine: &mut [f32; FineSemantic::COUNT],
    ) -> Result<[f32; LOCAL_TONE_SEMANTICS]> {
        let mut values = [0.0; LOCAL_TONE_SEMANTICS];
        if let Some((crop, axes)) = &self.crop {
            let [left, top, right, bottom] = crop.rect;
            if x >= left && x < right && y >= top && y < bottom {
                values = sample_crop(
                    crop,
                    axes.xs[(x - left) as usize],
                    axes.ys[(y - top) as usize],
                    fine,
                )?;
                if let Some(ownership) = self.ownership {
                    let weight = ownership.sample_weight(self.slot, x, y);
                    if weight <= 0.0 {
                        values.fill(0.0);
                        fine.fill(0.0);
                    } else if weight < 1.0 {
                        for value in &mut values {
                            *value *= weight;
                        }
                        for value in fine.iter_mut() {
                            *value *= weight;
                        }
                    }
                }
            }
        }
        if let Some(clean) = self.clean {
            let pixel = (y * self.width + x) as usize;
            if self.winners.is_empty() || self.winners[pixel] == self.slot as u8 {
                values = clean.sample(x, y, fine);
            }
        }
        // The face merge can raise both Hair and WholePerson. Keep body-only
        // evidence here so the hair dye mask remains independent of that merge.
        let owner = values[LocalToneSemantic::WholePerson as usize];
        let hair = values[LocalToneSemantic::Hair as usize];
        fine[FineSemantic::BodyHairOwner as usize] = hair.min(owner) * owner;
        Ok(values)
    }

    fn add_face(
        &self,
        x: u32,
        y: u32,
        values: &mut [f32; LOCAL_TONE_SEMANTICS],
        fine: &mut [f32; FineSemantic::COUNT],
    ) -> u8 {
        let Some(face) = self.face else { return 0 };
        let [left, top, size] = face.rect;
        if x < left || x >= left + size || y < top || y >= top + size {
            return 0;
        }
        let mut parts = sample_face(face, x - left, y - top);
        if let Some(ownership) = self.ownership {
            let weight = ownership.sample_weight(self.slot, x, y);
            if weight < 1.0 {
                // Only the peripheral channels can cross into another person's face crop.
                parts[crate::parser::SOFT_HAIR] *= weight;
                parts[crate::parser::SOFT_HAT] *= weight;
                parts[crate::parser::SOFT_CLOTH] *= weight;
                parts[crate::parser::SOFT_NECK] *= weight;
            }
        }
        let hat = quantize(parts[crate::parser::SOFT_HAT]);
        let owner = &mut values[LocalToneSemantic::WholePerson as usize];
        if self.crop.is_none() {
            *owner = (*owner)
                .max(parts[crate::parser::SOFT_ALL_FACE])
                .max(parts[crate::parser::SOFT_NECK]);
        }
        *owner = (*owner)
            .max(parts[crate::parser::SOFT_HAIR])
            .max(parts[crate::parser::SOFT_HAT]);
        fine[FineSemantic::EyeGlasses as usize] =
            parts[crate::parser::SOFT_EYE_GLASSES].min(*owner);
        merge_face(values, parts, self.neck_owned);
        hat
    }

    fn row(&self, x0: u32, x1: u32, y: u32) -> Result<OwnerRow> {
        let width = (x1 - x0) as usize;
        let mut row = OwnerRow {
            fine: Vec::with_capacity(width * FineSemantic::COUNT),
            channels: Vec::with_capacity(width),
            hat: Vec::with_capacity(width),
            background: Vec::with_capacity(width),
        };
        for x in x0..x1 {
            let mut fine = [0.0; FineSemantic::COUNT];
            let mut values = self.body_channels(x, y, &mut fine)?;
            let hat = self.add_face(x, y, &mut values, &mut fine);
            finalize_pixel(&mut values)?;
            let fine = fine.map(quantize);
            let mut channels = values.map(quantize);
            let neck = &mut channels[LocalToneSemantic::NeckSkin as usize];
            if *neck != 0 {
                *neck = (*neck).min(neck_visibility(&fine));
            }
            row.fine.extend_from_slice(&fine);
            row.channels.push(channels);
            row.hat.push(hat);
            row.background
                .push(1.0 - values[LocalToneSemantic::WholePerson as usize]);
        }
        Ok(row)
    }
}

struct FusedPlanes {
    bank: BankWriter,
    rgba: Vec<u8>,
    background: Vec<f32>,
    hat_mask: Vec<u8>,
}

impl FineMasks {
    fn allocate(rect: [u32; 4], remaining: &mut usize) -> Result<Self> {
        let [x0, y0, x1, y1] = rect;
        let len = ((x1 - x0) as usize)
            .checked_mul((y1 - y0) as usize)
            .and_then(|pixels| pixels.checked_mul(FineSemantic::COUNT))
            .context("body v5 fine mask size overflow")?;
        *remaining = remaining
            .checked_sub(len)
            .context("fine mask ROI budget exceeded")?;
        Ok(Self {
            rect,
            data: Vec::with_capacity(len),
        })
    }
}

impl FusedPlanes {
    fn write_owner(&mut self, sampler: &OwnerSampler<'_>, fine: &mut FineMasks) -> Result<()> {
        let [x0, y0, x1, y1] = fine.rect;
        let rows = (y0..y1)
            .into_par_iter()
            .map(|y| sampler.row(x0, x1, y))
            .collect::<Result<Vec<_>>>()?;
        let slot = sampler.slot;
        for (index, row) in rows.into_iter().enumerate() {
            let y = y0 + index as u32;
            fine.data.extend_from_slice(&row.fine);
            for (dx, ((values, hat), background)) in row
                .channels
                .into_iter()
                .zip(row.hat)
                .zip(row.background)
                .enumerate()
            {
                let pixel = (y * sampler.width + x0 + dx as u32) as usize;
                if hat > 0 && hat > self.hat_mask[pixel] {
                    self.hat_mask[pixel] = hat;
                }
                let owner = self.bank.slot_mut(pixel, slot);
                owner.copy_from_slice(&values);
                if slot < DENSE_SLOTS {
                    self.rgba[pixel * DENSE_SLOTS + slot] =
                        owner[LocalToneSemantic::AllSkin as usize];
                }
                self.background[pixel] = self.background[pixel].min(background);
            }
        }
        if sampler.neck_owned {
            if let Some(face) = sampler.face {
                extend_lower_neck_from_body_skin(
                    &mut self.bank,
                    sampler.width,
                    slot,
                    fine.rect,
                    face.rect,
                    &fine.data,
                );
            }
        }
        Ok(())
    }
}

impl ParsedPersons {
    // The sparse bank has to fit the garment extension as well as the original owner.
    fn allocate_bank(&self) -> Result<BankWriter> {
        let mut rects = [[0; 4]; LOCAL_TONE_PERSON_SLOTS];
        let mut owners = 0;
        for (slot, rect) in rects.iter_mut().enumerate() {
            let mut include = |r: [u32; 4]| {
                if rect[2] == 0 {
                    *rect = r;
                } else {
                    *rect = [
                        rect[0].min(r[0]),
                        rect[1].min(r[1]),
                        rect[2].max(r[2]),
                        rect[3].max(r[3]),
                    ];
                }
            };
            if let Some(c) = &self.crops[slot] {
                include(c.rect);
            }
            if let Some(c) = &self.clean[slot] {
                include(c.rect);
            }
            if let Some(f) = &self.face_masks[slot] {
                let [x, y, w] = f.rect;
                include([x, y, x + w, y + w]);
            }
            if let Some((_, _, c)) = self.garments.iter().find(|(s, _, _)| *s == slot) {
                include(c.rect);
            }
            if rect[2] != 0 || self.slot_face_indices[slot] >= 0 {
                owners = slot + 1;
            }
        }
        BankWriter::new(self.width as usize, self.height as usize, &rects[..owners])
            .context("body semantic ROI budget exceeded")
    }

    // Fine channels are limited to the primary body/face union, without garment extension.
    fn fine_rect(&self, slot: usize) -> Option<[u32; 4]> {
        let crop = self.crops[slot].as_ref();
        let face = self.face_masks[slot].as_ref();
        let clean = self.clean[slot].as_ref();
        let mut rect = crop
            .map(|c| c.rect)
            .or_else(|| clean.map(|c| c.rect))
            .or_else(|| {
                face.map(|f| {
                    [
                        f.rect[0],
                        f.rect[1],
                        f.rect[0] + f.rect[2],
                        f.rect[1] + f.rect[2],
                    ]
                })
            });
        if let (Some(r), Some(f)) = (&mut rect, face) {
            r[0] = r[0].min(f.rect[0]);
            r[1] = r[1].min(f.rect[1]);
            r[2] = r[2].max(f.rect[0] + f.rect[2]);
            r[3] = r[3].max(f.rect[1] + f.rect[2]);
        }
        rect
    }

    pub(crate) fn finish(self) -> Result<BodyInstances> {
        ensure!(
            self.width > 0 && self.height > 0,
            "body v5 output must be nonempty"
        );
        let pixels = (self.width as usize)
            .checked_mul(self.height as usize)
            .context("body v5 bank size overflow")?;
        let has_face_masks = self.face_masks.iter().any(Option::is_some);
        let mut output = FusedPlanes {
            bank: self.allocate_bank()?,
            // The compatibility RGBA contains the first page only.
            rgba: vec![0; pixels * DENSE_SLOTS],
            background: vec![1.0f32; pixels],
            hat_mask: if has_face_masks {
                vec![0; pixels]
            } else {
                Vec::new()
            },
        };
        let mut fine_masks = FineMaskSlots::default();
        let mut remaining = FINE_MASK_BUDGET_BYTES;
        let winners = clean::winners(&self.clean, self.width, pixels);
        let ownership = if self.crops.iter().flatten().count() >= 2 {
            instance_partition::OwnershipMap::build(
                self.width,
                self.height,
                self.proxy_rgb.as_ref(),
                &self.crops,
                &self.garments,
                &self.face_masks,
                &self.slot_anchors,
            )?
        } else {
            None
        };
        for (slot, fine_mask) in fine_masks.masks.iter_mut().enumerate() {
            let Some(rect) = self.fine_rect(slot) else {
                continue;
            };
            let mut fine = FineMasks::allocate(rect, &mut remaining)?;
            let crop = self.crops[slot]
                .as_ref()
                .map(|crop| CropAxes::new(crop).map(|axes| (crop, axes)))
                .transpose()?;
            let sampler = OwnerSampler {
                slot,
                width: self.width,
                crop,
                face: self.face_masks[slot].as_ref(),
                clean: self.clean[slot].as_ref(),
                winners: &winners,
                ownership: ownership.as_ref(),
                neck_owned: self.neck_owned[slot],
            };
            output.write_owner(&sampler, &mut fine)?;
            if let Some(face) = sampler.face {
                fine_masks.beards[slot] = beard::project(face, &mut remaining, |x, y| {
                    if !winners.is_empty() && winners[(y * self.width + x) as usize] != slot as u8 {
                        return 0.0;
                    }
                    ownership.as_ref().map_or(1.0, |map| map.sample_weight(slot, x, y))
                })?.map(Into::into);
            }
            *fine_mask = Some(fine.into());
        }
        // All original person masks must be available before attributing extra clothing.
        for (slot, crossed, extra) in self.garments {
            let original = self.crops[slot].as_ref().context("missing garment owner")?;
            extra.extend_garment(
                slot,
                original.rect,
                crossed,
                self.width,
                ownership.as_ref(),
                &mut output.bank,
                &mut output.background,
            )?;
        }
        for (pixel, value) in output.background.into_iter().enumerate() {
            output.bank.set_background(pixel, quantize(value));
        }
        Ok(BodyInstances {
            rgba: output.rgba,
            local_tone_bank: output.bank.finish(),
            fine_masks,
            hat_mask: has_face_masks.then_some(output.hat_mask),
            slot_face_indices: self.slot_face_indices,
            legacy: self.legacy,
        })
    }
}
