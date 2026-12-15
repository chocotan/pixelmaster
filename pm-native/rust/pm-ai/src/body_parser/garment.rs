use super::{bilinear, quantize, LocalToneSemantic, PersonCrop, LOCAL_TONE_CHANNELS, LOCAL_TONE_SEMANTICS};
use anyhow::Result;
use std::collections::VecDeque;

type Tap = (usize, usize, f32);
const CLOTHES: usize = LocalToneSemantic::Clothes as usize;
const PERSON: usize = LocalToneSemantic::WholePerson as usize;

impl PersonCrop {
    // The four task heads are ordered differently from the local tone bank.
    fn garment_coverage(&self, x: Tap, y: Tap) -> Result<f32> {
        let width = self.out_width as usize;
        let plane = width * self.out_height as usize;
        let coverage = |task| {
            let value = bilinear(&self.task_logits, width, plane, task, x, y);
            self.calibration.probability(task, value)
        };
        Ok(coverage(1)?.min(coverage(3)?))
    }

    pub(super) fn garment_crosses_bottom(&self) -> Result<bool> {
        let [left, top, right, bottom] = self.rect;
        let (w, h) = (right - left, bottom - top);
        let y = self.geometry.output_axis(h - 1, h, self.out_height, true)?;
        let mut run = 0;
        for col in 0..w {
            let x = self.geometry.output_axis(col, w, self.out_width, false)?;
            if self.garment_coverage(x, y)? >= 0.5 {
                run += 1;
                if run >= w.div_ceil(4) {
                    return Ok(true);
                }
            } else {
                run = 0;
            }
        }
        Ok(false)
    }

    pub(super) fn extend_garment(
        &self,
        slot: usize,
        original: [u32; 4],
        stride: u32,
        bank: &mut [u8],
        background: &mut [f32],
    ) -> Result<()> {
        let [left, top, right, bottom] = self.rect;
        let [x0, y0, x1, edge] = original;
        let start = edge - (edge - y0).div_ceil(4);
        let w = (right - left) as usize;
        let h = (bottom - start) as usize;
        let owner = slot * LOCAL_TONE_SEMANTICS;
        let mut pending = VecDeque::new();
        let mut candidate = vec![0u8; w * h];
        let xs = (0..right - left)
            .map(|x| self.geometry.output_axis(x, right - left, self.out_width, false))
            .collect::<Result<Vec<_>>>()?;
        for row in start..bottom {
            let y = self.geometry.output_axis(row - top, bottom - top, self.out_height, true)?;
            for (col, &x) in xs.iter().enumerate() {
                let pixel = (row * stride + left) as usize + col;
                let base = pixel * LOCAL_TONE_CHANNELS;
                let masks = &bank[base..base + LOCAL_TONE_CHANNELS];
                let other = masks.chunks_exact(LOCAL_TONE_SEMANTICS).enumerate()
                    .filter(|(i, _)| *i != slot).map(|(_, p)| p[PERSON]).max().unwrap_or(0);
                if other >= 128 { continue; }
                let i = (row - start) as usize * w + col;
                let alpha = quantize(self.garment_coverage(x, y)?).saturating_sub(other);
                candidate[i] = alpha;
                if row + 1 == edge && masks[owner + CLOTHES] >= 128 && alpha >= 128 {
                    pending.push_back(i);
                }
            }
        }

        // Grow only from the clipped hem. Weak pixels soften the contour but cannot bridge
        // separate garments. Never replace the primary skin, hair or face predictions.
        while let Some(i) = pending.pop_front() {
            let alpha = std::mem::take(&mut candidate[i]);
            if alpha == 0 { continue; }
            let (col, row) = (i % w, i / w);
            let (x, y) = (left + col as u32, start + row as u32);
            let pixel = (y * stride + x) as usize;
            let base = pixel * LOCAL_TONE_CHANNELS + owner;
            let inset = x.saturating_sub(x0).min(x1.saturating_sub(x+1)).min(edge.saturating_sub(y+1));
            let fade = ((x1 - x0) / 12).max(1);
            // A truncated pose can make even the *interior* of a seated skirt look
            // like background. Admit the connected wider crop there as well, but
            // only for confident garment pixels not owned by skin, hair or face.
            // Keep the existing edge blend and the other-person veto above.
            let protected = bank[base + LocalToneSemantic::AllSkin as usize]
                .max(bank[base + LocalToneSemantic::Hair as usize])
                .max(bank[base + LocalToneSemantic::AllFace as usize]);
            let confidence = (alpha.saturating_sub(128) as f32 / 64.0).min(1.0);
            let interior = confidence * (1.0 - protected as f32 / 128.0).max(0.0);
            let border = 1.0 - inset.min(fade) as f32 / fade as f32;
            let weight = (y - start).min(fade) as f32 / fade as f32 * border.max(interior);
            let add = (alpha as f32 * weight).round() as u8;
            bank[base + PERSON] = bank[base + PERSON].max(add);
            bank[base + CLOTHES] = bank[base + CLOTHES].max(add);
            background[pixel] = background[pixel].min(1.0 - add as f32 / 255.0);
            if alpha < 32 { continue; }
            for (nx, ny) in [(col.wrapping_sub(1),row), (col+1,row), (col,row.wrapping_sub(1)), (col,row+1)] {
                if nx < w && ny < h && candidate[ny*w+nx] != 0 {
                    pending.push_back(ny*w+nx);
                }
            }
        }
        Ok(())
    }
}
