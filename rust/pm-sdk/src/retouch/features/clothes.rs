//! Joint garment correction on the ordered RGB byte canvas, before any display scaling.
use super::{
    Cache, CancellationToken, Context, Path, Pixels, Result, SparseSubParams, StageData, StageId,
    COUNT,
};
use pm_render_contract::semantics::{FineSemantic as Fine, LocalToneSemantic as Sem};
use rayon::prelude::*;

/// Only the garment contribution is removed at an excluded display pixel.
pub(in crate::retouch) struct GarmentGuard<'a> {
    ctx: &'a Context,
    planes: Vec<[u8; 3]>,
    base: &'a [u8],
    endpoint: &'a [f32],
}

impl<'a> GarmentGuard<'a> {
    pub(in crate::retouch) fn new(
        cache: &'a Cache,
        strengths: &[f32; COUNT],
        sub: SparseSubParams,
    ) -> Option<Self> {
        let i = StageId::ClothesWrinkle.index();
        if strengths[i] == 0.0 {
            return None;
        }
        let StageData::Full(Pixels::Memory(endpoint)) = &cache.stages[i].as_ref()?.data else {
            return None;
        };
        let ctx = cache.features.as_ref()?;
        Some(Self {
            ctx,
            planes: ctx.garment_planes(sub),
            base: &cache.base.rgba,
            endpoint,
        })
    }

    pub(in crate::retouch) fn excluded(&self, x: f64, y: f64) -> bool {
        let [g, c, d] = self.ctx.semantic_point(x, y).garment(&self.planes);
        g == 0 || (c == 0 && d == 0)
    }

    pub(in crate::retouch) fn delta(&self, i: usize, c: usize) -> f32 {
        (self.endpoint[i * 3 + c] * 255.0).round() - f32::from(self.base[i * 4 + c])
    }
}

impl Context {
    fn garment_planes(&self, sub: SparseSubParams) -> Vec<[u8; 3]> {
        let a = &self.analysis;
        let w = a.proxy_width;
        let owners: Vec<_> = (0..self.slot_count())
            .filter_map(|s| {
                let fine = a.fine_masks[s].as_deref()?;
                let scale = self.slot_stage_scale(s, StageId::ClothesWrinkle);
                Some((s, fine, scale))
            })
            .collect();
        (0..w as usize * a.proxy_height as usize)
            .into_par_iter()
            .map(|i| {
                if a.hat_mask.as_ref().is_some_and(|hat| hat[i] >= 128) {
                    return [0; 3];
                }
                let mut out = [0u8; 3];
                for &(slot, fine, scale) in &owners {
                    let pixel = self.slot_pixel(i, slot);
                    // An occluding person's protected pixels veto every contributor.
                    if [
                        Sem::AllSkin,
                        Sem::BodySkin,
                        Sem::Hair,
                        Sem::AllFace,
                        Sem::NeckSkin,
                    ]
                    .iter()
                    .any(|&s| pixel[s as usize] >= 128)
                    {
                        return [0; 3];
                    }
                    if pixel[Sem::WholePerson as usize] < 128 || scale <= 0.0 {
                        continue;
                    }
                    for (part, coarse, detail) in [
                        (
                            Fine::UpperCloth,
                            sub.clothes_coarse_top,
                            sub.clothes_detail_top,
                        ),
                        (
                            Fine::LowerCloth,
                            sub.clothes_coarse_bottom,
                            sub.clothes_detail_bottom,
                        ),
                    ] {
                        let m = fine.sample(i as u32 % w, i as u32 / w, part);
                        if m <= 30 {
                            continue;
                        }
                        let weight = |v: f32| {
                            ((scale * v).clamp(0.0, 1.0) * f32::from(m)).round_ties_even() as u8
                        };
                        out[0] = out[0].max(m);
                        out[1] = out[1].max(weight(coarse));
                        out[2] = out[2].max(weight(detail));
                    }
                }
                out
            })
            .collect()
    }

    pub(in crate::retouch) fn render_clothes(
        &self,
        dir: &Path,
        rgba: &[u8],
        sub: SparseSubParams,
        cancel: &CancellationToken,
        target: &mut pm_ai::session::standalone::StandaloneTarget,
    ) -> Result<Vec<f32>> {
        let (w, h) = (self.canvas.0 as usize, self.canvas.1 as usize);
        anyhow::ensure!(
            rgba.len() == w * h * 4
                && self.analysis.proxy_width > 0
                && self.analysis.proxy_height > 0,
            "invalid clothing canvas or analysis"
        );
        let planes = self.garment_planes(sub);
        let mut cloth = vec![0; w * h];
        let mut weights = vec![[0; 2]; w * h];
        cloth
            .par_chunks_mut(w)
            .zip(weights.par_chunks_mut(w))
            .enumerate()
            .try_for_each(|(y, (mask, degrees))| -> Result<()> {
                cancel.check()?;
                for x in 0..w {
                    let [g, c, d] = self.semantic_point(x as f64, y as f64).garment(&planes);
                    mask[x] = g;
                    if g != 0 {
                        degrees[x] = [c, d];
                    }
                }
                Ok(())
            })?;
        let rgb: Vec<_> = rgba
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().copied())
            .collect();
        let result = pm_ai::clothes_wrinkle::render_on(dir, &rgb, w, h, &cloth, &weights, target)?;
        cancel.check()?;
        Ok(result
            .into_iter()
            .map(|v| f32::from(v) * (1.0 / 255.0))
            .collect())
    }
}
