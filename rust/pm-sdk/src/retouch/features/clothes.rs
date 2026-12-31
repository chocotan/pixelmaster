//! Joint garment correction on the ordered RGB byte canvas, before any display scaling.
use super::{
    Cache, CancellationToken, Context, Frame, Path, Pixels, Result, SparseSubParams, StageData,
    StageId, COUNT,
};
use pm_ai::clothes_wrinkle::ClothesWrinkleModelOutput;
use pm_render_contract::semantics::{FineSemantic as Fine, LocalToneSemantic as Sem};
use rayon::prelude::*;

/// Cached degree-independent neural outputs from `clothes_wrinkle` (`guide` + `repair`),
/// re-blending the 4 coarse/detail top/bottom slider weights in `< 15ms` without re-running ONNX.
pub(in crate::retouch) struct ClothesWrinkleStage {
    model_out: ClothesWrinkleModelOutput,
    applied_sub: Option<[u32; 4]>,
    blended_rgb: Vec<u8>,
}

impl ClothesWrinkleStage {
    #[inline]
    fn sub_key(sub: SparseSubParams) -> [u32; 4] {
        [
            sub.clothes_coarse_top.to_bits(),
            sub.clothes_coarse_bottom.to_bits(),
            sub.clothes_detail_top.to_bits(),
            sub.clothes_detail_bottom.to_bits(),
        ]
    }

    pub(in crate::retouch) fn detect(
        dir: &Path,
        ctx: &Context,
        rgba: &[u8],
        cancel: &CancellationToken,
        target: &mut pm_ai::session::standalone::StandaloneTarget,
    ) -> Result<Self> {
        let (w, h) = (ctx.canvas.0 as usize, ctx.canvas.1 as usize);
        anyhow::ensure!(
            rgba.len() == w * h * 4
                && ctx.analysis.proxy_width > 0
                && ctx.analysis.proxy_height > 0,
            "invalid clothing canvas or analysis"
        );
        // `cloth` mask (`planes[i][0]`) is independent of the 4 slider weights.
        let planes = ctx.garment_planes(SparseSubParams::default());
        let mut cloth = vec![0u8; w * h];
        cloth
            .par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, mask)| -> Result<()> {
                cancel.check()?;
                for (x, dst) in mask.iter_mut().enumerate() {
                    let [g, _, _] = ctx.semantic_point(x as f64, y as f64).garment(&planes);
                    *dst = g;
                }
                Ok(())
            })?;
        let rgb: Vec<u8> = rgba
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().copied())
            .collect();
        let model_out = pm_ai::clothes_wrinkle::infer_on(dir, &rgb, w, h, &cloth, target)?;
        cancel.check()?;
        let blended_rgb = model_out.source_rgb().to_vec();
        Ok(Self {
            model_out,
            applied_sub: None,
            blended_rgb,
        })
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        ctx: &Context,
        sub: SparseSubParams,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let key = Self::sub_key(sub);
        if self.applied_sub == Some(key) {
            return Ok(());
        }
        let (w, h) = (self.model_out.width(), self.model_out.height());
        let planes = ctx.garment_planes(sub);
        let mut weights = vec![[0u8; 2]; w * h];
        weights
            .par_chunks_mut(w)
            .enumerate()
            .try_for_each(|(y, degrees)| -> Result<()> {
                cancel.check()?;
                for (x, dst) in degrees.iter_mut().enumerate() {
                    let [g, c, d] = ctx.semantic_point(x as f64, y as f64).garment(&planes);
                    if g != 0 {
                        *dst = [c, d];
                    }
                }
                Ok(())
            })?;
        self.blended_rgb = self.model_out.compose_weights(&weights)?;
        self.applied_sub = Some(key);
        Ok(())
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.model_out.bytes() + self.blended_rgb.len() as u64
    }

    pub(in crate::retouch) fn blended_rgb(&self) -> &[u8] {
        &self.blended_rgb
    }

    pub(in crate::retouch) fn project_rgb_f32_slice(
        &self,
        rgb: &mut [f32],
        pixel_offset: usize,
        degree: f32,
    ) -> Result<()> {
        let px_count = rgb.len() / 3;
        let byte_start = pixel_offset * 3;
        let byte_end = byte_start + px_count * 3;
        anyhow::ensure!(
            byte_end <= self.blended_rgb.len(),
            "clothes wrinkle read outside canvas extent"
        );
        let src_slice = &self.blended_rgb[byte_start..byte_end];
        let inv255 = 1.0f32 / 255.0;
        const CHUNK_F: usize = 16384;
        if degree >= 100.0 {
            rgb.par_chunks_mut(CHUNK_F)
                .zip(src_slice.par_chunks(CHUNK_F))
                .for_each(|(dst, src)| {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = f32::from(s) * inv255;
                    }
                });
        } else {
            let deg = (degree / 100.0).clamp(0.0, 1.0);
            rgb.par_chunks_mut(CHUNK_F)
                .zip(src_slice.par_chunks(CHUNK_F))
                .for_each(|(dst, src)| {
                    for (d, &s) in dst.iter_mut().zip(src) {
                        let e = f32::from(s) * inv255;
                        *d = (*d + (e - *d) * deg).clamp(0.0, 1.0);
                    }
                });
        }
        Ok(())
    }

    pub(in crate::retouch) fn project_frame(
        &self,
        frame: &mut Frame,
        cancel: &CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        let (w, h) = (self.model_out.width(), self.model_out.height());
        anyhow::ensure!(
            frame.width as usize == w && frame.height as usize == h,
            "clothes wrinkle native projection requires matching canvas extent"
        );
        const CHUNK_PX: usize = 8192;
        frame
            .rgba
            .par_chunks_mut(CHUNK_PX * 4)
            .zip(self.blended_rgb.par_chunks(CHUNK_PX * 3))
            .for_each(|(dst_chunk, src_chunk)| {
                for (dst, src) in dst_chunk.chunks_exact_mut(4).zip(src_chunk.chunks_exact(3)) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            });
        Ok(())
    }
}

enum GarmentEndpoint<'a> {
    F32(&'a [f32]),
    U8(&'a [u8]),
}

/// Only the garment contribution is removed at an excluded display pixel.
pub(in crate::retouch) struct GarmentGuard<'a> {
    ctx: &'a Context,
    planes: Vec<[u8; 3]>,
    base: &'a [u8],
    endpoint: GarmentEndpoint<'a>,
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
        let endpoint = match &cache.stages[i].as_ref()?.data {
            StageData::ClothesWrinkle(stage) => GarmentEndpoint::U8(stage.blended_rgb()),
            StageData::Full(Pixels::Memory(endpoint)) => GarmentEndpoint::F32(endpoint),
            _ => return None,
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
        let ep = match self.endpoint {
            GarmentEndpoint::F32(buf) => (buf[i * 3 + c] * 255.0).round(),
            GarmentEndpoint::U8(buf) => f32::from(buf[i * 3 + c]),
        };
        ep - f32::from(self.base[i * 4 + c])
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
}
