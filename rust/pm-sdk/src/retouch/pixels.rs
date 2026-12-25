//! Retouch pixel storage (`Pixels` memory/spilled-disk buffer), stage payload containers, and L2 CPU composition.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use super::features;
use super::keys::{compose_sub_key, StageQuality};
use super::l3_transfer::apply_neutral_gray_keep_texture_with_source;
use super::makeup_protect;
use super::params::SparseSubParams;
use super::registry::{
    has_active_earlier_dep, is_makeup_protected_stage, SkinMaskSlot, StageId, COUNT, EXEC_ORDER,
    MAKEUP_PROTECT_ANCHOR,
};
use super::stages::{apply_single_stage_mem_at, compose_sized_with_view};
use super::{next_gpu_tag, Cache, View, DELTA_MEMORY_BYTES, L2_COMPOSED_CACHE_MAX_BYTES};

pub(crate) struct SparseDeltaPatch {
    pub(crate) rect: [u32; 4],
    pub(crate) delta: Vec<f32>,
    pub(crate) body_mask: Option<Vec<f32>>,
    /// Pretarsal `卧蚕` protection weight in `[0, 1]` for dynamic `retouch_aegyosal_keep` preservation.
    pub(crate) wocan_mask: Option<Vec<f32>>,
    /// Interleaved `[blemish_m, acne_m, spot_m]` tri-mask (`3 * W * H`) for multi-head blemish stage.
    pub(crate) multihead_masks: Option<Vec<f32>>,
    /// High-frequency skin texture detail (`orig - blur(orig, sigma=1.6)`, `3 * W * H`) for texture keep.
    pub(crate) high_freq_rgb: Option<Vec<f32>>,
}

pub(in crate::retouch) struct Gpu512Batch {
    pub(in crate::retouch) full_roi_rects: Vec<[u32; 4]>,
    pub(in crate::retouch) deltas: Vec<features::CachedFeatureDelta512>,
}

pub(super) enum StageData {
    Full(Pixels),
    Textured(features::Textured),
    Hyq(features::Hyq),
    Qyd(features::Qyd),
    QygV21(features::QygV21),
    SkinDbFlat(features::SkinDbStage),
    SkinDbStereo(features::SkinDbStage),
    SxbV2Fold(features::SxbV2),
    SxbV2Shadow(features::SxbV2),
    JwV6(features::JwV6),
    Wrinkles323(features::Wrinkles323Stage),
    CwV6(features::CwV6),
    HairSmooth(features::HairSmooth),
    Jawline(features::Jawline),
    Sparse(Vec<SparseDeltaPatch>),
    Gpu512(Gpu512Batch),
}

pub(super) struct Stage {
    pub(super) upstream: Vec<f32>,
    pub(super) quality: StageQuality,
    pub(super) data: StageData,
    pub(super) gpu_tag: u64,
    pub(super) flyaway_coverage: Option<Box<[u8]>>,
    /// Retained 512/1024px ROI deltas when a `.native_hd_roi()` stage runs via `StageData::Sparse`
    /// (e.g. overlapping multi-tile `BodyBlemish`), preserving crisp HD export and zoom detail.
    pub(super) hd_batch: Option<Gpu512Batch>,
}

impl Stage {
    #[cfg(test)]
    pub(super) fn new(upstream: Vec<f32>, data: StageData) -> Self {
        Self::with_quality(upstream, data, StageQuality::Exact)
    }

    pub(super) fn with_quality(upstream: Vec<f32>, data: StageData, quality: StageQuality) -> Self {
        Self {
            upstream,
            quality,
            data,
            gpu_tag: next_gpu_tag(),
            flyaway_coverage: None,
            hd_batch: None,
        }
    }
}

pub(super) enum Pixels {
    Memory(Arc<Vec<f32>>),
    Disk { file: fs::File, len: usize },
}

impl Pixels {
    pub(super) fn new(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(4)
            .context("retouch delta extent overflow")?;
        if bytes <= DELTA_MEMORY_BYTES {
            return Ok(Self::Memory(Arc::new(vec![0.0; len])));
        }
        let file = tempfile::tempfile().context("create large retouch endpoint cache")?;
        file.set_len(bytes as u64)
            .context("allocate retouch endpoint cache")?;
        Ok(Self::Disk { file, len })
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Memory(v) => v.len(),
            Self::Disk { len, .. } => *len,
        }
    }

    pub(super) fn write(&mut self, offset: usize, values: &[f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "retouch delta write outside extent"
        );
        match self {
            Self::Memory(v) => Arc::get_mut(v)
                .context("cannot write a committed shared retouch endpoint")?
                [offset..offset + values.len()]
                .copy_from_slice(values),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                file.write_all(&bytes)
                    .context("write retouch endpoint cache")?;
            }
        }
        Ok(())
    }

    pub(super) fn read(&mut self, offset: usize, values: &mut [f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "retouch delta read outside extent"
        );
        match self {
            Self::Memory(v) => values.copy_from_slice(&v[offset..offset + values.len()]),
            Self::Disk { file, .. } => {
                file.seek(SeekFrom::Start((offset * 4) as u64))?;
                let mut bytes = vec![0; values.len() * 4];
                file.read_exact(&mut bytes)
                    .context("read retouch endpoint cache")?;
                for (v, b) in values.iter_mut().zip(bytes.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        Ok(())
    }
}

pub(super) fn pixels_resident_bytes(px: &Pixels) -> u64 {
    match px {
        Pixels::Memory(v) => (v.len() * std::mem::size_of::<f32>()) as u64,
        Pixels::Disk { .. } => 0,
    }
}

fn stage_resident_bytes(st: &Stage) -> u64 {
    let coverage = st.flyaway_coverage.as_ref().map_or(0, |v| v.len() as u64);
    coverage + match &st.data {
        StageData::Full(px) => pixels_resident_bytes(px),
        StageData::Textured(data) => data.bytes(),
        StageData::Hyq(data) => data.bytes(),
        StageData::Qyd(data) => data.bytes(),
        StageData::QygV21(data) => data.bytes(),
        StageData::SkinDbFlat(data) | StageData::SkinDbStereo(data) => data.bytes(),
        StageData::SxbV2Fold(data) | StageData::SxbV2Shadow(data) => data.bytes(),
        StageData::JwV6(data) => data.bytes(),
        StageData::Wrinkles323(data) => data.bytes(),
        StageData::CwV6(data) => data.bytes(),
        StageData::HairSmooth(data) => data.bytes(),
        StageData::Jawline(data) => data.bytes(),
        StageData::Sparse(patches) => patches
            .iter()
            .map(|p| {
                (p.delta.len() * 4
                    + p.body_mask.as_ref().map_or(0, |v| v.len() * 4)
                    + p.wocan_mask.as_ref().map_or(0, |v| v.len() * 4)
                    + p.multihead_masks.as_ref().map_or(0, |v| v.len() * 4)
                    + p.high_freq_rgb.as_ref().map_or(0, |v| v.len() * 4)) as u64
            })
            .sum(),
        StageData::Gpu512(batch) => batch
            .deltas
            .iter()
            .map(|d| {
                (d.delta_512.len() * 4
                    + d.mask_512.len() * 4
                    + d.wocan_512.as_ref().map_or(0, |v| v.len() * 4)
                    + d.multihead_masks_512.as_ref().map_or(0, |v| v.len() * 4)
                    + d.high_freq_512.as_ref().map_or(0, |v| v.len() * 4)) as u64
            })
            .sum(),
    }
}

impl Cache {
    pub(super) fn estimated_bytes(&self) -> u64 {
        let mut sum = self.base.rgba.len() as u64
            + self.composed_l2.as_ref().map_or(0, |(_, _, _, v)| v.len() as u64)
            + self.base_rgb_f32.as_ref().map_or(0, |v| (v.len() * 4) as u64);
        for p in self.skin_masks.iter().flatten() {
            sum = sum.saturating_add(pixels_resident_bytes(p));
        }
        for s in self.stages.iter().flatten() {
            sum = sum.saturating_add(stage_resident_bytes(s));
        }
        sum
    }
}

pub(super) fn ensure_base_rgb_f32(cache: &mut Cache) -> bool {
    let w = cache.base.width as usize;
    let h = cache.base.height as usize;
    let len = w.saturating_mul(h).saturating_mul(3);
    if len == 0 || len.saturating_mul(4) > DELTA_MEMORY_BYTES {
        cache.base_rgb_f32 = None;
        return false;
    }
    if cache.base_rgb_f32.as_ref().is_some_and(|b| b.len() == len) {
        return true;
    }
    let mut rgb = vec![0.0f32; len];
    let inv = 1.0f32 / 255.0;
    const CHUNK_PX: usize = 8192;
    rgb.par_chunks_mut(CHUNK_PX * 3)
        .zip(cache.base.rgba.par_chunks(CHUNK_PX * 4))
        .for_each(|(dst_chunk, src_chunk)| {
            for (dst, src) in dst_chunk.chunks_exact_mut(3).zip(src_chunk.chunks_exact(4)) {
                dst[0] = src[0] as f32 * inv;
                dst[1] = src[1] as f32 * inv;
                dst[2] = src[2] as f32 * inv;
            }
        });
    cache.base_rgb_f32 = Some(rgb);
    true
}

pub(super) fn ensure_composed_l2(
    cache: &mut Cache,
    strengths: [f32; COUNT],
    sub: SparseSubParams,
    keep_texture: f32,
    view: View,
    strict_upstream: bool,
) -> Result<Vec<u8>> {
    let sub_key = compose_sub_key(sub);
    let keep_tex_q = (keep_texture.clamp(0.0, 1.0) * 1000.0).round() as u32;
    if let Some((cached_strengths, cached_sub, cached_kt, cached_rgba)) = &cache.composed_l2 {
        if *cached_strengths == strengths
            && *cached_sub == sub_key
            && *cached_kt == keep_tex_q
            && cached_rgba.len() == cache.base.rgba.len()
        {
            return Ok(cached_rgba.clone());
        }
    }
    let has_mem_base = ensure_base_rgb_f32(cache);
    let composed = if has_mem_base {
        let mut rgb = cache.base_rgb_f32.as_ref().unwrap().clone();
        let cw = cache.base.width as usize;
        let ch = cache.base.height as usize;
        let ng_idx = StageId::FaceNeutralGray.index();
        let anchor_idx = MAKEUP_PROTECT_ANCHOR.index();
        let mut face_skin_modified = false;
        let mut makeup_restored = false;

        for &stage_idx in &EXEC_ORDER {
            let degree = strengths[stage_idx];
            if degree != 0.0 {
                let pre_ng_rgb = if stage_idx == ng_idx
                    && keep_texture > 0.501
                    && has_active_earlier_dep(ng_idx, &strengths)
                {
                    Some(rgb.clone())
                } else {
                    None
                };
                apply_single_stage_mem_at(
                    &mut rgb,
                    cw,
                    cache.origin,
                    stage_idx,
                    &mut cache.stages[stage_idx],
                    &mut cache.skin_masks,
                    &strengths,
                    sub,
                    view,
                    strict_upstream,
                    &crate::CancellationToken::default(),
                )?;
                if is_makeup_protected_stage(stage_idx) {
                    face_skin_modified = true;
                }
                if stage_idx == ng_idx && (keep_texture - 0.5).abs() > 1e-3 {
                    let face_mask = match cache.skin_masks[SkinMaskSlot::FaceSkin.index()].as_ref() {
                        Some(Pixels::Memory(v)) => Some(v.as_slice()),
                        _ => None,
                    };
                    apply_neutral_gray_keep_texture_with_source(
                        &mut rgb,
                        &cache.base.rgba,
                        pre_ng_rgb.as_deref(),
                        face_mask,
                        cw,
                        ch,
                        degree,
                        keep_texture,
                    );
                }
            }
            if stage_idx == anchor_idx && face_skin_modified && !makeup_restored {
                if let Some(ctx) = cache.features.as_ref() {
                    makeup_protect::apply_global_makeup_restore(
                        &mut rgb,
                        &cache.base.rgba,
                        cw,
                        ch,
                        ctx,
                    );
                }
                makeup_restored = true;
            }
        }
        let mut out = cache.base.rgba.clone();
        const CHUNK_PX: usize = 8192;
        out.par_chunks_mut(CHUNK_PX * 4)
            .zip(rgb.par_chunks(CHUNK_PX * 3))
            .for_each(|(out_chunk, src_chunk)| {
                for (pixel, src) in out_chunk.chunks_exact_mut(4).zip(src_chunk.chunks_exact(3)) {
                    pixel[0] = (src[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    pixel[1] = (src[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    pixel[2] = (src[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            });
        out
    } else {
        compose_sized_with_view(
            &cache.base.rgba,
            cache.base.width as usize,
            cache.origin,
            &mut cache.stages,
            &mut cache.skin_masks,
            cache.features.as_ref(),
            strengths,
            sub,
            view,
            strict_upstream,
        )?
    };
    if composed.len() <= L2_COMPOSED_CACHE_MAX_BYTES {
        cache.composed_l2 = Some((strengths, sub_key, keep_tex_q, composed.clone()));
    } else {
        cache.composed_l2 = None;
    }
    Ok(composed)
}
