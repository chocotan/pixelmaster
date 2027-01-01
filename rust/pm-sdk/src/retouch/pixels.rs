//! Retouch stage payload containers and L2 CPU composition.

#[cfg(test)]
use anyhow::Context;
use anyhow::Result;
use rayon::prelude::*;
#[cfg(test)]
use std::fs;
#[cfg(all(test, not(unix)))]
use std::io::Read;
#[cfg(test)]
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;

use super::features;
use super::keys::{compose_sub_key, StageQuality};
use super::makeup_protect;
use super::params::SparseSubParams;
use super::registry::{COUNT, EXEC_ORDER};
use super::stages::{apply_single_stage_mem_at, compose_sized_with_view};
use super::{
    next_gpu_tag, next_retouch_buffer_id, Cache, View, DELTA_MEMORY_BYTES,
    L2_COMPOSED_CACHE_MAX_BYTES,
};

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
    #[cfg(test)]
    Full(Pixels),
    Textured(features::Textured),
    Hyq(features::Hyq),
    Qyd(features::Qyd),
    QygV21(features::QygV21),
    EyelidV2(features::EyelidV2),
    SkinDbFlat(features::SkinDbStage),
    SkinDbStereo(features::SkinDbStage),
    SxbV2Fold(features::SxbV2),
    SxbV2Shadow(features::SxbV2),
    JwV6(features::JwV6),
    Wrinkles323(features::WrinkleMaterial),
    CwV6(features::CwV6),
    ClothesWrinkle(features::ClothesWrinkleStage),
    HairSmooth(features::HairSmooth),
    Jawline(features::Jawline),
    Teeth(features::Teeth),
    Glasses(features::Glasses),
    Sparse(Vec<SparseDeltaPatch>),
    Gpu512(Gpu512Batch),
}

pub(super) struct Stage {
    pub(super) upstream: Vec<f32>,
    pub(super) quality: StageQuality,
    pub(super) data: StageData,
    pub(super) gpu_tag: u64,
    /// A transient fallback is valid for this view, but not under a persistent
    /// or cross-worker key identifying a different execution provider.
    pub(super) local_only: bool,
    pub(super) shared_offered: std::sync::atomic::AtomicBool,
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
            local_only: false,
            shared_offered: std::sync::atomic::AtomicBool::new(false),
            flyaway_coverage: None,
            hd_batch: None,
        }
    }
}

#[cfg(test)]
pub(super) enum Pixels {
    Memory(Arc<Vec<f32>>),
    Disk { file: fs::File, len: usize },
}

#[cfg(test)]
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

    pub(super) fn read(&self, offset: usize, values: &mut [f32]) -> Result<()> {
        anyhow::ensure!(
            offset <= self.len() && values.len() <= self.len() - offset,
            "retouch delta read outside extent"
        );
        match self {
            Self::Memory(v) => values.copy_from_slice(&v[offset..offset + values.len()]),
            Self::Disk { file, .. } => {
                let mut bytes = vec![0; values.len() * 4];
                let pos = (offset * 4) as u64;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    file.read_exact_at(&mut bytes, pos)
                        .context("read retouch endpoint cache")?;
                }
                #[cfg(not(unix))]
                {
                    let mut f = file;
                    f.seek(SeekFrom::Start(pos))?;
                    f.read_exact(&mut bytes)
                        .context("read retouch endpoint cache")?;
                }
                for (v, b) in values.iter_mut().zip(bytes.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn pixels_resident_bytes(px: &Pixels) -> u64 {
    match px {
        Pixels::Memory(v) => (v.len() * std::mem::size_of::<f32>()) as u64,
        Pixels::Disk { .. } => 0,
    }
}

fn stage_resident_bytes(st: &Stage) -> u64 {
    let coverage = st.flyaway_coverage.as_ref().map_or(0, |v| v.len() as u64);
    coverage + match &st.data {
        #[cfg(test)]
        StageData::Full(px) => pixels_resident_bytes(px),
        StageData::Textured(data) => data.bytes(),
        StageData::Hyq(data) => data.bytes(),
        StageData::Qyd(data) => data.bytes(),
        StageData::QygV21(data) => data.bytes(),
        StageData::EyelidV2(data) => data.bytes(),
        StageData::SkinDbFlat(data) | StageData::SkinDbStereo(data) => data.bytes(),
        StageData::SxbV2Fold(data) | StageData::SxbV2Shadow(data) => data.bytes(),
        StageData::JwV6(data) => data.bytes(),
        StageData::Wrinkles323(data) => data.bytes(),
        StageData::CwV6(data) => data.bytes(),
        StageData::ClothesWrinkle(data) => data.bytes(),
        StageData::HairSmooth(data) => data.bytes(),
        StageData::Jawline(data) => data.bytes(),
        StageData::Teeth(data) => data.bytes(),
        StageData::Glasses(data) => data.bytes(),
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
    /// Full-frame RGB staging, shared by ordered model inputs and GPU restores.
    pub(in crate::retouch) fn base_rgb_f32_len(&self) -> Option<usize> {
        let pixels = (self.base.width as usize).checked_mul(self.base.height as usize)?;
        let len = pixels.checked_mul(3)?;
        (len != 0 && len.checked_mul(std::mem::size_of::<f32>())? <= DELTA_MEMORY_BYTES).then_some(len)
    }

    pub(super) fn estimated_bytes(&self) -> u64 {
        let mut sum = self.base.rgba.len() as u64
            + self.features.as_ref().map_or(0, |ctx| ctx.protection_bytes())
            + self.composed_l2.as_deref().map_or(0, |(_, _, _, v)| v.len() as u64)
            + self
                .composed_l2_prefix
                .as_deref()
                .map_or(0, |(_, _, _, v)| (v.len() * 4) as u64)
            + self.base_rgb_f32.as_ref().map_or(0, |v| (v.len() * 4) as u64);
        #[cfg(test)]
        for p in self.skin_masks.iter().flatten() {
            sum = sum.saturating_add(pixels_resident_bytes(p));
        }
        for (i, slot) in self.stages.iter().enumerate() {
            let Some(s) = slot else { continue };
            if let StageData::Wrinkles323(group) = &s.data {
                if self.stages[..i].iter().flatten().any(|other| {
                    matches!(&other.data, StageData::Wrinkles323(previous) if group.same_allocation(previous))
                }) {
                    continue;
                }
            }
            sum = sum.saturating_add(stage_resident_bytes(s));
        }
        sum
    }
}

pub(super) fn ensure_base_rgb_f32(cache: &mut Cache) -> bool {
    let Some(len) = cache.base_rgb_f32_len() else {
        cache.base_rgb_f32 = None;
        return false;
    };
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

#[cfg(test)]
pub(crate) fn ensure_composed_l2(
    cache: &mut Cache,
    strengths: [f32; COUNT],
    sub: SparseSubParams,
    keep_texture: f32,
    view: View,
    strict_upstream: bool,
) -> Result<Vec<u8>> {
    ensure_composed_l2_arc(cache, strengths, sub, keep_texture, view, strict_upstream)
        .map(|(_, rgba)| rgba.to_vec())
}

pub(crate) fn ensure_composed_l2_arc(
    cache: &mut Cache,
    strengths: [f32; COUNT],
    sub: SparseSubParams,
    keep_texture: f32,
    view: View,
    strict_upstream: bool,
) -> Result<(u64, Arc<[u8]>)> {
    let sub_key = compose_sub_key(sub);
    let keep_tex_q = crate::retouch::keys::keep_texture_key(keep_texture);
    if let Some((cached_strengths, cached_sub, cached_kt, cached_rgba)) = cache.composed_l2.as_deref() {
        if *cached_strengths == strengths
            && *cached_sub == sub_key
            && *cached_kt == keep_tex_q
            && cached_rgba.len() == cache.base.rgba.len()
        {
            return Ok((cache.composed_l2_id, Arc::clone(cached_rgba)));
        }
    }
    let has_mem_base = ensure_base_rgb_f32(cache);
    let composed = if has_mem_base {
        let expected_len = cache.base_rgb_f32.as_ref().unwrap().len();
        // The first effective zone consumes all wrinkle gains. A prefix
        // between zones would retain the previous value of a later slider.
        let prefix_boundary = |pos: usize| {
            use super::registry::{is_wrinkle_v2_stage, stage_exec_pos, StageId};
            if pos < EXEC_ORDER.len()
                && is_wrinkle_v2_stage(EXEC_ORDER[pos])
                && cache.stages.iter().flatten().any(|stage| {
                    matches!(&stage.data, StageData::Wrinkles323(_))
                })
            {
                stage_exec_pos(StageId::CrowFeet.index())
            } else {
                pos
            }
        };
        let save_pos = cache.composed_l2.as_deref().and_then(|(prev_s, prev_sub, _, _)| {
            (*prev_sub == sub_key).then(|| {
                EXEC_ORDER
                    .iter()
                    .position(|&idx| strengths[idx] != prev_s[idx])
                    .map(prefix_boundary)
                    .filter(|&pos| pos > 0)
            })?
        });
        let hit_prefix = cache.composed_l2_prefix.as_deref().and_then(
            |(p_s, p_sub, p_pos, p_rgb)| {
                (*p_sub == sub_key
                    && *p_pos <= EXEC_ORDER.len()
                    && prefix_boundary(*p_pos) == *p_pos
                    && p_rgb.len() == expected_len
                    && EXEC_ORDER[..*p_pos]
                        .iter()
                        .all(|&idx| strengths[idx] == p_s[idx]))
                .then(|| (*p_pos, p_rgb.clone()))
            },
        );
        let (start_pos, mut rgb) =
            if let Some(hit) = hit_prefix {
                hit
            } else {
                (0, cache.base_rgb_f32.as_ref().unwrap().clone())
            };
        let cw = cache.base.width as usize;
        let mut restore = makeup_protect::GroupRestore::default();

        for (pos, &stage_idx) in EXEC_ORDER.iter().enumerate().skip(start_pos) {
            // A prefix inside a protected group would lose its entry snapshot.
            if Some(pos) == save_pos && pos > start_pos && !restore.pending() {
                cache.composed_l2_prefix = Some(Box::new((
                    strengths,
                    sub_key,
                    pos,
                    rgb.clone(),
                )));
            }
            let degree = strengths[stage_idx];
            if degree != 0.0 {
                restore.begin(stage_idx, &strengths, cache.features.as_ref(), &rgb);
                apply_single_stage_mem_at(
                    &mut rgb,
                    cw,
                    cache.origin,
                    stage_idx,
                    &mut cache.stages[stage_idx],
                    cache.features.as_ref(),
                    &strengths,
                    sub,
                    view,
                    strict_upstream,
                    &crate::CancellationToken::default(),
                )?;
            }
            restore.finish(stage_idx, cache.features.as_ref(), &mut rgb, &cache.base.rgba, cw, [0, 0]);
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
            cache.features.as_ref(),
            strengths,
            sub,
            view,
            strict_upstream,
        )?
    };
    let l2_arc: Arc<[u8]> = Arc::from(composed);
    let l2_id = next_retouch_buffer_id();
    if l2_arc.len() <= L2_COMPOSED_CACHE_MAX_BYTES {
        cache.composed_l2_id = l2_id;
        cache.composed_l2 = Some(Box::new((strengths, sub_key, keep_tex_q, Arc::clone(&l2_arc))));
    } else {
        cache.composed_l2_id = 0;
        cache.composed_l2 = None;
    }
    Ok((l2_id, l2_arc))
}
