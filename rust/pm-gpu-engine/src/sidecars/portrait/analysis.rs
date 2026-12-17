//! Host analysis shares one immutable original-source mip across face selections.
use super::*;
use crate::passes::skin_tone::{measure_skin_mean, SkinMeanMask, SkinMeanPixels, SkinMeanSource};
use crate::passes::portrait_beauty::statistics::{measure_portrait_statistics, PortraitStatistics, StatisticsKey, StatisticsMask, StatisticsOrigin, StatisticsSource};
use pm_render_contract::gpu_abi::MakeupSlotMask;
use pm_render_contract::semantics::{
    face_selection_coverage, FaceMaskChannel, LocalToneSemantic, BANK_STRIDE, FACE_MASK_CHANNELS,
    FACE_PROTECTION, PERSON_SLOTS, SEMANTICS_PER_SLOT,
};
use std::sync::Arc;
pub(super) struct SourceMip {
    identity: (u64,u64,u64),
    extent: [u32; 2],
    pixels: Arc<[[f32; 4]]>,
}
impl SourceMip {pub(super) fn retained_host_bytes(&self)->u64 {self.pixels.len()as u64*16}}
#[derive(Clone)]
pub(crate) struct Analysis {
    pub key: u64,
    pub statistics_key: StatisticsKey,
    pub beauty_statistics: Option<Arc<PortraitStatistics>>,
    pub statistics: Option<SkinToneStats>,
    pub poses: Option<[FacePose; PERSON_SLOTS]>,
    pub selected_slot_mask: u32,
}

/// Resolve which 4-person semantic slot(s) (bitmask `1 << slot`) correspond to the SDK's
/// selected `face_rgba` bank. Returns `MakeupSlotMask::ALL_SLOTS_BITS` (`0xF`) for
/// `ActiveFace::All` or synthetic masks that do not mirror a specific slot, and
/// `MakeupSlotMask::UNIFORM_NONE` (`0x10`, zero slots enabled) when an explicit selection has
/// empty face coverage (unmapped face).
pub(crate) fn resolve_selected_slot_mask(
    active_face: ActiveFace,
    face_extent: [u32; 2],
    face_rgba: &[u8],
    sem_extent: [u32; 2],
    sem_channels: u32,
    sem_bytes: &[u8],
) -> u32 {
    if matches!(active_face, ActiveFace::All) {
        return MakeupSlotMask::ALL_SLOTS_BITS;
    }
    let pixels = (face_extent[0] as usize).saturating_mul(face_extent[1] as usize);
    if pixels == 0
        || sem_channels != BANK_STRIDE as u32
        || face_extent != sem_extent
        || face_rgba.len() != pixels.saturating_mul(FACE_MASK_CHANNELS)
        || sem_bytes.len() != pixels.saturating_mul(BANK_STRIDE)
    {
        return MakeupSlotMask::ALL_SLOTS_BITS;
    }
    let any_face_px = face_rgba.chunks_exact(FACE_MASK_CHANNELS).any(|px| {
        (px[FaceMaskChannel::FaceSkinAndNeck.as_usize()]
            | px[FaceMaskChannel::Protection.as_usize()]
            | px[FaceMaskChannel::BodySkin.as_usize()])
            != 0
    });
    if !any_face_px {
        return MakeupSlotMask::None.to_uniform_u32();
    }
    let mut slot_mask = 0u8;
    let mut has_real_skin_or_body = false;
    for slot in 0..PERSON_SLOTS {
        let base_off = slot * SEMANTICS_PER_SLOT;
        let mut matches = true;
        for px in 0..pixels {
            let f = &face_rgba[px * FACE_MASK_CHANNELS..px * FACE_MASK_CHANNELS + FACE_MASK_CHANNELS];
            let s = &sem_bytes[px * BANK_STRIDE + base_off..px * BANK_STRIDE + base_off + SEMANTICS_PER_SLOT];
            // Exact match with `pm-sdk/src/masks.rs` (`face_selection_coverage(FaceSkin, NeckSkin)`,
            // `BodySkin`, `FACE_PROTECTION`).
            let cov = face_selection_coverage(
                s[LocalToneSemantic::FaceSkin.as_usize()],
                s[LocalToneSemantic::NeckSkin.as_usize()],
            );
            let body = s[LocalToneSemantic::BodySkin.as_usize()];
            if (cov | body) != 0 {
                has_real_skin_or_body = true;
            }
            if f[FaceMaskChannel::FaceSkinAndNeck.as_usize()] != cov
                || f[FaceMaskChannel::BodySkin.as_usize()] != body
            {
                matches = false;
                if has_real_skin_or_body {
                    break;
                }
            } else {
                let mut prot = 0u8;
                for &sem in &FACE_PROTECTION {
                    prot = prot.max(s[sem.as_usize()]);
                }
                if f[FaceMaskChannel::Protection.as_usize()] != prot {
                    matches = false;
                    if has_real_skin_or_body {
                        break;
                    }
                }
            }
        }
        if matches {
            slot_mask |= 1u8 << slot;
        }
    }
    if slot_mask != 0 {
        MakeupSlotMask::from_slot_bits(slot_mask).to_uniform_u32()
    } else if has_real_skin_or_body {
        // Explicit face selection failed to match any real semantic slot: never fall back to all 4 slots.
        MakeupSlotMask::None.to_uniform_u32()
    } else {
        // Synthetic unit-test bank without skin/body planes (e.g. teeth-only test fixture).
        MakeupSlotMask::ALL_SLOTS_BITS
    }
}
impl PortraitStore {
    pub(super) fn analyze(
        &mut self,
        source: &SourcePyramid,
        semantics: &MaskSlot,
        ai_revision: u64,
        active_face: ActiveFace,
    ) -> Result<Analysis> {
        let key = fingerprint(&(
            source.content_identity(),
            self.revision,
            ai_revision,
            match active_face {
                ActiveFace::All => -1i64,
                ActiveFace::Index(i) => i64::from(i),
            },
        ));
        if let Some(analysis) = self.analysis.as_ref().filter(|a| a.key == key) {
            return Ok(analysis.clone());
        }
        if self.source_mip.as_ref().is_none_or(|m|m.identity!=source.content_identity()) {
            let upload = source.guide_source()?;
            let pixels: Vec<_> = upload
                .bytes
                .chunks_exact(16)
                .map(|p| {
                    std::array::from_fn(|c| {
                        f32::from_le_bytes(p[c * 4..c * 4 + 4].try_into().unwrap())
                    })
                })
                .collect();
            self.source_mip = Some(SourceMip {
                identity: source.content_identity(),
                extent: [upload.width, upload.height],
                pixels: pixels.into(),
            });
        }
        let mip=self.source_mip.as_ref().unwrap();
        let face = self
            .face
            .as_ref()
            .expect("portrait analysis requires explicit face mask");
        let statistics = measure_skin_mean(
            SkinMeanSource {
                extent: mip.extent,
                pixels: SkinMeanPixels::LinearF32(&mip.pixels),
            },
            Some(SkinMeanMask {
                extent: [face.metadata.width, face.metadata.height],
                rgba: &face.host,
                active_face,
            }),
        )?
        .map(|m| m.statistics);
        let poses = (semantics.metadata.channels == BANK_STRIDE as u32)
            .then(|| {
                portrait_pose::measure(
                    semantics.metadata,
                    &semantics.host,
                    [source.width, source.height],
                )
            })
            .transpose()?;
        // Spatial S2/repair do not change S3_STATS_HOST: NativeSourceBridge uses
        // original (or an accepted AI-denoise source), never rendered S2 pixels.
        let statistics_key = StatisticsKey::new(
            [source.identity.0, source.identity.1], source.content_identity().2.max(source.identity.1), self.revision,
            if semantics.metadata.channels == BANK_STRIDE as u32 { ai_revision } else { 0 },
            active_face, StatisticsOrigin::Original,
        )?;
        fn mask(slot: &MaskSlot) -> StatisticsMask<'_> { StatisticsMask {
            extent: [slot.metadata.width, slot.metadata.height], channels: slot.metadata.channels,
            bytes: &slot.host,
        } }
        let beauty_statistics = measure_portrait_statistics(
            StatisticsSource { pixels: SkinMeanSource { extent: mip.extent, pixels: SkinMeanPixels::LinearF32(&mip.pixels) }, origin: StatisticsOrigin::Original },
            Some(mask(face)), (semantics.metadata.channels == BANK_STRIDE as u32).then(|| mask(semantics)), statistics_key,
        )?.map(Arc::new);
        let selected_slot_mask = resolve_selected_slot_mask(
            active_face,
            [face.metadata.width, face.metadata.height],
            &face.host,
            [semantics.metadata.width, semantics.metadata.height],
            semantics.metadata.channels,
            &semantics.host,
        );
        let analysis = Analysis {
            key,
            statistics_key,
            beauty_statistics,
            statistics,
            poses,
            selected_slot_mask,
        };
        self.analysis = Some(analysis.clone());
        Ok(analysis)
    }
}
