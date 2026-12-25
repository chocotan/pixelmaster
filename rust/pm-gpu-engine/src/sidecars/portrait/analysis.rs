//! Host analysis shares one immutable original-source mip across face selections.
use super::*;
use crate::passes::skin_tone::{measure_skin_mean, SkinMeanMask, SkinMeanPixels, SkinMeanSource};
use crate::passes::portrait_beauty::statistics::{measure_portrait_statistics, PortraitStatistics, StatisticsKey, StatisticsMask, StatisticsOrigin, StatisticsSource};
use pm_render_contract::gpu_abi::MakeupSlotMask;
use pm_render_contract::semantics::{
    face_selection_coverage, FaceMaskChannel, LocalToneSemantic, BANK_STRIDE, FACE_MASK_CHANNELS,
    Bank, FACE_PROTECTION, PERSON_SLOTS,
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
    pub selected_slot_mask: u64,
}

/// Face IDs are not slot IDs. Match the selected SDK planes exactly, ignoring the pouch lane.
pub(crate) fn resolve_selected_slot_mask(
    active_face: ActiveFace,
    face_extent: [u32; 2],
    face_rgba: &[u8],
    sem_extent: [u32; 2],
    sem_channels: u32,
    sem_bytes: &[u8],
) -> u64 {
    if active_face == ActiveFace::All {
        return MakeupSlotMask::UNIFORM_ALL;
    }
    let [width, height] = sem_extent.map(|n| n as usize);
    let Some(bank) = Bank::new(sem_bytes, width, height) else {
        return MakeupSlotMask::UNIFORM_NONE;
    };
    if face_extent != sem_extent || bank.channels() != sem_channels
        || face_rgba.len() != width * height * FACE_MASK_CHANNELS
    {
        return MakeupSlotMask::UNIFORM_NONE;
    }
    // Counting nonzero pixels also detects selected coverage outside a candidate ROI.
    let covered = face_rgba.chunks_exact(FACE_MASK_CHANNELS)
        .filter(|f| f[0] | f[1] | f[2] != 0).count();
    if covered == 0 {
        return MakeupSlotMask::UNIFORM_NONE;
    }
    let mut bits = 0u64;
    let mut has_skin = false;
    for slot in 0..bank.slots() {
        let [x0, y0, x1, y1] = bank.rect(slot);
        let mut matched = 0;
        let mut exact = true;
        for px in (y0..y1).flat_map(|y| y * width + x0..y * width + x1) {
            let s = bank.slot(px, slot);
            let cov = face_selection_coverage(
                s[LocalToneSemantic::FaceSkin.as_usize()],
                s[LocalToneSemantic::NeckSkin.as_usize()],
            );
            let body = s[LocalToneSemantic::BodySkin.as_usize()];
            has_skin |= (cov | body) != 0;
            let prot = FACE_PROTECTION.iter().map(|sem| s[sem.as_usize()]).max().unwrap_or(0);
            let f = &face_rgba[px * FACE_MASK_CHANNELS..];
            if f[FaceMaskChannel::FaceSkinAndNeck.as_usize()] != cov
                || f[FaceMaskChannel::BodySkin.as_usize()] != body
                || f[FaceMaskChannel::Protection.as_usize()] != prot
            {
                exact = false;
            }
            if !exact && (has_skin || sem_channels != BANK_STRIDE as u32) {
                break;
            }
            matched += usize::from((cov | body | prot) != 0);
        }
        if exact && matched == covered {
            bits |= 1u64 << slot;
        }
    }
    // Preserve legacy synthetic dense banks with only feature planes (e.g. teeth).
    if bits == 0 && !has_skin && sem_channels == BANK_STRIDE as u32 {
        return MakeupSlotMask::UNIFORM_ALL;
    }
    MakeupSlotMask::from_slot_bits(bits).to_uniform_u64()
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
        let poses = semantics.metadata.is_semantic()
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
            if semantics.metadata.is_semantic() { ai_revision } else { 0 },
            active_face, StatisticsOrigin::Original,
        )?;
        fn mask(slot: &MaskSlot) -> StatisticsMask<'_> { StatisticsMask {
            extent: [slot.metadata.width, slot.metadata.height], channels: slot.metadata.channels,
            bytes: &slot.host,
        } }
        let beauty_statistics = measure_portrait_statistics(
            StatisticsSource { pixels: SkinMeanSource { extent: mip.extent, pixels: SkinMeanPixels::LinearF32(&mip.pixels) }, origin: StatisticsOrigin::Original },
            Some(mask(face)), semantics.metadata.is_semantic().then(|| mask(semantics)), statistics_key,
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
