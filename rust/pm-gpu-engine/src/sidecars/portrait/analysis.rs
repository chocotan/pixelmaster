//! Host analysis shares one immutable original-source mip across face selections.
use super::*;
use crate::passes::skin_tone::{measure_skin_mean, SkinMeanMask, SkinMeanPixels, SkinMeanSource};
use crate::passes::portrait_beauty::statistics::{measure_portrait_statistics, PortraitStatistics, StatisticsKey, StatisticsMask, StatisticsOrigin, StatisticsSource};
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
    pub poses: Option<[FacePose; 4]>,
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
        let poses = (semantics.metadata.channels == 68)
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
            if semantics.metadata.channels == 68 { ai_revision } else { 0 },
            active_face, StatisticsOrigin::Original,
        )?;
        fn mask(slot: &MaskSlot) -> StatisticsMask<'_> { StatisticsMask {
            extent: [slot.metadata.width, slot.metadata.height], channels: slot.metadata.channels,
            bytes: &slot.host,
        } }
        let beauty_statistics = measure_portrait_statistics(
            StatisticsSource { pixels: SkinMeanSource { extent: mip.extent, pixels: SkinMeanPixels::LinearF32(&mip.pixels) }, origin: StatisticsOrigin::Original },
            Some(mask(face)), (semantics.metadata.channels == 68).then(|| mask(semantics)), statistics_key,
        )?.map(Arc::new);
        let analysis = Analysis {
            key,
            statistics_key,
            beauty_statistics,
            statistics,
            poses,
        };
        self.analysis = Some(analysis.clone());
        Ok(analysis)
    }
}
