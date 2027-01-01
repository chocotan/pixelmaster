use super::{custom_document::CustomProducer, SidecarStore};
use crate::{revision_snapshot::NativeSidecarWitness, uniforms::skin::ActiveFace};
impl SidecarStore {
    pub(crate) fn revision_witness(&self) -> NativeSidecarWitness {
        NativeSidecarWitness {
            source: self.source.expect("snapshot requires an accepted source"),
            mask_bank: self.revision,
            ai_mask: self.ai_revision,
            portrait_mask: self.portrait.revision,
            active_face: match self.portrait.active_face {
                ActiveFace::All => -1,
                ActiveFace::Index(i) => i as i32,
            },
            geometry: self.warp.slot.revision(),
            optical_lut: self.optical.revision(),
            relight: self.relight.revision(),
            local_curve: self.color.revision,
            repair: self.repair.revision(),
            repair_strength_bits: self.repair.strength.to_bits(),
            analysis_key: self.portrait.analysis.as_ref().map(|a| a.key),
            statistics_key: self.portrait.analysis.as_ref().map(|a| a.statistics_key),
            custom_key: self.custom.as_ref().and_then(|p| match p {
                CustomProducer::Document(doc) => doc.resident.as_ref().map(|r| r.key),
                CustomProducer::Bank(_) => None,
            }),
            local_data_key: self.color.data_key(),
        }
    }
}
