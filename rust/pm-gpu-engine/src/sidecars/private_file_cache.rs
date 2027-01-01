//! Accepted derived owners are separate from the live source/tool producers.
use super::{custom_document::Resident, local_color::ColorStore, person_mask::PersonMask, portrait::PortraitCache, SidecarStore};
use crate::{revision_snapshot::NativeSidecarWitness, texture_pool::{ExternalReservation, TexturePool}};
use anyhow::{ensure, Result};

pub(crate) struct SavedSidecarCache {
    producer: NativeSidecarWitness,
    portrait: PortraitCache,
    person: PersonMask,
    custom: Option<Resident>,
    color: ColorStore,
    reservation: ExternalReservation,
}
impl SavedSidecarCache {
    pub(crate) fn check_curve_lut(&self, lut: &[[f32; 4]]) -> Result<()> {
        ensure!(self.color.accepts_private_lut(lut), "external local curve update conflicts with private file export");
        Ok(())
    }
    pub(crate) fn matches_producers(&self, live: &SidecarStore) -> bool {
        let a = &self.producer;
        let b = live.revision_witness();
        (a.source, a.mask_bank, a.ai_mask, a.portrait_mask, a.active_face, a.geometry, a.optical_lut, a.relight, a.repair, a.repair_strength_bits)
            == (b.source, b.mask_bank, b.ai_mask, b.portrait_mask, b.active_face, b.geometry, b.optical_lut, b.relight, b.repair, b.repair_strength_bits)
    }
    pub(crate) fn witness(&self, live: &SidecarStore) -> NativeSidecarWitness {
        let mut witness = live.revision_witness();
        (witness.analysis_key, witness.statistics_key) = self.portrait.analysis_keys();
        witness.custom_key = self.custom.as_ref().map(|r| r.key);
        witness.local_data_key = self.color.data_key();
        witness.local_curve = self.color.revision;
        witness
    }
    pub(crate) fn discard(mut self, pool: &mut TexturePool) {
        self.person.trim(pool);
    }
    pub(crate) fn restore(self, live: &mut SidecarStore, pool: &mut TexturePool) -> Result<bool> {
        let unchanged = self.matches_producers(live);
        let Self { producer, portrait, mut person, custom, color, reservation } = self;
        if producer.ai_mask == live.ai_revision {
            live.person.commit(person, pool);
        } else { person.trim(pool); }
        // Never replace a newer external mask/repair producer's derived publication.
        let now = live.revision_witness();
        if (producer.ai_mask, producer.portrait_mask, producer.active_face, producer.repair)
            == (now.ai_mask, now.portrait_mask, now.active_face, now.repair) {
            live.portrait.restore_cache(portrait);
        }
        if (producer.mask_bank, producer.ai_mask) == (now.mask_bank, now.ai_mask) {
            if let Some(current) = &mut live.custom { current.restore_document_cache(custom); }
        }
        live.color = color;
        // The old direct buffers/textures were charged by this token, not by the live aggregate.
        drop(reservation);
        pool.reserve_sidecars(live.gpu_bytes())?;
        Ok(unchanged)
    }
}
impl SidecarStore {
    pub(crate) fn take_private_file_cache(&mut self, pool: &mut TexturePool) -> Result<SavedSidecarCache> {
        pool.reserve_sidecars(self.gpu_bytes())?;
        let producer = self.revision_witness();
        let portrait = self.portrait.take_cache();
        let person = std::mem::take(&mut self.person);
        let custom = self.custom.as_mut().and_then(|c| c.take_document_cache());
        let private_color = self.color.private_plan();
        let color = std::mem::replace(&mut self.color, private_color);
        let bytes = portrait.bytes() + custom.as_ref().map_or(0, |r| r.bytes()) + color.bytes();
        let reservation = pool.retain_sidecars(bytes).expect("derived caches are part of the accepted sidecar aggregate");
        Ok(SavedSidecarCache { producer, portrait, person, custom, color, reservation })
    }
}
