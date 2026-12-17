//! Retained native source materials stay under their original host/reader leases.
use super::*;
use crate::aux::raw_denoise::image::RawPublicationKey;

pub(super) struct PublishedSource {
    pub material: crate::passes::s0_source_pyramid::RetainedSource,
    pub key: RawPublicationKey,
}
impl PublishedSource {
    pub(super) fn rebind_pristine(&self, key: RawPublicationKey) -> Result<Self> {
        let mut old_dcp = self.key.dcp.clone();
        if let (Some(old), Some(new)) = (&mut old_dcp, &key.dcp) {
            old.prepared_revision = new.prepared_revision;
        }
        ensure!(self.key.amount_bits == 0f32.to_bits() && key.amount_bits == 0f32.to_bits()
            && self.key.epoch.raw == key.epoch.raw && self.key.epoch.metadata == key.epoch.metadata
            && old_dcp == key.dcp, "RAW pristine source/development/DCP identity changed");
        Ok(Self { material: self.material.source().retain_material(), key })
    }
}
pub(super) fn retained_source(
    key: &RawPublicationKey,
    original: &Arc<PublishedSource>,
    reusable: Option<&Arc<PublishedSource>>,
) -> Result<Option<Arc<PublishedSource>>> {
    if f32::from_bits(key.amount_bits) == 0. {
        ensure!(original.key == *key, "RAW pristine source publication key changed");
        Ok(Some(original.clone()))
    } else {
        Ok(reusable.filter(|source| source.key == *key).cloned())
    }
}

#[cfg(test)]
#[path = "material_tests.rs"]
mod tests;
