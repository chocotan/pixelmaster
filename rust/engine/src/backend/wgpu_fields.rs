//! Validate controls at the boundary between the SDK and the native GPU graph.
use crate::AdjustParams;
use crate::render_types::fields::check_ownership;
use anyhow::Result;
#[cfg(test)]
pub(crate) use crate::render_types::fields::{Disposition, FIELDS, GEOMETRY_FIELDS};
#[cfg(test)]
#[path = "wgpu_geometry_fields.rs"]
mod geometry;
#[cfg(test)]
#[path = "wgpu_geometry_fields_tests.rs"]
mod geometry_tests;
#[cfg(test)]
pub(crate) use geometry::intent_key as geometry_intent_key;

#[cfg(test)]
pub(crate) fn disposition(name: &str) -> Option<Disposition> {
    FIELDS
        .iter()
        .find(|(field, _)| *field == name)
        .map(|(_, class)| *class)
}

#[cfg(test)]
pub(crate) fn disposition_path(path: &str) -> Option<Disposition> {
    if path.starts_with("/crop/aspect/") {
        return Some(Disposition::LegacyNoOp(
            "crop aspect lock is metadata; rect and orientation determine the sampling affine",
        ));
    }
    disposition(path.trim_start_matches('/').split('/').next()?)
}
pub(crate) fn validate_supported(params: &AdjustParams, has_geometry: bool) -> Result<()> {
    let mut effective = *params;
    effective.canonicalize_reshape_sides()?;
    effective.normalize_reshape_key();
    check_ownership(&effective, has_geometry)
}
