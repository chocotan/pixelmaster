use super::JobSnapshot;
use crate::{
    graph::node::fingerprint,
    passes::s1_geometry::{window::WholeSourceMip, OpticalLutBinding},
    uniforms::geometry::GeometryParams,
};
use anyhow::{ensure, Result};
/// Material identity of ORIGINAL S1 F32 fields, independent of the consumer's tile grid.
/// R/O/W remain in each window node key; the full producer includes real source/warp/optical/AI/shader/device pins.
pub fn source_fields_producer(
    snapshot: &JobSnapshot,
    geometry: GeometryParams,
    mip: WholeSourceMip,
) -> Result<u64> {
    source_fields_producer_with_optical(snapshot, geometry, mip, None)
}
pub fn source_fields_producer_with_optical(
    snapshot: &JobSnapshot,
    geometry: GeometryParams,
    mip: WholeSourceMip,
    optical_lut: Option<OpticalLutBinding<'_>>,
) -> Result<u64> {
    snapshot.validate()?;
    let optical = optical_lut.map(|o| (o.revision, o.content_hash));
    let key = fingerprint(&(
        "source-fields-f32",
        snapshot.revisions.source_id,
        snapshot.revisions.source_revision,
        snapshot.revisions.geometry_revision,
        geometry,
        mip,
        optical,
        [
            snapshot.pins.source,
            snapshot.pins.warp,
            snapshot.pins.local_masks,
            snapshot.pins.ai_aux,
            snapshot.pins.shaders,
            snapshot.pins.executable,
            snapshot.pins.device,
        ],
    ));
    ensure!(key != 0, "source-fields producer hash is zero");
    Ok(key)
}
