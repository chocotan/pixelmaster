//! Read-only native identities. These are independent producer domains, never AOT epochs.
use crate::{
    aux::custom_mask::MaskKey, graph::node::NodeKey,
    passes::portrait_beauty::statistics::StatisticsKey, WgpuRenderEngine,
};
use anyhow::{anyhow, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuRevisionWitness {
    pub source_content: (u64, u64, u64),
    pub sidecars: NativeSidecarWitness,
    pub graph_keys: Vec<NodeKey>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSidecarWitness {
    pub source: (u64, u64),
    pub mask_bank: u64,
    pub ai_mask: u64,
    pub portrait_mask: u64,
    pub active_face: i32,
    pub geometry: u64,
    pub optical_lut: u64,
    pub relight: u64,
    pub local_curve: u64,
    pub repair: u64,
    pub repair_strength_bits: u32,
    pub analysis_key: Option<u64>,
    pub statistics_key: Option<StatisticsKey>,
    pub custom_key: Option<MaskKey>,
    pub local_data_key: Option<u64>,
}
impl WgpuRenderEngine {
    /// One existing inner lock covers source content, published producers and accepted graph keys.
    /// Does not create a pipeline, worker, mip, analysis, or GPU resource.
    pub fn revision_snapshot(&self) -> Result<Option<GpuRevisionWitness>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Some(source) = inner.source.as_ref() else {
            return Ok(None);
        };
        Ok(Some(GpuRevisionWitness {
            source_content: source.content_identity(),
            sidecars: match &inner.private_file_cache {
                Some(saved) => saved.sidecars().witness(&inner.sidecars),
                None => inner.sidecars.revision_witness(),
            },
            graph_keys: inner.private_file_cache.as_ref().map_or(&inner.graph, |saved| saved.graph()).cache.accepted_keys(),
        }))
    }
}
