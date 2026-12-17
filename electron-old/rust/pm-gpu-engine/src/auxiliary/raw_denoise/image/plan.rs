use super::{
    super::{job::ModelRuntimeMemory, PreparedRaw},
    ImageEpoch,
};
use crate::export::{SourceDescriptor, SourceWindow};
use anyhow::{ensure, Context, Result};
use pm_render_contract::{
    AiTransaction, AiTransform, ElementType, RenderExtent, SourceEncoding, TensorModel,
};

/// Reservations share the caller's ONE ledger with existing accepted images and
/// provider/session residents. Caller accounts shared raw/runtime residency once.
pub trait ImageLedger {
    fn reserve(&mut self, plan: &ImageMemoryPlan) -> Result<()>;
    fn release(&mut self, plan: &ImageMemoryPlan);
}
#[derive(Clone, Debug)]
pub struct ImageMemoryPlan {
    pub gpu_bytes: u64,
    pub host_bytes: u64,
    pub raw_host_bytes: u64,
    pub prediction_cache_bytes: u64,
    pub runtime: ModelRuntimeMemory,
    pub spool_bytes: u64,
}
#[derive(Clone,Debug,PartialEq)]
pub struct RawPublicationKey {
    pub epoch: ImageEpoch,
    pub dcp: Option<crate::raw_publication::dcp::DcpKey>,
    pub producer: Option<crate::raw_publication::RawRuntimeProducer>,
    pub runtime_host_bytes:u64,
    pub runtime_gpu_bytes:u64,
    pub amount_bits:u32,
}
pub struct RawImagePlan {
    pub(super) epoch: ImageEpoch,
    pub(super) edge: u32,
    pub(super) cache_bytes: u64,
    pub(super) runtime: ModelRuntimeMemory,
    dcp: Option<std::sync::Arc<crate::raw_publication::dcp::PreparedDcp>>,
    producer: Option<crate::raw_publication::RawRuntimeProducer>,
}
impl RawImagePlan {
    pub fn new(
        epoch: ImageEpoch,
        edge: u32,
        cache_bytes: u64,
        runtime: ModelRuntimeMemory,
    ) -> Result<Self> {
        epoch.transaction.validate()?;
        epoch.metadata.validate(epoch.raw)?;
        ensure!(
            epoch.transaction.model == TensorModel::RawNindBayer
                && epoch.transaction.source_id == epoch.raw.source_id
                && epoch.transaction.source_revision == epoch.raw.revision,
            "RAW image transaction/source mismatch"
        );
        ensure!(
            edge > 0
                && edge <= 1024
                && cache_bytes >= 16 * 1024 * 1024
                && runtime.host_bytes > 0
                && epoch.model.session > 0
                && epoch.model.weights_sha256 != [0; 32],
            "RAW image requires bounded ROI/cache and explicit session/runtime identity"
        );
        let plan = Self {
            epoch,
            edge,
            cache_bytes,
            runtime,
            dcp: None,
            producer: None,
        };
        plan.memory_plan()?;
        Ok(plan)
    }
    /// Attach CPU-prepared matrices/LUTs only; all pixel evaluation stays on GPU.
    /// The original reader must be the exact successful profiled source for this key.
    pub fn with_dcp(mut self, profile:std::sync::Arc<crate::raw_publication::dcp::PreparedDcp>)->Result<Self> {
        let k=profile.key();
        ensure!(k.source==(self.epoch.raw.source_id,self.epoch.raw.revision) && k.crop==self.epoch.metadata.crop,
            "prepared DCP belongs to another source/crop");
        self.dcp=Some(profile);self.memory_plan()?;Ok(self)
    }
    pub fn dcp(&self)->Option<&std::sync::Arc<crate::raw_publication::dcp::PreparedDcp>> {self.dcp.as_ref()}
    pub fn publication_key(&self,amount:f32)->Result<RawPublicationKey> {
        ensure!(amount.is_finite()&&(0.0..=1.0).contains(&amount),"invalid RAW publication amount key");
        Ok(RawPublicationKey{epoch:self.epoch.clone(),dcp:self.dcp.as_ref().map(|p|p.key().clone()),
            producer:self.producer.clone(),runtime_host_bytes:self.runtime.host_bytes,
            runtime_gpu_bytes:self.runtime.gpu_bytes,amount_bits:amount.to_bits()})
    }
    pub fn with_runtime_producer(mut self,producer:crate::raw_publication::RawRuntimeProducer)->Result<Self> {
        ensure!(!producer.provider.is_empty() && producer.runtime_sha256!=[0;32]
            && producer.artifact_dependency_sha256!=[0;32],"invalid actual RAW runtime producer");
        self.producer=Some(producer);Ok(self)
    }
    pub fn runtime_producer(&self)->Option<&crate::raw_publication::RawRuntimeProducer> {self.producer.as_ref()}
    pub fn epoch(&self) -> &ImageEpoch {
        &self.epoch
    }
    pub fn descriptor(&self) -> SourceDescriptor {
        let c = self.epoch.metadata.crop;
        SourceDescriptor {
            extent: RenderExtent {
                width: c[2],
                height: c[3],
            },
            identity: (self.epoch.raw.source_id, self.epoch.transaction.ai_revision),
            encoding: SourceEncoding::LinearSrgb,
            element_type: ElementType::F32,
        }
    }
    pub fn windows(&self) -> impl Iterator<Item = SourceWindow> + '_ {
        let c = self.epoch.metadata.crop;
        (0..c[3]).step_by(self.edge as usize).flat_map(move |y| {
            (0..c[2])
                .step_by(self.edge as usize)
                .map(move |x| SourceWindow {
                    origin: [x, y],
                    extent: RenderExtent {
                        width: self.edge.min(c[2] - x),
                        height: self.edge.min(c[3] - y),
                    },
                })
        })
    }
    pub(super) fn prepared(&self, w: SourceWindow) -> Result<PreparedRaw> {
        PreparedRaw::new(
            self.epoch.raw,
            &self.epoch.metadata,
            [w.origin[0], w.origin[1], w.extent.width, w.extent.height],
        )
    }
    pub(super) fn transaction(
        &self,
        p: &PreparedRaw,
        tile: usize,
        request_id: u64,
    ) -> Result<AiTransaction> {
        let [x, y] = p.tile_origin(tile)?;
        let mut t = self.epoch.transaction.clone();
        t.request_id = request_id;
        t.transform = AiTransform {
            identity: tile as u64 + 1,
            output_width: self.epoch.raw.width,
            output_height: self.epoch.raw.height,
            source_from_output: [1.0, 0.0, (x * 2) as f32, 0.0, 1.0, (y * 2) as f32],
        };
        t.validate()?;
        Ok(t)
    }
    pub fn memory_plan(&self) -> Result<ImageMemoryPlan> {
        let c = self.epoch.metadata.crop;
        let p = self.prepared(SourceWindow {
            origin: [0, 0],
            extent: RenderExtent {
                width: c[2].min(self.edge),
                height: c[3].min(self.edge),
            },
        })?;
        let r = p.resource_plan();
        let sum = |v: &[u64]| {
            v.iter().try_fold(0u64, |a, b| {
                a.checked_add(*b).context("image accounting overflow")
            })
        };
        Ok(ImageMemoryPlan {
            gpu_bytes: sum(&[
                r.total_bytes,
                r.readback_bytes,
                (r.raw_bytes + r.prediction_bytes).max(r.base_bytes) + 1024,
                self.runtime.gpu_bytes,
                self.dcp.as_ref().map_or(0,|p|p.gpu_bytes()),
            ])?,
            // Includes raw resident, cache, gather, original, GPU readback Vec/Arc,
            // model input/output copies and transient insertion/eviction payloads.
            host_bytes: sum(&[
                self.epoch.raw.byte_len,
                self.cache_bytes,
                r.raw_bytes,
                8192,
                3 * r.input_bytes,
                4 * r.prediction_bytes,
                4 * r.base_bytes,
                self.runtime.host_bytes,
                self.dcp.as_ref().map_or(0,|p|p.host_bytes()),
            ])?,
            raw_host_bytes: self.epoch.raw.byte_len,
            prediction_cache_bytes: self.cache_bytes,
            runtime: self.runtime,
            spool_bytes: u64::from(c[2]) * u64::from(c[3]) * 16,
        })
    }
}
