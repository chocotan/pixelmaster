//! Owned RAW v2 product boundary. Session inference never holds BackendState.
use super::*;
use pm_gpu_engine::{aux::{ai_region::HostTensorBridge,raw_denoise::image::{ImageEpoch,RawImagePlan}},
    passes::raw_publication::{PreparedRawSource,RawAmountRequest,RawHostBudget,RawPublicationRequest,RawReauthorizationRequest,RawResidentMemory,RawSourceStamp,SourceLineage}};
use std::sync::Arc;
impl WgpuBackend {
    pub fn raw_source_stamp(&self)->Result<RawSourceStamp> {self.engine.raw_source_stamp()}
    pub fn reserve_raw_runtime(&self,plan:&RawImagePlan,host:&RawHostBudget)->Result<Arc<crate::backend::raw_owned::RawSessionMemory>> {
        self.engine.reserve_raw_runtime(plan,host)
    }
    pub fn reserve_raw_for_runtime(&self,plan:&RawImagePlan,host:&RawHostBudget,runtime:Arc<crate::backend::raw_owned::RawSessionMemory>)->Result<Arc<RawResidentMemory>> {
        self.engine.reserve_raw_for_runtime(plan,host,runtime)
    }
    pub fn reserve_raw_residents(&self,plan:&RawImagePlan,host:&RawHostBudget)->Result<Arc<RawResidentMemory>> {
        self.engine.reserve_raw_residents(plan,host)
    }
    pub fn prepare_raw_publication(&self,r:RawPublicationRequest<'_>)->Result<PreparedRawSource<'_>> {
        {
            let state=self.state()?;let source=state.source.context("RAW needs accepted developed original")?;
            ensure!(source.encoding==crate::SourceEncoding::LinearSrgb
                && [source.width,source.height]==[r.plan.epoch().metadata.crop[2],r.plan.epoch().metadata.crop[3]],
                "RAW original crop/encoding differs from product source");
        }
        self.engine.prepare_raw_publication(r.plan,r.bridge,r.executor,r.raw,r.original,r.paths,r.amount,r.budget,r.residents,r.pristine,r.guard)
    }
    pub fn reauthorize_raw_source(&self,r:RawReauthorizationRequest<'_>)->Result<SourceLineage> {
        let _parent=self.state()?;
        self.engine.reauthorize_raw_source(r)
    }
    pub fn prepare_raw_amount(&self,r:RawAmountRequest<'_>)->Result<PreparedRawSource<'_>> {
        self.engine.prepare_raw_amount(r.lineage,r.bridge,r.amount,r.path,r.budget,r.guard)
    }
    pub fn publish_raw_source(&self,p:PreparedRawSource<'_>,bridge:&HostTensorBridge,guard:&mut dyn FnMut(&ImageEpoch)->Result<()>)->Result<SourceLineage> {
        let mut parent=self.state()?;let amount=p.amount();
        let lineage=self.engine.publish_raw_source(p,bridge,guard)?;
        parent.raw_amount=Some(amount);Ok(lineage)
    }
}
