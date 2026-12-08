//! RAW publication v2: v1 receipts accept the first source; retained parent-owned
//! cleaned evidence authorizes amount changes without reviving receipts or NN.
mod budget;
pub mod dcp;
mod quota;
mod spool;
mod prepare;
mod replay;
mod publish;
mod reauthorize;
#[cfg(test)] mod tests;
#[cfg(test)] mod gpu_tests;
#[cfg(test)] mod lease_tests;
pub use budget::{RawHostBudget,RawHostReservation,RawPublicationBudget,RawResidentMemory,RawSessionMemory,RawOnlyResident,RawRuntimeProducer};
pub use quota::RawDiskQuota;
use crate::{aux::{ai_region::{HostTensorBridge,OwnedModelExecutor},raw_denoise::{image::{ImageEpoch,ImageLedger,ImageMemoryPlan,RawImageCandidate,RawImagePlan,RawImageReplay},RawDenoisePass}},
    core_resources::CoreResources,export::{SourceDescriptor,SourceReader,SourceWindow},
    passes::s0_source_pyramid::SourcePyramid,Inner,WgpuRenderEngine};
pub use crate::passes::s0_source_pyramid::SharedSourceReader;
use anyhow::{anyhow,ensure,Context,Result};
use pm_render_contract::{ElementType,RenderExtent};
use std::{path::PathBuf,sync::{Arc,Mutex}};

pub struct RawPublicationRequest<'a> {
    pub plan:RawImagePlan,pub bridge:&'a HostTensorBridge,pub executor:&'a mut dyn OwnedModelExecutor,
    pub raw:&'a [u16],pub original:SharedSourceReader,pub paths:&'a RawPublicationPaths,pub amount:f32,
    pub budget:&'a RawPublicationBudget,pub residents:Arc<RawResidentMemory>,
    pub guard:&'a mut dyn FnMut(&ImageEpoch)->Result<()>,
}
pub struct RawAmountRequest<'a> {
    pub lineage:&'a SourceLineage,pub bridge:&'a HostTensorBridge,pub amount:f32,pub path:&'a std::path::Path,
    pub budget:&'a RawPublicationBudget,pub guard:&'a mut dyn FnMut(&ImageEpoch)->Result<()>,
}
pub struct RawReauthorizationRequest<'a> {
    pub lineage:&'a SourceLineage,pub bridge:&'a HostTensorBridge,pub epoch:ImageEpoch,
    pub guard:&'a mut dyn FnMut(&ImageEpoch)->Result<()>,
}
#[derive(Clone,Copy,Debug,Eq,PartialEq)]
pub struct RawSourceStamp { pub content:(u64,u64,u64), pub auxiliary:u64 }
#[derive(Clone,Debug)]
pub struct RawPublicationPaths { pub cleaned:PathBuf,pub replay:PathBuf }
struct LineageEvidence {
    plan:Arc<RawImagePlan>,original:SharedSourceReader,
    cleaned:Mutex<spool::CleanedEvidence>,residents:Arc<RawResidentMemory>,
}
/// Non-forgeable parent authorization. Constructed only after v1 receipt acceptance.
/// The source reader also retains this evidence and its disk/raw/session charges.
#[derive(Clone)]
pub struct SourceLineage { evidence:Arc<LineageEvidence>, accepted:RawSourceStamp, epoch:ImageEpoch }
impl SourceLineage {
    pub fn epoch(&self)->&ImageEpoch {&self.epoch}
    pub fn accepted_stamp(&self)->RawSourceStamp {self.accepted}
    pub fn dcp_key(&self)->Option<&dcp::DcpKey> {self.evidence.plan.dcp().map(|p|p.key())}
    pub fn runtime(&self)->&Arc<RawSessionMemory> {self.evidence.residents.session()}
    pub fn publication_key(&self,amount:f32)->Result<crate::aux::raw_denoise::image::RawPublicationKey> {
        let mut key=self.evidence.plan.publication_key(amount)?;key.epoch=self.epoch.clone();Ok(key)
    }
    pub fn check_dcp_key(&self,current:Option<&dcp::DcpKey>)->Result<()> {
        ensure!(self.dcp_key()==current,"RAW cleaned DCP content/WB/strength/prepared revision/source/crop changed");Ok(())
    }
    pub fn stats(&self)->crate::aux::raw_denoise::image::ImageStats {
        self.evidence.cleaned.lock().unwrap_or_else(|p|p.into_inner()).candidate.as_ref().unwrap().stats().clone()
    }
}
/// Complete private source+mips+guide+tone/portrait analysis. Drop rolls it back.
/// Parent MUST hold its metadata/crop/cancel publication lock around `publish`.
pub struct PreparedRawSource<'a> {
    engine:&'a WgpuRenderEngine,expected:RawSourceStamp,
    source:Option<SourcePyramid>,resources:Option<CoreResources>,
    portrait:Option<crate::sidecars::portrait::PreparedRawAnalysis>,
    first:Option<Arc<Mutex<spool::ReplayReader>>>,
    evidence:Arc<LineageEvidence>,epoch:ImageEpoch,amount:f32,
}
impl PreparedRawSource<'_> {
    pub fn amount(&self)->f32 {self.amount}
    pub fn epoch(&self)->&ImageEpoch {&self.epoch}
}
impl SourceReader for PreparedRawSource<'_> {
    fn descriptor(&self)->SourceDescriptor {self.evidence.plan.descriptor()}
    fn read_window(&mut self,w:SourceWindow,destination:&mut[u8])->Result<()> {
        ensure!(w.extent.pixels()<=1024*1024,"RAW candidate observation must use bounded windows");
        let shared=self.source.as_ref().context("RAW candidate source missing")?
            .reader_backing().context("RAW candidate reader missing")?;
        let mut reader=shared.lock().map_err(|_|anyhow!("RAW candidate reader poisoned"))?;
        ensure!(reader.descriptor()==self.descriptor(),"RAW candidate descriptor changed");
        reader.read_window(w,destination)
    }
}
impl WgpuRenderEngine {
    pub fn raw_source_stamp(&self)->Result<RawSourceStamp> {
        let inner=self.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?;
        stamp(&inner)
    }
}
fn stamp(inner:&Inner)->Result<RawSourceStamp> {
    Ok(RawSourceStamp{content:inner.source.as_ref().context("RAW publication needs accepted original source")?.content_identity(),
        auxiliary:inner.sidecars.raw_publication_revision()})
}
