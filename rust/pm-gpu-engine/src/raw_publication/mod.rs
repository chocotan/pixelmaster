//! RAW publication v2: v1 receipts accept the first source; retained parent-owned
//! cleaned evidence authorizes amount changes without reviving receipts or NN.
mod budget;
pub mod dcp;
mod quota;
mod spool;
mod prepare;
mod replay;
mod lazy_replay;
mod publish;
mod reauthorize;
mod material;
pub(crate) use lazy_replay::LazyBlendProxy;
use material::{PublishedSource, retained_source};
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
    pub pristine: Option<&'a SourceLineage>,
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
    original_source: Arc<PublishedSource>,
    cleaned:Mutex<spool::CleanedEvidence>,residents:Arc<RawResidentMemory>,
    proxy_cache: std::sync::Weak<lazy_replay::CleanedProxyCache>,
}
/// Non-forgeable parent authorization. Constructed only after v1 receipt acceptance.
/// The source reader also retains this evidence and its disk/raw/session charges.
pub struct SourceLineage {
    evidence:Arc<LineageEvidence>, accepted:RawSourceStamp, epoch:ImageEpoch,
    source: Arc<PublishedSource>, reusable: Option<Arc<PublishedSource>>,
    proxy_cache: Mutex<Option<Arc<lazy_replay::CleanedProxyCache>>>,
}
impl Clone for SourceLineage {
    fn clone(&self) -> Self {
        Self {
            evidence: self.evidence.clone(),
            accepted: self.accepted,
            epoch: self.epoch.clone(),
            source: self.source.clone(),
            reusable: self.reusable.clone(),
            proxy_cache: Mutex::new(None),
        }
    }
}
impl SourceLineage {
    /// Move the optional replay proxy cache out of the lineage so the caller's session owns its
    /// lifetime and drops its host reservation on photo reset/close without affecting retained readers.
    pub fn take_proxy_cache(&self) -> Option<Box<dyn std::any::Any + Send + Sync>> {
        self.proxy_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
            .map(|c| Box::new(c) as Box<dyn std::any::Any + Send + Sync>)
    }
    pub fn epoch(&self)->&ImageEpoch {&self.epoch}
    pub fn accepted_stamp(&self)->RawSourceStamp {self.accepted}
    /// Reuse only an immutable source accepted from this exact cleaned evidence.
    pub fn with_reusable_source(&self, previous: &Self) -> Result<Self> {
        ensure!(Arc::ptr_eq(&self.evidence, &previous.evidence), "RAW reusable source belongs to another development/model");
        let mut lineage = self.clone();
        lineage.reusable = Some(previous.source.clone());
        Ok(lineage)
    }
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
    /// Observe the actual accepted source, including the pristine zero path, in bounded windows.
    pub fn read_source_window(&self, window:SourceWindow, destination:&mut[u8])->Result<()> {
        ensure!(window.extent.pixels()<=1024*1024,"RAW source observation must use bounded windows");
        let pristine = self.source.key.amount_bits == 0f32.to_bits();
        let reader = if pristine { self.evidence.original.clone() } else {
            self.source.material.source().reader_backing().context("RAW accepted reader missing")?
        };
        let mut reader = reader.lock().map_err(|_| anyhow!("RAW accepted reader poisoned"))?;
        let expected = if pristine {
            let mut descriptor = self.evidence.plan.descriptor();
            let raw = self.evidence.plan.epoch().raw;
            descriptor.identity = (raw.source_id, raw.revision);
            descriptor
        } else { self.evidence.plan.descriptor() };
        ensure!(reader.descriptor()==expected,"RAW accepted descriptor changed");
        reader.read_window(window,destination)?;
        ensure!(reader.descriptor()==expected,"RAW accepted descriptor changed during read");
        Ok(())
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
    material: Arc<PublishedSource>,
    proxy_cache: Option<Arc<lazy_replay::CleanedProxyCache>>,
}
impl PreparedRawSource<'_> {
    pub fn amount(&self)->f32 {self.amount}
    pub fn epoch(&self)->&ImageEpoch {&self.epoch}
}
impl SourceReader for PreparedRawSource<'_> {
    fn descriptor(&self)->SourceDescriptor {self.evidence.plan.descriptor()}
    fn read_window(&mut self,w:SourceWindow,destination:&mut[u8])->Result<()> {
        ensure!(w.extent.pixels()<=1024*1024,"RAW candidate observation must use bounded windows");
        let shared = if self.amount == 0. { self.evidence.original.clone() } else {
            self.source.as_ref().context("RAW candidate source missing")?
                .reader_backing().context("RAW candidate reader missing")?
        };
        let mut reader=shared.lock().map_err(|_|anyhow!("RAW candidate reader poisoned"))?;
        let descriptor = reader.descriptor();
        if self.amount == 0. {
            let raw = self.evidence.plan.epoch().raw;
            ensure!(descriptor.extent == self.descriptor().extent
                && descriptor.identity == (raw.source_id, raw.revision)
                && descriptor.encoding == self.descriptor().encoding && descriptor.element_type == ElementType::F32,
                "RAW pristine descriptor changed");
        } else {
            ensure!(descriptor==self.descriptor(),"RAW candidate descriptor changed");
        }
        reader.read_window(w,destination)?;
        ensure!(reader.descriptor() == descriptor, "RAW candidate descriptor changed during read");
        Ok(())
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
