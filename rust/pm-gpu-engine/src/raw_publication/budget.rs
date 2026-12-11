use super::*;
use crate::texture_pool::ExternalReservation;
use anyhow::{ensure,Result};
use std::sync::{Arc,Mutex};

/// Caller-wide host account; other resident inputs can hold `reserve` handles.
#[derive(Clone)]
pub struct RawHostBudget(Arc<Mutex<HostUsage>>);
struct HostUsage { limit:u64, used:u64, peak:u64 }
pub struct RawHostReservation { budget:RawHostBudget,bytes:u64 }
impl RawHostBudget {
    pub fn new(limit:u64)->Self { Self(Arc::new(Mutex::new(HostUsage{limit,used:0,peak:0}))) }
    pub fn reserve(&self,bytes:u64)->Result<RawHostReservation> {
        let mut u=self.0.lock().unwrap_or_else(|p|p.into_inner());
        ensure!(bytes<=u.limit.saturating_sub(u.used),"RAW global host budget exceeded");
        u.used+=bytes;u.peak=u.peak.max(u.used);
        Ok(RawHostReservation{budget:self.clone(),bytes})
    }
    pub fn used_bytes(&self)->u64 { self.0.lock().unwrap_or_else(|p|p.into_inner()).used }
    pub fn peak_bytes(&self)->u64 { self.0.lock().unwrap_or_else(|p|p.into_inner()).peak }
}
impl Drop for RawHostReservation {
    fn drop(&mut self) {self.budget.0.lock().unwrap_or_else(|p|p.into_inner()).used-=self.bytes;}
}
#[derive(Clone)]
pub struct RawPublicationBudget { pub host:RawHostBudget, pub disk:RawDiskQuota }
/// Actual loaded producer, supplied from the existing session's measured evidence.
/// No ordinal/name inference is accepted for physical GPU identity.
#[derive(Clone,Debug,PartialEq,Eq)]
pub struct RawRuntimeProducer {
    pub provider:String,
    pub runtime_sha256:[u8;32],
    pub artifact_dependency_sha256:[u8;32],
    pub gpu_uuid:Option<String>,
}
/// One explicit session owner; every source/old reader clones this same Arc.
/// Estimates are empirical reservations, not a claim that ORT has a hard allocator cap.
pub struct RawSessionMemory {
    model:crate::aux::raw_denoise::image::ModelIdentity,
    runtime:crate::aux::raw_denoise::job::ModelRuntimeMemory,
    producer:Option<RawRuntimeProducer>,
    device:wgpu::Device,
    host_budget:RawHostBudget,
    host:Mutex<Option<RawHostReservation>>,
    gpu:Mutex<Option<ExternalReservation>>,
}
impl RawSessionMemory {
    pub fn model(&self)->crate::aux::raw_denoise::image::ModelIdentity {self.model}
    pub fn memory(&self)->crate::aux::raw_denoise::job::ModelRuntimeMemory {self.runtime}
    pub fn producer(&self)->Option<&RawRuntimeProducer> {self.producer.as_ref()}
    /// Caller MUST have already dropped the live ORT `RawNindDenoise` session before releasing its
    /// host/GPU reservations (used before bounded export so the ONE 384 MiB pool reflects real VRAM).
    pub fn release_after_model_unload(&self) {
        self.gpu.lock().unwrap_or_else(|p| p.into_inner()).take();
        self.host.lock().unwrap_or_else(|p| p.into_inner()).take();
    }
    fn check(&self,plan:&RawImagePlan,host:&RawHostBudget,device:&wgpu::Device)->Result<()> {
        let m=plan.memory_plan()?;
        ensure!(self.model==plan.epoch().model && self.runtime.host_bytes==m.runtime.host_bytes && self.runtime.gpu_bytes==m.runtime.gpu_bytes
            && self.producer.as_ref()==plan.runtime_producer()
            && self.device==*device && Arc::ptr_eq(&self.host_budget.0,&host.0),
            "RAW runtime lease belongs to another session/weights/provider/runtime/pool/host budget");Ok(())
    }
}
/// U16 source residency only. It is intentionally independent of session identity.
pub struct RawOnlyResident {
    raw:pm_render_contract::MappingDescriptor,
    dcp:Option<Arc<dcp::PreparedDcp>>,
    _host:RawHostReservation,
}
/// Compatibility handle joining one source with an explicitly shared session owner.
pub struct RawResidentMemory { raw:Arc<RawOnlyResident>, runtime:Arc<RawSessionMemory> }
impl RawResidentMemory {
    pub fn session(&self)->&Arc<RawSessionMemory> {&self.runtime}
    pub(super) fn check_owner(&self,plan:&RawImagePlan,engine:&WgpuRenderEngine,host:&RawHostBudget)->Result<()> {
        self.runtime.check(plan,host,&engine.context.device)?;self.check(plan)
    }
    pub(super) fn check(&self,plan:&RawImagePlan)->Result<()> {
        self.runtime.check(plan,&self.raw._host.budget,&self.runtime.device)?;
        ensure!(self.raw.raw==plan.epoch().raw && self.raw.dcp.as_deref()==plan.dcp().map(AsRef::as_ref),
            "RAW source/profile residency differs");Ok(())
    }
}
impl WgpuRenderEngine {
    pub fn reserve_raw_runtime(&self,plan:&RawImagePlan,host:&RawHostBudget)->Result<Arc<RawSessionMemory>> {
        self.context.check()?;
        let m=plan.memory_plan()?;
        if m.runtime.gpu_bytes==0 {
            ensure!(plan.runtime_producer().is_none_or(|p|p.provider=="CPUExecutionProvider" && p.gpu_uuid.is_none()),
                "RAW zero GPU runtime must be the explicitly observed CPU provider");
        }
        if m.runtime.gpu_bytes>0 {
            let actual=&self.context.identity.uuid;
            ensure!(plan.runtime_producer().and_then(|p|p.gpu_uuid.as_deref())
                .is_some_and(|uuid|crate::device_identity::uuid_matches(actual,uuid)),
                "RAW nonzero GPU runtime requires verified physical UUID matching; wgpu UUID unavailable or differs");
        }
        let charge=host.reserve(m.runtime.host_bytes)?;
        let gpu={
            let mut inner=self.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?;
            if std::env::var_os("PM_RAW_GPU_OWNER_QA").is_some() {
                eprintln!(concat!("[pm-gpu RAW GPU owner] {{\"pid\":{},\"model_session\":{},",
                    "\"pool_reserved_bytes\":{},\"pool_peak_bytes\":{},\"pool_limit_bytes\":{},",
                    "\"idle_bytes\":{},\"pipeline_asset_bytes\":{},\"runtime_requested_gpu_bytes\":{}}}"),
                    std::process::id(),plan.epoch().model.session,inner.pool.allocated_bytes(),
                    inner.pool.peak_allocated_bytes(),inner.pool.limit_bytes(),inner.pool.idle_cache_bytes(),
                    inner.pool.pipeline_asset_bytes(),m.runtime.gpu_bytes);
            }
            inner.pool.reserve_external(m.runtime.gpu_bytes)?
        };
        Ok(Arc::new(RawSessionMemory{model:plan.epoch().model,runtime:m.runtime,producer:plan.runtime_producer().cloned(),
            device:self.context.device.clone(),host_budget:host.clone(),host:Mutex::new(Some(charge)),gpu:Mutex::new(Some(gpu))}))
    }
    pub fn reserve_raw_for_runtime(&self,plan:&RawImagePlan,host:&RawHostBudget,runtime:Arc<RawSessionMemory>)->Result<Arc<RawResidentMemory>> {
        self.context.check()?;runtime.check(plan,host,&self.context.device)?;
        let m=plan.memory_plan()?;
        let bytes=m.raw_host_bytes.checked_add(plan.dcp().map_or(0,|p|p.host_bytes())).context("RAW source accounting overflow")?;
        let raw=Arc::new(RawOnlyResident{raw:plan.epoch().raw,dcp:plan.dcp().cloned(),_host:host.reserve(bytes)?});
        Ok(Arc::new(RawResidentMemory{raw,runtime}))
    }
    /// Legacy wrapper. Cross-source callers retain reserve_raw_runtime's Arc explicitly.
    pub fn reserve_raw_residents(&self,plan:&RawImagePlan,host:&RawHostBudget)->Result<Arc<RawResidentMemory>> {
        let runtime=self.reserve_raw_runtime(plan,host)?;self.reserve_raw_for_runtime(plan,host,runtime)
    }
}
pub(super) struct Ledger<'a> {
    pub engine:&'a WgpuRenderEngine,
    pub host:&'a RawHostBudget,
    pub residents:&'a RawResidentMemory,
    active:Option<(ExternalReservation,RawHostReservation)>,
}
impl<'a> Ledger<'a> {
    pub fn new(engine:&'a WgpuRenderEngine,host:&'a RawHostBudget,residents:&'a RawResidentMemory)->Self {
        Self{engine,host,residents,active:None}
    }
}
impl ImageLedger for Ledger<'_> {
    fn reserve(&mut self,m:&ImageMemoryPlan)->Result<()> {
        ensure!(self.active.is_none(),"RAW reservation already active");
        let session=&self.residents.runtime;
        ensure!(m.runtime.host_bytes==session.runtime.host_bytes && m.runtime.gpu_bytes==session.runtime.gpu_bytes && session.device==self.engine.context.device
            && Arc::ptr_eq(&self.host.0,&session.host_budget.0),"RAW reservation runtime/pool/host differs");
        ensure!(m.raw_host_bytes==self.residents.raw.raw.byte_len,"RAW residency size differs");
        let dcp_host=self.residents.raw.dcp.as_ref().map_or(0,|p|p.host_bytes());
        let host_bytes=m.host_bytes.checked_sub(m.raw_host_bytes).and_then(|n|n.checked_sub(session.runtime.host_bytes))
            .and_then(|n|n.checked_sub(dcp_host)).context("RAW host plan smaller than retained residency")?;
        let gpu_bytes=m.gpu_bytes.checked_sub(session.runtime.gpu_bytes).context("RAW GPU plan smaller than retained runtime")?;
        let host=self.host.reserve(host_bytes)?;
        let gpu=self.engine.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?.pool.reserve_external(gpu_bytes)?;
        self.active=Some((gpu,host));Ok(())
    }
    fn release(&mut self,_:&ImageMemoryPlan) { drop(self.active.take()); }
}
