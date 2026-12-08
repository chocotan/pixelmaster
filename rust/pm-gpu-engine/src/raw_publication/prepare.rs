use super::*;
use budget::Ledger;
use spool::{CleanedEvidence,ReplayReader,SharedReplay};

impl WgpuRenderEngine {
    /// NN runs with no EngineMutex or parent publication lock held. The caller's
    /// guard must check exact tensor/aux/metadata/crop/cancel epochs and release locks.
    pub fn prepare_raw_publication<'a>(
        &'a self,plan:RawImagePlan,bridge:&HostTensorBridge,executor:&mut dyn OwnedModelExecutor,
        raw:&[u16],original:SharedSourceReader,paths:&RawPublicationPaths,amount:f32,
        budget:&RawPublicationBudget,residents:Arc<RawResidentMemory>,
        mut guard:impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<PreparedRawSource<'a>> {
        residents.check_owner(&plan,self,&budget.host)?;
        let expected=self.raw_source_stamp()?;guard(plan.epoch())?;
        let m=plan.memory_plan()?;
        let cleaned_quota=budget.disk.reserve(&paths.cleaned,m.spool_bytes)?;
        let replay_quota=budget.disk.reserve(&paths.replay,m.spool_bytes)?;
        let pass=RawDenoisePass::new(&self.context.device);self.context.check()?;
        let mut ledger=Ledger::new(self,&budget.host,&residents);
        let mut original_lock=original.lock().map_err(|_|anyhow!("original RAW reader poisoned"))?;
        let mut candidate=plan.run_with_disk(&self.context,&pass,bridge,executor,raw,&mut **original_lock,
            &paths.cleaned,Some(cleaned_quota.clone()),&mut ledger,|epoch|self.check_raw_guard(expected,epoch,&mut guard))?;
        let replay=plan.replay_with_disk(&mut candidate,&self.context,&pass,bridge,&mut **original_lock,amount,
            &paths.replay,Some(replay_quota.clone()),&mut ledger,|epoch|self.check_raw_guard(expected,epoch,&mut guard))?;
        drop(original_lock);
        let descriptor=plan.descriptor();
        let host=budget.host.reserve(source_host_bytes(descriptor)?)?;
        let epoch=plan.epoch().clone();
        let evidence=Arc::new(LineageEvidence{plan:Arc::new(plan),original,
            cleaned:Mutex::new(CleanedEvidence{candidate:Some(candidate),quota:Some(cleaned_quota)}),residents});
        let first=Arc::new(Mutex::new(ReplayReader{replay:Some(replay),published:None,quota:Some(replay_quota),
            descriptor,lineage:evidence.clone(),host:Some(host)}));
        let reader:SharedSourceReader=Arc::new(Mutex::new(Box::new(SharedReplay(first.clone()))));
        self.prepare_raw_reader(expected,reader,evidence,epoch,Some(first),amount,&mut guard)
    }
    pub(super) fn check_raw_guard(&self,expected:RawSourceStamp,epoch:&ImageEpoch,guard:&mut impl FnMut(&ImageEpoch)->Result<()>)->Result<()> {
        self.context.check()?;guard(epoch)?;
        ensure!(self.raw_source_stamp()?==expected,"RAW source or auxiliary epoch changed");Ok(())
    }
    pub(super) fn prepare_raw_reader<'a>(
        &'a self,expected:RawSourceStamp,reader:SharedSourceReader,evidence:Arc<LineageEvidence>,
        epoch:ImageEpoch,first:Option<Arc<Mutex<ReplayReader>>>,amount:f32,guard:&mut impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<PreparedRawSource<'a>> {
        self.check_raw_guard(expected,&epoch,guard)?;
        let mut source=SourcePyramid::from_f32_reader(reader,(expected.content.0,expected.content.1))?;
        self.check_raw_guard(expected,&epoch,guard)?;
        let mut inner=self.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?;
        ensure!(stamp(&inner)?==expected,"RAW source changed before GPU source build");
        ensure!((source.width,source.height)==inner.source.as_ref().map(|s|(s.width,s.height)).unwrap(),"RAW crop differs from accepted original extent");
        self.context.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.context.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut resources=CoreResources::default();
        let mut private_graph=crate::graph::RenderGraph::default();
        let result=(|| {
            if inner.core.is_none() {
                let previous=inner.pool.pipeline_asset_bytes();
                inner.pool.reserve_pipeline_assets(previous+crate::core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES)?;
                match crate::core_pipeline::CorePipeline::new(&self.context.device) {
                    Ok(core)=>inner.core=Some(core),
                    Err(error)=>{inner.pool.reserve_pipeline_assets(previous)?;return Err(error);}
                }
            }
            source.upload_proxies(&self.context.device,&self.context.queue,&mut inner.pool)?;
            let guide=crate::passes::s2_denoise_dehaze::DenoiseDehazePass::new(&self.context.device);
            resources.guide(&self.context,&mut inner.pool,&mut private_graph,&source,&guide)?;
            inner.sidecars.prepare_raw_analysis(&source)
        })();
        self.context.queue.submit([]);self.context.device.poll(wgpu::Maintain::Wait);
        let validation=pollster::block_on(self.context.device.pop_error_scope());
        let oom=pollster::block_on(self.context.device.pop_error_scope());
        let result=result.and_then(|portrait| {
            ensure!(validation.is_none()&&oom.is_none(),"RAW prepared source GPU failure: {validation:?} {oom:?}");
            self.context.check()?;Ok(portrait)
        });
        match result {
            Ok(portrait)=>Ok(PreparedRawSource{engine:self,expected,source:Some(source),resources:Some(resources),
                portrait:Some(portrait),first,evidence,epoch,amount}),
            Err(error)=>{resources.clear(&mut inner.pool);source.release_mips(&mut inner.pool);inner.pool.trim(true);Err(error)}
        }
    }
}
pub(super) fn source_host_bytes(d:SourceDescriptor)->Result<u64> {
    let (mut w,mut h)=(d.extent.width,d.extent.height);
    while w.max(h)>2560 {w=w.div_ceil(2);h=h.div_ceil(2);}
    // Cached proxy chain + simultaneous row reduction/serialization + analysis copies.
    u64::from(w).checked_mul(u64::from(h)).and_then(|n|n.checked_mul(80))
        .and_then(|n|n.checked_add(u64::from(d.extent.width)*128+512*512*64)).context("RAW source host accounting overflow")
}
