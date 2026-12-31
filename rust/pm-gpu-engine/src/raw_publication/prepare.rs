use super::*;
use budget::Ledger;
use spool::{CleanedEvidence,ReplayReader,SharedReplay};

impl WgpuRenderEngine {
    /// NN runs with no EngineMutex or parent publication lock held. The caller's
    /// guard must check exact tensor/aux/metadata/crop/cancel epochs and release locks.
    pub fn prepare_raw_publication<'a>(
        &'a self,plan:RawImagePlan,bridge:&HostTensorBridge,executor:&mut dyn OwnedModelExecutor,
        raw:&[u16],original:SharedSourceReader,paths:&RawPublicationPaths,amount:f32,
        budget:&RawPublicationBudget,residents:Arc<RawResidentMemory>,pristine:Option<&SourceLineage>,
        mut guard:impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<PreparedRawSource<'a>> {
        residents.check_owner(&plan,self,&budget.host)?;
        let expected=self.raw_source_stamp()?;guard(plan.epoch())?;
        let original_source = if let Some(previous) = pristine {
            ensure!(previous.accepted_stamp().content == expected.content,
                "RAW retained pristine belongs to another accepted source");
            Arc::new(previous.evidence.original_source.rebind_pristine(plan.publication_key(0.)?)?)
        } else {
            let inner = self.inner.lock().map_err(|_| anyhow!("GPU state poisoned"))?;
            ensure!(stamp(&inner)? == expected, "RAW source changed before pristine capture");
            let source = inner.source.as_ref().context("RAW pristine source missing")?;
            ensure!(!source.is_f32(), "RAW accepted source requires its retained pristine evidence");
            Arc::new(PublishedSource {
                material: source.retain_material().with_host(budget.host.reserve(source.retained_host_bytes())?),
                key: plan.publication_key(0.)?,
            })
        };
        let m=plan.memory_plan()?;
        let cleaned_quota=budget.disk.reserve(&paths.cleaned,m.spool_bytes)?;
        let replay_quota=budget.disk.reserve(&paths.replay,m.spool_bytes)?;
        let pass=RawDenoisePass::new_cached(&self.context.device, self.context.pipeline_cache());self.context.check()?;
        let mut ledger=Ledger::new(self,&budget.host,&residents);
        let mut original_lock=original.lock().map_err(|_|anyhow!("original RAW reader poisoned"))?;
        let mut candidate=plan.run_with_disk(&self.context,&pass,bridge,executor,raw,&mut **original_lock,
            &paths.cleaned,Some(cleaned_quota.clone()),&mut ledger,|epoch|self.check_raw_guard(expected,epoch,&mut guard))?;
        let replay=plan.replay_with_disk(&mut candidate,&self.context,&pass,bridge,&mut **original_lock,amount,
            &paths.replay,Some(replay_quota.clone()),&mut ledger,|epoch|self.check_raw_guard(expected,epoch,&mut guard))?;
        let proxy_cache = lazy_replay::CleanedProxyCache::try_build(
            &self.context, &plan, &pass, &mut candidate, &mut **original_lock, &budget.host,
        )?;
        drop(original_lock);
        let descriptor=plan.descriptor();
        let host=budget.host.reserve(source_host_bytes(descriptor)?)?;
        let epoch=plan.epoch().clone();
        let proxy_weak = proxy_cache.as_ref().map(Arc::downgrade).unwrap_or_default();
        let evidence=Arc::new(LineageEvidence{plan:Arc::new(plan),original,original_source,
            cleaned:Mutex::new(CleanedEvidence{candidate:Some(candidate),quota:Some(cleaned_quota)}),residents,
            proxy_cache: proxy_weak});
        let first=Arc::new(Mutex::new(ReplayReader{replay:Some(replay),published:None,quota:Some(replay_quota),
            descriptor,_lineage:evidence.clone(),_host:Some(host)}));
        let reader:SharedSourceReader=Arc::new(Mutex::new(Box::new(SharedReplay(first.clone()))));
        let mut prepared = self.prepare_raw_reader(expected,reader,evidence,epoch,Some(first),amount,&mut guard)?;
        prepared.proxy_cache = proxy_cache;
        Ok(prepared)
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
        if amount == 0. {
            return self.prepare_raw_material(expected,evidence.original_source.clone(),evidence,epoch,first,amount,guard);
        }
        let source=SourcePyramid::from_f32_reader(reader,(expected.content.0,expected.content.1))?;
        let material = Arc::new(PublishedSource {
            material: source.retain_material(), key: evidence.plan.publication_key(amount)?,
        });
        self.prepare_raw_source(expected,source,material,evidence,epoch,first,amount,guard)
    }
    pub(super) fn prepare_raw_material<'a>(
        &'a self,expected:RawSourceStamp,material:Arc<PublishedSource>,evidence:Arc<LineageEvidence>,
        epoch:ImageEpoch,first:Option<Arc<Mutex<ReplayReader>>>,amount:f32,guard:&mut impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<PreparedRawSource<'a>> {
        ensure!(material.key == evidence.plan.publication_key(amount)?, "RAW retained source publication key changed");
        let source = material.material.source();
        self.prepare_raw_source(expected,source,material,evidence,epoch,first,amount,guard)
    }
    pub(super) fn prepare_raw_source<'a>(
        &'a self,expected:RawSourceStamp,mut source:SourcePyramid,material:Arc<PublishedSource>,evidence:Arc<LineageEvidence>,
        epoch:ImageEpoch,first:Option<Arc<Mutex<ReplayReader>>>,amount:f32,guard:&mut impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<PreparedRawSource<'a>> {
        self.check_raw_guard(expected,&epoch,guard)?;
        let mut inner=self.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?;
        ensure!(stamp(&inner)?==expected,"RAW source changed before GPU source build");
        ensure!((source.width,source.height)==inner.source.as_ref().map(|s|(s.width,s.height)).unwrap(),"RAW crop differs from accepted original extent");
        let mut resources=CoreResources::default();
        let result=(|| {
            let Inner { pool, core, sidecars, .. } = &mut *inner;
            if core.is_none() {
                let previous=pool.pipeline_asset_bytes();
                pool.reserve_pipeline_assets(previous+crate::core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES)?;
                match crate::core_pipeline::CorePipeline::new_cached(&self.context.device, self.context.pipeline_cache()) {
                    Ok(c)=>*core=Some(c),
                    Err(error)=>{pool.reserve_pipeline_assets(previous)?;return Err(error);}
                }
            }
            // Verify the ONE 384 MiB pool still has headroom without blocking on an eager
            // 5-dispatch guide pass or uploading the full <=5120px proxy pyramid. Both guide
            // and the single active viewport mip are built lazily on first render that needs them.
            let _oom_probe = pool.reserve_external(16)?;
            resources.statistics(&source, pool)?;
            let portrait = sidecars.prepare_raw_analysis(&source)?;
            self.context.check()?;
            Ok(portrait)
        })();
        match result {
            Ok(portrait)=>Ok(PreparedRawSource{engine:self,expected,source:Some(source),resources:Some(resources),
                portrait:Some(portrait),first,evidence,epoch,amount,material,proxy_cache:None}),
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
