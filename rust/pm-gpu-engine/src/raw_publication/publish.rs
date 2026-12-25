use super::*;

impl WgpuRenderEngine {
    pub fn publish_raw_source(&self,prepared:PreparedRawSource<'_>,bridge:&HostTensorBridge,guard:impl FnMut(&ImageEpoch)->Result<()>)->Result<SourceLineage> {
        ensure!(std::ptr::eq(self,prepared.engine),"RAW prepared source belongs to another renderer");
        prepared.publish(bridge,guard)
    }
}
impl PreparedRawSource<'_> {
    /// Acquire the parent's metadata/crop/cancel lock BEFORE calling. The guard
    /// runs under both EngineMutex and the existing bridge mutex: do not reenter
    /// either engine or bridge. All fallible checks precede the source swap.
    pub fn publish(mut self,bridge:&HostTensorBridge,mut guard:impl FnMut(&ImageEpoch)->Result<()>)->Result<SourceLineage> {
        let engine=self.engine;engine.context.check()?;
        let mut inner=engine.inner.lock().map_err(|_|anyhow!("GPU state poisoned"))?;
        ensure!(stamp(&inner)?==self.expected,"RAW exact source/auxiliary publication guard rejected");
        let first=self.first.clone();
        if let Some(first)=first {
            let replay=first.lock().map_err(|_|anyhow!("RAW replay reader poisoned"))?.replay.take().context("RAW replay already consumed")?;
            replay.publish(&engine.context,bridge,|epoch,amount,pixels| {
                ensure!(epoch==self.epoch()&&amount==self.amount,"RAW receipt epoch/amount differs");
                guard(epoch)?;engine.context.check()?;
                ensure!(stamp(&inner)?==self.expected,"RAW source changed at publication");
                first.lock().map_err(|_|anyhow!("RAW replay reader poisoned"))?.published=Some(pixels);
                Ok(self.install(&mut inner))
            })
        } else {
            bridge.with_source_lineage(&self.epoch().transaction.clone(),|| {
                guard(self.epoch())?;engine.context.check()?;
                ensure!(stamp(&inner)?==self.expected,"RAW parent lineage publication guard rejected");
                Ok(self.install(&mut inner))
            })
        }
    }
    fn install(&mut self,inner:&mut Inner)->SourceLineage {
        let source=self.source.take().expect("complete private RAW source");
        let content=source.content_identity();
        let Inner{pool,graph,core,sidecars,..}=inner;
        graph.clear(pool);
        core.as_mut().expect("prepared RAW Core").accept_source_resources(self.resources.take().unwrap(),pool);
        sidecars.accept_raw_analysis(self.portrait.take().unwrap());
        sidecars.rebind_raw_document(&source,pool);
        inner.before_gingiva = None;
        if let Some(mut old)=inner.source.replace(source) {old.release_mips(&mut inner.pool);}
        SourceLineage{evidence:self.evidence.clone(),accepted:RawSourceStamp{content,auxiliary:self.expected.auxiliary},epoch:self.epoch.clone(),
            source:self.material.clone(),reusable:None,proxy_cache:Mutex::new(self.proxy_cache.take())}
    }
}
impl Drop for PreparedRawSource<'_> {
    fn drop(&mut self) {
        if self.source.is_none()&&self.resources.is_none() {return;}
        let mut inner=self.engine.inner.lock().unwrap_or_else(|p|p.into_inner());
        if let Some(mut resources)=self.resources.take() {resources.clear(&mut inner.pool);}
        if let Some(mut source)=self.source.take() {source.release_mips(&mut inner.pool);}
        inner.pool.trim(true);
    }
}
