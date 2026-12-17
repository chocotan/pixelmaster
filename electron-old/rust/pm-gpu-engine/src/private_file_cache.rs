//! A file job owns private derived caches while the real accepted owners remain retained.
use crate::{
    core_pipeline::DerivedCoreResources, graph::RenderGraph,
    sidecars::private_file_cache::SavedSidecarCache, Inner, WgpuRenderEngine,
};
use anyhow::{anyhow, ensure, Result};
use std::thread::ThreadId;

pub(crate) struct SavedPrivateFileCache {
    owner: ThreadId,
    source: (u64, u64, u64),
    graph: RenderGraph,
    core: Option<DerivedCoreResources>,
    sidecars: SavedSidecarCache,
}
impl SavedPrivateFileCache {
    pub(crate) fn check_owner(&self) -> Result<()> {
        ensure!(self.owner == std::thread::current().id(), "private file cache belongs to another operation");
        Ok(())
    }
    pub(crate) fn graph(&self) -> &RenderGraph { &self.graph }
    pub(crate) fn sidecars(&self) -> &SavedSidecarCache { &self.sidecars }
}
impl WgpuRenderEngine {
    pub fn begin_private_file_cache(&self) -> Result<()> {
        self.context.check()?;
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        ensure!(inner.private_file_cache.is_none(), "private file cache is already active");
        let source = inner.source.as_ref().ok_or_else(|| anyhow!("private file cache requires a source"))?.content_identity();
        let Inner { sidecars, pool, .. } = &mut *inner;
        let sidecars = sidecars.take_private_file_cache(pool)?;
        let core = inner.core.as_mut().map(|core| core.take_derived_cache());
        let graph = std::mem::take(&mut inner.graph);
        inner.private_file_cache = Some(SavedPrivateFileCache {
            owner: std::thread::current().id(), source, graph, core, sidecars,
        });
        Ok(())
    }
    pub fn end_private_file_cache(&self) -> Result<()> {
        // Restore owners even after device failure; checking the device first would strand them.
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        inner.private_file_cache.as_ref().ok_or_else(|| anyhow!("private file cache is not active"))?.check_owner()?;
        let mut saved = inner.private_file_cache.take().unwrap();
        let same_source = inner.source.as_ref().map(|s| s.content_identity()) == Some(saved.source);
        let Inner { graph, core, sidecars, pool, .. } = &mut *inner;
        let unchanged = if same_source {
            graph.clear(pool);
            *graph = saved.graph;
            if let Some(resources) = saved.core.take() {
                core.as_mut().expect("an accepted core pipeline remains installed").restore_derived_cache(resources, pool);
            } else if let Some(core) = core { let mut private = core.take_derived_cache(); private.clear(pool); }
            saved.sidecars.restore(sidecars, pool)?
        } else {
            // Source publication owns the new accepted caches. Never put the old source back.
            saved.graph.clear(pool);
            if let Some(mut resources) = saved.core { resources.clear(pool); }
            saved.sidecars.discard(pool);
            false
        };
        ensure!(same_source && unchanged, "source or tool producer changed during private file export");
        self.context.check()
    }
}

#[cfg(test)]
#[path = "../tests/private_file_cache/owner.rs"]
mod owner_check;
