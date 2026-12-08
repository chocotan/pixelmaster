#[path = "auxiliary/mod.rs"]
pub mod aux;
mod context;
mod core_nodes;
mod core_pipeline;
mod core_resources;
#[cfg(test)]
mod engine_tests;
pub mod graph;
pub mod export;
pub mod lut_registry;
pub mod passes;
pub(crate) mod private_spool;
mod private_file_cache;
mod render;
pub mod revision_snapshot;
mod repair_engine;
mod sidecars;
pub mod source_statistics;
pub mod staging_ring;
pub mod texture_pool;
pub mod uniforms;

pub use context::GpuContext;
pub use render::hdr::GpuFloatFrame;
pub use passes::raw_publication;
pub use pm_render_contract::SourceEncoding;

use anyhow::{anyhow, Result};
use passes::{s0_source_pyramid::SourcePyramid, s1_geom_warp::BasicSampler};
use pm_render_contract::{GpuIdentity, RenderExtent, RendererState};
use staging_ring::StagingRing;
use std::sync::Mutex;
use texture_pool::{PoolTexture, TextureKey, TexturePool, DEFAULT_TEXTURE_BUDGET};

pub struct GpuFrame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub mip: u32,
}

pub struct WgpuRenderEngine {
    context: GpuContext,
    sampler: BasicSampler,
    inner: Mutex<Inner>,
}

struct Inner {
    source: Option<SourcePyramid>,
    pool: TexturePool,
    staging: StagingRing,
    graph: graph::RenderGraph,
    core: Option<core_pipeline::CorePipeline>,
    sidecars: sidecars::SidecarStore,
    private_file_cache: Option<private_file_cache::SavedPrivateFileCache>,
}

impl Inner {
    fn acquire(
        &mut self,
        device: &wgpu::Device,
        key: TextureKey,
        protected: &[graph::node::NodeId],
    ) -> Result<PoolTexture> {
        match self.pool.acquire(device, key) {
            Ok(texture) => Ok(texture),
            Err(_) => {
                self.staging.trim();
                self.pool.reserve_staging(0)?;
                loop {
                    match self.pool.acquire(device, key) {
                        Ok(texture) => return Ok(texture),
                        Err(error) => {
                            if !self.graph.cache.evict_oldest(protected, &mut self.pool) {
                                return Err(error);
                            }
                        }
                    }
                }
            }
        }
    }
}

impl WgpuRenderEngine {
    pub fn new() -> Result<Self> {
        let context = GpuContext::new()?;
        let sampler = BasicSampler::new(&context.device);
        context.check()?;
        Ok(Self {
            context,
            sampler,
            inner: Mutex::new(Inner {
                source: None,
                pool: TexturePool::new(DEFAULT_TEXTURE_BUDGET),
                staging: StagingRing::default(),
                graph: graph::RenderGraph::default(),
                core: None,
                sidecars: sidecars::SidecarStore::default(),
                private_file_cache: None,
            }),
        })
    }

    pub fn backend_identity(&self) -> &GpuIdentity {
        &self.context.identity
    }

    pub fn renderer_state(&self) -> Result<RendererState> {
        if self.context.check().is_err() {
            return Ok(RendererState::Unavailable);
        }
        match self.inner.try_lock() {
            Ok(_) => Ok(RendererState::Ready),
            Err(std::sync::TryLockError::WouldBlock) => Ok(RendererState::Rendering),
            Err(_) => Err(anyhow!("GPU renderer state poisoned")),
        }
    }

    pub fn load_source(&self, width: u32, height: u32, pixels_f16: &[u8], encoding: SourceEncoding) -> Result<()> {
        let mut source = SourcePyramid::new(width, height, pixels_f16, encoding)?;
        self.context.check()?;
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        inner.staging.trim();
        inner.pool.reserve_staging(0)?;
        source.upload_source_proxies(&self.context, &mut inner.pool)?;
        if let Err(error) = self.context.check() {
            source.release_mips(&mut inner.pool);
            return Err(error);
        }
        let Inner { graph, pool, core, .. } = &mut *inner;
        graph.clear(pool);
        if let Some(core) = core {
            core.clear(pool);
        }
        if let Some(mut previous) = inner.source.take() {
            previous.release_mips(&mut inner.pool);
        }
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.reset(source.identity, pool)?;
        inner.source = Some(source);
        Ok(())
    }

    pub fn source_size(&self) -> Option<(u32, u32)> {
        self.inner
            .lock()
            .ok()?
            .source
            .as_ref()
            .map(|source| (source.width, source.height))
    }

    pub fn source_identity(&self) -> Option<(u64, u64)> {
        self.inner.lock().ok()?.source.as_ref().map(|source| source.identity)
    }

    pub fn peak_gpu_bytes(&self) -> Result<u64> {
        Ok(self.inner.lock().map_err(|_|anyhow!("GPU renderer state poisoned"))?.pool.peak_allocated_bytes())
    }
    pub fn resident_gpu_bytes(&self) -> Result<u64> {
        let inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        Ok(inner.pool.allocated_bytes())
    }

    pub fn graph_stats(&self) -> Result<graph::GraphStats> {
        let inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        Ok(inner.graph.last_stats)
    }

    pub fn trim_vram(&self, aggressive: bool) -> Result<()> {
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        if aggressive {
            let Inner { graph, pool, core, .. } = &mut *inner;
            graph.clear(pool);
            if let Some(core) = core {
                core.clear(pool);
            }
            if let Some(mut source) = inner.source.take() {
                source.release_mips(&mut inner.pool);
                inner.source = Some(source);
            }
            inner.staging.trim();
            inner.pool.reserve_staging(0)?;
            let Inner { sidecars, pool, .. } = &mut *inner;
            sidecars.trim(pool)?;
        }
        inner.pool.trim(aggressive);
        self.context.device.poll(wgpu::Maintain::Wait);
        self.context.check()
    }
}
