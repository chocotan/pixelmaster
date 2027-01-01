#[path = "auxiliary/mod.rs"]
pub mod aux;
mod context;
mod gingiva;
pub mod device_identity;
mod core_nodes;
mod core_pipeline;
mod core_resources;
#[cfg(test)]
mod engine_tests;
pub mod graph;
pub mod export;
pub mod lut_registry;
pub mod passes;
pub mod pipeline_cache;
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
pub use passes::retouch_composite::{
    GpuRetouchKeepTexture, GpuRetouchOp, RetouchAtlasCacheMissError, RetouchAtlasHostSlices,
    RetouchBlendMode, RetouchColorSpace, RetouchKeepTextureInputs, RetouchKeepTexturePass,
    RetouchKeepTextureStage, RetouchPatchDesc,
};
pub use pipeline_cache::{default_gpu_cache_dir, PipelineCacheSlot, PrewarmPipelineReport};
pub use render::hdr::GpuFloatFrame;
pub use passes::raw_publication;
pub use sidecars::relight::RelightSidecarInput;
pub use pm_render_contract::SourceEncoding;

use anyhow::{anyhow, Result};
use passes::{s0_source_pyramid::SourcePyramid, s1_geom_warp::BasicSampler};
use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
use pm_render_contract::{GpuIdentity, RenderExtent, RendererState};
use staging_ring::StagingRing;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use texture_pool::{PoolTexture, TextureKey, TexturePool, DEFAULT_TEXTURE_CACHE_BYTES};

pub struct GpuFrame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub mip: u32,
}

/// Expected non-fatal miss when direct UI-thread display grading needs a large source
/// window or geometry tile that is not currently resident in VRAM; callers fall back to
/// the asynchronous worker viewport render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DisplayRoiNotResident(pub &'static str);

impl std::fmt::Display for DisplayRoiNotResident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for DisplayRoiNotResident {}

pub struct WgpuRenderEngine {
    context: GpuContext,
    sampler: BasicSampler,
    // Device-owned, independent of source and viewport dimensions.
    lens_blur: Mutex<Option<Arc<passes::lens_blur::LensBlurPass>>>,
    inner: Arc<Mutex<Inner>>,
}

struct Inner {
    source: Option<SourcePyramid>,
    before_gingiva: Option<SourcePyramid>,
    staging: StagingRing,
    graph: graph::RenderGraph,
    core: Option<core_pipeline::CorePipeline>,
    sidecars: sidecars::SidecarStore,
    private_file_cache: Option<private_file_cache::SavedPrivateFileCache>,
    retouch_atlases: render::retouch::RetouchAtlasCache,
    retouch_runtime: Option<render::retouch::RetouchSequenceRuntime>,
    // Drop after the graph has drained queue callbacks and released its node leases.
    pool: TexturePool,
}

impl Inner {
    fn trim_preview_cache(&mut self, device: &wgpu::Device) {
        self.staging.trim_oversized(texture_pool::MAX_PREVIEW_RESOURCE_BYTES);
        self.pool.reserve_staging(self.staging.allocated_bytes())
            .expect("pruning pre-reserved staging slots cannot grow their charge");
        self.pool.trim(false);
        device.poll(wgpu::Maintain::Poll);
    }

    fn replace_source(&mut self, source: SourcePyramid) {
        self.graph.clear(&mut self.pool);
        if let Some(core) = &mut self.core {
            core.clear(&mut self.pool);
        }
        self.retouch_atlases.clear();
        if let Some(mut previous) = self.source.replace(source) {
            previous.release_mips(&mut self.pool);
        }
    }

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
        Self::new_with_cache_slot(
            PipelineCacheSlot::Ui,
            pipeline_cache::default_gpu_cache_dir(),
        )
    }

    pub fn new_with_cache_slot(
        slot: PipelineCacheSlot,
        cache_dir: Option<PathBuf>,
    ) -> Result<Self> {
        Self::from_context(GpuContext::new_with_cache_slot(slot,cache_dir)?)
    }

    pub fn from_context(context:GpuContext) -> Result<Self> {
        let sampler = context.with_validation_scope("BasicSampler", |device, _| {
            Ok(BasicSampler::new_cached(device, context.pipeline_cache()))
        })?;
        context.mark_pipeline_cache_dirty();
        context.check()?;
        let mut pool = TexturePool::with_cache_budget(DEFAULT_TEXTURE_CACHE_BYTES);
        pool.bind_device_budget(pm_render_contract::gpu_budget::PhysicalDeviceKey::from_renderer(
            &context.identity,
        ).canonical_uuid_or_key())?;
        let mut graph = graph::RenderGraph::default();
        graph.cache.bind_device(&context.device, &context.queue, &mut pool);
        let device_for_evict = context.device.clone();
        let inner = Arc::new(Mutex::new(Inner {
            source: None,
            before_gingiva: None,
            pool,
            staging: StagingRing::default(),
            graph,
            core: None,
            sidecars: sidecars::SidecarStore::default(),
            private_file_cache: None,
            retouch_atlases: render::retouch::RetouchAtlasCache::default(),
            retouch_runtime: None,
        }));
        let inner_weak = Arc::downgrade(&inner);
        let evict_hook: Arc<dyn Fn() -> usize + Send + Sync> = Arc::new(move || {
            let Some(inner_arc) = inner_weak.upgrade() else {
                return 0;
            };
            // Strictly non-blocking: never deadlock if this engine is currently rendering or
            // allocating, and never disrupt an active private-file-cache export.
            let Ok(mut guard) = inner_arc.try_lock() else {
                return 0;
            };
            if guard.private_file_cache.is_some() {
                return 0;
            }
            let before = guard.pool.allocated_bytes();
            if before == 0 {
                return 0;
            }
            {
                let Inner {
                    graph,
                    pool,
                    core,
                    source,
                    staging,
                    sidecars,
                    retouch_atlases,
                    ..
                } = &mut *guard;
                graph.clear(pool);
                if let Some(core) = core {
                    core.clear(pool);
                }
                if let Some(src) = source.as_mut() {
                    src.release_mips(pool);
                }
                staging.trim();
                let _ = pool.reserve_staging(0);
                retouch_atlases.clear();
                let _ = sidecars.trim(pool);
                pool.trim(true);
            }
            device_for_evict.poll(wgpu::Maintain::Wait);
            guard.pool.confirm_allocations();
            let after = guard.pool.allocated_bytes();
            usize::from(after < before)
        });
        inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pool
            .set_eviction_hook(evict_hook);
        Ok(Self {
            context,
            sampler,
            lens_blur: Mutex::new(None),
            inner,
        })
    }

    pub fn set_node_cache_coordinator(&self, coordinator: Option<Arc<dyn graph::cache::NodeCacheCoordinator>>) -> Result<()> {
        self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?.graph.cache.set_coordinator(coordinator);
        Ok(())
    }

    pub fn set_gpu_budget_coordinator(&self, budget: Option<Arc<dyn GpuBudgetCoordinator>>) {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Err(error) = inner.pool.set_budget(budget) {
            eprintln!("[pm-gpu-budget] refused pool binding: {error}");
        }
    }

    pub(crate) fn sync_gpu_budget(&self) {
        if let Ok(inner) = self.inner.lock() {
            inner.pool.confirm_allocations();
        }
    }

    /// Prepare the same retained runtime used by foreground portrait/retouch rendering.
    /// Every CPU build is reported, including startup; no image/model execution is performed.
    pub fn prepare_portrait_pipelines(&self) -> Result<()> {
        let started = std::time::Instant::now();
        self.context.check()?;
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let core_started = std::time::Instant::now();
        let core_built = inner.core.is_none();
        if core_built {
            let delta = core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES;
            inner.pool.reserve_pipeline_asset_delta(delta)?;
            let core = self.context.with_validation_scope("CorePipeline", |device, _| {
                core_pipeline::CorePipeline::new_cached(device, self.context.pipeline_cache())
            });
            match core {
                Ok(core) => { inner.core = Some(core); self.context.mark_pipeline_cache_dirty(); }
                Err(error) => { inner.pool.rollback_pipeline_asset_delta(delta); return Err(error); }
            }
        }
        let core_ms = core_started.elapsed().as_secs_f64() * 1000.0;
        let Inner { pool, retouch_runtime, .. } = &mut *inner;
        let beauty_built = false;
        let beauty_ms = 0.0_f64;
        let retouch_started = std::time::Instant::now();
        let retouch_built = retouch_runtime.is_none();
        render::retouch::RetouchSequenceRuntime::ensure_initialized(retouch_runtime, &self.context, pool)?;
        let retouch_ms = retouch_started.elapsed().as_secs_f64() * 1000.0;
        drop(inner);
        self.sync_gpu_budget();
        self.context.check()?;
        eprintln!("[portrait_prepare] phase=startup core_built={core_built} core_ms={core_ms:.6} beauty_built={beauty_built} beauty_ms={beauty_ms:.6} retouch_built={retouch_built} retouch_ms={retouch_ms:.6} total_ms={:.6}",
            started.elapsed().as_secs_f64() * 1000.0);
        Ok(())
    }

    pub fn prewarm_pipelines(&self, include_export: bool) -> Result<PrewarmPipelineReport> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let mut warmed_count = 0usize;
        if inner.core.is_none() {
            let delta = core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES;
            inner.pool.reserve_pipeline_asset_delta(delta)?;
            let cache = self.context.pipeline_cache();
            let candidate = self.context.with_validation_scope("CorePipeline", |device, _| {
                core_pipeline::CorePipeline::new_cached(device, cache)
            });
            match candidate {
                Ok(core) => {
                    warmed_count += 1;
                    inner.core = Some(core);
                }
                Err(error) => {
                    inner.pool.rollback_pipeline_asset_delta(delta);
                    return Err(error);
                }
            }
        }
        let Inner { core, pool, .. } = &mut *inner;
        let core_ref = core.as_mut().unwrap();
        warmed_count += core_ref.prewarm_all(&self.context, pool, include_export)?;
        drop(inner);
        self.sync_gpu_budget();
        self.context.maybe_save_pipeline_cache();
        Ok(PrewarmPipelineReport {
            warmed_count,
            used_pipeline_cache: self.context.pipeline_cache().is_some(),
            included_export: include_export,
        })
    }

    pub fn flush_pipeline_cache(&self) -> Result<()> {
        self.context.flush_pipeline_cache()
    }

    /// Build only the interactive `Rgba16Float` display `CorePipeline` without holding
    /// `self.inner.lock()`, persisting the warm `ManagedPipelineCache` in the background.
    pub fn prewarm_ui_core(&self) -> Result<bool> {
        self.context.check()?;
        let (need_core, need_relight) = {
            let inner = self
                .inner
                .lock()
                .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
            match &inner.core {
                None => (true, true),
                Some(core) => (false, core.relight.is_none()),
            }
        };
        if !need_core && !need_relight {
            return Ok(false);
        }
        let cache = self.context.pipeline_cache();
        let candidate_core = if need_core {
            Some(self.context.with_validation_scope("CorePipeline", |device, _| {
                core_pipeline::CorePipeline::new_cached(device, cache)
            })?)
        } else {
            None
        };
        let candidate_relight = if need_relight {
            Some(self.context.with_validation_scope("PortraitRelightPass", |device, _| {
                Ok(passes::portrait_relight::PortraitRelightPass::new_for_format_cached(
                    device,
                    &self.context.queue,
                    wgpu::TextureFormat::Rgba16Float,
                    cache,
                ))
            })?)
        } else {
            None
        };
        self.context.mark_pipeline_cache_dirty();
        self.context.maybe_save_pipeline_cache();
        let installed = {
            let mut inner = self
                .inner
                .lock()
                .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
            let Inner { core, pool, .. } = &mut *inner;
            let mut changed = false;
            if core.is_none() {
                if let Some(mut new_core) = candidate_core {
                    let delta = core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES
                        + if candidate_relight.is_some() {
                            passes::portrait_relight::PortraitRelightPass::IMMUTABLE_ASSET_BYTES
                        } else {
                            0
                        };
                    pool.reserve_pipeline_asset_delta(delta)?;
                    if let Some(relight) = candidate_relight {
                        new_core.relight = Some(relight);
                    }
                    *core = Some(new_core);
                    changed = true;
                }
            } else if let Some(core_ref) = core.as_mut() {
                if core_ref.relight.is_none() {
                    if let Some(relight) = candidate_relight {
                        let delta = passes::portrait_relight::PortraitRelightPass::IMMUTABLE_ASSET_BYTES;
                        pool.reserve_pipeline_asset_delta(delta)?;
                        core_ref.relight = Some(relight);
                        changed = true;
                    }
                }
            }
            changed
        };
        if installed {
            self.sync_gpu_budget();
        }
        Ok(installed)
    }

    pub fn set_cancellation_flag(&self,flag:Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.context.set_cancellation_flag(flag);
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
        let source = SourcePyramid::new(width, height, pixels_f16, encoding)?;
        self.load_source_pyramid(source)
    }

    pub fn load_source_pre_sanitized(
        &self,
        width: u32,
        height: u32,
        pixels_f16: &[u8],
        encoding: SourceEncoding,
        alpha_wide: bool,
    ) -> Result<()> {
        let source =
            SourcePyramid::from_pre_sanitized(width, height, pixels_f16, encoding, alpha_wide)?;
        self.load_source_pyramid(source)
    }

    fn load_source_pyramid(&self, mut source: SourcePyramid) -> Result<()> {
        self.context.check()?;
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { pool, sidecars, .. } = &mut *inner;
        let result = source.upload_source_proxies(&self.context, pool)
            .and_then(|_| self.context.check())
            .and_then(|_| sidecars.reset(source.identity, pool));
        if let Err(error) = result {
            for texture in source.mips.drain(..) { pool.discard(texture); }
            return Err(error);
        }
        inner.before_gingiva = None;
        inner.replace_source(source);
        inner.trim_preview_cache(&self.context.device);
        inner.pool.confirm_allocations();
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

    /// Upload or clear the source-owned S1 radial optical correction LUT (`@binding(7)`).
    pub fn set_optical_lut(
        &self,
        lut: Option<&pm_render_contract::OpticalCorrectionLut>,
    ) -> Result<u64> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.set_optical_lut(&self.context, pool, lut)
    }

    /// Clear any active source-owned S1 optical correction LUT and release its GPU buffer.
    pub fn clear_optical_lut(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.clear_optical_lut(pool)
    }

    /// Return the monotonic revision counter of the active source-owned S1 optical LUT.
    pub fn optical_lut_revision(&self) -> Result<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        Ok(inner.sidecars.optical_lut_revision())
    }

    /// Upload or clear the source-owned S4.5 portrait relighting sidecars (`depth_r32f`, `lm194_normal`, `material_mask`).
    pub fn set_relight_sidecar(&self, sidecar: Option<&RelightSidecarInput<'_>>) -> Result<u64> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.set_relight_sidecar(&self.context, pool, sidecar)
    }

    pub fn clear_relight_sidecar(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.clear_relight_sidecar(pool)
    }

    pub fn relight_sidecar_revision(&self) -> Result<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        Ok(inner.sidecars.relight_revision())
    }

    pub fn peak_gpu_bytes(&self) -> Result<u64> {
        Ok(self.inner.lock().map_err(|_|anyhow!("GPU renderer state poisoned"))?.pool.peak_allocated_bytes())
    }
    pub fn resident_gpu_bytes(&self) -> Result<u64> {
        let inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        Ok(inner.pool.allocated_bytes())
    }

    pub fn readback_ms_total(&self)->Result<f64> {
        Ok(self.inner.lock().map_err(|_|anyhow!("GPU renderer state poisoned"))?.staging.readback_ms_total())
    }
    pub fn graph_stats(&self) -> Result<graph::GraphStats> {
        let inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        Ok(inner.graph.last_stats)
    }

    pub fn budget_owner_id(&self) -> Option<String> {
        self.inner.lock().ok().map(|inner| inner.pool.owner_id())
    }

    /// Reclaim non-essential preview/graph/idle/staging/mip caches before or between export
    /// retries while preserving already-uploaded source sidecars (AI/person/warp masks) so the
    /// active export does not drop and immediately re-upload its mask bank under tight VRAM.
    pub fn trim_vram_for_export(&self) -> Result<()> {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        {
            let Inner {
                graph,
                pool,
                core,
                source,
                staging,
                retouch_atlases,
                ..
            } = &mut *inner;
            graph.clear(pool);
            if let Some(core) = core {
                core.clear(pool);
            }
            if let Some(src) = source.as_mut() {
                src.release_mips(pool);
            }
            staging.trim();
            let _ = pool.reserve_staging(0);
            retouch_atlases.clear();
            pool.trim(true);
        }
        self.context.device.poll(wgpu::Maintain::Wait);
        inner.pool.confirm_allocations();
        self.context.check()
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
            let Inner {
                sidecars,
                pool,
                retouch_atlases,
                ..
            } = &mut *inner;
            retouch_atlases.clear();
            sidecars.trim(pool)?;
            pool.trim(true);
            self.context.device.poll(wgpu::Maintain::Wait);
            pool.confirm_allocations();
        } else {
            inner.trim_preview_cache(&self.context.device);
        }
        self.context.check()
    }

    fn lens_blur_pass(&self) -> Result<Arc<passes::lens_blur::LensBlurPass>> {
        let mut slot = self
            .lens_blur
            .lock()
            .map_err(|_| anyhow!("lens blur pipeline lock poisoned"))?;
        self.context.check()?;
        if let Some(pass) = slot.as_ref() {
            return Ok(Arc::clone(pass));
        }
        // Serialize only construction. Failed validation leaves the slot empty
        // so a subsequent frame can retry. Never hold the render graph lock here.
        let pass = pm_render_contract::span_timing::measure("wgpu.lensBlurBuild", "wgpu.lensBlur", || {
            self.context.with_validation_scope("LensBlurPass", |device, _| {
                Ok(passes::lens_blur::LensBlurPass::new(
                    device,
                    self.context.pipeline_cache(),
                ))
            })
        })?;
        let pass = Arc::new(pass);
        *slot = Some(Arc::clone(&pass));
        drop(slot);
        self.context.mark_pipeline_cache_dirty();
        self.context.maybe_save_pipeline_cache();
        Ok(pass)
    }

    pub fn run_lens_blur_rgba8(
        &self,
        rgba: &mut [u8],
        frame_w: u32,
        frame_h: u32,
        depth_w: u32,
        depth_h: u32,
        depth_values: &[f32],
        uniform: passes::lens_blur::LensBlurUniform,
    ) -> Result<()> {
        let frame = passes::lens_blur::LensBlurFrame::new(
            rgba,
            [frame_w, frame_h],
            [depth_w, depth_h],
            depth_values,
            uniform,
        )?;
        pm_render_contract::span_timing::measure("wgpu.lensBlur", "stage.Overlays", || {
            self.lens_blur_pass()?
                .dispatch(&self.context.device, &self.context.queue, frame)
        })
    }
}

impl Drop for WgpuRenderEngine {
    fn drop(&mut self) {
        let _ = self.context.flush_pipeline_cache();
    }
}
