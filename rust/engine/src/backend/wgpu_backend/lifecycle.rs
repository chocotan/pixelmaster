//! Backend source transactions, metadata validation and readiness.
use super::*;
impl WgpuBackend {
    pub fn new() -> Result<Self> {
        let engine = WgpuRenderEngine::new()?;
        Ok(Self {
            engine: Arc::new(engine),
            portrait_warmup: Once::new(),
            state: Mutex::new(BackendState::default()),
        })
    }
    pub fn new_with_cache_slot(
        slot: pm_gpu_engine::PipelineCacheSlot,
        cache_dir: Option<std::path::PathBuf>,
    ) -> Result<Self> {
        Self::new_on_demand(slot, cache_dir)
    }
    pub fn new_on_demand(
        slot: pm_gpu_engine::PipelineCacheSlot,
        cache_dir: Option<std::path::PathBuf>,
    ) -> Result<Self> {
        Self::from_engine(WgpuRenderEngine::new_with_cache_slot(slot, cache_dir)?)
    }
    pub fn for_display(adapter:&wgpu::Adapter,index:usize,device:wgpu::Device,queue:wgpu::Queue)->Result<Self>{
        let context=pm_gpu_engine::GpuContext::from_device(adapter,index,device,queue,
            pm_gpu_engine::PipelineCacheSlot::Ui,pm_gpu_engine::default_gpu_cache_dir());
        Self::from_engine(WgpuRenderEngine::from_context(context)?)
    }
    fn from_engine(engine:WgpuRenderEngine)->Result<Self>{
        Ok(Self {
            engine: Arc::new(engine),
            portrait_warmup: Once::new(),
            state: Mutex::new(BackendState::default()),
        })
    }
    pub fn graph_stats(&self) -> Result<pm_gpu_engine::graph::GraphStats> {
        self.engine.graph_stats()
    }
    pub fn peak_gpu_bytes(&self) -> Result<u64> { self.engine.peak_gpu_bytes() }
    pub fn resident_gpu_bytes(&self) -> Result<u64> {
        self.engine.resident_gpu_bytes()
    }
    pub(super) fn state(&self) -> Result<MutexGuard<'_, BackendState>> {
        self.state
            .lock()
            .map_err(|_| anyhow!("wgpu source/curve transaction lock is poisoned"))
    }
    pub(super) fn lifecycle_state(&self) -> Result<RendererState> {
        match self.state.try_lock() {
            Ok(_) => self.engine.renderer_state(),
            Err(TryLockError::WouldBlock) => Ok(RendererState::Rendering),
            Err(TryLockError::Poisoned(_)) => {
                Err(anyhow!("wgpu source/curve transaction lock is poisoned"))
            }
        }
    }
    pub(super) fn load_original(&self, decoded: &DecodedImage) -> Result<()> {
        let source = validate_source(decoded)?;
        let mut state = self.state()?;
        ensure!(state.private_file_cache.is_none(), "source replacement conflicts with private file export");
        self.engine.load_source(
            decoded.width,
            decoded.height,
            &decoded.pixels_f16,
            decoded.encoding,
        )?;
        let source_color_match_stats =
            crate::color_match::ColorMatchStats::from_decoded_image(decoded).ok();
        let preserved_lut_path = state.global_lut_path.clone();
        let preserved_creative_look = state.creative_look_source.clone();
        *state = BackendState {
            source: Some(source),
            source_color_match_stats,
            global_lut_path: preserved_lut_path,
            creative_look_source: preserved_creative_look,
            ..Default::default()
        };
        Ok(())
    }
    pub(super) fn geometry_size(&self, params: &AdjustParams) -> Result<(u32, u32)> {
        let state = self.state()?;
        let source = state.source.context("no wgpu source loaded")?;
        let source_params=state.source_params(params)?;
        wgpu_params::pack_with_geometry(
            &source_params,
            source,
            source.width,
            source.height,
            self.engine.has_geometry_sidecar()?,
        )?;
        Ok(params
            .crop
            .frame(crate::crop::SourceSize {
                width: source.width,
                height: source.height,
            })
            .map_err(anyhow::Error::msg)?
            .native_size())
    }
}
pub(super) fn validate_source(decoded: &DecodedImage) -> Result<GpuSourceInfo> {
    let source = GpuSourceInfo::from(decoded);
    source.validate()?;
    let expected = u64::from(source.width)
        .checked_mul(u64::from(source.height))
        .and_then(|n| n.checked_mul(8))
        .context("wgpu packed source byte size overflow")?;
    ensure!(
        expected == decoded.pixels_f16.len() as u64,
        "wgpu source must contain tight packed RGBA-f16 bytes"
    );
    Ok(source)
}
