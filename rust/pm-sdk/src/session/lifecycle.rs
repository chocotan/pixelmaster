//! Session construction, runtime hooks, cancellation and resource lifecycle.

use crate::*;

impl Session {
    /// Construction is lazy. GPU creation/decoding happens on the first use.
    pub fn new(config: SdkConfig) -> Result<Self> {
        let config = config.normalize()?;
        let cache_hub = Arc::new(cache_hub::SessionCacheHub::new(config.cache_dir.as_deref()));
        Self::build(config, cache_hub)
    }

    /// Construct a session sharing an existing `SessionCacheHub` (e.g. export worker reusing
    /// the UI's decoded-source LRU, SQLite store, and GPU budget coordinator without duplicating 2+ GiB).
    pub fn with_shared_cache(
        config: SdkConfig,
        cache: &BackgroundCacheHandle,
    ) -> Result<Self> {
        let config = config.normalize()?;
        Self::build(config, Arc::clone(&cache.hub))
    }

    fn build(config: SdkConfig, cache_hub: Arc<cache_hub::SessionCacheHub>) -> Result<Self> {
        static RAYON_STACK_INIT: std::sync::Once = std::sync::Once::new();
        RAYON_STACK_INIT.call_once(|| {
            let _ = rayon::ThreadPoolBuilder::new()
                .stack_size(8 << 20)
                .build_global();
        });
        let cancel = CancellationToken::default();
        let metrics_interceptor = Arc::new(SlowFrameMetricsInterceptor::default());
        let mut interceptors = InterceptorChain::new();
        interceptors.push(Arc::new(CancelGuardInterceptor::new(cancel.clone())));
        interceptors.push(metrics_interceptor.clone());
        if let Some(ort_lib) = config.ort_library.as_deref() {
            let _ = pm_ai::session::configure_ort_library(ort_lib);
        }
        let materials = super::materials::MaterialServices::new(cache_hub.ram_budgets());
        let retouch_pool = retouch::model_pool::RetouchModelPool::global();
        let gpu = cache_hub.gpu_coordinator();
        retouch_pool.ensure_reclaim_hook(&gpu);
        Self::register_standalone_ort_reclaim_hook(&gpu);
        let sync = RendererSyncState::default();
        #[cfg(feature = "wgpu-backend")]
        sync.raw_owned
            .attach_external_disk_budget(cache_hub::spool_external_adapter(
                cache_hub.spool_budget(),
            ));
        Ok(Self {
            diagnostics: Default::default(),
            warmup: Default::default(),
            config,
            #[cfg(feature = "local-retouch")]
            sxb_candidate: None,
            cache_hub,
            materials,
            retouch_pool,
            last_pyramid_digest: None,
            latest_recipe: None,
            histogram_cache: None,
            async_histogram: Arc::new(std::sync::Mutex::new(None)),
            engine: None,
            owns_renderer: true,
            worker_path: String::new(),
            doc: LoadedDocument::default(),
            sync,
            tools: ManualToolsState::default(),
            cancel,
            progress: None,
            depth_wakeup: None,
            retouch: retouch::RetouchRuntime::default(),
            retouch_revision: AtomicU64::new(0),
            trace_id: AtomicU64::new(0),
            interceptors,
            metrics_interceptor,
            events: EventBus::new(),
        })
    }

    pub fn add_interceptor(&mut self, interceptor: Arc<dyn RenderInterceptor>) {
        self.interceptors.push(interceptor);
    }

    pub fn subscribe_events(&mut self, listener: runtime::events::EventListener) {
        self.events.subscribe(listener);
    }

    pub fn set_vram_strategy(&mut self, strategy: Arc<dyn VramBudgetStrategy>) {
        self.retouch.set_vram_strategy(strategy);
    }

    pub fn config(&self) -> &SdkConfig {
        &self.config
    }

    /// Attach a caller-supplied UI/request trace ID for structured `[pm-trace]` logs.
    pub fn set_trace_id(&self, trace_id: u64) {
        self.trace_id.store(trace_id, Ordering::Release);
    }

    /// Current trace ID attached to this session (`0` when unset).
    pub fn trace_id(&self) -> u64 {
        self.trace_id.load(Ordering::Acquire)
    }

    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    /// Abort cache-owned model work before waiting for exclusive Session access.
    pub fn model_work_cancellation_handle(&self) -> execution::ModelWorkCancellation {
        self.materials.model_work_cancellation.clone()
    }

    /// Attach an optional GPU delta atlas bridge (e.g. `pm-gpu-engine::passes::RetouchCompositePass`)
    /// so L2+L3 retouch compositing can stay on GPU without CPU roundtrips.
    pub fn set_gpu_delta_atlas_bridge(&mut self, bridge: Option<Arc<dyn GpuDeltaAtlasBridge>>) {
        self.retouch.set_gpu_bridge(bridge);
    }

    /// Execute a queued request using the stamp captured before waiting for this Session.
    pub fn with_operation<T>(
        &mut self,
        stamp: OperationStamp,
        op: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let _foreground = self.warmup.enter_with_gpu(self.cache_hub.gpu_coordinator());
        let _lease = self.cancel.enter(Some(stamp))?;
        op(self)
    }

    /// Supplied by the bridge after acquiring the Session lock.
    pub fn set_lock_wait_ms(&mut self, ms: f64) {
        self.diagnostics.lock_wait_ms = ms;
    }

    pub fn set_progress_handler(&mut self, handler: Option<ProgressHandler>) {
        self.progress = handler;
    }

    pub fn set_depth_ready_wakeup(&mut self, wakeup: Option<Arc<dyn Fn() + Send + Sync>>) {
        self.depth_wakeup = wakeup;
    }

    pub(crate) fn notify(&self, operation: &str, stage: &str, fraction: f32) {
        if let Some(handler) = &self.progress {
            handler(Progress {
                operation: operation.into(),
                stage: stage.into(),
                fraction,
                cancellation_generation: Some(
                    self.cancel.operation_stamp().cancellation_generation(),
                ),
            })
        }
    }

    pub(crate) fn ensure_engine(&mut self) -> Result<&dyn RenderBackend> {
        if self.engine.is_none() {
            let (engine, path) = self.cache_hub.take_renderer(&self.config)?;
            self.install_engine(engine)?;
            self.worker_path = path;
        }
        self.engine.as_deref().context("SDK renderer unavailable")
    }

    fn install_engine(&mut self, engine: Box<dyn RenderBackend>) -> Result<()> {
        #[cfg(feature = "wgpu-backend")]
        engine.set_node_cache_coordinator(Some(self.materials.cache.clone()))?;
        let gpu = self.cache_hub.gpu_coordinator();
        self.retouch_pool.ensure_reclaim_hook(&gpu);
        Self::register_standalone_ort_reclaim_hook(&gpu);
        self.engine = Some(engine);
        Ok(())
    }

    fn register_standalone_ort_reclaim_hook(
        gpu: &Arc<crate::runtime::GlobalGpuBudgetCoordinator>,
    ) {
        use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
        let hook_id = format!("standalone_ort:{}", gpu.device_key().canonical_uuid_or_key());
        gpu.register_keyed_reclaim_hook(
            hook_id,
            Arc::new(|| {
                pm_ai::qyg_v21::unload_idle_session();
                pm_ai::eyelid_v2::unload_idle_sessions();
                pm_ai::skin_db::unload_idle_sessions();
                pm_ai::sxb_v2::unload_idle_sessions();
                pm_ai::jw_v6::unload_idle_sessions();
                pm_ai::wrinkles_323::unload_idle_sessions();
                pm_ai::clothes_wrinkle::unload_idle_sessions();
                pm_ai::cw_v6::unload_idle_sessions();
                crate::retouch::clear_wrinkles323_shared_cache();
                // Standalone sessions do not report exact freed counts; return 0 so the
                // bounded reclaim loop never spins when no tracked pool/engine freed bytes.
                0
            }),
        );
    }

    #[cfg(feature="wgpu-backend")]
    pub fn for_display(config: SdkConfig, adapter:&wgpu::Adapter, index:usize, device:wgpu::Device, queue:wgpu::Queue) -> Result<Self> {
        let mut session=Self::new(config)?;
        session.owns_renderer = false;
        let engine = Box::new(pm_engine::WgpuBackend::for_display(adapter,index,device,queue)?);
        session.cache_hub.update_gpu_device_identity(engine.backend_identity())?;
        session.install_engine(engine)?;
        Ok(session)
    }

    pub fn prewarm_ui_core(&mut self) -> Result<bool> {
        self.ensure_engine()?.prewarm_ui_core()
    }

    pub fn probe_backend(&mut self) -> Result<BackendInfo> {
        let _lease = self.cancel.enter(None)?;
        let id = self.ensure_engine()?.backend_identity().clone();
        Ok(BackendInfo {
            backend: id.backend,
            device_name: id.name,
            worker_path: self.worker_path.clone(),
            ptx_target: id.ptx_target,
        })
    }

    /// Release native resources promptly; the session can subsequently open a photo again.
    pub fn close(&mut self) {
        crate::runtime::analysis_models::unload_idle_analysis_models_all();
        crate::runtime::analysis_models::unload_idle_analysis_models(&self.cache_hub.gpu_coordinator());
        for gpu in crate::runtime::all_global_gpu_coordinators() {
            let _ = self.retouch_pool.unload_idle_models(gpu.as_ref());
        }
        pm_ai::qyg_v21::unload_idle_session();
        pm_ai::eyelid_v2::unload_idle_sessions();
        pm_ai::skin_db::unload_idle_sessions();
        pm_ai::sxb_v2::unload_idle_sessions();
        pm_ai::jw_v6::unload_idle_sessions();
        pm_ai::wrinkles_323::unload_idle_sessions();
        pm_ai::clothes_wrinkle::unload_idle_sessions();
        pm_ai::cw_v6::unload_idle_sessions();
        crate::retouch::clear_wrinkles323_shared_cache();
        self.tools.ai_remove.unload_heavy_models();
        self.retouch.trim_resident_sessions(4);
        self.warmup.invalidate();
        self.cancel_retouch_preprocess();
        self.engine = None;
        self.doc.clear();
        #[cfg(feature = "local-retouch")]
        { self.sxb_candidate = None; }
        self.materials.close();
        self.last_pyramid_digest = None;
        self.latest_recipe = None;
        if Arc::strong_count(&self.cache_hub) <= 1 {
            self.cache_hub
                .decoded_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            cache_hub::SessionCacheHub::close_renderer(&mut self.cache_hub);
        }
        self.sync.reset_all();
        self.tools.reset_all();
        self.retouch = retouch::RetouchRuntime::default();
        self.histogram_cache = None;
        *self
            .async_histogram
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
        self.diagnostics = Default::default();
    }

    /// Reclaim idle analysis/retouch models and GPU staging/texture pools on idle, occlusion, or VRAM pressure.
    pub fn trim_idle_resources(&self, aggressive: bool) -> Result<bool> {
        use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
        let gpu = self.cache_hub.gpu_coordinator();
        crate::runtime::analysis_models::unload_idle_analysis_models_all();
        crate::runtime::analysis_models::unload_idle_analysis_models(&gpu);
        if aggressive || gpu.pressure_trim_requested() {
            for coord in crate::runtime::all_global_gpu_coordinators() {
                let _ = self.retouch_pool.unload_idle_models(coord.as_ref());
            }
            let _ = self.retouch_pool.unload_idle_models(gpu.as_ref());
            pm_ai::qyg_v21::unload_idle_session();
            pm_ai::eyelid_v2::unload_idle_sessions();
            pm_ai::skin_db::unload_idle_sessions();
            pm_ai::sxb_v2::unload_idle_sessions();
            pm_ai::jw_v6::unload_idle_sessions();
            pm_ai::wrinkles_323::unload_idle_sessions();
            pm_ai::clothes_wrinkle::unload_idle_sessions();
            pm_ai::cw_v6::unload_idle_sessions();
            crate::retouch::clear_wrinkles323_shared_cache();
            crate::overlays::lens_blur::unload_depth_estimator();
        }
        if let Some(engine) = self.engine.as_ref() {
            engine.trim_vram(aggressive)?;
        }
        Ok(true)
    }

    /// Mutable idle/minimize reclamation: also unloads `AiRemove` heavy sessions, clears
    /// cached zoom material, and trims resident legacy retouch sessions.
    pub fn trim_idle_resources_mut(&mut self, aggressive: bool) -> Result<bool> {
        self.tools.ai_remove.unload_heavy_models();
        self.tools.local_ai_models.unload();
        self.retouch.clear_zoom_material();
        self.retouch.trim_resident_sessions(if aggressive { 0 } else { 2 });
        self.trim_idle_resources(aggressive)
    }

    pub fn global_spool_budget(&self) -> Arc<pm_cache::SpoolBudget> {
        Arc::clone(self.cache_hub.spool_budget())
    }

    pub fn gpu_budget_snapshot(&self) -> pm_render_contract::gpu_budget::GpuBudgetSnapshot {
        use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
        self.cache_hub.gpu_coordinator().snapshot()
    }

    /// Enter a scoped low-VRAM export guard enabling Tier-1 cache eviction and Tier-2 dynamic
    /// safety floor backoff on this session's physical GPU for the guard's lifetime.
    /// Ensures the physical WGPU adapter is bound first so the guard never attaches to a
    /// pre-init placeholder coordinator before `open_for_export` creates the engine.
    pub fn enter_export_vram_scope(
        &mut self,
    ) -> pm_render_contract::gpu_budget::GpuExportScopeGuard {
        let _ = self.ensure_engine();
        let gpu: Arc<dyn pm_render_contract::gpu_budget::GpuBudgetCoordinator> =
            self.cache_hub.gpu_coordinator();
        pm_render_contract::gpu_budget::GpuExportScopeGuard::enter(gpu)
    }

    /// Inspect the current 3-tier export VRAM plan for this session's physical GPU.
    pub fn export_vram_plan(&self) -> pm_render_contract::gpu_budget::ExportVramPlan {
        use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
        self.cache_hub.gpu_coordinator().export_vram_plan()
    }

    /// Tier-1 pre-export cache eviction: unload idle ORT sessions (analysis, retouch, RawNIND,
    /// standalone endpoints, AI remove), trim cross-engine interactive preview/display/graph GPU
    /// caches (excluding this export session's own resident sidecars), reclaim this session's
    /// preview/graph/mip/idle textures, and re-query live physical VRAM headroom.
    pub(crate) fn evict_caches_for_low_vram_export(
        &mut self,
        aggressive_self: bool,
    ) -> pm_render_contract::gpu_budget::ExportVramPlan {
        use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
        #[cfg(feature = "wgpu-backend")]
        self.sync.raw_owned.unload_idle_model_for_export();
        self.tools.ai_remove.unload_heavy_models();
        self.retouch.clear_zoom_material();
        self.retouch.trim_resident_sessions(if aggressive_self { 0 } else { 2 });
        let gpu = self.cache_hub.gpu_coordinator();
        crate::runtime::analysis_models::unload_idle_analysis_models_all();
        crate::runtime::analysis_models::unload_idle_analysis_models(&gpu);
        for coord in crate::runtime::all_global_gpu_coordinators() {
            let _ = self.retouch_pool.unload_idle_models(coord.as_ref());
        }
        let _ = self.retouch_pool.unload_idle_models(gpu.as_ref());
        pm_ai::qyg_v21::unload_idle_session();
        pm_ai::eyelid_v2::unload_idle_sessions();
        pm_ai::skin_db::unload_idle_sessions();
        pm_ai::sxb_v2::unload_idle_sessions();
        pm_ai::jw_v6::unload_idle_sessions();
        pm_ai::wrinkles_323::unload_idle_sessions();
        pm_ai::clothes_wrinkle::unload_idle_sessions();
        pm_ai::cw_v6::unload_idle_sessions();
        crate::retouch::clear_wrinkles323_shared_cache();
        crate::overlays::lens_blur::unload_depth_estimator();
        let self_owner = self.engine.as_ref().and_then(|e| e.gpu_budget_owner_id());
        if let Some(engine) = self.engine.as_ref() {
            let _ = engine.trim_vram_for_export();
        }
        let _ = gpu.trigger_export_eviction(self_owner.as_deref());
        gpu.export_vram_plan()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.close();
    }
}
