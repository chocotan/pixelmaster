//! Immutable analysis jobs, inference, installation and analysis-backed warp evaluation.

use crate::*;

pub struct PreparedAnalysisJob {
    pub(crate) path: PathBuf,
    pub(crate) stamp: (u64, std::time::SystemTime),
    pub(crate) models: PathBuf,
    pub(crate) source_sha256: [u8; 32],
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) cache_store: Option<Arc<pm_cache::CacheStore>>,
    pub(crate) cache_hub: Arc<cache_hub::SessionCacheHub>,
    pub(crate) backend: Backend,
    pub(crate) render_device: Option<pm_render_contract::GpuIdentity>,
    pub(crate) ort_library: Option<PathBuf>,
    pub(crate) decoded: Arc<pm_engine::DecodedImage>,
    pub(crate) force: bool,
    pub(crate) cancel: CancellationToken,
    pub(crate) stamp_token: OperationStamp,
}

#[derive(Clone)]
pub struct PreparedAnalysisOutcome {
    pub(crate) path: PathBuf,
    pub(crate) stamp: (u64, std::time::SystemTime),
    pub(crate) stamp_token: OperationStamp,
    pub(crate) key: Option<AnalysisCacheKey>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) cache_store: Option<Arc<pm_cache::CacheStore>>,
    pub(crate) from_cache: bool,
    pub(crate) analysis: Arc<PhotoAnalysis>,
    pub(crate) analysis_payload_key: String,
    pub(crate) modelset_digest: Option<[u8; 32]>,
}

impl PreparedAnalysisOutcome {
    /// Persist after publication, outside the Session mutex and the display critical path.
    pub fn persist(&self) {
        if self.from_cache {
            return;
        }
        if let Some(key) = &self.key {
            if let Some(store) = &self.cache_store {
                let _ = analysis_cache::write_to_store(
                    store,
                    key,
                    &self.analysis,
                    pm_cache::PinLevel::SoftProject,
                );
            }
            if let Some(root) = &self.cache_dir {
                analysis_cache::write_in(key, &self.analysis, root);
            }
        }
    }
}

/// Pure stateless warp-grid evaluation using an immutable `PhotoAnalysisHandle`.
/// Safe to execute concurrently while `Session` is busy running a settled render.
pub fn compute_warp_grid_for_analysis(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<(u32, u32, Vec<f32>)> {
    let (gw, gh, data, _) = compute_warp_grid_for_analysis_with_support(
        analysis,
        base_params,
        live_params,
        grid_w,
        grid_h,
    )?;
    Ok((gw, gh, data))
}

/// Includes support from the same live build, without a separate full-resolution evaluation.
pub fn compute_warp_grid_for_analysis_with_support(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<(u32, u32, Vec<f32>, BodySupportReport)> {
    let gw = grid_w.clamp(16, 256);
    let gh = grid_h.clamp(16, 256);
    let (data, support) =
        masks::compute_relative_warp_grid_with_support(analysis, base_params, live_params, gw, gh)?;
    Ok((gw, gh, data, support))
}

impl Session {
    pub fn analysis_snapshot(&self) -> Option<PhotoAnalysisHandle> {
        self.doc.analysis.clone()
    }

    pub(crate) fn configure_ai_runtime(&self) -> Result<()> {
        if self.config.backend != Backend::Cpu && std::env::var_os("PM_AI_CPU").is_none() {
            if let Some(engine) = &self.engine {
                pm_ai::session::configure_render_device(engine.backend_identity())?;
            }
        }
        if let Some(path) = &self.config.ort_library {
            pm_ai::session::configure_ort_library(path)?;
        }
        Ok(())
    }

    /// Snapshot only the analysis actually consumed by this recipe; neutral display never waits for it.
    pub fn prepare_render_analysis_job(
        &mut self,
        recipe: &Recipe,
        neutral: bool,
    ) -> Result<Option<PreparedAnalysisJob>> {
        recipe.validate()?;
        if neutral || self.doc.analysis.is_some() {
            return Ok(None);
        }
        let needs_features = retouch::features_enabled_with_dir(
            &recipe.params,
            self.config.retouch_models_dir.as_deref(),
        );
        let needs_analysis = needs_features
            || (self.config.models_dir.is_some()
                && (pipeline::geometry_sidecar_required(&recipe.params)
                    || self.plan_sync_prebake(recipe, false, false).needs_analysis));
        if !needs_analysis {
            return Ok(None);
        }
        self.prepare_analysis_job(false).map(Some)
    }

    pub fn prepare_analysis_job(&mut self, force: bool) -> Result<PreparedAnalysisJob> {
        self.cancel.check()?;
        let path = self.doc.path.clone().context("no photo loaded")?;
        let stamp = source_stamp(&path)?;
        if Some(stamp) != self.doc.source_stamp {
            bail!("source changed since open; reopen before analysis");
        }
        let models = self.config.models()?.to_path_buf();
        let decoded = self
            .doc
            .decoded
            .as_ref()
            .cloned()
            .context("no decoded photo loaded")?;
        self.notify("analyze", "cache", 0.0);
        Ok(PreparedAnalysisJob {
            path,
            stamp,
            models,
            source_sha256: self.doc.source_sha256.context("loaded source identity unavailable")?,
            cache_dir: self.config.cache_dir.clone(),
            cache_store: self.cache_hub.store().cloned(),
            cache_hub: self.cache_hub.clone(),
            backend: self.config.backend,
            render_device: (self.config.backend != Backend::Cpu
                && std::env::var_os("PM_AI_CPU").is_none())
                .then(|| self.engine.as_ref().map(|engine| engine.backend_identity().clone()))
                .flatten(),
            ort_library: self.config.ort_library.clone(),
            decoded,
            force,
            cancel: self.cancel.clone(),
            stamp_token: self.cancel.operation_stamp(),
        })
    }

    /// Execute AI photo analysis purely from an immutable decoded snapshot without holding
    /// the Session mutex, preventing preview/drag starvation while ONNX models run.
    pub fn run_prepared_analysis(job: PreparedAnalysisJob) -> Result<PreparedAnalysisOutcome> {
        let started = Instant::now();
        job.cancel.check_stamp(&job.stamp_token)?;
        if source_stamp(&job.path)? != job.stamp
            || job.cache_hub.source_sha256(&job.path)? != job.source_sha256
        {
            bail!("source changed before analysis; reopen and retry");
        }
        let key = job.cache_hub.analysis_cache_key_cached(&job.path, &job.models);
        let modelset_digest = key
            .as_ref()
            .map(AnalysisCacheKey::modelset_digest)
            .or_else(|| job.cache_hub.modelset_digest_cached(&job.models));
        let key_ms = started.elapsed().as_secs_f64() * 1000.0;
        let cache_started = Instant::now();
        let cached = if job.force {
            None
        } else {
            key.as_ref().and_then(|k| {
                job.cache_store
                    .as_deref()
                    .and_then(|s| analysis_cache::read_from_store(s, k))
                    .or_else(|| {
                        job.cache_dir
                            .as_ref()
                            .and_then(|root| analysis_cache::read_in(k, root))
                    })
            })
        };
        let from_cache = cached.is_some();
        let cache_ms = cache_started.elapsed().as_secs_f64() * 1000.0;
        let inference_started = Instant::now();
        let analysis = if let Some(analysis) = cached {
            analysis
        } else {
            job.cancel.check_stamp(&job.stamp_token)?;
            if let Some(device) = &job.render_device {
                pm_ai::session::configure_render_device(device)?;
            }
            if let Some(library) = &job.ort_library {
                pm_ai::session::configure_ort_library(library)?;
            }
            let provider = runtime::analysis_models::SharedAnalysisModels::new(
                job.models.clone(), job.backend == Backend::Cpu, job.cache_hub.clone(),
                pm_render_contract::gpu_budget::GpuPriority::Foreground,
                Some((job.cancel.clone(), job.stamp_token.clone())),
            );
            let fresh_res = NativePhotoAnalyzer::with_provider(&job.models, provider)
                .analyze(&job.decoded);
            let _ = crate::runtime::analysis_models::unload_idle_analysis_models(
                &job.cache_hub.gpu_coordinator(),
            );
            let fresh = fresh_res?;
            job.cancel.check_stamp(&job.stamp_token)?;
            fresh
        };
        let inference_ms = inference_started.elapsed().as_secs_f64() * 1000.0;
        job.cancel.check_stamp(&job.stamp_token)?;
        if source_stamp(&job.path)? != job.stamp
            || key != job.cache_hub.analysis_cache_key_cached(&job.path, &job.models)
            || modelset_digest != job.cache_hub.modelset_digest_cached(&job.models)
        {
            bail!("source or models changed during analysis; reopen and retry");
        }
        let analysis = Arc::new(analysis);
        job.cancel.check_stamp(&job.stamp_token)?;
        job.cache_hub.analysis_component_digest_cached(&analysis);
        pm_ai::warp::prewarm_semantic_guard(&analysis, None, 768);
        let analysis_payload_key = crate::snapshot::analysis_payload_key_for_handle(&analysis);
        job.cancel.check_stamp(&job.stamp_token)?;
        eprintln!("[pm-sdk] analysis phases key_ms={key_ms:.2} cache_ms={cache_ms:.2} inference_ms={inference_ms:.2} total_ms={:.2} from_cache={from_cache}", started.elapsed().as_secs_f64() * 1000.0);
        Ok(PreparedAnalysisOutcome {
            path: job.path,
            stamp: job.stamp,
            stamp_token: job.stamp_token,
            key,
            cache_dir: job.cache_dir,
            cache_store: job.cache_store,
            from_cache,
            analysis,
            analysis_payload_key,
            modelset_digest,
        })
    }

    pub fn commit_prepared_analysis(
        &mut self,
        outcome: PreparedAnalysisOutcome,
    ) -> Result<AnalysisSummary> {
        self.cancel.check()?;
        self.cancel.check_stamp(&outcome.stamp_token)?;
        if self.doc.path.as_ref() != Some(&outcome.path)
            || self.doc.source_stamp != Some(outcome.stamp)
        {
            bail!("photo changed during analysis; discarding stale result");
        }
        let started = Instant::now();
        self.notify("analyze", "upload", 0.9);
        let summary = analysis_summary(&outcome.analysis, outcome.from_cache);
        let installed = crate::pipeline::install_analysis_with_payload_key(
            self,
            outcome.analysis.clone(),
            outcome.analysis_payload_key.clone(),
        );
        if self
            .doc
            .analysis
            .as_ref()
            .is_some_and(|analysis| Arc::ptr_eq(analysis, &outcome.analysis))
        {
            if let Some(model) = outcome.modelset_digest {
                self.remember_analysis_contract(model)?;
            }
        }
        installed?;
        eprintln!("[pm-sdk] analysis publication install_ms={:.2} from_cache={}", started.elapsed().as_secs_f64() * 1000.0, outcome.from_cache);
        self.notify("analyze", "ready", 1.0);
        Ok(summary)
    }

    pub fn analyze(&mut self, force: bool) -> Result<AnalysisSummary> {
        let _foreground = self.warmup.enter();
        let _lease = self.cancel.enter(None)?;
        let job = self.prepare_analysis_job(force)?;
        if !job.force && job.cache_dir.is_some() {
            self.notify("analyze", "inference", 0.15);
        }
        let outcome = Self::run_prepared_analysis(job)?;
        let summary = self.commit_prepared_analysis(outcome.clone())?;
        outcome.persist();
        Ok(summary)
    }

    /// Compute a compact `grid_w x grid_h` relative UV displacement field (`[du, dv]` f32 pairs)
    /// from `base_params` to `live_params` so WebGL2 can smoothly warp an already-retouched
    /// preview texture at 120 FPS while dragging face/body liquify sliders.
    pub fn compute_warp_grid(
        &self,
        base_params: &AdjustParams,
        live_params: &AdjustParams,
        grid_w: u32,
        grid_h: u32,
    ) -> Result<Option<(u32, u32, Vec<f32>)>> {
        let Some(analysis) = self.doc.analysis.as_deref() else {
            return Ok(None);
        };
        let gw = grid_w.clamp(16, 256);
        let gh = grid_h.clamp(16, 256);
        let data = masks::compute_relative_warp_grid(analysis, base_params, live_params, gw, gh)?;
        Ok(Some((gw, gh, data)))
    }
}
