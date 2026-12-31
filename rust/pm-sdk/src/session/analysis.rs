//! Immutable analysis jobs, inference, installation and analysis-backed warp evaluation.

use crate::session_state::{AnalysisRevision, AnalysisVersion, SourceVersion};
use pm_ai::analysis_models::AnalysisModelKind;
use pm_ai::analyzer::AnalysisScope;
use pm_ai::portrait_trace as trace;
use pm_render_contract::gpu_budget::GpuPriority;
use crate::*;

mod shared;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct BodyShapingDemand {
    /// `body_slim` or `body_slim_inc` active -> requires `body_shaping_v1` (+ `body_condition_v1` when faces exist & !pregnant_protect).
    pub global_flow: bool,
    pub pregnant_protect: bool,
    /// `slim_arm`, `thigh`, `calf`, `slim_waist`, or `body_fluency` active -> requires `body_shaping_local_v1`.
    pub local_limb_mask: bool,
    /// Any body geometry control active (`liquify.body_active()`).
    pub any_body_active: bool,
}

impl BodyShapingDemand {
    pub(crate) fn from_params(params: &AdjustParams) -> Self {
        let liquify = crate::masks::liquify_params_from_adjust(params);
        let global_flow = liquify.body_slim.abs() > 0.01 || liquify.body_slim_inc.abs() > 0.01;
        let local_limb_mask = liquify.slim_arm.abs() > 0.01
            || liquify.thigh.abs() > 0.01
            || liquify.calf.abs() > 0.01
            || liquify.slim_waist.abs() > 0.01
            || liquify.body_fluency.abs() > 0.01;
        let any_body_active = liquify.body_active();
        Self {
            global_flow,
            pregnant_protect: liquify.pregnant_protect > 0.5,
            local_limb_mask,
            any_body_active,
        }
    }

    pub(crate) const fn required_scope(self) -> AnalysisScope {
        if self.any_body_active {
            AnalysisScope::Full
        } else {
            AnalysisScope::Base
        }
    }

    pub(crate) const fn requires_explicit_models(self) -> bool {
        self.global_flow || self.local_limb_mask
    }
}

pub(crate) fn validate_explicit_body_shaping_demand(
    models_dir: &Path,
    demand: BodyShapingDemand,
    analysis: Option<&PhotoAnalysis>,
) -> Result<()> {
    if demand.global_flow {
        AnalysisModelKind::BodyShaping.resolve_required_for_explicit_feature(models_dir)?;
        if !demand.pregnant_protect {
            if let Some(a) = analysis {
                if !a.context.faces.is_empty() {
                    AnalysisModelKind::BodyCondition
                        .resolve_required_for_explicit_feature(models_dir)?;
                }
            }
        }
        if let Some(a) = analysis {
            if !a.context.poses.is_empty() {
                anyhow::ensure!(
                    a.body_shaping_materials.len() == a.context.poses.len()
                        && a.body_shaping_materials
                            .iter()
                            .all(|m| m.base_fields.is_some()),
                    "美体全身变形模型 {} 材料不可用，无法执行所请求的美体操作",
                    AnalysisModelKind::BodyShaping.filename()
                );
                if !demand.pregnant_protect {
                    let missing_route = a
                        .context
                        .poses
                        .iter()
                        .zip(&a.body_shaping_materials)
                        .any(|(pose, m)| pose.face_index.is_some() && m.normal_condition.is_none());
                    if missing_route {
                        AnalysisModelKind::BodyCondition
                            .resolve_required_for_explicit_feature(models_dir)?;
                        bail!(
                            "美体路由模型 {} 材料不可用，无法执行所请求的美体操作",
                            AnalysisModelKind::BodyCondition.filename()
                        );
                    }
                }
            }
        }
    }
    if demand.local_limb_mask {
        AnalysisModelKind::BodyShapingLocal.resolve_required_for_explicit_feature(models_dir)?;
        if let Some(a) = analysis {
            if !a.context.poses.is_empty() {
                anyhow::ensure!(
                    a.body_shaping_materials.len() == a.context.poses.len()
                        && a.body_shaping_materials
                            .iter()
                            .all(|m| m.local_mask.is_some()),
                    "美体局部蒙版模型 {} 材料不可用，无法执行所请求的美体操作",
                    AnalysisModelKind::BodyShapingLocal.filename()
                );
            }
        }
    }
    Ok(())
}

pub struct PreparedAnalysisJob {
    trace: Option<trace::Call>,
    catalog: ModelCatalogSnapshot,
    revision: (Arc<AnalysisRevision>, u64),
    pinned: bool,
    document_epoch: u64,
    interest: Option<(CancellationToken, OperationStamp)>,
    priority: GpuPriority,
    pub(crate) path: PathBuf,
    pub(crate) version: SourceVersion,
    pub(crate) models: PathBuf,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) cache_store: Option<Arc<pm_cache::CacheStore>>,
    pub(crate) cache_hub: Arc<cache_hub::SessionCacheHub>,
    pub(crate) backend: Backend,
    pub(crate) ort_library: Option<PathBuf>,
    pub(crate) decoded: Arc<pm_engine::DecodedImage>,
    pub(crate) force: bool,
    pub(crate) scope: AnalysisScope,
    pub(crate) body_demand: BodyShapingDemand,
    base_analysis: Option<(Arc<PhotoAnalysis>, AnalysisVersion, [u8; 32])>,
    pub(crate) cancel: CancellationToken,
    pub(crate) stamp_token: OperationStamp,
}

#[derive(Clone)]
pub struct PreparedAnalysisOutcome {
    pub(crate) path: PathBuf,
    pub(crate) version: SourceVersion,
    pub(crate) stamp_token: OperationStamp,
    pub(crate) key: Option<shared::Publication>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) cache_store: Option<Arc<pm_cache::CacheStore>>,
    pub(crate) from_cache: bool,
    pub(crate) analysis: Arc<PhotoAnalysis>,
    pub(crate) analysis_payload_key: String,
    pub(crate) modelset_digest: Option<[u8; 32]>,
    pub(crate) scope: AnalysisScope,
    pub(crate) force: bool,
}

impl PreparedAnalysisOutcome {
    pub fn summary(&self) -> AnalysisSummary {
        analysis_summary(&self.analysis, self.from_cache)
    }

    pub fn timings(&self) -> AnalysisTimings {
        self.key.as_ref().map(|p| p.timings).unwrap_or_default()
    }

    /// Persist after publication, outside the Session mutex and the display critical path.
    pub fn persist(&self) {
        if let Some(publication) = &self.key {
            if let Err(error) = publication.persist(self, false) {
                eprintln!("[pm-sdk] analysis persistence: {error:#}");
            }
        }
    }

    pub(crate) fn persist_required(&self) -> Result<()> {
        self.key.as_ref().context("项目缓存版本不可用")?.persist(self, true)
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
    /// Geometry may consume analysis even when there is no local mask document.
    pub fn geometry_analysis_scope(params: &AdjustParams) -> Option<AnalysisScope> {
        pipeline::geometry_sidecar_required(params)
            .then(|| BodyShapingDemand::from_params(params).required_scope())
    }

    /// Validate actual inputs under the export's entered catalog, not the live directory.
    pub fn verify_export_analysis(&self, required: AnalysisScope, masks: bool) -> Result<()> {
        let v = self.doc.analysis_version.as_ref().context("missing export analysis version")?;
        let scope = self.doc.analysis_scope.context("missing export analysis scope")?;
        let contract = self.doc.analysis_contract.as_ref().context("missing export analysis contract")?;
        let path = self.doc.path.as_deref().context("missing export source")?;
        anyhow::ensure!(
            !v.transient && (!masks || v.usable_masks) && scope.satisfies(required)
                && self.analysis_satisfies(scope)
                && v.matches(path, self.config.backend, &self.cache_hub)
                && self.cache_hub.modelset_digest_verified_for_scope(&v.models, scope)
                    == Some(contract.request().model_id),
            "分析模型或执行环境已变更，无法发布精确导出"
        );
        Ok(())
    }

    pub(crate) fn verify_export_inputs(&self, uses_analysis: bool) -> Result<()> {
        if let Some(scope) = self.doc.analysis_scope.filter(|_| uses_analysis) {
            if self.doc.analysis_version.is_some() {
                self.verify_export_analysis(scope, false)?;
            }
        }
        if let Some((path, _)) = &self.sync.active_dcp_key {
            anyhow::ensure!(Some(self.cache_hub.dcp_sha256(Path::new(path))?) == self.doc.dcp_content_sha256,
                "DCP profile changed before export publication");
        }
        Ok(())
    }

    pub fn analysis_snapshot(&self) -> Option<PhotoAnalysisHandle> {
        self.doc.analysis.clone()
    }

    /// Document-local order, independent of the shared cache key and refresh generation.
    pub fn installed_analysis_snapshot(&self) -> Option<(u64, AnalysisSummary, PhotoAnalysisHandle)> {
        let analysis = self.doc.analysis.as_ref()?;
        Some((
            self.doc.analysis_install_id,
            analysis_summary(analysis, self.doc.analysis_from_cache),
            analysis.clone(),
        ))
    }

    pub(crate) fn configure_ai_runtime(&self) -> Result<()> {
        if self.config.backend != Backend::Cpu && !pm_ai::session::pm_ai_cpu_enabled() {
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
    /// Pure clothes/face/retouch recipes request `AnalysisScope::Base` without loading body-shaping
    /// models; enabling body shaping later upgrades cleanly to `AnalysisScope::Full`.
    pub fn prepare_render_analysis_job(
        &mut self,
        recipe: &Recipe,
        neutral: bool,
    ) -> Result<Option<PreparedAnalysisJob>> {
        recipe.validate()?;
        if neutral {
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
        let body_demand = BodyShapingDemand::from_params(&recipe.params);
        let required_scope = body_demand.required_scope();
        if self.analysis_satisfies(required_scope) {
            if body_demand.requires_explicit_models() {
                if let Some(models_dir) = self.config.models_dir.as_deref() {
                    validate_explicit_body_shaping_demand(models_dir, body_demand, self.doc.analysis.as_deref())?;
                }
            }
            return Ok(None);
        }
        let job = self.prepare_analysis_job_with_scope(false, required_scope, body_demand)?;
        let _trace = trace::enter(job.trace);
        trace::event("render_analysis", || {
            serde_json::json!({
                "needs_features": needs_features,
                "scope": format!("{:?}", required_scope),
                "upgrade_from_base": job.base_analysis.is_some(),
            })
        });
        Ok(Some(job))
    }

    /// Rebind ready portrait material to this preview's epoch and interest. Never read
    /// a photo blob, join a producer, or issue a refresh just to open a neutral frame.
    pub fn ready_preview_analysis(
        &mut self,
        interest: CancellationToken,
    ) -> Result<Option<PreparedAnalysisOutcome>> {
        self.ready_preview_analysis_with_disk(interest, false)
    }

    /// Rebind ready portrait material to this preview's epoch and interest. When `allow_disk`
    /// is true (photo requires AI analysis), also probe the disk analysis cache (~40 ms)
    /// before emitting a preliminary render or rerunning inference.
    pub fn ready_preview_analysis_with_disk(
        &mut self,
        interest: CancellationToken,
        allow_disk: bool,
    ) -> Result<Option<PreparedAnalysisOutcome>> {
        let stashed = self.doc.reopening_analysis.as_ref();
        let Some(version) = self.doc.source_version() else { return Ok(None) };
        let has_disk_store = allow_disk
            && (self.cache_hub.store().is_some() || self.config.cache_dir.is_some());
        if self.doc.export_generation.is_some()
            || self.doc.analysis.is_some()
            || (!has_disk_store
                && stashed.is_none()
                && !shared::shared_materials(&self.cache_hub).has_ready_analysis(version.sha256))
        {
            return Ok(None);
        }
        let job = self
            .analysis_job_snapshot(false, AnalysisScope::Base, Default::default(), true)?
            .with_interest(interest);
        let _trace = trace::enter(job.trace);
        let _catalog = job.catalog.enter();
        crate::cache_hub::validate_base_models(&job.models)?;
        for scope in [AnalysisScope::Full, AnalysisScope::Base] {
            if let Some(outcome) = job.probe_cached_outcome(scope, allow_disk, stashed)? {
                return Ok(Some(outcome));
            }
        }
        self.doc.reopening_analysis = None;
        Ok(None)
    }

    /// A local selection needs the segmentation bank, not body-shaping materials.
    pub fn prepare_local_masks(&mut self, force: bool) -> Result<PreparedAnalysisJob> {
        self.prepare_analysis_job_with_scope(force, AnalysisScope::Base, BodyShapingDemand::default())
    }

    pub fn prepare_analysis_job(&mut self, force: bool) -> Result<PreparedAnalysisJob> {
        let job = self.prepare_analysis_job_with_scope(
            force,
            AnalysisScope::Full,
            BodyShapingDemand::default(),
        )?;
        if self.config.pipeline_cache_slot == Some(crate::PipelineCacheSlotKind::Ui) {
            if let Some(engine) = &self.engine {
                engine.prepare_portrait_background();
            }
        }
        Ok(job)
    }

    pub(crate) fn prepare_analysis_job_with_scope(
        &mut self,
        force: bool,
        scope: AnalysisScope,
        body_demand: BodyShapingDemand,
    ) -> Result<PreparedAnalysisJob> {
        self.analysis_job_snapshot(force, scope, body_demand, false)
    }

    fn analysis_job_snapshot(
        &self,
        force: bool,
        scope: AnalysisScope,
        body_demand: BodyShapingDemand,
        probe: bool,
    ) -> Result<PreparedAnalysisJob> {
        self.cancel.check()?;
        let path = self.doc.path.clone().context("no photo loaded")?;
        let version = self.doc.source_version().context("loaded source identity unavailable")?;
        if source_stamp(&path)? != version.stamp {
            bail!("source changed since open; reopen before analysis");
        }
        let models = self.config.models()?.to_path_buf();
        let decoded = self
            .doc
            .decoded
            .as_ref()
            .cloned()
            .context("no decoded photo loaded")?;
        let trace = trace::start(Some(version.sha256));
        let _trace = trace::enter(trace);
        if !probe {
            self.notify("analyze", "cache", 0.0);
            trace::event("prepare_analysis", || {
                serde_json::json!({"force": force, "scope": format!("{:?}", scope)})
            });
            let gpu = self.cache_hub.gpu_coordinator();
            runtime::analysis_models::retire_idle_analysis_models(&gpu);
            if self.doc.export_generation.is_some() {
                let _ = self.retouch_pool.unload_idle_models(gpu.as_ref());
            }
        }
        let catalog = ModelCatalogSnapshot::capture()?;
        catalog.validate_analysis(scope)?;
        self.cache_hub.ensure_analysis_device(&self.config)?;
        let pin = self.doc.export_generation;
        anyhow::ensure!(!force || pin.is_none(), "cannot refresh a pinned export");
        let mut revision = shared::revision(
            &self.config.cache_dir,
            self.cache_hub.store().map(Arc::as_ref),
            version.sha256,
            force,
        )?;
        if let Some(generation) = pin {
            revision.1 = generation;
        }
        let base_analysis = if !force && scope == AnalysisScope::Full
            && self.doc.analysis_scope == Some(AnalysisScope::Base)
            && self.analysis_satisfies(AnalysisScope::Base)
        {
            self.doc.analysis_version.as_ref().filter(|v| !v.transient).and_then(|v| {
                let model = self.doc.analysis_contract.as_ref()?.request().model_id;
                Some((self.doc.analysis.clone()?, v.clone(), model))
            })
        } else {
            None
        };
        Ok(PreparedAnalysisJob {
            trace,
            catalog,
            revision,
            pinned: pin.is_some(),
            document_epoch: self.materials.document_epoch,
            interest: None,
            priority: if self.config.pipeline_cache_slot == Some(PipelineCacheSlotKind::Worker) {
                GpuPriority::ExportActive
            } else {
                GpuPriority::Foreground
            },
            path,
            version,
            models,
            cache_dir: self.config.cache_dir.clone(),
            cache_store: self.cache_hub.store().cloned(),
            cache_hub: self.cache_hub.clone(),
            backend: self.config.backend,
            ort_library: self.config.ort_library.clone(),
            decoded,
            force,
            scope,
            body_demand,
            base_analysis,
            cancel: self.cancel.clone(),
            stamp_token: self.cancel.operation_stamp(),
        })
    }

    /// A background or render producer may already have published while this job waited.
    pub fn installed_analysis_for(&self, job: &PreparedAnalysisJob) -> Result<Option<AnalysisSummary>> {
        let _catalog = (!self.doc.analysis_version.as_ref().is_some_and(|v| v.legacy))
            .then(|| job.catalog.enter());
        job.check()?;
        anyhow::ensure!(
            self.materials.document_epoch == job.document_epoch
                && self.doc.decoded.as_ref().is_some_and(|d| Arc::ptr_eq(d, &job.decoded))
                && self.doc.path.as_ref() == Some(&job.path)
                && self.doc.source_version() == Some(job.version),
            "photo changed before analysis; discarding stale request"
        );
        let (Some(analysis), Some(contract)) = (&self.doc.analysis, &self.doc.analysis_contract) else {
            return Ok(None);
        };
        let installed_scope = self.doc.analysis_scope.unwrap_or(AnalysisScope::Full);
        let allow_transient_base = allows_transient_installed_analysis(job.pinned, job.scope);
        if job.force
            || !self.analysis_satisfies(job.scope)
            || self.doc.analysis_version.as_ref().is_none_or(|v| {
                (v.transient && !allow_transient_base)
                    || !v.matches(&job.path, job.backend, &job.cache_hub)
                    || !Arc::ptr_eq(&v.revision, &job.revision.0)
                    || v.generation != job.revision.1
            })
            || source_stamp(&job.path)? != job.version.stamp
            || job
                .cache_hub
                .modelset_digest_verified_for_scope(&job.models, installed_scope)
                != Some(contract.request().model_id)
        {
            return Ok(None);
        }
        if job.body_demand.requires_explicit_models() {
            validate_explicit_body_shaping_demand(&job.models, job.body_demand, Some(analysis))?;
        }
        let _trace = trace::enter(job.trace);
        trace::event("installed_hit", || serde_json::json!({"installed_payload":self.doc.analysis_payload_key, "scope": format!("{:?}", installed_scope)}));
        Ok(Some(analysis_summary(analysis, true)))
    }

    /// Execute AI photo analysis purely from an immutable decoded snapshot without holding
    /// the Session mutex, preventing preview/drag starvation while ONNX models run.
    pub fn run_prepared_analysis(job: PreparedAnalysisJob) -> Result<PreparedAnalysisOutcome> {
        let _trace = trace::enter(job.trace);
        let started = Instant::now();
        job.check()?;
        if source_stamp(&job.path)? != job.version.stamp
            || job.cache_hub.source_sha256(&job.path)? != job.version.sha256
        {
            bail!("source changed before analysis; reopen and retry");
        }
        if job.scope == AnalysisScope::Base {
            let _catalog = job.catalog.enter();
            crate::cache_hub::validate_base_models(&job.models)?;
            if let Some(full) = job.probe_cached_outcome(AnalysisScope::Full, true, None)? {
                return Ok(full);
            }
            return job.run_base();
        }

        let effective_scope = job.scope;
        let publication = job.publication(effective_scope)?;
        if !publication.version.legacy {
            let _catalog = job.catalog.enter();
            if job.body_demand.requires_explicit_models() {
                validate_explicit_body_shaping_demand(&job.models, job.body_demand, None)?;
            }
            return job.run_full(publication, started);
        }

        // Legacy CPU inventory compatibility path (empty/unregistered standalone models dir).
        if job.body_demand.requires_explicit_models() {
            validate_explicit_body_shaping_demand(&job.models, job.body_demand, None)?;
        }
        let key_ms = started.elapsed().as_secs_f64() * 1000.0;
        let cache_started = Instant::now();
        let cached = publication.read(&job);
        let from_cache = cached.is_some();
        let cache_ms = cache_started.elapsed().as_secs_f64() * 1000.0;
        trace::event("analysis_cache", || serde_json::json!({"from_cache":from_cache, "force":job.force,
            "scope": format!("{:?}", effective_scope),
            "key_ms":key_ms, "cache_ms":cache_ms, "modelset_sha256":trace::hex(publication.model_id)}));
        let mut transient = false;
        let (analysis, analysis_ms, unload_ms) = if let Some(analysis) = cached {
            (analysis, 0.0, 0.0)
        } else {
            job.check()?;
            job.configure_inference()?;
            let provider = runtime::analysis_models::SharedAnalysisModels::new(
                job.models.clone(), job.backend == Backend::Cpu, job.cache_hub.clone(),
                job.priority,
                Some((job.cancel.clone(), job.stamp_token.clone())),
            );
            let result = provider.clone().analyze_with_scope(&job.decoded, effective_scope)?;
            transient = provider.fell_back();
            result
        };
        job.check()?;
        if job.body_demand.requires_explicit_models() {
            validate_explicit_body_shaping_demand(&job.models, job.body_demand, Some(&analysis))?;
        }
        let outcome = job.outcome(publication, Arc::new(analysis), from_cache, transient)?;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        trace::event("analysis_ready", || serde_json::json!({"payload":outcome.analysis_payload_key, "from_cache":from_cache,
            "scope": format!("{:?}", effective_scope),
            "key_ms":key_ms,"cache_ms":cache_ms,"analysis_ms":analysis_ms,"unload_ms":unload_ms,"total_ms":total_ms}));
        let phases = outcome.key.as_ref().unwrap().timings;
        eprintln!(
            "[pm-sdk] analysis phases scope={effective_scope:?} key_ms={key_ms:.2} cache_ms={cache_ms:.2} analysis_ms={analysis_ms:.2} unload_ms={unload_ms:.2} total_ms={total_ms:.2} from_cache={from_cache} base_ms=0.00 full_ms={analysis_ms:.2} digest_ms={:.2} prewarm_ms={:.2} payload_key_ms={:.2}",
            phases.digest_ms, phases.prewarm_ms, phases.payload_key_ms
        );
        if pm_ai::perf_trace::enabled() {
            pm_ai::perf_trace::emit(
                "ai_analysis",
                &format!(
                    "scope={effective_scope:?} total_ms={total_ms:.2} analysis_ms={analysis_ms:.2} cache_ms={cache_ms:.2} from_cache={from_cache} faces={} poses={}",
                    outcome.analysis.context.faces.len(),
                    outcome.analysis.context.poses.len(),
                ),
            );
        }
        Ok(outcome)
    }

    pub fn commit_prepared_analysis(
        &mut self,
        outcome: PreparedAnalysisOutcome,
    ) -> Result<AnalysisSummary> {
        self.cancel.check()?;
        self.cancel.check_stamp(&outcome.stamp_token)?;
        if self.doc.path.as_ref() != Some(&outcome.path)
            || self.doc.source_version() != Some(outcome.version)
            || outcome.key.as_ref().is_some_and(|p| p.document_epoch != self.materials.document_epoch)
        {
            bail!("photo changed during analysis; discarding stale result");
        }
        let publication = outcome.key.as_ref().context("missing analysis version")?;
        publication.validate(&outcome)?;
        let catalog = ModelCatalogSnapshot::capture()?;
        catalog.validate_analysis(outcome.scope)?;
        anyhow::ensure!(
            self.config.models_dir.as_ref() == Some(&publication.version.models)
                && self.config.ort_library == publication.version.ort_library
                && publication.version.matches(&outcome.path, self.config.backend, &self.cache_hub)
                && catalog.fingerprint(outcome.scope) == publication.version.catalog,
            "analysis configuration changed before installation"
        );
        // Only protect a compatible Full from the same generation.
        if !outcome.force
            && outcome.scope == AnalysisScope::Base
            && self.doc.analysis_scope == Some(AnalysisScope::Full)
            && self.analysis_satisfies(AnalysisScope::Base)
            && self.doc.analysis_version.as_ref().is_some_and(|v| {
                Arc::ptr_eq(&v.revision, &publication.version.revision)
                    && v.generation == publication.version.generation
                    && v.runtime == publication.version.runtime
                    && self.doc.analysis_contract.as_ref().is_some_and(|contract| {
                        self.cache_hub.modelset_digest_verified_for_scope(&v.models, AnalysisScope::Full)
                            == Some(contract.request().model_id)
                    })
            })
        {
            if let Some(existing) = self.doc.analysis.as_ref() {
                return Ok(analysis_summary(existing, true));
            }
        }
        let started = Instant::now();
        self.notify("analyze", "upload", 0.9);
        let v = &publication.version;
        let contract = self.analysis_contract_for_scope(
            &outcome.analysis,
            outcome.modelset_digest.context("missing analysis model identity")?,
            outcome.scope,
        )?;
        let mut gate = v.revision.persisted.lock().unwrap_or_else(|e| e.into_inner());
        anyhow::ensure!(v.current(), "analysis superseded by re-identification");
        anyhow::ensure!(v.pinned == self.doc.export_generation.is_some()
            && self.doc.export_generation.is_none_or(|g| g == v.generation), "export revision mismatch");
        anyhow::ensure!(!outcome.force || !v.transient, "refresh used a fallback provider; retry recognition");
        let first_install = self.doc.analysis.is_none();
        let summary = analysis_summary(&outcome.analysis, outcome.from_cache);
        let cancel = self.cancel.clone();
        crate::pipeline::install_analysis_with_payload_key(
            self,
            outcome.analysis.clone(),
            outcome.analysis_payload_key.clone(),
            || {
                publication.validate(&outcome)?;
                cancel.commit_with_interest(&outcome.stamp_token, publication.interest.as_ref(), || {
                    anyhow::ensure!(v.current(), "analysis superseded by re-identification");
                    if outcome.force {
                        if let Some(store) = &outcome.cache_store {
                            store.publish_analysis_revision(&outcome.version.sha256, v.generation)?;
                        }
                        v.revision.current.fetch_max(v.generation, Ordering::AcqRel);
                        gate.clear();
                    }
                    Ok(())
                })
            },
        )?;
        self.doc.reopening_analysis = None;
        self.doc.analysis_scope = Some(outcome.scope);
        self.doc.analysis_version = Some(v.clone());
        self.doc.analysis_install_id += 1;
        self.doc.analysis_from_cache = outcome.from_cache;
        self.doc.analysis_contract = Some(contract);
        drop(gate);
        if first_install && outcome.from_cache {
            self.retouch.restore_stashed_photo(&outcome.path, outcome.version);
        }
        let install_ms = started.elapsed().as_secs_f64() * 1000.0;
        let _trace = trace::enter(trace::start(Some(outcome.version.sha256)));
        trace::event("analysis_install", || serde_json::json!({"payload":outcome.analysis_payload_key,
            "generation":v.generation,"pinned":v.pinned,"force":outcome.force,
            "installed_payload":self.doc.analysis_payload_key, "scope": format!("{:?}", outcome.scope),
            "install_ms":install_ms,"from_cache":outcome.from_cache}));
        eprintln!("[pm-sdk] analysis publication scope={:?} install_ms={install_ms:.2} from_cache={}", outcome.scope, outcome.from_cache);
        if pm_ai::perf_trace::enabled() {
            pm_ai::perf_trace::emit(
                "ai_analysis_install",
                &format!(
                    "scope={:?} install_ms={install_ms:.2} from_cache={}",
                    outcome.scope, outcome.from_cache
                ),
            );
        }
        self.notify("analyze", "ready", 1.0);
        Ok(summary)
    }

    pub fn analyze(&mut self, force: bool) -> Result<AnalysisSummary> {
        self.analyze_for_scope_and_demand(force, AnalysisScope::Full, BodyShapingDemand::default())
    }

    pub(crate) fn analyze_for_scope_and_demand(
        &mut self,
        force: bool,
        scope: AnalysisScope,
        body_demand: BodyShapingDemand,
    ) -> Result<AnalysisSummary> {
        let _foreground = self.warmup.enter();
        let _lease = self.cancel.enter(None)?;
        let job = self.prepare_analysis_job_with_scope(force, scope, body_demand)?;
        if !job.force && job.cache_dir.is_some() {
            self.notify("analyze", "inference", 0.15);
        }
        // A later cache hit is a different installation, even for the same photo.
        if !job.force && !job.pinned && job.scope == AnalysisScope::Full
            && job.body_demand == BodyShapingDemand::default()
            && self.doc.open_analysis_install_id == Some(self.doc.analysis_install_id)
            && self.doc.analysis_from_cache && self.doc.analysis_scope == Some(job.scope)
            && self.doc.analysis_version.as_ref().is_some_and(|v| !v.pinned && !v.refresh)
        {
            if let Some(summary) = self.installed_analysis_for(&job)? {
                // The installed probe checks the stamp, but a replacement can preserve it.
                if job.cache_hub.source_sha256(&job.path)? != job.version.sha256 {
                    bail!("source changed before analysis; reopen and retry");
                }
                let v = self.doc.analysis_version.as_ref().context("missing analysis version")?;
                let gate = v.revision.persisted.lock().unwrap_or_else(|e| e.into_inner());
                v.observe_committed(job.cache_store.as_deref(), job.version.sha256)?;
                job.check()?;
                drop(gate);
                self.notify("analyze", "ready", 1.0);
                return Ok(summary);
            }
        }
        let outcome = Self::run_prepared_analysis(job)?;
        let summary = self.commit_prepared_analysis(outcome.clone())?;
        outcome.persist();
        Ok(summary)
    }

    pub(crate) fn analyze_for_recipe(
        &mut self,
        recipe: &Recipe,
        force: bool,
    ) -> Result<AnalysisSummary> {
        let body_demand = BodyShapingDemand::from_params(&recipe.params);
        let scope = body_demand.required_scope();
        if !force && self.analysis_satisfies(scope) {
            let installed = self.doc.analysis.as_ref().context("no installed analysis")?;
            if body_demand.requires_explicit_models() {
                if let Some(models_dir) = self.config.models_dir.as_deref() {
                    validate_explicit_body_shaping_demand(models_dir, body_demand, Some(installed))?;
                }
            }
            return Ok(analysis_summary(installed, true));
        }
        self.analyze_for_scope_and_demand(force, scope, body_demand)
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
        let base_optical = self.resolve_optical_lut_for_params(base_params);
        let live_optical = self.resolve_optical_lut_for_params(live_params);
        let (data, _) = masks::compute_relative_warp_grid_with_support_and_optical(
            analysis,
            base_params,
            live_params,
            base_optical,
            live_optical,
            gw,
            gh,
        )?;
        Ok(Some((gw, gh, data)))
    }
}

fn allows_transient_installed_analysis(pinned: bool, scope: AnalysisScope) -> bool {
    !pinned && scope == AnalysisScope::Base
}

#[cfg(test)]
mod preview_cache_tests {
    use super::*;

    #[test]
    fn installed_analysis_allows_transient_only_for_unpinned_base_scope() {
        assert!(allows_transient_installed_analysis(false, AnalysisScope::Base));
        assert!(!allows_transient_installed_analysis(true, AnalysisScope::Base));
        assert!(!allows_transient_installed_analysis(false, AnalysisScope::Full));
        assert!(!allows_transient_installed_analysis(true, AnalysisScope::Full));
    }

    #[test]
    fn ready_preview_analysis_skips_disk_when_false_and_probes_when_true() -> Result<()> {
        let (mut sdk, _, _) = crate::backend_tests::session(0, false);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("source.png");
        image::RgbaImage::from_pixel(1, 1, image::Rgba([120, 110, 100, 255])).save(&path)?;
        sdk.config.cache_dir = Some(dir.path().join("cache"));
        sdk.config.models_dir = None;
        sdk.open(path)?;

        // Neutral open (`allow_disk = false`) exits immediately without touching disk or models_dir.
        assert!(sdk
            .ready_preview_analysis_with_disk(CancellationToken::default(), false)?
            .is_none());

        // AI-required open (`allow_disk = true`) proceeds past the RAM-only fast exit to probe disk
        // (here models_dir is None, so reaching `config.models()` proves it entered the disk-probe path).
        assert!(sdk
            .ready_preview_analysis_with_disk(CancellationToken::default(), true)
            .is_err());
        Ok(())
    }
}
