//! Immutable analysis jobs, inference, installation and analysis-backed warp evaluation.

use crate::session_state::SourceVersion;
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
    /// `slim_arm`, `thigh`, or `calf` active -> requires `body_shaping_local_v1`.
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
            || liquify.calf.abs() > 0.01;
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
    catalog: Option<ModelCatalogSnapshot>,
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
    pub(crate) render_device: Option<pm_render_contract::GpuIdentity>,
    pub(crate) ort_library: Option<PathBuf>,
    pub(crate) decoded: Arc<pm_engine::DecodedImage>,
    pub(crate) force: bool,
    pub(crate) scope: AnalysisScope,
    pub(crate) body_demand: BodyShapingDemand,
    pub(crate) base_analysis: Option<Arc<PhotoAnalysis>>,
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
    pub fn analysis_snapshot(&self) -> Option<PhotoAnalysisHandle> {
        self.doc.analysis.clone()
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
        if let Some(installed) = self.doc.analysis.as_ref() {
            let installed_scope = self.doc.analysis_scope.unwrap_or(AnalysisScope::Full);
            if installed_scope.satisfies(required_scope) {
                if body_demand.requires_explicit_models() {
                    if let Some(models_dir) = self.config.models_dir.as_deref() {
                        validate_explicit_body_shaping_demand(
                            models_dir,
                            body_demand,
                            Some(installed),
                        )?;
                    }
                }
                return Ok(None);
            }
        }
        let base_analysis = (required_scope == AnalysisScope::Full)
            .then(|| self.doc.analysis.clone())
            .flatten();
        let job = self.prepare_analysis_job_with_scope(
            false,
            required_scope,
            body_demand,
            base_analysis,
        )?;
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

    /// A local selection needs the segmentation bank, not body-shaping materials.
    pub fn prepare_local_masks(&mut self, force: bool) -> Result<PreparedAnalysisJob> {
        self.prepare_analysis_job_with_scope(force, AnalysisScope::Base, BodyShapingDemand::default(), None)
    }

    pub fn prepare_analysis_job(&mut self, force: bool) -> Result<PreparedAnalysisJob> {
        let job = self.prepare_analysis_job_with_scope(
            force,
            AnalysisScope::Full,
            BodyShapingDemand::default(),
            None,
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
        base_analysis: Option<Arc<PhotoAnalysis>>,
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
        self.notify("analyze", "cache", 0.0);
        let trace = trace::start(Some(version.sha256));
        let _trace = trace::enter(trace);
        trace::event("prepare_analysis", || {
            serde_json::json!({"force": force, "scope": format!("{:?}", scope)})
        });
        Ok(PreparedAnalysisJob {
            trace,
            catalog: (scope == AnalysisScope::Base).then(ModelCatalogSnapshot::capture).transpose()?,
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
            render_device: (self.config.backend != Backend::Cpu
                && !pm_ai::session::pm_ai_cpu_enabled())
                .then(|| self.engine.as_ref().map(|engine| engine.backend_identity().clone()))
                .flatten(),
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
        let _catalog = job.catalog.as_ref().map(ModelCatalogSnapshot::enter);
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
        if job.force
            || (job.scope == AnalysisScope::Base && !cache_hub::has_usable_masks(analysis))
            || !installed_scope.satisfies(job.scope)
            || source_stamp(&job.path)? != job.version.stamp
            || contract.bind(job.version.sha256, analysis.clone()).is_err()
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
        let _catalog = job.catalog.as_ref().map(ModelCatalogSnapshot::enter);
        let started = Instant::now();
        job.check()?;
        if source_stamp(&job.path)? != job.version.stamp
            || job.cache_hub.source_sha256(&job.path)? != job.version.sha256
        {
            bail!("source changed before analysis; reopen and retry");
        }
        if job.body_demand.requires_explicit_models() {
            validate_explicit_body_shaping_demand(&job.models, job.body_demand, None)?;
        }
        if job.scope == AnalysisScope::Base {
            crate::cache_hub::validate_base_models(&job.models)?;
            return job.run_base();
        }

        let read_cached = |k: &AnalysisCacheKey| -> Option<PhotoAnalysis> {
            job.cache_store
                .as_deref()
                .and_then(|s| analysis_cache::read_from_store(s, k))
                .or_else(|| {
                    job.cache_dir
                        .as_ref()
                        .and_then(|root| analysis_cache::read_in(k, root))
                })
        };

        let effective_scope = job.scope;
        let key = job.cache_hub.analysis_cache_key_cached_for_scope(
            &job.path, job.version.sha256, &job.models, effective_scope,
        );
        let modelset_digest = key
            .as_ref()
            .map(AnalysisCacheKey::modelset_digest)
            .or_else(|| job.cache_hub.modelset_digest_cached_for_scope(&job.models, effective_scope));
        let key_ms = started.elapsed().as_secs_f64() * 1000.0;
        let cache_started = Instant::now();
        let cached = if job.force { None } else { key.as_ref().and_then(read_cached) };
        let from_cache = cached.is_some();
        let cache_ms = cache_started.elapsed().as_secs_f64() * 1000.0;
        trace::event("analysis_cache", || serde_json::json!({"from_cache":from_cache, "force":job.force,
            "scope": format!("{:?}", effective_scope),
            "key_ms":key_ms, "cache_ms":cache_ms, "modelset_sha256":modelset_digest.map(trace::hex)}));
        let (analysis, analysis_ms, unload_ms) = if let Some(analysis) = cached {
            (analysis, 0.0, 0.0)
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
            if !job.force && effective_scope == AnalysisScope::Full {
                if let Some(base) = job.base_analysis.as_deref() {
                    provider.complete_body_shaping(&job.decoded, base)?
                } else {
                    provider.analyze_with_scope(&job.decoded, effective_scope)?
                }
            } else {
                provider.analyze_with_scope(&job.decoded, effective_scope)?
            }
        };
        job.cancel.check_stamp(&job.stamp_token)?;
        if job.body_demand.requires_explicit_models() {
            validate_explicit_body_shaping_demand(&job.models, job.body_demand, Some(&analysis))?;
        }
        if source_stamp(&job.path)? != job.version.stamp
            || job.cache_hub.source_sha256(&job.path)? != job.version.sha256
            || key
                != job.cache_hub.analysis_cache_key_cached_for_scope(
                    &job.path,
                    job.version.sha256,
                    &job.models,
                    effective_scope,
                )
            || modelset_digest
                != job
                    .cache_hub
                    .modelset_digest_cached_for_scope(&job.models, effective_scope)
        {
            bail!("source or models changed during analysis; reopen and retry");
        }
        let analysis = Arc::new(analysis);
        job.cancel.check_stamp(&job.stamp_token)?;
        job.cache_hub.analysis_component_digest_cached(&analysis);
        pm_ai::warp::prewarm_semantic_guard(&analysis, None, 768);
        let analysis_payload_key = crate::snapshot::analysis_payload_key_for_handle(&analysis);
        job.cancel.check_stamp(&job.stamp_token)?;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        trace::event("analysis_ready", || serde_json::json!({"payload":analysis_payload_key, "from_cache":from_cache,
            "scope": format!("{:?}", effective_scope),
            "key_ms":key_ms,"cache_ms":cache_ms,"analysis_ms":analysis_ms,"unload_ms":unload_ms,"total_ms":total_ms}));
        eprintln!("[pm-sdk] analysis phases scope={effective_scope:?} key_ms={key_ms:.2} cache_ms={cache_ms:.2} analysis_ms={analysis_ms:.2} unload_ms={unload_ms:.2} total_ms={total_ms:.2} from_cache={from_cache}");
        Ok(PreparedAnalysisOutcome {
            key: key.map(|key| shared::Publication::full(key, job.document_epoch)),
            path: job.path,
            version: job.version,
            stamp_token: job.stamp_token,
            cache_dir: job.cache_dir,
            cache_store: job.cache_store,
            from_cache,
            analysis,
            analysis_payload_key,
            modelset_digest,
            scope: effective_scope,
            force: job.force,
        })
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
        if let Some(publication) = &outcome.key {
            publication.validate(&outcome)?;
        }
        // Never downgrade an already-installed Full analysis to a Base-only outcome.
        if !outcome.force
            && outcome.scope == AnalysisScope::Base
            && self.doc.analysis_scope == Some(AnalysisScope::Full)
        {
            if let Some(existing) = self.doc.analysis.as_ref() {
                return Ok(analysis_summary(existing, true));
            }
        }
        let started = Instant::now();
        self.notify("analyze", "upload", 0.9);
        let first_install = self.doc.analysis.is_none();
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
            self.doc.analysis_scope = Some(outcome.scope);
            if let Some(model) = outcome.modelset_digest {
                self.remember_analysis_contract_for_scope(model, outcome.scope)?;
            }
        }
        installed?;
        if first_install && outcome.from_cache {
            self.retouch.restore_stashed_photo(&outcome.path, outcome.version);
        }
        let install_ms = started.elapsed().as_secs_f64() * 1000.0;
        let _trace = trace::enter(trace::start(Some(outcome.version.sha256)));
        trace::event("analysis_install", || serde_json::json!({"payload":outcome.analysis_payload_key,
            "installed_payload":self.doc.analysis_payload_key, "scope": format!("{:?}", outcome.scope),
            "install_ms":install_ms,"from_cache":outcome.from_cache}));
        eprintln!("[pm-sdk] analysis publication scope={:?} install_ms={install_ms:.2} from_cache={}", outcome.scope, outcome.from_cache);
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
        let base_analysis = (!force && scope == AnalysisScope::Full)
            .then(|| self.doc.analysis.clone())
            .flatten();
        let job = self.prepare_analysis_job_with_scope(force, scope, body_demand, base_analysis)?;
        if !job.force && job.cache_dir.is_some() {
            self.notify("analyze", "inference", 0.15);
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
        if !force {
            if let Some(installed) = self.doc.analysis.as_ref() {
                let installed_scope = self.doc.analysis_scope.unwrap_or(AnalysisScope::Full);
                if installed_scope.satisfies(scope) {
                    if body_demand.requires_explicit_models() {
                        if let Some(models_dir) = self.config.models_dir.as_deref() {
                            validate_explicit_body_shaping_demand(
                                models_dir,
                                body_demand,
                                Some(installed),
                            )?;
                        }
                    }
                    return Ok(analysis_summary(installed, true));
                }
            }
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
        let data = masks::compute_relative_warp_grid(analysis, base_params, live_params, gw, gh)?;
        Ok(Some((gw, gh, data)))
    }
}
