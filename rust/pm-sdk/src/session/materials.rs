//! Application-owned material services shared by every render request.
use crate::{execution::*, *};

pub(crate) struct MaterialServices {
    pub cache: Arc<CacheManager>,
    pub model_work_cancellation: ModelWorkCancellation,
    pub registry: Arc<StageRegistry>,
    pub trace: Vec<StageTrace>,
    pub(crate) active_exchange: Option<RenderExchange>,
    pub(crate) fragment_observation: Arc<CacheObservation>,
    pub(super) document_epoch: u64,
    request_id: u64,
    budgets: pm_cache::RamLruBudgets,
}

impl MaterialServices {
    pub fn new(budgets: pm_cache::RamLruBudgets) -> Self {
        let cache = Arc::new(CacheManager::for_ram_budgets(budgets));
        let model_work_cancellation = ModelWorkCancellation::new(&cache);
        Self {
            cache,
            model_work_cancellation,
            registry: Arc::new(StageRegistry::foundation()),
            trace: Vec::new(),
            active_exchange: None,
            fragment_observation: Arc::default(),
            document_epoch: 0,
            request_id: 0,
            budgets,
        }
    }

    pub fn next_request(&mut self, revision: u64) -> Result<RequestVersion> {
        self.request_id = self
            .request_id
            .checked_add(1)
            .context("render request identity exhausted")?;
        Ok(RequestVersion {
            request_id: self.request_id,
            document_epoch: self.document_epoch,
            revision,
        })
    }

    pub fn document_opened(&mut self) -> Result<()> {
        self.document_epoch = self
            .document_epoch
            .checked_add(1)
            .context("document identity exhausted")?;
        self.trace.clear();
        Ok(())
    }

    pub fn close(&mut self) {
        self.model_work_cancellation.cancel();
        self.cache.close();
        self.cache = Arc::new(CacheManager::for_ram_budgets(self.budgets));
        self.model_work_cancellation.bind(&self.cache);
        self.trace.clear();
    }
}

pub(crate) fn decoder_identity(path: &Path) -> ContentDigest {
    ArtifactKey::new(
        "source/decoder",
        1,
        &[
            pm_engine::decode::SOURCE_DECODER_REVISION.as_bytes(),
            pm_engine::decode::source_decoder_route(path).as_bytes(),
        ],
    )
    .0
}

pub(crate) fn analysis_request_for_scope(
    model_id: ContentDigest,
    scope: pm_ai::analyzer::AnalysisScope,
    required: bool,
) -> AnalysisRequest {
    let domain = match scope {
        pm_ai::analyzer::AnalysisScope::Full => "analysis/combined-preprocess",
        pm_ai::analyzer::AnalysisScope::Base => "analysis/base-preprocess",
    };
    AnalysisRequest {
        model_id,
        preprocess_id: ArtifactKey::new(
            domain,
            1,
            &[
                pm_ai::analyzer::MODEL_REVISION.as_bytes(),
                pm_ai::analysis_cache::MODELSET_SALT,
            ],
        )
        .0,
        quality: MaterialQuality::Exact,
        required,
    }
}

impl Session {
    pub(crate) fn material_cache(&self) -> Arc<CacheManager> {
        if let Some(store) = self.cache_hub.store() { self.materials.cache.register_disk_owner(store); }
        self.materials.cache.clone()
    }

    pub(super) fn analysis_contract_for_scope(
        &self,
        analysis: &Arc<PhotoAnalysis>,
        model_id: ContentDigest,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Result<InstalledAnalysisContract> {
        Ok(InstalledAnalysisContract::new(
            self.doc
                .source_sha256
                .context("analysis source identity unavailable")?,
            analysis_request_for_scope(model_id, scope, true),
            self.cache_hub.analysis_component_digest_cached(analysis),
            analysis_resident_bytes(analysis),
            analysis,
        )?)
    }

    pub fn pipeline_diagnostics(&self) -> Vec<StageDiagnostic<'_>> {
        self.materials
            .trace
            .iter()
            .map(StageTrace::diagnostic)
            .collect()
    }

    pub(super) fn execute_material_stages(
        &mut self,
        recipe: Arc<Recipe>,
        context: RenderContext,
    ) -> Result<RenderExchange> {
        use pm_ai::analyzer::AnalysisScope;
        self.materials.trace.clear();
        let path = self.doc.path.as_ref().context("no photo loaded")?;
        let source_id = self
            .doc
            .source_sha256
            .context("loaded source identity unavailable")?;
        let snapshot = SourceSnapshot::from_session(self, source_id, decoder_identity(path))?;
        // A direct SDK call can be the first edit. Resolve the same semantic
        // inputs as the display and cache paths, before constructing the request.
        let needs_portrait = !context.neutral
            && (self.config.models_dir.is_some() || self.doc.analysis.is_some())
            && (!recipe.makeup_face_overrides.is_empty()
                || super::portrait_uses_analysis(&recipe.params));
        let needs_features = !context.neutral
            && retouch::features_enabled_with_dir(
                &recipe.params,
                self.config.retouch_models_dir.as_deref(),
            );
        let needs_eye_mesh = !context.neutral && recipe.params.eyelight_params()?.active();
        // Brightening can be the first edit, before any tool has installed eye masks.
        let needs_bright_eye = !context.neutral && recipe.params.eye_bright > 0.
            && (recipe.params.eye_bright_white > 0. || recipe.params.eye_bright_pupil > 0.
                || recipe.params.eye_bright_highlight > 0.);
        let needs_relight = !context.neutral && recipe.params.is_relight_active();
        // Standalone color match may be the very first edit. Keep its shader's
        // analytic protection available in installations without portrait models.
        let needs_skin = !context.neutral && recipe.color_match_uses_skin_masks()
            && (self.doc.analysis.is_some() || self.config.has_base_analysis_models());
        let required = needs_features || needs_eye_mesh || needs_bright_eye
            || needs_skin || needs_portrait
            || (needs_relight && self.config.models_dir.is_some())
            || (!context.neutral && crate::masks::skin_texture::requested(&recipe.params));
        if needs_features {
            retouch::validate_feature_geometry(&recipe.params)?;
        }
        let body_demand = if context.neutral {
            super::analysis::BodyShapingDemand::default()
        } else {
            super::analysis::BodyShapingDemand::from_params(&recipe.params)
        };
        let required_scope = if required {
            body_demand.required_scope()
        } else {
            self.doc.analysis_scope.unwrap_or(AnalysisScope::Full)
        };
        let exporting = context.kind == RenderKind::Export;
        let wants_analysis = !context.neutral
            && (required || context.retouch_active
                || (self.doc.analysis.is_some() && (!exporting || self.export_uses_analysis(&recipe))));
        if wants_analysis && !context.interactive {
            if let Some(version) = &self.doc.analysis_version {
                version.observe_committed(self.cache_hub.store().map(Arc::as_ref), source_id)?;
            }
        }
        let mut installed_satisfies = wants_analysis && self.analysis_satisfies(required_scope)
            && !(exporting && self.doc.analysis_version.as_ref().is_some_and(|v| v.transient));
        if wants_analysis && !installed_satisfies {
            self.materials.cache.invalidate_analysis(source_id);
            // Resolve once before fixing the material request: Base may install a compatible Full.
            if required || self.doc.analysis.is_some() {
                if exporting {
                    // Evict idle retouch sessions before acquiring export analysis sessions so
                    // constrained/single-EP GPUs do not self-starve across Preview -> Export.
                    let gpu = self.cache_hub.gpu_coordinator();
                    let _ = self.retouch_pool.unload_idle_models(gpu.as_ref());
                }
                self.analyze_for_scope_and_demand(false, required_scope, body_demand)?;
                anyhow::ensure!(!exporting || !self.doc.analysis_version.as_ref().is_some_and(|v| v.transient),
                    "精确导出所需的推理后端不可用，已回退；请释放资源后重试");
                installed_satisfies = true;
            }
        }
        let installed_scope = self.doc.analysis_scope.unwrap_or(AnalysisScope::Full);
        if required && body_demand.requires_explicit_models() && installed_satisfies {
            if let Some(models_dir) = self.config.models_dir.as_deref() {
                super::analysis::validate_explicit_body_shaping_demand(
                    models_dir,
                    body_demand,
                    self.doc.analysis.as_deref(),
                )?;
            }
        }
        let analysis = if !wants_analysis {
            None
        } else if installed_satisfies {
            if let Some(contract) = self.doc.analysis_contract.as_ref() {
                let mut request = contract.request().clone();
                request.required = required;
                Some(request)
            } else {
                self.config
                    .models_dir
                    .as_deref()
                    .and_then(|models| {
                        self.cache_hub
                            .modelset_digest_cached_for_scope(models, installed_scope)
                    })
                    .map(|model| analysis_request_for_scope(model, installed_scope, required))
            }
        } else {
            self.config
                .models_dir
                .as_deref()
                .and_then(|models| {
                    self.cache_hub
                        .modelset_digest_cached_for_scope(models, required_scope)
                })
                .map(|model| analysis_request_for_scope(model, required_scope, required))
        };
        let pinned_catalog = if wants_analysis
            || context.retouch_active
            || recipe.params.ai_denoise_amount > 0.0
        {
            ModelCatalogSnapshot::capture_runtime().ok()
        } else {
            None
        };
        let target_analysis_scope = analysis.as_ref().map(|_| {
            if installed_satisfies {
                installed_scope
            } else {
                required_scope
            }
        });
        let capability_plan = RequestCapabilityPlan::resolve(
            &recipe,
            &context,
            self.config.retouch_models_dir.as_deref(),
            target_analysis_scope,
            pinned_catalog.as_ref(),
        );
        pm_ai::portrait_trace::event("request_plan", || {
            serde_json::json!({
                "intent": RequestIntent::from_context(&context),
                "analysis_requested": analysis.is_some(),
                "targets": capability_plan.bindings.len(),
                "catalog_pinned": pinned_catalog.is_some(),
            })
        });
        let version = self
            .materials
            .next_request(self.retouch_revision.load(Ordering::Acquire))?;
        let cancellation =
            RequestCancellation::new(self.cancel.clone(), self.cancel.operation_stamp());
        let request = ImmutableRenderRequest::new(
            recipe,
            context,
            snapshot.clone(),
            version,
            cancellation,
            analysis,
        )?
        .with_catalog(pinned_catalog);
        let mut exchange = RenderExchange::new(request);
        let cache = self.materials.cache.clone();
        let registry = self.materials.registry.clone();
        let hub = self.cache_hub.clone();
        let cancel = self.cancel.clone();
        let mut source = SessionSourceAdapter::new(
            self,
            &snapshot,
            move |snapshot: &SourceSnapshot, production: &ProductionContext| {
                production.check_cancelled()?;
                super::source::read_material(snapshot, &hub, &cancel)
                    .map_err(|error| material_error(error, &cancel))
            },
        )?;
        let installed_material = installed_satisfies
            .then(|| {
                self.doc
                    .analysis
                    .clone()
                    .zip(self.doc.analysis_contract.as_ref())
                    .map(|(analysis, contract)| contract.bind(source_id, analysis))
            })
            .flatten()
            .transpose()?;
        let mut analyzer = |request: &AnalysisRequest,
                            source: &MaterialLease<SourceMaterial>,
                            production: &ProductionContext| {
            production.check_cancelled()?;
            if let Some(material) = &installed_material {
                if material.source_id == source.material().source_id
                    && material.model_id == request.model_id
                    && material.preprocess_id == request.preprocess_id
                {
                    if self.doc.analysis_version.as_ref().is_some_and(|v| v.transient) {
                        production.prevent_reuse();
                    }
                    return Ok(material.clone());
                }
            }
            self.analyze_for_scope_and_demand(false, required_scope, body_demand)
                .map_err(|error| material_error(error, &self.cancel))?;
            production.check_cancelled()?;
            if self.doc.analysis_version.as_ref().is_some_and(|v| v.transient) {
                production.prevent_reuse();
            }
            let contract = self.doc.analysis_contract.as_ref().ok_or_else(|| {
                MaterialError::Unavailable("analysis producer identity unavailable".into())
            })?;
            let actual = contract.request();
            if actual.model_id != request.model_id || actual.preprocess_id != request.preprocess_id
            {
                return Err(MaterialError::ContractMismatch(
                    "analysis models changed during request",
                ));
            }
            let analysis = self.doc.analysis.clone().ok_or_else(|| {
                MaterialError::Unavailable("analysis service returned no material".into())
            })?;
            contract.bind(source.material().source_id, analysis)
        };
        let result = registry.execute(
            &mut exchange,
            &mut ExecutionServices {
                cache: &cache,
                source: &mut source,
                analysis: &mut analyzer,
            },
        );
        self.materials.trace = exchange.trace().to_vec();
        if let Err(error) = result {
            if error == MaterialError::Cancelled {
                self.cancel.check()?;
            }
            return Err(error.into());
        }
        if let Some(source) = exchange.materials.source.as_ref() {
            self.doc.decoded = Some(source.material().decoded.clone());
        }
        if let Some(analysis) = exchange.materials.analysis.as_ref() {
            let handle = analysis.material().analysis.clone();
            pm_ai::warp::register_analysis_warp_identity(&handle);
            crate::overlays::register_analysis_handle(&handle);
            self.doc.analysis = Some(handle);
        }
        Ok(exchange)
    }
}

fn material_error(error: anyhow::Error, cancel: &CancellationToken) -> MaterialError {
    if error.is::<SdkCancellation>() || cancel.check().is_err() {
        MaterialError::Cancelled
    } else {
        MaterialError::Unavailable(format!("{error:#}"))
    }
}
