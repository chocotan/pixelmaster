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

    pub(super) fn remember_analysis_contract_for_scope(
        &mut self,
        model_id: ContentDigest,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Result<()> {
        let analysis = self
            .doc
            .analysis
            .as_ref()
            .context("no installed analysis")?;
        self.doc.analysis_scope = Some(scope);
        self.doc.analysis_contract = Some(InstalledAnalysisContract::new(
            self.doc
                .source_sha256
                .context("analysis source identity unavailable")?,
            analysis_request_for_scope(model_id, scope, true),
            self.cache_hub.analysis_component_digest_cached(analysis),
            analysis_resident_bytes(analysis),
            analysis,
        )?);
        Ok(())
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
        let needs_geometry =
            !context.neutral && pipeline::geometry_sidecar_required(&recipe.params);
        let needs_features = !context.neutral
            && retouch::features_enabled_with_dir(
                &recipe.params,
                self.config.retouch_models_dir.as_deref(),
            );
        let required = needs_features || (needs_geometry && self.config.models_dir.is_some());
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
        let installed_scope = self.doc.analysis_scope.unwrap_or(AnalysisScope::Full);
        let installed_satisfies =
            self.doc.analysis.is_some() && installed_scope.satisfies(required_scope);
        if required && body_demand.requires_explicit_models() && installed_satisfies {
            if let Some(models_dir) = self.config.models_dir.as_deref() {
                super::analysis::validate_explicit_body_shaping_demand(
                    models_dir,
                    body_demand,
                    self.doc.analysis.as_deref(),
                )?;
            }
        }
        let wants_analysis =
            !context.neutral && (self.doc.analysis.is_some() || required || context.retouch_active);
        let effective_scope = if !installed_satisfies && required_scope == AnalysisScope::Base {
            let has_full_cache = self
                .config
                .models_dir
                .as_deref()
                .and_then(|models| {
                    self.cache_hub.analysis_cache_key_cached_for_scope(
                        path,
                        source_id,
                        models,
                        AnalysisScope::Full,
                    )
                })
                .is_some_and(|full_key| {
                    self.cache_hub
                        .store()
                        .and_then(|s| analysis_cache::read_from_store(s, &full_key))
                        .or_else(|| {
                            self.config
                                .cache_dir
                                .as_ref()
                                .and_then(|dir| analysis_cache::read_in(&full_key, dir))
                        })
                        .is_some()
                });
            if has_full_cache {
                AnalysisScope::Full
            } else {
                AnalysisScope::Base
            }
        } else {
            required_scope
        };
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
                        .modelset_digest_cached_for_scope(models, effective_scope)
                })
                .map(|model| analysis_request_for_scope(model, effective_scope, required))
        };
        if required && analysis.is_none() && !installed_satisfies {
            // Preserve the native service's precise missing-model/configuration error.
            self.analyze_for_scope_and_demand(false, effective_scope, body_demand)?;
            bail!("analysis producer identity unavailable");
        }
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
        )?;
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
                    return Ok(material.clone());
                }
            }
            self.analyze_for_scope_and_demand(false, effective_scope, body_demand)
                .map_err(|error| material_error(error, &self.cancel))?;
            production.check_cancelled()?;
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
            self.doc.analysis = Some(analysis.material().analysis.clone());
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
