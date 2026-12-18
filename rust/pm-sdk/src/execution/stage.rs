use super::*;
use std::{collections::HashSet, time::Instant};

/// Numerical components run after the material prefix for every request kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CommandStage {
    Prepare,
    Render,
    Overlays,
    ManualTools,
    Resample,
    Histogram,
    Publish,
}
impl CommandStage {
    pub(crate) const PLAN: [Self; 7] = [Self::Prepare, Self::Render, Self::Overlays,
        Self::ManualTools, Self::Resample, Self::Histogram, Self::Publish];
    pub(crate) fn spec(self) -> StageSpec {
        let (id, order, requires): (_, _, &'static [&'static str]) = match self {
            Self::Prepare => ("RenderPrepare", 100, &["SemanticBank"]),
            Self::Render => ("RenderPixels", 110, &["RenderPrepare"]),
            Self::Overlays => ("FrameOverlays", 120, &["RenderPixels"]),
            Self::ManualTools => ("ManualTools", 130, &["FrameOverlays"]),
            Self::Resample => ("OutputResample", 140, &["ManualTools"]),
            Self::Histogram => ("Histogram", 150, &["OutputResample"]),
            Self::Publish => ("PublishRender", 160, &["Histogram"]),
        };
        StageSpec { id, order, requires, materials: command_material_contract(self) }
    }
}

pub(crate) struct RegisteredComponent {
    pub id: &'static str,
    pub order: i32,
    pub requires: Vec<&'static str>,
}

pub(crate) trait TypedRenderCommand {
    type Output;
    /// True once the command has irreversibly published its final result (for example,
    /// after an atomic export file rename); remaining no-op stages must not cancel it.
    fn is_completed(&self) -> bool {
        false
    }
    fn execute(&mut self, stage: CommandStage, session: &mut crate::Session,
        recipe: &crate::Recipe) -> anyhow::Result<StageState>;
    fn finish(self, session: &mut crate::Session) -> anyhow::Result<Self::Output>;
    fn outcome(value: &Self::Output) -> crate::runtime::RenderOutcome;
}

/// Also used by the existing retouch executor: all records belong to the active Exchange.
pub(crate) fn request_trace(session: &mut crate::Session) -> &mut Vec<StageTrace> {
    if let Some(exchange) = session.materials.active_exchange.as_mut() {
        &mut exchange.trace
    } else {
        &mut session.materials.trace
    }
}
pub(crate) fn record_request_stage(session: &mut crate::Session, trace: StageTrace) {
    request_trace(session).push(trace);
}

pub(crate) fn command_identity() -> StageState {
    StageState::Identity(IdentityReason::NotRequired)
}
pub(crate) fn command_completed(producer: &'static str) -> StageState {
    StageState::Completed { producer }
}
pub(crate) fn request_observation(session: &crate::Session) -> &std::sync::Arc<CacheObservation> {
    session.materials.active_exchange.as_ref().map(|exchange| &exchange.cache_observation)
        .unwrap_or(&session.materials.fragment_observation)
}
pub(crate) fn command_cache(session: &crate::Session, lookup: MaterialLookup) -> usize {
    request_observation(session).record_native(lookup)
}

fn command_material_contract(stage: CommandStage) -> StageMaterialContract {
    let (dependencies, consumes, produces) = match stage {
        CommandStage::Prepare => (&["source", "parameters", "geometry", "analysis", "mask", "model"][..], &["source", "combinedAnalysis"][..], &["renderParameters"][..]),
        CommandStage::Render => (&["source", "parameters", "geometry", "analysis", "mask", "model", "upstream", "quality"][..], &["renderParameters", "source", "combinedAnalysis"][..], &["frameRgba8"][..]),
        CommandStage::Overlays => (&["parameters", "geometry", "analysis", "upstream"][..], &["frameRgba8", "combinedAnalysis"][..], &["frameRgba8"][..]),
        CommandStage::ManualTools => (&["parameters", "geometry", "upstream"][..], &["frameRgba8"][..], &["frameRgba8"][..]),
        CommandStage::Resample => (&["geometry", "upstream", "quality"][..], &["frameRgba8"][..], &["frameRgba8"][..]),
        CommandStage::Histogram => (&["upstream"][..], &["frameRgba8"][..], &["histogram"][..]),
        CommandStage::Publish => (&["upstream"][..], &["frameRgba8", "histogram"][..], &["renderResult"][..]),
    };
    StageMaterialContract { dependencies, consumes, produces }
}

pub struct ExecutionServices<'a> {
    pub cache: &'a CacheManager,
    pub source: &'a mut dyn SourceProvider,
    pub analysis: &'a mut dyn AnalysisProvider,
}
#[derive(Clone, Copy, Debug)]
pub struct StageSpec {
    pub id: &'static str,
    pub order: i32,
    pub requires: &'static [&'static str],
    pub materials: StageMaterialContract,
}
pub trait RenderStage: Send + Sync {
    fn spec(&self) -> StageSpec;
    fn execute(
        &self,
        exchange: &mut RenderExchange,
        services: &mut ExecutionServices<'_>,
    ) -> Result<StageState, MaterialError>;
}
struct RegisteredStage {
    spec: StageSpec,
    implementation: Box<dyn RenderStage>,
}
/// Validated once; builds request-level target-pruned execution plans from its [`DependencyGraph`].
/// Request-level enter/after/error/cancel closure remains runtime::RenderInvocation's job.
pub struct StageRegistry {
    plan: Vec<RegisteredStage>,
    graph: DependencyGraph,
}
impl StageRegistry {
    pub fn new(stages: Vec<Box<dyn RenderStage>>) -> Result<Self, MaterialError> {
        let mut pending: Vec<_> = stages
            .into_iter()
            .map(|implementation| RegisteredStage {
                spec: implementation.spec(),
                implementation,
            })
            .collect();
        // Validate the complete dependency graph (unique IDs, unique writers, bound inputs, acyclicity)
        // before sorting or loading any runtime resources.
        let nodes = pending
            .iter()
            .map(|s| GraphNodeSpec {
                id: s.spec.id,
                order: s.spec.order,
                inputs: s.spec.requires.to_vec(),
                outputs: vec![s.spec.id],
            })
            .collect();
        let graph = DependencyGraph::build(nodes, &[])?;

        let mut ready = HashSet::new();
        let mut plan = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            let next = pending
                .iter()
                .enumerate()
                .filter(|(_, s)| s.spec.requires.iter().all(|id| ready.contains(id)))
                .min_by_key(|(index, s)| (s.spec.order, *index))
                .map(|(i, _)| i)
                .ok_or(MaterialError::ContractMismatch("cyclic stage dependencies"))?;
            let stage = pending.remove(next);
            ready.insert(stage.spec.id);
            plan.push(stage);
        }
        Ok(Self { plan, graph })
    }
    pub fn foundation() -> Self {
        use FoundationStage::*;
        let mut stages: Vec<Box<dyn RenderStage>> = vec![
            Box::new(RequestValidation),
            Box::new(VersionAndCancellation),
            Box::new(ReadFile),
            Box::new(SourceMetadata),
            Box::new(DecodeSource),
            Box::new(CombinedAnalysis),
        ];
        for view in [
            AnalysisViewKind::FaceDetection,
            AnalysisViewKind::Landmark,
            AnalysisViewKind::BodyPose,
            AnalysisViewKind::BodySemantics,
            AnalysisViewKind::FaceSemantics,
            AnalysisViewKind::SemanticBank,
        ] {
            stages.push(Box::new(AnalysisView(view)));
        }
        let registry = Self::new(stages).expect("built-in foundation dependencies");
        let components: Vec<_> = registry.registered_components().collect();
        let ids: HashSet<_> = components.iter().map(|stage| stage.id).collect();
        assert_eq!(ids.len(), components.len(), "duplicate built-in numerical component");
        for stage in &components {
            assert!(stage.requires.iter().all(|required| components.iter()
                .any(|dependency| dependency.id == *required && dependency.order < stage.order)),
                "invalid numerical dependency for {}", stage.id);
        }
        registry
    }
    pub(crate) fn retouch_stages(&self) -> impl Iterator<Item = RegisteredComponent> + '_ {
        crate::retouch::EXEC_ORDER.iter().enumerate().map(|(position, &index)| {
            let spec = crate::retouch::STAGE_SPECS[index];
            RegisteredComponent {
                id: spec.id.component_id(),
                order: 111 + position as i32,
                requires: std::iter::once("RenderPrepare").chain(spec.earlier_dependencies()
                    .map(|id| id.component_id())).collect(),
            }
        })
    }

    pub(crate) fn registered_components(&self) -> impl Iterator<Item = RegisteredComponent> + '_ {
        self.stages().chain(self.command_stages()).map(|spec| RegisteredComponent {
            id: spec.id, order: spec.order, requires: spec.requires.to_vec(),
        }).chain(self.retouch_stages())
    }

    pub(crate) fn command_stages(&self) -> impl Iterator<Item = StageSpec> {
        CommandStage::PLAN.into_iter().map(CommandStage::spec)
    }

    pub(crate) fn execute_command<C: TypedRenderCommand>(
        &self,
        exchange: RenderExchange,
        session: &mut crate::Session,
        recipe: &crate::Recipe,
        command: C,
    ) -> anyhow::Result<C::Output> {
        if session.materials.active_exchange.is_some()
            || exchange.trace().len() != self.plan.len()
        {
            return Err(MaterialError::ContractMismatch("request material prefix/active Exchange").into());
        }
        session.materials.active_exchange = Some(exchange);
        let result = self.execute_fragment(session, recipe, command);
        let exchange = session.materials.active_exchange.take().unwrap();
        session.materials.trace = exchange.trace;
        result
    }

    /// Interior tiles use the same components and active Exchange, never another request.
    pub(crate) fn execute_fragment<C: TypedRenderCommand>(
        &self, session: &mut crate::Session, recipe: &crate::Recipe, mut command: C,
    ) -> anyhow::Result<C::Output> {
        (|| {
            for stage in CommandStage::PLAN {
                let started = Instant::now();
                let inherited = session.materials.active_exchange.as_ref()
                    .map(|exchange| exchange.cache_observation.take()).unwrap_or_default();
                let inherited_materials = session.materials.active_exchange.as_ref()
                    .map(|exchange| exchange.cache_observation.take_materials()).unwrap_or_default();
                let position = request_trace(session).len();
                record_request_stage(session, StageTrace {
                    stage_id: stage.spec().id, elapsed: Default::default(),
                    contract: stage.spec().materials, materials: Default::default(),
                    cache_lookups: Vec::new(), state: command_identity(),
                });
                let span_id = match stage {
                    CommandStage::Prepare => None,
                    CommandStage::Render => None,
                    CommandStage::Overlays => Some("stage.Overlays"),
                    CommandStage::ManualTools => Some("stage.ManualTools"),
                    CommandStage::Resample => Some("stage.Resample"),
                    CommandStage::Histogram => Some("stage.Histogram"),
                    CommandStage::Publish => Some("stage.Publish"),
                };
                let _span = span_id.map(|id| pm_render_contract::span_timing::SpanTimer::start(id, "backend.total"));
                let result = if command.is_completed() {
                    Ok(command_identity())
                } else {
                    session.cancel.check()
                        .and_then(|_| command.execute(stage, session, recipe))
                };
                drop(_span);
                let state = result.as_ref().cloned().unwrap_or_else(|error| {
                    StageState::Failed(if error.is::<crate::SdkCancellation>() {
                        MaterialError::Cancelled
                    } else {
                        MaterialError::ProducerFailed(format!("{error:#}"))
                    })
                });
                let cache_lookups = session.materials.active_exchange.as_ref()
                    .map(|exchange| exchange.cache_observation.take()).unwrap_or_default();
                let materials = session.materials.active_exchange.as_ref()
                    .map(|exchange| exchange.cache_observation.take_materials()).unwrap_or_default();
                request_trace(session)[position] = StageTrace {
                    stage_id: stage.spec().id, elapsed: started.elapsed(), cache_lookups, state,
                    contract: stage.spec().materials, materials,
                };
                if let Some(exchange) = session.materials.active_exchange.as_ref() {
                    exchange.cache_observation.restore(inherited_materials);
                    for access in inherited { exchange.cache_observation.record(access); }
                }
                result?;
            }
            command.finish(session)
        })()
    }

    pub fn stages(&self) -> impl Iterator<Item = StageSpec> + '_ {
        self.plan.iter().map(|s| s.spec)
    }

    /// Build a target-pruned, wave-partitioned execution plan for explicit target stage IDs.
    pub fn plan_for_targets(
        &self,
        target_stages: &[&'static str],
    ) -> Result<ExecutionPlan, MaterialError> {
        self.graph.plan_for_nodes(target_stages, &[])
    }

    /// Build a request-level pruned execution plan from the immutable request's active targets.
    pub fn plan_for_request(
        &self,
        request: &ImmutableRenderRequest,
    ) -> Result<ExecutionPlan, MaterialError> {
        let targets = super::plan::target_stages_for_request(&self.graph, request);
        self.graph.plan_for_nodes(&targets, &[])
    }

    /// Build a pre-validated, target-pruned wave schedule over active retouch stages.
    pub(crate) fn plan_retouch(
        &self,
        active: &[bool; crate::retouch::COUNT],
        filter: Option<&[bool; crate::retouch::COUNT]>,
    ) -> Result<RetouchSchedule, MaterialError> {
        RetouchSchedule::plan(active, filter)
    }

    pub fn execute(
        &self,
        exchange: &mut RenderExchange,
        services: &mut ExecutionServices<'_>,
    ) -> Result<(), MaterialError> {
        if !exchange.trace.is_empty() {
            return Err(MaterialError::ContractMismatch("Exchange already executed"));
        }
        let active_plan = self.plan_for_request(exchange.request())?;
        for stage in &self.plan {
            if !active_plan.contains(stage.spec.id) {
                exchange.trace.push(StageTrace {
                    stage_id: stage.spec.id,
                    contract: stage.spec.materials,
                    materials: StageMaterialTrace::default(),
                    elapsed: std::time::Duration::ZERO,
                    cache_lookups: Vec::new(),
                    state: StageState::Identity(IdentityReason::NotRequired),
                });
                continue;
            }
            let started = Instant::now();
            let result = exchange
                .request()
                .cancellation()
                .check()
                .and_then(|_| stage.implementation.execute(exchange, services));
            let state = result
                .as_ref()
                .cloned()
                .unwrap_or_else(|error| StageState::Failed(error.clone()));
            exchange.trace.push(StageTrace {
                stage_id: stage.spec.id,
                contract: stage.spec.materials,
                materials: exchange.cache_observation.take_materials(),
                elapsed: started.elapsed(),
                cache_lookups: exchange.cache_observation.take(),
                state,
            });
            result?;
        }
        Ok(())
    }
}

pub enum FoundationStage {
    RequestValidation,
    VersionAndCancellation,
    ReadFile,
    SourceMetadata,
    DecodeSource,
    CombinedAnalysis,
    AnalysisView(AnalysisViewKind),
}
impl RenderStage for FoundationStage {
    fn spec(&self) -> StageSpec {
        use FoundationStage::*;
        let (id, order, requires): (_, _, &'static [&'static str]) = match self {
            RequestValidation => ("RequestValidation", 0, &[]),
            VersionAndCancellation => ("VersionAndCancellation", 1, &["RequestValidation"]),
            ReadFile => ("ReadFile", 10, &["VersionAndCancellation"]),
            SourceMetadata => ("SourceMetadata", 20, &["ReadFile"]),
            DecodeSource => ("DecodeSource", 30, &["SourceMetadata"]),
            CombinedAnalysis => ("CombinedPhotoAnalysis", 40, &["DecodeSource"]),
            AnalysisView(view) => (
                match view {
                    AnalysisViewKind::FaceDetection => "FaceDetection",
                    AnalysisViewKind::Landmark => "Landmark",
                    AnalysisViewKind::BodyPose => "BodyPose",
                    AnalysisViewKind::BodySemantics => "BodySeg",
                    AnalysisViewKind::FaceSemantics => "FaceSeg",
                    AnalysisViewKind::SemanticBank => "SemanticBank",
                },
                50 + *view as i32,
                &["CombinedPhotoAnalysis"],
            ),
        };
        let materials = match self {
            RequestValidation | VersionAndCancellation => StageMaterialContract::default(),
            ReadFile => StageMaterialContract { dependencies: &["source", "decoder"], consumes: &["sourceFile"], produces: &["source"] },
            SourceMetadata | DecodeSource => StageMaterialContract { dependencies: &["source"], consumes: &["source"], produces: &["sourceAlias"] },
            CombinedAnalysis => StageMaterialContract { dependencies: &["source", "model", "preprocess", "quality"], consumes: &["source"], produces: &["combinedAnalysis"] },
            AnalysisView(_) => StageMaterialContract { dependencies: &["analysis"], consumes: &["combinedAnalysis"], produces: &["analysisView"] },
        };
        StageSpec { id, order, requires, materials }
    }
    fn execute(
        &self,
        exchange: &mut RenderExchange,
        services: &mut ExecutionServices<'_>,
    ) -> Result<StageState, MaterialError> {
        use FoundationStage::*;
        match self {
            RequestValidation => {
                exchange
                    .request()
                    .recipe()
                    .validate()
                    .map_err(|e| MaterialError::Unavailable(e.to_string()))?;
                Ok(StageState::Validated)
            }
            VersionAndCancellation => {
                exchange.request().cancellation().check()?;
                Ok(StageState::Validated)
            }
            ReadFile | SourceMetadata | DecodeSource => {
                if !matches!(self, ReadFile) {
                    let lease = exchange.materials.source.clone().ok_or(
                        MaterialError::ContractMismatch("source alias requires producer"))?;
                    exchange.cache_observation.input(&lease);
                    exchange.cache_observation.output(&lease);
                    if matches!(self, SourceMetadata) {
                        exchange.materials.metadata = Some(lease.clone());
                    }
                    return Ok(StageState::Ready {
                        access: CacheAccess::Borrowed,
                        artifact: lease.descriptor().id,
                        producer: "ReadFile/combined-source-alias",
                    });
                }
                if matches!(self, ReadFile) {
                    exchange.request().source().verify_file_stamp()?;
                }
                let acquired = acquire_source(exchange, services)?;
                let state = ready_state(&acquired);
                if matches!(self, SourceMetadata) {
                    exchange.materials.metadata = Some(acquired.lease);
                } else {
                    exchange.materials.source = Some(acquired.lease);
                }
                Ok(state)
            }
            CombinedAnalysis | AnalysisView(_) => {
                let Some(request) = exchange.request().analysis() else {
                    return Ok(StageState::Identity(IdentityReason::NotRequired));
                };
                if matches!(self, AnalysisView(_)) && exchange.analysis_unavailable {
                    return Ok(StageState::Identity(IdentityReason::UpstreamUnavailable));
                }
                if let AnalysisView(kind) = self {
                    let lease = exchange.materials.analysis.clone().ok_or(
                        MaterialError::ContractMismatch("analysis alias requires producer"))?;
                    let state = StageState::Ready {
                        access: CacheAccess::Borrowed,
                        artifact: lease.descriptor().id,
                        producer: "CombinedPhotoAnalysis/view-alias",
                    };
                    exchange.cache_observation.input(&lease);
                    exchange.cache_observation.output(&lease);
                    exchange.materials.analysis_views[*kind as usize] =
                        Some(CombinedAnalysisView { kind: *kind, lease });
                    return Ok(state);
                }
                let source = exchange
                    .materials
                    .source
                    .as_ref()
                    .ok_or(MaterialError::ContractMismatch("analysis requires source"))?;
                exchange.cache_observation.input(source);
                let artifact_request = request.request(source);
                let acquired = if let Some(acquired) = reuse_borrowed(
                    exchange.materials.analysis.as_ref(),
                    &artifact_request,
                    exchange.cache_observation(),
                ) {
                    Ok(acquired)
                } else {
                    services.cache.acquire_observed(
                        &artifact_request,
                        exchange.request().cancellation(),
                        Some(exchange.cache_observation()),
                        |p| {
                            let value = services.analysis.analyze(request, source, p)?;
                            if value.model_id != request.model_id
                                || value.preprocess_id != request.preprocess_id
                            {
                                return Err(MaterialError::ContractMismatch(
                                    "analysis model/preprocess identity",
                                ));
                            }
                            Ok(ProducedMaterial {
                                value,
                                contract: artifact_request.contract.clone(),
                                producer: "NativePhotoAnalyzer/combined-v1",
                            })
                        },
                    )
                };
                let acquired = match acquired {
                    Ok(acquired) => acquired,
                    Err(MaterialError::Unavailable(_) | MaterialError::ProducerFailed(_))
                        if matches!(self, CombinedAnalysis) && !request.required =>
                    {
                        exchange.analysis_unavailable = true;
                        return Ok(StageState::Identity(IdentityReason::OptionalUnavailable));
                    }
                    Err(error) => return Err(error),
                };
                let state = ready_state(&acquired);
                if let AnalysisView(kind) = self {
                    exchange.materials.analysis_views[*kind as usize] =
                        Some(CombinedAnalysisView {
                            kind: *kind,
                            lease: acquired.lease,
                        });
                } else {
                    exchange.materials.analysis = Some(acquired.lease);
                }
                Ok(state)
            }
        }
    }
}
fn acquire_source(
    exchange: &RenderExchange,
    services: &mut ExecutionServices<'_>,
) -> Result<AcquiredMaterial<SourceMaterial>, MaterialError> {
    let snapshot = exchange.request().source();
    let request = snapshot.request();
    if let Some(acquired) = reuse_borrowed(
        exchange.materials.source.as_ref(),
        &request,
        exchange.cache_observation(),
    ) {
        return Ok(acquired);
    }
    services.cache.acquire_observed(
        &request,
        exchange.request().cancellation(),
        Some(exchange.cache_observation()),
        |p| {
            let value = services.source.load(snapshot, p)?;
            if value.decoder_id != snapshot.decoder_id {
                return Err(MaterialError::ContractMismatch("decoder identity"));
            }
            snapshot.verify_file_stamp()?;
            Ok(ProducedMaterial {
                value,
                contract: request.contract.clone(),
                producer: "SourceProvider/combined-read-metadata-decode-v1",
            })
        },
    )
}
fn reuse_borrowed<T: CacheMaterial>(
    lease: Option<&MaterialLease<T>>,
    request: &ArtifactRequest,
    observation: &CacheObservation,
) -> Option<AcquiredMaterial<T>> {
    let lease = lease.filter(|lease| {
        lease.is_borrowed()
            && lease.descriptor().key == request.key
            && lease.descriptor().contract == request.contract
    })?;
    observation.record(CacheAccess::Borrowed);
    observation.output(lease);
    Some(AcquiredMaterial {
        lease: lease.clone(),
        access: CacheAccess::Borrowed,
    })
}
fn ready_state<T: CacheMaterial>(value: &AcquiredMaterial<T>) -> StageState {
    StageState::Ready {
        access: value.access,
        artifact: value.lease.descriptor().id,
        producer: value.lease.descriptor().producer,
    }
}
