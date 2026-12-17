use super::*;
use crate::{runtime::RenderContext, Recipe};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, SystemTime},
};

/// The caller supplies a previously verified content digest (cacheHub/source service).
/// The file stamp is rechecked by the source adapter; no RAW hashing on slider requests.
#[derive(Clone, Debug)]
pub struct SourceSnapshot {
    pub path: PathBuf,
    pub stamp: (u64, SystemTime),
    pub verified_source_id: ContentDigest,
    pub decoder_id: ContentDigest,
    pub extent: [u32; 2],
    pub encoding: pm_render_contract::SourceEncoding,
}
impl SourceSnapshot {
    pub fn request(&self) -> ArtifactRequest {
        ArtifactRequest {
            key: ArtifactKey::new(
                "source/decode",
                1,
                &[&self.verified_source_id, &self.decoder_id],
            ),
            contract: MaterialContract {
                kind: MaterialKind::Source,
                version: 1,
                source_id: self.verified_source_id,
                coordinates: CoordinateSpace::Source,
                canvas: self.extent,
                origin: [0, 0],
                extent: self.extent,
                format: MaterialFormat::RgbaF16(self.encoding),
                quality: MaterialQuality::Exact,
                complete: true,
            },
            location: RequiredLocation::Host,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AnalysisRequest {
    pub model_id: ContentDigest,
    pub preprocess_id: ContentDigest,
    pub quality: MaterialQuality,
    /// Execution failure policy only; deliberately absent from the artifact key.
    pub required: bool,
}
impl AnalysisRequest {
    pub fn request(&self, source: &MaterialLease<SourceMaterial>) -> ArtifactRequest {
        let source_contract = &source.descriptor().contract;
        ArtifactRequest {
            key: ArtifactKey::new(
                "analysis/combined",
                2,
                &[
                    &source.descriptor().key.0,
                    &self.model_id,
                    &self.preprocess_id,
                    &[self.quality as u8],
                ],
            ),
            contract: MaterialContract {
                kind: MaterialKind::CombinedAnalysis,
                version: 1,
                source_id: source_contract.source_id,
                coordinates: CoordinateSpace::Source,
                canvas: source_contract.canvas,
                origin: [0, 0],
                extent: source_contract.canvas,
                format: MaterialFormat::CombinedPhotoAnalysis,
                quality: self.quality,
                complete: true,
            },
            location: RequiredLocation::Host,
        }
    }
}
#[derive(Clone, Debug)]
pub struct MaskRequest {
    pub geometry_id: ContentDigest,
    pub policy_id: ContentDigest,
    pub canvas: [u32; 2],
    pub origin: [u32; 2],
    pub extent: [u32; 2],
    pub quality: MaterialQuality,
}
impl MaskRequest {
    pub fn request(&self, analysis: &MaterialLease<AnalysisMaterial>) -> ArtifactRequest {
        let shape: Vec<u8> = self
            .canvas
            .iter()
            .chain(self.origin.iter())
            .chain(self.extent.iter())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        ArtifactRequest {
            key: ArtifactKey::new(
                "prepare/projected-mask",
                2,
                &[
                    &analysis.descriptor().key.0,
                    &analysis.material().content_digest,
                    &self.geometry_id,
                    &self.policy_id,
                    &shape,
                    &[self.quality as u8],
                ],
            ),
            contract: MaterialContract {
                kind: MaterialKind::Mask,
                version: 1,
                source_id: analysis.material().source_id,
                coordinates: CoordinateSpace::Geometry(self.geometry_id),
                canvas: self.canvas,
                origin: self.origin,
                extent: self.extent,
                format: MaterialFormat::MaskU8,
                quality: self.quality,
                complete: true,
            },
            location: RequiredLocation::Host,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RequestVersion {
    pub request_id: u64,
    pub document_epoch: u64,
    pub revision: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum RequestIntent {
    Interactive,
    Settled,
    Export,
    Background,
}
impl RequestIntent {
    pub fn from_context(context: &RenderContext) -> Self {
        match context.kind {
            crate::runtime::RenderKind::Export => Self::Export,
            _ if context.interactive => Self::Interactive,
            _ => Self::Settled,
        }
    }
}
/// Immutable after construction; callers cannot replace recipe/source during execution.
pub struct ImmutableRenderRequest {
    recipe: Arc<Recipe>,
    context: RenderContext,
    source: SourceSnapshot,
    version: RequestVersion,
    cancellation: RequestCancellation,
    analysis: Option<AnalysisRequest>,
    intent: RequestIntent,
    target_region: [u32; 4],
    catalog: Option<pm_ai::model_paths::ModelCatalogSnapshot>,
}
impl ImmutableRenderRequest {
    pub fn new(
        recipe: Arc<Recipe>,
        context: RenderContext,
        source: SourceSnapshot,
        version: RequestVersion,
        cancellation: RequestCancellation,
        analysis: Option<AnalysisRequest>,
    ) -> anyhow::Result<Self> {
        recipe.validate()?;
        source.request().contract.validate()?;
        cancellation.check()?;
        let intent = RequestIntent::from_context(&context);
        let target_region = [0, 0, source.extent[0], source.extent[1]];
        Ok(Self {
            recipe,
            context,
            source,
            version,
            cancellation,
            analysis,
            intent,
            target_region,
            catalog: None,
        })
    }
    pub fn with_intent(mut self, intent: RequestIntent) -> Self {
        self.intent = intent;
        self
    }
    pub fn with_target_region(mut self, target_region: [u32; 4]) -> Self {
        self.target_region = target_region;
        self
    }
    pub fn with_catalog(mut self, catalog: Option<pm_ai::model_paths::ModelCatalogSnapshot>) -> Self {
        self.catalog = catalog;
        self
    }
    pub fn recipe(&self) -> &Recipe {
        &self.recipe
    }
    pub fn context(&self) -> &RenderContext {
        &self.context
    }
    pub fn source(&self) -> &SourceSnapshot {
        &self.source
    }
    pub fn version(&self) -> RequestVersion {
        self.version
    }
    pub fn cancellation(&self) -> &RequestCancellation {
        &self.cancellation
    }
    pub fn analysis(&self) -> Option<&AnalysisRequest> {
        self.analysis.as_ref()
    }
    pub fn intent(&self) -> RequestIntent {
        self.intent
    }
    pub fn target_region(&self) -> [u32; 4] {
        self.target_region
    }
    pub fn catalog(&self) -> Option<&pm_ai::model_paths::ModelCatalogSnapshot> {
        self.catalog.as_ref()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum AnalysisViewKind {
    FaceDetection,
    Landmark,
    BodyPose,
    BodySemantics,
    FaceSemantics,
    SemanticBank,
}
/// A view of the *combined* producer, not an independently executed segmentation model.
#[derive(Clone)]
pub struct CombinedAnalysisView {
    pub kind: AnalysisViewKind,
    pub lease: MaterialLease<AnalysisMaterial>,
}
impl CombinedAnalysisView {
    pub fn context(&self) -> &pm_ai::AIContext {
        &self.lease.material().analysis.context
    }
    pub fn local_tone_bank(&self) -> Option<&[u8]> {
        self.lease.material().analysis.local_tone_bank.as_deref()
    }
    pub fn face_mask_rgba(&self) -> Option<&[u8]> {
        self.lease.material().analysis.face_mask_rgba.as_deref()
    }
}
#[derive(Default)]
pub struct TypedMaterials {
    pub source: Option<MaterialLease<SourceMaterial>>,
    pub metadata: Option<MaterialLease<SourceMaterial>>,
    pub analysis: Option<MaterialLease<AnalysisMaterial>>,
    pub analysis_views: [Option<CombinedAnalysisView>; 6],
    pub masks: Vec<MaterialLease<MaskMaterial>>,
}
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum IdentityReason {
    NotRequired,
    ZeroStrength,
    OptionalUnavailable,
    UpstreamUnavailable,
}
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(tag = "state", content = "details", rename_all = "camelCase")]
pub enum StageState {
    Validated,
    Completed {
        producer: &'static str,
    },
    Ready {
        access: CacheAccess,
        artifact: ArtifactId,
        producer: &'static str,
    },
    Identity(IdentityReason),
    Failed(MaterialError),
}
/// Declares numerical dependencies and the material boundary, independent of request versions.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StageMaterialContract {
    pub dependencies: &'static [&'static str],
    pub consumes: &'static [&'static str],
    pub produces: &'static [&'static str],
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "kind", content = "descriptor", rename_all = "camelCase")]
pub enum MaterialIdentity {
    Artifact(ArtifactDescriptor),
    /// Native owners retain their original keys, layouts, coverage and allocation identities.
    Native { artifact: Option<ArtifactId>, descriptor: serde_json::Value },
}
impl MaterialIdentity {
    pub fn id(&self) -> Option<ArtifactId> {
        match self { Self::Artifact(d) => Some(d.id), Self::Native { artifact, .. } => *artifact }
    }
}
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "kind", content = "request", rename_all = "camelCase")]
pub enum LookupRequest {
    Artifact(ArtifactRequest),
    Native { store: &'static str, key: serde_json::Value },
}
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MaterialLookup {
    pub request: LookupRequest,
    /// None means the attempted binding failed; it never claims a hit.
    pub access: Option<CacheAccess>,
    pub output: Option<MaterialIdentity>,
}
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct StageMaterialTrace {
    pub lookups: Vec<MaterialLookup>,
    pub inputs: Vec<MaterialIdentity>,
    pub outputs: Vec<MaterialIdentity>,
}

#[derive(Clone, Debug)]
pub struct StageTrace {
    pub stage_id: &'static str,
    pub contract: StageMaterialContract,
    pub materials: StageMaterialTrace,
    pub elapsed: Duration,
    /// Actual lookup branches, including pending/miss before a failed or cancelled load.
    pub cache_lookups: Vec<CacheAccess>,
    pub state: StageState,
}
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StageDiagnostic<'a> {
    pub stage_id: &'static str,
    pub elapsed_ms: f64,
    pub contract: StageMaterialContract,
    pub materials: &'a StageMaterialTrace,
    pub cache_lookups: &'a [CacheAccess],
    pub result: &'a StageState,
}
impl StageTrace {
    pub fn diagnostic(&self) -> StageDiagnostic<'_> {
        StageDiagnostic {
            stage_id: self.stage_id,
            elapsed_ms: self.elapsed.as_secs_f64() * 1000.0,
            contract: self.contract,
            materials: &self.materials,
            cache_lookups: &self.cache_lookups,
            result: &self.state,
        }
    }
}
pub struct RenderExchange {
    request: ImmutableRenderRequest,
    pub materials: TypedMaterials,
    pub(crate) trace: Vec<StageTrace>,
    pub(crate) cache_observation: Arc<CacheObservation>,
    pub(crate) analysis_unavailable: bool,
}
impl RenderExchange {
    pub fn new(request: ImmutableRenderRequest) -> Self {
        Self {
            request,
            materials: TypedMaterials::default(),
            trace: Vec::new(),
            cache_observation: Arc::default(),
            analysis_unavailable: false,
        }
    }
    pub fn request(&self) -> &ImmutableRenderRequest {
        &self.request
    }
    pub fn trace(&self) -> &[StageTrace] {
        &self.trace
    }
    pub fn cache_observation(&self) -> &CacheObservation {
        &self.cache_observation
    }
    pub fn diagnostics(&self) -> Vec<StageDiagnostic<'_>> {
        self.trace.iter().map(StageTrace::diagnostic).collect()
    }
}
