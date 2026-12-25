use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::{dcp::RawColorMeta, DecodedImage};
use pm_render_contract::SourceEncoding;
use sha2::{Digest, Sha256};
use std::{fmt, sync::Arc};

pub type ContentDigest = [u8; 32];

/// Content identity, never a request/revision identity. Fields have explicit lengths.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize)]
pub struct ArtifactKey(pub ContentDigest);
impl ArtifactKey {
    pub fn new(namespace: &str, version: u32, fields: &[&[u8]]) -> Self {
        let mut hash = Sha256::new();
        for field in std::iter::once(namespace.as_bytes())
            .chain(std::iter::once(version.to_le_bytes().as_slice()))
            .chain(fields.iter().copied())
        {
            hash.update((field.len() as u64).to_le_bytes());
            hash.update(field);
        }
        Self(hash.finalize().into())
    }
}

/// A material instance, independently allocated on every successful production.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize)]
#[serde(transparent)]
pub struct ArtifactId(pub u64);

pub(crate) fn next_artifact_id() -> Result<ArtifactId, MaterialError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::AcqRel, Ordering::Acquire, |id| id.checked_add(1))
        .map(ArtifactId)
        .map_err(|_| MaterialError::Unavailable("artifact identity exhausted".into()))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum MaterialKind {
    Source,
    CombinedAnalysis,
    Mask,
    ModelOutput,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum MaterialQuality {
    Feedback,
    Exact,
    /// Exact raw model values only; does not qualify any retouch stage or presentation.
    RawModelValues,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum CoordinateSpace {
    Source,
    Geometry(ContentDigest),
    ModelInput,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum MaterialFormat {
    RgbaF16(SourceEncoding),
    CombinedPhotoAnalysis,
    MaskU8,
    RgbF32Batch { batch: u8 },
}

/// Host layouts are packed, with the stride implied by format and extent.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct MaterialContract {
    pub kind: MaterialKind,
    pub version: u32,
    pub source_id: ContentDigest,
    pub coordinates: CoordinateSpace,
    pub canvas: [u32; 2],
    pub origin: [u32; 2],
    pub extent: [u32; 2],
    pub format: MaterialFormat,
    pub quality: MaterialQuality,
    pub complete: bool,
}
impl MaterialContract {
    pub(crate) fn validate(&self) -> Result<(), MaterialError> {
        if self.version != 1
            || self.canvas.contains(&0)
            || self.extent.contains(&0)
            || !self.complete
            || (0..2).any(|i| {
                self.origin[i]
                    .checked_add(self.extent[i])
                    .is_none_or(|end| end > self.canvas[i])
            })
        {
            return Err(MaterialError::ContractMismatch(
                "invalid material version/coverage/completeness",
            ));
        }
        let channels = match (self.kind, self.format, self.coordinates) {
            (MaterialKind::Source, MaterialFormat::RgbaF16(_), CoordinateSpace::Source)
                if self.quality == MaterialQuality::Exact
                    && self.origin == [0, 0]
                    && self.extent == self.canvas =>
            {
                8
            }
            (
                MaterialKind::CombinedAnalysis,
                MaterialFormat::CombinedPhotoAnalysis,
                CoordinateSpace::Source,
            ) if self.origin == [0, 0] && self.extent == self.canvas => 1,
            (MaterialKind::Mask, MaterialFormat::MaskU8, CoordinateSpace::Geometry(_)) => 1,
            (MaterialKind::ModelOutput, MaterialFormat::RgbF32Batch { batch: 1..=4 }, CoordinateSpace::ModelInput)
                if self.quality == MaterialQuality::RawModelValues
                    && self.origin == [0, 0]
                    && self.extent == self.canvas
                    && self.extent.iter().all(|&v| v <= 512) => 12,
            _ => {
                return Err(MaterialError::ContractMismatch(
                    "material kind/format/coordinate/quality",
                ))
            }
        };
        packed_len(self.canvas, channels)?;
        packed_len(self.extent, channels)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub struct GpuRepresentation {
    pub device_id: u64,
    pub device_generation: u64,
    pub format: u32,
    /// Actual queue completion dependency, not a CPU submission timestamp.
    pub completion_dependency: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum RequiredLocation {
    Host,
    Any,
    Gpu(GpuRepresentation),
    Disk,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ArtifactRequest {
    pub key: ArtifactKey,
    pub contract: MaterialContract,
    pub location: RequiredLocation,
}
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ArtifactDescriptor {
    pub id: ArtifactId,
    pub key: ArtifactKey,
    pub contract: MaterialContract,
    pub producer: &'static str,
    pub resident_bytes: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "camelCase")]
pub enum MaterialError {
    Cancelled,
    UnsupportedRepresentation,
    ContractMismatch(&'static str),
    Corrupt(String),
    Unavailable(String),
    QuotaBlocked,
    ProducerFailed(String),
}
impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "material: {self:?}")
    }
}
impl std::error::Error for MaterialError {}

pub struct ProducedMaterial<T> {
    pub value: T,
    pub contract: MaterialContract,
    pub producer: &'static str,
}

/// The decoded buffer and RAW metadata remain immutable shared Session resources.
#[derive(Clone)]
pub struct SourceMaterial {
    pub source_id: ContentDigest,
    pub decoder_id: ContentDigest,
    pub decoded: Arc<DecodedImage>,
    pub raw_metadata: Option<Arc<RawColorMeta>>,
}
#[derive(Clone)]
pub struct AnalysisMaterial {
    pub source_id: ContentDigest,
    pub model_id: ContentDigest,
    pub preprocess_id: ContentDigest,
    pub quality: MaterialQuality,
    /// Supplied by the existing cacheHub digest cache, never recomputed on a hit.
    pub content_digest: ContentDigest,
    pub analysis: Arc<PhotoAnalysis>,
    /// Provider's resident allocation accounting, including optional flow/repair payloads.
    pub resident_bytes: u64,
}
#[derive(Clone)]
pub struct MaskMaterial {
    pub pixels: Arc<Vec<u8>>,
}

/// Ordinary masked endpoint minus its exact source, before SDK refinement/projection/compose.
/// Batch order and input identity are immutable; no source arrays are retained here.
#[derive(Clone)]
pub struct ModelRgbBatchMaterial {
    pub input_id: ContentDigest,
    pub deltas: Arc<[Arc<[f32]>]>,
}

#[doc(hidden)]
pub enum HostMaterial {
    Source(SourceMaterial),
    Analysis(AnalysisMaterial),
    Mask(MaskMaterial),
    ModelOutput(ModelRgbBatchMaterial),
}
mod sealed {
    pub trait Sealed {}
}
/// Sealed typed storage: no Any map and no runtime downcasting of arbitrary plugin values.
pub trait CacheMaterial: sealed::Sealed + Send + Sync + Sized + 'static {
    const KIND: MaterialKind;
    fn into_host(self) -> HostMaterial;
    fn from_host(value: &HostMaterial) -> Option<&Self>;
    fn validate(&self, contract: &MaterialContract) -> Result<(), MaterialError>;
    fn resident_bytes(&self) -> u64;
    /// Only shared source/analysis allocations may outlive cache retention admission.
    fn has_external_owner(&self) -> bool;
}
macro_rules! typed_material {
    ($ty:ty, $variant:ident, $kind:ident) => {
        impl sealed::Sealed for $ty {}
        impl $ty {
            fn typed_contract(
                &self,
                contract: &MaterialContract,
                kind: MaterialKind,
            ) -> Result<(), MaterialError> {
                contract.validate()?;
                if contract.kind != kind {
                    return Err(MaterialError::ContractMismatch("material kind"));
                }
                Ok(())
            }
        }
        impl CacheMaterial for $ty {
            const KIND: MaterialKind = MaterialKind::$kind;
            fn into_host(self) -> HostMaterial {
                HostMaterial::$variant(self)
            }
            fn from_host(value: &HostMaterial) -> Option<&Self> {
                match value {
                    HostMaterial::$variant(value) => Some(value),
                    _ => None,
                }
            }
            fn validate(&self, c: &MaterialContract) -> Result<(), MaterialError> {
                self.validate_output(c)
            }
            fn resident_bytes(&self) -> u64 {
                self.allocation_bytes()
            }
            fn has_external_owner(&self) -> bool {
                self.externally_owned()
            }
        }
    };
}
typed_material!(SourceMaterial, Source, Source);
typed_material!(AnalysisMaterial, Analysis, CombinedAnalysis);
typed_material!(MaskMaterial, Mask, Mask);
typed_material!(ModelRgbBatchMaterial, ModelOutput, ModelOutput);

fn packed_len(extent: [u32; 2], channels: usize) -> Result<usize, MaterialError> {
    (extent[0] as usize)
        .checked_mul(extent[1] as usize)
        .and_then(|n| n.checked_mul(channels))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(MaterialError::ContractMismatch("material size overflow"))
}
impl SourceMaterial {
    fn externally_owned(&self) -> bool {
        Arc::strong_count(&self.decoded) > 1
            && self
                .raw_metadata
                .as_ref()
                .is_none_or(|metadata| Arc::strong_count(metadata) > 1)
    }
    fn validate_output(&self, c: &MaterialContract) -> Result<(), MaterialError> {
        self.typed_contract(c, MaterialKind::Source)?;
        if c.source_id != self.source_id
            || c.coordinates != CoordinateSpace::Source
            || c.origin != [0, 0]
            || c.extent != [self.decoded.width, self.decoded.height]
            || c.canvas != c.extent
            || c.format != MaterialFormat::RgbaF16(self.decoded.encoding)
            || !c.complete
            || c.quality != MaterialQuality::Exact
            || self.decoded.pixels_f16.len() != packed_len(c.extent, 8)?
        {
            return Err(MaterialError::ContractMismatch(
                "decoded source layout/identity",
            ));
        }
        Ok(())
    }
    fn allocation_bytes(&self) -> u64 {
        let exif = &self.decoded.exif;
        let raw = self.raw_metadata.as_ref().map_or(0, |meta| {
            std::mem::size_of::<RawColorMeta>() + meta.make.capacity() + meta.model.capacity()
        });
        (std::mem::size_of::<DecodedImage>()
            + self.decoded.pixels_f16.capacity()
            + self.decoded.format.capacity()
            + std::mem::size_of::<Self>()
            + raw
            + exif.camera.capacity()
            + exif.lens.capacity()
            + exif.iso.capacity()
            + exif.aperture.capacity()
            + exif.shutter.capacity()
            + exif.focal.capacity()) as u64
    }
}
impl AnalysisMaterial {
    fn externally_owned(&self) -> bool {
        Arc::strong_count(&self.analysis) > 1
    }
    fn validate_output(&self, c: &MaterialContract) -> Result<(), MaterialError> {
        self.typed_contract(c, MaterialKind::CombinedAnalysis)?;
        let a = &self.analysis;
        if c.source_id != self.source_id
            || c.coordinates != CoordinateSpace::Source
            || c.origin != [0, 0]
            || c.canvas != [a.source_width, a.source_height]
            || c.extent != c.canvas
            || c.format != MaterialFormat::CombinedPhotoAnalysis
            || !c.complete
            || c.quality != self.quality
            || a.proxy_width == 0
            || a.proxy_height == 0
            || a.person_count as usize > pm_render_contract::semantics::PERSON_SLOTS
        {
            return Err(MaterialError::ContractMismatch(
                "combined analysis layout/identity",
            ));
        }
        let proxy = [a.proxy_width, a.proxy_height];
        if a.face_mask_rgba
            .as_ref()
            .is_some_and(|v| packed_len(proxy, 4).ok() != Some(v.len()))
            || a.local_tone_bank
                .as_ref()
                .is_some_and(|_| a.bank().is_none())
            || self.resident_bytes < self.minimum_allocation_bytes()
        {
            return Err(MaterialError::ContractMismatch(
                "combined analysis payload/accounting",
            ));
        }
        Ok(())
    }
    pub fn minimum_allocation_bytes(&self) -> u64 {
        super::analysis_resident_bytes(&self.analysis)
    }
    fn allocation_bytes(&self) -> u64 {
        self.resident_bytes
    }
}
impl ModelRgbBatchMaterial {
    fn externally_owned(&self) -> bool {
        false
    }
    fn validate_output(&self, c: &MaterialContract) -> Result<(), MaterialError> {
        self.typed_contract(c, MaterialKind::ModelOutput)?;
        let MaterialFormat::RgbF32Batch { batch } = c.format else {
            return Err(MaterialError::ContractMismatch("model RGB output format"));
        };
        let len = packed_len(c.extent, 3)?;
        if c.source_id != self.input_id
            || self.deltas.len() != usize::from(batch)
            || self.deltas.iter().any(|v| v.len() != len)
        {
            return Err(MaterialError::ContractMismatch("model RGB output shape/identity"));
        }
        Ok(())
    }
    fn allocation_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>()
            + 2 * std::mem::size_of::<usize>()
            + std::mem::size_of_val(self.deltas.as_ref())
            + self.deltas.iter().map(|v| std::mem::size_of_val(v.as_ref())
                + 2 * std::mem::size_of::<usize>()).sum::<usize>()) as u64
    }
}

impl MaskMaterial {
    fn externally_owned(&self) -> bool {
        false
    }
    fn validate_output(&self, c: &MaterialContract) -> Result<(), MaterialError> {
        self.typed_contract(c, MaterialKind::Mask)?;
        if c.format != MaterialFormat::MaskU8 || self.pixels.len() != packed_len(c.extent, 1)? {
            return Err(MaterialError::ContractMismatch("mask layout"));
        }
        Ok(())
    }
    fn allocation_bytes(&self) -> u64 {
        (self.pixels.capacity() + std::mem::size_of::<Self>()) as u64
    }
}
