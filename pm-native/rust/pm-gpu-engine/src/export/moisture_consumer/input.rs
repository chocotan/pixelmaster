//! Explicit PRE-MOISTURE working bytes and original sidecar dependencies.
use crate::export::{moisture_pyramid::PyramidEpoch, SourceDescriptor, SourceReader, SourceWindow};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, SourceEncoding};

/// Implementations must check the open reader AND its pathname identity, size and
/// immutable content revision. A descriptor alone cannot establish file ownership.
pub trait VerifiedReader: SourceReader {
    fn verify(&self) -> Result<()>;
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskProjection {
    /// Original source_bridge sidecar, sampled in full canvas coordinates.
    OriginalCanvas,
    /// Actual geometry/flip/crop SourceFields RG projected onto the original mask.
    SourceFields,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConsumerEpoch {
    pub pyramid: PyramidEpoch,
    pub mask: SourceDescriptor,
    pub fields: Option<SourceDescriptor>,
    pub projection: MaskProjection,
    pub amount_bits: [u32; 2],
    pub output_revision: u64,
    pub device_revision: u64,
    pub source_hash: [u8; 32],
    pub rules8_current: [u8; 32],
    pub provider_hash: [u8; 32],
    pub model_hash: [u8; 32],
    pub shader_hash: [u8; 32],
}
impl ConsumerEpoch {
    pub fn validate(&self) -> Result<()> {
        self.pyramid.validate()?;
        let working = self.pyramid.working_descriptor();
        let valid = |d: SourceDescriptor| {
            d.extent.width > 0
                && d.extent.height > 0
                && d.extent.width.max(d.extent.height) <= 16384
                && d.extent.pixels() <= 100_000_000
                && d.identity.0 > 0
                && d.identity.1 > 0
        };
        ensure!(
            valid(self.mask)
                && self.mask.element_type == ElementType::U8
                && self.mask.identity.1 == self.pyramid.prepared.key.mask_revision,
            "invalid original skin/body mask identity or layout"
        );
        ensure!(
            self.fields.is_some_and(|d| valid(d)
                && d.extent == working.extent
                && d.element_type == ElementType::F32
                && d.identity.1 == self.pyramid.prepared.key.geometry_revision),
            "missing or invalid real SourceFields dependency"
        );
        ensure!(
            self.amount_bits
                .into_iter()
                .map(f32::from_bits)
                .all(|v| v.is_finite() && (0.0..=100.0).contains(&v))
                && self
                    .amount_bits
                    .into_iter()
                    .map(f32::from_bits)
                    .any(|v| v > 0.01),
            "invalid or inactive moisture amount"
        );
        ensure!(
            self.output_revision > 0
                && self.output_revision != working.identity.1
                && self.device_revision > 0
                && [
                    self.source_hash,
                    self.rules8_current,
                    self.provider_hash,
                    self.model_hash,
                    self.shader_hash
                ]
                .iter()
                .all(|v| *v != [0; 32]),
            "missing consumer provenance"
        );
        Ok(())
    }
    pub fn require(&self, current: &Self) -> Result<()> {
        self.validate()?;
        current.validate()?;
        ensure!(self == current, "stale moisture consumer dependencies");
        Ok(())
    }
    pub fn output_descriptor(&self) -> SourceDescriptor {
        SourceDescriptor {
            identity: (self.pyramid.prepared.key.source_id, self.output_revision),
            encoding: SourceEncoding::GammaSrgb,
            ..self.pyramid.working_descriptor()
        }
    }
}
pub struct ConsumerInputs<'a> {
    pub working: &'a mut dyn VerifiedReader,
    pub mask: &'a mut dyn VerifiedReader,
    pub fields: Option<&'a mut dyn VerifiedReader>,
}
impl ConsumerInputs<'_> {
    pub fn verify(&self, epoch: &ConsumerEpoch) -> Result<()> {
        epoch.validate()?;
        ensure!(
            self.working.descriptor() == epoch.pyramid.working_descriptor(),
            "expected PRE-MOISTURE working; ORIGINAL Regional is not working"
        );
        ensure!(
            self.mask.descriptor() == epoch.mask
                && self.fields.as_ref().map(|r| r.descriptor()) == epoch.fields,
            "mask/SourceFields reader identity changed"
        );
        self.working.verify()?;
        self.mask.verify()?;
        if let Some(r) = &self.fields {
            r.verify()?;
        }
        Ok(())
    }
}
pub(super) fn gather(
    reader: &mut dyn VerifiedReader,
    expected: SourceDescriptor,
    window: SourceWindow,
    bytes_per_pixel: usize,
) -> Result<Vec<u8>> {
    ensure!(
        reader.descriptor() == expected,
        "consumer reader identity changed"
    );
    reader.verify()?;
    window.validate(expected.extent)?;
    let mut bytes = vec![0; usize::try_from(window.extent.pixels())? * bytes_per_pixel];
    reader.read_window(window, &mut bytes)?;
    reader.verify()?;
    ensure!(
        reader.descriptor() == expected,
        "consumer reader changed during gather"
    );
    Ok(bytes)
}
