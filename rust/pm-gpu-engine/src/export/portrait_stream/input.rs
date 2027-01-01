use crate::{
    export::{
        moisture_consumer::{ConsumerEpoch, VerifiedReader},
        portrait_checkpoint::CheckpointEpoch,
        SourceDescriptor, SourceWindow,
    },
    passes::portrait_beauty::statistics::{PortraitStatistics, StatisticsKey},
    uniforms::beauty::BeautyParams,
};
use anyhow::{ensure, Result};
use pm_render_contract::semantics::{LocalToneSemantic, PERSON_SLOTS};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SemanticDescriptor {
    pub extent: RenderExtent,
    pub source_id: u64,
    pub revision: u64,
}
pub(super) const TAP_CHANNELS: [usize; 3] = [
    LocalToneSemantic::FaceSkin as usize,
    LocalToneSemantic::BodySkin as usize,
    LocalToneSemantic::NeckSkin as usize,
];
pub(crate) const TAP_BYTES: usize = PERSON_SLOTS * TAP_CHANNELS.len();

/// Compact S3 gather: face, body and neck per owner. Dense readers can use the adapter below.
pub trait SemanticReader {
    fn descriptor(&self) -> SemanticDescriptor;
    fn verify(&self) -> Result<()>;
    fn read_window(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()>;
    fn read_taps(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()> {
        use pm_render_contract::semantics::{Bank, BANK_STRIDE};
        let mut dense = vec![0; window.extent.pixels() as usize * BANK_STRIDE];
        self.read_window(window, &mut dense)?;
        let bank = Bank::new(&dense, window.extent.width as usize, window.extent.height as usize)
            .ok_or_else(||anyhow::anyhow!("invalid dense semantic window"))?;
        pack_taps(bank, window.extent.width, SourceWindow { origin:[0,0], extent:window.extent }, destination)
    }
}

pub(crate) fn pack_taps(bank: pm_render_contract::semantics::Bank<'_>, width: u32, window: SourceWindow, out: &mut [u8]) -> Result<()> {
    ensure!(out.len()==window.extent.pixels() as usize*TAP_BYTES,"invalid S3 tap destination");
    out.fill(0);
    for (y,row) in out.chunks_exact_mut(window.extent.width as usize*TAP_BYTES).enumerate() {
        let start=(window.origin[1] as usize+y)*width as usize+window.origin[0] as usize;
        for (x,tap) in row.chunks_exact_mut(TAP_BYTES).enumerate() {
            for (owner,channels) in tap.chunks_exact_mut(TAP_CHANNELS.len()).take(bank.slots()).enumerate() {
                let slot=bank.slot(start+x,owner);
                channels.copy_from_slice(&TAP_CHANNELS.map(|channel| slot[channel]));
            }
        }
    }
    Ok(())
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamPins {
    pub source: [u8; 32],
    pub provider: [u8; 32],
    pub model: [u8; 32],
    pub executable: [u8; 32],
    pub assets: [u8; 32],
    pub shader: [u8; 32],
    pub ai_aux: [u8; 32],
    pub tensor: [u8; 32],
    pub upstream_params: [u8; 32],
    pub rules8_current: [u8; 32],
    pub device_revision: u64,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StreamEpoch {
    pub prepared: CheckpointEpoch,
    /// Real already-S2 linear straight-alpha canvas. Never a byte descriptor relabelled F32.
    pub source: SourceDescriptor,
    pub face_body: SourceDescriptor,
    pub hlf_mask: Option<SourceDescriptor>,
    pub fields: SourceDescriptor,
    pub occupancy: SourceDescriptor,
    pub semantics: Option<SemanticDescriptor>,
    pub statistics: StatisticsKey,
    pub pins: StreamPins,
    pub params_bits: [u32; 24],
    pub output_revision: u64,
    /// Required exactly when the production CompositionPlan contains Moisture.
    pub moisture: Option<ConsumerEpoch>,
}
impl StreamEpoch {
    pub(crate) fn composition_revision(prepared_revision: u64, skin_revision: u64) -> u64 {
        crate::graph::node::fingerprint(&(
            prepared_revision,
            skin_revision,
            "S3-moisture-before-hlf-output-f32",
        ))
        .max(1)
    }

    pub fn parameter_bits(p: &BeautyParams) -> [u32; 24] {
        bytemuck::cast(*p)
    }
    pub fn validate(&self) -> Result<()> {
        self.prepared.validate()?;
        self.source.validate()?;
        self.fields.validate()?;
        self.statistics.validate()?;
        let canvas = self.prepared.descriptor(false).extent;
        ensure!(
            self.source.extent == canvas
                && self.source.encoding == SourceEncoding::LinearSrgb
                && self.source.identity.0 == self.prepared.key.source_id,
            "stream expected real S2 linear source/canvas"
        );
        ensure!(
            self.fields.extent == canvas
                && self.fields.element_type == ElementType::F32
                && self.fields.identity.0 == self.prepared.key.source_id
                && self.fields.identity.1 == self.prepared.key.geometry_revision,
            "stream real global SourceFields mismatch"
        );
        for d in [self.face_body, self.occupancy].into_iter().chain(self.hlf_mask) {
            RenderExtent::source(d.extent.width, d.extent.height)?;
            ensure!(
                d.element_type == ElementType::U8
                    && d.identity.0 == self.prepared.key.source_id
                    && d.identity.1 > 0,
                "stream invalid actual mask/occupancy source"
            );
        }
        ensure!(
            if self.prepared.key.repair_revision == 0 {
                self.occupancy.extent
                    == RenderExtent {
                        width: 1,
                        height: 1,
                    }
            } else {
                self.occupancy.identity.1 == self.prepared.key.repair_revision
            },
            "stream repair occupancy revision/empty extent mismatch"
        );
        ensure!(
            self.face_body.identity.1 == self.prepared.key.mask_revision
                && self.output_revision > 0
                && self.output_revision != self.source.identity.1
                && self.pins.device_revision > 0,
            "stream incomplete revisions"
        );
        ensure!(
            self.statistics.source_id == self.prepared.key.source_id
                && self.statistics.source_revision == self.prepared.key.source_revision
                && self.statistics.source_analysis_revision == self.prepared.analysis_revision
                && self.statistics.mask_revision == self.prepared.key.mask_revision,
            "stream stale source-domain statistics"
        );
        if let Some(s) = &self.semantics {
            RenderExtent::source(s.extent.width, s.extent.height)?;
            ensure!(
                s.source_id == self.prepared.key.source_id
                    && s.revision == self.statistics.semantic_revision
                    && s.revision > 0,
                "stream semantic provenance"
            );
        }
        ensure!(
            [
                self.pins.source,
                self.pins.provider,
                self.pins.model,
                self.pins.executable,
                self.pins.assets,
                self.pins.shader,
                self.pins.ai_aux,
                self.pins.tensor,
                self.pins.upstream_params,
                self.pins.rules8_current
            ]
            .iter()
            .all(|p| *p != [0; 32]),
            "stream missing immutable current/provenance pins"
        );
        if let Some(m) = &self.moisture {
            m.validate()?;
            ensure!(
                m.projection == crate::export::moisture_consumer::MaskProjection::SourceFields,
                "production byte Moisture uses SourceFields mask projection"
            );
            self.prepared.require(&m.pyramid.prepared)?;
            ensure!(
                m.mask == self.face_body
                    && m.fields == Some(self.fields)
                    && m.device_revision == self.pins.device_revision
                    && m.source_hash == self.pins.source
                    && m.rules8_current == self.pins.rules8_current
                    && m.provider_hash == self.pins.provider
                    && m.model_hash == self.pins.model
                    && m.shader_hash == self.pins.shader
                    && m.pyramid.upstream_params == self.pins.upstream_params,
                "stream moisture global materials/pins mismatch"
            );
        }
        let params: BeautyParams = bytemuck::cast(self.params_bits);
        params.validate()?;
        Ok(())
    }
    pub fn require(&self, current: &Self) -> Result<()> {
        self.validate()?;
        current.validate()?;
        ensure!(self == current, "stale complete S3 stream dependencies");
        Ok(())
    }
    pub fn output_descriptor(&self) -> SourceDescriptor {
        SourceDescriptor {
            identity: (self.prepared.key.source_id, self.output_revision),
            element_type: ElementType::F32,
            ..self.source
        }
    }
}

pub struct StreamInputs<'a> {
    pub source: &'a mut dyn VerifiedReader,
    pub face_body: &'a mut dyn VerifiedReader,
    pub hlf_mask: Option<&'a mut dyn VerifiedReader>,
    pub fields: &'a mut dyn VerifiedReader,
    pub occupancy: &'a mut dyn VerifiedReader,
    pub semantics: Option<&'a mut dyn SemanticReader>,
    pub statistics: Option<&'a PortraitStatistics>,
}
impl StreamInputs<'_> {
    pub fn verify(&self, epoch: &StreamEpoch) -> Result<()> {
        epoch.validate()?;
        for (reader, expected) in [
            (&*self.source, epoch.source),
            (&*self.face_body, epoch.face_body),
            (&*self.fields, epoch.fields),
            (&*self.occupancy, epoch.occupancy),
        ] {
            ensure!(
                reader.descriptor() == expected,
                "stream reader identity changed"
            );
            reader.verify()?;
        }
        ensure!(
            self.hlf_mask.as_ref().map(|r| r.descriptor()) == epoch.hlf_mask,
            "stream face HLF mask reader changed"
        );
        if let Some(h) = &self.hlf_mask {
            h.verify()?;
        }
        ensure!(
            self.semantics.as_ref().map(|r| r.descriptor()) == epoch.semantics,
            "stream semantic reader changed"
        );
        if let Some(s) = &self.semantics {
            s.verify()?;
        }
        if let Some(s) = self.statistics {
            s.require_key(epoch.statistics)?;
        }
        let p: BeautyParams = bytemuck::cast(epoch.params_bits);
        if [p.unify[0], p.unify[1], p.repair[2]]
            .iter()
            .any(|v| *v > 0.)
        {
            ensure!(
                self.statistics.is_some(),
                "stream missing real original global statistics"
            );
        }
        if p.unify[1] > 0. {
            ensure!(
                self.semantics.is_some(),
                "body unification requires actual global semantic bank"
            );
        }
        Ok(())
    }
}
pub(super) fn gather(
    reader: &mut dyn VerifiedReader,
    window: SourceWindow,
    bpp: usize,
) -> Result<Vec<u8>> {
    reader.verify()?;
    let d = reader.descriptor();
    window.validate(d.extent)?;
    let mut bytes = vec![0; usize::try_from(window.extent.pixels())? * bpp];
    reader.read_window(window, &mut bytes)?;
    reader.verify()?;
    ensure!(reader.descriptor() == d, "stream input changed during IO");
    match d.element_type {
        ElementType::F32 => ensure!(
            bytes
                .chunks_exact(4)
                .all(|v| f32::from_ne_bytes(v.try_into().unwrap()).is_finite()),
            "nonfinite real S2/SourceFields window"
        ),
        ElementType::F16 => ensure!(
            bytes
                .chunks_exact(2)
                .all(
                    |v| half::f16::from_bits(u16::from_ne_bytes(v.try_into().unwrap())).is_finite()
                ),
            "nonfinite real S2 half window"
        ),
        _ => (),
    }
    Ok(bytes)
}
