use crate::runtime::NativeSourceCache;
use anyhow::{bail, Result};
use pm_render_contract::{
    ElementType, MappingDescriptor, MappingRole, ReadOnlyMapping, RenderExtent,
    RenderParameterBlock, RenderPurpose, RenderRegion, RevisionSnapshot, SealedMemfd, SidecarKind,
    SourceEncoding, SourceMetadata,
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheCounters {
    pub source_builds: u64,
    pub source_analysis_builds: u64,
    pub geometry_builds: u64,
    pub mask_builds: u64,
    pub curve_builds: u64,
    pub renders: u64,
}

struct CachedSource {
    mapping: ReadOnlyMapping,
    encoding: SourceEncoding,
    metadata: SourceMetadata,
    source_analysis_revision: u64,
    native: NativeSourceCache,
}

#[derive(Default)]
pub struct CacheManager {
    active: Option<CachedSource>,
    counters: CacheCounters,
}

impl CacheManager {
    pub fn descriptor(&self) -> Option<MappingDescriptor> {
        self.active
            .as_ref()
            .map(|source| source.mapping.descriptor())
    }

    pub fn source_id(&self) -> Option<u64> {
        self.descriptor().map(|descriptor| descriptor.source_id)
    }

    pub fn source_analysis_revision(&self) -> Option<u64> {
        self.active
            .as_ref()
            .map(|source| source.source_analysis_revision)
    }

    pub fn counters(&self) -> CacheCounters {
        self.counters
    }

    pub fn source_contract(&self) -> Option<(SourceEncoding, SourceMetadata)> {
        self.active
            .as_ref()
            .map(|source| (source.encoding, source.metadata))
    }

    pub fn replace_source(
        &mut self,
        mapping: ReadOnlyMapping,
        encoding: SourceEncoding,
        metadata: SourceMetadata,
        source_analysis_revision: u64,
    ) -> Result<()> {
        metadata.validate()?;
        if source_analysis_revision == 0 {
            bail!("source analysis revision must be non-zero");
        }
        let descriptor = mapping.descriptor();
        let native = NativeSourceCache::build(
            mapping.as_slice(),
            descriptor.width,
            descriptor.height,
            encoding,
        )?;
        let replacement = CachedSource {
            mapping,
            encoding,
            metadata,
            source_analysis_revision,
            native,
        };
        self.active = Some(replacement);
        self.counters.source_builds = self.counters.source_builds.saturating_add(1);
        self.counters.source_analysis_builds =
            self.counters.source_analysis_builds.saturating_add(1);
        Ok(())
    }

    pub fn rebuild_source_analysis(
        &mut self,
        source_id: u64,
        source_revision: u64,
        source_analysis_revision: u64,
    ) -> Result<()> {
        let source = self
            .active
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("cannot rebuild analysis without a source cache"))?;
        let descriptor = source.mapping.descriptor();
        if descriptor.source_id != source_id || descriptor.revision != source_revision {
            bail!("source-analysis rebuild belongs to another source revision");
        }
        if source_analysis_revision <= source.source_analysis_revision {
            bail!("source-analysis revision is not newer than the active analysis");
        }
        source.native.rebuild_analysis()?;
        source.source_analysis_revision = source_analysis_revision;
        self.counters.source_analysis_builds =
            self.counters.source_analysis_builds.saturating_add(1);
        Ok(())
    }

    pub fn source_rgb_statistics(
        &mut self,
        source_id: u64,
        source_revision: u64,
        source_analysis_revision: u64,
        region: pm_render_contract::SourceRgbStatisticsRegion,
    ) -> Result<pm_render_contract::SourceRgbStatistics> {
        self.source_rgb_statistics_inner(source_id, source_revision, source_analysis_revision, region)
    }

    pub fn remove(&mut self, op: &pm_render_contract::RemoveOperation, scoring: bool) -> Result<Vec<u8>> {
        let source = self.active.as_mut().ok_or_else(|| anyhow::anyhow!("Remove has no source"))?;
        if source.mapping.descriptor().source_id != op.source_id || source.mapping.descriptor().revision != op.source_revision {
            bail!("Remove source identity is stale");
        }
        let descriptor = source.mapping.descriptor();
        op.validate_source(descriptor.width,descriptor.height)?;
        source.native.remove(op,scoring)
    }

    fn source_rgb_statistics_inner(
        &mut self,
        source_id: u64,
        source_revision: u64,
        source_analysis_revision: u64,
        region: pm_render_contract::SourceRgbStatisticsRegion,
    ) -> Result<pm_render_contract::SourceRgbStatistics> {
        let source = self
            .active
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("cannot analyze RGB without a source cache"))?;
        let descriptor = source.mapping.descriptor();
        if descriptor.source_id != source_id
            || descriptor.revision != source_revision
            || source.source_analysis_revision != source_analysis_revision
        {
            bail!("source RGB statistics request belongs to another source revision");
        }
        let statistics = source.native.rgb_statistics(region)?;
        statistics.validate()?;
        Ok(statistics)
    }

    pub fn load_sidecar(&mut self, kind: SidecarKind, mapping: &ReadOnlyMapping) -> Result<()> {
        let source = self
            .active
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("cannot build a sidecar without a source cache"))?;
        let descriptor = mapping.descriptor();
        match kind {
            SidecarKind::Geometry => {
                source.native.load_geometry(mapping.as_slice())?;
                self.counters.geometry_builds = self.counters.geometry_builds.saturating_add(1);
            }
            SidecarKind::SubjectMask | SidecarKind::LocalTone => {
                source.native.load_local_tone(
                    kind,
                    mapping.as_slice(),
                    descriptor.width,
                    descriptor.height,
                    descriptor.channels,
                )?;
                self.counters.mask_builds = self.counters.mask_builds.saturating_add(1);
            }
            SidecarKind::FaceMask | SidecarKind::BodyMask => {
                source.native.load_render_sidecar(
                    kind,
                    mapping.as_slice(),
                    descriptor.width,
                    descriptor.height,
                    descriptor.channels,
                )?;
                self.counters.mask_builds = self.counters.mask_builds.saturating_add(1);
            }
            SidecarKind::CustomMask => {
                source.native.load_custom_mask(
                    mapping.as_slice(),
                    descriptor.width,
                    descriptor.height,
                    descriptor.channels,
                )?;
                self.counters.mask_builds = self.counters.mask_builds.saturating_add(1);
            }
            SidecarKind::Inpaint => {
                let header =
                    pm_render_contract::validate_inpaint_bundle(descriptor, mapping.as_slice())?;
                let source_descriptor = source.mapping.descriptor();
                if header.source_width != source_descriptor.width
                    || header.source_height != source_descriptor.height
                    || header.source_revision != source_descriptor.revision
                {
                    bail!("inpaint bundle belongs to another source extent or revision");
                }
                source.native.load_inpaint(
                    mapping.as_slice(),
                    descriptor.width,
                    descriptor.height,
                    descriptor.channels,
                    source_descriptor.revision,
                )?;
                self.counters.mask_builds = self.counters.mask_builds.saturating_add(1);
            }
            SidecarKind::Curve
            | SidecarKind::LocalCurve
            | SidecarKind::LocalHsl
            | SidecarKind::ColorEditor => {
                source.native.load_render_sidecar(
                    kind,
                    mapping.as_slice(),
                    descriptor.width,
                    descriptor.height,
                    descriptor.channels,
                )?;
                self.counters.curve_builds = self.counters.curve_builds.saturating_add(1);
            }
            SidecarKind::SourceAnalysis
            | SidecarKind::AiMask
            | SidecarKind::TensorInput
            | SidecarKind::TensorOutput => {}
        }
        Ok(())
    }

    pub fn render_ai_source(&mut self, width: u32, height: u32) -> Result<Vec<u8>> {
        let source = self
            .active
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("cannot prepare AI input without a source cache"))?;
        let extent = RenderExtent::preview(width, height)?;
        source.native.render(extent)
    }

    pub fn render_ai_region(
        &mut self,
        width: u32,
        height: u32,
        transform: &pm_render_contract::AiTransform,
    ) -> Result<Vec<u8>> {
        let source = self
            .active
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("cannot prepare AI region without a source cache"))?;
        let extent = RenderExtent::preview(width, height)?;
        source.native.render_affine(extent, transform)
    }

    pub fn ai_source_proxy(&mut self, maximum_edge: u32) -> Result<(Vec<u8>, u32, u32)> {
        let descriptor = self
            .descriptor()
            .ok_or_else(|| anyhow::anyhow!("cannot prepare AI input without a source cache"))?;
        let scale =
            (maximum_edge as f64 / f64::from(descriptor.width.max(descriptor.height))).min(1.0);
        let width = (f64::from(descriptor.width) * scale).round().max(1.0) as u32;
        let height = (f64::from(descriptor.height) * scale).round().max(1.0) as u32;
        Ok((self.render_ai_source(width, height)?, width, height))
    }

    pub fn render(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
    ) -> Result<SealedMemfd> {
        self.render_adjusted(snapshot, region, purpose, &RenderParameterBlock::default())
    }

    pub fn render_adjusted(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
        parameters: &RenderParameterBlock,
    ) -> Result<SealedMemfd> {
        let source = self
            .active
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("cannot render without a source cache"))?;
        let descriptor = source.mapping.descriptor();
        if descriptor.source_id != snapshot.source_id
            || descriptor.revision != snapshot.source_revision
            || source.source_analysis_revision != snapshot.source_analysis_revision
        {
            bail!("render snapshot does not match the active source cache");
        }
        let frame_descriptor = MappingDescriptor::tight(
            MappingRole::Frame,
            ElementType::U8,
            region.extent.width,
            region.extent.height,
            4,
            snapshot.source_id,
            snapshot.generation,
        )?;
        let frame = SealedMemfd::create_with("pm-halide-u5-frame", frame_descriptor, |rgba| {
            source
                .native
                .render_adjusted_region_into(region, purpose, parameters, rgba)
        })?;
        self.counters.renders = self.counters.renders.saturating_add(1);
        Ok(frame)
    }
}
