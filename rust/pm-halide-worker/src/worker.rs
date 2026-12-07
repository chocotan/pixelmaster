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
    bayer: Option<crate::denoise::BayerCache>,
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
    pub fn trim_device_cache(&mut self) -> Result<()> {
        if let Some(source)=self.active.as_mut() {
            source.native.trim_device_cache()?;
        }
        Ok(())
    }
    pub fn load_bayer(&mut self,mapping:ReadOnlyMapping,metadata:pm_render_contract::BayerMetadata,expected:u64)->Result<()> {
        let source=self.active.as_mut().ok_or_else(||anyhow::anyhow!("Bayer load requires a developed original"))?;
        let active=source.mapping.descriptor();let d=mapping.descriptor();
        anyhow::ensure!(active.source_id==d.source_id && active.revision==expected && d.revision==expected,"Bayer source identity/revision is stale");
        anyhow::ensure!(source.encoding==SourceEncoding::LinearSrgb,"Bayer requires a LibRaw linear original");
        anyhow::ensure!([active.width,active.height]==[metadata.crop[2],metadata.crop[3]],"Bayer oriented crop must match developed original extent");
        source.bayer=Some(crate::denoise::BayerCache::build(mapping,metadata)?);Ok(())
    }
    pub fn prepare_bayer(&mut self,t:&pm_render_contract::AiTransaction)->Result<Vec<f32>> {
        self.active.as_mut().and_then(|s|s.bayer.as_mut()).ok_or_else(||anyhow::anyhow!("integer Bayer mapping has not been loaded"))?.prepare(t)
    }
    pub fn finish_bayer(&mut self,t:&pm_render_contract::AiTransaction,prediction:&[f32])->Result<Vec<f32>> {
        self.active.as_mut().and_then(|s|s.bayer.as_mut()).ok_or_else(||anyhow::anyhow!("Bayer cache is absent"))?.finish(t,prediction)
    }
    pub fn discard_bayer(&mut self) {if let Some(b)=self.active.as_mut().and_then(|s|s.bayer.as_mut()) {b.discard();}}
    #[cfg(feature="halide-aot")]
    pub fn publish_bayer(&mut self)->Result<()> {
        let source=self.active.as_mut().ok_or_else(||anyhow::anyhow!("source absent"))?;
        if let Some(b)=source.bayer.as_mut() {b.publish_if_complete(source.native.denoise_handle())?;}Ok(())
    }
    pub fn custom_mask(&mut self,request:&pm_render_contract::CustomMaskRequest)->Result<(SealedMemfd,Option<SealedMemfd>)> {
        request.validate()?;
        let source=self.active.as_mut().ok_or_else(||anyhow::anyhow!("custom mask requires an active source"))?;
        let d=source.mapping.descriptor();
        anyhow::ensure!((d.source_id,d.revision,d.width,d.height)==(request.source_id,request.source_revision,request.source_width,request.source_height),"custom mask source identity/extent is stale");
        let (bank,overlay)=source.native.custom_mask(request)?;
        let bank=SealedMemfd::create("pm-custom-mask-bank",request.bank_descriptor()?,&bank)?;
        let overlay=match (overlay,request.overlay_descriptor()?) {
            (Some(bytes),Some(d))=>Some(SealedMemfd::create("pm-custom-mask-overlay",d,&bytes)?),
            (None,None)=>None,_=>bail!("custom mask overlay output mismatch"),
        };
        Ok((bank,overlay))
    }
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
            bayer: None,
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
        if let Some(b)=source.bayer.as_mut() { b.discard(); }
        source.source_analysis_revision = source_analysis_revision;
        self.counters.source_analysis_builds =
            self.counters.source_analysis_builds.saturating_add(1);
        Ok(())
    }

    pub fn remove_diagnostics(&mut self, op: &pm_render_contract::RemoveDiagnostic, input: Option<&[u8]>) -> Result<Vec<u8>> {
        op.validate()?;
        let source=self.active.as_mut().ok_or_else(|| anyhow::anyhow!("Remove diagnostics have no source"))?;
        let descriptor=source.mapping.descriptor();
        anyhow::ensure!((descriptor.source_id,descriptor.revision)==(op.source_id,op.source_revision), "Remove diagnostic source is stale");
        source.native.remove_diagnostics(op,input)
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

    pub fn source_rgb_statistics(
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
                if descriptor.channels == 2 {
                    source.native.load_warp_field(
                        mapping.as_slice(),
                        descriptor.width,
                        descriptor.height,
                    )?;
                } else {
                    source.native.load_geometry(mapping.as_slice())?;
                }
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

    pub fn render_repaired_ai_region(&mut self, width: u32, height: u32,
        transform: &pm_render_contract::AiTransform) -> Result<Vec<u8>> {
        let source=self.active.as_mut()
            .ok_or_else(|| anyhow::anyhow!("cannot prepare LaMa without a source cache"))?;
        source.native.render_repaired_region(RenderExtent::preview(width,height)?,transform)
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
        parameters.validate()?;
        let hdr=parameters.get(pm_render_contract::render_parameter_index::EXPORT_HDR)==1.0;
        anyhow::ensure!(!hdr || (purpose==RenderPurpose::ExportTile && region.extent.width<=1024 && region.extent.height<=1024),"HDR requires export tiles <=1024");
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
            if hdr {ElementType::F32} else {ElementType::U8},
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
