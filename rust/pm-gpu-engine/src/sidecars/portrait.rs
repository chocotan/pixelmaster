//! One source-owned portrait producer shared by S3/S4/S6.
use super::{
    masks::{reclaim_committed, reclaim_plan, upload_candidates, MaskSlot},
    portrait_pose, SidecarStore,
};
use crate::{
    aux::local_controls::{MaskMetadata, PackedMask},
    graph::node::fingerprint,
    passes::{beauty_makeup::FacePose, s0_source_pyramid::SourcePyramid},
    texture_pool::TexturePool,
    uniforms::skin::ActiveFace,
    GpuContext, Inner, WgpuRenderEngine,
};
use anyhow::{anyhow, ensure, Result};
use pm_render_contract::eye_material::EyelightBank;
use pm_render_contract::eye_highlight::EyeHighlightBank;
use pm_render_contract::SkinTextureBank;
use pm_render_contract::semantics::{FaceHlfRegion, HlfRegionKind, PERSON_SLOTS};
mod analysis;
mod beauty;
pub(crate) use beauty::BeautyFrame;
pub(crate) use analysis::resolve_selected_slot_mask;
use analysis::{Analysis, SourceMip};
#[cfg(test)]
mod tests;
pub(super) struct HlfSidecar {
    pub metadata: MaskMetadata,
    pub host: std::sync::Arc<[u8]>,
    pub regions: std::sync::Arc<[FaceHlfRegion]>,
    pub revision: u64,
    /// Mask is a vertically stacked Face (top) + Body (bottom) atlas and Body HLF is ROI-planned.
    pub body_planned: bool,
}
#[derive(Default)]
pub(super) struct PortraitStore {
    face: Option<MaskSlot>,
    /// Additional one-channel coverage consumed only by the S3 face mask.
    face_skin_exclusion: Option<std::sync::Arc<[u8]>>,
    skin_texture: Option<std::sync::Arc<SkinTextureBank>>,
    has_skin: bool,
    has_coverage: bool,
    pub(super) active_face: ActiveFace,
    pub(super) revision: u64,
    pub(super) hlf: Option<HlfSidecar>,
    pub(super) hlf_revision: u64,
    pub(super) analysis: Option<Analysis>,
    source_mip: Option<SourceMip>,
    beauty: beauty::BeautyStore,
}
/// Owns cloned handles, never regenerated mask bytes. Source/selection/statistics share a key.
pub(crate) struct PortraitFrame {
    face: wgpu::Buffer,
    face_metadata: MaskMetadata,
    semantics: Option<(wgpu::Buffer, MaskMetadata, u64)>,
    pub active_face: ActiveFace,
    pub statistics_key: crate::passes::portrait_beauty::statistics::StatisticsKey,
    pub beauty_statistics: Option<std::sync::Arc<crate::passes::portrait_beauty::statistics::PortraitStatistics>>,
    pub mask_revision: u64,
    pub poses: Option<[FacePose; PERSON_SLOTS]>,
    pub eyelight: Option<std::sync::Arc<EyelightBank>>,
    pub eye_highlight: Option<std::sync::Arc<EyeHighlightBank>>,
    pub skin_texture: Option<std::sync::Arc<SkinTextureBank>>,
    pub selected_slot_mask: u64,
    pub version: u64,
    pub has_skin: bool,
    pub has_coverage: bool,
}
impl PortraitFrame {
    pub(crate) fn has_beauty_coverage(&self) -> bool {
        self.has_coverage || self.skin_texture.as_ref().is_some_and(|bank| {
            !bank.faces.is_empty() || bank.global_grid.is_some()
        })
    }
    pub fn masks(&self) -> (PackedMask<'_>, Option<PackedMask<'_>>) {
        let packed = |buffer, metadata: MaskMetadata| PackedMask {
            buffer,
            metadata,
            byte_len: metadata.byte_len().expect("validated portrait mask"),
        };
        (
            packed(&self.face, self.face_metadata),
            self.semantics.as_ref().map(|(buffer, metadata, byte_len)| PackedMask {
                buffer, metadata: *metadata, byte_len: *byte_len,
            }),
        )
    }
}
pub(super) struct PortraitCache {
    analysis: Option<Analysis>,
    source_mip: Option<SourceMip>,
    beauty: beauty::BeautyStore,
}
impl PortraitCache {
    pub(super) fn bytes(&self) -> u64 { self.beauty.bytes() }
    pub(super) fn analysis_keys(&self) -> (Option<u64>, Option<crate::passes::portrait_beauty::statistics::StatisticsKey>) {
        (self.analysis.as_ref().map(|a| a.key), self.analysis.as_ref().map(|a| a.statistics_key))
    }
}
impl PortraitStore {
    pub(super) fn take_cache(&mut self) -> PortraitCache {
        PortraitCache { analysis: self.analysis.take(), source_mip: self.source_mip.take(), beauty: self.beauty.take_cache() }
    }
    pub(super) fn restore_cache(&mut self, saved: PortraitCache) {
        self.analysis = saved.analysis;
        self.source_mip = saved.source_mip;
        self.beauty.restore_cache(saved.beauty);
    }
    pub(super) fn pending_mask_bytes(&self) -> u64 {
        self.face.as_ref().map_or(0, MaskSlot::pending_bytes)
    }
    pub(super) fn bytes(&self) -> u64 {
        self.face.as_ref().map_or(0, MaskSlot::bytes) + self.beauty.bytes()
    }
    pub(super) fn trim(&mut self) {
        self.beauty.trim();
        if let Some(face) = &mut self.face {
            face.gpu = None;
        }
    }
}
/// RAW analysis is lazy. Only an accepted source invalidates the previous cache.
pub(crate) struct PreparedRawAnalysis;
impl SidecarStore {
    pub(crate) fn face_skin_exclusion(&self) -> Option<std::sync::Arc<[u8]>> {
        self.portrait.face_skin_exclusion.clone()
    }
    pub(crate) fn export_mask_banks(&self) -> (Option<(MaskMetadata, std::sync::Arc<[u8]>)>, (MaskMetadata, std::sync::Arc<[u8]>)) {
        (self.portrait.face.as_ref().map(|m| (m.metadata, m.host.clone())),
            (self.ai.metadata, self.ai.host.clone()))
    }
    pub(crate) fn export_hlf_materials(
        &self,
    ) -> Option<(MaskMetadata, std::sync::Arc<[u8]>, std::sync::Arc<[FaceHlfRegion]>, u64, bool)> {
        self.portrait
            .hlf
            .as_ref()
            .map(|h| (h.metadata, h.host.clone(), h.regions.clone(), h.revision, h.body_planned))
    }
    /// `true` when the published HLF sidecar carries per-person Body ROI planes.
    pub(crate) fn hlf_body_planned(&self) -> bool {
        self.portrait.hlf.as_ref().is_some_and(|h| h.body_planned)
    }
    pub(crate) fn export_skin_texture(&self) -> Option<std::sync::Arc<SkinTextureBank>> {
        self.portrait.skin_texture.clone()
    }
    pub(crate) fn export_eyelight(&self) -> Option<std::sync::Arc<EyelightBank>> {
        self.eyelight.clone()
    }
    pub(crate) fn export_eye_highlight(&self) -> Option<std::sync::Arc<EyeHighlightBank>> {
        self.eye_highlight.clone()
    }
    pub(crate) fn face_hlf_regions(&self) -> Option<&[FaceHlfRegion]> {
        self.portrait.hlf.as_ref().map(|h| h.regions.as_ref())
    }
    pub(crate) fn export_extra_host_bytes(&self,source:&SourcePyramid)->u64 {
        let analysis=if source.is_f32()&&source.retained_host_bytes()>0 {0}else{
            self.portrait.source_mip.as_ref().map_or(0,|m|m.retained_host_bytes())};
        let warp=self.warp.slot.content().map_or(0,|w|match w {
            crate::passes::warp_build::WarpContent::Dense(w)=>w.required_bytes(),
            crate::passes::warp_build::WarpContent::FaceSurgery { plan, xy } => {
                let layers = plan.before.iter().chain(&plan.after).map(|v| v.capacity() as u64 * 4).sum::<u64>();
                let meshes = plan.meshes.iter().map(|m| {
                    (m.source.capacity() + m.destination.capacity()) as u64 * 8
                        + m.indices.capacity() as u64 * 2
                }).sum::<u64>();
                std::mem::size_of_val(plan.as_ref()) as u64
                    + plan.meshes.capacity() as u64 * std::mem::size_of::<pm_render_contract::geometry::FaceSurgeryMesh>() as u64
                    + layers + meshes + xy.len() as u64 * 4
            }
            crate::passes::warp_build::WarpContent::Anchors(a)=>a.rows().len()as u64*16});
        let regions = std::mem::size_of_val(self.warp.slot.subject_regions().cells()) as u64;
        analysis+warp+regions+self.person.retained_host_bytes()+self.color.retained_host_bytes()
            +self.optical.retained_host_bytes()+self.relight.retained_host_bytes()
            +self.custom_rasters.retained_host_bytes()
            +self.portrait.skin_texture.as_ref().map_or(0, |bank| bank.bytes())
            +self.portrait.face_skin_exclusion.as_ref().map_or(0, |m| m.len() as u64)
            +self.portrait.hlf.as_ref().map_or(0,|h|h.host.len() as u64)
            +self.custom.as_ref().map_or(0,|c|c.retained_host_bytes(&source.host))
            +self.repair.automatic.iter().map(|(_,p,_)|p.len()as u64).sum::<u64>()
    }
    pub(crate) fn export_person_host_bytes(&self)->u64 {self.person.current_host_bytes(&self.warp.slot)}
    pub(crate) fn raw_publication_revision(&self)->u64 {
        fingerprint(&(self.revision(),self.portrait.revision,self.portrait.skin_texture.as_ref().map(|b| b.revision),self.warp.slot.revision(),
            self.optical.revision(),self.repair.revision(),self.repair.strength.to_bits()))
    }
    pub(crate) fn prepare_raw_analysis(&mut self, _source:&SourcePyramid)->Result<PreparedRawAnalysis> {
        // Defer portrait statistics/pose recomputation until a frame actually activates S3/S4/S6
        // (`SidecarStore::portrait`), avoiding 13-29ms CPU stalls on pure RAW denoise/reset replays.
        Ok(PreparedRawAnalysis)
    }
    pub(crate) fn accept_raw_analysis(&mut self, _: PreparedRawAnalysis) {
        self.portrait.analysis = None;
        self.portrait.source_mip = None;
    }
    #[allow(clippy::too_many_arguments)]
    pub fn replace_face(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        cache: &mut crate::graph::cache::NodeHashCache,
        metadata: MaskMetadata,
        rgba: &[u8],
        active_face: ActiveFace,
        exclusion: Option<&[u8]>,
    ) -> Result<()> {
        ensure!(
            self.source.is_some(),
            "portrait masks require a loaded source"
        );
        ensure!(
            metadata.channels == 4,
            "portrait mask requires RGBA skin/protection/body/underEye"
        );
        ensure!(
            !matches!(active_face, ActiveFace::Index(i) if i >= PERSON_SLOTS as u32),
            "activeFace index outside person slot range"
        );
        let revision = super::publisher::next_revision(self.portrait.revision, "portrait")?;
        let mut face = MaskSlot::candidate(metadata, rgba, false)?;
        ensure!(exclusion.is_none_or(|m| m.len() == face.host.len() / 4),
            "S3 face skin exclusion must match the selected face mask extent");
        let old = self.gpu_bytes();
        let required = face.upload_bytes(ctx)?;
        let reclaim = reclaim_plan(pool, Some(cache), old,
            required + self.pending_mask_bytes() - self.portrait.pending_mask_bytes())?;
        let has_skin = face.host.chunks_exact(4).any(|p| p[0].max(p[2]) > 0 && p[1] < 255);
        let has_coverage = face.host.iter().any(|v| *v > 0);
        if reclaim == 0 {
            face.gpu = Some(upload_candidates(ctx, pool, old, &[&face])?.remove(0));
        } else {
            ctx.check()?;
            ctx.check_cancellation()?;
        }
        super::publisher::settle(pool, old, self.portrait.bytes(), face.bytes())?;
        let hlf_revision = self.portrait.hlf_revision;
        self.portrait = PortraitStore {
            face: Some(face),
            face_skin_exclusion: exclusion.map(std::sync::Arc::from),
            skin_texture: None,
            has_skin,
            has_coverage,
            active_face,
            revision,
            hlf: None,
            hlf_revision,
            analysis: None,
            source_mip: self.portrait.source_mip.take(),
            beauty: Default::default(),
        };
        reclaim_committed(Some(cache), pool, reclaim);
        Ok(())
    }
    pub fn replace_hlf(
        &mut self,
        pool: &mut TexturePool,
        metadata: MaskMetadata,
        rgba: &[u8],
        regions: &[FaceHlfRegion],
        body_planned: bool,
    ) -> Result<()> {
        ensure!(
            self.source.is_some(),
            "face HLF masks require a loaded source"
        );
        ensure!(
            metadata.channels == 4 && metadata.byte_len()? == rgba.len() as u64,
            "face HLF mask requires RGBA8 pure_face/state318/owner bytes"
        );
        ensure!(
            !body_planned || metadata.height % 2 == 0,
            "Face+Body HLF atlas requires an even height (top face plane, bottom body plane)"
        );
        let per_kind = |kind| regions.iter().filter(|r| r.kind == kind).count();
        ensure!(
            per_kind(HlfRegionKind::Face) <= PERSON_SLOTS
                && per_kind(HlfRegionKind::Body) <= PERSON_SLOTS
                && regions.iter().all(FaceHlfRegion::is_valid)
                && (body_planned || per_kind(HlfRegionKind::Body) == 0),
            "HLF regions exceed slot limit, contain invalid coordinates, or Body regions lack a body plane"
        );
        let revision = super::publisher::next_revision(self.portrait.hlf_revision, "face HLF")?;
        // The public atlas reserves A. Only the internal face plane stores the
        // removed coverage there, so HLF can measure the original skin mean.
        let mut host = std::sync::Arc::<[u8]>::from(rgba);
        if body_planned {
            let face_bytes = rgba.len() / 2;
            let face = &mut std::sync::Arc::get_mut(&mut host).unwrap()[..face_bytes];
            if let Some(exclusion) = self.portrait.face_skin_exclusion.as_deref() {
                ensure!(exclusion.len() == face_bytes / 4
                    && self.portrait.face.as_ref().is_some_and(|f| f.metadata.width == metadata.width),
                    "HLF face exclusion extent mismatch");
                pm_render_contract::semantics::attenuate_face_skin(face, exclusion);
            }
            for (dst, src) in face.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
                dst[3] = src[0] - dst[0];
            }
        }
        let replaced = self.portrait.beauty.hlf_mask.as_ref().map_or(0, |(_, t)| {
            u64::from(t.width()) * u64::from(t.height()) * 4
        });
        super::publisher::settle(pool, self.gpu_bytes(), replaced, 0)?;
        self.portrait.hlf_revision = revision;
        self.portrait.beauty.hlf_mask = None;
        self.portrait.hlf = Some(HlfSidecar {
            metadata,
            host,
            regions: std::sync::Arc::from(regions),
            revision,
            body_planned,
        });
        Ok(())
    }
    pub fn portrait(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: &SourcePyramid,
        active_face: ActiveFace,
    ) -> Result<Option<PortraitFrame>> {
        ensure!(
            self.source == Some(source.identity),
            "portrait inputs belong to another source revision"
        );
        if self.portrait.face.is_none() {
            return Ok(None);
        }
        ensure!(self.portrait.active_face == active_face, "portrait face mask activeFace differs from requested selection; republish selected mask");
        let analysis = self
            .portrait
            .analyze(source, &self.ai, self.ai_revision, active_face)?;
        let need_face = self.portrait.face.as_ref().unwrap().gpu.is_none();
        let need_ai = self.ai.metadata.is_semantic() && self.ai.gpu.is_none();
        let slots: Vec<_> = need_face
            .then(|| self.portrait.face.as_ref().unwrap())
            .into_iter()
            .chain(need_ai.then_some(&self.ai))
            .collect();
        if !slots.is_empty() {
            let mut uploaded = upload_candidates(ctx, pool, self.gpu_bytes(), &slots)?.into_iter();
            if need_face {
                self.portrait.face.as_mut().unwrap().gpu = uploaded.next();
            }
            if need_ai {
                self.ai.gpu = uploaded.next();
            }
        }
        let face = self.portrait.face.as_ref().unwrap();
        let has_skin = self.portrait.has_skin;
        let has_coverage = self.portrait.has_coverage;
        Ok(Some(PortraitFrame {
            face: face.packed().buffer.clone(),
            face_metadata: face.metadata,
            semantics: self.ai.metadata.is_semantic().then(|| {
                (self.ai.packed().buffer.clone(), self.ai.metadata, self.ai.host.len() as u64)
            }),
            active_face,
            statistics_key: analysis.statistics_key,
            beauty_statistics: analysis.beauty_statistics,
            mask_revision: self.portrait.revision,
            poses: analysis.poses,
            eyelight: self.eyelight.clone(),
            eye_highlight: self.eye_highlight.clone(),
            skin_texture: self.export_skin_texture(),
            selected_slot_mask: analysis.selected_slot_mask,
            version: analysis.key,
            has_skin,
            has_coverage,
        }))
    }
}
impl WgpuRenderEngine {
    /// The legacy RGBA setter publishes all-face coverage. Selected-face callers must attach its provenance explicitly.
    pub fn set_face_mask_rgba(&self, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
        self.set_selected_face_mask_rgba(width, height, rgba, ActiveFace::All)
    }
    pub fn set_selected_face_mask_rgba(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        active_face: ActiveFace,
    ) -> Result<()> {
        self.set_selected_face_mask_with_exclusion(width, height, rgba, active_face, None)
    }
    pub fn set_selected_face_mask_with_exclusion(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        active_face: ActiveFace,
        exclusion: Option<&[u8]>,
    ) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, graph, .. } = &mut *inner;
        sidecars.replace_face(
            &self.context,
            pool,
            &mut graph.cache,
            MaskMetadata {
                width,
                height,
                channels: 4,
            },
            rgba,
            active_face,
            exclusion,
        )?;
        Ok(())
    }
    /// Publish only complete source-domain snapshots. A new face analysis clears the previous bank.
    pub fn set_skin_texture_bank(&self, bank: Option<&SkinTextureBank>) -> Result<()> {
        self.context.check()?;
        if let Some(bank) = bank {
            bank.validate().map_err(anyhow::Error::msg)?;
        }
        let candidate = bank.cloned().map(std::sync::Arc::new);
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        if let Some(bank) = &candidate {
            let source = inner.source.as_ref().ok_or_else(|| anyhow!("skin texture requires a loaded source"))?;
            ensure!(bank.full_extent == [source.width, source.height], "skin texture source extent mismatch");
            ensure!(inner.sidecars.portrait.face.is_some(), "publish face analysis before skin texture");
        }
        inner.sidecars.portrait.skin_texture = candidate;
        Ok(())
    }
    pub fn set_eyelight_bank(&self, bank: Option<&EyelightBank>) -> Result<()> {
        self.context.check()?;
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        ensure!(inner.sidecars.source.is_some(), "eyelight requires a loaded source");
        inner.sidecars.eyelight = bank.filter(|b| !b.is_empty()).cloned().map(std::sync::Arc::new);
        Ok(())
    }
    /// Source-owned per-eye catchlight masks; `None` clears them (eye_bright then skips catchlights).
    pub fn set_eye_highlight_bank(&self, bank: Option<&EyeHighlightBank>) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        ensure!(inner.sidecars.source.is_some(), "eye highlight masks require a loaded source");
        inner.sidecars.eye_highlight = bank.filter(|b| !b.is_empty()).map(|b| std::sync::Arc::new(b.clone()));
        Ok(())
    }
    pub fn set_face_hlf_data(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        regions: &[FaceHlfRegion],
    ) -> Result<()> {
        self.set_hlf_data(width, height, rgba, regions, false)
    }
    /// Publish per-person HLF masks. With `body_planned`, `rgba` is a vertically stacked atlas of
    /// `height = 2 * plane_height`: top plane Face (`R` pure face, `G` state318, `B` owner), bottom plane Body.
    pub fn set_hlf_data(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
        regions: &[FaceHlfRegion],
        body_planned: bool,
    ) -> Result<()> {
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        let Inner { sidecars, pool, .. } = &mut *inner;
        sidecars.replace_hlf(
            pool,
            MaskMetadata {
                width,
                height,
                channels: 4,
            },
            rgba,
            regions,
            body_planned,
        )
    }
}
