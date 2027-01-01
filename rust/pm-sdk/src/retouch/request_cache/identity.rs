use super::{CacheWorkTimer, PersistentStageCtx, RequestCachePhase};
use crate::retouch::features::Roi;
use crate::retouch::keys::{uses_blemish_input, uses_body_unify_input, StageQuality};
use crate::retouch::params::{l1_params_for_zones, non_face_l1_params};
use crate::retouch::registry::{
    is_non_face_feature_stage, material_warp_footprint, ExecKind, StageId,
};
use crate::retouch::{View, CORE, HALO};
use crate::{AdjustParams, Session};
use anyhow::Result;
use pm_cache::{hash_canonical_f32_slice, sha256_bytes};
use pm_render_contract::gpu_budget::GpuBudgetCoordinator;

const REQUEST_CACHE_SCHEMA_VER: u32 = 2;
// The same implementation fingerprint guards both displayed frames and
// persisted deltas. A downstream stage can contain any upstream edit.
pub(super) const REQUEST_CACHE_PRODUCER_REV: &str = crate::retouch::effect_pyramid::EFFECT_PRODUCER;
pub(super) const REQUEST_BLOB_KEY_LEN: usize = "retouchreq-".len() + 64;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize)]
#[repr(u8)]
pub(super) enum RetouchQualityClass {
    InteractiveApprox = 0,
    ExactSettledPreview = 1,
    NativeExport = 2,
}

impl RetouchQualityClass {
    #[inline]
    pub(super) const fn is_persistable(self) -> bool {
        matches!(self, Self::ExactSettledPreview)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize)]
#[repr(u8)]
pub(super) enum PayloadKind {
    FeatureDelta512 = 1,
    EndpointRgb = 2,
    TiledBlockRgb = 3,
}

/// Complete domain-and-model identity key protecting persistent `requestCache` from false hits.
#[derive(Clone, Debug, Eq, Hash, PartialEq, serde::Serialize)]
pub(super) struct PersistentRetouchKey {
    pub(super) quality_class: RetouchQualityClass,
    pub(super) source_sha256: [u8; 32],
    pub(super) decoded_base_identity: [u8; 32],
    pub(super) analysis_component_identities: [u8; 32],
    pub(super) l1_identity: [u8; 32],
    pub(super) effective_mask_identity: [u8; 32],
    pub(super) actual_model_sha256: [u8; 32],
    pub(super) external_weights_sha256: Option<[u8; 32]>,
    pub(super) execution_contract: [u8; 32],
    pub(super) upstream_identity: [u8; 32],
    pub(super) roi_manifest_identity: [u8; 32],
    pub(super) payload_kind: PayloadKind,
}

impl PersistentRetouchKey {
    /// Strict contract guard: only `ExactSettledPreview` may touch persistent `requestCache`.
    pub(super) const fn is_persistable(&self) -> bool {
        self.quality_class.is_persistable()
    }

    pub(super) fn canonical_upstream_digest(upstream: &[f32]) -> Result<[u8; 32]> {
        Ok(hash_canonical_f32_slice(upstream)?.0)
    }

    fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(&REQUEST_CACHE_SCHEMA_VER.to_le_bytes());
        let rev_bytes = REQUEST_CACHE_PRODUCER_REV.as_bytes();
        buf.extend_from_slice(&(rev_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(rev_bytes);
        buf.push(self.quality_class as u8);
        buf.extend_from_slice(&self.source_sha256);
        buf.extend_from_slice(&self.decoded_base_identity);
        buf.extend_from_slice(&self.analysis_component_identities);
        buf.extend_from_slice(&self.l1_identity);
        buf.extend_from_slice(&self.effective_mask_identity);
        buf.extend_from_slice(&self.actual_model_sha256);
        match self.external_weights_sha256 {
            Some(ext) => {
                buf.push(1);
                buf.extend_from_slice(&ext);
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&self.execution_contract);
        buf.extend_from_slice(&self.upstream_identity);
        buf.extend_from_slice(&self.roi_manifest_identity);
        buf.push(self.payload_kind as u8);

        sha256_bytes(&buf)
    }

    pub(super) fn blob_key(&self) -> String {
        let hex: String = self.digest().iter().map(|b| format!("{b:02x}")).collect();
        format!("retouchreq-{hex}")
    }
}

/// Full geometric & mask manifest hash for sparse ROI stages (never `roi_idx` alone).
pub(super) fn compute_sparse_roi_manifest_identity(
    rois: &[Roi],
    origin: [u32; 2],
    canvas: (u32, u32),
    edge: usize,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64 + rois.len() * 48);
    buf.extend_from_slice(&origin[0].to_le_bytes());
    buf.extend_from_slice(&origin[1].to_le_bytes());
    buf.extend_from_slice(&canvas.0.to_le_bytes());
    buf.extend_from_slice(&canvas.1.to_le_bytes());
    buf.extend_from_slice(&(edge as u64).to_le_bytes());
    buf.extend_from_slice(&(rois.len() as u64).to_le_bytes());
    for (idx, roi) in rois.iter().enumerate() {
        buf.extend_from_slice(&(idx as u32).to_le_bytes());
        for coord in roi.rect {
            buf.extend_from_slice(&coord.to_le_bytes());
        }
        buf.extend_from_slice(&(roi.slot as u32).to_le_bytes());
        buf.extend_from_slice(&(roi.semantic as u32).to_le_bytes());
        buf.push(u8::from(roi.iris));
        let (mode_tag, mode_arg) = roi.mode.encode_parts();
        buf.push(mode_tag);
        buf.extend_from_slice(&mode_arg.to_le_bytes());
    }
    sha256_bytes(&buf)
}

pub(super) fn compute_preview_endpoint_manifest_identity(
    canvas: (u32, u32),
    need_rect: Option<[u32; 4]>,
    mask_slot: usize,
    coord_space: &str,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&canvas.0.to_le_bytes());
    buf.extend_from_slice(&canvas.1.to_le_bytes());
    buf.extend_from_slice(&(mask_slot as u32).to_le_bytes());
    match need_rect {
        Some(r) => {
            buf.push(1);
            for coord in r {
                buf.extend_from_slice(&coord.to_le_bytes());
            }
        }
        None => buf.push(0),
    }
    buf.extend_from_slice(coord_space.as_bytes());
    sha256_bytes(&buf)
}

pub(super) fn compute_tiled_block_manifest_identity(
    full_w: u32,
    full_h: u32,
    gx: u32,
    gy: u32,
    blk_w: u32,
    blk_h: u32,
    core: u32,
    halo: u32,
) -> [u8; 32] {
    let mut buf = [0u8; 32];
    for (slot, val) in [full_w, full_h, gx, gy, blk_w, blk_h, core, halo]
        .into_iter()
        .enumerate()
    {
        buf[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    sha256_bytes(&buf)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_execution_contract_digest(
    stage_key: &str,
    canvas: (u32, u32),
    full: (u32, u32),
    edge: usize,
    core: u32,
    halo: u32,
    multihead_6ch: bool,
    normalize_multi_roi: bool,
    coord_space: &str,
    ep_id: &str,
    provider_id: &str,
    tiling_mode: &str,
    producer_ver: &str,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(160);
    buf.extend_from_slice(producer_ver.as_bytes());
    buf.push(0);
    buf.extend_from_slice(stage_key.as_bytes());
    buf.push(0);
    buf.extend_from_slice(ep_id.as_bytes());
    buf.push(0);
    buf.extend_from_slice(provider_id.as_bytes());
    buf.push(0);
    buf.extend_from_slice(tiling_mode.as_bytes());
    buf.push(0);
    for val in [canvas.0, canvas.1, full.0, full.1, edge as u32, core, halo] {
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.push(u8::from(multihead_6ch));
    buf.push(u8::from(normalize_multi_roi));
    buf.extend_from_slice(coord_space.as_bytes());
    sha256_bytes(&buf)
}

impl Session {
    pub(super) fn effective_quality_class(
        &self,
        ctx: &PersistentStageCtx<'_>,
    ) -> RetouchQualityClass {
        #[cfg(feature = "wgpu-backend")]
        let private_export = self.retouch.is_private_export();
        #[cfg(not(feature = "wgpu-backend"))]
        let private_export = false;
        if private_export || matches!(ctx.view, View::Full) {
            RetouchQualityClass::NativeExport
        } else if ctx.interactive {
            RetouchQualityClass::InteractiveApprox
        } else {
            RetouchQualityClass::ExactSettledPreview
        }
    }

    fn ensure_source_sha256_for_cache(&self) -> Option<[u8; 32]> {
        if let Some(d) = self.doc.source_sha256 {
            return Some(d);
        }
        let path = self.doc.path.as_deref()?;
        self.cache_hub.source_sha256(path).ok()
    }

    fn decoded_base_identity_digest(&self, profile_amount: f32) -> [u8; 32] {
        let mut buf = Vec::with_capacity(128);
        if let Some(d) = &self.doc.decoded {
            buf.extend_from_slice(&d.width.to_le_bytes());
            buf.extend_from_slice(&d.height.to_le_bytes());
            buf.extend_from_slice(d.format.as_bytes());
            buf.push(u8::from(self.doc.raw_color_meta.is_some()));
            if let Some(wb) = &d.as_shot_wb {
                buf.extend_from_slice(&wb.kelvin.to_le_bytes());
                buf.extend_from_slice(&wb.tint.to_le_bytes());
            }
        }
        if let Some(meta) = &self.doc.raw_color_meta {
            if let Ok(encoded) = serde_json::to_vec(meta) {
                buf.extend_from_slice(&encoded);
            }
        }
        #[cfg(feature = "wgpu-backend")]
        buf.push(u8::from(self.sync.raw_owned.has_source()));
        match self.doc.dcp_content_sha256 {
            Some(d) => {
                buf.push(1);
                buf.extend_from_slice(&d);
            }
            None => buf.push(0),
        }
        match self.sync.active_optical_lut.as_ref() {
            Some(lut) => {
                buf.push(1);
                buf.extend_from_slice(&lut.content_hash().to_le_bytes());
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&profile_amount.to_bits().to_le_bytes());
        sha256_bytes(&buf)
    }

    fn analysis_component_digest(&self) -> Option<[u8; 32]> {
        self.doc
            .analysis
            .as_ref()
            .map(|analysis| self.cache_hub.analysis_component_digest_cached(analysis))
    }

    fn l1_identity_digest(&self, params: &AdjustParams, stage: usize) -> [u8; 32] {
        let mut buf = Vec::with_capacity(256);
        let footprint = material_warp_footprint(stage);
        buf.push(footprint.0);
        let l1 = if is_non_face_feature_stage(stage) {
            buf.push(1);
            non_face_l1_params(params)
        } else {
            buf.push(0);
            l1_params_for_zones(params, footprint)
        };
        if let Ok(encoded) = serde_json::to_vec(&l1) {
            buf.extend_from_slice(&encoded);
        }
        match self.doc.dcp_content_sha256 {
            Some(d) => {
                buf.push(1);
                buf.extend_from_slice(&d);
            }
            None => buf.push(0),
        }
        match self.sync.active_optical_lut.as_ref() {
            Some(lut) => {
                buf.push(1);
                buf.extend_from_slice(&lut.content_hash().to_le_bytes());
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&params.profile_amount.to_bits().to_le_bytes());
        buf.extend_from_slice(&params.active_face.to_bits().to_le_bytes());
        buf.extend_from_slice(&crate::retouch::role_routing::role_policy_key(params).to_le_bytes());
        buf.extend_from_slice(&params.ai_denoise_amount.to_bits().to_le_bytes());
        buf.extend_from_slice(&self.doc.remove_ops_digest);
        sha256_bytes(&buf)
    }

    fn effective_mask_digest(&self, params: &AdjustParams) -> [u8; 32] {
        let mut buf = Vec::with_capacity(72);
        // Protected upstream model inputs now restore the acne and face groups separately.
        buf.push(if params.makeup_protect > 0.5 { 2 } else { 0 });
        buf.extend_from_slice(&params.active_face.to_bits().to_le_bytes());
        buf.extend_from_slice(&crate::retouch::role_routing::role_policy_key(params).to_le_bytes());
        let cm = *self
            .doc
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        buf.extend_from_slice(&cm);
        sha256_bytes(&buf)
    }

    pub(super) fn build_persistent_key(
        &self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        expected_up: &[f32],
        coord_space: &str,
        payload_kind: PayloadKind,
        roi_manifest_identity: [u8; 32],
    ) -> Option<PersistentRetouchKey> {
        let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Key);
        let quality_class = self.effective_quality_class(ctx);
        if !quality_class.is_persistable() {
            return None;
        }
        let dir = ctx.dir?;
        let source_sha256 = self.ensure_source_sha256_for_cache()?;
        let analysis_component_identities = self.analysis_component_digest()?;
        let stage_id = StageId::from_index(stage)?;
        let preset = stage_id.spec().preset;
        let (actual_model_sha256, external_weights_sha256) =
            self.cache_hub.retouch_digests(dir, preset, true).ok()??;
        if self.retouch.last_model_digests[stage]
            .is_some_and(|verified| verified != (actual_model_sha256, external_weights_sha256))
        {
            return None;
        }

        let (edge, multihead_6ch, normalize_multi_roi, tiling_mode) = match stage_id.spec().exec {
            ExecKind::RoiPatch { .. } if stage_id.spec().square_edge().is_none() => return None,
            ExecKind::RoiPatch {
                edge,
                normalize_multi_roi,
            } => (
                edge,
                stage_id == StageId::FaceBlemish,
                normalize_multi_roi,
                "single_pass",
            ),
            ExecKind::TiledFullFrame { .. } => (CORE as usize, false, false, "tiled"),
        };
        let gpu_coord = self.cache_hub.gpu_coordinator();
        let provider_id = gpu_coord.device_key().canonical_uuid_or_key();
        let ep_id = if self.config.backend == crate::config::Backend::Cpu
            || std::env::var_os("PM_AI_CPU").is_some()
        {
            "cpu"
        } else {
            #[cfg(target_os = "macos")]
            {
                "coreml"
            }
            #[cfg(not(target_os = "macos"))]
            {
                "cuda"
            }
        };
        // Distinguish components sharing a preset or a raw inference ROI.
        let stage_key = format!("{}:{}", preset.key(), stage_id.index());
        let execution_contract = compute_execution_contract_digest(
            &stage_key,
            ctx.canvas,
            ctx.full,
            edge,
            CORE,
            HALO,
            multihead_6ch,
            normalize_multi_roi,
            coord_space,
            ep_id,
            &provider_id,
            tiling_mode,
            REQUEST_CACHE_PRODUCER_REV,
        );
        let mut upstream_identity =
            PersistentRetouchKey::canonical_upstream_digest(expected_up).ok()?;
        // Strengths alone cannot detect an upstream model replacement across processes.
        if matches!(
            stage_id,
            StageId::HairPart | StageId::HairGray | StageId::HairStrand | StageId::FaceBlemish | StageId::TeethEdge
                | StageId::GlassesGlare | StageId::BodySkinUnify
        ) {
            for id in stage_id.spec().earlier_dependencies() {
                if ctx.strengths[id.index()] != 0.0 {
                    let digests = self.retouch.last_model_digests[id.index()]?;
                    upstream_identity = sha256_bytes(
                        &serde_json::to_vec(&(upstream_identity, id.index(), digests)).ok()?,
                    );
                }
            }
        }

        // Body-only endpoints can reuse a different facial warp unless their
        // key also carries the face-conditioned body material that they read.
        if uses_body_unify_input(stage, ctx.strengths) {
            let body = StageId::BodySkinUnify.index();
            let cache = match ctx.view {
                View::Region { .. } => self.retouch.region_caches.last(),
                view => self.retouch.caches[view.slot()].as_ref(),
            }?;
            let material = cache.stages[body].as_ref()?;
            if material.quality != StageQuality::Exact {
                return None;
            }
            let key = self.sparse_key(ctx, body, &material.upstream)?;
            upstream_identity = sha256_bytes(&[upstream_identity, key.digest()].concat());
        }

        // Running pixels include the upstream mask and crop, not just its sliders.
        if uses_blemish_input(stage, ctx.strengths)
            && !(stage_id == StageId::EyeDarkCircles && ctx.native_hyq())
            && !(stage_id == StageId::FaceDeoil && ctx.native_qyg())
            && !(stage_id == StageId::EyelidEnhance && ctx.native_eyelid())
            && !(stage_id == StageId::DoubleChin && ctx.native_sxb())
            && !(stage_id == StageId::NeckWrinkles && ctx.native_jw())
            && !ctx.native_wrinkle323(stage_id)
            && !(stage_id == StageId::LipWrinkles && ctx.native_cw())
            && !matches!(
                stage_id,
                StageId::FaceNeutralGrayFlat | StageId::FaceNeutralGrayStereo | StageId::DoubleChinShadow
            )
        {
            let blemish = StageId::FaceBlemish.index();
            let cache = match ctx.view {
                View::Region { .. } => self.retouch.region_caches.last(),
                view => self.retouch.caches[view.slot()].as_ref(),
            }?;
            let material = cache.stages[blemish].as_ref()?;
            if material.quality != StageQuality::Exact {
                return None;
            }
            let key = self.sparse_key(ctx, blemish, &material.upstream)?;
            upstream_identity = sha256_bytes(&[upstream_identity, key.digest()].concat());
        }

        Some(PersistentRetouchKey {
            quality_class,
            source_sha256,
            decoded_base_identity: self.decoded_base_identity_digest(ctx.params.profile_amount),
            analysis_component_identities,
            l1_identity: self.l1_identity_digest(ctx.params, stage),
            effective_mask_identity: self.effective_mask_digest(ctx.params),
            actual_model_sha256,
            external_weights_sha256,
            execution_contract,
            upstream_identity,
            roi_manifest_identity,
            payload_kind,
        })
    }
}
