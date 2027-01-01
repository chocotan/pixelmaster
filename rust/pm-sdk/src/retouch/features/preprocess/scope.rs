//! Identify a prepared context by source, analysis, effective geometry and canvas.
use super::{PrepareAccess, Session};
use crate::cache_hub::SessionCacheHub;
use crate::retouch::{features::shape_warp_active, preview_extent, PREVIEW_EDGE};
use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_engine::{
    crop::{CropFrame, SourceSize},
    AdjustParams,
};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct PrepareScope {
    source: [u8; 32],
    pub(super) analysis: [u8; 32],
    pub(super) geometry: [u8; 32],
    pub(super) canvas: (u32, u32),
}

impl PrepareScope {
    pub(super) fn new_with_optical(
        hub: &SessionCacheHub,
        source: [u8; 32],
        analysis: &Arc<PhotoAnalysis>,
        params: &AdjustParams,
        optical: Option<&pm_render_contract::OpticalCorrectionLut>,
        canvas: (u32, u32),
    ) -> Result<Self> {
        anyhow::ensure!(
            eligible_size(canvas),
            "preparation requires the internal <=2048px preview canvas"
        );
        let geometry = geometry_digest_with_optical(analysis, params, optical)?;
        Ok(Self {
            source,
            analysis: hub.analysis_component_digest_cached(analysis),
            geometry,
            canvas,
        })
    }
}

fn eligible_size((width, height): (u32, u32)) -> bool {
    (1..=PREVIEW_EDGE).contains(&width) && (1..=PREVIEW_EDGE).contains(&height)
}

fn crop_frame(analysis: &PhotoAnalysis, params: &AdjustParams) -> Result<CropFrame> {
    params
        .crop
        .frame(SourceSize {
            width: analysis.source_width,
            height: analysis.source_height,
        })
        .map_err(anyhow::Error::msg)
}

pub(super) fn internal_preview_canvas(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<(u32, u32)> {
    let (width, height) = crop_frame(analysis, params)?.native_size();
    Ok(preview_extent(width, height))
}

pub(in crate::retouch::features) fn geometry_digest_with_optical(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    optical: Option<&pm_render_contract::OpticalCorrectionLut>,
) -> Result<[u8; 32]> {
    let crop = crop_frame(analysis, params)?;
    let warp = crate::masks::liquify_params_from_adjust(params).as_sig_vec();
    let lens = [params.distortion, params.keystone_v, params.keystone_h];
    anyhow::ensure!(
        warp.iter().chain(&lens).all(|v| v.is_finite()),
        "non-finite semantic warp parameter"
    );
    // Keep the existing Option<i32> cache representation and resolve roles separately.
    let active_face = params.face_selection()?.index().map(|id| id as i32);
    let optical_hash = optical
        .filter(|lut| lut.has_geometry_warp())
        .map(pm_render_contract::OpticalCorrectionLut::content_hash);
    Ok(crate::structured_hash::fast_digest_32(
        "semantic-roi-prepare-v6-s1-geometry",
        6,
        &(
            crop.affine.map(f64::to_bits),
            lens.map(f32::to_bits),
            warp.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            shape_warp_active(params) || optical_hash.is_some(),
            active_face,
            // Context stores both the role policy and its resolved per-person geometry.
            // Changing a filter or manual role must invalidate both, even on the same face.
            crate::retouch::role_routing::role_policy_key(params),
            params.makeup_protect > 0.5,
            crate::retouch::makeup_protect::beard_enabled(params),
            optical_hash,
        ),
    )?)
}

impl Session {
    pub(super) fn retouch_prepare_access(
        &self,
        params: &AdjustParams,
        optical: Option<&pm_render_contract::OpticalCorrectionLut>,
        canvas: (u32, u32),
    ) -> Result<Option<PrepareAccess>> {
        let Some(analysis) = self.doc.analysis.as_ref() else {
            return Ok(None);
        };
        let Some(path) = self.doc.path.as_ref() else {
            return Ok(None);
        };

        if !eligible_size(canvas) || canvas != internal_preview_canvas(analysis, params)? {
            return Ok(None);
        }
        let cancel = self.cancel.clone();
        let stamp = cancel.operation_stamp();
        cancel.check_stamp(&stamp)?;
        let source = match self.doc.source_sha256 {
            Some(source) => source,
            None => self.cache_hub.source_sha256(path)?,
        };
        let scope = PrepareScope::new_with_optical(
            &self.cache_hub,
            source,
            analysis,
            params,
            optical,
            canvas,
        )?;
        let (epoch, expected_epoch) = self.warmup.preprocess_epoch();
        Ok(Some(PrepareAccess {
            cache: Arc::clone(self.cache_hub.retouch_preprocess()),
            scope,
            cancel,
            stamp,
            epoch,
            expected_epoch,
            background_generation: None,
        }))
    }
}
