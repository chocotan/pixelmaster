//! Display-only `effect_pyramid` cache (`256/512/1024/2048px RGBA8 sRGB`).
//!
//! Strictly downstream of a settled preview output: bound to the target photo's complete
//! `final_recipe_digest` and `target_epoch`, persisted in `CachePartition::EffectPyramidAndSnapshots`,
//! and NEVER fed back into AI models, semantic analysis, or L3 color grading.

use super::sync_prebake::{derive_sync_execution_plan, SyncEpochGuard};
use crate::{cache_hub::SessionCacheHub, Recipe, SdkConfig};
use anyhow::{ensure, Result};
use pm_cache::{sha256_bytes, CachePartition, CacheStore, PinLevel, PutBlobRequest};
use pm_engine::Frame;
use serde::{Deserialize, Serialize};

pub const EFFECT_PYRAMID_EDGES: [u32; 4] = [256, 512, 1024, 2048];
const EFFECT_PYRAMID_ROLE: &str = "DisplayEffectPyramidV2";
pub(crate) const EFFECT_PRODUCER: &str = env!("PM_EFFECT_PRODUCER_SHA256");
const MAX_EFFECT_PYRAMID_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct EffectPyramidIdentity {
    pub source_sha256: [u8; 32],
    pub final_recipe_digest: [u8; 32],
    pub analysis_component_digest: [u8; 32],
    pub custom_mask_digest: [u8; 32],
    pub target_epoch: u64,
    pub render_dependency_digest: [u8; 32],
}

impl EffectPyramidIdentity {
    /// Resolve the rendered or stored source only after cheap exclusions and verified model checks.
    pub(crate) fn resolve(
        hub: &SessionCacheHub,
        config: &SdkConfig,
        recipe: &Recipe,
        target_epoch: u64,
        custom_mask_digest: [u8; 32],
        has_auxiliary_state: bool,
        source: impl FnOnce() -> Result<([u8; 32], Option<[u8; 32]>)>,
    ) -> Result<Option<Self>> {
        if has_auxiliary_state || custom_mask_digest != [0; 32] || recipe.params.ai_denoise_amount > 0.0 {
            return Ok(None);
        }
        let Some(render_dependency_digest) = hub.effect_render_dependency_digest(recipe, config, false)? else {
            return Ok(None);
        };
        let (source_sha256, analysis) = source()?;
        if analysis.is_none()
            && derive_sync_execution_plan(
                recipe, recipe.color_match_uses_skin_masks() && config.has_base_analysis_models(),
                false, config.retouch_models_dir.as_deref(),
            ).needs_analysis
        {
            return Ok(None);
        }
        Ok(Some(Self {
            source_sha256,
            final_recipe_digest: SyncEpochGuard::recipe_digest(recipe)?,
            analysis_component_digest: analysis.unwrap_or([0; 32]),
            custom_mask_digest,
            target_epoch,
            render_dependency_digest,
        }))
    }

    pub fn digest_hex(&self) -> String {
        let mut buf = Vec::with_capacity(136);
        buf.extend_from_slice(EFFECT_PYRAMID_ROLE.as_bytes());
        buf.extend_from_slice(&self.source_sha256);
        buf.extend_from_slice(&self.final_recipe_digest);
        buf.extend_from_slice(&self.analysis_component_digest);
        buf.extend_from_slice(&self.custom_mask_digest);
        buf.extend_from_slice(&self.target_epoch.to_le_bytes());
        buf.extend_from_slice(EFFECT_PRODUCER.as_bytes());
        buf.extend_from_slice(&self.render_dependency_digest);
        sha256_bytes(&buf)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    pub fn blob_key(&self, max_edge: u32) -> String {
        format!("effpyr-v2-{}-{max_edge}", self.digest_hex())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct EffectPyramidManifest {
    pub role: String,
    pub producer: String,
    pub render_dependency_digest: [u8; 32],
    pub source_sha256: [u8; 32],
    pub final_recipe_digest: [u8; 32],
    pub analysis_component_digest: [u8; 32],
    pub custom_mask_digest: [u8; 32],
    pub target_epoch: u64,
    pub max_edge: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug)]
pub struct CachedEffectLevel {
    pub max_edge: u32,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

fn downscale_level(frame: &Frame, max_edge: u32) -> Option<(u32, u32, Vec<u8>)> {
    let long = frame.width.max(frame.height);
    if long == 0 || max_edge == 0 || max_edge > long {
        return None;
    }
    if long == max_edge {
        return Some((frame.width, frame.height, frame.rgba.clone()));
    }
    let scale = max_edge as f64 / long as f64;
    let tw = ((frame.width as f64 * scale).round() as u32).max(1);
    let th = ((frame.height as f64 * scale).round() as u32).max(1);
    let owned = Frame {
        width: frame.width,
        height: frame.height,
        rgba: frame.rgba.clone(),
        gpu_ms: frame.gpu_ms,
        mip: frame.mip,
    };
    let fitted = super::fit_frame_to(owned, tw, th);
    Some((fitted.width, fitted.height, fitted.rgba))
}

/// Generate and persist `256/512/1024/2048px` display pyramid levels (never upscaling).
pub fn store_effect_pyramid(
    store: &CacheStore,
    identity: &EffectPyramidIdentity,
    settled_frame: &Frame,
    pin_level: PinLevel,
) -> Result<Vec<u32>> {
    ensure!(
        settled_frame.rgba.len() == (settled_frame.width as usize) * (settled_frame.height as usize) * 4,
        "settled effect_pyramid frame byte mismatch"
    );
    let mut stored = Vec::new();
    for edge in EFFECT_PYRAMID_EDGES {
        let Some((w, h, rgba)) = downscale_level(settled_frame, edge) else {
            continue;
        };
        let manifest = EffectPyramidManifest {
            role: EFFECT_PYRAMID_ROLE.into(),
            producer: EFFECT_PRODUCER.into(),
            render_dependency_digest: identity.render_dependency_digest,
            source_sha256: identity.source_sha256,
            final_recipe_digest: identity.final_recipe_digest,
            analysis_component_digest: identity.analysis_component_digest,
            custom_mask_digest: identity.custom_mask_digest,
            target_epoch: identity.target_epoch,
            max_edge: edge,
            width: w,
            height: h,
        };
        let blob_key = identity.blob_key(edge);
        store.put_blob(PutBlobRequest {
            blob_key: &blob_key,
            partition: CachePartition::EffectPyramidAndSnapshots,
            manifest_bytes: &serde_json::to_vec(&manifest)?,
            payload: &rgba,
            pin_level,
            epoch: identity.target_epoch as i64,
        })?;
        stored.push(edge);
    }
    Ok(stored)
}

/// Load the smallest display pyramid level satisfying `requested_edge` (or highest available).
pub fn load_best_effect_pyramid_level(
    store: &CacheStore,
    identity: &EffectPyramidIdentity,
    requested_edge: u32,
) -> Result<Option<CachedEffectLevel>> {
    let mut ordered: Vec<u32> = EFFECT_PYRAMID_EDGES
        .into_iter()
        .filter(|&e| e >= requested_edge)
        .collect();
    for edge in EFFECT_PYRAMID_EDGES.into_iter().rev() {
        if edge < requested_edge {
            ordered.push(edge);
        }
    }
    for edge in ordered {
        let blob_key = identity.blob_key(edge);
        let Some(blob) = store.get_blob(&blob_key, MAX_EFFECT_PYRAMID_BYTES)? else {
            continue;
        };
        let Ok(manifest) = serde_json::from_slice::<EffectPyramidManifest>(&blob.manifest_bytes) else {
            continue;
        };
        if manifest.role != EFFECT_PYRAMID_ROLE
            || manifest.producer != EFFECT_PRODUCER
            || manifest.render_dependency_digest != identity.render_dependency_digest
            || manifest.max_edge != edge
            || manifest.width.max(manifest.height) != edge
            || manifest.source_sha256 != identity.source_sha256
            || manifest.final_recipe_digest != identity.final_recipe_digest
            || manifest.analysis_component_digest != identity.analysis_component_digest
            || manifest.custom_mask_digest != identity.custom_mask_digest
            || manifest.target_epoch != identity.target_epoch
        {
            continue;
        }
        let expected_bytes = (manifest.width as usize)
            .checked_mul(manifest.height as usize)
            .and_then(|p| p.checked_mul(4))
            .unwrap_or(0);
        if blob.payload.len() == expected_bytes {
            return Ok(Some(CachedEffectLevel {
                max_edge: manifest.max_edge,
                width: manifest.width,
                height: manifest.height,
                rgba8: blob.payload,
            }));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effect_pyramid_stores_no_upscale_and_rejects_stale_epoch_or_recipe() {
        let dir = std::env::temp_dir().join(format!("pm-sdk-effpyr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = CacheStore::open(&dir).unwrap();

        let id = EffectPyramidIdentity {
            source_sha256: [3; 32],
            final_recipe_digest: [4; 32],
            analysis_component_digest: [5; 32],
            custom_mask_digest: [6; 32],
            target_epoch: 11,
            render_dependency_digest: [7; 32],
        };
        let frame = Frame {
            width: 1024,
            height: 768,
            rgba: vec![180; 1024 * 768 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        let stored = store_effect_pyramid(&store, &id, &frame, PinLevel::SoftBatch).unwrap();
        assert_eq!(stored, vec![256, 512, 1024], "2048 must not upscale 1024px settled frame");

        let hit = load_best_effect_pyramid_level(&store, &id, 500)
            .unwrap()
            .expect("hit 512 level");
        assert_eq!(hit.max_edge, 512);
        assert_eq!((hit.width, hit.height), (512, 384));

        // Epoch / recipe change invalidates cleanly.
        let mut stale_epoch = id.clone();
        stale_epoch.target_epoch = 12;
        assert!(load_best_effect_pyramid_level(&store, &stale_epoch, 512).unwrap().is_none());

        let mut stale_recipe = id.clone();
        stale_recipe.final_recipe_digest[0] ^= 1;
        assert!(load_best_effect_pyramid_level(&store, &stale_recipe, 512).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
