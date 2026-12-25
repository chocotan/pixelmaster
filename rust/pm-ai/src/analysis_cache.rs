//! Persistent on-disk cache for `PhotoAnalysis`, shared by every frontend.
//!
//! Both check length, content, model set and revision. Only loose files bind path and mtime.

mod codec;
mod identity;
#[cfg(test)]
mod tests;

use crate::analyzer::{PhotoAnalysis, MODEL_REVISION};
use codec::{decode_from_reader, write_encoded, Identity};
pub(crate) use codec::{read_fine_masks, write_fine_masks};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

pub use identity::{
    cache_file_in, modelset_file_stamps, modelset_file_stamps_for_scope, modelset_key,
    modelset_key_for_scope, modelset_key_with_file_hashes,
    modelset_key_with_file_hashes_for_scope, store_blob_key, AnalysisCacheKey, MODELSET_SALT,
};

const CACHE_MAGIC: &[u8; 8] = b"PMAIC12\0";
const MAX_BLOB_BYTES: usize = 512 * 1024 * 1024;

/// An empty bank can represent a successful no-person result, but cannot
/// satisfy a consumer that requires non-empty local masks.
pub fn has_usable_masks(analysis: &PhotoAnalysis) -> bool {
    let pixels = (analysis.proxy_width as usize).checked_mul(analysis.proxy_height as usize);
    let usable = |mask: Option<&[u8]>, channels: usize| {
        mask.is_some_and(|bytes| {
            pixels.and_then(|n| n.checked_mul(channels)) == Some(bytes.len())
                && bytes.iter().any(|&value| value != 0)
        })
    };
    analysis.bank().is_some_and(|b| b.has_coverage())
        || usable(analysis.face_mask_rgba.as_deref(), 4)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisComponent {
    DetectorsAndLandmarks,
    FaceAndSkinMasks,
    LocalToneBank,
    FaceFlows,
    BodyShapingMaterials,
}

#[derive(Clone, Debug, Default)]
pub struct AnalysisRequirements {
    pub components: Vec<AnalysisComponent>,
}

/// Verify that `analysis` contains every component required by active consumers
/// before allowing `AnalysisReady` transition (`Q2.4`).
pub fn photo_analysis_covers(analysis: &PhotoAnalysis, req: &AnalysisRequirements) -> bool {
    if analysis.context.model != MODEL_REVISION {
        return false;
    }
    for comp in &req.components {
        let ok = match comp {
            AnalysisComponent::DetectorsAndLandmarks => true,
            AnalysisComponent::FaceAndSkinMasks => analysis.face_mask_rgba.is_some(),
            AnalysisComponent::LocalToneBank => analysis.local_tone_bank.is_some(),
            AnalysisComponent::FaceFlows => {
                analysis.context.faces.is_empty()
                    || !analysis.face_flows.is_empty()
                    || !analysis.face_smooth_flows.is_empty()
            }
            AnalysisComponent::BodyShapingMaterials => {
                analysis.context.poses.is_empty()
                    || analysis.body_shaping_materials.len() == analysis.context.poses.len()
            }
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Load the cached analysis for `key`, or `None` when it is absent, stale,
/// truncated or fails any structural check.
pub fn read(key: &AnalysisCacheKey) -> Option<PhotoAnalysis> {
    read_file(key, &key.path()?)
}

pub fn read_in(key: &AnalysisCacheKey, root: &Path) -> Option<PhotoAnalysis> {
    read_file(key, &cache_file_in(key, root))
}

fn read_file(key: &AnalysisCacheKey, path: &Path) -> Option<PhotoAnalysis> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    decode_from_reader(key, &mut reader, Identity::File)
}

/// Persist `analysis` under `key` atomically (temporary file + rename).
pub fn write(key: &AnalysisCacheKey, analysis: &PhotoAnalysis) {
    if let Some(file) = key.path() {
        write_file(key, analysis, &file);
    }
}

pub fn write_in(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, root: &Path) {
    write_file(key, analysis, &cache_file_in(key, root));
}

fn write_file(key: &AnalysisCacheKey, analysis: &PhotoAnalysis, file: &Path) {
    if let Some(parent) = file.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let sequence = NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temporary = file.with_extension(format!("{}.{sequence}.tmp", std::process::id()));
    let write_result = (|| -> std::io::Result<()> {
        let mut out = BufWriter::new(
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?,
        );
        write_encoded(key, analysis, &mut out)?;
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        std::fs::rename(&temporary, file)
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temporary);
        eprintln!("[pm-ai] analysis cache write failed: {error}");
    }
}

/// Store `PhotoAnalysis` (`PMAIC12\0`) inside unified `pm_cache::CacheStore` under the 6 GiB `BaseCache` partition.
pub fn write_to_store(
    store: &pm_cache::CacheStore,
    key: &AnalysisCacheKey,
    analysis: &PhotoAnalysis,
    pin: pm_cache::PinLevel,
) -> anyhow::Result<()> {
    publish_to_store(store, key, analysis, pin, 0)
}

pub fn publish_to_store(
    store: &pm_cache::CacheStore,
    key: &AnalysisCacheKey,
    analysis: &PhotoAnalysis,
    pin: pm_cache::PinLevel,
    generation: u64,
) -> anyhow::Result<()> {
    anyhow::ensure!(analysis.previews().flatten().all(|preview| {
        preview.is_empty() || codec::valid_preview(preview)
    }), "invalid analysis preview");
    let mut encoded = Vec::new();
    let content_key = AnalysisCacheKey {
        path: Default::default(),
        photo_meta: (0, key.photo_meta.1),
        ..key.clone()
    };
    write_encoded(&content_key, analysis, &mut encoded)?;
    let manifest = serde_json::json!({
        "magic": "PMAIC12",
        "owner_capacity": pm_render_contract::semantics::PERSON_SLOTS,
        "bank_layout": analysis.bank().map(|b| b.channels()),
        "model_rev": MODEL_REVISION,
        "source_w": analysis.source_width,
        "source_h": analysis.source_height,
        "proxy_w": analysis.proxy_width,
        "proxy_h": analysis.proxy_height,
        "person_count": analysis.person_count,
    });
    let request = pm_cache::PutBlobRequest {
        blob_key: &store_blob_key(key),
        partition: pm_cache::CachePartition::BaseCache,
        manifest_bytes: &serde_json::to_vec(&manifest)?,
        payload: &encoded,
        pin_level: pin,
        epoch: i64::try_from(generation)?.checked_add(1).ok_or_else(|| anyhow::anyhow!("analysis epoch exhausted"))?,
    };
    store.put_analysis_if_missing(request, &key.photo_sha256, generation, MAX_BLOB_BYTES as u64, |bytes| {
        decode_from_reader(key, &mut std::io::Cursor::new(bytes), Identity::Content).is_some_and(|other| {
            other.source_width == analysis.source_width && other.source_height == analysis.source_height
                && other.proxy_width == analysis.proxy_width && other.proxy_height == analysis.proxy_height
                && (analysis.local_tone_bank.is_none() || other.local_tone_bank.is_some())
                && (analysis.face_mask_rgba.is_none() || other.face_mask_rgba.is_some())
                && analysis.fine_masks.iter().zip(other.fine_masks.iter()).all(|(a, b)| a.is_none() || b.is_some())
                && (!has_usable_masks(analysis) || has_usable_masks(&other))
        })
    })?;
    Ok(())
}

pub fn read_from_store(store: &pm_cache::CacheStore, key: &AnalysisCacheKey) -> Option<PhotoAnalysis> {
    let decoded = store
        .get_blob(&store_blob_key(key), MAX_BLOB_BYTES as u64)
        .ok()??;
    let mut cursor = std::io::Cursor::new(&decoded.payload);
    decode_from_reader(key, &mut cursor, Identity::Content)
}
