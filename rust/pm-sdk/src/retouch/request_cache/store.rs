use super::{
    codec::*,
    identity::{PayloadKind, PersistentRetouchKey, REQUEST_BLOB_KEY_LEN},
    CachedFeatureDelta512,
};
use anyhow::Result;
use pm_cache::{CachePartition, CacheStore, PinLevel};
#[cfg(test)]
use pm_cache::PutBlobRequest;

pub(super) const MAX_REQUEST_BLOB_BYTES: u64 = 512 * 1024 * 1024;

pub(super) fn put_sparse_feature_deltas(
    store: &CacheStore,
    key: &PersistentRetouchKey,
    entries: &[CachedFeatureDelta512],
    pin_level: PinLevel,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    if !key.is_persistable() || key.payload_kind != PayloadKind::FeatureDelta512 {
        return Ok(());
    }
    let payload_len = sparse_payload_bytes(entries)?;
    store.preflight_blob_write(
        CachePartition::RequestCache,
        REQUEST_BLOB_KEY_LEN,
        payload_len,
    )?;
    check()?;
    let blob_key = key.blob_key();
    store.put_blob_stream_with_check(
        pm_cache::store::PutBlobStreamRequest {
            blob_key: &blob_key,
            partition: CachePartition::RequestCache,
            manifest_bytes: blob_key.as_bytes(),
            payload_len,
            pin_level,
            epoch: 1,
        },
        check,
        |out| write_sparse_deltas(out, key.roi_manifest_identity, entries, check),
    )?;
    Ok(())
}

pub(super) fn get_sparse_feature_deltas(
    cache: &crate::execution::CacheManager,
    store: &CacheStore,
    key: &PersistentRetouchKey,
    check: &dyn Fn() -> Result<()>,
    observation: Option<&crate::execution::CacheObservation>,
) -> Result<Option<Vec<CachedFeatureDelta512>>> {
    check()?;
    if !key.is_persistable() || key.payload_kind != PayloadKind::FeatureDelta512 {
        return Ok(None);
    }
    restore_persistent_payload(cache, store, key, check, observation, |payload| {
        decode_sparse_deltas(payload, key.roi_manifest_identity, check)
    })
}

#[cfg(test)]
pub(super) fn put_tiled(
    kind: PayloadKind,
    store: &CacheStore,
    key: &PersistentRetouchKey,
    width: u32,
    height: u32,
    rgb: &[f32],
    pin_level: PinLevel,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    if !key.is_persistable() || key.payload_kind != kind {
        return Ok(());
    }
    store.preflight_blob_write(
        CachePartition::RequestCache,
        REQUEST_BLOB_KEY_LEN,
        tiled_payload_bytes(width, height, rgb.len())?,
    )?;
    check()?;
    let blob_key = key.blob_key();
    let payload = encode_tiled(kind, width, height, rgb, check)?;
    store.put_blob_with_check(
        PutBlobRequest {
            blob_key: &blob_key,
            partition: CachePartition::RequestCache,
            manifest_bytes: blob_key.as_bytes(),
            payload: &payload,
            pin_level,
            epoch: 1,
        },
        check,
    )?;
    Ok(())
}

#[cfg(test)]
pub(super) fn get_tiled(
    kind: PayloadKind,
    cache: &crate::execution::CacheManager,
    store: &CacheStore,
    key: &PersistentRetouchKey,
    width: u32,
    height: u32,
    check: &dyn Fn() -> Result<()>,
    observation: Option<&crate::execution::CacheObservation>,
) -> Result<Option<Vec<f32>>> {
    check()?;
    if !key.is_persistable() || key.payload_kind != kind {
        return Ok(None);
    }
    restore_persistent_payload(cache, store, key, check, observation, |payload| {
        decode_tiled(kind, payload, width, height, check)
    })
}

fn restore_persistent_payload<T>(
    cache: &crate::execution::CacheManager,
    store: &CacheStore,
    key: &PersistentRetouchKey,
    check: &dyn Fn() -> Result<()>,
    observation: Option<&crate::execution::CacheObservation>,
    restore: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<Option<T>> {
    let blob_key = key.blob_key();
    let result = cache.acquire_disk(
        store,
        crate::execution::DiskArtifactRequest {
            blob_key: &blob_key,
            manifest: blob_key.as_bytes(),
            epoch: 1,
            max_logical_bytes: MAX_REQUEST_BLOB_BYTES,
            quality: crate::execution::MaterialQuality::Exact,
        },
        check,
        restore,
    );
    if let Some(observation) = observation {
        use crate::execution::{CacheAccess, LookupRequest, MaterialIdentity, MaterialLookup};
        let output = result
            .as_ref()
            .ok()
            .and_then(|lease| lease.as_ref())
            .map(|lease| MaterialIdentity::Native {
                artifact: None,
                descriptor: serde_json::json!({
                "blobKey": blob_key, "contentDigest": lease.content_digest, "epoch": 1}),
            });
        observation.record_native(MaterialLookup {
            request: LookupRequest::Native {
                store: "retouch/requestCache",
                key: serde_json::json!({
                "blobKey": blob_key, "dependencies": key}),
            },
            access: result.as_ref().ok().map(|lease| {
                if lease.is_some() {
                    CacheAccess::Hit
                } else {
                    CacheAccess::Produced
                }
            }),
            output,
        });
    }
    result.map(|lease| lease.map(crate::execution::DiskArtifactLease::into_value))
}
