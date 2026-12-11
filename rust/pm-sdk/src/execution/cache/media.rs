//! Typed adapters to the existing professional owners. This module stores observations and weak
//! accounting views only; GPU nodes and persistent blobs stay in their original owners.
use super::*;
use pm_cache::{store::LeaseGuard, CachePartition, CacheStore};

#[derive(Default)]
pub(super) struct MediaState {
    gpu_hits: AtomicU64,
    gpu_misses: AtomicU64,
    disk_hits: AtomicU64,
    disk_misses: AtomicU64,
    disk_failures: AtomicU64,
    disk_owners: Mutex<Vec<Weak<CacheStore>>>,
    #[cfg(feature = "wgpu-backend")]
    gpu_ledgers: Mutex<HashMap<usize, pm_engine::backend::GpuAllocationLedger>>,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct MediaCacheSnapshot {
    pub host_resident_bytes: u64,
    /// Already included in the GPU coordinator's physical pool footprint; never add it again.
    pub gpu_owner_resident_bytes: u64,
    /// Actual on-disk store partitions, including their atomic blob envelopes.
    pub disk_owner_active_bytes: u64,
    pub gpu_hits: u64,
    pub gpu_misses: u64,
    pub disk_hits: u64,
    pub disk_misses: u64,
    pub disk_failures: u64,
}

pub struct DiskArtifactRequest<'a> {
    pub blob_key: &'a str,
    pub manifest: &'a [u8],
    pub epoch: i64,
    pub max_logical_bytes: u64,
    pub quality: MaterialQuality,
}

/// A disk representation pins the real reader inode until the consumer finishes restoration.
pub struct DiskArtifactLease<T> {
    pub value: T,
    pub content_digest: ContentDigest,
    pub reader: LeaseGuard,
}
impl<T> DiskArtifactLease<T> {
    /// The caller now owns a restored Host value; it no longer needs the disk representation.
    pub fn into_value(self) -> T {
        self.value
    }
}

impl CacheManager {
    pub fn register_disk_owner(&self, store: &Arc<CacheStore>) {
        let mut owners = self
            .media
            .disk_owners
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        owners.retain(|owner| owner.strong_count() > 0);
        if !owners
            .iter()
            .filter_map(Weak::upgrade)
            .any(|owner| owner.root() == store.root())
        {
            owners.push(Arc::downgrade(store));
        }
    }

    /// A hit is recorded only after blob/index integrity, epoch, manifest AND typed restoration.
    /// IO/corruption remains an explicit error so callers can record a recoverable miss separately.
    pub fn acquire_disk<T>(
        &self,
        store: &CacheStore,
        request: DiskArtifactRequest<'_>,
        check: &dyn Fn() -> anyhow::Result<()>,
        restore: impl FnOnce(&[u8]) -> anyhow::Result<T>,
    ) -> anyhow::Result<Option<DiskArtifactLease<T>>> {
        self.check_open()?;
        check()?;
        if request.quality != MaterialQuality::Exact || request.epoch < 1 {
            return Err(MaterialError::UnsupportedRepresentation.into());
        }
        let checked = || {
            self.check_open()?;
            check()
        };
        let result = (|| {
            let Some(blob) = store.get_leased_blob_with_check(
                request.blob_key,
                request.max_logical_bytes,
                &checked,
            )?
            else {
                self.media.disk_misses.fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            };
            if blob.lease.epoch() != request.epoch
                || blob.decoded.manifest_bytes != request.manifest
            {
                return Err(
                    MaterialError::ContractMismatch("disk publication epoch/manifest").into(),
                );
            }
            let value = restore(&blob.decoded.payload)?;
            checked()?;
            self.media.disk_hits.fetch_add(1, Ordering::Relaxed);
            Ok(Some(DiskArtifactLease {
                value,
                content_digest: blob.decoded.logical_sha256,
                reader: blob.lease,
            }))
        })();
        if result.is_err() {
            self.media.disk_failures.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    pub fn media_snapshot(&self) -> anyhow::Result<MediaCacheSnapshot> {
        let mut snapshot = MediaCacheSnapshot {
            host_resident_bytes: self.resident_bytes(),
            gpu_hits: self.media.gpu_hits.load(Ordering::Acquire),
            gpu_misses: self.media.gpu_misses.load(Ordering::Acquire),
            disk_hits: self.media.disk_hits.load(Ordering::Acquire),
            disk_misses: self.media.disk_misses.load(Ordering::Acquire),
            disk_failures: self.media.disk_failures.load(Ordering::Acquire),
            ..Default::default()
        };
        for store in self
            .media
            .disk_owners
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter_map(Weak::upgrade)
        {
            for partition in CachePartition::ALL {
                snapshot.disk_owner_active_bytes = snapshot
                    .disk_owner_active_bytes
                    .checked_add(store.partition_stats(partition)?.active_bytes)
                    .ok_or_else(|| {
                        MaterialError::Unavailable("disk owner accounting overflow".into())
                    })?;
            }
        }
        #[cfg(feature = "wgpu-backend")]
        {
            let mut ledgers = self
                .media
                .gpu_ledgers
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            ledgers.retain(|_, ledger| {
                if let Some(bytes) = ledger.resident_bytes() {
                    snapshot.gpu_owner_resident_bytes =
                        snapshot.gpu_owner_resident_bytes.saturating_add(bytes);
                    true
                } else {
                    false
                }
            });
        }
        Ok(snapshot)
    }
}

#[cfg(feature = "wgpu-backend")]
mod gpu {
    use super::*;
    use pm_engine::backend::{
        gpu_cache::{
            NodeArtifactLease, NodeArtifactOwner, NodeCacheCoordinator, NodeHashCache,
            NodeRepresentation,
        },
        gpu_node::NodeKey,
    };

    impl CacheManager {
        /// Returns the owner's real representation lease, never a Host allocation or a new GPU cache.
        pub fn acquire_gpu<O: NodeArtifactOwner>(
            &self,
            owner: &mut O,
            key: NodeKey,
            required: NodeRepresentation,
            cancel: &RequestCancellation,
        ) -> Result<Option<O::Lease>, MaterialError> {
            cancel.check()?;
            self.check_open()?;
            let lease = self.acquire_gpu_owner(owner, key, required);
            cancel.check()?;
            self.check_open()?;
            self.record_gpu_access(lease.is_some());
            Ok(lease)
        }
        fn record_gpu_access(&self, hit: bool) {
            if hit {
                self.media.gpu_hits.fetch_add(1, Ordering::Relaxed);
            } else {
                self.media.gpu_misses.fetch_add(1, Ordering::Relaxed);
            }
        }
        fn acquire_gpu_owner<O: NodeArtifactOwner>(
            &self,
            owner: &mut O,
            key: NodeKey,
            required: NodeRepresentation,
        ) -> Option<O::Lease> {
            if let Some(ledger) = owner.allocation_ledger() {
                self.media
                    .gpu_ledgers
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(ledger.owner_id(), ledger);
            }
            (owner.representation(key) == Some(required))
                .then(|| owner.acquire_lease(key, required))
                .flatten()
        }
    }
    impl NodeCacheCoordinator for CacheManager {
        fn acquire_node(
            &self,
            owner: &mut NodeHashCache,
            key: NodeKey,
        ) -> Option<NodeArtifactLease> {
            self.check_open().ok()?;
            let Some(required) = owner.representation(key) else {
                self.media.gpu_misses.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let lease = self.acquire_gpu_owner(owner, key, required);
            self.record_gpu_access(lease.is_some());
            lease
        }
    }
}

#[cfg(test)]
#[path = "media_tests.rs"]
mod tests;
