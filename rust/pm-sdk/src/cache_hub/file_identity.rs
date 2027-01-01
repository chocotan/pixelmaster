//! File versions, verified source snapshots and content digests for DCP profiles.
use super::SessionCacheHub;
use anyhow::{Context, Result};
use pm_cache::{stat_file, SourceFileStat};
use pm_engine::raw_decode_cache::{DecodePriority, DecodedWithMeta};
use std::fs;
use std::path::Path;
use std::sync::Arc;

pub(super) type StrongStamp = (String, u64, u64, u64, i64, i64);

pub(super) fn strong_stamp(stat: SourceFileStat) -> StrongStamp {
    (stat.canonical_path, stat.volume_id, stat.file_id, stat.byte_len, stat.mtime_ns, stat.ctime_ns)
}

/// Single-`stat` file identity without `fs::canonicalize` path-walk syscalls on the hot render path.
pub(super) fn fast_strong_stamp(path: &Path) -> Result<StrongStamp> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = fs::metadata(path)
            .with_context(|| format!("stat model file {}", path.display()))?;
        anyhow::ensure!(
            meta.is_file() && meta.len() > 0,
            "model file is empty or not a regular file: {}",
            path.display()
        );
        let mtime_ns = meta
            .mtime()
            .saturating_mul(1_000_000_000)
            .saturating_add(meta.mtime_nsec());
        let ctime_ns = meta
            .ctime()
            .saturating_mul(1_000_000_000)
            .saturating_add(meta.ctime_nsec());
        Ok((
            path.to_string_lossy().into_owned(),
            meta.dev(),
            meta.ino(),
            meta.len(),
            mtime_ns,
            ctime_ns,
        ))
    }
    #[cfg(not(unix))]
    {
        Ok(strong_stamp(stat_file(path)?))
    }
}

impl SessionCacheHub {
    pub fn source_sha256(&self, path: &Path) -> Result<[u8; 32]> {
        if let Some(coord) = self.raw_coordinator() {
            return coord.source_sha256(path);
        }
        pm_cache::source_token::verified_file_sha256(path, &stat_file(path)?)
    }

    pub(crate) fn decode_source(&self, path: &Path, priority: DecodePriority) -> Result<Arc<DecodedWithMeta>> {
        if let Some(coord) = self.raw_coordinator() {
            return coord.load_or_decode_default(path, priority, true).map(|(entry, _)| entry);
        }
        // Even without a persistent store, hash and decode the same immutable bytes.
        let spool = tempfile::tempdir()?;
        let token = pm_cache::capture_verified_source_snapshot(path, spool.path(), &self.spool_budget)?;
        let (image, raw_meta) = pm_engine::decode::decode_file_with_meta_and_route(token.snapshot_path(), path)?;
        anyhow::ensure!(stat_file(path)? == token.stat, "source changed during decode; reopen the photo");
        Ok(Arc::new(DecodedWithMeta {
            image: Arc::new(image),
            raw_meta,
            source_sha256: token.source_sha256,
        }))
    }

    pub fn dcp_sha256(&self, path: &Path) -> Result<[u8; 32]> {
        let stamp = stat_file(path)?;
        anyhow::ensure!(stamp.byte_len <= pm_engine::dcp::MAX_DCP_BYTES, "DCP profile exceeds 64 MiB");
        let key_path = fs::canonicalize(path)?;
        if let Some((cached_stamp, digest)) = self
            .dcp_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key_path)
            .cloned()
        {
            if cached_stamp == stamp {
                return Ok(digest);
            }
        }
        let digest = pm_cache::sha256_bytes(&pm_engine::dcp::read_dcp_bytes(&key_path)?);
        anyhow::ensure!(stat_file(path)? == stamp, "DCP changed while hashing");
        let mut guard = self.dcp_digests.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 256 {
            guard.clear();
        }
        guard.insert(key_path, (stamp, digest));
        Ok(digest)
    }
}
