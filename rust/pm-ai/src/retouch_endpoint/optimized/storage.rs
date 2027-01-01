//! Optimized graph identity, per-path synchronization and cross-key LRU pruning.
use super::super::{artifacts::runtime_file_digest, RetouchEndpointModel, RetouchPreset};
use crate::model_source::ensure_digest_current;
use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{Condvar, Mutex, OnceLock},
};

static ORT_KEY_LOCKS: OnceLock<(Mutex<HashSet<PathBuf>>, Condvar)> = OnceLock::new();

struct InProcessKeyLock {
    key: PathBuf,
}

impl InProcessKeyLock {
    fn acquire(key: PathBuf) -> Self {
        let (mutex, condvar) =
            ORT_KEY_LOCKS.get_or_init(|| (Mutex::new(HashSet::new()), Condvar::new()));
        let mut active = mutex.lock().unwrap_or_else(|p| p.into_inner());
        while active.contains(&key) {
            active = condvar.wait(active).unwrap_or_else(|p| p.into_inner());
        }
        active.insert(key.clone());
        Self { key }
    }

    fn try_acquire(key: PathBuf) -> Option<Self> {
        let (mutex, _) = ORT_KEY_LOCKS.get_or_init(|| (Mutex::new(HashSet::new()), Condvar::new()));
        let mut active = mutex.lock().unwrap_or_else(|p| p.into_inner());
        if active.contains(&key) {
            return None;
        }
        active.insert(key.clone());
        Some(Self { key })
    }
}

impl Drop for InProcessKeyLock {
    fn drop(&mut self) {
        if let Some((mutex, condvar)) = ORT_KEY_LOCKS.get() {
            let mut active = mutex.lock().unwrap_or_else(|p| p.into_inner());
            active.remove(&self.key);
            condvar.notify_all();
        }
    }
}

pub(super) struct OrtKeyLockGuard {
    _file: std::fs::File,
    _in_process: InProcessKeyLock,
}

fn open_lock_file(lock_path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
}

pub(super) fn acquire_ort_key_lock(lock_path: &Path) -> Result<OrtKeyLockGuard> {
    let in_process = InProcessKeyLock::acquire(lock_path.to_path_buf());
    let file = open_lock_file(lock_path)
        .with_context(|| format!("open ORT cache lock {}", lock_path.display()))?;
    file.lock()
        .with_context(|| format!("lock ORT cache {}", lock_path.display()))?;
    Ok(OrtKeyLockGuard {
        _file: file,
        _in_process: in_process,
    })
}

fn try_acquire_ort_key_lock(lock_path: &Path) -> Option<OrtKeyLockGuard> {
    let in_process = InProcessKeyLock::try_acquire(lock_path.to_path_buf())?;
    let file = open_lock_file(lock_path).ok()?;
    // Non-blocking lock: skip entries currently locked (`WouldBlock`) or on OS lock errors.
    file.try_lock().ok()?;
    Some(OrtKeyLockGuard {
        _file: file,
        _in_process: in_process,
    })
}

impl RetouchEndpointModel {
    pub(in crate::retouch_endpoint) fn optimized_cache_key_with_external(
        preset: RetouchPreset,
        model: &pm_cache::FileStamp,
        external_data: Option<&pm_cache::FileStamp>,
        provider: &str,
        cuda_device: Option<i32>,
        render_device: &str,
        runtime: &pm_cache::FileStamp,
    ) -> String {
        let mut hash = Sha256::new();
        hash.update(b"ort-cache-v4\0");
        hash.update((preset.key().len() as u64).to_le_bytes());
        hash.update(preset.key().as_bytes());
        hash.update(model.digest());
        match external_data {
            Some(ext) => {
                hash.update([1u8]);
                hash.update(ext.digest());
            }
            None => hash.update([0u8]),
        }
        hash.update((provider.len() as u64).to_le_bytes());
        hash.update(provider.as_bytes());
        match cuda_device {
            Some(dev) => {
                hash.update([1u8]);
                hash.update(dev.to_le_bytes());
            }
            None => hash.update([0u8]),
        }
        hash.update((render_device.len() as u64).to_le_bytes());
        hash.update(render_device.as_bytes());
        hash.update(ort::MINOR_VERSION.to_le_bytes());
        hash.update(runtime.digest());
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    pub(in crate::retouch_endpoint) fn optimized_cache_target_with_runtime(
        &self,
        directory: &Path,
        provider: &str,
        cuda_device: Option<i32>,
        runtime_path: &Path,
    ) -> Result<(std::path::PathBuf, pm_cache::FileStamp)> {
        let model = self
            .verified_model
            .as_ref()
            .context("retouch model has no verified digest")?;
        model.ensure_current(&self.paths.model)?;
        let runtime = runtime_file_digest(runtime_path)?;
        let hex = Self::optimized_cache_key_with_external(
            self.preset,
            &model.graph.stamp,
            model.external_data.as_ref().map(|(_, ext)| &ext.stamp),
            provider,
            cuda_device,
            &crate::session::render_device_cache_key(),
            &runtime.stamp,
        );
        model.ensure_current(&self.paths.model)?;
        ensure_digest_current(runtime_path, &runtime)?;
        let opt_dir = directory.join("optimized-retouch");
        std::fs::create_dir_all(&opt_dir)?;
        Ok((
            opt_dir.join(format!("{}-{}.ort", self.preset.key(), &hex[..24])),
            runtime.stamp,
        ))
    }

    /// Enforce bounded 2 GiB quota on `optimized-retouch/` via LRU across published `.ort` files
    /// (preserving other providers/runtime versions currently within budget, and strictly skipping
    /// in-flight `.pending.ort`, `.lock`, and actively locked or freshly republished `.ort` files).
    pub fn prune_optimized_ort_cache(directory: &Path, cap_bytes: u64) -> Result<usize> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        struct PruneCandidate {
            path: PathBuf,
            len: u64,
            modified: std::time::SystemTime,
            #[cfg(unix)]
            ino: u64,
        }

        let opt_dir = directory.join("optimized-retouch");
        if !opt_dir.is_dir() {
            return Ok(0);
        }
        let mut entries: Vec<PruneCandidate> = Vec::new();
        let mut total_bytes = 0u64;
        for entry in std::fs::read_dir(&opt_dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file_name.ends_with(".pending.ort")
                || file_name.ends_with(".lock")
                || !file_name.ends_with(".ort")
            {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let modified = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            entries.push(PruneCandidate {
                path,
                len,
                modified,
                #[cfg(unix)]
                ino: meta.ino(),
            });
        }
        if total_bytes <= cap_bytes {
            return Ok(0);
        }
        entries.sort_by_key(|c| c.modified);
        let mut removed = 0usize;
        for candidate in entries {
            if total_bytes <= cap_bytes {
                break;
            }
            let lock_path = candidate.path.with_extension("lock");
            let Some(_lock_guard) = try_acquire_ort_key_lock(&lock_path) else {
                continue;
            };
            let current_meta = match std::fs::metadata(&candidate.path) {
                Ok(meta) => meta,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    total_bytes = total_bytes.saturating_sub(candidate.len);
                    continue;
                }
                Err(_) => continue,
            };
            let Ok(current_modified) = current_meta.modified() else {
                continue;
            };
            if current_modified > candidate.modified {
                continue;
            }
            #[cfg(unix)]
            if current_meta.ino() != candidate.ino {
                continue;
            }
            if std::fs::remove_file(&candidate.path).is_ok() {
                total_bytes = total_bytes.saturating_sub(candidate.len);
                removed += 1;
            }
        }
        Ok(removed)
    }
}
