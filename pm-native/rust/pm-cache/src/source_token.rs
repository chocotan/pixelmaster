//! Two-stage source identity verification (`Q3`):
//! 1) Fast candidate locator fingerprint (canonical_path, volume_id, file_id, len, mtime, ctime, sampled SHA-256).
//! 2) Authoritative full SHA-256 over a controlled immutable snapshot/spool copy (never plain hardlinks).

use crate::quota::{SpoolBudget, SpoolReservation};
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const SAMPLE_REGION_BYTES: usize = 1024 * 1024;
const SMALL_FILE_THRESHOLD: u64 = 3 * 1024 * 1024;
pub const VERIFIED_TOKEN_MEMORY_CAP: usize = 512;
static SPOOL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SourceFileStat {
    pub canonical_path: String,
    pub volume_id: u64,
    pub file_id: u64,
    pub byte_len: u64,
    pub mtime_ns: i64,
    pub ctime_ns: i64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateFingerprint {
    pub stat: SourceFileStat,
    pub sample_sha256: [u8; 32],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceChangedError {
    pub path: PathBuf,
    pub detail: String,
}

impl fmt::Display for SourceChangedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SourceChanged ({}): {}", self.path.display(), self.detail)
    }
}

impl std::error::Error for SourceChangedError {}

#[derive(Debug)]
pub struct VerifiedSourceToken {
    pub stat: SourceFileStat,
    pub source_sha256: [u8; 32],
    snapshot_path: PathBuf,
    cleanup_on_drop: bool,
    _spool_reservation: Option<SpoolReservation>,
}

impl VerifiedSourceToken {
    pub fn snapshot_path(&self) -> &Path {
        &self.snapshot_path
    }

    pub fn sha256_hex(&self) -> String {
        self.source_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

impl Drop for VerifiedSourceToken {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            let _ = fs::remove_file(&self.snapshot_path);
        }
    }
}

pub fn stat_file(path: &Path) -> Result<SourceFileStat> {
    let canonical = fs::canonicalize(path)
        .with_context(|| format!("canonicalize source path {}", path.display()))?;
    let meta = fs::metadata(&canonical)
        .with_context(|| format!("stat source file {}", canonical.display()))?;
    stat_from_metadata(&canonical, &meta)
}

fn stat_from_metadata(canonical: &Path, meta: &fs::Metadata) -> Result<SourceFileStat> {
    let byte_len = meta.len();
    #[cfg(unix)]
    let (volume_id, file_id, mtime_ns, ctime_ns) = {
        use std::os::unix::fs::MetadataExt;
        (
            meta.dev(),
            meta.ino(),
            meta.mtime()
                .saturating_mul(1_000_000_000)
                .saturating_add(meta.mtime_nsec()),
            meta.ctime()
                .saturating_mul(1_000_000_000)
                .saturating_add(meta.ctime_nsec()),
        )
    };
    #[cfg(not(unix))]
    let (volume_id, file_id, mtime_ns, ctime_ns) = {
        use std::time::UNIX_EPOCH;
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
            .unwrap_or(0);
        (0u64, 0u64, mtime_ns, mtime_ns)
    };

    Ok(SourceFileStat {
        canonical_path: canonical.to_string_lossy().into_owned(),
        volume_id,
        file_id,
        byte_len,
        mtime_ns,
        ctime_ns,
    })
}

/// Stream the full contents of an already-opened file into a SHA-256 digest.
fn stream_open_file_sha256(file: &mut File) -> Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

/// Compute the full SHA-256 digest of a file on disk via buffered streaming I/O.
pub fn stream_file_sha256(path: &Path) -> Result<[u8; 32]> {
    let mut file = File::open(path)?;
    stream_open_file_sha256(&mut file)
}

/// Stage-1 fast candidate locator (`<= 3 MiB` full read equals full SHA-256).
pub fn compute_candidate_fingerprint(path: &Path) -> Result<CandidateFingerprint> {
    let canonical = fs::canonicalize(path)?;
    let mut file = File::open(&canonical)?;
    let meta = file.metadata()?;
    let stat = stat_from_metadata(&canonical, &meta)?;
    let sample_sha256 = if stat.byte_len <= SMALL_FILE_THRESHOLD {
        stream_open_file_sha256(&mut file)?
    } else {
        let mut ranges = vec![
            (0u64, SAMPLE_REGION_BYTES as u64),
            (
                (stat.byte_len / 2).saturating_sub(SAMPLE_REGION_BYTES as u64 / 2),
                SAMPLE_REGION_BYTES as u64,
            ),
            (
                stat.byte_len.saturating_sub(SAMPLE_REGION_BYTES as u64),
                SAMPLE_REGION_BYTES as u64,
            ),
        ];
        // Clamp and deduplicate overlapping sample intervals deterministically.
        for (start, len) in &mut ranges {
            *len = (*len).min(stat.byte_len.saturating_sub(*start));
        }
        ranges.sort_by_key(|r| r.0);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(3);
        for (start, len) in ranges {
            if len == 0 {
                continue;
            }
            if let Some(last) = merged.last_mut() {
                let last_end = last.0 + last.1;
                if start <= last_end {
                    let end = (start + len).max(last_end);
                    last.1 = end - last.0;
                    continue;
                }
            }
            merged.push((start, len));
        }
        let mut hasher = Sha256::new();
        hasher.update(stat.byte_len.to_le_bytes());
        let mut buf = vec![0u8; 64 * 1024];
        for (start, len) in merged {
            hasher.update(start.to_le_bytes());
            hasher.update(len.to_le_bytes());
            file.seek(SeekFrom::Start(start))?;
            let mut left = len as usize;
            while left > 0 {
                let take = left.min(buf.len());
                file.read_exact(&mut buf[..take])?;
                hasher.update(&buf[..take]);
                left -= take;
            }
        }
        hasher.finalize().into()
    };

    Ok(CandidateFingerprint {
        stat,
        sample_sha256,
    })
}

/// Hash exactly the opened version, optionally copying it into a reserved spool.
fn verify_open_source(
    path: &Path,
    canonical: &Path,
    file: &File,
    stat: &SourceFileStat,
    mut dst: impl Write,
) -> Result<[u8; 32]> {
    let mut reader = file.take(stat.byte_len);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        dst.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
    }
    dst.flush()?;
    // Also re-resolve the original path: a symlink can be retargeted during the read.
    if reader.limit() != 0
        || stat_from_metadata(canonical, &file.metadata()?)? != *stat
        || !stat_file(path).is_ok_and(|s| s == *stat)
    {
        bail!(SourceChangedError {
            path: path.to_path_buf(),
            detail: "source changed during verification".into(),
        });
    }
    Ok(hasher.finalize().into())
}

/// Full-content identity for a read-only lookup, never a substitute for a decoder snapshot.
pub fn verified_file_sha256(path: &Path, expected: &SourceFileStat) -> Result<[u8; 32]> {
    let canonical = fs::canonicalize(path)?;
    let file = File::open(&canonical)?;
    if stat_from_metadata(&canonical, &file.metadata()?)? != *expected {
        bail!(SourceChangedError {
            path: path.to_path_buf(),
            detail: "source changed before verification".into(),
        });
    }
    verify_open_source(path, &canonical, &file, expected, std::io::sink())
}

/// Stage-2 authoritative verification: stream into a controlled immutable spool snapshot (never a plain hardlink),
/// computing full SHA-256 and verifying source identity both before and after copy.
/// Retries once automatically on concurrent modification; returns `SourceChangedError` on repeated change.
pub fn capture_verified_source_snapshot(
    path: &Path,
    spool_dir: &Path,
    spool_budget: &Arc<SpoolBudget>,
) -> Result<Arc<VerifiedSourceToken>> {
    fs::create_dir_all(spool_dir)?;
    for attempt in 0..2 {
        match try_capture_once(path, spool_dir, spool_budget) {
            Ok(token) => return Ok(token),
            Err(err) => {
                if err.downcast_ref::<SourceChangedError>().is_some() && attempt == 0 {
                    continue;
                }
                return Err(err);
            }
        }
    }
    unreachable!("loop returns on attempt 1")
}

fn try_capture_once(
    path: &Path,
    spool_dir: &Path,
    spool_budget: &Arc<SpoolBudget>,
) -> Result<Arc<VerifiedSourceToken>> {
    let canonical = fs::canonicalize(path)
        .with_context(|| format!("canonicalize source {}", path.display()))?;
    let src_file = File::open(&canonical)
        .with_context(|| format!("open source {}", canonical.display()))?;
    let meta_before = src_file.metadata()?;
    let stat_before = stat_from_metadata(&canonical, &meta_before)?;

    let spool_res = spool_budget.try_reserve(stat_before.byte_len, "verified_source_snapshot")?;
    let snapshot_path = spool_dir.join(format!(
        "src-{}-{}.snap",
        std::process::id(),
        SPOOL_SEQ.fetch_add(1, Ordering::Relaxed)
    ));

    let dst = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&snapshot_path)?;
    let source_sha256 = match verify_open_source(path, &canonical, &src_file, &stat_before, dst) {
        Ok(digest) => digest,
        Err(err) => {
            let _ = fs::remove_file(&snapshot_path);
            return Err(err);
        }
    };

    Ok(Arc::new(VerifiedSourceToken {
        stat: stat_before,
        source_sha256,
        snapshot_path,
        cleanup_on_drop: true,
        _spool_reservation: Some(spool_res),
    }))
}

/// Process-local memory cache (cap 512 entries) keyed by source stat, ONLY valid while the
/// underlying immutable snapshot token is still alive (`Weak<VerifiedSourceToken>`).
pub struct VerifiedSourceTokenCache {
    cap: usize,
    inner: Mutex<(VecDeque<SourceFileStat>, HashMap<SourceFileStat, std::sync::Weak<VerifiedSourceToken>>)>,
}

impl Default for VerifiedSourceTokenCache {
    fn default() -> Self {
        Self::new(VERIFIED_TOKEN_MEMORY_CAP)
    }
}

impl VerifiedSourceTokenCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            inner: Mutex::new((VecDeque::new(), HashMap::new())),
        }
    }

    pub fn get_live(&self, stat: &SourceFileStat) -> Option<Arc<VerifiedSourceToken>> {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let weak = g.1.get(stat)?.clone();
        if let Some(strong) = weak.upgrade() {
            if strong.snapshot_path().exists() {
                // Touch LRU order
                if let Some(pos) = g.0.iter().position(|k| k == stat) {
                    g.0.remove(pos);
                }
                g.0.push_back(stat.clone());
                return Some(strong);
            }
        }
        g.1.remove(stat);
        if let Some(pos) = g.0.iter().position(|k| k == stat) {
            g.0.remove(pos);
        }
        None
    }

    pub fn insert(&self, token: &Arc<VerifiedSourceToken>) {
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        // Prune dead weak entries first
        let dead: Vec<SourceFileStat> = g
            .1
            .iter()
            .filter_map(|(k, w)| (w.strong_count() == 0).then_some(k.clone()))
            .collect();
        for k in dead {
            g.1.remove(&k);
            if let Some(pos) = g.0.iter().position(|x| x == &k) {
                g.0.remove(pos);
            }
        }
        if g.1.contains_key(&token.stat) {
            if let Some(pos) = g.0.iter().position(|x| x == &token.stat) {
                g.0.remove(pos);
            }
        } else {
            while g.1.len() >= self.cap {
                if let Some(oldest) = g.0.pop_front() {
                    g.1.remove(&oldest);
                } else {
                    break;
                }
            }
        }
        g.0.push_back(token.stat.clone());
        g.1.insert(token.stat.clone(), Arc::downgrade(token));
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).1.len()
    }
}
