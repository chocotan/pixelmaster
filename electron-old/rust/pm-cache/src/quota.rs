//! Disk partitions, volume free-space floor, global process spool budget, and host RAM LRU formulas.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Total persistent disk cache ceiling: 48 GiB across non-borrowing partitions.
pub const GLOBAL_CACHE_CAP_BYTES: u64 = 48 * GIB;
/// Global process temporary spool ceiling (includes per-session 16 GiB raw_owned sub-cap).
pub const GLOBAL_SPOOL_CAP_BYTES: u64 = 24 * GIB;
/// Minimum absolute free bytes kept on the target filesystem after any cache reservation.
pub const MIN_VOLUME_FREE_FLOOR_BYTES: u64 = 8 * GIB;
/// Maximum absolute free-space floor derived from 5% of huge volumes (prevents multi-TB drives from demanding >64 GiB idle free space).
pub const MAX_VOLUME_FREE_FLOOR_BYTES: u64 = 64 * GIB;
/// Maximum size per single-slot wgpu PipelineCache artifact (UI or worker).
pub const MAX_PIPELINE_CACHE_SLOT_BYTES: u64 = 128 * MIB;
/// Pending async compression buffer memory cap.
pub const PENDING_COMPRESS_RAM_CAP_BYTES: u64 = 128 * MIB;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CachePartition {
    WgpuPipelineCache,
    OrtOptimizedGraph,
    RawFixedDecode,
    OriginalPyramidAndThumbs,
    BaseCache,
    RequestCache,
    EffectPyramidAndSnapshots,
    IndexAndControl,
    StagingReserve,
}

impl CachePartition {
    pub const ALL: [Self; 9] = [
        Self::WgpuPipelineCache,
        Self::OrtOptimizedGraph,
        Self::RawFixedDecode,
        Self::OriginalPyramidAndThumbs,
        Self::BaseCache,
        Self::RequestCache,
        Self::EffectPyramidAndSnapshots,
        Self::IndexAndControl,
        Self::StagingReserve,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WgpuPipelineCache => "wgpu_pipeline_cache",
            Self::OrtOptimizedGraph => "ort_optimized_graph",
            Self::RawFixedDecode => "raw_fixed_decode",
            Self::OriginalPyramidAndThumbs => "original_pyramid_thumbs",
            Self::BaseCache => "base_cache",
            Self::RequestCache => "request_cache",
            Self::EffectPyramidAndSnapshots => "effect_pyramid_snapshots",
            Self::IndexAndControl => "index_control",
            Self::StagingReserve => "staging_reserve",
        }
    }

    pub const fn subdir(self) -> &'static str {
        match self {
            Self::WgpuPipelineCache => "gpu",
            Self::OrtOptimizedGraph => "ai/optimized-retouch",
            Self::RawFixedDecode => "raw-decode",
            Self::OriginalPyramidAndThumbs => "original-pyramid",
            Self::BaseCache => "ai/analysis",
            Self::RequestCache => "retouch-results",
            Self::EffectPyramidAndSnapshots => "effect-pyramid",
            Self::IndexAndControl => "index",
            Self::StagingReserve => "staging",
        }
    }

    /// Strict non-borrowing partition quota summing to exactly 48 GiB.
    pub const fn cap_bytes(self) -> u64 {
        match self {
            Self::WgpuPipelineCache => 512 * MIB,         // 0.5 GiB
            Self::OrtOptimizedGraph => 2 * GIB,           // 2 GiB
            Self::RawFixedDecode => 16 * GIB,             // 16 GiB
            Self::OriginalPyramidAndThumbs => 2 * GIB,    // 2 GiB
            Self::BaseCache => 6 * GIB,                   // 6 GiB
            Self::RequestCache => 16 * GIB,               // 16 GiB
            Self::EffectPyramidAndSnapshots => 2 * GIB,   // 2 GiB
            Self::IndexAndControl => 512 * MIB,           // 0.5 GiB
            Self::StagingReserve => 3 * GIB,              // 3 GiB
        }
    }

    pub fn from_str_id(value: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|p| p.as_str() == value)
            .with_context(|| format!("unknown cache partition: {value}"))
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinLevel {
    /// Evictable first when partition exceeds quota.
    Normal = 0,
    /// Open project soft retention (evicted before active exports/reads).
    SoftProject = 1,
    /// Sync batch soft retention.
    SoftBatch = 2,
    /// Active open photo / active job / live reader lease / export in progress.
    HardPinned = 3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RamLruBudgets {
    pub retouch_stash_bytes: u64,
    pub decode_lru_bytes: u64,
    pub semantic_lru_bytes: u64,
    pub pending_compress_bytes: u64,
}

impl RamLruBudgets {
    pub const fn for_total_ram_bytes(total_ram_bytes: u64) -> Self {
        Self {
            retouch_stash_bytes: min_u64(1 * GIB, total_ram_bytes / 32),
            decode_lru_bytes: min_u64(512 * MIB, total_ram_bytes / 64),
            semantic_lru_bytes: min_u64(512 * MIB, total_ram_bytes / 64),
            pending_compress_bytes: PENDING_COMPRESS_RAM_CAP_BYTES,
        }
    }
}

const CONST_MIN_CHECK: u64 = {
    let mut sum = 0u64;
    let mut i = 0usize;
    while i < CachePartition::ALL.len() {
        sum += CachePartition::ALL[i].cap_bytes();
        i += 1;
    }
    if sum != GLOBAL_CACHE_CAP_BYTES {
        panic!("partition caps must sum to 48 GiB");
    }
    sum
};

const fn min_u64(a: u64, b: u64) -> u64 {
    if a < b {
        a
    } else {
        b
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VolumeSpace {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

impl VolumeSpace {
    pub const fn min_free_floor_bytes(self) -> u64 {
        let five_pct = self.total_bytes / 20;
        let capped = if five_pct > MAX_VOLUME_FREE_FLOOR_BYTES {
            MAX_VOLUME_FREE_FLOOR_BYTES
        } else {
            five_pct
        };
        if MIN_VOLUME_FREE_FLOOR_BYTES > capped {
            MIN_VOLUME_FREE_FLOOR_BYTES
        } else {
            capped
        }
    }

    pub fn can_reserve_after_write(self, reserve_bytes: u64) -> bool {
        let floor = self.min_free_floor_bytes();
        self.available_bytes
            .checked_sub(reserve_bytes)
            .is_some_and(|rem| rem >= floor)
    }
}

pub trait VolumeSpaceProbe: Send + Sync {
    fn probe(&self, path: &Path) -> Result<VolumeSpace>;
}

#[derive(Debug, Default)]
pub struct OsVolumeSpaceProbe;

impl VolumeSpaceProbe for OsVolumeSpaceProbe {
    fn probe(&self, path: &Path) -> Result<VolumeSpace> {
        let check_path = existing_ancestor(path)?;
        let total_bytes = fs4::total_space(&check_path)
            .with_context(|| format!("total_space failed for {}", check_path.display()))?;
        let available_bytes = fs4::available_space(&check_path)
            .with_context(|| format!("available_space failed for {}", check_path.display()))?;
        Ok(VolumeSpace {
            total_bytes,
            available_bytes,
        })
    }
}

fn existing_ancestor(path: &Path) -> Result<std::path::PathBuf> {
    let mut cur = path;
    loop {
        if cur.exists() {
            return Ok(cur.to_path_buf());
        }
        cur = cur.parent().with_context(|| {
            format!(
                "cannot find existing filesystem ancestor for {}",
                path.display()
            )
        })?;
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CacheQuotaBlocked {
    pub reason: String,
}

impl fmt::Display for CacheQuotaBlocked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CacheQuotaBlocked: {}", self.reason)
    }
}

impl std::error::Error for CacheQuotaBlocked {}

/// Process-wide temporary spool ledger capped at `GLOBAL_SPOOL_CAP_BYTES` (24 GiB).
#[derive(Debug)]
pub struct SpoolBudget {
    cap_bytes: u64,
    used_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    inner: Mutex<()>,
}

impl SpoolBudget {
    pub const fn new(cap_bytes: u64) -> Self {
        let _ = CONST_MIN_CHECK;
        Self {
            cap_bytes,
            used_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            inner: Mutex::new(()),
        }
    }

    pub const fn default_global() -> Self {
        Self::new(GLOBAL_SPOOL_CAP_BYTES)
    }

    pub fn global() -> Arc<Self> {
        static GLOBAL: OnceLock<Arc<SpoolBudget>> = OnceLock::new();
        Arc::clone(GLOBAL.get_or_init(|| Arc::new(Self::default_global())))
    }

    pub fn try_reserve(self: &Arc<Self>, bytes: u64, label: &str) -> Result<SpoolReservation> {
        let _guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let current = self.used_bytes.load(Ordering::Acquire);
        let Some(next) = current.checked_add(bytes) else {
            bail!(CacheQuotaBlocked {
                reason: format!("spool byte overflow for {label}: {bytes}"),
            });
        };
        if next > self.cap_bytes {
            bail!(CacheQuotaBlocked {
                reason: format!(
                    "global process spool budget exceeded for {label}: used={current}, add={bytes}, cap={}",
                    self.cap_bytes
                ),
            });
        }
        self.used_bytes.store(next, Ordering::Release);
        self.peak_bytes.fetch_max(next, Ordering::AcqRel);
        Ok(SpoolReservation {
            budget: Arc::clone(self),
            bytes,
        })
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }

    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Acquire)
    }

    pub const fn cap_bytes(&self) -> u64 {
        self.cap_bytes
    }
}

#[derive(Debug)]
pub struct SpoolReservation {
    budget: Arc<SpoolBudget>,
    bytes: u64,
}

impl Drop for SpoolReservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let _guard = self.budget.inner.lock().unwrap_or_else(|p| p.into_inner());
            let prev = self.budget.used_bytes.load(Ordering::Acquire);
            self.budget
                .used_bytes
                .store(prev.saturating_sub(self.bytes), Ordering::Release);
        }
    }
}
