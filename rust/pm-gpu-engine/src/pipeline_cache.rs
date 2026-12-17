//! Versioned, corrupted-isolated `wgpu::PipelineCache` persistence (`P0-3`) and
//! single-device reentrant `ErrorScope` validation lock.

use anyhow::{bail, ensure, Result};
use pm_cache::{sha256_bytes, MAX_PIPELINE_CACHE_SLOT_BYTES};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const MAGIC: [u8; 8] = *b"PMWGPUP1";
const FORMAT_VERSION: u32 = 1;
const HEADER_LEN: usize = 8 + 4 + 4 + 32 + 8 + 32; // 88 bytes
const SHADER_ABI_REV: &str = "pm-wgsl-abi-v2";
const LAYOUT_ABI_REV: &str = "pm-layout-v1";
const SAVE_THROTTLE: Duration = Duration::from_secs(5);

static PIPE_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PipelineCacheSlot {
    Ui = 1,
    Worker = 2,
}

impl PipelineCacheSlot {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ui => "ui",
            Self::Worker => "worker",
        }
    }
}

pub fn default_gpu_cache_dir() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("PM_GPU_CACHE_DIR") {
        if !explicit.is_empty() {
            return Some(PathBuf::from(explicit));
        }
    }
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .map(|d| d.join("pixelmaster-native").join("gpu"))
}

pub fn compute_adapter_key_sha256(info: &wgpu::AdapterInfo) -> [u8; 32] {
    let raw = format!(
        "backend={:?};name={};vendor={};device={};driver={};driver_info={};wgpu=24;shader={};layout={}",
        info.backend,
        info.name,
        info.vendor,
        info.device,
        info.driver,
        info.driver_info,
        SHADER_ABI_REV,
        LAYOUT_ABI_REV
    );
    sha256_bytes(raw.as_bytes())
}

pub fn wrap_pipeline_cache_blob(
    slot: PipelineCacheSlot,
    key_sha256: [u8; 32],
    data: &[u8],
) -> Result<Vec<u8>> {
    ensure!(
        data.len() as u64 <= MAX_PIPELINE_CACHE_SLOT_BYTES,
        "wgpu PipelineCache size {} exceeds 128 MiB limit",
        data.len()
    );
    let data_sha256 = sha256_bytes(data);
    let mut out = Vec::with_capacity(HEADER_LEN + data.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(slot as u32).to_le_bytes());
    out.extend_from_slice(&key_sha256);
    out.extend_from_slice(&(data.len() as u64).to_le_bytes());
    out.extend_from_slice(&data_sha256);
    out.extend_from_slice(data);
    Ok(out)
}

pub fn unwrap_pipeline_cache_blob(
    raw: &[u8],
    expected_slot: PipelineCacheSlot,
    expected_key_sha256: [u8; 32],
) -> Result<Vec<u8>> {
    ensure!(raw.len() >= HEADER_LEN, "truncated pipeline cache header");
    ensure!(raw[0..8] == MAGIC, "invalid pipeline cache magic");
    let ver = u32::from_le_bytes(raw[8..12].try_into()?);
    ensure!(ver == FORMAT_VERSION, "unsupported pipeline cache version {ver}");
    let slot = u32::from_le_bytes(raw[12..16].try_into()?);
    ensure!(slot == expected_slot as u32, "pipeline cache slot mismatch");
    let key: [u8; 32] = raw[16..48].try_into()?;
    ensure!(key == expected_key_sha256, "pipeline cache adapter/ABI key mismatch");
    let data_len = u64::from_le_bytes(raw[48..56].try_into()?);
    ensure!(
        data_len <= MAX_PIPELINE_CACHE_SLOT_BYTES,
        "pipeline cache data_len {data_len} exceeds 128 MiB cap"
    );
    let data_len_usize = usize::try_from(data_len)?;
    let expected_total = HEADER_LEN
        .checked_add(data_len_usize)
        .ok_or_else(|| anyhow::anyhow!("pipeline cache size overflow"))?;
    ensure!(raw.len() == expected_total, "pipeline cache length mismatch");
    let expected_sha: [u8; 32] = raw[56..88].try_into()?;
    let payload = &raw[88..];
    ensure!(
        sha256_bytes(payload) == expected_sha,
        "pipeline cache payload checksum mismatch"
    );
    Ok(payload.to_vec())
}

pub struct ManagedPipelineCache {
    cache: wgpu::PipelineCache,
    slot: PipelineCacheSlot,
    key_sha256: [u8; 32],
    path: Option<PathBuf>,
    dirty: AtomicBool,
    save_in_flight: AtomicBool,
    last_save: Mutex<Option<Instant>>,
    write_lock: Mutex<()>,
}

impl ManagedPipelineCache {
    /// Load verified disk cache if present and valid; on any corruption/mismatch, isolate the
    /// bad file and build an empty fallback cache without ever poisoning the GPU device.
    pub fn load_or_create(
        device: &wgpu::Device,
        info: &wgpu::AdapterInfo,
        slot: PipelineCacheSlot,
        cache_dir: Option<&Path>,
    ) -> Self {
        let key_sha256 = compute_adapter_key_sha256(info);
        let hex: String = key_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let path = cache_dir.map(|d| d.join(format!("wgpu-pipe-{}-{}.bin", slot.label(), &hex[..16])));

        let loaded_data = path.as_ref().and_then(|p| {
            let raw = fs::read(p).ok()?;
            match unwrap_pipeline_cache_blob(&raw, slot, key_sha256) {
                Ok(data) => Some(data),
                Err(err) => {
                    eprintln!(
                        "[pm-gpu-engine] isolating corrupt/incompatible PipelineCache {}: {err:#}",
                        p.display()
                    );
                    isolate_corrupt_file(p);
                    None
                }
            }
        });

        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("PixelMaster wgpu PipelineCache"),
                data: loaded_data.as_deref(),
                fallback: true,
            })
        };

        Self {
            cache,
            slot,
            key_sha256,
            path,
            dirty: AtomicBool::new(false),
            save_in_flight: AtomicBool::new(false),
            last_save: Mutex::new(None),
            write_lock: Mutex::new(()),
        }
    }

    pub fn raw(&self) -> &wgpu::PipelineCache {
        &self.cache
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    pub fn maybe_save_throttled(self: &Arc<Self>) {
        if !self.dirty.load(Ordering::Acquire) {
            return;
        }
        {
            let mut guard = self.last_save.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(last) = *guard {
                if last.elapsed() < SAVE_THROTTLE {
                    return;
                }
            }
            if self
                .save_in_flight
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return;
            }
            *guard = Some(Instant::now());
        }
        let cache = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("pm-pipeline-cache-save".into())
            .spawn(move || {
                struct ResetInFlight<'a>(&'a AtomicBool);
                impl Drop for ResetInFlight<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = ResetInFlight(&cache.save_in_flight);
                if let Err(err) = cache.flush_now() {
                    eprintln!("[pm-gpu-engine] throttled PipelineCache save skipped: {err:#}");
                }
            });
        if spawned.is_err() {
            self.save_in_flight.store(false, Ordering::Release);
        }
    }

    pub fn flush_now(&self) -> Result<()> {
        let Some(path) = &self.path else {
            self.dirty.store(false, Ordering::Release);
            return Ok(());
        };
        let _write_guard = self.write_lock.lock().unwrap_or_else(|p| p.into_inner());
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let Some(bytes) = self.cache.get_data() else {
            return Ok(());
        };
        if bytes.is_empty() {
            return Ok(());
        }
        let wrapped = match wrap_pipeline_cache_blob(self.slot, self.key_sha256, &bytes) {
            Ok(w) => w,
            Err(err) => {
                // Exceeding 128 MiB cap does not poison device; simply skip persistence.
                eprintln!("[pm-gpu-engine] {err:#}");
                return Ok(());
            }
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        } else {
            bail!("PipelineCache path has no parent directory");
        }
        let seq = PIPE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = path.with_extension(format!("bin.tmp.{}.{}", std::process::id(), seq));
        let write_res = (|| -> Result<()> {
            let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
            file.write_all(&wrapped)?;
            file.flush()?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        if let Err(err) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(err.into());
        }
        if let Ok(dir) = fs::File::open(path.parent().unwrap()) {
            let _ = dir.sync_all();
        }
        *self.last_save.lock().unwrap_or_else(|p| p.into_inner()) = Some(Instant::now());
        Ok(())
    }
}

fn isolate_corrupt_file(path: &Path) {
    let seq = PIPE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let corrupt = path.with_extension(format!("corrupt.{}.{}", std::process::id(), seq));
    if fs::rename(path, &corrupt).is_err() {
        let _ = fs::remove_file(path);
    }
}

// Reentrant per-(thread, device_id) validation lock so nested `push_error_scope` /
// `pop_error_scope` calls on one thread serialize against other threads using the same
// `wgpu::Device` without deadlocking the active thread (`P0-3`).
thread_local! {
    static HELD_VALIDATION_DEPTH: std::cell::RefCell<HashMap<u64, usize>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Token proving the caller currently holds the single-device `validation_guard`.
pub struct ValidationToken<'a> {
    _private: std::marker::PhantomData<&'a ()>,
}

pub struct ValidationScopeGuard<'a> {
    device_id: u64,
    _lock: Option<MutexGuard<'a, ()>>,
}

impl<'a> ValidationScopeGuard<'a> {
    pub fn acquire(device_id: u64, guard: &'a Mutex<()>) -> Self {
        let already_held = HELD_VALIDATION_DEPTH.with(|cell| {
            let map = cell.borrow();
            map.get(&device_id).copied().unwrap_or(0) > 0
        });
        let lock = if already_held {
            None
        } else {
            Some(guard.lock().unwrap_or_else(|p| p.into_inner()))
        };
        HELD_VALIDATION_DEPTH.with(|cell| {
            let mut map = cell.borrow_mut();
            let entry = map.entry(device_id).or_insert(0);
            *entry += 1;
        });
        Self {
            device_id,
            _lock: lock,
        }
    }

    pub fn token(&self) -> ValidationToken<'_> {
        ValidationToken {
            _private: std::marker::PhantomData,
        }
    }
}

impl Drop for ValidationScopeGuard<'_> {
    fn drop(&mut self) {
        HELD_VALIDATION_DEPTH.with(|cell| {
            let mut map = cell.borrow_mut();
            if let Some(depth) = map.get_mut(&self.device_id) {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    map.remove(&self.device_id);
                }
            }
        });
    }
}

/// Result summary for full production shader/pipeline prewarming.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PrewarmPipelineReport {
    pub warmed_count: usize,
    pub used_pipeline_cache: bool,
    pub included_export: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RendererState, TexturePool, WgpuRenderEngine};
    use std::sync::{atomic::AtomicUsize, Arc};

    fn test_tempdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pm-pipe-cache-test-{}-{}-{}",
            tag,
            std::process::id(),
            PIPE_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pipeline_cache_blob_validates_key_checksum_and_128_mib_cap() {
        let key = sha256_bytes(b"adapter-a");
        let payload = vec![0x42u8; 4096];
        let wrapped = wrap_pipeline_cache_blob(PipelineCacheSlot::Ui, key, &payload).unwrap();
        let recovered = unwrap_pipeline_cache_blob(&wrapped, PipelineCacheSlot::Ui, key).unwrap();
        assert_eq!(recovered, payload);

        // Slot mismatch rejected
        assert!(unwrap_pipeline_cache_blob(&wrapped, PipelineCacheSlot::Worker, key).is_err());
        // Key mismatch rejected
        assert!(
            unwrap_pipeline_cache_blob(&wrapped, PipelineCacheSlot::Ui, sha256_bytes(b"adapter-b"))
                .is_err()
        );
        // Bit flip rejected
        let mut corrupt = wrapped.clone();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;
        assert!(unwrap_pipeline_cache_blob(&corrupt, PipelineCacheSlot::Ui, key).is_err());

        // >128 MiB rejected cleanly
        let oversized = vec![0u8; MAX_PIPELINE_CACHE_SLOT_BYTES as usize + 1];
        assert!(wrap_pipeline_cache_blob(PipelineCacheSlot::Ui, key, &oversized).is_err());
    }

    #[test]
    fn corrupt_pipeline_cache_on_disk_is_isolated_without_poisoning_renderer() {
        let dir = test_tempdir("corrupt");
        let engine = WgpuRenderEngine::new_with_cache_slot(PipelineCacheSlot::Ui, Some(dir.clone())).unwrap();
        assert_eq!(engine.renderer_state().unwrap(), RendererState::Ready);
        let report = engine.prewarm_pipelines(true).unwrap();
        assert!(report.warmed_count >= 15);
        engine.flush_pipeline_cache().unwrap();

        let saved_path = engine.context.pipeline_cache_path();
        drop(engine);

        if let Some(p) = saved_path {
            if p.exists() {
                fs::write(&p, b"GARBAGE_CORRUPT_HEADER").unwrap();
                let engine2 =
                    WgpuRenderEngine::new_with_cache_slot(PipelineCacheSlot::Ui, Some(dir.clone()))
                        .unwrap();
                assert_eq!(
                    engine2.renderer_state().unwrap(),
                    RendererState::Ready,
                    "corrupted PipelineCache must never force RendererState::Unavailable"
                );
                assert!(!p.exists(), "corrupt file should be moved aside cleanly");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_scope_guard_allows_reentrancy_and_serializes_threads() {
        let guard = Arc::new(Mutex::new(()));
        let active = Arc::new(AtomicUsize::new(0));
        let overlap = Arc::new(AtomicUsize::new(0));

        // Same-thread nesting must not deadlock
        {
            let outer = ValidationScopeGuard::acquire(77, &guard);
            let inner = ValidationScopeGuard::acquire(77, &guard);
            drop(inner);
            drop(outer);
        }

        let mut joins = Vec::new();
        for _ in 0..4 {
            let g = Arc::clone(&guard);
            let act = Arc::clone(&active);
            let ov = Arc::clone(&overlap);
            joins.push(std::thread::spawn(move || {
                for _ in 0..10 {
                    let _scope = ValidationScopeGuard::acquire(77, &g);
                    let prev = act.fetch_add(1, Ordering::SeqCst);
                    if prev > 0 {
                        ov.fetch_add(1, Ordering::SeqCst);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                    act.fetch_sub(1, Ordering::SeqCst);
                }
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
        assert_eq!(overlap.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn pipeline_asset_delta_rollback_preserves_peer_reservations() {
        let mut pool = TexturePool::new(1024 * 1024);
        pool.reserve_pipeline_asset_delta(1000).unwrap();
        pool.reserve_pipeline_asset_delta(2000).unwrap();
        assert_eq!(pool.pipeline_asset_bytes(), 3000);
        pool.rollback_pipeline_asset_delta(1000);
        assert_eq!(pool.pipeline_asset_bytes(), 2000);
    }
}
