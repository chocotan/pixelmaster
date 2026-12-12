//! Persistent L2 retouch request cache (`requestCache`) for `ExactSettledPreview`.
//!
//! Only `RetouchQualityClass::ExactSettledPreview` payloads read/write `CachePartition::RequestCache`.
//! `InteractiveApprox` stays in-memory only and `NativeExport` never serializes intermediate
//! buffers to disk (`bounded_export` streams end-to-end).

use super::features::{CachedFeatureDelta512, Roi};
use crate::cache_hub::{RequestCachePhase, SessionCacheHub};
use anyhow::{bail, ensure, Context, Result};
use pm_cache::{
    hash_canonical_f32_slice, sha256_bytes, CachePartition, CacheStore, PinLevel, PutBlobRequest,
};
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

struct CacheWorkTimer {
    hub: Arc<SessionCacheHub>,
    phase: RequestCachePhase,
    started: Instant,
}

impl CacheWorkTimer {
    fn new(hub: &Arc<SessionCacheHub>, phase: RequestCachePhase) -> Self {
        Self {
            hub: Arc::clone(hub),
            phase,
            started: Instant::now(),
        }
    }
}

impl Drop for CacheWorkTimer {
    fn drop(&mut self) {
        self.hub
            .record_request_cache_timing(self.phase, self.started.elapsed().as_secs_f64() * 1000.0);
    }
}

// Cache corruption/quota/IO failure is a recoverable miss; request cancellation is not.
fn recover_cache_error<T>(
    result: Result<T>,
    cancel: &crate::CancellationToken,
) -> Result<Option<T>> {
    cancel.check()?;
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.is::<crate::SdkCancellation>() => Err(error),
        Err(error) => {
            eprintln!("[pm-sdk] requestCache: {error:#}");
            Ok(None)
        }
    }
}

const REQUEST_CACHE_SCHEMA_VER: u32 = 2;
const REQUEST_CACHE_PRODUCER_REV: &str = "pm-retouch-req-v4-neutral-gray-endpoints";
const SPARSE_MAGIC: [u8; 8] = *b"PMRREQ1\0";
const TILED_MAGIC: [u8; 8] = *b"PMRTIL1\0";
const BLOCK_MAGIC: [u8; 8] = *b"PMRBLK1\0";
const MAX_REQUEST_BLOB_BYTES: u64 = 512 * 1024 * 1024;

struct PendingCompressBudget {
    used: AtomicU64,
    cap: u64,
}

struct PendingCompressLease {
    budget: Arc<PendingCompressBudget>,
    bytes: u64,
}

impl PendingCompressBudget {
    fn reserve(self: &Arc<Self>, bytes: u64) -> Result<PendingCompressLease> {
        self.used
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&next| next <= self.cap)
            })
            .map_err(|used| pm_cache::CacheQuotaBlocked {
                reason: format!(
                    "pending requestCache compression RAM budget: used={used}, add={bytes}, cap={}",
                    self.cap
                ),
            })?;
        Ok(PendingCompressLease {
            budget: Arc::clone(self),
            bytes,
        })
    }
}

impl Drop for PendingCompressLease {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

enum WritePayload {
    Sparse(Vec<CachedFeatureDelta512>),
    TiledFull { width: u32, height: u32, rgb: Arc<Vec<f32>> },
    TiledBlock { width: u32, height: u32, rgb: Arc<Vec<f32>> },
}

impl WritePayload {
    fn sizes(&self) -> Result<(PayloadKind, usize, u64)> {
        match self {
            Self::Sparse(entries) => {
                let bytes = sparse_payload_bytes(entries)?;
                let retained = (bytes as u64).checked_add(
                    (entries.len() as u64).checked_mul(1024).context("sparse metadata size overflow")?,
                ).context("sparse snapshot size overflow")?;
                Ok((PayloadKind::FeatureDelta512, bytes, retained))
            }
            Self::TiledFull { width, height, rgb } | Self::TiledBlock { width, height, rgb } => {
                let bytes = tiled_payload_bytes(*width, *height, rgb.len())?;
                let retained = (rgb.capacity() as u64).checked_mul(4).context("tiled snapshot size overflow")?;
                let kind = if matches!(self, Self::TiledFull { .. }) {
                    PayloadKind::EndpointRgb
                } else {
                    PayloadKind::TiledBlockRgb
                };
                Ok((kind, bytes, retained))
            }
        }
    }
}

struct SparseWriteJob {
    key: PersistentRetouchKey,
    payload: WritePayload,
    cancel: crate::CancellationToken,
    stamp: crate::OperationStamp,
    queued_at: Instant,
    _ram: PendingCompressLease,
}

enum SparseWriteMessage {
    Write(SparseWriteJob),
    #[cfg(test)]
    Flush(mpsc::Sender<()>),
}

/// Cumulative per-hub worker counters; background work is never attributed to a foreground render.
#[derive(Clone, Debug, Default)]
pub(crate) struct RequestCacheWriteStats {
    pub accepted: u64,
    pub rejected: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub queue_wait_ms: f64,
    pub background_ms: f64,
    pub last_error: Option<String>,
}

/// One worker per cache hub; queued + active sparse/tiled snapshots share the process-wide 128 MiB cap.
/// Closing the sender drains accepted writes and joins the worker before the hub is destroyed.
pub(crate) struct SparseDeltaPersistence {
    sender: Option<mpsc::SyncSender<SparseWriteMessage>>,
    worker: Option<JoinHandle<()>>,
    store: Arc<CacheStore>,
    budget: Arc<PendingCompressBudget>,
    stats: Arc<Mutex<RequestCacheWriteStats>>,
}

impl SparseDeltaPersistence {
    pub(crate) fn new(store: Arc<CacheStore>) -> Result<Self> {
        static BUDGET: OnceLock<Arc<PendingCompressBudget>> = OnceLock::new();
        let budget = BUDGET.get_or_init(|| {
            let cap = (crate::cache_hub::system_total_ram_bytes() / 32)
                .clamp(pm_cache::PENDING_COMPRESS_RAM_CAP_BYTES, 512 * 1024 * 1024);
            Arc::new(PendingCompressBudget {
                used: AtomicU64::new(0),
                cap,
            })
        });
        Self::with_budget_and_depth(store, Arc::clone(budget), 16)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn with_budget(store: Arc<CacheStore>, budget: Arc<PendingCompressBudget>) -> Result<Self> {
        Self::with_budget_and_depth(store, budget, 4)
    }

    fn with_budget_and_depth(
        store: Arc<CacheStore>,
        budget: Arc<PendingCompressBudget>,
        queue_depth: usize,
    ) -> Result<Self> {
        let (sender, receiver) = mpsc::sync_channel(queue_depth);
        let stats = Arc::new(Mutex::new(RequestCacheWriteStats::default()));
        let worker_stats = Arc::clone(&stats);
        let worker_store = Arc::clone(&store);
        let worker = std::thread::Builder::new()
            .name("pm-request-cache".into())
            .spawn(move || {
                while let Ok(message) = receiver.recv() {
                    match message {
                        SparseWriteMessage::Write(job) => {
                            let started = Instant::now();
                            let queue_ms = job.queued_at.elapsed().as_secs_f64() * 1000.0;
                            let check = || job.cancel.check_stamp(&job.stamp);
                            let result = match &job.payload {
                                WritePayload::Sparse(entries) => put_sparse_feature_deltas(
                                    &worker_store, &job.key, entries, PinLevel::SoftProject, &check,
                                ),
                                WritePayload::TiledFull { width, height, rgb } => put_tiled_full_endpoint(
                                    &worker_store, &job.key, *width, *height, rgb, PinLevel::SoftProject, &check,
                                ),
                                WritePayload::TiledBlock { width, height, rgb } => put_tiled_block(
                                    &worker_store, &job.key, *width, *height, rgb, PinLevel::SoftProject, &check,
                                ),
                            };
                            let background_ms = started.elapsed().as_secs_f64() * 1000.0;
                            let mut stats = worker_stats.lock().unwrap_or_else(|p| p.into_inner());
                            stats.queue_wait_ms += queue_ms;
                            stats.background_ms += background_ms;
                            let outcome = match result {
                                Ok(()) => { stats.completed += 1; "completed" }
                                Err(error) => {
                                    let outcome = if error.is::<crate::SdkCancellation>() {
                                        stats.cancelled += 1;
                                        "cancelled"
                                    } else {
                                        stats.failed += 1;
                                        "failed"
                                    };
                                    stats.last_error = Some(format!(
                                        "persist kind={:?} key={} source={:02x?}: {error:#}",
                                        job.key.payload_kind, job.key.blob_key(), job.key.source_sha256,
                                    ));
                                    outcome
                                }
                            };
                            eprintln!(
                                "[pm-sdk] requestCache background kind={:?} outcome={outcome} queue_ms={queue_ms:.3} background_ms={background_ms:.3}{}",
                                job.key.payload_kind,
                                if outcome == "completed" { String::new() } else { format!(" error={}", stats.last_error.as_deref().unwrap_or("")) },
                            );
                        }
                        #[cfg(test)]
                        SparseWriteMessage::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            })
            .context("start requestCache worker")?;
        Ok(Self { sender: Some(sender), worker: Some(worker), store, budget, stats })
    }

    pub(crate) fn stats(&self) -> RequestCacheWriteStats {
        self.stats.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn rejected(&self, error: &anyhow::Error) {
        let mut stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
        stats.rejected += 1;
        stats.last_error = Some(format!("best-effort persist rejected: {error:#}"));
    }

    /// No disk reservation: reject unwritable volume/oversize payload before constructing a cache key.
    fn preflight(&self, payload_bytes: usize) -> Result<()> {
        let result = self.store.preflight_blob_write(
            CachePartition::RequestCache, REQUEST_BLOB_KEY_LEN, payload_bytes,
        ).map(|_| ());
        if let Err(error) = &result { self.rejected(error); }
        result
    }

    fn enqueue(
        &self,
        key: PersistentRetouchKey,
        entries: &[CachedFeatureDelta512],
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        if entries.is_empty() { return Ok(()); }
        self.enqueue_payload(key, WritePayload::Sparse(entries.to_vec()), cancel)
    }

    fn enqueue_payload(
        &self,
        key: PersistentRetouchKey,
        payload: WritePayload,
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        let stamp = cancel.operation_stamp();
        cancel.check_stamp(&stamp)?;
        if !key.is_persistable() { return Ok(()); }
        let result = (|| {
            let (kind, payload_bytes, retained_bytes) = payload.sizes()?;
            ensure!(kind == key.payload_kind, "requestCache payload/key kind mismatch");
            let worker_bytes = pm_cache::blob::estimate_streaming_ram_bytes(payload_bytes);
            // Sparse streams directly; tiled payloads still retain their encoded Vec while writing.
            let encoded_bytes = if matches!(payload, WritePayload::Sparse(_)) { 0 } else { payload_bytes as u64 };
            let ram_bytes = retained_bytes
                .checked_add(encoded_bytes)
                .and_then(|bytes| bytes.checked_add(worker_bytes))
                .and_then(|bytes| bytes.checked_add(64 * 1024)) // f32 little-endian batch
                .and_then(|bytes| bytes.checked_add(std::mem::size_of::<SparseWriteJob>() as u64))
                .context("pending requestCache compression size overflow")?;
            let ram = self.budget.reserve(ram_bytes)?;
            let job = SparseWriteJob {
                key, payload, cancel: cancel.clone(), stamp: stamp.clone(),
                queued_at: Instant::now(), _ram: ram,
            };
            match self.sender.as_ref().context("requestCache worker closed")?
                .try_send(SparseWriteMessage::Write(job))
            {
                Ok(()) => Ok(()),
                Err(error) => bail!("requestCache queue unavailable: {error}"),
            }
        })();
        match &result {
            Ok(()) => self.stats.lock().unwrap_or_else(|p| p.into_inner()).accepted += 1,
            Err(error) => self.rejected(error),
        }
        result?;
        cancel.check_stamp(&stamp)
    }

    #[cfg(test)]
    pub(crate) fn flush(&self) {
        let (done, received) = mpsc::channel();
        self.sender.as_ref().unwrap()
            .send(SparseWriteMessage::Flush(done)).unwrap();
        received.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
    }
}

impl Drop for SparseDeltaPersistence {
    fn drop(&mut self) {
        self.sender.take();
        if self.worker.take().is_some_and(|worker| worker.join().is_err()) {
            let diagnostic = "requestCache worker panicked while shutting down".to_string();
            eprintln!("[pm-sdk] requestCache: {diagnostic}");
            let mut stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
            stats.failed += 1;
            stats.last_error = Some(diagnostic);
        }
    }
}

const REQUEST_BLOB_KEY_LEN: usize = "retouchreq-".len() + 64;

fn tiled_payload_bytes(width: u32, height: u32, len: usize) -> Result<usize> {
    let expected = (width as usize).checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3)).context("tiled extent overflow")?;
    ensure!(len == expected, "tiled rgb buffer length mismatch");
    len.checked_mul(4).and_then(|bytes| bytes.checked_add(24)).context("tiled payload size overflow")
}

fn sparse_payload_bytes(entries: &[CachedFeatureDelta512]) -> Result<usize> {
    let mut bytes = 44usize;
    for entry in entries {
        bytes = bytes.checked_add(27).context("sparse entry size overflow")?;
        for values in [
            Some(entry.delta_512.as_ref()),
            Some(entry.mask_512.as_ref()),
            entry.wocan_512.as_deref(),
            entry.multihead_masks_512.as_deref(),
            entry.high_freq_512.as_deref(),
        ].into_iter().flatten() {
            bytes = bytes.checked_add(std::mem::size_of_val(values)).context("sparse f32 size overflow")?;
        }
        for values in [&entry.wocan_512, &entry.multihead_masks_512, &entry.high_freq_512] {
            if values.is_some() {
                bytes = bytes.checked_add(8).context("sparse option size overflow")?;
            }
        }
    }
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize)]
#[repr(u8)]
pub(crate) enum RetouchQualityClass {
    InteractiveApprox = 0,
    ExactSettledPreview = 1,
    NativeExport = 2,
}

impl RetouchQualityClass {
    #[inline]
    pub const fn is_persistable(self) -> bool {
        matches!(self, Self::ExactSettledPreview)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize)]
#[repr(u8)]
pub(crate) enum PayloadKind {
    FeatureDelta512 = 1,
    EndpointRgb = 2,
    TiledBlockRgb = 3,
}

/// Complete domain-and-model identity key protecting persistent `requestCache` from false hits.
#[derive(Clone, Debug, Eq, Hash, PartialEq, serde::Serialize)]
pub(crate) struct PersistentRetouchKey {
    pub quality_class: RetouchQualityClass,
    pub source_sha256: [u8; 32],
    pub decoded_base_identity: [u8; 32],
    pub analysis_component_identities: [u8; 32],
    pub l1_identity: [u8; 32],
    pub effective_mask_identity: [u8; 32],
    pub actual_model_sha256: [u8; 32],
    pub external_weights_sha256: Option<[u8; 32]>,
    pub execution_contract: [u8; 32],
    pub upstream_identity: [u8; 32],
    pub roi_manifest_identity: [u8; 32],
    pub payload_kind: PayloadKind,
}

impl PersistentRetouchKey {
    /// Strict contract guard: only `ExactSettledPreview` may touch persistent `requestCache`.
    pub const fn is_persistable(&self) -> bool {
        matches!(self.quality_class, RetouchQualityClass::ExactSettledPreview)
    }

    pub fn canonical_upstream_digest(upstream: &[f32]) -> Result<[u8; 32]> {
        Ok(hash_canonical_f32_slice(upstream)?.0)
    }

    pub fn blob_key(&self) -> String {
        let mut buf = Vec::with_capacity(512);
        buf.extend_from_slice(&REQUEST_CACHE_SCHEMA_VER.to_le_bytes());
        let rev_bytes = REQUEST_CACHE_PRODUCER_REV.as_bytes();
        buf.extend_from_slice(&(rev_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(rev_bytes);
        buf.push(self.quality_class as u8);
        buf.extend_from_slice(&self.source_sha256);
        buf.extend_from_slice(&self.decoded_base_identity);
        buf.extend_from_slice(&self.analysis_component_identities);
        buf.extend_from_slice(&self.l1_identity);
        buf.extend_from_slice(&self.effective_mask_identity);
        buf.extend_from_slice(&self.actual_model_sha256);
        match self.external_weights_sha256 {
            Some(ext) => {
                buf.push(1);
                buf.extend_from_slice(&ext);
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&self.execution_contract);
        buf.extend_from_slice(&self.upstream_identity);
        buf.extend_from_slice(&self.roi_manifest_identity);
        buf.push(self.payload_kind as u8);

        let digest = sha256_bytes(&buf);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        format!("retouchreq-{hex}")
    }
}

/// Full geometric & mask manifest hash for sparse ROI stages (never `roi_idx` alone).
pub(crate) fn compute_sparse_roi_manifest_identity(
    rois: &[Roi],
    origin: [u32; 2],
    canvas: (u32, u32),
    edge: usize,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64 + rois.len() * 48);
    buf.extend_from_slice(&origin[0].to_le_bytes());
    buf.extend_from_slice(&origin[1].to_le_bytes());
    buf.extend_from_slice(&canvas.0.to_le_bytes());
    buf.extend_from_slice(&canvas.1.to_le_bytes());
    buf.extend_from_slice(&(edge as u64).to_le_bytes());
    buf.extend_from_slice(&(rois.len() as u64).to_le_bytes());
    for (idx, roi) in rois.iter().enumerate() {
        buf.extend_from_slice(&(idx as u32).to_le_bytes());
        for coord in roi.rect {
            buf.extend_from_slice(&coord.to_le_bytes());
        }
        buf.extend_from_slice(&(roi.slot as u32).to_le_bytes());
        buf.extend_from_slice(&(roi.semantic as u32).to_le_bytes());
        buf.push(u8::from(roi.iris));
        let (mode_tag, mode_arg) = roi.mode.encode_parts();
        buf.push(mode_tag);
        buf.extend_from_slice(&mode_arg.to_le_bytes());
    }
    sha256_bytes(&buf)
}

pub(crate) fn compute_preview_endpoint_manifest_identity(
    canvas: (u32, u32),
    need_rect: Option<[u32; 4]>,
    mask_slot: usize,
    coord_space: &str,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&canvas.0.to_le_bytes());
    buf.extend_from_slice(&canvas.1.to_le_bytes());
    buf.extend_from_slice(&(mask_slot as u32).to_le_bytes());
    match need_rect {
        Some(r) => {
            buf.push(1);
            for coord in r {
                buf.extend_from_slice(&coord.to_le_bytes());
            }
        }
        None => buf.push(0),
    }
    buf.extend_from_slice(coord_space.as_bytes());
    sha256_bytes(&buf)
}

pub(crate) fn compute_tiled_block_manifest_identity(
    full_w: u32,
    full_h: u32,
    gx: u32,
    gy: u32,
    blk_w: u32,
    blk_h: u32,
    core: u32,
    halo: u32,
) -> [u8; 32] {
    let mut buf = [0u8; 32];
    for (slot, val) in [full_w, full_h, gx, gy, blk_w, blk_h, core, halo]
        .into_iter()
        .enumerate()
    {
        buf[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    sha256_bytes(&buf)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_execution_contract_digest(
    stage_key: &str,
    canvas: (u32, u32),
    full: (u32, u32),
    edge: usize,
    core: u32,
    halo: u32,
    multihead_6ch: bool,
    normalize_multi_roi: bool,
    coord_space: &str,
    ep_id: &str,
    provider_id: &str,
    tiling_mode: &str,
    producer_ver: &str,
) -> [u8; 32] {
    let mut buf = Vec::with_capacity(160);
    buf.extend_from_slice(producer_ver.as_bytes());
    buf.push(0);
    buf.extend_from_slice(stage_key.as_bytes());
    buf.push(0);
    buf.extend_from_slice(ep_id.as_bytes());
    buf.push(0);
    buf.extend_from_slice(provider_id.as_bytes());
    buf.push(0);
    buf.extend_from_slice(tiling_mode.as_bytes());
    buf.push(0);
    for val in [canvas.0, canvas.1, full.0, full.1, edge as u32, core, halo] {
        buf.extend_from_slice(&val.to_le_bytes());
    }
    buf.push(u8::from(multihead_6ch));
    buf.push(u8::from(normalize_multi_roi));
    buf.extend_from_slice(coord_space.as_bytes());
    sha256_bytes(&buf)
}

struct CursorReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    check: &'a dyn Fn() -> Result<()>,
}

impl<'a> CursorReader<'a> {
    fn new(bytes: &'a [u8], check: &'a dyn Fn() -> Result<()>) -> Self {
        Self {
            bytes,
            pos: 0,
            check,
        }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("requestCache length overflow")?;
        if end > self.bytes.len() {
            bail!("unexpected EOF in requestCache payload");
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }

    fn f32_vec(&mut self) -> Result<Vec<f32>> {
        (self.check)()?;
        let count = usize::try_from(self.u64()?).context("f32 count exceeds address space")?;
        let raw = self.take(count.checked_mul(4).context("f32 byte length overflow")?)?;
        let mut out = Vec::with_capacity(count);
        for batch in raw.chunks(64 * 1024) {
            (self.check)()?;
            for chunk in batch.chunks_exact(4) {
                out.push(f32::from_le_bytes(chunk.try_into()?));
            }
        }
        Ok(out)
    }

    fn opt_f32_vec(&mut self) -> Result<Option<Vec<f32>>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.f32_vec()?)),
            other => bail!("invalid option tag {other}"),
        }
    }
}

fn write_f32_slice(out: &mut dyn Write, slice: &[f32], check: &dyn Fn() -> Result<()>) -> Result<()> {
    check()?;
    out.write_all(&(slice.len() as u64).to_le_bytes())?;
    let mut raw = [0u8; 64 * 1024];
    for batch in slice.chunks(raw.len() / 4) {
        check()?;
        for (&value, bytes) in batch.iter().zip(raw.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        out.write_all(&raw[..batch.len() * 4])?;
    }
    Ok(())
}

fn write_opt_f32_slice(
    out: &mut dyn Write,
    slice: Option<&[f32]>,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    match slice {
        None => out.write_all(&[0])?,
        Some(s) => {
            out.write_all(&[1])?;
            write_f32_slice(out, s, check)?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn encode_sparse_deltas(
    rois_digest: [u8; 32],
    entries: &[CachedFeatureDelta512],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(sparse_payload_bytes(entries)?);
    write_sparse_deltas(&mut out, rois_digest, entries, check)?;
    Ok(out)
}

fn write_sparse_deltas(
    out: &mut dyn Write,
    rois_digest: [u8; 32],
    entries: &[CachedFeatureDelta512],
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    out.write_all(&SPARSE_MAGIC)?;
    out.write_all(&rois_digest)?;
    out.write_all(&(entries.len() as u32).to_le_bytes())?;
    for entry in entries {
        check()?;
        out.write_all(&(entry.roi_idx as u32).to_le_bytes())?;
        out.write_all(&(entry.edge as u32).to_le_bytes())?;
        write_f32_slice(out, &entry.delta_512, check)?;
        write_f32_slice(out, &entry.mask_512, check)?;
        write_opt_f32_slice(out, entry.wocan_512.as_deref(), check)?;
        write_opt_f32_slice(out, entry.multihead_masks_512.as_deref(), check)?;
        write_opt_f32_slice(out, entry.high_freq_512.as_deref(), check)?;
    }
    Ok(())
}

pub(crate) fn decode_sparse_deltas(
    bytes: &[u8],
    expected_rois_digest: [u8; 32],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<CachedFeatureDelta512>> {
    check()?;
    let mut rd = CursorReader::new(bytes, check);
    ensure!(rd.take(8)? == SPARSE_MAGIC, "bad sparse requestCache magic");
    ensure!(
        rd.take(32)? == expected_rois_digest,
        "sparse roi manifest digest mismatch"
    );
    let count = rd.u32()? as usize;
    ensure!(count <= bytes.len().saturating_sub(rd.pos) / 27, "sparse entry count exceeds payload");
    let mut entries = Vec::new();
    for _ in 0..count {
        check()?;
        let roi_idx = rd.u32()? as usize;
        let edge = rd.u32()? as usize;
        let delta_512 = rd.f32_vec()?;
        let mask_512 = rd.f32_vec()?;
        let wocan_512 = rd.opt_f32_vec()?;
        let multihead_masks_512 = rd.opt_f32_vec()?;
        let high_freq_512 = rd.opt_f32_vec()?;
        let pixels = edge.checked_mul(edge).filter(|&pixels| pixels > 0).context("invalid sparse extent")?;
        let rgb_len = pixels.checked_mul(3).context("sparse rgb extent overflow")?;
        ensure!(delta_512.len() == rgb_len && mask_512.len() == pixels, "sparse delta/mask length mismatch");
        ensure!(wocan_512.as_ref().is_none_or(|v| v.len() == pixels), "sparse wocan length mismatch");
        ensure!(multihead_masks_512.as_ref().is_none_or(|v| v.len() == rgb_len), "sparse multihead length mismatch");
        ensure!(high_freq_512.as_ref().is_none_or(|v| v.len() == rgb_len), "sparse high frequency length mismatch");
        entries.push(CachedFeatureDelta512 {
            roi_idx,
            edge,
            delta_512: delta_512.into(),
            mask_512: mask_512.into(),
            wocan_512: wocan_512.map(Into::into),
            multihead_masks_512: multihead_masks_512.map(Into::into),
            high_freq_512: high_freq_512.map(Into::into),
        });
    }
    ensure!(rd.pos == bytes.len(), "trailing bytes in sparse requestCache payload");
    Ok(entries)
}

#[cfg(test)]
thread_local! {
    static TILED_ENCODE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn encode_tiled_full_endpoint(
    width: u32,
    height: u32,
    rgb: &[f32],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    #[cfg(test)]
    TILED_ENCODE_CALLS.with(|calls| calls.set(calls.get() + 1));
    check()?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(3))
        .context("endpoint extent overflow")?;
    ensure!(rgb.len() == expected, "endpoint rgb buffer length mismatch");
    let mut out = Vec::with_capacity(tiled_payload_bytes(width, height, rgb.len())?);
    out.extend_from_slice(&TILED_MAGIC);
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    write_f32_slice(&mut out, rgb, check)?;
    Ok(out)
}

pub(crate) fn decode_tiled_full_endpoint(
    bytes: &[u8],
    expected_w: u32,
    expected_h: u32,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<f32>> {
    check()?;
    let mut rd = CursorReader::new(bytes, check);
    ensure!(rd.take(8)? == TILED_MAGIC, "bad tiled endpoint magic");
    let w = rd.u32()?;
    let h = rd.u32()?;
    ensure!(w == expected_w && h == expected_h, "tiled endpoint dimensions mismatch");
    let rgb = rd.f32_vec()?;
    ensure!(
        rgb.len() == (w as usize) * (h as usize) * 3,
        "decoded endpoint pixel length mismatch"
    );
    ensure!(rd.pos == bytes.len(), "trailing bytes in tiled endpoint payload");
    Ok(rgb)
}

pub(crate) fn encode_tiled_block(
    blk_w: u32,
    blk_h: u32,
    rgb: &[f32],
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    #[cfg(test)]
    TILED_ENCODE_CALLS.with(|calls| calls.set(calls.get() + 1));
    check()?;
    ensure!(
        rgb.len() == (blk_w as usize) * (blk_h as usize) * 3,
        "block pixel length mismatch"
    );
    let mut out = Vec::with_capacity(tiled_payload_bytes(blk_w, blk_h, rgb.len())?);
    out.extend_from_slice(&BLOCK_MAGIC);
    out.extend_from_slice(&blk_w.to_le_bytes());
    out.extend_from_slice(&blk_h.to_le_bytes());
    write_f32_slice(&mut out, rgb, check)?;
    Ok(out)
}

pub(crate) fn decode_tiled_block(
    bytes: &[u8],
    expected_w: u32,
    expected_h: u32,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<f32>> {
    check()?;
    let mut rd = CursorReader::new(bytes, check);
    ensure!(rd.take(8)? == BLOCK_MAGIC, "bad block magic");
    let w = rd.u32()?;
    let h = rd.u32()?;
    ensure!(w == expected_w && h == expected_h, "tiled block dimensions mismatch");
    let rgb = rd.f32_vec()?;
    ensure!(
        rgb.len() == (w as usize) * (h as usize) * 3,
        "decoded block pixel length mismatch"
    );
    ensure!(rd.pos == bytes.len(), "trailing bytes in tiled block payload");
    Ok(rgb)
}

pub(crate) fn put_sparse_feature_deltas(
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
    store.preflight_blob_write(CachePartition::RequestCache, REQUEST_BLOB_KEY_LEN, payload_len)?;
    check()?;
    let blob_key = key.blob_key();
    store.put_blob_stream_with_check(pm_cache::store::PutBlobStreamRequest {
        blob_key: &blob_key,
        partition: CachePartition::RequestCache,
        manifest_bytes: blob_key.as_bytes(),
        payload_len,
        pin_level,
        epoch: 1,
    }, check, |out| write_sparse_deltas(out, key.roi_manifest_identity, entries, check))?;
    Ok(())
}

pub(crate) fn get_sparse_feature_deltas(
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

pub(crate) fn put_tiled_full_endpoint(
    store: &CacheStore,
    key: &PersistentRetouchKey,
    width: u32,
    height: u32,
    rgb: &[f32],
    pin_level: PinLevel,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    if !key.is_persistable() || key.payload_kind != PayloadKind::EndpointRgb {
        return Ok(());
    }
    store.preflight_blob_write(CachePartition::RequestCache, REQUEST_BLOB_KEY_LEN, tiled_payload_bytes(width, height, rgb.len())?)?;
    check()?;
    let blob_key = key.blob_key();
    let payload = encode_tiled_full_endpoint(width, height, rgb, check)?;
    store.put_blob_with_check(PutBlobRequest {
        blob_key: &blob_key,
        partition: CachePartition::RequestCache,
        manifest_bytes: blob_key.as_bytes(),
        payload: &payload,
        pin_level,
        epoch: 1,
    }, check)?;
    Ok(())
}

pub(crate) fn get_tiled_full_endpoint(
    cache: &crate::execution::CacheManager,
    store: &CacheStore,
    key: &PersistentRetouchKey,
    width: u32,
    height: u32,
    check: &dyn Fn() -> Result<()>,
    observation: Option<&crate::execution::CacheObservation>,
) -> Result<Option<Vec<f32>>> {
    check()?;
    if !key.is_persistable() || key.payload_kind != PayloadKind::EndpointRgb {
        return Ok(None);
    }
    restore_persistent_payload(cache, store, key, check, observation, |payload| {
        decode_tiled_full_endpoint(payload, width, height, check)
    })
}

pub(crate) fn put_tiled_block(
    store: &CacheStore,
    key: &PersistentRetouchKey,
    blk_w: u32,
    blk_h: u32,
    rgb: &[f32],
    pin_level: PinLevel,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    if !key.is_persistable() || key.payload_kind != PayloadKind::TiledBlockRgb {
        return Ok(());
    }
    store.preflight_blob_write(CachePartition::RequestCache, REQUEST_BLOB_KEY_LEN, tiled_payload_bytes(blk_w, blk_h, rgb.len())?)?;
    check()?;
    let blob_key = key.blob_key();
    let payload = encode_tiled_block(blk_w, blk_h, rgb, check)?;
    store.put_blob_with_check(PutBlobRequest {
        blob_key: &blob_key,
        partition: CachePartition::RequestCache,
        manifest_bytes: blob_key.as_bytes(),
        payload: &payload,
        pin_level,
        epoch: 1,
    }, check)?;
    Ok(())
}

pub(crate) fn get_tiled_block(
    cache: &crate::execution::CacheManager,
    store: &CacheStore,
    key: &PersistentRetouchKey,
    blk_w: u32,
    blk_h: u32,
    check: &dyn Fn() -> Result<()>,
    observation: Option<&crate::execution::CacheObservation>,
) -> Result<Option<Vec<f32>>> {
    check()?;
    if !key.is_persistable() || key.payload_kind != PayloadKind::TiledBlockRgb {
        return Ok(None);
    }
    restore_persistent_payload(cache, store, key, check, observation, |payload| {
        decode_tiled_block(payload, blk_w, blk_h, check)
    })
}

fn restore_persistent_payload<T>(
    cache: &crate::execution::CacheManager, store: &CacheStore, key: &PersistentRetouchKey,
    check: &dyn Fn() -> Result<()>, observation: Option<&crate::execution::CacheObservation>,
    restore: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<Option<T>> {
    let blob_key = key.blob_key();
    let result = cache.acquire_disk(store, crate::execution::DiskArtifactRequest {
        blob_key: &blob_key, manifest: blob_key.as_bytes(), epoch: 1,
        max_logical_bytes: MAX_REQUEST_BLOB_BYTES, quality: crate::execution::MaterialQuality::Exact,
    }, check, restore);
    if let Some(observation) = observation {
        use crate::execution::{CacheAccess, LookupRequest, MaterialIdentity, MaterialLookup};
        let output = result.as_ref().ok().and_then(|lease| lease.as_ref()).map(|lease|
            MaterialIdentity::Native { artifact: None, descriptor: serde_json::json!({
                "blobKey": blob_key, "contentDigest": lease.content_digest, "epoch": 1}) });
        observation.record_native(MaterialLookup {
            request: LookupRequest::Native { store: "retouch/requestCache", key: serde_json::json!({
                "blobKey": blob_key, "dependencies": key}) },
            access: result.as_ref().ok().map(|lease| if lease.is_some() { CacheAccess::Hit } else { CacheAccess::Produced }),
            output,
        });
    }
    result.map(|lease| lease.map(crate::execution::DiskArtifactLease::into_value))
}

use super::params::{l1_params_for_zones, non_face_l1_params};
use super::registry::{
    is_non_face_feature_stage, is_tiled_stage, stage_domains, stage_warp_footprint, DomainMask,
    ExecKind, StageId, COUNT,
};
use super::{Cache, Pixels, TiledBlockKey, View, CORE, HALO};
use super::sync_prebake::{compute_region_stage_closure, ClosureCompleteness};
use crate::{AdjustParams, Session};
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuBudgetCoordinator, GpuConsumerKind, GpuPriority, GpuReservationLease,
    GpuReservationRequest,
};

#[derive(Clone, Copy)]
pub(super) struct PersistentStageCtx<'a> {
    pub params: &'a AdjustParams,
    pub strengths: &'a [f32; COUNT],
    pub canvas: (u32, u32),
    pub full: (u32, u32),
    pub view: View,
    pub interactive: bool,
    pub any_features: bool,
    pub dir: Option<&'a std::path::Path>,
}

impl Session {
    fn effective_quality_class(&self, ctx: &PersistentStageCtx<'_>) -> RetouchQualityClass {
        #[cfg(feature = "wgpu-backend")]
        let private_export = self.retouch.is_private_export();
        #[cfg(not(feature = "wgpu-backend"))]
        let private_export = false;
        if private_export || matches!(ctx.view, View::Full) {
            RetouchQualityClass::NativeExport
        } else if ctx.interactive {
            RetouchQualityClass::InteractiveApprox
        } else {
            RetouchQualityClass::ExactSettledPreview
        }
    }

    fn ensure_source_sha256_for_cache(&self) -> Option<[u8; 32]> {
        if let Some(d) = self.doc.source_sha256 {
            return Some(d);
        }
        let path = self.doc.path.as_deref()?;
        self.cache_hub.source_sha256(path).ok()
    }

    fn decoded_base_identity_digest(&self, profile_amount: f32) -> [u8; 32] {
        let mut buf = Vec::with_capacity(128);
        if let Some(d) = &self.doc.decoded {
            buf.extend_from_slice(&d.width.to_le_bytes());
            buf.extend_from_slice(&d.height.to_le_bytes());
            buf.extend_from_slice(d.format.as_bytes());
            buf.push(u8::from(self.doc.raw_color_meta.is_some()));
            if let Some(wb) = &d.as_shot_wb {
                buf.extend_from_slice(&wb.kelvin.to_le_bytes());
                buf.extend_from_slice(&wb.tint.to_le_bytes());
            }
        }
        if let Some(meta) = &self.doc.raw_color_meta {
            if let Ok(encoded) = serde_json::to_vec(meta) {
                buf.extend_from_slice(&encoded);
            }
        }
        #[cfg(feature = "wgpu-backend")]
        buf.push(u8::from(self.sync.raw_owned.has_source()));
        match self.doc.dcp_content_sha256 {
            Some(d) => {
                buf.push(1);
                buf.extend_from_slice(&d);
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&profile_amount.to_bits().to_le_bytes());
        sha256_bytes(&buf)
    }

    fn analysis_component_digest(&self) -> Option<[u8; 32]> {
        self.doc
            .analysis
            .as_ref()
            .map(|analysis| self.cache_hub.analysis_component_digest_cached(analysis))
    }

    fn l1_identity_digest(&self, params: &AdjustParams, stage: usize) -> [u8; 32] {
        let mut buf = Vec::with_capacity(256);
        let footprint = stage_warp_footprint(stage);
        buf.push(footprint.0);
        let l1 = if is_non_face_feature_stage(stage) {
            buf.push(1);
            non_face_l1_params(params)
        } else {
            buf.push(0);
            l1_params_for_zones(params, footprint)
        };
        if let Ok(encoded) = serde_json::to_vec(&l1) {
            buf.extend_from_slice(&encoded);
        }
        match self.doc.dcp_content_sha256 {
            Some(d) => {
                buf.push(1);
                buf.extend_from_slice(&d);
            }
            None => buf.push(0),
        }
        buf.extend_from_slice(&params.profile_amount.to_bits().to_le_bytes());
        buf.extend_from_slice(&params.active_face.to_bits().to_le_bytes());
        buf.extend_from_slice(&params.ai_denoise_amount.to_bits().to_le_bytes());
        buf.extend_from_slice(&self.doc.remove_ops_digest);
        sha256_bytes(&buf)
    }

    fn effective_mask_digest(&self, params: &AdjustParams) -> [u8; 32] {
        let mut buf = Vec::with_capacity(64);
        buf.push(u8::from(params.makeup_protect > 0.5));
        buf.extend_from_slice(&params.active_face.to_bits().to_le_bytes());
        let cm = *self
            .doc
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        buf.extend_from_slice(&cm);
        sha256_bytes(&buf)
    }

    fn build_persistent_key(
        &self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        expected_up: &[f32],
        coord_space: &str,
        payload_kind: PayloadKind,
        roi_manifest_identity: [u8; 32],
    ) -> Option<PersistentRetouchKey> {
        let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Key);
        let quality_class = self.effective_quality_class(ctx);
        if !quality_class.is_persistable() {
            return None;
        }
        let dir = ctx.dir?;
        let source_sha256 = self.ensure_source_sha256_for_cache()?;
        let analysis_component_identities = self.analysis_component_digest()?;
        let stage_id = StageId::from_index(stage)?;
        let preset = stage_id.spec().preset;
        let paths = pm_ai::model_paths::resolve_retouch_paths(dir, preset.key());
        let (actual_model_sha256, external_weights_sha256) =
            self.cache_hub.model_digests(&paths.model).ok()?;

        let (edge, multihead_6ch, normalize_multi_roi, tiling_mode) = match stage_id.spec().exec {
            ExecKind::RoiPatch {
                edge,
                normalize_multi_roi,
            } => (
                edge,
                stage_id == StageId::BlemishMultiHead,
                normalize_multi_roi,
                "single_pass",
            ),
            ExecKind::TiledFullFrame { .. } => (CORE as usize, false, false, "tiled"),
        };
        let gpu_coord = self.cache_hub.gpu_coordinator();
        let provider_id = gpu_coord.device_key().canonical_uuid_or_key();
        let ep_id = if self.config.backend == crate::config::Backend::Cpu
            || std::env::var_os("PM_AI_CPU").is_some()
        {
            "cpu"
        } else {
            #[cfg(target_os = "macos")]
            {
                "coreml"
            }
            #[cfg(not(target_os = "macos"))]
            {
                "cuda"
            }
        };
        let execution_contract = compute_execution_contract_digest(
            preset.key(),
            ctx.canvas,
            ctx.full,
            edge,
            CORE,
            HALO,
            multihead_6ch,
            normalize_multi_roi,
            coord_space,
            ep_id,
            &provider_id,
            tiling_mode,
            REQUEST_CACHE_PRODUCER_REV,
        );
        let upstream_identity = PersistentRetouchKey::canonical_upstream_digest(expected_up).ok()?;

        Some(PersistentRetouchKey {
            quality_class,
            source_sha256,
            decoded_base_identity: self.decoded_base_identity_digest(ctx.params.profile_amount),
            analysis_component_identities,
            l1_identity: self.l1_identity_digest(ctx.params, stage),
            effective_mask_identity: self.effective_mask_digest(ctx.params),
            actual_model_sha256,
            external_weights_sha256,
            execution_contract,
            upstream_identity,
            roi_manifest_identity,
            payload_kind,
        })
    }

    pub(super) fn try_load_persistent_feature_delta(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        expected_up: &[f32],
    ) -> Result<Option<Vec<CachedFeatureDelta512>>> {
        self.cancel.check()?;
        let prepared = (|| {
            let store = self.cache_hub.store()?.clone();
            let stage_id = StageId::from_index(stage)?;
            let edge = match stage_id.spec().exec {
                ExecKind::RoiPatch { edge, .. } => edge,
                ExecKind::TiledFullFrame { .. } => return None,
            };
            let roi_manifest_identity = {
                let cache = self.retouch.cache_mut(ctx.view)?;
                let feat = cache.features.as_ref()?;
                compute_sparse_roi_manifest_identity(feat.rois(stage), feat.origin, ctx.canvas, edge)
            };
            let key = self.build_persistent_key(
                ctx,
                stage,
                expected_up,
                "sparse_roi_f32delta",
                PayloadKind::FeatureDelta512,
                roi_manifest_identity,
            )?;
            Some((store, key))
        })();
        self.cancel.check()?;
        let Some((store, key)) = prepared else {
            return Ok(None);
        };
        let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Restore);
        recover_cache_error(
            get_sparse_feature_deltas(&self.material_cache(), &store, &key, &|| self.cancel.check(), Some(crate::execution::request_observation(self))),
            &self.cancel,
        ).map(Option::flatten)
    }

    pub(super) fn persist_feature_deltas_if_settled(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        expected_up: &[f32],
        entries: &[CachedFeatureDelta512],
    ) -> Result<()> {
        self.cancel.check()?;
        if !self.effective_quality_class(ctx).is_persistable() || entries.is_empty() {
            return Ok(());
        }
        let Some(writer) = self.cache_hub.sparse_persistence() else {
            return Ok(());
        };
        if recover_cache_error(sparse_payload_bytes(entries).and_then(|bytes| writer.preflight(bytes)), &self.cancel)?.is_none() {
            return Ok(());
        }
        let Some(stage_id) = StageId::from_index(stage) else {
            return Ok(());
        };
        let edge = match stage_id.spec().exec {
            ExecKind::RoiPatch { edge, .. } => edge,
            ExecKind::TiledFullFrame { .. } => return Ok(()),
        };
        let roi_manifest_identity = {
            let Some(cache) = self.retouch.cache_mut(ctx.view) else {
                return Ok(());
            };
            let Some(feat) = cache.features.as_ref() else {
                return Ok(());
            };
            compute_sparse_roi_manifest_identity(feat.rois(stage), feat.origin, ctx.canvas, edge)
        };
        if let Some(key) = self.build_persistent_key(
            ctx,
            stage,
            expected_up,
            "sparse_roi_f32delta",
            PayloadKind::FeatureDelta512,
            roi_manifest_identity,
        ) {
            self.cancel.check()?;
            let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Persist);
            recover_cache_error(
                writer.enqueue(key, entries, &self.cancel),
                &self.cancel,
            )?;
        }
        self.cancel.check()
    }

    pub(super) fn try_load_persistent_tiled_stage(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        exec_pos: usize,
        x: u32,
        y: u32,
        geom_key: &str,
        expected_up: &[f32],
    ) -> Result<Option<Pixels>> {
        self.cancel.check()?;
        if !self.effective_quality_class(ctx).is_persistable() {
            return Ok(None);
        }
        let Some(store) = self.cache_hub.store().cloned() else {
            return Ok(None);
        };
        let Some(stage_id) = StageId::from_index(stage) else {
            return Ok(None);
        };
        let mask_slot = match stage_id.spec().exec {
            ExecKind::TiledFullFrame { mask_slot } => mask_slot.index(),
            ExecKind::RoiPatch { .. } => return Ok(None),
        };
        let (need_rect, cw, ch, origin) = {
            let Some(cache) = self.retouch.cache_mut(ctx.view) else {
                return Ok(None);
            };
            let (need_rect, _) = super::render::compute_tiled_need_rect(
                ctx.view,
                exec_pos,
                stage,
                x,
                y,
                ctx.strengths,
                cache,
                ctx.any_features,
            );
            (need_rect, cache.base.width, cache.base.height, cache.origin)
        };

        match ctx.view {
            View::Preview | View::Comparison => {
                let roi_manifest_identity = compute_preview_endpoint_manifest_identity(
                    ctx.canvas,
                    need_rect,
                    mask_slot,
                    "preview_tiled_f32rgb",
                );
                let key = self.build_persistent_key(
                    ctx,
                    stage,
                    expected_up,
                    "preview_tiled_f32rgb",
                    PayloadKind::EndpointRgb,
                    roi_manifest_identity,
                );
                self.cancel.check()?;
                let Some(key) = key else {
                    return Ok(None);
                };
                let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Restore);
                let rgb = recover_cache_error(
                    get_tiled_full_endpoint(&self.material_cache(), &store, &key, cw, ch, &|| self.cancel.check(), Some(crate::execution::request_observation(self))),
                    &self.cancel,
                )?.flatten();
                Ok(rgb.map(|rgb| Pixels::Memory(Arc::new(rgb))))
            }
            View::Region { .. } => {
                // Hydrate cached CORE blocks from RequestCache into in-memory `tiled_block_cache`
                // so region tiles avoid ONNX re-inference across restarts cleanly.
                let Some([nl, nt, nr, nb]) = need_rect else {
                    return Ok(None);
                };
                if nr <= nl || nb <= nt {
                    return Ok(None);
                }
                let up_bits = super::dependency_bits(expected_up);
                let [cx, cy] = origin;
                let (g_nl, g_nt, g_nr, g_nb) = (cx + nl, cy + nt, cx + nr, cy + nb);
                let mut missing_any = false;
                let mut gy = (g_nt / CORE) * CORE;
                while gy < g_nb {
                    let gy_cell_end = (gy + CORE).min(ctx.full.1);
                    let mut gx = (g_nl / CORE) * CORE;
                    while gx < g_nr {
                        self.cancel.check()?;
                        let gx_cell_end = (gx + CORE).min(ctx.full.0);
                        let bkey = TiledBlockKey {
                            geom_key: geom_key.to_string(),
                            stage,
                            upstream: up_bits.clone(),
                            gx,
                            gy,
                        };
                        if !self.retouch.tiled_block_cache.contains_key(&bkey) {
                            let blk_w = gx_cell_end - gx;
                            let blk_h = gy_cell_end - gy;
                            let roi_id = compute_tiled_block_manifest_identity(
                                ctx.full.0,
                                ctx.full.1,
                                gx,
                                gy,
                                blk_w,
                                blk_h,
                                CORE,
                                HALO,
                            );
                            if let Some(key) = self.build_persistent_key(
                                ctx,
                                stage,
                                expected_up,
                                "region_block_f32rgb",
                                PayloadKind::TiledBlockRgb,
                                roi_id,
                            ) {
                                self.cancel.check()?;
                                let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Restore);
                                if let Some(blk) = recover_cache_error(
                                    get_tiled_block(&self.material_cache(), &store, &key, blk_w, blk_h, &|| self.cancel.check(), Some(crate::execution::request_observation(self))),
                                    &self.cancel,
                                )?.flatten() {
                                    self.retouch.insert_tiled_block(bkey, Arc::new(blk));
                                } else {
                                    missing_any = true;
                                }
                            } else {
                                missing_any = true;
                            }
                        }
                        gx += CORE;
                    }
                    gy += CORE;
                }
                self.cancel.check()?;
                if missing_any {
                    return Ok(None);
                }
                let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Restore);
                // All blocks covering `need_rect` are hydrated in `tiled_block_cache`; assemble StageData::Full
                // directly without touching `model_mut` or loading ANY ONNX model!
                let Some(n) = (cw as usize)
                    .checked_mul(ch as usize)
                    .and_then(|n| n.checked_mul(3))
                else {
                    return Ok(None);
                };
                let mut pixels = vec![0.0f32; n];
                let mut gy = (g_nt / CORE) * CORE;
                while gy < g_nb {
                    let gy_cell_end = (gy + CORE).min(ctx.full.1);
                    let iy0 = gy.max(g_nt) - cy;
                    let iy1 = gy_cell_end.min(g_nb) - cy;
                    let mut gx = (g_nl / CORE) * CORE;
                    while gx < g_nr {
                        let gx_cell_end = (gx + CORE).min(ctx.full.0);
                        let ix0 = gx.max(g_nl) - cx;
                        let ix1 = gx_cell_end.min(g_nr) - cx;
                        if ix1 > ix0 && iy1 > iy0 {
                            let bkey = TiledBlockKey {
                                geom_key: geom_key.to_string(),
                                stage,
                                upstream: up_bits.clone(),
                                gx,
                                gy,
                            };
                            let Some(cached) = self.retouch.tiled_block_cache.get(&bkey) else {
                                return Ok(None);
                            };
                            let blk_w = (gx_cell_end - gx) as usize;
                            let copy_w = (ix1 - ix0) as usize;
                            let sx0 = (cx + ix0 - gx) as usize;
                            let sy0 = (cy + iy0 - gy) as usize;
                            for py in iy0..iy1 {
                                self.cancel.check()?;
                                let from = ((sy0 + (py - iy0) as usize) * blk_w + sx0) * 3;
                                let to = (py as usize * cw as usize + ix0 as usize) * 3;
                                pixels[to..to + copy_w * 3]
                                    .copy_from_slice(&cached[from..from + copy_w * 3]);
                            }
                        }
                        gx += CORE;
                    }
                    gy += CORE;
                }
                self.cancel.check()?;
                Ok(Some(Pixels::Memory(Arc::new(pixels))))
            }
            View::Full => Ok(None),
        }
    }

    // Only immutable in-memory allocations are queued; disk-backed endpoints keep their existing fallback.
    pub(super) fn persist_tiled_stage_if_settled(
        &mut self,
        ctx: &PersistentStageCtx<'_>,
        stage: usize,
        need_rect: Option<[u32; 4]>,
        expected_up: &[f32],
        full_pixels: &Pixels,
        new_blocks: &[(TiledBlockKey, Arc<Vec<f32>>)],
    ) -> Result<()> {
        self.cancel.check()?;
        if !self.effective_quality_class(ctx).is_persistable() {
            return Ok(());
        }
        let Some(writer) = self.cache_hub.sparse_persistence() else {
            return Ok(());
        };
        let Some(stage_id) = StageId::from_index(stage) else {
            return Ok(());
        };
        let mask_slot = match stage_id.spec().exec {
            ExecKind::TiledFullFrame { mask_slot } => mask_slot.index(),
            ExecKind::RoiPatch { .. } => return Ok(()),
        };
        match ctx.view {
            View::Preview | View::Comparison => {
                if let Pixels::Memory(rgb) = full_pixels {
                    if recover_cache_error(
                        tiled_payload_bytes(ctx.canvas.0, ctx.canvas.1, rgb.len()).and_then(|bytes| writer.preflight(bytes)),
                        &self.cancel,
                    )?.is_none() { return Ok(()); }
                    let roi_manifest_identity = compute_preview_endpoint_manifest_identity(
                        ctx.canvas,
                        need_rect,
                        mask_slot,
                        "preview_tiled_f32rgb",
                    );
                    if let Some(key) = self.build_persistent_key(
                        ctx,
                        stage,
                        expected_up,
                        "preview_tiled_f32rgb",
                        PayloadKind::EndpointRgb,
                        roi_manifest_identity,
                    ) {
                        self.cancel.check()?;
                        let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Persist);
                        recover_cache_error(writer.enqueue_payload(
                            key,
                            WritePayload::TiledFull {
                                width: ctx.canvas.0, height: ctx.canvas.1, rgb: Arc::clone(rgb),
                            },
                            &self.cancel,
                        ), &self.cancel)?;
                    }
                }
            }
            View::Region { .. } => {
                for (bkey, blk) in new_blocks {
                    self.cancel.check()?;
                    let blk_w = (bkey.gx + CORE).min(ctx.full.0).saturating_sub(bkey.gx);
                    let blk_h = (bkey.gy + CORE).min(ctx.full.1).saturating_sub(bkey.gy);
                    if blk_w == 0 || blk_h == 0 {
                        continue;
                    }
                    if recover_cache_error(
                        tiled_payload_bytes(blk_w, blk_h, blk.len()).and_then(|bytes| writer.preflight(bytes)),
                        &self.cancel,
                    )?.is_none() { return Ok(()); }
                    let roi_id = compute_tiled_block_manifest_identity(
                        ctx.full.0,
                        ctx.full.1,
                        bkey.gx,
                        bkey.gy,
                        blk_w,
                        blk_h,
                        CORE,
                        HALO,
                    );
                    if let Some(key) = self.build_persistent_key(
                        ctx,
                        stage,
                        expected_up,
                        "region_block_f32rgb",
                        PayloadKind::TiledBlockRgb,
                        roi_id,
                    ) {
                        self.cancel.check()?;
                        let _timing = CacheWorkTimer::new(&self.cache_hub, RequestCachePhase::Persist);
                        recover_cache_error(
                            writer.enqueue_payload(key, WritePayload::TiledBlock {
                                width: blk_w, height: blk_h, rgb: Arc::clone(blk),
                            }, &self.cancel),
                            &self.cancel,
                        )?;
                    }
                }
            }
            View::Full => {}
        }
        self.cancel.check()
    }

}

pub(super) fn compute_region_safe_stage_filter(
    view: View,
    cache: &Cache,
    strengths: &[f32; COUNT],
) -> Option<([bool; COUNT], ClosureCompleteness)> {
    let View::Region { x: ox, y: oy, width: w, height: h } = view else {
        return None;
    };
    let features = cache.features.as_ref()?;
    let active_tiled_count = (0..COUNT)
        .filter(|&i| is_tiled_stage(i) && strengths[i] != 0.0)
        .count() as u32;
    let pad = HALO * active_tiled_count;
    let ix0 = ox.saturating_sub(pad);
    let iy0 = oy.saturating_sub(pad);
    let ix1 = ox.saturating_add(w).saturating_add(pad);
    let iy1 = oy.saturating_add(h).saturating_add(pad);

    let mut active_dom = DomainMask::NONE;
    let mut needed_seeds = Vec::new();
    for i in 0..COUNT {
        if strengths[i] == 0.0 {
            continue;
        }
        if is_tiled_stage(i) {
            active_dom = active_dom.union(stage_domains(i));
            needed_seeds.push(i);
        } else {
            let overlaps = features
                .rois(i)
                .iter()
                .any(|r| r.rect[2] > ix0 && r.rect[0] < ix1 && r.rect[3] > iy0 && r.rect[1] < iy1);
            if overlaps {
                active_dom = active_dom.union(stage_domains(i));
                needed_seeds.push(i);
            }
        }
    }
    if needed_seeds.is_empty() {
        return Some(([false; COUNT], ClosureCompleteness::Partial));
    }
    let closure = compute_region_stage_closure(&needed_seeds, strengths, Some(active_dom));
    Some((closure.stages_to_run, closure.completeness))
}

impl Session {

    /// Reserve ONLY transient GPU workspace (`adds_model_session = false`) when reusing an
    /// already-resident ORT session from `RetouchModelPool`, preventing slot #9 CPU fallback.
    pub(super) fn reserve_foreground_workspace_only(
        &self,
        preset: pm_ai::retouch_endpoint::RetouchPreset,
    ) -> (bool, Option<GpuReservationLease>) {
        if self.config.backend == crate::config::Backend::Cpu
            || std::env::var_os("PM_AI_CPU").is_some()
        {
            return (true, None);
        }
        let gpu = self.cache_hub.gpu_coordinator();
        let workspace_bytes = preset.model_bytes().max(48 * 1024 * 1024);
        match gpu.try_acquire(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes: 0,
            verified_peak_workspace_bytes: Some(workspace_bytes),
            fallback_workspace_bytes: 96 * 1024 * 1024,
            adds_model_session: false,
            allow_cpu_fallback: false,
            label: format!("fg-ws:{}", preset.key()),
        }) {
            GpuAdmissionDecision::Granted { reservation_id } => {
                (false, Some(GpuReservationLease::new(reservation_id, gpu)))
            }
            GpuAdmissionDecision::DegradeToCpu { .. } => (true, None),
            GpuAdmissionDecision::Rejected { .. } => (true, None),
        }
    }

    #[allow(dead_code)]
    pub(super) fn reserve_foreground_retouch_model(
        &self,
        preset: pm_ai::retouch_endpoint::RetouchPreset,
    ) -> (bool, Option<GpuReservationLease>) {
        if self.config.backend == crate::config::Backend::Cpu
            || std::env::var_os("PM_AI_CPU").is_some()
        {
            return (true, None);
        }
        let gpu = self.cache_hub.gpu_coordinator();
        let resident_bytes = super::model_pool::estimate_model_resident_bytes(preset);
        let ws_bytes = preset.model_bytes().max(48 * 1024 * 1024);
        match gpu.try_acquire(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes,
            verified_peak_workspace_bytes: Some(ws_bytes),
            fallback_workspace_bytes: 96 * 1024 * 1024,
            adds_model_session: true,
            allow_cpu_fallback: false,
            label: format!("fg:{}", preset.key()),
        }) {
            GpuAdmissionDecision::Granted { reservation_id } => {
                (false, Some(GpuReservationLease::new(reservation_id, gpu)))
            }
            GpuAdmissionDecision::DegradeToCpu { .. } => (true, None),
            GpuAdmissionDecision::Rejected { .. } => (true, None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn get_sparse_feature_deltas(store: &CacheStore, key: &PersistentRetouchKey, check: &dyn Fn() -> Result<()>) -> Result<Option<Vec<CachedFeatureDelta512>>> {
        super::get_sparse_feature_deltas(&crate::execution::CacheManager::new(0, 0), store, key, check, None)
    }
    fn get_tiled_full_endpoint(store: &CacheStore, key: &PersistentRetouchKey, width: u32, height: u32, check: &dyn Fn() -> Result<()>) -> Result<Option<Vec<f32>>> {
        super::get_tiled_full_endpoint(&crate::execution::CacheManager::new(0, 0), store, key, width, height, check, None)
    }
    fn get_tiled_block(store: &CacheStore, key: &PersistentRetouchKey, width: u32, height: u32, check: &dyn Fn() -> Result<()>) -> Result<Option<Vec<f32>>> {
        super::get_tiled_block(&crate::execution::CacheManager::new(0, 0), store, key, width, height, check, None)
    }

    struct TestSpaceProbe {
        available: AtomicU64,
        gate: Mutex<Option<mpsc::Receiver<()>>>,
        entered: Option<mpsc::SyncSender<()>>,
    }

    impl TestSpaceProbe {
        fn ample() -> Self {
            Self { available: AtomicU64::new(200 << 30), gate: Mutex::new(None), entered: None }
        }
    }

    impl pm_cache::VolumeSpaceProbe for TestSpaceProbe {
        fn probe(&self, _: &std::path::Path) -> Result<pm_cache::VolumeSpace> {
            if let Some(gate) = self.gate.lock().unwrap().take() {
                self.entered.as_ref().unwrap().send(()).unwrap();
                gate.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
            }
            Ok(pm_cache::VolumeSpace { total_bytes: 500 << 30, available_bytes: self.available.load(Ordering::Acquire) })
        }
    }

    fn qa_test_root() -> PathBuf {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/tiled_async/tests");
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn install_test_cache_store(session: &mut Session, root: PathBuf) {
        let store = Arc::new(CacheStore::open_with_probe(&root, Arc::new(TestSpaceProbe::ample())).unwrap());
        Arc::get_mut(&mut session.cache_hub).unwrap().replace_store_for_test(store);
    }

    fn sample_entry(edge: usize) -> CachedFeatureDelta512 {
        let n = edge * edge;
        let bits = [0, 0x8000_0000, 1, 0x7fc0_1234, 0x7f80_0000, 0xff80_0000, 0x3f80_0001];
        CachedFeatureDelta512 {
            roi_idx: 0, edge,
            delta_512: (0..n * 3).map(|i| f32::from_bits(bits[i % bits.len()])).collect(),
            mask_512: vec![1.0; n].into(),
            wocan_512: Some(vec![0.375; n].into()),
            multihead_masks_512: Some(vec![0.25; n * 3].into()),
            high_freq_512: Some(vec![-0.125; n * 3].into()),
        }
    }

    fn test_budget(cap: u64) -> Arc<PendingCompressBudget> {
        Arc::new(PendingCompressBudget { used: AtomicU64::new(0), cap })
    }

    fn hair_sized_entries() -> Vec<CachedFeatureDelta512> {
        (0..14).map(|roi_idx| {
            let pixels = 512 * 512;
            CachedFeatureDelta512 {
                roi_idx, edge: 512,
                delta_512: (0..pixels * 3).map(|i| {
                    let special = [0, 0x8000_0000, 1, 0x7fc0_1234, 0x7f80_0000, 0xff80_0000];
                    let bits = if i < special.len() { special[i] } else {
                        (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(roi_idx as u32) ^ roi_idx as u32
                    };
                    f32::from_bits(bits)
                }).collect(),
                mask_512: (0..pixels).map(|i| f32::from_bits((i as u32).wrapping_mul(0x85eb_ca6b))).collect(),
                wocan_512: None, multihead_masks_512: None, high_freq_512: None,
            }
        }).collect()
    }

    #[test]
    fn sparse_14_real_sized_rois_fit_128_mib_and_reopen_bit_exact_at_budget_boundary() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let (entered, arrived) = mpsc::sync_channel(1);
        let (release, gate) = mpsc::channel();
        let probe = Arc::new(TestSpaceProbe { gate: Mutex::new(Some(gate)), entered: Some(entered), ..TestSpaceProbe::ample() });
        let store = Arc::new(CacheStore::open_with_probe(dir.path(), probe).unwrap());
        let budget = test_budget(pm_cache::PENDING_COMPRESS_RAM_CAP_BYTES);
        let writer = SparseDeltaPersistence::with_budget(store.clone(), budget.clone()).unwrap();
        let entries = hair_sized_entries();
        let (_, payload_bytes, retained_bytes) = WritePayload::Sparse(entries.clone()).sizes().unwrap();
        assert_eq!(payload_bytes, 58_720_678, "14 complete 512x512 delta/mask ROIs");
        let old_ram = retained_bytes + payload_bytes as u64
            + pm_cache::blob::estimate_staging_bytes(REQUEST_BLOB_KEY_LEN, payload_bytes).unwrap()
            + std::mem::size_of::<SparseWriteJob>() as u64;
        assert!(old_ram > budget.cap, "fixture reproduces the old empty-budget refusal");
        writer.enqueue(sample_key(), &entries, &crate::CancellationToken::default()).unwrap();
        arrived.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
        let used = budget.used.load(Ordering::Acquire);
        assert!(used > retained_bytes && used < budget.cap);
        assert!(used < 80 * 1024 * 1024, "streaming workspace must stay independent of encoded size");
        let rest = budget.reserve(budget.cap - used).unwrap();
        assert_eq!(budget.used.load(Ordering::Acquire), budget.cap);
        assert!(budget.reserve(1).is_err(), "one byte above the global cap must fail");
        assert!(writer.enqueue(sample_key(), &entries, &crate::CancellationToken::default()).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
        drop(rest);
        let undersized = test_budget(used - 1);
        let rejected = SparseDeltaPersistence::with_budget(store.clone(), undersized.clone()).unwrap();
        assert!(rejected.enqueue(sample_key(), &entries, &crate::CancellationToken::default()).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
        assert_eq!(undersized.used.load(Ordering::Acquire), 0);
        drop(rejected);
        release.send(()).unwrap();
        writer.flush();
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert_eq!((writer.stats().completed, writer.stats().failed), (1, 0));
        eprintln!("14 ROI payload={payload_bytes} old_ram={old_ram} streamed_ram={used} cap={}", budget.cap);
        drop(writer);
        drop(store);
        let reopened = CacheStore::open_with_probe(dir.path(), Arc::new(TestSpaceProbe::ample())).unwrap();
        let restored = get_sparse_feature_deltas(&reopened, &sample_key(), &|| Ok(())).unwrap().unwrap();
        assert_eq!(restored.len(), entries.len());
        for (expected, actual) in entries.iter().zip(&restored) {
            assert_eq!((actual.roi_idx, actual.edge), (expected.roi_idx, expected.edge));
            for (before, after) in [(&expected.delta_512, &actual.delta_512), (&expected.mask_512, &actual.mask_512)] {
                assert_eq!(before.len(), after.len());
                assert!(before.iter().zip(after.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            assert!(actual.wocan_512.is_none() && actual.multihead_masks_512.is_none() && actual.high_freq_512.is_none());
        }
        assert_eq!(reopened.partition_stats(CachePartition::RequestCache).unwrap().active_count, 1);
    }

    #[test]
    fn sparse_large_stream_cancel_after_compressed_chunk_never_publishes_or_replaces() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let store = CacheStore::open_with_probe(dir.path(), Arc::new(TestSpaceProbe::ample())).unwrap();
        let original = [sample_entry(4)];
        put_sparse_feature_deltas(&store, &sample_key(), &original, PinLevel::SoftProject, &|| Ok(())).unwrap();
        let entries = hair_sized_entries();
        let new_key = PersistentRetouchKey { source_sha256: [42; 32], ..sample_key() };
        for key in [&new_key, &sample_key()] {
            let cancel = crate::CancellationToken::default();
            let stamp = cancel.operation_stamp();
            let parent = dir.path().join(CacheStore::rel_path_for(CachePartition::RequestCache, &key.blob_key()));
            let parent = parent.parent().unwrap();
            let check = || {
                if std::fs::read_dir(parent).is_ok_and(|mut files| files.any(|file| {
                    let file = file.unwrap();
                    file.file_name().to_string_lossy().contains(".tmp.") && file.metadata().unwrap().len() > 1024 * 1024
                })) {
                    cancel.cancel();
                    cancel.reset();
                }
                cancel.check_stamp(&stamp)
            };
            let error = put_sparse_feature_deltas(&store, key, &entries, PinLevel::SoftProject, &check).unwrap_err();
            assert!(error.is::<crate::SdkCancellation>(), "typed cancellation must survive the stream writer: {error:#}");
            assert!(get_sparse_feature_deltas(&store, &new_key, &|| Ok(())).unwrap().is_none());
            let restored = get_sparse_feature_deltas(&store, &sample_key(), &|| Ok(())).unwrap().unwrap();
            assert!(restored[0].delta_512.iter().zip(original[0].delta_512.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(store.partition_stats(CachePartition::RequestCache).unwrap().active_count, 1);
            assert_eq!(pm_cache::sweep_orphan_temps(dir.path(), true).unwrap(), 0);
        }
    }

    #[test]
    fn sparse_clones_share_all_f32_arrays_and_restore_preserves_every_bit() {
        let entry = sample_entry(512);
        let cloned = entry.clone();
        for (original, shared) in [(&entry.delta_512, &cloned.delta_512), (&entry.mask_512, &cloned.mask_512), (entry.wocan_512.as_ref().unwrap(), cloned.wocan_512.as_ref().unwrap()), (entry.multihead_masks_512.as_ref().unwrap(), cloned.multihead_masks_512.as_ref().unwrap()), (entry.high_freq_512.as_ref().unwrap(), cloned.high_freq_512.as_ref().unwrap())] {
            assert!(Arc::ptr_eq(original, shared), "cache hits and write snapshots must share the same allocation");
        }
        let encoded = encode_sparse_deltas([9; 32], &[entry.clone()], &|| Ok(())).unwrap();
        assert_eq!(encoded.len(), sparse_payload_bytes(&[entry.clone()]).unwrap());
        let restored = decode_sparse_deltas(&encoded, [9; 32], &|| Ok(())).unwrap();
        for (original, restored) in [(&entry.delta_512, &restored[0].delta_512), (&entry.mask_512, &restored[0].mask_512), (entry.wocan_512.as_ref().unwrap(), restored[0].wocan_512.as_ref().unwrap()), (entry.multihead_masks_512.as_ref().unwrap(), restored[0].multihead_masks_512.as_ref().unwrap()), (entry.high_freq_512.as_ref().unwrap(), restored[0].high_freq_512.as_ref().unwrap())] {
            assert!(original.iter().zip(restored.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    #[ignore = "manual CPU-only sparse clone/serialization timing probe"]
    fn sparse_snapshot_clone_cost_probe() {
        use std::hint::black_box;
        let entries = vec![sample_entry(512), sample_entry(512)];
        let clone_deep = || entries.iter().map(|entry| {
            (entry.delta_512.to_vec(), entry.mask_512.to_vec(), entry.wocan_512.as_deref().map(<[f32]>::to_vec), entry.multihead_masks_512.as_deref().map(<[f32]>::to_vec), entry.high_freq_512.as_deref().map(<[f32]>::to_vec))
        }).collect::<Vec<_>>();
        black_box(clone_deep());
        black_box(entries.clone());
        let deep_started = Instant::now();
        for _ in 0..32 { black_box(clone_deep()); }
        let deep_ms = deep_started.elapsed().as_secs_f64() * 1000.0 / 32.0;
        let shared_started = Instant::now();
        for _ in 0..10_000 { black_box(entries.clone()); }
        let shared_ms = shared_started.elapsed().as_secs_f64() * 1000.0 / 10_000.0;
        let encoded_started = Instant::now();
        let encoded = encode_sparse_deltas([9; 32], &entries, &|| Ok(())).unwrap();
        let encoded_ms = encoded_started.elapsed().as_secs_f64() * 1000.0;
        let report = serde_json::json!({
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "device": std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
                text.lines().find_map(|line| line.strip_prefix("model name\t: ").map(str::to_owned))
            }).unwrap_or_else(|| "CPU (unspecified)".into()),
            "precision": "f32 (all bits preserved)",
            "entries": entries.len(), "edge": 512,
            "warmup_snapshots": 1, "deep_clone_samples": 32, "shared_clone_samples": 10000,
            "serialization_warmup": 0, "serialization_samples": 1,
            "f32_bytes": 2 * 512 * 512 * 11 * 4,
            "old_deep_clone_ms_per_snapshot": deep_ms,
            "shared_clone_ms_per_snapshot": shared_ms,
            "serialization_ms_moved_to_worker": encoded_ms,
            "serialized_bytes": encoded.len(),
        });
        std::fs::write(qa_test_root().join("sparse_clone_probe.json"), serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        eprintln!("{report}");
    }

    #[test]
    fn sparse_background_queue_is_bounded_and_cancel_reset_cannot_revive_snapshots() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let (entered, arrived) = mpsc::sync_channel(1);
        let (release, gate) = mpsc::channel();
        let probe = Arc::new(TestSpaceProbe { gate: Mutex::new(Some(gate)), entered: Some(entered), ..TestSpaceProbe::ample() });
        let store = Arc::new(CacheStore::open_with_probe(dir.path(), probe).unwrap());
        let budget = test_budget(pm_cache::PENDING_COMPRESS_RAM_CAP_BYTES);
        let writer = SparseDeltaPersistence::with_budget(store.clone(), budget.clone()).unwrap();
        let cancel = crate::CancellationToken::default();
        let entries = [sample_entry(4)];
        writer.enqueue(sample_key(), &entries, &cancel).unwrap();
        arrived.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
        assert_eq!(Arc::strong_count(&entries[0].delta_512), 2);
        let used = budget.used.load(Ordering::Acquire);
        let rest = budget.reserve(budget.cap - used).unwrap();
        assert!(writer.enqueue(sample_key(), &entries, &cancel).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
        assert_eq!(Arc::strong_count(&entries[0].delta_512), 2, "rejected jobs must not retain arrays");
        drop(rest);
        for _ in 0..4 { writer.enqueue(sample_key(), &entries, &cancel).unwrap(); }
        let full_bytes = budget.used.load(Ordering::Acquire);
        assert!(writer.enqueue(sample_key(), &entries, &cancel).unwrap_err().to_string().contains("queue unavailable"));
        assert_eq!(budget.used.load(Ordering::Acquire), full_bytes, "full queue must release its reservation");
        cancel.cancel();
        cancel.reset();
        release.send(()).unwrap();
        writer.flush();
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert_eq!(Arc::strong_count(&entries[0].delta_512), 1);
        assert!(store.get_blob(&sample_key().blob_key(), MAX_REQUEST_BLOB_BYTES).unwrap().is_none());
        let diagnostic = writer.stats().last_error.unwrap();
        assert!(diagnostic.contains("cancelled") && diagnostic.contains(&sample_key().blob_key()) && diagnostic.contains("source="));
        writer.enqueue(sample_key(), &entries, &cancel).unwrap();
        writer.flush();
        assert!(get_sparse_feature_deltas(&store, &sample_key(), &|| Ok(())).unwrap().is_some());
    }

    #[test]
    fn sparse_background_preserves_disk_guards_and_shutdown_drains_recoverable_writes() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let probe = Arc::new(TestSpaceProbe::ample());
        let store = Arc::new(CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap());
        let budget = test_budget(pm_cache::PENDING_COMPRESS_RAM_CAP_BYTES);
        let writer = SparseDeltaPersistence::with_budget(store.clone(), budget.clone()).unwrap();
        let cancel = crate::CancellationToken::default();
        let entries = [sample_entry(4)];
        probe.available.store(1 << 30, Ordering::Release);
        writer.enqueue(sample_key(), &entries, &cancel).unwrap();
        writer.flush();
        assert!(writer.stats().last_error.unwrap().contains("insufficient volume free space"));
        probe.available.store(200 << 30, Ordering::Release);
        store.set_partition_cap_for_test(CachePartition::RequestCache, 1);
        writer.enqueue(sample_key(), &entries, &cancel).unwrap();
        writer.flush();
        assert!(writer.stats().last_error.unwrap().contains("exceeds partition"));
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert!(store.get_blob(&sample_key().blob_key(), MAX_REQUEST_BLOB_BYTES).unwrap().is_none());
        store.set_partition_cap_for_test(CachePartition::RequestCache, CachePartition::RequestCache.cap_bytes());
        writer.enqueue(sample_key(), &entries, &cancel).unwrap();
        drop(writer);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        drop(store);
        let reopened = CacheStore::open_with_probe(dir.path(), probe).unwrap();
        let restored = get_sparse_feature_deltas(&reopened, &sample_key(), &|| Ok(())).unwrap().unwrap();
        assert!(entries[0].delta_512.iter().zip(restored[0].delta_512.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        let blob_path = dir.path().join(CacheStore::rel_path_for(CachePartition::RequestCache, &sample_key().blob_key()));
        let mut corrupted = std::fs::read(&blob_path).unwrap();
        corrupted[36] ^= 1;
        std::fs::write(&blob_path, corrupted).unwrap();
        assert!(get_sparse_feature_deltas(&reopened, &sample_key(), &|| Ok(())).is_err());
    }

    fn sample_rgb(len: usize) -> Arc<Vec<f32>> {
        let bits = [0, 0x8000_0000, 1, 0x007f_ffff, 0x7fc0_1234, 0x7f80_0000, 0xff80_0000, 0x3f80_0001];
        Arc::new((0..len).map(|i| f32::from_bits(bits[i % bits.len()])).collect())
    }

    fn tiled_key(kind: PayloadKind) -> PersistentRetouchKey {
        PersistentRetouchKey { payload_kind: kind, ..sample_key() }
    }

    #[test]
    fn tiled_queue_shares_pixels_without_foreground_encode_and_releases_every_rejected_or_cancelled_pin() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let (entered, arrived) = mpsc::sync_channel(1);
        let (release, gate) = mpsc::channel();
        let probe = Arc::new(TestSpaceProbe { gate: Mutex::new(Some(gate)), entered: Some(entered), ..TestSpaceProbe::ample() });
        let store = Arc::new(CacheStore::open_with_probe(dir.path(), probe).unwrap());
        let budget = test_budget(pm_cache::PENDING_COMPRESS_RAM_CAP_BYTES);
        let writer = SparseDeltaPersistence::with_budget(store.clone(), budget.clone()).unwrap();
        let cancel = crate::CancellationToken::default();
        let rgb = sample_rgb(4 * 3 * 3);
        let enqueue = |kind| writer.enqueue_payload(tiled_key(kind), match kind {
            PayloadKind::EndpointRgb => WritePayload::TiledFull { width: 4, height: 3, rgb: rgb.clone() },
            _ => WritePayload::TiledBlock { width: 4, height: 3, rgb: rgb.clone() },
        }, &cancel);
        TILED_ENCODE_CALLS.with(|calls| calls.set(0));
        enqueue(PayloadKind::EndpointRgb).unwrap();
        arrived.recv_timeout(std::time::Duration::from_secs(30)).unwrap();
        assert_eq!(Arc::strong_count(&rgb), 2, "queued job pins the original allocation");
        let used = budget.used.load(Ordering::Acquire);
        let rest = budget.reserve(budget.cap - used).unwrap();
        assert!(enqueue(PayloadKind::TiledBlockRgb).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
        assert_eq!(Arc::strong_count(&rgb), 2);
        drop(rest);
        for _ in 0..4 { enqueue(PayloadKind::TiledBlockRgb).unwrap(); }
        let full_bytes = budget.used.load(Ordering::Acquire);
        assert!(enqueue(PayloadKind::EndpointRgb).unwrap_err().to_string().contains("queue unavailable"));
        assert_eq!(budget.used.load(Ordering::Acquire), full_bytes);
        assert_eq!(Arc::strong_count(&rgb), 6);
        TILED_ENCODE_CALLS.with(|calls| assert_eq!(calls.get(), 0, "enqueue must never serialize pixels"));
        cancel.cancel();
        cancel.reset();
        release.send(()).unwrap();
        writer.flush();
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert_eq!(Arc::strong_count(&rgb), 1);
        let stats = writer.stats();
        assert_eq!((stats.accepted, stats.rejected, stats.cancelled, stats.completed, stats.failed), (5, 2, 5, 0, 0));
        assert!(stats.queue_wait_ms > 0.0 && stats.background_ms > 0.0);
        assert!(stats.last_error.unwrap().contains("cancelled"));
        assert_eq!(store.partition_stats(CachePartition::RequestCache).unwrap().active_count, 0);
        enqueue(PayloadKind::EndpointRgb).unwrap();
        enqueue(PayloadKind::TiledBlockRgb).unwrap();
        drop(writer);
        assert_eq!(budget.used.load(Ordering::Acquire), 0, "shutdown drains both typed payloads");
        drop(store);
        let reopened = CacheStore::open_with_probe(dir.path(), Arc::new(TestSpaceProbe::ample())).unwrap();
        for restored in [
            get_tiled_full_endpoint(&reopened, &tiled_key(PayloadKind::EndpointRgb), 4, 3, &|| Ok(())).unwrap().unwrap(),
            get_tiled_block(&reopened, &tiled_key(PayloadKind::TiledBlockRgb), 4, 3, &|| Ok(())).unwrap().unwrap(),
        ] {
            assert!(restored.iter().zip(rgb.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        assert_eq!(Arc::strong_count(&rgb), 1);
    }

    #[test]
    fn restored_tiled_payload_rejects_a_valid_prefix_with_trailing_data() {
        let rgb = sample_rgb(4 * 3 * 3);
        let mut endpoint = encode_tiled_full_endpoint(4, 3, &rgb, &|| Ok(())).unwrap();
        endpoint.push(0);
        assert!(decode_tiled_full_endpoint(&endpoint, 4, 3, &|| Ok(())).is_err());
        let mut block = encode_tiled_block(4, 3, &rgb, &|| Ok(())).unwrap();
        block.push(0);
        assert!(decode_tiled_block(&block, 4, 3, &|| Ok(())).is_err());
    }

    #[test]
    fn tiled_floor_rejects_before_encode_and_store_rechecks_after_worker_serialization() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let probe = Arc::new(TestSpaceProbe::ample());
        let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
        let rgb = sample_rgb(36);
        probe.available.store(1 << 30, Ordering::Release);
        TILED_ENCODE_CALLS.with(|calls| calls.set(0));
        assert!(put_tiled_full_endpoint(&store, &tiled_key(PayloadKind::EndpointRgb), 4, 3, &rgb, PinLevel::SoftProject, &|| Ok(())).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
        assert!(put_tiled_block(&store, &tiled_key(PayloadKind::TiledBlockRgb), 4, 3, &rgb, PinLevel::SoftProject, &|| Ok(())).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
        TILED_ENCODE_CALLS.with(|calls| assert_eq!(calls.get(), 0, "volume rejection precedes payload allocation/encoding"));
        struct DropsSpace(AtomicU64);
        impl pm_cache::VolumeSpaceProbe for DropsSpace {
            fn probe(&self, _: &std::path::Path) -> Result<pm_cache::VolumeSpace> {
                let call = self.0.fetch_add(1, Ordering::AcqRel);
                Ok(pm_cache::VolumeSpace { total_bytes: 500 << 30, available_bytes: if call == 0 { 200 << 30 } else { 1 << 30 } })
            }
        }
        let probe = Arc::new(DropsSpace(AtomicU64::new(0)));
        let store = Arc::new(CacheStore::open_with_probe(&dir.path().join("final-check"), probe.clone()).unwrap());
        let budget = test_budget(pm_cache::PENDING_COMPRESS_RAM_CAP_BYTES);
        let writer = SparseDeltaPersistence::with_budget(store.clone(), budget.clone()).unwrap();
        writer.enqueue_payload(tiled_key(PayloadKind::EndpointRgb), WritePayload::TiledFull { width: 4, height: 3, rgb }, &crate::CancellationToken::default()).unwrap();
        writer.flush();
        assert_eq!(probe.0.load(Ordering::Acquire), 2, "Store must repeat preflight after encoding (TOCTOU)");
        let stats = writer.stats();
        assert_eq!((stats.accepted, stats.completed, stats.failed, stats.rejected), (1, 0, 1, 0));
        let diagnostic = stats.last_error.unwrap();
        assert!(diagnostic.contains("insufficient volume free space") && diagnostic.contains(&tiled_key(PayloadKind::EndpointRgb).blob_key()) && diagnostic.contains("source="));
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert_eq!(store.partition_stats(CachePartition::RequestCache).unwrap().active_count, 0);
    }

    #[test]
    fn concurrent_cache_hubs_share_the_pending_budget_and_restore_independent_tiled_writes() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let store_a = Arc::new(CacheStore::open_with_probe(dir.path(), Arc::new(TestSpaceProbe::ample())).unwrap());
        let store_b = Arc::new(CacheStore::open_with_probe(dir.path(), Arc::new(TestSpaceProbe::ample())).unwrap());
        let budget = test_budget(pm_cache::PENDING_COMPRESS_RAM_CAP_BYTES);
        let writers = [
            Arc::new(SparseDeltaPersistence::with_budget(store_a.clone(), budget.clone()).unwrap()),
            Arc::new(SparseDeltaPersistence::with_budget(store_b, budget.clone()).unwrap()),
        ];
        let rgb = sample_rgb(36);
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for index in 0..4u8 {
                let writer = &writers[index as usize % 2];
                let rgb = &rgb;
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    for kind in [PayloadKind::EndpointRgb, PayloadKind::TiledBlockRgb] {
                        let mut key = tiled_key(kind);
                        key.source_sha256[0] = index;
                        writer.enqueue_payload(key, match kind {
                            PayloadKind::EndpointRgb => WritePayload::TiledFull { width: 4, height: 3, rgb: rgb.clone() },
                            _ => WritePayload::TiledBlock { width: 4, height: 3, rgb: rgb.clone() },
                        }, &crate::CancellationToken::default()).unwrap();
                    }
                });
            }
        });
        for writer in &writers {
            writer.flush();
            let stats = writer.stats();
            assert_eq!((stats.accepted, stats.completed, stats.failed, stats.rejected), (4, 4, 0, 0));
        }
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert_eq!(Arc::strong_count(&rgb), 1);
        for index in 0..4u8 {
            for kind in [PayloadKind::EndpointRgb, PayloadKind::TiledBlockRgb] {
                let mut key = tiled_key(kind);
                key.source_sha256[0] = index;
                let restored = match kind {
                    PayloadKind::EndpointRgb => get_tiled_full_endpoint(&store_a, &key, 4, 3, &|| Ok(())),
                    _ => get_tiled_block(&store_a, &key, 4, 3, &|| Ok(())),
                }.unwrap().unwrap();
                assert!(restored.iter().zip(rgb.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
        assert_eq!(store_a.partition_stats(CachePartition::RequestCache).unwrap().active_count, 8);
    }

    fn tiled_session(store: Arc<CacheStore>, view: View, width: u32, height: u32) -> Session {
        let mut session = Session::new(crate::SdkConfig { backend: crate::Backend::Cpu, ..Default::default() }).unwrap();
        Arc::get_mut(&mut session.cache_hub).unwrap().replace_store_for_test(store);
        session.doc.source_sha256 = Some([23; 32]);
        session.doc.analysis = Some(Arc::new(crate::PhotoAnalysis {
            context: Default::default(), source_width: width, source_height: height,
            proxy_width: width, proxy_height: height, person_count: 0,
            face_mask_rgba: None, local_tone_bank: None, retouch_patches: Vec::new(),
            slot_faces: [-1; 4], person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(), face_smooth_flows: Vec::new(), body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        }));
        session.retouch.seed_test_preview_cache(width, height);
        if !matches!(view, View::Preview) {
            let cache = session.retouch.caches[View::Preview.slot()].take().unwrap();
            if matches!(view, View::Region { .. }) { session.retouch.region_caches.push(cache); }
            else { session.retouch.caches[view.slot()] = Some(cache); }
        }
        session
    }

    #[test]
    fn cpu_sessions_persist_preview_comparison_and_cross_core_region_blocks_without_loading_models() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let models = dir.path().join("models");
        let stage = StageId::Textured.index();
        let model = pm_ai::model_paths::resolve_retouch_paths(&models, StageId::Textured.spec().preset.key()).model;
        std::fs::create_dir_all(model.parent().unwrap()).unwrap();
        std::fs::write(model, b"identity fixture only; never opened by ORT").unwrap();
        let params = AdjustParams::default();
        let mut strengths = [0.0; COUNT];
        strengths[stage] = 50.0;
        let upstream = [12.5, -0.0];
        for (index, view) in [View::Preview, View::Comparison, View::Region { x: CORE - 1, y: 0, width: 3, height: 3 }].into_iter().enumerate() {
            let width = if matches!(view, View::Region { .. }) { CORE + 2 } else { 4 };
            let root = dir.path().join(format!("cache-{index}"));
            let store = Arc::new(CacheStore::open_with_probe(&root, Arc::new(TestSpaceProbe::ample())).unwrap());
            let ctx = PersistentStageCtx {
                params: &params, strengths: &strengths, canvas: (width, 3), full: (width, 3),
                view, interactive: false, any_features: false, dir: Some(&models),
            };
            let rgb = sample_rgb(width as usize * 3 * 3);
            let pixels = Pixels::Memory(rgb.clone());
            let mut blocks = Vec::new();
            if matches!(view, View::Region { .. }) {
                for gx in [0, CORE] {
                    let block_width = (gx + CORE).min(width) - gx;
                    let block: Vec<_> = (0..3).flat_map(|y| {
                        let start = (y * width + gx) as usize * 3;
                        rgb[start..start + block_width as usize * 3].iter().copied()
                    }).collect();
                    blocks.push((TiledBlockKey { geom_key: "geometry".into(), stage, upstream: super::super::dependency_bits(&upstream), gx, gy: 0 }, Arc::new(block)));
                }
            }
            {
                let mut first = tiled_session(store.clone(), view, width, 3);
                TILED_ENCODE_CALLS.with(|calls| calls.set(0));
                first.persist_tiled_stage_if_settled(&ctx, stage, None, &upstream, &pixels, &blocks).unwrap();
                first.cache_hub.sparse_persistence().unwrap().flush();
                TILED_ENCODE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
                let stats = first.cache_hub.request_cache_write_stats();
                assert_eq!(stats.accepted, if blocks.is_empty() { 1 } else { 2 });
                assert_eq!(stats.completed, stats.accepted);
                assert_eq!(stats.failed + stats.rejected + stats.cancelled, 0);
                assert_eq!(first.retouch_pool.resident_count(), 0);
                let interactive = PersistentStageCtx { interactive: true, ..ctx };
                first.persist_tiled_stage_if_settled(&interactive, stage, None, &upstream, &pixels, &blocks).unwrap();
                assert_eq!(first.cache_hub.request_cache_write_stats().accepted, stats.accepted);
            }
            drop(store);
            let reopened = Arc::new(CacheStore::open_with_probe(&root, Arc::new(TestSpaceProbe::ample())).unwrap());
            let mut second = tiled_session(reopened, view, width, 3);
            let exec_pos = super::super::EXEC_ORDER.iter().position(|&s| s == stage).unwrap();
            let mut loaded = second.try_load_persistent_tiled_stage(&ctx, stage, exec_pos, 0, 0, "geometry", &upstream).unwrap().unwrap();
            let mut restored = vec![0.0; rgb.len()];
            loaded.read(0, &mut restored).unwrap();
            for (i, (&actual, &expected)) in restored.iter().zip(rgb.iter()).enumerate() {
                let inside = !matches!(view, View::Region { .. }) || (i / 3 % width as usize) >= (CORE - 1) as usize;
                assert_eq!(actual.to_bits(), if inside { expected.to_bits() } else { 0 }, "view_index={index} channel={i}");
            }
            assert_eq!(second.retouch_pool.resident_count(), 0);
            assert_eq!(second.cache_hub.request_cache_write_stats().accepted, 0);
            let media = second.material_cache().media_snapshot().unwrap();
            assert_eq!(media.disk_hits, if blocks.is_empty() { 1 } else { 2 });
            assert!(media.disk_owner_active_bytes > 0);
            assert!(second.cache_hub.request_cache_timings().restore_ms > 0.0);
            if matches!(view, View::Region { .. }) { assert_eq!(second.retouch.tiled_block_cache.len(), 2); }
        }
    }

    #[test]
    fn session_floor_rejection_is_best_effort_and_precedes_model_key_work() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let probe = Arc::new(TestSpaceProbe::ample());
        let store = Arc::new(CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap());
        let mut session = tiled_session(store, View::Preview, 4, 3);
        let params = AdjustParams::default();
        let strengths = [0.0; COUNT];
        let ctx = PersistentStageCtx { params: &params, strengths: &strengths, canvas: (4, 3), full: (4, 3), view: View::Preview, interactive: false, any_features: false, dir: None };
        probe.available.store(1 << 30, Ordering::Release);
        TILED_ENCODE_CALLS.with(|calls| calls.set(0));
        session.persist_tiled_stage_if_settled(&ctx, StageId::Textured.index(), None, &[], &Pixels::Memory(sample_rgb(36)), &[]).unwrap();
        let stats = session.cache_hub.request_cache_write_stats();
        assert_eq!((stats.rejected, stats.accepted), (1, 0));
        assert!(stats.last_error.unwrap().contains("best-effort persist rejected"));
        assert_eq!(session.cache_hub.request_cache_timings().key_build_ms, 0.0);
        TILED_ENCODE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
        session.cancel.cancel();
        assert!(session.persist_tiled_stage_if_settled(&ctx, StageId::Textured.index(), None, &[], &Pixels::Memory(sample_rgb(36)), &[]).unwrap_err().is::<crate::SdkCancellation>());
    }

    #[test]
    fn sparse_restore_rejects_bad_count_extent_lengths_options_and_trailing_bytes() {
        let encoded = encode_sparse_deltas([9; 32], &[sample_entry(4)], &|| Ok(())).unwrap();
        for (offset, replacement) in [(40, u32::MAX), (48, 0), (48, u32::MAX)] {
            let mut bytes = encoded.clone();
            bytes[offset..offset + 4].copy_from_slice(&replacement.to_le_bytes());
            assert!(decode_sparse_deltas(&bytes, [9; 32], &|| Ok(())).is_err());
        }
        for field in 0..5 {
            let mut entry = sample_entry(4);
            match field {
                0 => entry.delta_512 = vec![0.0; 47].into(),
                1 => entry.mask_512 = vec![0.0; 15].into(),
                2 => entry.wocan_512 = Some(vec![0.0; 15].into()),
                3 => entry.multihead_masks_512 = Some(vec![0.0; 47].into()),
                _ => entry.high_freq_512 = Some(vec![0.0; 47].into()),
            }
            let bytes = encode_sparse_deltas([9; 32], &[entry], &|| Ok(())).unwrap();
            assert!(decode_sparse_deltas(&bytes, [9; 32], &|| Ok(())).is_err());
        }
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(decode_sparse_deltas(&trailing, [9; 32], &|| Ok(())).is_err());
        assert!(decode_sparse_deltas(&encoded[..encoded.len() - 1], [9; 32], &|| Ok(())).is_err());
        assert!(decode_sparse_deltas(&encoded, [8; 32], &|| Ok(())).is_err());
        let mut option = encoded;
        option[52 + 8 + 48 * 4 + 8 + 16 * 4] = 2;
        assert!(decode_sparse_deltas(&option, [9; 32], &|| Ok(())).is_err());
    }

    fn sample_key() -> PersistentRetouchKey {
        PersistentRetouchKey {
            quality_class: RetouchQualityClass::ExactSettledPreview,
            source_sha256: [1; 32],
            decoded_base_identity: [2; 32],
            analysis_component_identities: [3; 32],
            l1_identity: [4; 32],
            effective_mask_identity: [5; 32],
            actual_model_sha256: [6; 32],
            external_weights_sha256: Some([7; 32]),
            execution_contract: [8; 32],
            upstream_identity: PersistentRetouchKey::canonical_upstream_digest(&[12.5, -0.0, 0.0]).unwrap(),
            roi_manifest_identity: [9; 32],
            payload_kind: PayloadKind::FeatureDelta512,
        }
    }

    fn temp_store(tag: &str) -> (PathBuf, CacheStore) {
        let dir = qa_test_root().join(format!("pm-sdk-reqcache-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = CacheStore::open_with_probe(&dir, Arc::new(TestSpaceProbe::ample())).unwrap();
        (dir, store)
    }

    #[test]
    fn f32_payloads_preserve_every_bit_and_cancel_between_batches() {
        use std::cell::Cell;
        let bits = [0u32, 0x8000_0000, 1, 0x007f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc0_1234, 0x3f80_0001];
        let rgb: Vec<f32> = (0..32_769).map(|i| f32::from_bits(bits[i % bits.len()])).collect();
        let encoded = encode_tiled_full_endpoint(10923, 1, &rgb, &|| Ok(())).unwrap();
        let decoded = decode_tiled_full_endpoint(&encoded, 10923, 1, &|| Ok(())).unwrap();
        assert_eq!(decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        let block = encode_tiled_block(10923, 1, &rgb, &|| Ok(())).unwrap();
        assert_eq!(decode_tiled_block(&block, 10923, 1, &|| Ok(())).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        for restore in [false, true] {
            let token = crate::CancellationToken::default();
            let _lease = token.enter(None).unwrap();
            let checks = Cell::new(0);
            let check = || {
                checks.set(checks.get() + 1);
                if checks.get() == 4 {
                    token.cancel();
                    token.reset();
                }
                token.check()
            };
            let result = if restore {
                decode_tiled_full_endpoint(&encoded, 10923, 1, &check).map(|_| ())
            } else {
                encode_tiled_full_endpoint(10923, 1, &rgb, &check).map(|_| ())
            };
            let error = recover_cache_error(result, &token).unwrap_err();
            assert!(error.is::<crate::SdkCancellation>(), "cancel/reset must not turn into a cache miss");
            assert_eq!(checks.get(), 4, "stop at the first cancelled batch");
        }
        assert!(decode_tiled_full_endpoint(&encoded[..encoded.len() - 1], 10923, 1, &|| Ok(())).is_err());
        assert!(decode_tiled_full_endpoint(&encoded, 10922, 1, &|| Ok(())).is_err());
    }

    #[test]
    fn recoverable_cache_failures_are_misses_but_typed_cancellation_always_propagates() {
        let token = crate::CancellationToken::default();
        assert!(recover_cache_error::<()>(Err(anyhow::anyhow!("bad cache payload")), &token).unwrap().is_none());
        let cancellation = crate::SdkCancellation { operation_generation: 1, current_generation: 2 };
        assert!(recover_cache_error::<()>(Err(cancellation.into()), &token).unwrap_err().is::<crate::SdkCancellation>());
        let mut session = Session::new(crate::SdkConfig { backend: crate::Backend::Cpu, ..Default::default() }).unwrap();
        let params = AdjustParams::default();
        let strengths = [0.0; COUNT];
        let ctx = PersistentStageCtx { params: &params, strengths: &strengths, canvas: (1, 1), full: (1, 1), view: View::Preview, interactive: false, any_features: false, dir: None };
        let _lease = session.cancel.enter(None).unwrap();
        session.cancel.cancel();
        session.cancel.reset();
        assert!(matches!(session.try_load_persistent_feature_delta(&ctx, StageId::Qyd.index(), &[]), Err(error) if error.is::<crate::SdkCancellation>()));
        assert!(matches!(session.try_load_persistent_tiled_stage(&ctx, StageId::Qyd.index(), 0, 0, 0, "geometry", &[]), Err(error) if error.is::<crate::SdkCancellation>()));
        assert!(session.persist_feature_deltas_if_settled(&ctx, StageId::Qyd.index(), &[], &[]).unwrap_err().is::<crate::SdkCancellation>());
        assert!(session.persist_tiled_stage_if_settled(&ctx, StageId::Qyd.index(), None, &[], &Pixels::Memory(Vec::new().into()), &[]).unwrap_err().is::<crate::SdkCancellation>());
    }

    #[test]
    fn persistent_retouch_key_separates_all_identities_and_canonicalizes_signed_zero() {
        let base = sample_key();
        assert!(base.is_persistable());

        // -0.0 and +0.0 upstream serialize identically.
        let mut neg_zero = base.clone();
        neg_zero.upstream_identity =
            PersistentRetouchKey::canonical_upstream_digest(&[12.5, 0.0, -0.0]).unwrap();
        assert_eq!(base.blob_key(), neg_zero.blob_key());

        let mut changed = base.clone();
        changed.source_sha256[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.decoded_base_identity[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.analysis_component_identities[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.l1_identity[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.effective_mask_identity[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.actual_model_sha256[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.external_weights_sha256 = None;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.execution_contract[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.upstream_identity =
            PersistentRetouchKey::canonical_upstream_digest(&[12.6, 0.0, 0.0]).unwrap();
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.roi_manifest_identity[0] ^= 1;
        assert_ne!(base.blob_key(), changed.blob_key());

        let mut changed = base.clone();
        changed.payload_kind = PayloadKind::EndpointRgb;
        assert_ne!(base.blob_key(), changed.blob_key());
    }

    #[test]
    fn non_settled_quality_tiers_never_read_or_write_request_cache() {
        let (dir, store) = temp_store("tiers");
        for class in [
            RetouchQualityClass::InteractiveApprox,
            RetouchQualityClass::NativeExport,
        ] {
            let mut key = sample_key();
            key.quality_class = class;
            assert!(!key.is_persistable());
            let entry = CachedFeatureDelta512 {
                roi_idx: 0,
                edge: 4,
                delta_512: vec![0.125; 4 * 4 * 3].into(),
                mask_512: vec![1.0; 4 * 4].into(),
                wocan_512: None,
                multihead_masks_512: None,
                high_freq_512: None,
            };
            put_sparse_feature_deltas(&store, &key, &[entry], PinLevel::SoftProject, &|| Ok(())).unwrap();
            assert!(get_sparse_feature_deltas(&store, &key, &|| Ok(())).unwrap().is_none());

            let mut ep_key = key.clone();
            ep_key.payload_kind = PayloadKind::EndpointRgb;
            put_tiled_full_endpoint(&store, &ep_key, 2, 2, &[0.5; 12], PinLevel::SoftProject, &|| Ok(()))
                .unwrap();
            assert!(get_tiled_full_endpoint(&store, &ep_key, 2, 2, &|| Ok(())).unwrap().is_none());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sparse_and_tiled_request_cache_roundtrip_is_bitwise_exact() {
        let (dir, store) = temp_store("roundtrip");
        let mut key = sample_key();
        let entry = CachedFeatureDelta512 {
            roi_idx: 2,
            edge: 4,
            delta_512: (0..48).map(|i| i as f32 / 47.0 - 0.5).collect(),
            mask_512: (0..16).map(|i| i as f32 / 15.0).collect(),
            wocan_512: Some(vec![0.375; 16].into()),
            multihead_masks_512: Some(vec![0.25; 48].into()),
            high_freq_512: Some(vec![-0.125; 48].into()),
        };
        put_sparse_feature_deltas(&store, &key, &[entry.clone()], PinLevel::SoftProject, &|| Ok(())).unwrap();
        let restored = get_sparse_feature_deltas(&store, &key, &|| Ok(()))
            .unwrap()
            .expect("sparse requestCache hit");
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].roi_idx, entry.roi_idx);
        assert_eq!(restored[0].edge, entry.edge);
        assert_eq!(restored[0].delta_512, entry.delta_512);
        assert_eq!(restored[0].mask_512, entry.mask_512);
        assert_eq!(restored[0].wocan_512, entry.wocan_512);
        assert_eq!(restored[0].multihead_masks_512, entry.multihead_masks_512);
        assert_eq!(restored[0].high_freq_512, entry.high_freq_512);

        key.payload_kind = PayloadKind::EndpointRgb;
        let ep: Vec<f32> = (0..12 * 3).map(|i| i as f32 * 0.013).collect();
        put_tiled_full_endpoint(&store, &key, 4, 3, &ep, PinLevel::SoftProject, &|| Ok(())).unwrap();
        let ep_back = get_tiled_full_endpoint(&store, &key, 4, 3, &|| Ok(()))
            .unwrap()
            .expect("tiled endpoint hit");
        assert_eq!(ep_back, ep);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn settled_feature_deltas_hit_across_separate_sessions_without_loading_models() {
        let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
        let source = dir.path().join("portrait.png");
        let (w, h) = (96u32, 128u32);
        image::RgbaImage::from_pixel(w, h, image::Rgba([140, 120, 100, 255]))
            .save(&source)
            .unwrap();
        let models_dir = dir.path().join("retouch_models");
        let paths = pm_ai::model_paths::resolve_retouch_paths(
            &models_dir,
            StageId::Qyd.spec().preset.key(),
        );
        std::fs::create_dir_all(paths.model.parent().unwrap()).unwrap();
        std::fs::write(&paths.model, b"deterministic-fake-onnx-bytes-for-digest-only").unwrap();

        let make_analysis = || {
            let mut bank = vec![0; w as usize * h as usize * 68];
            for y in (h as usize / 8)..(h as usize / 2) {
                for x in (w as usize / 4)..(3 * w as usize / 4) {
                    bank[(y * w as usize + x) * 68 + 3] = 220;
                }
            }
            let face = pm_ai::Face {
                bbox: [w as f32 / 4.0, h as f32 / 8.0, 3.0 * w as f32 / 4.0, h as f32 / 2.0],
                score: 1.0,
                kps: [[0.0; 2]; 5],
                landmarks: vec![],
                landmarks_194: None,
                pose_euler: None,
                skin_tone: [0.5; 3],
                person_id: None,
                instance_id: None,
                regions: Some(pm_ai::FaceRegions {
                    eye_l: [w as f32 * 3.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                    eye_r: [w as f32 * 5.0 / 8.0, h as f32 / 3.0, w as f32 / 24.0],
                    mouth: [0.0; 4],
                }),
            };
            Arc::new(crate::PhotoAnalysis {
                context: pm_ai::AIContext {
                    faces: vec![face],
                    ..Default::default()
                },
                source_width: w,
                source_height: h,
                proxy_width: w,
                proxy_height: h,
                person_count: 1,
                face_mask_rgba: None,
                local_tone_bank: Some(bank),
                retouch_patches: Vec::new(),
                slot_faces: [0, -1, -1, -1],
                person_previews: std::array::from_fn(|_| None),
                face_flows: Vec::new(),
                face_smooth_flows: Vec::new(),
                body_slim_flows: Vec::new(),
                body_shaping_materials: Vec::new(),
            })
        };

        let mut params = AdjustParams::default();
        params.retouch_qyd = 42.0;
        let strengths = crate::retouch::params::degrees_with_dir(&params, Some(&models_dir));
        let stage = StageId::Qyd.index();
        let expected_up = crate::retouch::feature_upstream_for_view_mode(
            &strengths,
            1.0,
            stage,
            View::Preview,
            true,
        );
        let entry = CachedFeatureDelta512 {
            roi_idx: 0,
            edge: 512,
            delta_512: (0..512 * 512 * 3).map(|i| (i % 48) as f32 / 47.0 - 0.5).collect(),
            mask_512: vec![1.0; 512 * 512].into(),
            wocan_512: None,
            multihead_masks_512: None,
            high_freq_512: None,
        };

        let cfg = crate::SdkConfig {
            backend: crate::Backend::Cpu,
            cache_dir: Some(dir.path().join("cache")),
            retouch_models_dir: Some(models_dir.clone()),
            ..Default::default()
        };

        {
            let mut s1 = Session::new(cfg.clone()).unwrap();
            install_test_cache_store(&mut s1, dir.path().join("cache/pm-cache"));
            s1.open(&source).unwrap();
            let a1 = make_analysis();
            crate::install_analysis(&mut s1, a1.clone()).unwrap();
            let feat1 = crate::retouch::features::Context::new(a1, &params, (w, h)).unwrap();
            assert!(!feat1.rois(stage).is_empty());
            s1.retouch.seed_test_preview_cache(w, h);
            {
                let cache = s1.retouch.cache_mut(View::Preview).unwrap();
                cache.features = Some(feat1);
            }
            let ctx = PersistentStageCtx {
                params: &params,
                strengths: &strengths,
                canvas: (w, h),
                full: (w, h),
                view: View::Preview,
                interactive: false,
                any_features: true,
                dir: Some(&models_dir),
            };
            s1.persist_feature_deltas_if_settled(&ctx, stage, &expected_up, &[entry.clone()]).unwrap();
            s1.cache_hub.sparse_persistence().unwrap().flush();
            let timings = s1.cache_hub.take_request_cache_timings();
            assert!(timings.key_build_ms > 0.0);
            assert!(timings.persist_ms > 0.0);
            assert_eq!(timings.restore_ms, 0.0);
            let empty = s1.cache_hub.take_request_cache_timings();
            assert_eq!(empty.key_build_ms + empty.restore_ms + empty.persist_ms, 0.0);
        }

        let mut s2 = Session::new(cfg).unwrap();
        install_test_cache_store(&mut s2, dir.path().join("cache/pm-cache"));
        s2.open(&source).unwrap();
        let a2 = make_analysis();
        crate::install_analysis(&mut s2, a2.clone()).unwrap();
        let feat2 = crate::retouch::features::Context::new(a2, &params, (w, h)).unwrap();
        s2.retouch.seed_test_preview_cache(w, h);
        {
            let cache = s2.retouch.cache_mut(View::Preview).unwrap();
            cache.features = Some(feat2);
        }
        let ctx2 = PersistentStageCtx {
            params: &params,
            strengths: &strengths,
            canvas: (w, h),
            full: (w, h),
            view: View::Preview,
            interactive: false,
            any_features: true,
            dir: Some(&models_dir),
        };
        let loaded = s2
            .try_load_persistent_feature_delta(&ctx2, stage, &expected_up)
            .unwrap()
            .expect("Session 2 must hit disk RequestCache before any ONNX load");
        let timings = s2.cache_hub.take_request_cache_timings();
        assert!(timings.key_build_ms > 0.0);
        assert!(timings.restore_ms > 0.0);
        assert_eq!(timings.persist_ms, 0.0);
        assert_eq!(s2.retouch_pool.resident_count(), 0);
        let max_abs = loaded[0]
            .delta_512
            .iter()
            .zip(entry.delta_512.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_abs, 0.0);

        // NativeExport (private file export scope) must NEVER read or write RequestCache,
        // even with interactive=false on View::Region!
        #[cfg(feature = "wgpu-backend")]
        {
            s2.retouch.begin_private_file_cache().unwrap();
            assert_eq!(
                s2.effective_quality_class(&ctx2),
                RetouchQualityClass::NativeExport
            );
            assert!(s2
                .try_load_persistent_feature_delta(&ctx2, stage, &expected_up)
                .unwrap()
                .is_none());
            s2.retouch.end_private_file_cache();
        }

        // Settled exact preview cache hit still intact after private export scope closes/rolls back
        assert!(s2
            .try_load_persistent_feature_delta(&ctx2, stage, &expected_up)
            .unwrap()
            .is_some());

        // InteractiveApprox MUST strictly exclude persistent disk `requestCache` reads & writes!
        let interactive_ctx = PersistentStageCtx {
            interactive: true,
            ..ctx2
        };
        assert_eq!(
            s2.effective_quality_class(&interactive_ctx),
            RetouchQualityClass::InteractiveApprox
        );
        assert!(!RetouchQualityClass::InteractiveApprox.is_persistable());
        assert!(s2
            .try_load_persistent_feature_delta(&interactive_ctx, stage, &expected_up)
            .unwrap()
            .is_none());

        // Interactive persist on a different stage MUST write ZERO blobs to disk cache
        let stage_alt = StageId::Flw.index();
        let mut alt_params = AdjustParams::default();
        alt_params.retouch_flw = 55.0;
        let alt_strengths = crate::retouch::params::degrees_with_dir(&alt_params, Some(&models_dir));
        let alt_up = crate::retouch::feature_upstream_for_view_mode(
            &alt_strengths,
            1.0,
            stage_alt,
            View::Preview,
            true,
        );
        let alt_models = pm_ai::model_paths::resolve_retouch_paths(
            &models_dir,
            StageId::Flw.spec().preset.key(),
        );
        std::fs::write(&alt_models.model, b"deterministic-flw-bytes").unwrap();
        let interactive_alt_ctx = PersistentStageCtx {
            params: &alt_params,
            strengths: &alt_strengths,
            interactive: true,
            ..ctx2
        };
        s2.persist_feature_deltas_if_settled(&interactive_alt_ctx, stage_alt, &alt_up, &[entry]).unwrap();
        let settled_alt_ctx = PersistentStageCtx {
            interactive: false,
            ..interactive_alt_ctx
        };
        assert!(s2
            .try_load_persistent_feature_delta(&settled_alt_ctx, stage_alt, &alt_up)
            .unwrap()
            .is_none());
    }

    #[test]
    fn execution_contract_digest_separates_ep_provider_tiling_and_producer() {
        let base = compute_execution_contract_digest(
            "neutral_gray",
            (1024, 1024),
            (4096, 4096),
            512,
            512,
            160,
            false,
            false,
            "sparse_roi_f32delta",
            "cuda",
            "uuid:abcd",
            "single_pass",
            REQUEST_CACHE_PRODUCER_REV,
        );
        let cpu = compute_execution_contract_digest(
            "neutral_gray",
            (1024, 1024),
            (4096, 4096),
            512,
            512,
            160,
            false,
            false,
            "sparse_roi_f32delta",
            "cpu",
            "uuid:abcd",
            "single_pass",
            REQUEST_CACHE_PRODUCER_REV,
        );
        let tiled = compute_execution_contract_digest(
            "neutral_gray",
            (1024, 1024),
            (4096, 4096),
            512,
            512,
            160,
            false,
            false,
            "sparse_roi_f32delta",
            "cuda",
            "uuid:abcd",
            "tiled",
            REQUEST_CACHE_PRODUCER_REV,
        );
        let old_ver = compute_execution_contract_digest(
            "neutral_gray",
            (1024, 1024),
            (4096, 4096),
            512,
            512,
            160,
            false,
            false,
            "sparse_roi_f32delta",
            "cuda",
            "uuid:abcd",
            "single_pass",
            "pm-retouch-req-v1",
        );
        assert_ne!(base, cpu);
        assert_ne!(base, tiled);
        assert_ne!(base, old_ver);
    }
}
