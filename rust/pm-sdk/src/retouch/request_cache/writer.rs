use super::codec::sparse_payload_bytes;
#[cfg(test)]
use super::codec::tiled_payload_bytes;
use super::identity::{PayloadKind, PersistentRetouchKey, REQUEST_BLOB_KEY_LEN};
use super::store::put_sparse_feature_deltas;
#[cfg(test)]
use super::store::put_tiled;
use super::CachedFeatureDelta512;
use anyhow::{bail, ensure, Context, Result};
use pm_cache::{CachePartition, CacheStore, PinLevel};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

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

pub(super) enum WritePayload {
    Sparse(Vec<CachedFeatureDelta512>),
    #[cfg(test)]
    TiledFull {
        width: u32,
        height: u32,
        rgb: Arc<Vec<f32>>,
    },
    #[cfg(test)]
    TiledBlock {
        width: u32,
        height: u32,
        rgb: Arc<Vec<f32>>,
    },
}

impl WritePayload {
    fn sizes(&self) -> Result<(PayloadKind, usize, u64)> {
        match self {
            Self::Sparse(entries) => {
                let bytes = sparse_payload_bytes(entries)?;
                let retained = (bytes as u64)
                    .checked_add(
                        (entries.len() as u64)
                            .checked_mul(1024)
                            .context("sparse metadata size overflow")?,
                    )
                    .context("sparse snapshot size overflow")?;
                Ok((PayloadKind::FeatureDelta512, bytes, retained))
            }
            #[cfg(test)]
            Self::TiledFull { width, height, rgb } | Self::TiledBlock { width, height, rgb } => {
                let bytes = tiled_payload_bytes(*width, *height, rgb.len())?;
                let retained = (rgb.capacity() as u64)
                    .checked_mul(4)
                    .context("tiled snapshot size overflow")?;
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
struct RequestCacheWriteStats {
    pub accepted: u64,
    pub rejected: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub queue_wait_ms: f64,
    pub background_ms: f64,
    pub last_error: Option<String>,
}

/// One worker per cache hub; pending and active writes share the process-wide RAM cap.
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

    #[cfg(test)]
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
                                #[cfg(test)]
                                WritePayload::TiledFull { width, height, rgb } => put_tiled(PayloadKind::EndpointRgb,
                                    &worker_store, &job.key, *width, *height, rgb, PinLevel::SoftProject, &check,
                                ),
                                #[cfg(test)]
                                WritePayload::TiledBlock { width, height, rgb } => put_tiled(PayloadKind::TiledBlockRgb,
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
                            // A slow logger must not block foreground queue admission.
                            let diagnostic = if outcome == "completed" {
                                String::new()
                            } else {
                                format!(" error={}", stats.last_error.as_deref().unwrap_or(""))
                            };
                            drop(stats);
                            eprintln!(
                                "[pm-sdk] requestCache background kind={:?} outcome={outcome} queue_ms={queue_ms:.3} background_ms={background_ms:.3}{diagnostic}",
                                job.key.payload_kind,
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
        Ok(Self {
            sender: Some(sender),
            worker: Some(worker),
            store,
            budget,
            stats,
        })
    }

    #[cfg(test)]
    fn stats(&self) -> RequestCacheWriteStats {
        self.stats.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn rejected(&self, error: &anyhow::Error) {
        let mut stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
        stats.rejected += 1;
        stats.last_error = Some(format!("best-effort persist rejected: {error:#}"));
    }

    /// No disk reservation: reject unwritable volume/oversize payload before constructing a cache key.
    pub(super) fn preflight(&self, payload_bytes: usize) -> Result<()> {
        let result = self
            .store
            .preflight_blob_write(
                CachePartition::RequestCache,
                REQUEST_BLOB_KEY_LEN,
                payload_bytes,
            )
            .map(|_| ());
        if let Err(error) = &result {
            self.rejected(error);
        }
        result
    }

    pub(super) fn enqueue(
        &self,
        key: PersistentRetouchKey,
        entries: &[CachedFeatureDelta512],
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        if entries.is_empty() {
            return Ok(());
        }
        self.enqueue_payload(key, WritePayload::Sparse(entries.to_vec()), cancel)
    }

    pub(super) fn enqueue_payload(
        &self,
        key: PersistentRetouchKey,
        payload: WritePayload,
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        let stamp = cancel.operation_stamp();
        cancel.check_stamp(&stamp)?;
        if !key.is_persistable() {
            return Ok(());
        }
        let result = (|| {
            let (kind, payload_bytes, retained_bytes) = payload.sizes()?;
            ensure!(
                kind == key.payload_kind,
                "requestCache payload/key kind mismatch"
            );
            let worker_bytes = pm_cache::blob::estimate_streaming_ram_bytes(payload_bytes);
            // Sparse writes stream directly. The legacy fixtures retain an encoded buffer.
            let encoded_bytes = match &payload {
                WritePayload::Sparse(_) => 0,
                #[cfg(test)]
                WritePayload::TiledFull { .. } | WritePayload::TiledBlock { .. } => payload_bytes as u64,
            };
            let ram_bytes = retained_bytes
                .checked_add(encoded_bytes)
                .and_then(|bytes| bytes.checked_add(worker_bytes))
                .and_then(|bytes| bytes.checked_add(64 * 1024)) // f32 little-endian batch
                .and_then(|bytes| bytes.checked_add(std::mem::size_of::<SparseWriteJob>() as u64))
                .context("pending requestCache compression size overflow")?;
            let ram = self.budget.reserve(ram_bytes)?;
            let job = SparseWriteJob {
                key,
                payload,
                cancel: cancel.clone(),
                stamp: stamp.clone(),
                queued_at: Instant::now(),
                _ram: ram,
            };
            match self
                .sender
                .as_ref()
                .context("requestCache worker closed")?
                .try_send(SparseWriteMessage::Write(job))
            {
                Ok(()) => Ok(()),
                Err(error) => bail!("requestCache queue unavailable: {error}"),
            }
        })();
        match &result {
            Ok(()) => {
                self.stats
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .accepted += 1
            }
            Err(error) => self.rejected(error),
        }
        result?;
        cancel.check_stamp(&stamp)
    }

    #[cfg(test)]
    pub(crate) fn flush(&self) {
        let (done, received) = mpsc::channel();
        self.sender
            .as_ref()
            .unwrap()
            .send(SparseWriteMessage::Flush(done))
            .unwrap();
        received
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
    }
}

impl Drop for SparseDeltaPersistence {
    fn drop(&mut self) {
        self.sender.take();
        if self
            .worker
            .take()
            .is_some_and(|worker| worker.join().is_err())
        {
            let diagnostic = "requestCache worker panicked while shutting down".to_string();
            eprintln!("[pm-sdk] requestCache: {diagnostic}");
            let mut stats = self.stats.lock().unwrap_or_else(|p| p.into_inner());
            stats.failed += 1;
            stats.last_error = Some(diagnostic);
        }
    }
}

#[cfg(test)]
mod tests;
