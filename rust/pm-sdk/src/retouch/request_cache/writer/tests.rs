use super::*;
use super::super::{codec::*, identity::*, store, PersistentStageCtx, recover_cache_error};
use crate::retouch::{registry::{StageId, COUNT}, Pixels, TiledBlockKey, View, CORE};
use crate::{AdjustParams, Session};
use anyhow::Result;
use super::super::store::MAX_REQUEST_BLOB_BYTES;
use std::path::PathBuf;

fn get_sparse_feature_deltas(store: &CacheStore, key: &PersistentRetouchKey, check: &dyn Fn() -> Result<()>) -> Result<Option<Vec<CachedFeatureDelta512>>> {
    store::get_sparse_feature_deltas(&crate::execution::CacheManager::new(0, 0), store, key, check, None)
}
fn get_tiled(kind: PayloadKind, store: &CacheStore, key: &PersistentRetouchKey, width: u32, height: u32, check: &dyn Fn() -> Result<()>) -> Result<Option<Vec<f32>>> {
    store::get_tiled(kind, &crate::execution::CacheManager::new(0, 0), store, key, width, height, check, None)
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
        get_tiled(PayloadKind::EndpointRgb, &reopened, &tiled_key(PayloadKind::EndpointRgb), 4, 3, &|| Ok(())).unwrap().unwrap(),
        get_tiled(PayloadKind::TiledBlockRgb, &reopened, &tiled_key(PayloadKind::TiledBlockRgb), 4, 3, &|| Ok(())).unwrap().unwrap(),
    ] {
        assert!(restored.iter().zip(rgb.iter()).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(Arc::strong_count(&rgb), 1);
}

#[test]
fn restored_tiled_payload_rejects_a_valid_prefix_with_trailing_data() {
    let rgb = sample_rgb(4 * 3 * 3);
    let mut endpoint = encode_tiled(PayloadKind::EndpointRgb, 4, 3, &rgb, &|| Ok(())).unwrap();
    endpoint.push(0);
    assert!(decode_tiled(PayloadKind::EndpointRgb, &endpoint, 4, 3, &|| Ok(())).is_err());
    let mut block = encode_tiled(PayloadKind::TiledBlockRgb, 4, 3, &rgb, &|| Ok(())).unwrap();
    block.push(0);
    assert!(decode_tiled(PayloadKind::TiledBlockRgb, &block, 4, 3, &|| Ok(())).is_err());
}

#[test]
fn tiled_floor_rejects_before_encode_and_store_rechecks_after_worker_serialization() {
    let dir = tempfile::tempdir_in(qa_test_root()).unwrap();
    let probe = Arc::new(TestSpaceProbe::ample());
    let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
    let rgb = sample_rgb(36);
    probe.available.store(1 << 30, Ordering::Release);
    TILED_ENCODE_CALLS.with(|calls| calls.set(0));
    assert!(put_tiled(PayloadKind::EndpointRgb, &store, &tiled_key(PayloadKind::EndpointRgb), 4, 3, &rgb, PinLevel::SoftProject, &|| Ok(())).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
    assert!(put_tiled(PayloadKind::TiledBlockRgb, &store, &tiled_key(PayloadKind::TiledBlockRgb), 4, 3, &rgb, PinLevel::SoftProject, &|| Ok(())).unwrap_err().is::<pm_cache::CacheQuotaBlocked>());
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
                PayloadKind::EndpointRgb => get_tiled(PayloadKind::EndpointRgb, &store_a, &key, 4, 3, &|| Ok(())),
                _ => get_tiled(PayloadKind::TiledBlockRgb, &store_a, &key, 4, 3, &|| Ok(())),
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
        face_mask_rgba: None, local_tone_bank: None, hat_mask: None, fine_masks: Default::default(), retouch_patches: Vec::new(),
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
    let stage = StageId::FaceTexturedSmooth.index();
    let model = pm_ai::model_paths::resolve_retouch_paths(&models, StageId::FaceTexturedSmooth.spec().preset.key()).model;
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
                blocks.push((TiledBlockKey { geom_key: "geometry".into(), stage, upstream: crate::retouch::dependency_bits(&upstream), gx, gy: 0 }, Arc::new(block)));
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
        let exec_pos = crate::retouch::EXEC_ORDER.iter().position(|&s| s == stage).unwrap();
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
    session.persist_tiled_stage_if_settled(&ctx, StageId::FaceTexturedSmooth.index(), None, &[], &Pixels::Memory(sample_rgb(36)), &[]).unwrap();
    let stats = session.cache_hub.request_cache_write_stats();
    assert_eq!((stats.rejected, stats.accepted), (1, 0));
    assert!(stats.last_error.unwrap().contains("best-effort persist rejected"));
    assert_eq!(session.cache_hub.request_cache_timings().key_build_ms, 0.0);
    TILED_ENCODE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
    session.cancel.cancel();
    assert!(session.persist_tiled_stage_if_settled(&ctx, StageId::FaceTexturedSmooth.index(), None, &[], &Pixels::Memory(sample_rgb(36)), &[]).unwrap_err().is::<crate::SdkCancellation>());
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
    let encoded = encode_tiled(PayloadKind::EndpointRgb, 10923, 1, &rgb, &|| Ok(())).unwrap();
    let decoded = decode_tiled(PayloadKind::EndpointRgb, &encoded, 10923, 1, &|| Ok(())).unwrap();
    assert_eq!(decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let block = encode_tiled(PayloadKind::TiledBlockRgb, 10923, 1, &rgb, &|| Ok(())).unwrap();
    assert_eq!(decode_tiled(PayloadKind::TiledBlockRgb, &block, 10923, 1, &|| Ok(())).unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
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
            decode_tiled(PayloadKind::EndpointRgb, &encoded, 10923, 1, &check).map(|_| ())
        } else {
            encode_tiled(PayloadKind::EndpointRgb, 10923, 1, &rgb, &check).map(|_| ())
        };
        let error = recover_cache_error(result, &token).unwrap_err();
        assert!(error.is::<crate::SdkCancellation>(), "cancel/reset must not turn into a cache miss");
        assert_eq!(checks.get(), 4, "stop at the first cancelled batch");
    }
    assert!(decode_tiled(PayloadKind::EndpointRgb, &encoded[..encoded.len() - 1], 10923, 1, &|| Ok(())).is_err());
    assert!(decode_tiled(PayloadKind::EndpointRgb, &encoded, 10922, 1, &|| Ok(())).is_err());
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
    assert!(matches!(session.try_load_persistent_feature_delta(&ctx, StageId::EyeBag.index(), &[]), Err(error) if error.is::<crate::SdkCancellation>()));
    assert!(matches!(session.try_load_persistent_tiled_stage(&ctx, StageId::EyeBag.index(), 0, 0, 0, "geometry", &[]), Err(error) if error.is::<crate::SdkCancellation>()));
    assert!(session.persist_feature_deltas_if_settled(&ctx, StageId::EyeBag.index(), &[], &[]).unwrap_err().is::<crate::SdkCancellation>());
    assert!(session.persist_tiled_stage_if_settled(&ctx, StageId::EyeBag.index(), None, &[], &Pixels::Memory(Vec::new().into()), &[]).unwrap_err().is::<crate::SdkCancellation>());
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
        put_tiled(PayloadKind::EndpointRgb, &store, &ep_key, 2, 2, &[0.5; 12], PinLevel::SoftProject, &|| Ok(()))
            .unwrap();
        assert!(get_tiled(PayloadKind::EndpointRgb, &store, &ep_key, 2, 2, &|| Ok(())).unwrap().is_none());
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
    put_tiled(PayloadKind::EndpointRgb, &store, &key, 4, 3, &ep, PinLevel::SoftProject, &|| Ok(())).unwrap();
    let ep_back = get_tiled(PayloadKind::EndpointRgb, &store, &key, 4, 3, &|| Ok(()))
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
        StageId::EyeBag.spec().preset.key(),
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
            visibility_142: None,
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
            hat_mask: None,
            fine_masks: Default::default(),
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
    params.retouch_eye_bag = 42.0;
    let strengths = crate::retouch::params::degrees_with_dir(&params, Some(&models_dir));
    let stage = StageId::EyeBag.index();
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
    let stage_alt = StageId::NasolabialFolds.index();
    let mut alt_params = AdjustParams::default();
    alt_params.retouch_nasolabial_folds = 55.0;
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
        StageId::NasolabialFolds.spec().preset.key(),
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
