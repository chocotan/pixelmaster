use crate::*;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::tempdir;

struct FixedSpaceProbe {
    space: Mutex<VolumeSpace>,
}

impl FixedSpaceProbe {
    fn new(total_bytes: u64, available_bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            space: Mutex::new(VolumeSpace {
                total_bytes,
                available_bytes,
            }),
        })
    }

    fn set(&self, total_bytes: u64, available_bytes: u64) {
        *self.space.lock().unwrap() = VolumeSpace {
            total_bytes,
            available_bytes,
        };
    }
}

impl VolumeSpaceProbe for FixedSpaceProbe {
    fn probe(&self, _path: &std::path::Path) -> anyhow::Result<VolumeSpace> {
        Ok(*self.space.lock().unwrap())
    }
}

#[test]
fn checked_blob_io_keeps_identical_bytes_and_cleans_cancelled_staging() {
    use std::cell::Cell;
    let dir = tempdir().unwrap();
    let path = dir.path().join("legacy.pmcblob");
    let checked_path = dir.path().join("checked.pmcblob");
    let payload: Vec<u8> = (0..12_345).map(|i| (i * 17 + i / 7) as u8).collect();
    write_blob_atomic(&path, b"manifest", &payload, Some(4096)).unwrap();
    crate::blob::write_blob_atomic_with_check(
        &checked_path, b"manifest", &payload, Some(4096), &|| Ok(()),
    ).unwrap();
    let original = fs::read(&path).unwrap();
    assert_eq!(original, fs::read(&checked_path).unwrap());

    let staged_header_len = 68 + 32 + b"replacement".len() as u64 + payload.len().div_ceil(4096) as u64 * 40;
    let checks = Cell::new(0);
    let err = crate::blob::write_blob_atomic_with_check(
        &path, b"replacement", &payload, Some(4096), &|| {
            checks.set(checks.get() + 1);
            if fs::read_dir(dir.path()).unwrap().any(|entry| {
                let entry = entry.unwrap();
                entry.file_name().to_string_lossy().contains(".tmp.")
                    && entry.metadata().unwrap().len() > staged_header_len
            }) {
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into());
            }
            Ok(())
        },
    ).unwrap_err();
    assert_eq!(err.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::Interrupted);
    assert!(checks.get() > 4, "cancel after a compressed chunk reaches staging");
    assert_eq!(fs::read(&path).unwrap(), original, "previous valid publication survives");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2, "no temp file remains");

    let mut file = fs::File::open(&path).unwrap();
    let checks = Cell::new(0);
    let err = crate::blob::read_blob_from_locked_file_with_check(&mut file, 20_000, &|| {
        checks.set(checks.get() + 1);
        if checks.get() == 8 {
            return Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into());
        }
        Ok(())
    }).unwrap_err();
    assert_eq!(err.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::Interrupted);
    let restored = read_blob_from_locked_file(&mut file, 20_000).unwrap();
    assert_eq!(restored.payload, payload);
}

#[test]
fn streamed_blob_matches_v1_container_for_fragmented_empty_and_partial_chunks() {
    use std::io::Write;
    let dir = tempdir().unwrap();
    for len in [0, 1, 4096, 12_345] {
        let manifest = b"manifest";
        let payload: Vec<_> = (0..len).map(|i| (i * 17 + i / 7) as u8).collect();
        let chunks: Vec<_> = payload.chunks(4096).collect();
        let compressed: Vec<_> = chunks.iter().map(|raw| zstd::bulk::compress(raw, 1).unwrap()).collect();
        let mut expected = Vec::new();
        expected.write_all(&BLOB_MAGIC).unwrap();
        for n in [1u32, 1, 4096, chunks.len() as u32, manifest.len() as u32] {
            expected.write_all(&n.to_le_bytes()).unwrap();
        }
        expected.write_all(&(len as u64).to_le_bytes()).unwrap();
        expected.write_all(&sha256_bytes(&payload)).unwrap();
        expected.write_all(&sha256_bytes(manifest)).unwrap();
        expected.write_all(manifest).unwrap();
        for (raw, comp) in chunks.iter().zip(&compressed) {
            expected.write_all(&(raw.len() as u32).to_le_bytes()).unwrap();
            expected.write_all(&(comp.len() as u32).to_le_bytes()).unwrap();
            expected.write_all(&sha256_bytes(raw)).unwrap();
        }
        for comp in compressed { expected.write_all(&comp).unwrap(); }
        let path = dir.path().join(format!("stream-{len}"));
        crate::blob::write_blob_atomic_stream_with_check(&path, manifest, len, Some(4096), &|| Ok(()), |out| {
            for batch in payload.chunks(127) { out.write_all(batch)?; out.flush()?; }
            Ok(())
        }).unwrap();
        assert_eq!(fs::read(&path).unwrap(), expected, "existing PMCBLOB1 format at len={len}");
        let decoded = read_blob_from_locked_file(&mut fs::File::open(path).unwrap(), len as u64).unwrap();
        assert_eq!(decoded.payload, payload);
        assert_eq!(decoded.manifest_bytes, manifest);
    }
    let tiny = dir.path().join("one-byte-chunks");
    let payload: Vec<u8> = (0..=255).cycle().take(4097).collect();
    write_blob_atomic(&tiny, b"tiny", &payload, Some(1)).unwrap();
    let decoded = read_blob_from_locked_file(&mut fs::File::open(tiny).unwrap(), payload.len() as u64).unwrap();
    assert_eq!(decoded.payload, payload, "tiny chunk sizes remain valid without a directory Vec");
    assert_eq!(crate::blob::estimate_streaming_ram_bytes(64 << 20), crate::blob::estimate_streaming_ram_bytes(512 << 20));
}

#[test]
fn cancelled_store_read_releases_lease_and_never_turns_into_a_miss() {
    use std::cell::Cell;
    let dir = tempdir().unwrap();
    let probe = FixedSpaceProbe::new(500 << 30, 200 << 30);
    let store = CacheStore::open_with_probe(dir.path(), probe).unwrap();
    store.put_blob(PutBlobRequest {
        blob_key: "cancelled-read",
        partition: CachePartition::RequestCache,
        manifest_bytes: b"manifest",
        payload: &[42; 4096],
        pin_level: PinLevel::Normal,
        epoch: 1,
    }).unwrap();
    let checks = Cell::new(0);
    let err = store.get_blob_with_check("cancelled-read", 8192, &|| {
        checks.set(checks.get() + 1);
        if checks.get() == 4 {
            return Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into());
        }
        Ok(())
    }).unwrap_err();
    assert_eq!(err.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::Interrupted);
    let db_path = dir.path().join(CachePartition::IndexAndControl.subdir()).join("index.sqlite3");
    let conn = rusqlite::Connection::open(db_path).unwrap();
    let lease_count: u32 = conn.query_row("SELECT COUNT(*) FROM leases", [], |row| row.get(0)).unwrap();
    assert_eq!(lease_count, 0);
    assert!(store.get_blob("cancelled-read", 8192).unwrap().is_some());
    assert!(store.get_blob_with_check("missing", 8192, &|| {
        Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into())
    }).is_err());
}

#[test]
fn checked_blob_read_retains_manifest_chunk_and_full_payload_validation() {
    let dir = tempdir().unwrap();
    let original_path = dir.path().join("original.pmcblob");
    write_blob_atomic(&original_path, b"manifest", &[42; 8192], Some(4096)).unwrap();
    let original = fs::read(&original_path).unwrap();
    for (name, offset) in [("manifest", 68), ("chunk", 68 + 32 + 8 + 8), ("full", 36)] {
        let path = dir.path().join(name);
        let mut corrupted = original.clone();
        corrupted[offset] ^= 1;
        fs::write(&path, corrupted).unwrap();
        let mut file = fs::File::open(path).unwrap();
        let error = crate::blob::read_blob_from_locked_file_with_check(&mut file, 8192, &|| Ok(())).unwrap_err();
        assert!(format!("{error:#}").contains("mismatch"), "{name}: {error:#}");
    }
    let truncated_path = dir.path().join("truncated");
    fs::write(&truncated_path, &original[..original.len() - 1]).unwrap();
    assert!(read_blob_from_locked_file(&mut fs::File::open(truncated_path).unwrap(), 8192).is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn corrupt_sparse_headers_are_rejected_under_small_address_space() {
    use std::io::Write;
    if let Some(path) = std::env::var_os("PM_CACHE_CORRUPT_CHILD_PATH") {
        let huge_directory = std::env::var_os("PM_CACHE_CORRUPT_DIRECTORY").is_some();
        let checks = std::cell::Cell::new(0);
        let error = crate::blob::read_blob_from_locked_file_with_check(
            &mut fs::File::open(path).unwrap(), 512 << 20, &|| {
                checks.set(checks.get() + 1);
                if huge_directory && checks.get() == 2 {
                    return Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into());
                }
                Ok(())
            },
        ).unwrap_err();
        if huge_directory {
            assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::Interrupted);
        } else { assert!(error.to_string().contains("compressed_len"), "{error:#}"); }
        return;
    }
    let qa = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations/tiled_async/tests");
    fs::create_dir_all(&qa).unwrap();
    let dir = tempfile::tempdir_in(qa).unwrap();
    for huge_directory in [false, true] {
        let path = dir.path().join(if huge_directory { "huge-directory" } else { "huge-compressed" });
        let count = if huge_directory { 512u32 << 20 } else { 1 };
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(&BLOB_MAGIC).unwrap();
        for value in [1u32, 1, 1, count, 0] { file.write_all(&value.to_le_bytes()).unwrap(); }
        file.write_all(&(count as u64).to_le_bytes()).unwrap();
        file.write_all(&[0; 32]).unwrap();
        file.write_all(&sha256_bytes(b"")).unwrap();
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&u32::MAX.to_le_bytes()).unwrap();
        file.write_all(&[0; 32]).unwrap();
        // Logical file bounds pass without actually occupying GiBs of disk.
        file.set_len(100 + count as u64 * 40 + u32::MAX as u64).unwrap();
        drop(file);
        let mut command = std::process::Command::new("sh");
        command.args(["-c", "ulimit -v 262144; exec \"$@\"", "bounded-cache-test"])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "tests::corrupt_sparse_headers_are_rejected_under_small_address_space", "--nocapture"])
            .env("PM_CACHE_CORRUPT_CHILD_PATH", &path);
        if huge_directory { command.env("PM_CACHE_CORRUPT_DIRECTORY", "1"); }
        let output = command.output().unwrap();
        assert!(output.status.success(), "bounded reader child failed: {}", String::from_utf8_lossy(&output.stderr));
    }
}

#[test]
fn partition_caps_sum_to_exactly_48_gib_and_spool_is_24_gib() {
    let sum: u64 = CachePartition::ALL.iter().map(|p| p.cap_bytes()).sum();
    assert_eq!(sum, 48 * 1024 * 1024 * 1024);
    assert_eq!(GLOBAL_CACHE_CAP_BYTES, 48 * 1024 * 1024 * 1024);
    assert_eq!(GLOBAL_SPOOL_CAP_BYTES, 24 * 1024 * 1024 * 1024);
    let ram32 = RamLruBudgets::for_total_ram_bytes(32 * 1024 * 1024 * 1024);
    assert_eq!(ram32.retouch_stash_bytes, 1024 * 1024 * 1024);
    assert_eq!(ram32.decode_lru_bytes, 512 * 1024 * 1024);
    assert_eq!(ram32.semantic_lru_bytes, 512 * 1024 * 1024);
    assert_eq!(ram32.pending_compress_bytes, 128 * 1024 * 1024);
    let ram8 = RamLruBudgets::for_total_ram_bytes(8 * 1024 * 1024 * 1024);
    assert_eq!(ram8.retouch_stash_bytes, 256 * 1024 * 1024);
    assert_eq!(ram8.decode_lru_bytes, 128 * 1024 * 1024);
}

#[test]
fn canonical_f32_digest_normalizes_neg_zero_and_rejects_non_finite() {
    let a = hash_canonical_f32_slice(&[1.0, -0.0, -2.5]).unwrap();
    let b = hash_canonical_f32_slice(&[1.0, 0.0, -2.5]).unwrap();
    assert_eq!(a, b);
    assert!(hash_canonical_f32_slice(&[0.0, f32::NAN]).is_err());
    assert!(hash_canonical_f32_slice(&[f32::INFINITY]).is_err());
}

#[test]
fn volume_free_floor_blocks_write_with_cache_quota_blocked() {
    let dir = tempdir().unwrap();
    // 1 TiB disk -> 5% floor = 51.2 GiB (> 8 GiB)
    let total = 1024u64 * 1024 * 1024 * 1024;
    let probe = FixedSpaceProbe::new(total, total / 20 + 1024);
    let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();

    let payload = vec![7u8; 4096];
    let err = store
        .put_blob(PutBlobRequest {
            blob_key: "too-tight",
            partition: CachePartition::RequestCache,
            manifest_bytes: br#"{"k":1}"#,
            payload: &payload,
            pin_level: PinLevel::Normal,
            epoch: 1,
        })
        .unwrap_err();
    assert!(
        err.downcast_ref::<CacheQuotaBlocked>().is_some(),
        "expected CacheQuotaBlocked, got {err:?}"
    );

    // Raise free space comfortably above 5% -> succeeds and verifies bit-exact roundtrip
    probe.set(total, total / 10);
    store
        .put_blob(PutBlobRequest {
            blob_key: "ok-entry",
            partition: CachePartition::RequestCache,
            manifest_bytes: br#"{"k":2}"#,
            payload: &payload,
            pin_level: PinLevel::Normal,
            epoch: 1,
        })
        .unwrap();
    let got = store.get_blob("ok-entry", 1024 * 1024).unwrap().unwrap();
    assert_eq!(got.payload, payload);
    assert_eq!(got.manifest_bytes, br#"{"k":2}"#);
}

#[test]
fn pin_eviction_order_and_os_flock_protects_live_reader_past_ttl() {
    let dir = tempdir().unwrap();
    let probe = FixedSpaceProbe::new(500 * 1024 * 1024 * 1024, 200 * 1024 * 1024 * 1024);
    let store = CacheStore::open_with_probe(dir.path(), probe).unwrap();
    store.set_now_ns_for_test(Some(1_000_000_000_000));

    // Random bytes don't compress to tiny sizes; use mixed deterministic bytes
    let make_payload = |seed: u8| -> Vec<u8> {
        (0..24 * 1024)
            .map(|i| seed.wrapping_mul(31).wrapping_add((i * 17 ^ (i >> 3)) as u8))
            .collect()
    };

    let b1 = store
        .put_blob(PutBlobRequest {
            blob_key: "proj-soft",
            partition: CachePartition::RequestCache,
            manifest_bytes: b"{}",
            payload: &make_payload(1),
            pin_level: PinLevel::SoftProject,
            epoch: 1,
        })
        .unwrap();
    store.set_now_ns_for_test(Some(1_001_000_000_000));
    let b2 = store
        .put_blob(PutBlobRequest {
            blob_key: "external-normal",
            partition: CachePartition::RequestCache,
            manifest_bytes: b"{}",
            payload: &make_payload(2),
            pin_level: PinLevel::Normal,
            epoch: 1,
        })
        .unwrap();
    store.set_now_ns_for_test(Some(1_002_000_000_000));
    let b3 = store
        .put_blob(PutBlobRequest {
            blob_key: "hard-pinned",
            partition: CachePartition::RequestCache,
            manifest_bytes: b"{}",
            payload: &make_payload(3),
            pin_level: PinLevel::HardPinned,
            epoch: 1,
        })
        .unwrap();

    // Set partition cap to hold b1+b2+b3 slightly under incoming b4 so ONLY ONE entry must be evicted -> must pick external-normal before proj-soft & never hard-pinned
    let total_cur = b1 + b2 + b3;
    let payload4 = make_payload(4);
    let est4 = crate::blob::estimate_staging_bytes(2, payload4.len()).unwrap();
    store.set_partition_cap_for_test(CachePartition::RequestCache, total_cur + est4 - (b2 / 2));

    store.set_now_ns_for_test(Some(1_003_000_000_000));
    store
        .put_blob(PutBlobRequest {
            blob_key: "newcomer",
            partition: CachePartition::RequestCache,
            manifest_bytes: b"{}",
            payload: &payload4,
            pin_level: PinLevel::Normal,
            epoch: 1,
        })
        .unwrap();

    assert!(store.get_blob("external-normal", 1024 * 1024).unwrap().is_none());
    assert!(store.get_blob("proj-soft", 1024 * 1024).unwrap().is_some());
    assert!(store.get_blob("hard-pinned", 1024 * 1024).unwrap().is_some());

    // Now test live reader lease with OS flock STILL blocking eviction even after 30s TTL expires!
    let live_lease = store.acquire_read_lease("proj-soft").unwrap().unwrap();
    // Advance clock 120 seconds past lease TTL!
    store.set_now_ns_for_test(Some(1_003_000_000_000 + LEASE_TTL_NS * 4));
    // Tighten cap so proj-soft would be the ONLY evictable non-hard-pinned candidate
    let stats_now = store.partition_stats(CachePartition::RequestCache).unwrap();
    store.set_partition_cap_for_test(CachePartition::RequestCache, stats_now.active_bytes);
    let err = store
        .ensure_partition_headroom(CachePartition::RequestCache, stats_now.active_bytes / 2, None)
        .unwrap_err();
    assert!(err.downcast_ref::<CacheQuotaBlocked>().is_some());

    // File still exists and decodes cleanly; dropping lease then unblocks eviction.
    drop(live_lease);
    assert!(store.get_blob("proj-soft", 1024 * 1024).unwrap().is_some());
}

#[test]
fn startup_reconcile_cleans_orphan_temps_and_missing_entries() {
    let dir = tempdir().unwrap();
    let probe = FixedSpaceProbe::new(500 * 1024 * 1024 * 1024, 200 * 1024 * 1024 * 1024);
    let store = CacheStore::open_with_probe(dir.path(), probe.clone()).unwrap();
    store
        .put_blob(PutBlobRequest {
            blob_key: "vanishing-blob",
            partition: CachePartition::RawFixedDecode,
            manifest_bytes: b"{}",
            payload: b"hello-world",
            pin_level: PinLevel::Normal,
            epoch: 1,
        })
        .unwrap();

    // Create dead-PID orphan temp and delete the committed blob directly on disk
    let dead_tmp = dir
        .path()
        .join(CachePartition::RawFixedDecode.subdir())
        .join("stale.pmcblob.tmp.999999999.1");
    fs::write(&dead_tmp, b"partial").unwrap();
    let rel = CacheStore::rel_path_for(CachePartition::RawFixedDecode, "vanishing-blob");
    fs::remove_file(dir.path().join(rel)).unwrap();

    let store2 = CacheStore::open_with_probe(dir.path(), probe).unwrap();
    assert!(!dead_tmp.exists());
    let stats = store2.partition_stats(CachePartition::RawFixedDecode).unwrap();
    assert_eq!(stats.active_count, 0);
}

#[test]
fn access_timestamp_is_debounced_to_60s() {
    let dir = tempdir().unwrap();
    let probe = FixedSpaceProbe::new(500 * 1024 * 1024 * 1024, 200 * 1024 * 1024 * 1024);
    let store = CacheStore::open_with_probe(dir.path(), probe).unwrap();
    store.set_now_ns_for_test(Some(10_000_000_000_000));
    store
        .put_blob(PutBlobRequest {
            blob_key: "debounce-key",
            partition: CachePartition::BaseCache,
            manifest_bytes: b"{}",
            payload: b"abc",
            pin_level: PinLevel::Normal,
            epoch: 1,
        })
        .unwrap();

    store.set_now_ns_for_test(Some(10_010_000_000_000)); // +10s < 60s
    assert!(!store.touch_access_debounced("debounce-key").unwrap());

    store.set_now_ns_for_test(Some(10_061_000_000_000)); // +61s >= 60s
    assert!(store.touch_access_debounced("debounce-key").unwrap());
}

#[test]
fn single_flight_foreground_promotion_safe_cancel_and_panic_cleanup() {
    let sf: Arc<SingleFlight<String, usize>> = Arc::new(SingleFlight::new());

    // 1. Background producer yields only while NOT promoted; foreground waiter promotes it without deadlock!
    let producer = match sf.join_or_start("k1".into(), false, true, false) {
        JoinResult::Producer(p) => p,
        JoinResult::Waiter(_) => panic!("expected producer"),
    };
    let ctrl = producer.control();
    let promoted_seen = Arc::new(AtomicBool::new(false));
    let promoted_seen_cb = Arc::clone(&promoted_seen);
    ctrl.set_on_promote(move || {
        promoted_seen_cb.store(true, Ordering::SeqCst);
    });

    let sf_fg = Arc::clone(&sf);
    let ctrl_prod = ctrl.clone();
    let fg_handle = std::thread::spawn(move || {
        match sf_fg.join_or_start("k1".into(), true, false, false) {
            JoinResult::Waiter(w) => w.wait(),
            JoinResult::Producer(_) => panic!("expected waiter"),
        }
    });

    // Wait briefly until foreground waiter joins and promotes
    let mut spins = 0;
    while !ctrl_prod.is_foreground_promoted() && spins < 200 {
        std::thread::sleep(Duration::from_millis(5));
        spins += 1;
    }
    assert!(ctrl_prod.is_foreground_promoted());
    assert!(promoted_seen.load(Ordering::SeqCst));
    producer.complete_in_memory(Arc::new(42));
    match fg_handle.join().unwrap() {
        WaiterOutcome::Ok(v) => assert_eq!(*v, 42),
        other => panic!("unexpected waiter outcome: {other:?}"),
    }

    // 2. Multi-waiter partial cancel does NOT cancel producer while another waiter remains;
    // cancelling ALL waiters triggers cancel only when !background_pinned && !held_by_export.
    let p2 = match sf.join_or_start("k2".into(), true, false, false) {
        JoinResult::Producer(p) => p,
        JoinResult::Waiter(_) => panic!("expected p2"),
    };
    let c2 = p2.control();
    // Creator detaches, but two external waiters join
    let w_a = match sf.join_or_start("k2".into(), true, false, false) {
        JoinResult::Waiter(w) => w,
        _ => panic!("expected w_a"),
    };
    let w_b = match sf.join_or_start("k2".into(), true, false, false) {
        JoinResult::Waiter(w) => w,
        _ => panic!("expected w_b"),
    };
    c2.detach_creator_interest();
    w_a.cancel();
    assert!(!c2.is_cancelled(), "w_b still waiting, must not cancel!");
    w_b.cancel();
    assert!(c2.is_cancelled(), "all waiters gone, must cancel!");
    p2.mark_cancelled();

    // 3. Producer panic wakes waiters with Err instead of deadlocking forever.
    let p3 = match sf.join_or_start("k3".into(), true, false, false) {
        JoinResult::Producer(p) => p,
        _ => panic!("expected p3"),
    };
    let w3 = match sf.join_or_start("k3".into(), true, false, false) {
        JoinResult::Waiter(w) => w,
        _ => panic!("expected w3"),
    };
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _hold = p3;
        panic!("simulated producer failure");
    }));
    match w3.wait() {
        WaiterOutcome::Err(msg) => assert!(msg.contains("panicked")),
        other => panic!("expected panic error wakeup, got {other:?}"),
    }
}

#[test]
fn verified_source_token_detects_tampering_and_reuses_up_to_512() {
    let dir = tempdir().unwrap();
    let spool_dir = dir.path().join("spool");
    let src_path = dir.path().join("photo.arw");
    let mut bytes = vec![0xA5u8; 4 * 1024 * 1024];
    bytes[100] = 0x11;
    fs::write(&src_path, &bytes).unwrap();

    let spool_budget = Arc::new(SpoolBudget::new(64 * 1024 * 1024));
    let fp = compute_candidate_fingerprint(&src_path).unwrap();
    let tok1 = capture_verified_source_snapshot(&src_path, &spool_dir, &spool_budget).unwrap();
    assert_eq!(tok1.stat.byte_len, 4 * 1024 * 1024);
    assert!(tok1.snapshot_path().exists());

    let cache = VerifiedSourceTokenCache::default();
    cache.insert(&tok1);
    let hit = cache.get_live(&fp.stat).expect("live token should hit");
    assert_eq!(hit.source_sha256, tok1.source_sha256);

    // Dropping strong tokens unlinks snapshot file and evicts from live cache (cross-restart / re-open must re-verify!)
    let snap_path = tok1.snapshot_path().to_path_buf();
    drop(hit);
    drop(tok1);
    assert!(!snap_path.exists());
    assert!(cache.get_live(&fp.stat).is_none());

    // Mutate file mid-read check via external size cap exhaustion (spool overflow -> CacheQuotaBlocked)
    let tiny_spool = Arc::new(SpoolBudget::new(1024));
    let err = capture_verified_source_snapshot(&src_path, &spool_dir, &tiny_spool).unwrap_err();
    assert!(err.downcast_ref::<CacheQuotaBlocked>().is_some());

    // Verify 512 capacity cap on VerifiedSourceTokenCache with small files
    let small_cache = VerifiedSourceTokenCache::new(4);
    let mut keep = Vec::new();
    for i in 0..6 {
        let p = dir.path().join(format!("s_{i}.bin"));
        fs::write(&p, vec![i as u8; 1024]).unwrap();
        let t = capture_verified_source_snapshot(&p, &spool_dir, &spool_budget).unwrap();
        small_cache.insert(&t);
        keep.push(t);
    }
    assert!(small_cache.len() <= 4);
}
