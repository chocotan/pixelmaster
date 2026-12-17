use super::*;
use pm_cache::{PinLevel, PutBlobRequest, VolumeSpace, VolumeSpaceProbe};
use std::path::{Path, PathBuf};

struct Space(AtomicU64);
impl VolumeSpaceProbe for Space {
    fn probe(&self, _: &Path) -> anyhow::Result<VolumeSpace> {
        Ok(VolumeSpace {
            total_bytes: 500 << 30,
            available_bytes: self.0.load(Ordering::Acquire),
        })
    }
}
fn directory() -> tempfile::TempDir {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/cache_media/tests");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}
fn request() -> DiskArtifactRequest<'static> {
    DiskArtifactRequest {
        blob_key: "real-owner",
        manifest: b"exact-f32-contract",
        epoch: 3,
        max_logical_bytes: 4096,
        quality: MaterialQuality::Exact,
    }
}
fn put(store: &CacheStore, payload: &[u8]) {
    store
        .put_blob(PutBlobRequest {
            blob_key: request().blob_key,
            partition: CachePartition::RequestCache,
            manifest_bytes: request().manifest,
            payload,
            pin_level: PinLevel::Normal,
            epoch: 3,
        })
        .unwrap();
}

#[test]
fn disk_restore_pins_actual_reader_checks_integrity_epoch_and_never_hits_on_failure() {
    let dir = directory();
    let store = Arc::new(
        CacheStore::open_with_probe(dir.path(), Arc::new(Space(AtomicU64::new(200 << 30))))
            .unwrap(),
    );
    let cache = CacheManager::new(0, 1);
    cache.register_disk_owner(&store);
    assert!(cache
        .acquire_disk(&store, request(), &|| Ok(()), |_| -> anyhow::Result<()> {
            panic!("miss must not restore")
        })
        .unwrap()
        .is_none());
    put(&store, &[0x00, 0x00, 0x80, 0x3f]);
    let restore = |payload: &[u8]| -> anyhow::Result<f32> {
        anyhow::ensure!(payload.len() == 4, "invalid f32 payload");
        Ok(f32::from_le_bytes(payload.try_into().unwrap()))
    };
    let lease = cache
        .acquire_disk(&store, request(), &|| Ok(()), restore)
        .unwrap()
        .unwrap();
    assert_eq!(lease.value.to_bits(), 1.0f32.to_bits());
    assert_eq!(lease.reader.epoch(), 3);
    assert_eq!(lease.reader.blob_key(), request().blob_key);
    let bytes = store
        .partition_stats(CachePartition::RequestCache)
        .unwrap()
        .active_bytes;
    store.set_partition_cap_for_test(CachePartition::RequestCache, bytes);
    assert!(store
        .ensure_partition_headroom(CachePartition::RequestCache, bytes, None)
        .unwrap_err()
        .is::<pm_cache::CacheQuotaBlocked>());
    assert_eq!(
        cache.media_snapshot().unwrap().disk_owner_active_bytes,
        bytes
    );
    assert_eq!(
        cache.resident_bytes(),
        0,
        "disk owner must not be charged as Host RAM"
    );
    drop(lease);
    let mut wrong_epoch = request();
    wrong_epoch.epoch += 1;
    assert!(cache
        .acquire_disk(&store, wrong_epoch, &|| Ok(()), restore)
        .is_err());
    let mut wrong_manifest = request();
    wrong_manifest.manifest = b"different-contract";
    assert!(cache
        .acquire_disk(&store, wrong_manifest, &|| Ok(()), restore)
        .is_err());
    assert!(cache
        .acquire_disk(&store, request(), &|| Ok(()), |_| -> anyhow::Result<()> {
            anyhow::bail!("restore validation failed")
        })
        .is_err());
    let path = dir.path().join(CacheStore::rel_path_for(
        CachePartition::RequestCache,
        request().blob_key,
    ));
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(path, bytes).unwrap();
    assert!(cache
        .acquire_disk(&store, request(), &|| Ok(()), restore)
        .is_err());
    let stats = cache.media_snapshot().unwrap();
    assert_eq!(
        (stats.disk_hits, stats.disk_misses, stats.disk_failures),
        (1, 1, 4)
    );
    store
        .ensure_partition_headroom(
            CachePartition::RequestCache,
            store
                .partition_stats(CachePartition::RequestCache)
                .unwrap()
                .active_bytes,
            None,
        )
        .unwrap();
    assert!(
        store.get_blob(request().blob_key, 4096).unwrap().is_none(),
        "all failed restores release reader leases"
    );
}

#[test]
fn disk_cancel_reset_close_and_feedback_are_not_successful_restores() {
    let dir = directory();
    let store = CacheStore::open_with_probe(dir.path(), Arc::new(Space(AtomicU64::new(200 << 30))))
        .unwrap();
    put(&store, b"complete");
    let cache = CacheManager::new(0, 1);
    let cancel = CancellationToken::default();
    let stamp = cancel.capture();
    let result = cache.acquire_disk(&store, request(), &|| cancel.check_stamp(&stamp), |_| {
        cancel.cancel();
        cancel.reset();
        Ok(())
    });
    assert!(result.err().unwrap().is::<crate::SdkCancellation>());
    let mut feedback = request();
    feedback.quality = MaterialQuality::Feedback;
    assert!(cache
        .acquire_disk(&store, feedback, &|| Ok(()), |_| Ok(()))
        .err()
        .unwrap()
        .is::<MaterialError>());
    cache.close();
    assert!(cache
        .acquire_disk(&store, request(), &|| Ok(()), |_| Ok(()))
        .is_err());
    assert_eq!(cache.media_snapshot().unwrap().disk_hits, 0);
}

#[test]
fn disk_owner_reopen_restores_real_bits_and_preserves_five_percent_floor() {
    let dir = directory();
    let space = Arc::new(Space(AtomicU64::new(200 << 30)));
    let payload = [0x8000_0000u32, 0x7fc0_1234, 1, 0xff80_0000]
        .map(u32::to_le_bytes)
        .concat();
    {
        let store = CacheStore::open_with_probe(dir.path(), space.clone()).unwrap();
        put(&store, &payload);
    }
    let store = CacheStore::open_with_probe(dir.path(), space.clone()).unwrap();
    let cache = CacheManager::new(0, 1);
    let lease = cache
        .acquire_disk(&store, request(), &|| Ok(()), |bytes| Ok(bytes.to_vec()))
        .unwrap()
        .unwrap();
    assert_eq!(lease.value, payload);
    space.0.store((500u64 << 30) / 20, Ordering::Release);
    let error = store
        .put_blob(PutBlobRequest {
            blob_key: "must-not-publish",
            partition: CachePartition::RequestCache,
            manifest_bytes: b"identity",
            payload: b"full",
            pin_level: PinLevel::Normal,
            epoch: 1,
        })
        .unwrap_err();
    assert!(error.is::<pm_cache::CacheQuotaBlocked>());
    assert!(store.get_blob("must-not-publish", 4096).unwrap().is_none());
}

#[test]
fn host_owner_close_keeps_existing_lease_charged_and_rejects_new_production() {
    let cache = CacheManager::new(4096, 1);
    let request = ArtifactRequest {
        key: ArtifactKey::new("close-test", 1, &[]),
        location: RequiredLocation::Host,
        contract: MaterialContract {
            kind: MaterialKind::Mask,
            version: 1,
            source_id: [1; 32],
            coordinates: CoordinateSpace::Geometry([2; 32]),
            canvas: [2, 2],
            origin: [0, 0],
            extent: [2, 2],
            format: MaterialFormat::MaskU8,
            quality: MaterialQuality::Exact,
            complete: true,
        },
    };
    let cancel = RequestCancellation::capture(&CancellationToken::default());
    let preceding_retouch_id = crate::retouch::next_gpu_tag();
    let acquired = cache
        .acquire(&request, &cancel, |_| {
            Ok(ProducedMaterial {
                value: MaskMaterial {
                    pixels: Arc::new(vec![7; 4]),
                },
                contract: request.contract.clone(),
                producer: "test-mask",
            })
        })
        .unwrap();
    let following_retouch_id = crate::retouch::next_gpu_tag();
    let material_id = acquired.lease.descriptor().id.0;
    assert!(
        preceding_retouch_id < material_id && material_id < following_retouch_id,
        "retouch and CacheManager must allocate from one artifact identity namespace"
    );
    let charged = cache.resident_bytes();
    cache.close();
    assert_eq!(cache.resident_bytes(), charged);
    assert_eq!(&*acquired.lease.material().pixels, &[7; 4]);
    assert!(cache
        .acquire::<MaskMaterial>(&request, &cancel, |_| panic!(
            "closed owner must not produce"
        ))
        .is_err());
    drop(acquired);
    assert_eq!(cache.resident_bytes(), 0);
}

#[test]
fn valid_blob_from_another_publication_cannot_pass_the_index_digest_check() {
    let dir = directory();
    let store = CacheStore::open_with_probe(dir.path(), Arc::new(Space(AtomicU64::new(200 << 30))))
        .unwrap();
    put(&store, b"original");
    store
        .put_blob(PutBlobRequest {
            blob_key: "other-publication",
            partition: CachePartition::RequestCache,
            manifest_bytes: request().manifest,
            payload: b"different",
            pin_level: PinLevel::Normal,
            epoch: 3,
        })
        .unwrap();
    std::fs::copy(
        dir.path().join(CacheStore::rel_path_for(
            CachePartition::RequestCache,
            "other-publication",
        )),
        dir.path().join(CacheStore::rel_path_for(
            CachePartition::RequestCache,
            request().blob_key,
        )),
    )
    .unwrap();
    let cache = CacheManager::new(0, 1);
    let error = cache
        .acquire_disk(&store, request(), &|| Ok(()), |_| Ok(()))
        .err()
        .unwrap();
    assert!(error
        .to_string()
        .contains("blob/index content digest mismatch"));
    assert_eq!(cache.media_snapshot().unwrap().disk_hits, 0);
}

#[cfg(feature = "wgpu-backend")]
mod gpu {
    use super::*;
    use pm_engine::backend::{
        gpu_cache::{NodeArtifactOwner, NodeFidelity, NodeRepresentation, NodeTextureFormat},
        gpu_node::{NodeId, NodeKey, NodeRoi},
    };

    struct Allocation(Arc<AtomicU64>);
    impl Drop for Allocation {
        fn drop(&mut self) {
            self.0.fetch_sub(64, Ordering::AcqRel);
        }
    }
    struct Owner {
        representation: Option<NodeRepresentation>,
        allocation: Option<Arc<Allocation>>,
        resident: Arc<AtomicU64>,
        submitted: Vec<Arc<Allocation>>,
        cancel_during_acquire: Option<CancellationToken>,
    }
    impl Owner {
        fn new() -> Self {
            let resident = Arc::new(AtomicU64::new(64));
            Self {
                representation: Some(NodeRepresentation {
                    device_id: 17,
                    device_generation: 1,
                    format: NodeTextureFormat::Rgba16Float,
                    fidelity: NodeFidelity::GraphNative,
                }),
                allocation: Some(Arc::new(Allocation(resident.clone()))),
                resident,
                submitted: Vec::new(),
                cancel_during_acquire: None,
            }
        }
        fn close(&mut self) {
            self.representation = None;
            self.allocation = None;
        }
        fn reset(&mut self) {
            let generation = self.representation.unwrap().device_generation + 1;
            self.allocation = None;
            self.resident.fetch_add(64, Ordering::AcqRel);
            self.allocation = Some(Arc::new(Allocation(self.resident.clone())));
            self.representation.as_mut().unwrap().device_generation = generation;
        }
    }
    impl NodeArtifactOwner for Owner {
        type Lease = Arc<Allocation>;
        fn representation(&self, _: NodeKey) -> Option<NodeRepresentation> {
            self.representation
        }
        fn acquire_lease(
            &mut self,
            _: NodeKey,
            required: NodeRepresentation,
        ) -> Option<Self::Lease> {
            if self.representation != Some(required) {
                return None;
            }
            if let Some(cancel) = &self.cancel_during_acquire {
                cancel.cancel();
                cancel.reset();
            }
            self.allocation.clone()
        }
    }
    fn key() -> NodeKey {
        NodeKey {
            node: NodeId::SourcePyramid,
            upstream: 17,
            parameters: 1,
            sidecars: 0,
            roi: NodeRoi {
                width: 2,
                height: 4,
                canvas_width: 2,
                canvas_height: 4,
                ..Default::default()
            },
        }
    }
    #[test]
    fn cpu_owner_reset_stale_format_fidelity_and_device_requests_are_real_misses() {
        let cache = CacheManager::new(1, 1);
        let cancel = RequestCancellation::capture(&CancellationToken::default());
        let mut owner = Owner::new();
        let original = owner.representation.unwrap();
        let lease = cache
            .acquire_gpu(&mut owner, key(), original, &cancel)
            .unwrap()
            .unwrap();
        assert!(
            Arc::ptr_eq(&lease, owner.allocation.as_ref().unwrap()),
            "the owner's actual allocation is returned"
        );
        owner.reset();
        assert_eq!(
            owner.resident.load(Ordering::Acquire),
            128,
            "old lease remains charged after reset"
        );
        for required in [
            original,
            NodeRepresentation {
                device_id: 18,
                ..owner.representation.unwrap()
            },
            NodeRepresentation {
                format: NodeTextureFormat::Rgba8Unorm,
                ..owner.representation.unwrap()
            },
            NodeRepresentation {
                fidelity: NodeFidelity::Feedback,
                ..owner.representation.unwrap()
            },
        ] {
            assert!(cache
                .acquire_gpu(&mut owner, key(), required, &cancel)
                .unwrap()
                .is_none());
        }
        let required = owner.representation.unwrap();
        let current = cache
            .acquire_gpu(&mut owner, key(), required, &cancel)
            .unwrap()
            .unwrap();
        assert!(!Arc::ptr_eq(&lease, &current));
        drop(lease);
        assert_eq!(owner.resident.load(Ordering::Acquire), 64);
        assert_eq!(
            cache.resident_bytes(),
            0,
            "never a duplicate Host allocation"
        );
        let stats = cache.media_snapshot().unwrap();
        assert_eq!((stats.gpu_hits, stats.gpu_misses), (2, 4));
    }
    #[test]
    fn cpu_owner_close_cancel_and_fence_keep_live_allocation_until_completion() {
        let cache = CacheManager::new(0, 1);
        let token = CancellationToken::default();
        let cancel = RequestCancellation::capture(&token);
        let mut owner = Owner::new();
        let required = owner.representation.unwrap();
        let lease = cache
            .acquire_gpu(&mut owner, key(), required, &cancel)
            .unwrap()
            .unwrap();
        owner.submitted.push(lease.clone());
        owner.close();
        cache.close();
        token.cancel();
        token.reset();
        drop(lease);
        assert_eq!(
            owner.resident.load(Ordering::Acquire),
            64,
            "submitted work keeps its own pin and charge"
        );
        assert!(cache
            .acquire_gpu(&mut owner, key(), required, &cancel)
            .is_err());
        owner.submitted.clear();
        assert_eq!(owner.resident.load(Ordering::Acquire), 0);
        let cache = CacheManager::new(0, 1);
        let mut owner = Owner::new();
        owner.cancel_during_acquire = Some(token.clone());
        let cancel = RequestCancellation::capture(&token);
        assert!(matches!(
            cache.acquire_gpu(&mut owner, key(), required, &cancel),
            Err(MaterialError::Cancelled)
        ));
        assert_eq!(
            cache.media_snapshot().unwrap().gpu_hits,
            0,
            "a denied lease is not a hit"
        );
        assert_eq!(Arc::strong_count(owner.allocation.as_ref().unwrap()), 1);
    }
}
