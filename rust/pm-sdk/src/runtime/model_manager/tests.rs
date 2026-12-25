use super::*;
use std::sync::Weak;
use pm_render_contract::gpu_budget::{GpuAdmissionDecision, GpuBudgetCoordinator, GpuReservationRequest};
use crate::runtime::{PhysicalVramProbe, PhysicalVramSample};
use pm_render_contract::gpu_budget::{
    GpuBudgetTierConfig, GpuConsumerKind, GpuPriority, PhysicalDeviceKey,
};

#[test]
fn cancelled_waiter_does_not_cancel_single_flight_owner_or_other_photos() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    use std::time::Duration;
    let gpu = test_gpu();
    let manager = Arc::new(ModelManager::<MockModel>::default());
    let key = test_key(&gpu, true);
    let AcquireSlotOutcome::LoadOwner(ticket) =
        manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
    else {
        panic!("load owner");
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (waiting, started) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    let waiter = {
        let manager = manager.clone();
        let gpu = gpu.clone();
        let key = key.clone();
        let cancel = cancel.clone();
        std::thread::spawn(move || {
            let checks = std::cell::Cell::new(0);
            let result = manager.acquire_or_begin_load_checked(
                &key,
                Arc::new(Mutex::new(None)),
                &gpu,
                &|| {
                    checks.set(checks.get() + 1);
                    if checks.get() == 2 {
                        waiting.send(()).unwrap();
                    }
                    anyhow::ensure!(!cancel.load(Ordering::Acquire), "cancelled waiter");
                    Ok(())
                },
            );
            done.send(result.is_err()).unwrap();
        })
    };
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    cancel.store(true, Ordering::Release);
    assert!(finished.recv_timeout(Duration::from_secs(2)).unwrap());
    waiter.join().unwrap();
    assert_eq!(manager.inner.lock().unwrap().entries[&key].leases, 1);
    *ticket.slot().lock().unwrap() = Some(MockModel {
        cpu: true,
        ..MockModel::gpu()
    });
    ticket.finish_ready(100, true);
    let AcquireSlotOutcome::Hit { lease, .. } =
        manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
    else {
        panic!("later photo reuses owner result");
    };
    drop(lease);
    assert_eq!(manager.resident_count(), 1);
    assert_eq!(gpu.snapshot().ort_session_bytes, 0);
}

#[test]
fn cancelled_busy_wait_releases_only_its_lease() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    };
    use std::time::Duration;
    let gpu = test_gpu();
    let manager = Arc::new(ModelManager::<MockModel>::default());
    let key = test_key(&gpu, true);
    let slot = Arc::new(Mutex::new(Some(MockModel {
        cpu: true,
        ..MockModel::gpu()
    })));
    let AcquireSlotOutcome::LoadOwner(ticket) =
        manager.acquire_or_begin_load(&key, slot.clone(), &gpu)
    else {
        panic!("owner");
    };
    let active = ticket.finish_running(100, true);
    let busy = slot.lock().unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let (waiting, started) = mpsc::channel();
    let (done, finished) = mpsc::channel();
    let waiter = {
        let manager = manager.clone();
        let gpu = gpu.clone();
        let key = key.clone();
        let cancel = cancel.clone();
        std::thread::spawn(move || {
            let checks = std::cell::Cell::new(0);
            let result = manager.acquire_or_begin_load_checked(
                &key,
                Arc::new(Mutex::new(None)),
                &gpu,
                &|| {
                    checks.set(checks.get() + 1);
                    if checks.get() == 2 {
                        waiting.send(()).unwrap();
                    }
                    anyhow::ensure!(!cancel.load(Ordering::Acquire), "cancelled busy wait");
                    Ok(())
                },
            );
            done.send(result.is_err()).unwrap();
        })
    };
    // Cancellation completes even while the other photo still holds the model mutex.
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(manager.inner.lock().unwrap().entries[&key].leases, 2);
    cancel.store(true, Ordering::Release);
    assert!(finished.recv_timeout(Duration::from_secs(2)).unwrap());
    waiter.join().unwrap();
    assert_eq!(manager.inner.lock().unwrap().entries[&key].leases, 1);
    assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 0);
    drop(busy);
    drop(active);
    assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 1);
    assert_eq!(manager.resident_count(), 0);
}

#[test]
fn host_budget_evicts_coldest_idle_models_and_preserves_busy_models() {
    let gpu = test_gpu();
    let manager = Arc::new(ModelManager::<MockModel>::default());
    let mut keys = Vec::new();
    for id in 0..3 {
        let mut key = test_key(&gpu, true);
        key.actual_model_sha256 = [id; 32];
        let slot = Arc::new(Mutex::new(Some(MockModel {
            cpu: true,
            ..MockModel::gpu()
        })));
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, slot, &gpu)
        else {
            panic!("owner");
        };
        ticket.finish_ready(100, true);
        keys.push(key);
    }
    let AcquireSlotOutcome::Hit { lease: active, .. } =
        manager.acquire_or_begin_load(&keys[0], Arc::new(Mutex::new(None)), &gpu)
    else {
        panic!("hit");
    };
    assert_eq!(manager.trim_idle_cpu_to_budget(200, &gpu), 1);
    assert!(manager.acquire_slot(&keys[1]).is_none());
    assert!(manager.acquire_slot(&keys[2]).is_some());
    assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 1);
    assert_eq!(manager.resident_count(), 1);
    drop(active);
    assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 1);
    assert_eq!(manager.resident_count(), 0);
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
}

struct MockModel {
    loaded: bool,
    cpu: bool,
    on_access: Option<Box<dyn Fn() + Send>>,
}

impl MockModel {
    fn gpu() -> Self {
        Self {
            loaded: true,
            cpu: false,
            on_access: None,
        }
    }

    fn check_lock_order(&self) {
        if let Some(check) = &self.on_access {
            check();
        }
    }
}

impl ManagedModel for MockModel {
    const RECLAIM_HOOK_ID: &'static str = "mock_model_pool";

    fn is_loaded(&self) -> bool {
        self.check_lock_order();
        self.loaded
    }
    fn is_cpu(&self) -> bool {
        self.check_lock_order();
        self.cpu
    }
    fn unload(&mut self) {
        self.check_lock_order();
        self.loaded = false;
    }
}

struct FixedProbe(Mutex<PhysicalVramSample>);
impl PhysicalVramProbe for FixedProbe {
    fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        Some(*self.0.lock().unwrap())
    }
}

impl ModelManager<MockModel> {
    fn insert_ready_slot_for_test(
        self: &Arc<Self>,
        key: ModelKey,
        resident_bytes: u64,
        gpu: &Arc<GlobalGpuBudgetCoordinator>,
    ) -> u64 {
        self.ensure_reclaim_hook(gpu);
        let ticket = match self.acquire_or_begin_load(
            &key,
            Arc::new(Mutex::new(Some(MockModel::gpu()))),
            gpu,
        ) {
            AcquireSlotOutcome::LoadOwner(t) => t,
            AcquireSlotOutcome::Hit { lease, .. } => {
                let g = lease.generation();
                return g;
            }
        };
        let gen = ticket.generation();
        let dec = ticket.reserve_gpu_slot(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes,
            verified_peak_workspace_bytes: Some(64 * 1024 * 1024),
            fallback_workspace_bytes: 64 * 1024 * 1024,
            adds_model_session: true,
            allow_cpu_fallback: true,
            label: key.slot_label(),
        });
        assert!(matches!(dec, GpuAdmissionDecision::Granted { .. }));
        if let GpuAdmissionDecision::Granted { reservation_id } = dec {
            gpu.release(reservation_id, None);
        }
        ticket.finish_ready(resident_bytes, false);
        gen
    }
}

#[test]
fn model_pool_key_distinguishes_weights_provider_and_options() {
    let k1 = ModelKey::build("neutral_gray", [1; 32], None, false, "RTX 4090", true);
    let k2 = ModelKey::build("neutral_gray", [2; 32], None, false, "RTX 4090", true);
    let k3 = ModelKey::build(
        "neutral_gray",
        [1; 32],
        Some([9; 32]),
        false,
        "RTX 4090",
        true,
    );
    let k4 = ModelKey::build("neutral_gray", [1; 32], None, true, "RTX 4090", true);
    let k5 = ModelKey::build_with_contract(
        "neutral_gray",
        [1; 32],
        None,
        "cuda",
        "RTX 4090",
        "tiled",
        true,
    );
    assert_ne!(k1, k2);
    assert_ne!(k1, k3);
    assert_ne!(k1, k4);
    assert_ne!(k1, k5);
    assert_ne!(
        k1,
        ModelKey::build("neutral_gray", [1; 32], None, false, "GPU-other", true)
    );
    assert_ne!(
        k1,
        ModelKey::build("neutral_gray", [1; 32], None, false, "RTX 4090", false)
    );
    assert_eq!(k1.runtime_digest, "pm-ort-runtime-v2");
    assert_eq!(k1.precision, "fp32");
    assert!(k1
        .slot_label()
        .starts_with("neutral_gray:cuda:RTX 4090:default:0101010101010101:"));
    for other in [&k2, &k3, &k4, &k5] {
        assert_ne!(k1.slot_label(), other.slot_label());
    }
    assert_eq!(
        k1.session_options_hash,
        [
            219, 204, 151, 194, 103, 210, 48, 83, 75, 127, 14, 24, 27, 0, 191, 142, 172, 158,
            87, 70, 252, 226, 45, 8, 173, 128, 251, 205, 58, 19, 255, 48,
        ]
    );
}

fn test_gpu() -> Arc<GlobalGpuBudgetCoordinator> {
    const GIB: u64 = 1024 * 1024 * 1024;
    Arc::new(GlobalGpuBudgetCoordinator::new(
        PhysicalDeviceKey {
            adapter_name: "Mock GPU".into(),
            backend: "cuda".into(),
            uuid: Some("GPU-mock-residency".into()),
            ..Default::default()
        },
        Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
            total_bytes: 12 * GIB,
            free_bytes: 10 * GIB,
            used_bytes: 2 * GIB,
        }))),
        None,
    ))
}

fn test_key(gpu: &GlobalGpuBudgetCoordinator, cpu: bool) -> ModelKey {
    ModelKey::build(
        "mock",
        [37; 32],
        None,
        cpu,
        &gpu.device_key().canonical_uuid_or_key(),
        true,
    )
}

fn reserve(ticket: &LoadingTicket<MockModel>, gpu: &GlobalGpuBudgetCoordinator) {
    let decision = ticket.reserve_gpu_slot(&GpuReservationRequest {
        consumer: GpuConsumerKind::ModelLoad,
        priority: GpuPriority::Foreground,
        resident_bytes: 128 * 1024 * 1024,
        verified_peak_workspace_bytes: Some(64 * 1024 * 1024),
        fallback_workspace_bytes: 64 * 1024 * 1024,
        adds_model_session: true,
        allow_cpu_fallback: true,
        label: "mock-load".into(),
    });
    let GpuAdmissionDecision::Granted { reservation_id } = decision else {
        panic!("expected mock budget admission");
    };
    gpu.release(reservation_id, None);
}

#[test]
fn clients_share_cpu_residency_across_photos_and_active_leases_prevent_idle_trim() {
    let gpu = test_gpu();
    let manager = Arc::new(ModelManager::<MockModel>::default());
    let key = test_key(&gpu, true);
    let slot = Arc::new(Mutex::new(Some(MockModel {
        cpu: true,
        ..MockModel::gpu()
    })));
    let AcquireSlotOutcome::LoadOwner(ticket) =
        manager.acquire_or_begin_load(&key, Arc::clone(&slot), &gpu)
    else {
        panic!("first photo must own loading");
    };
    let first_photo = ticket.finish_running(128 * 1024 * 1024, true);
    let second_client = Arc::clone(&manager);
    let unused_slot = Arc::new(Mutex::new(None));
    let AcquireSlotOutcome::Hit {
        slot: second_slot,
        lease: second_photo,
        ..
    } = second_client.acquire_or_begin_load(&key, Arc::clone(&unused_slot), &gpu)
    else {
        panic!("second photo must reuse the resident model");
    };
    assert!(Arc::ptr_eq(&slot, &second_slot));
    assert!(unused_slot.lock().unwrap().is_none());
    assert_eq!(gpu.reclaim_hook_count(), 1);
    assert_eq!(manager.resident_count(), 1);
    assert_eq!(manager.unload_idle_models(&gpu), 0);
    assert!(!manager.mark_unloaded(&key, &gpu));
    drop(first_photo);
    assert_eq!(second_client.unload_idle_models(&gpu), 0);
    drop(second_photo);
    drop(second_client);

    let third_client = Arc::clone(&manager);
    let AcquireSlotOutcome::Hit {
        slot: third_slot,
        lease,
        ..
    } = third_client.acquire_or_begin_load(&key, unused_slot, &gpu)
    else {
        panic!("later photo must retain the same cross-photo residency");
    };
    assert!(Arc::ptr_eq(&slot, &third_slot));
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
    assert_eq!(gpu.snapshot().ort_session_bytes, 0);
    assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 0);
    drop(lease);
    assert_eq!(third_client.unload_idle_models(&gpu), 1);
    assert!(!slot.lock().unwrap().as_ref().unwrap().loaded);
}

#[test]
fn reclaim_never_blocks_on_model_lock_and_model_calls_run_outside_metadata_and_budget_locks() {
    let manager = Arc::new(ModelManager::<MockModel>::default());
    struct LockOrderProbe(Weak<ModelManager<MockModel>>);
    impl PhysicalVramProbe for LockOrderProbe {
        fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
            let manager = self.0.upgrade().unwrap();
            assert!(
                manager.inner.try_lock().is_ok(),
                "budget operation under metadata lock"
            );
            const GIB: u64 = 1024 * 1024 * 1024;
            Some(PhysicalVramSample {
                total_bytes: 12 * GIB,
                free_bytes: 10 * GIB,
                used_bytes: 2 * GIB,
            })
        }
    }
    let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
        PhysicalDeviceKey {
            uuid: Some("GPU-lock-order".into()),
            ..Default::default()
        },
        Arc::new(LockOrderProbe(Arc::downgrade(&manager))),
        None,
    ));
    let weak = Arc::downgrade(&manager);
    let gpu_for_check = Arc::clone(&gpu);
    let slot = Arc::new(Mutex::new(Some(MockModel {
        on_access: Some(Box::new(move || {
            let manager = weak.upgrade().unwrap();
            assert!(
                manager.inner.try_lock().is_ok(),
                "model operation under metadata lock"
            );
            let _ = gpu_for_check.snapshot();
        })),
        ..MockModel::gpu()
    })));
    let key = test_key(&gpu, false);
    let AcquireSlotOutcome::LoadOwner(ticket) =
        manager.acquire_or_begin_load(&key, Arc::clone(&slot), &gpu)
    else {
        panic!("expected loading ticket");
    };
    reserve(&ticket, &gpu);
    ticket.finish_ready(128 * 1024 * 1024, false);
    let AcquireSlotOutcome::Hit { lease, .. } =
        manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
    else {
        panic!("loaded/provider checks should hit");
    };
    drop(lease);
    let held = slot.lock().unwrap();
    assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 0);
    assert!(!manager.mark_unloaded(&key, &gpu));
    assert_eq!(manager.resident_count(), 1);
    assert_eq!(gpu.snapshot().reserved_sessions, 1);
    drop(held);
    assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 1);
    assert!(!slot.lock().unwrap().as_ref().unwrap().loaded);
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
}

#[test]
fn dropped_loading_ticket_releases_budget_and_wakes_waiter_into_new_generation() {
    use std::sync::mpsc;
    use std::time::Duration;

    let gpu = test_gpu();
    let manager = Arc::new(ModelManager::<MockModel>::default());
    let key = test_key(&gpu, false);
    let AcquireSlotOutcome::LoadOwner(ticket) =
        manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
    else {
        panic!("expected loading ticket");
    };
    reserve(&ticket, &gpu);
    let generation = ticket.generation();
    let (started_tx, started_rx) = mpsc::channel();
    let (result_tx, result_rx) = mpsc::channel();
    let waiter = {
        let manager = Arc::clone(&manager);
        let gpu = Arc::clone(&gpu);
        let key = key.clone();
        std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            result_tx
                .send(manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu))
                .unwrap();
        })
    };
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(
        result_rx.recv_timeout(Duration::from_millis(25)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    let held_slot = Arc::clone(ticket.slot());
    let guard = held_slot.lock().unwrap();
    drop(ticket);
    let AcquireSlotOutcome::LoadOwner(retry) =
        result_rx.recv_timeout(Duration::from_secs(2)).unwrap()
    else {
        panic!("canceled owner's waiter must retry loading");
    };
    assert!(retry.generation() > generation);
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
    assert_eq!(gpu.snapshot().ort_session_bytes, 0);
    drop(guard);
    drop(retry);
    waiter.join().unwrap();
    assert!(manager.inner.lock().unwrap().entries.is_empty());
}

#[test]
fn unloaded_or_wrong_provider_session_is_reloaded_instead_of_reused() {
    for loaded in [false, true] {
        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let key = test_key(&gpu, false);
        let old_slot = Arc::new(Mutex::new(Some(MockModel {
            loaded,
            cpu: true,
            ..MockModel::gpu()
        })));
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, old_slot, &gpu)
        else {
            panic!("expected first owner");
        };
        let old_generation = ticket.generation();
        reserve(&ticket, &gpu);
        ticket.finish_ready(128 * 1024 * 1024, false);
        let replacement = Arc::new(Mutex::new(None));
        let AcquireSlotOutcome::LoadOwner(retry) =
            manager.acquire_or_begin_load(&key, Arc::clone(&replacement), &gpu)
        else {
            panic!("stale or mismatched provider must not hit");
        };
        assert!(retry.generation() > old_generation);
        assert!(Arc::ptr_eq(retry.slot(), &replacement));
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
    }
}

#[test]
fn actual_cpu_fallback_clears_reserved_gpu_bytes_for_running_and_prewarmed_models() {
    for prewarmed in [false, true] {
        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let key = test_key(&gpu, false);
        let slot = Arc::new(Mutex::new(Some(MockModel {
            cpu: true,
            ..MockModel::gpu()
        })));
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, Arc::clone(&slot), &gpu)
        else {
            panic!("expected first owner");
        };
        reserve(&ticket, &gpu);
        assert_eq!(gpu.snapshot().reserved_sessions, 1);
        let lease = if prewarmed {
            ticket.finish_ready(128 * 1024 * 1024, true);
            None
        } else {
            Some(ticket.finish_running(128 * 1024 * 1024, true))
        };
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
        let AcquireSlotOutcome::Hit {
            slot: reused,
            lease: reused_lease,
            ..
        } = manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("actual fallback remains a resident session");
        };
        assert!(Arc::ptr_eq(&slot, &reused));
        drop(reused_lease);
        drop(lease);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
        assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 0);
        assert_eq!(manager.unload_idle_models(&gpu), 1);
    }
}

#[test]
fn different_contracts_cannot_alias_a_slot_and_evict_an_active_model() {
    let gpu = test_gpu();
    let manager = Arc::new(ModelManager::<MockModel>::default());
    let prewarm = test_key(&gpu, false);
    let slot = Arc::new(Mutex::new(Some(MockModel::gpu())));
    let AcquireSlotOutcome::LoadOwner(ticket) =
        manager.acquire_or_begin_load(&prewarm, slot.clone(), &gpu)
    else { panic!("prewarm owner"); };
    reserve(&ticket, &gpu);
    ticket.finish_ready(128 * 1024 * 1024, false);
    let mut foreground = prewarm.clone();
    foreground.tiling_mode = "single_pass";
    let AcquireSlotOutcome::LoadOwner(ticket) =
        manager.acquire_or_begin_load(&foreground, slot.clone(), &gpu)
    else { panic!("different contract must load its own session"); };
    let foreground_slot = ticket.slot().clone();
    *foreground_slot.lock().unwrap() = Some(MockModel::gpu());
    reserve(&ticket, &gpu);
    let lease = ticket.finish_running(128 * 1024 * 1024, false);
    assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 1);
    assert!(foreground_slot.lock().unwrap().as_ref().unwrap().loaded, "an idle alias must never unload an active model");
    assert_eq!(gpu.snapshot().reserved_sessions, 1);
    drop(lease);
    assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 1);
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
}

#[test]
fn first_retouch_load_reclaims_analysis_residency_without_evicting_active_leases() {
    struct AnalysisMock(MockModel);
    impl ManagedModel for AnalysisMock {
        const RECLAIM_HOOK_ID: &'static str = "analysis_mock_model_pool";
        fn is_loaded(&self) -> bool { self.0.is_loaded() }
        fn is_cpu(&self) -> bool { self.0.is_cpu() }
        fn unload(&mut self) { self.0.unload(); }
    }
    const MIB: u64 = 1024 * 1024;
    let gpu = test_gpu();
    gpu.set_tier_override_for_test(Some(GpuBudgetTierConfig {
        global_session_cap: 12,
        ..GpuBudgetTierConfig::tier_16gb(16 * 1024 * MIB)
    }));
    let analysis = Arc::new(ModelManager::<AnalysisMock>::default());
    let retouch = Arc::new(ModelManager::<MockModel>::default());
    let mut slots = Vec::new();
    let mut active = None;
    for index in 0..13u8 {
        let mut key = test_key(&gpu, index == 12);
        key.actual_model_sha256 = [index; 32];
        let slot = Arc::new(Mutex::new(Some(AnalysisMock(MockModel {
            cpu: index == 12,
            ..MockModel::gpu()
        }))));
        let AcquireSlotOutcome::LoadOwner(ticket) =
            analysis.acquire_or_begin_load(&key, slot.clone(), &gpu)
        else { panic!("new analysis model must load"); };
        if index < 12 {
            let decision = ticket.reserve_gpu_slot(&GpuReservationRequest {
                consumer: GpuConsumerKind::Analysis,
                priority: GpuPriority::Foreground,
                resident_bytes: 128 * MIB,
                verified_peak_workspace_bytes: None,
                fallback_workspace_bytes: 128 * MIB,
                adds_model_session: true,
                allow_cpu_fallback: false,
                label: key.slot_label(),
            });
            let GpuAdmissionDecision::Granted { reservation_id } = decision
            else { panic!("analysis admission: {decision:?}"); };
            gpu.release(reservation_id, None);
        }
        if index == 0 {
            active = Some(ticket.finish_running(128 * MIB, false));
        } else {
            ticket.finish_ready(128 * MIB, index == 12);
        }
        slots.push(slot);
    }
    assert_eq!(gpu.snapshot().reserved_sessions, 12);
    let mut key = test_key(&gpu, false);
    key.preset_key = "first-retouch";
    let AcquireSlotOutcome::LoadOwner(ticket) = retouch.acquire_or_begin_load(
        &key, Arc::new(Mutex::new(None)), &gpu,
    ) else { panic!("first retouch must load"); };
    reserve(&ticket, &gpu);
    assert_eq!(gpu.reclaim_hook_count(), 2);
    assert_eq!(gpu.snapshot().reserved_sessions, 12);
    assert_eq!(gpu.snapshot().ort_session_bytes, 12 * 128 * MIB);
    assert!(slots[0].lock().unwrap().as_ref().unwrap().is_loaded());
    assert!(!slots[1].lock().unwrap().as_ref().unwrap().is_loaded());
    assert!(slots[12].lock().unwrap().as_ref().unwrap().is_loaded());
    drop(ticket);
    drop(active);
    assert_eq!(analysis.unload_idle_models(&gpu), 12);
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
    assert_eq!(gpu.snapshot().ort_session_bytes, 0);
}

#[test]
fn full_pool_hit_slot9_plus_reuses_without_spurious_eviction_or_cpu_fallback() {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    let gpu_key = PhysicalDeviceKey {
        adapter_name: "Test 12G".into(),
        backend: "cuda".into(),
        uuid: Some("GPU-aaaa-1111".into()),
        ..Default::default()
    };
    let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
        gpu_key.clone(),
        Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
            total_bytes: 12 * GIB,
            free_bytes: 10 * GIB,
            used_bytes: 2 * GIB,
        }))),
        None,
    ));
    gpu.set_tier_override_for_test(Some(GpuBudgetTierConfig {
        global_session_cap: 8,
        ..GpuBudgetTierConfig::tier_12gb(12 * GIB)
    }));
    assert_eq!(gpu.snapshot().global_session_cap, 8);

    let pool = Arc::new(ModelManager::<MockModel>::default());
    let uuid = gpu_key.canonical_uuid_or_key();
    // Fill all 8 session slots.
    let mut keys = Vec::new();
    for i in 0u8..8 {
        let k = ModelKey::build_with_contract(
            "blemish",
            [i + 1; 32],
            None,
            "cuda",
            &uuid,
            "single_pass",
            true,
        );
        pool.insert_ready_slot_for_test(k.clone(), 128 * MIB, &gpu);
        keys.push(k);
    }
    assert_eq!(pool.resident_count(), 8);
    assert_eq!(gpu.snapshot().reserved_sessions, 8);
    assert!(gpu.reclaim_hook_count() >= 1);

    // Slot #9 reuse of an already-resident key MUST hit pool and reserve workspace only (no eviction!)
    let hit_key = &keys[0];
    let outcome = pool.acquire_or_begin_load(hit_key, Arc::new(Mutex::new(None)), &gpu);
    let AcquireSlotOutcome::Hit { lease, .. } = outcome else {
        panic!("expected pool hit at 8/8 full pool");
    };
    let ws_dec = gpu.try_acquire(&GpuReservationRequest {
        consumer: GpuConsumerKind::ModelLoad,
        priority: GpuPriority::Foreground,
        resident_bytes: 0,
        verified_peak_workspace_bytes: Some(128 * MIB),
        fallback_workspace_bytes: 128 * MIB,
        adds_model_session: false,
        allow_cpu_fallback: true,
        label: "slot9-reuse-ws".into(),
    });
    assert!(matches!(ws_dec, GpuAdmissionDecision::Granted { .. }));
    if let GpuAdmissionDecision::Granted { reservation_id } = ws_dec {
        gpu.release(reservation_id, None);
    }
    drop(lease);
    assert_eq!(pool.resident_count(), 8);
    assert_eq!(gpu.snapshot().reserved_sessions, 8);

    // Requesting a 9th genuinely new model MUST trigger reentrant LRU eviction of coldest Ready slot
    // and stay on GPU instead of falling back to CPU!
    let k9 = ModelKey::build_with_contract(
        "face_wrinkles",
        [99; 32],
        None,
        "cuda",
        &uuid,
        "single_pass",
        true,
    );
    pool.insert_ready_slot_for_test(k9.clone(), 128 * MIB, &gpu);
    assert_eq!(pool.resident_count(), 8);
    assert_eq!(gpu.snapshot().reserved_sessions, 8);
    // keys[0] was recently reused, so keys[1] was coldest and must have been evicted
    assert!(pool.acquire_slot(&keys[1]).is_none());
    assert!(pool.acquire_slot(&keys[0]).is_some());
    assert!(pool.acquire_slot(&k9).is_some());
}

#[test]
fn concurrent_same_key_single_flight_and_cancel_leaves_zero_ghost_bytes() {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    let gpu_key = PhysicalDeviceKey {
        adapter_name: "Test GPU".into(),
        backend: "cuda".into(),
        uuid: Some("GPU-bbbb-2222".into()),
        ..Default::default()
    };
    let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
        gpu_key.clone(),
        Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
            total_bytes: 12 * GIB,
            free_bytes: 10 * GIB,
            used_bytes: 2 * GIB,
        }))),
        None,
    ));
    let pool = Arc::new(ModelManager::<MockModel>::default());
    let uuid = gpu_key.canonical_uuid_or_key();
    let key = ModelKey::build_with_contract(
        "face_deoil",
        [42; 32],
        None,
        "cuda",
        &uuid,
        "single_pass",
        true,
    );

    // Winner acquires Loading ticket, reserves GPU slot, then cancels -> 0 ghost bytes!
    {
        let AcquireSlotOutcome::LoadOwner(ticket) =
            pool.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("expected LoadOwner");
        };
        let dec = ticket.reserve_gpu_slot(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes: 256 * MIB,
            verified_peak_workspace_bytes: Some(64 * MIB),
            fallback_workspace_bytes: 64 * MIB,
            adds_model_session: true,
            allow_cpu_fallback: true,
            label: key.slot_label(),
        });
        let GpuAdmissionDecision::Granted { reservation_id } = dec else {
            panic!("expected grant");
        };
        assert_eq!(gpu.snapshot().reserved_sessions, 1);
        assert_eq!(gpu.snapshot().ort_session_bytes, 256 * MIB);
        gpu.release(reservation_id, None);
        ticket.cancel();
    }
    assert_eq!(pool.resident_count(), 0);
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
    assert_eq!(gpu.snapshot().ort_session_bytes, 0);

    // Concurrent threads for same key -> exactly 1 LoadOwner and 1 Condvar waiter turning into Hit
    let AcquireSlotOutcome::LoadOwner(ticket) =
        pool.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
    else {
        panic!("expected first LoadOwner");
    };
    let pool2 = Arc::clone(&pool);
    let gpu2 = Arc::clone(&gpu);
    let key2 = key.clone();
    let handle = std::thread::spawn(move || {
        pool2.acquire_or_begin_load(&key2, Arc::new(Mutex::new(None)), &gpu2)
    });
    std::thread::sleep(std::time::Duration::from_millis(25));
    *ticket.slot().lock().unwrap() = Some(MockModel::gpu());
    let dec = ticket.reserve_gpu_slot(&GpuReservationRequest {
        consumer: GpuConsumerKind::ModelLoad,
        priority: GpuPriority::Foreground,
        resident_bytes: 200 * MIB,
        verified_peak_workspace_bytes: Some(64 * MIB),
        fallback_workspace_bytes: 64 * MIB,
        adds_model_session: true,
        allow_cpu_fallback: true,
        label: key.slot_label(),
    });
    assert!(matches!(dec, GpuAdmissionDecision::Granted { .. }));
    if let GpuAdmissionDecision::Granted { reservation_id } = dec {
        gpu.release(reservation_id, None);
    }
    let lease1 = ticket.finish_running(200 * MIB, false);
    let waiter_outcome = handle.join().unwrap();
    let AcquireSlotOutcome::Hit { lease: lease2, .. } = waiter_outcome else {
        panic!("concurrent waiter must hit single-flight loaded slot");
    };
    assert_eq!(gpu.snapshot().reserved_sessions, 1);
    assert_eq!(gpu.snapshot().ort_session_bytes, 200 * MIB);

    // Active leases block eviction cleanly (`Running`), dropping both marks `Ready` and allows eviction.
    assert_eq!(pool.evict_coldest_ready_for_device(&gpu), 0);
    drop(lease1);
    assert_eq!(pool.evict_coldest_ready_for_device(&gpu), 0);
    drop(lease2);
    assert_eq!(pool.evict_coldest_ready_for_device(&gpu), 1);
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
    assert_eq!(gpu.snapshot().ort_session_bytes, 0);
}

#[test]
fn generation_safety_prevents_resurrection_on_late_drop() {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    let gpu_key = PhysicalDeviceKey {
        adapter_name: "Test GPU".into(),
        backend: "cuda".into(),
        uuid: Some("GPU-cccc-3333".into()),
        ..Default::default()
    };
    let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
        gpu_key.clone(),
        Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
            total_bytes: 12 * GIB,
            free_bytes: 10 * GIB,
            used_bytes: 2 * GIB,
        }))),
        None,
    ));
    let pool = Arc::new(ModelManager::<MockModel>::default());
    let key = ModelKey::build_with_contract(
        "textured",
        [7; 32],
        None,
        "cuda",
        &gpu_key.canonical_uuid_or_key(),
        "single_pass",
        true,
    );
    let old_gen = pool.insert_ready_slot_for_test(key.clone(), 128 * MIB, &gpu);
    // Simulate eviction transitioning slot to Evicting -> Unloaded
    assert!(gpu.transition_slot_if_generation(
        &key.slot_label(),
        old_gen,
        GpuModelSlotState::Evicting,
        128 * MIB
    ));
    // Late `Ready` transition under `Evicting` MUST be rejected
    assert!(!gpu.transition_slot_if_generation(
        &key.slot_label(),
        old_gen,
        GpuModelSlotState::Ready,
        128 * MIB
    ));
    assert!(gpu.transition_slot_if_generation(
        &key.slot_label(),
        old_gen,
        GpuModelSlotState::Unloaded,
        0
    ));
    assert_eq!(gpu.snapshot().reserved_sessions, 0);
    assert_eq!(gpu.snapshot().ort_session_bytes, 0);
}

impl<M: ManagedModel> ModelManager<M> {
    fn acquire_slot(&self, key: &ModelKey) -> Option<Arc<Mutex<Option<M>>>> {
        let slot = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let slot = {
                let entry = inner.entries.get(key)?;
                if !matches!(
                    entry.state,
                    GpuModelSlotState::Ready | GpuModelSlotState::Running
                ) {
                    return None;
                }
                Arc::clone(&entry.slot)
            };
            touch_lru_locked(&mut inner.lru, key);
            slot
        };
        let guard = slot.lock().ok()?;
        let loaded = guard.as_ref().is_some_and(|m| m.is_loaded());
        drop(guard);
        if !loaded {
            return None;
        }
        Some(slot)
    }
    pub(crate) fn resident_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .values()
            .filter(|e| {
                matches!(
                    e.state,
                    GpuModelSlotState::Ready | GpuModelSlotState::Running
                )
            })
            .count()
    }
}
