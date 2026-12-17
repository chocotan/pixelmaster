use super::*;

struct MockProbe(Mutex<Option<PhysicalVramSample>>);

impl PhysicalVramProbe for MockProbe {
    fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        *self.0.lock().unwrap()
    }
}

#[test]
fn budget_tiers_peak_formula_and_conservative_fallback() {
    const GIB: u64 = 1024 * 1024 * 1024;
    assert_eq!(peak_reservation_bytes(400 * 1024 * 1024), 500 * 1024 * 1024 + 256 * 1024 * 1024);

    let key = PhysicalDeviceKey {
        adapter_name: "Test GPU".into(),
        backend: "vulkan".into(),
        ..Default::default()
    };
    let probe = Arc::new(MockProbe(Mutex::new(None)));
    let coord = Arc::new(GlobalGpuBudgetCoordinator::new(key, probe.clone(), None));

    // Unknown VRAM -> ConservativeUnknown (max 4 sessions, blocks speculative GPU)
    let snap0 = coord.snapshot();
    assert!(snap0.conservative_mode);
    assert_eq!(snap0.global_session_cap, 4);
    let spec_res = coord.try_acquire(&GpuReservationRequest {
        consumer: GpuConsumerKind::Warmup,
        priority: GpuPriority::Speculative,
        resident_bytes: 128 * 1024 * 1024,
        verified_peak_workspace_bytes: Some(128 * 1024 * 1024),
        fallback_workspace_bytes: 0,
        adds_model_session: true,
        allow_cpu_fallback: false,
        label: "warmup".into(),
    });
    assert!(matches!(spec_res, GpuAdmissionDecision::Rejected { .. }));

    // Verify 12GB / 16GB / 24GB presets
    *probe.0.lock().unwrap() = Some(PhysicalVramSample {
        total_bytes: 12 * GIB,
        free_bytes: 10 * GIB,
        used_bytes: 2 * GIB,
    });
    assert_eq!(coord.snapshot().tier_name, "12gb");
    assert_eq!(coord.snapshot().global_session_cap, 10);
    assert_eq!(coord.snapshot().app_cap_bytes, 8 * GIB);

    *probe.0.lock().unwrap() = Some(PhysicalVramSample {
        total_bytes: 16 * GIB,
        free_bytes: 14 * GIB,
        used_bytes: 2 * GIB,
    });
    assert_eq!(coord.snapshot().tier_name, "16gb");
    assert_eq!(coord.snapshot().global_session_cap, 12);
    assert_eq!(coord.snapshot().app_cap_bytes, 11 * GIB);

    *probe.0.lock().unwrap() = Some(PhysicalVramSample {
        total_bytes: 24 * GIB,
        free_bytes: 20 * GIB,
        used_bytes: 4 * GIB,
    });
    assert_eq!(coord.snapshot().tier_name, "24gb");
    assert_eq!(coord.snapshot().global_session_cap, 16);
    assert_eq!(coord.snapshot().app_cap_bytes, 16 * GIB);
}

#[test]
fn loading_and_running_slots_count_and_reclaim_degrades_to_cpu() {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    let key = PhysicalDeviceKey::default();
    let probe = Arc::new(MockProbe(Mutex::new(Some(PhysicalVramSample {
        total_bytes: 12 * GIB,
        free_bytes: 3 * GIB,
        used_bytes: 9 * GIB,
    }))));
    let coord = Arc::new(GlobalGpuBudgetCoordinator::new(key, probe, None));
    let reclaimed = Arc::new(AtomicBool::new(false));
    let reclaimed_flag = Arc::clone(&reclaimed);
    coord.register_reclaim_hook(Arc::new(move || {
        reclaimed_flag.store(true, Ordering::SeqCst);
    }));

    // Loading slot immediately counts against session cap and resident cap!
    coord.set_model_slot_state("slot-a", GpuModelSlotState::Loading, 512 * MIB);
    assert_eq!(coord.snapshot().reserved_sessions, 1);
    assert_eq!(coord.snapshot().ort_session_bytes, 512 * MIB);

    // Transition Loading -> Running must NOT double count or lose count
    coord.set_model_slot_state("slot-a", GpuModelSlotState::Running, 512 * MIB);
    assert_eq!(coord.snapshot().reserved_sessions, 1);
    assert_eq!(coord.snapshot().ort_session_bytes, 512 * MIB);

    // Large foreground request that breaches 2 GiB physical free floor invokes reclaim hook then degrades cleanly to CPU
    let dec = coord.try_acquire(&GpuReservationRequest {
        consumer: GpuConsumerKind::Analysis,
        priority: GpuPriority::Foreground,
        resident_bytes: 2 * GIB,
        verified_peak_workspace_bytes: Some(512 * MIB),
        fallback_workspace_bytes: 0,
        adds_model_session: false,
        allow_cpu_fallback: true,
        label: "big-fg-analysis".into(),
    });
    assert!(reclaimed.load(Ordering::SeqCst));
    assert!(matches!(dec, GpuAdmissionDecision::DegradeToCpu { .. }));
    assert!(coord.pressure_trim_requested());

    // Unload cleanly zeroes slot accounting
    coord.set_model_slot_state("slot-a", GpuModelSlotState::Unloaded, 512 * MIB);
    assert_eq!(coord.snapshot().reserved_sessions, 0);
    assert_eq!(coord.snapshot().ort_session_bytes, 0);
}

#[test]
fn canonical_uuid_merges_coordinators_and_owners_accumulate_without_overwrite() {
    const MIB: u64 = 1024 * 1024;
    let k_vulkan = PhysicalDeviceKey {
        adapter_name: "NVIDIA RTX 4090".into(),
        backend: "vulkan".into(),
        uuid: Some("GPU-11223344-5566-7788-99aa-bbccddeeff00".into()),
        device_index: Some(1),
        ..Default::default()
    };
    let k_cuda = PhysicalDeviceKey {
        adapter_name: "CUDA Device 1".into(),
        backend: "cuda".into(),
        uuid: Some("112233445566778899AABBCCDDEEFF00".into()),
        device_index: Some(1),
        ..Default::default()
    };
    let c1 = global_gpu_coordinator(k_vulkan.clone(), None);
    let c2 = global_gpu_coordinator(k_cuda.clone(), None);
    assert!(Arc::ptr_eq(&c1, &c2));

    c1.update_wgpu_footprint_for_owner("session:ui", 300 * MIB, 100 * MIB, 40 * MIB);
    c2.update_wgpu_footprint_for_owner("session:export", 200 * MIB, 50 * MIB, 10 * MIB);
    c2.update_owner_component_bytes("pm-ai:warp", GpuComponentKind::PmAi, 128 * MIB);
    c2.update_owner_component_bytes("staging:pyramid", GpuComponentKind::StagingBuffer, 64 * MIB);
    c2.update_owner_component_bytes("cuda:ctx", GpuComponentKind::CudaContext, 450 * MIB);

    let snap = c1.snapshot();
    assert_eq!(snap.wgpu_working_set_bytes, 500 * MIB);
    assert_eq!(snap.wgpu_idle_pool_bytes, 150 * MIB);
    assert_eq!(snap.pipeline_build_bytes, 50 * MIB);
    assert_eq!(snap.cuda_context_bytes, 450 * MIB);
    assert_eq!(snap.active_workspace_bytes, 192 * MIB);

    let rep = c1.report();
    assert_eq!(rep.pm_ai_bytes, 128 * MIB);
    assert_eq!(rep.staging_bytes, 64 * MIB);
    assert_eq!(rep.owners.len(), 5);

    c2.release_owner("session:export");
    let after = c1.snapshot();
    assert_eq!(after.wgpu_working_set_bytes, 300 * MIB);
    assert_eq!(after.wgpu_idle_pool_bytes, 100 * MIB);
    assert_eq!(after.pipeline_build_bytes, 40 * MIB);

    // Clean up global shared coordinator state for subsequent tests.
    c1.release_owner("session:ui");
    c1.release_owner("pm-ai:warp");
    c1.release_owner("staging:pyramid");
    c1.release_owner("cuda:ctx");
}

#[test]
fn nvml_probe_never_runs_while_ledger_mutex_is_held() {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    struct MutexCheckingProbe {
        coord_weak: std::sync::RwLock<Option<std::sync::Weak<GlobalGpuBudgetCoordinator>>>,
    }
    impl PhysicalVramProbe for MutexCheckingProbe {
        fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
            if let Some(weak) = self.coord_weak.read().unwrap().as_ref() {
                if let Some(coord) = weak.upgrade() {
                    assert!(
                        coord.state.try_lock().is_ok(),
                        "PhysicalVramProbe invoked while GlobalGpuBudgetCoordinator::state lock was held!"
                    );
                }
            }
            Some(PhysicalVramSample {
                total_bytes: 16 * GIB,
                free_bytes: 12 * GIB,
                used_bytes: 4 * GIB,
            })
        }
    }

    let probe = Arc::new(MutexCheckingProbe {
        coord_weak: std::sync::RwLock::new(None),
    });
    let coord = Arc::new(GlobalGpuBudgetCoordinator::new(
        PhysicalDeviceKey::default(),
        probe.clone(),
        None,
    ));
    *probe.coord_weak.write().unwrap() = Some(Arc::downgrade(&coord));

    coord.update_wgpu_footprint(100 * MIB, 20 * MIB, 10 * MIB);
    coord.update_wgpu_footprint_for_owner("ui", 200 * MIB, 30 * MIB, 5 * MIB);
    coord.update_cuda_context_bytes(300 * MIB);
    coord.set_model_slot_state("s1", GpuModelSlotState::Ready, 128 * MIB);
    let _ = coord.snapshot();
    let _ = coord.report();
}
