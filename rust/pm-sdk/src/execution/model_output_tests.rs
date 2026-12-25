use super::*;
use crate::{runtime::model_manager::ModelKey, CancellationToken};
use pm_ai::retouch_endpoint::{SourceMask, SourceRgb};
use std::sync::{atomic::{AtomicUsize, Ordering}, mpsc, Arc};
use std::time::{Duration, Instant};

fn model() -> ModelKey {
    ModelKey::build_with_contract("hair_flyaway", [7; 32], Some([8; 32]), "cpu", "cpu-device", "single_pass", true)
}
fn inputs(value: f32) -> (SourceRgb, SourceMask, SourceMask) {
    (SourceRgb::new(2, 2, vec![value; 12]).unwrap(),
     SourceMask::new(2, 2, vec![0.75; 4]).unwrap(),
     SourceMask::new(2, 2, vec![0.125; 4]).unwrap())
}
fn request(model: &ModelKey, source: &(SourceRgb, SourceMask, SourceMask)) -> ModelOutputRequest {
    ModelOutputRequest::new(model, [3; 32], &[ModelRgbInput {
        rgb: &source.0, mask: &source.1, preserved: Some(&source.2), rect: [10, 20, 30, 40],
    }]).unwrap()
}
fn cancellation() -> RequestCancellation { RequestCancellation::capture(&CancellationToken::default()) }
fn fake(counter: &AtomicUsize) -> (Vec<Arc<[f32]>>, bool) {
    counter.fetch_add(1, Ordering::SeqCst);
    (vec![Arc::from(vec![-0.0, 0.125, -0.125, 0.3, -0.3, 0.0, 0.2, -0.2, 0.4, 0.1, -0.1, 0.5])], true)
}
fn bits(material: &ModelRgbBatchMaterial) -> Vec<Vec<u32>> {
    material.deltas.iter().map(|v| v.iter().map(|v| v.to_bits()).collect()).collect()
}

#[test]
fn cold_draft_exact_and_own_strength_share_only_raw_values_and_pin_one_allocation() {
    let cache = Arc::new(CacheManager::new(200, 4));
    let mut service = ModelOutputServices::new(cache.clone(), model());
    let observation = Arc::new(CacheObservation::default());
    service.observation = Some(observation.clone());
    let calls = AtomicUsize::new(0);
    let source = inputs(0.3);
    let req = request(&service.model, &source);
    let draft = service.acquire(&req, &cancellation(), |_| Ok(fake(&calls))).unwrap();
    let bytes = draft.material.resident_bytes();
    assert_eq!(draft.access, Some(CacheAccess::Produced));
    assert_eq!(cache.resident_bytes(), bytes);
    let cold_trace = observation.take_materials();
    assert_eq!(cold_trace.lookups[0].request, LookupRequest::Artifact(req.0.clone()));
    assert_eq!(cold_trace.lookups[0].output, cold_trace.outputs.first().cloned());
    let expected = bits(&draft.material);
    for own_strength in [0.25, 0.75, 1.0] {
        // Each phase still owns its post/compose buffers; no stage quality is part of this API.
        let exact = service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |_| Ok(fake(&calls))).unwrap();
        assert_eq!(exact.access, Some(CacheAccess::Hit));
        let hit_trace = observation.take_materials();
        assert_eq!(hit_trace.lookups[0].request, cold_trace.lookups[0].request);
        assert_eq!(hit_trace.outputs, cold_trace.outputs);
        assert_eq!(bits(&exact.material), expected);
        let mut post = exact.material.deltas[0].to_vec();
        for value in &mut post { *value *= own_strength; }
        assert_eq!(bits(&exact.material), expected);
        assert_eq!(cache.resident_bytes(), bytes);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(req.0.contract.quality, MaterialQuality::RawModelValues);
    drop(service);
    // Another allocation cannot enter while the first material's lease remains live.
    let limited = ModelOutputServices::new(cache.clone(), model());
    let other = request(&limited.model, &inputs(0.4));
    let working = limited.acquire(&other, &cancellation(), |_| Ok(fake(&calls))).unwrap();
    assert!(working.material.resident_bytes() > 0);
    assert_eq!(working.access, None);
    assert_eq!(cache.resident_bytes(), bytes);
    drop(working);
    drop(draft);
    let admitted = limited.acquire(&other, &cancellation(), |_| Ok(fake(&calls))).unwrap();
    assert_eq!(admitted.access, Some(CacheAccess::Produced));
    assert_eq!(cache.resident_bytes(), bytes);
}

#[test]
fn every_actual_input_geometry_and_full_model_contract_field_invalidates() {
    let base = model();
    let original = inputs(0.3);
    let req = request(&base, &original);
    let cache = Arc::new(CacheManager::new(1024 * 1024, 4));
    let calls = AtomicUsize::new(0);
    let mut requests = vec![req];
    requests.push(request(&base, &inputs(f32::from_bits(0.3f32.to_bits() + 1))));
    let mut mask = inputs(0.3);
    mask.1 = SourceMask::new(2, 2, vec![0.5; 4]).unwrap();
    requests.push(request(&base, &mask));
    let mut preserved = inputs(0.3);
    preserved.2 = SourceMask::new(2, 2, vec![0.25; 4]).unwrap();
    requests.push(request(&base, &preserved));
    for (geometry, rect, pres) in [([4; 32], [10, 20, 30, 40], Some(&original.2)),
                                  ([3; 32], [11, 20, 30, 40], Some(&original.2)),
                                  ([3; 32], [10, 20, 30, 40], None)] {
        requests.push(ModelOutputRequest::new(&base, geometry, &[ModelRgbInput {
            rgb: &original.0, mask: &original.1, preserved: pres, rect,
        }]).unwrap());
    }
    let rgb = SourceRgb::new(1, 4, vec![0.3; 12]).unwrap();
    let mask = SourceMask::new(1, 4, vec![0.75; 4]).unwrap();
    let preserved = SourceMask::new(1, 4, vec![0.125; 4]).unwrap();
    requests.push(ModelOutputRequest::new(&base, [3; 32], &[ModelRgbInput {
        rgb: &rgb, mask: &mask, preserved: Some(&preserved), rect: [10, 20, 30, 40],
    }]).unwrap());
    let mut models = Vec::new();
    let mut changed = base.clone(); changed.preset_key = "hair_strand"; models.push(changed);
    let mut changed = base.clone(); changed.actual_model_sha256[0] ^= 1; models.push(changed);
    let mut changed = base.clone(); changed.external_weights_sha256 = Some([9; 32]); models.push(changed);
    let mut changed = base.clone(); changed.external_weights_sha256 = None; models.push(changed);
    let mut changed = base.clone(); changed.runtime_digest = "runtime-other"; models.push(changed);
    let mut changed = base.clone(); changed.ep = "cuda"; models.push(changed);
    let mut changed = base.clone(); changed.device_uuid = "other-device".into(); models.push(changed);
    let mut changed = base.clone(); changed.tiling_mode = "tiled"; models.push(changed);
    let mut changed = base.clone(); changed.precision = "fp16"; models.push(changed);
    let mut changed = base.clone(); changed.session_options_hash[31] ^= 1; models.push(changed);
    requests.extend(models.iter().map(|m| request(m, &original)));
    let count = requests.len();
    for (index, request) in requests.iter().enumerate() {
        assert!(requests[..index].iter().all(|other| other.key() != request.key()));
        let service = ModelOutputServices::new(cache.clone(), base.clone());
        let output = service.acquire(request, &cancellation(), |_| Ok(fake(&calls))).unwrap();
        assert_eq!(output.access, Some(CacheAccess::Produced));
    }
    assert_eq!(calls.load(Ordering::SeqCst), count);
    // Upstream strength matters through actual cascaded pixels, independently of source Arc identity.
    let same = request(&base, &inputs(0.3));
    let output = ModelOutputServices::new(cache, base).acquire(&same, &cancellation(), |_| Ok(fake(&calls))).unwrap();
    assert_eq!(output.access, Some(CacheAccess::Hit));
    assert_eq!(calls.load(Ordering::SeqCst), count);
}

#[test]
fn batch_order_and_partial_shape_are_never_reused() {
    let (a, b) = (inputs(0.3), inputs(0.4));
    fn item(s: &(SourceRgb, SourceMask, SourceMask)) -> ModelRgbInput<'_> {
        ModelRgbInput { rgb: &s.0, mask: &s.1, preserved: Some(&s.2), rect: [0, 0, 2, 2] }
    }
    let first = ModelOutputRequest::new(&model(), [0; 32], &[item(&a), item(&b)]).unwrap();
    let second = ModelOutputRequest::new(&model(), [0; 32], &[item(&b), item(&a)]).unwrap();
    assert_ne!(first.key(), second.key());
    let service = ModelOutputServices::new(Arc::new(CacheManager::new(1024, 4)), model());
    let counter = AtomicUsize::new(0);
    let error = service.acquire(&first, &cancellation(), |_| Ok(fake(&counter))).err().unwrap();
    assert!(matches!(error, MaterialError::ContractMismatch(_)));
    let output = service.acquire(&first, &cancellation(), |_| {
        let (mut values, matches) = fake(&counter); values.push(values[0].clone()); Ok((values, matches))
    }).unwrap();
    assert_eq!(output.access, Some(CacheAccess::Produced));
    assert_eq!(counter.load(Ordering::SeqCst), 2);
}

#[test]
fn quota_before_production_and_after_admission_never_double_infer() {
    for (budget, pending) in [(0, 4), (1024, 0)] {
        let cache = Arc::new(CacheManager::new(budget, pending));
        let service = ModelOutputServices::new(cache.clone(), model());
        let counter = AtomicUsize::new(0);
        for value in [0.3, 0.4] {
            let output = service.acquire(&request(&service.model, &inputs(value)), &cancellation(), |_| Ok(fake(&counter))).unwrap();
            assert_eq!(output.access, None);
            assert_eq!(bits(&output.material)[0][1], 0.125f32.to_bits());
        }
        assert_eq!(counter.load(Ordering::SeqCst), 2);
        assert_eq!(cache.resident_bytes(), 0);
    }
}

#[test]
fn fallback_provider_outputs_render_but_are_never_retained_under_requested_provider() {
    let cache = Arc::new(CacheManager::new(1024, 4));
    let service = ModelOutputServices::new(cache.clone(), model());
    let counter = AtomicUsize::new(0);
    for _ in 0..2 {
        let output = service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |_| {
            let (values, _) = fake(&counter); Ok((values, false))
        }).unwrap();
        assert_eq!(output.access, None);
        assert_eq!(cache.resident_bytes(), 0);
    }
    assert_eq!(counter.load(Ordering::SeqCst), 2);
}

#[test]
fn completed_raw_output_survives_ui_cancellation_but_failed_output_never_resides() {
    let cache = Arc::new(CacheManager::new(1024, 4));
    let service = ModelOutputServices::new(cache.clone(), model());
    let req = request(&service.model, &inputs(0.3));
    assert!(service.acquire(&req, &cancellation(), |_| Err(MaterialError::ProducerFailed("fake failure".into()))).is_err());
    assert_eq!(cache.resident_bytes(), 0);
    let token = CancellationToken::default();
    let request_cancel = RequestCancellation::capture(&token);
    let calls = AtomicUsize::new(0);
    assert_eq!(service.acquire(&req, &request_cancel, |check| {
        token.cancel();
        check()?;
        Ok(fake(&calls))
    }).err().unwrap(), MaterialError::Cancelled);
    assert!(cache.resident_bytes() > 0);
    token.reset();
    let output = service.acquire(&req, &RequestCancellation::capture(&token), |_| panic!("completed raw values must serve the later exact request")).unwrap();
    assert_eq!(output.access, Some(CacheAccess::Hit));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let failed = request(&service.model, &inputs(0.4));
    let bytes = cache.resident_bytes();
    assert!(service.acquire(&failed, &cancellation(), |_| {
        Err(MaterialError::ProducerFailed("terminated before a complete model output".into()))
    }).is_err());
    assert_eq!(cache.resident_bytes(), bytes);
    let retried = service.acquire(&failed, &cancellation(), |_| Ok(fake(&calls))).unwrap();
    assert_eq!(retried.access, Some(CacheAccess::Produced));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn cancelling_owned_model_production_prevents_publication_and_allows_a_clean_retry() {
    let cache = Arc::new(CacheManager::new(1024, 4));
    let producer_cache = cache.clone();
    let (started, start_rx) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let producer = std::thread::spawn(move || {
        let service = ModelOutputServices::new(producer_cache, model());
        service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |check| {
            started.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(3)).unwrap();
            check()?;
            Ok(fake(&AtomicUsize::new(0)))
        }).map(|_| ())
    });
    start_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    cache.cancel_model_productions();
    release.send(()).unwrap();
    assert_eq!(producer.join().unwrap().err().unwrap(), MaterialError::Cancelled);
    assert_eq!(cache.resident_bytes(), 0);
    let service = ModelOutputServices::new(cache, model());
    let output = service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |_| Ok(fake(&AtomicUsize::new(0)))).unwrap();
    assert_eq!(output.access, Some(CacheAccess::Produced));
}

#[test]
fn owner_handle_cancels_without_session_lock_and_tracks_close_reopen() {
    let mut session = crate::Session::new(crate::SdkConfig::default()).unwrap();
    let owner = session.model_work_cancellation_handle();
    for _ in 0..2 {
        let cache = session.material_cache();
        let producer_cache = cache.clone();
        let session_lock = Arc::new(std::sync::Mutex::new(()));
        let worker_lock = session_lock.clone();
        let (started, start_rx) = mpsc::channel();
        let (finished, finish_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            let _session = worker_lock.lock().unwrap();
            let service = ModelOutputServices::new(producer_cache, model());
            let result = service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |check| {
                started.send(()).unwrap();
                let deadline = Instant::now() + Duration::from_secs(3);
                loop {
                    check()?;
                    assert!(Instant::now() < deadline, "owner cancellation was not observed");
                    std::thread::yield_now();
                }
            });
            finished.send(result.map(|_| ())).unwrap();
        });
        start_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(session_lock.try_lock().is_err());
        owner.cancel();
        assert_eq!(finish_rx.recv_timeout(Duration::from_secs(3)).unwrap(), Err(MaterialError::Cancelled));
        producer.join().unwrap();
        assert_eq!(cache.resident_bytes(), 0, "cancelled output must not be admitted");
        let service = ModelOutputServices::new(cache.clone(), model());
        let retry = service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |_| Ok(fake(&AtomicUsize::new(0)))).unwrap();
        assert_eq!(retry.access, Some(CacheAccess::Produced));
        session.close();
        assert!(!Arc::ptr_eq(&cache, &session.material_cache()));
    }
}

#[test]
fn owner_handle_does_not_pin_cache_or_invalidate_retained_material_leases() {
    let cache = Arc::new(CacheManager::new(1024, 4));
    let weak = Arc::downgrade(&cache);
    let owner = ModelWorkCancellation::new(&cache);
    let service = ModelOutputServices::new(cache.clone(), model());
    let output = service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |_| Ok(fake(&AtomicUsize::new(0)))).unwrap();
    let expected = bits(&output.material);
    let retained_owner = owner.clone();
    drop(owner);
    drop(service);
    drop(cache);
    assert!(weak.upgrade().is_none());
    retained_owner.cancel();
    assert_eq!(bits(&output.material), expected);
}

#[test]
fn cancelling_one_consumer_does_not_abort_shared_production_or_publish_a_partial() {
    let cache = Arc::new(CacheManager::new(1024, 4));
    let token = CancellationToken::default();
    let producer_cancel = RequestCancellation::capture(&token);
    let (started, start_rx) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    let req_key = request(&model(), &inputs(0.3)).key();
    let first_cache = cache.clone();
    let producer = std::thread::spawn(move || {
        let service = ModelOutputServices::new(first_cache, model());
        service.acquire(&request(&service.model, &inputs(0.3)), &producer_cancel, |check| {
            started.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(3)).unwrap();
            check()?;
            Ok(fake(&AtomicUsize::new(0)))
        }).map(|_| ())
    });
    start_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let waiter_cache = cache.clone();
    let waiter = std::thread::spawn(move || {
        let service = ModelOutputServices::new(waiter_cache, model());
        service.acquire(&request(&service.model, &inputs(0.3)), &cancellation(), |_| panic!("shared provider must not run"))
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    while cache.test_consumer_count(req_key) < 2 {
        assert!(Instant::now() < deadline); std::thread::yield_now();
    }
    token.cancel();
    release.send(()).unwrap();
    assert_eq!(producer.join().unwrap().err().unwrap(), MaterialError::Cancelled);
    let output = waiter.join().unwrap().unwrap();
    assert_eq!(output.access, Some(CacheAccess::Shared));
    assert!(cache.resident_bytes() > 0);
    assert_eq!(bits(&output.material)[0][0], (-0.0f32).to_bits());
}
