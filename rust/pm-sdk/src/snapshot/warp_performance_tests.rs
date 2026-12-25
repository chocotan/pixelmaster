//! CPU checks for the shared dense dependency key; no device or model creation.
use super::*;
use std::sync::{Mutex, MutexGuard};

static PAYLOAD_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_payload_cache() -> MutexGuard<'static, ()> {
    PAYLOAD_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn owned_analysis() -> Arc<PhotoAnalysis> {
    let mut analysis = super::tests::analysis();
    analysis.body_shaping_materials.clear();
    analysis.source_width = 96;
    analysis.source_height = 200;
    let mut landmarks = vec![[48.0, 52.0]; 106];
    for point in &mut landmarks[33..=42] { *point = [38.0, 42.0]; }
    for point in &mut landmarks[43..=51] { *point = [38.0, 36.0]; }
    for point in &mut landmarks[52..=71] { *point = [48.0, 62.0]; }
    for point in &mut landmarks[72..=86] { *point = [48.0, 52.0]; }
    for point in &mut landmarks[87..=96] { *point = [58.0, 42.0]; }
    for point in &mut landmarks[97..=105] { *point = [58.0, 36.0]; }
    for (i, point) in [(0,[48.0,77.0]), (1,[28.0,42.0]), (17,[68.0,42.0]),
        (35,[34.0,42.0]), (39,[42.0,42.0]), (89,[54.0,42.0]), (93,[62.0,42.0]),
        (72,[48.0,42.0]), (77,[43.0,56.0]), (83,[53.0,56.0]),
        (52,[40.0,62.0]), (61,[56.0,62.0])] { landmarks[i] = point; }
    analysis.context.faces.push(pm_ai::Face {
        bbox: [28.0, 20.0, 68.0, 78.0], score: 0.99,
        kps: [[38.0, 42.0], [58.0, 42.0], [48.0, 52.0], [40.0, 62.0], [56.0, 62.0]],
        landmarks, landmarks_194: None, visibility_142: None, pose_euler: None, skin_tone: [0.5; 3],
        regions: None, person_id: None, instance_id: None,
    });
    let mut keypoints = [[0.0; 3]; 17];
    for (i, x, y) in [(5,35.0,63.0),(6,61.0,63.0),(11,38.0,88.0),(12,58.0,88.0),
        (13,39.0,111.0),(14,57.0,111.0),(15,40.0,136.0),(16,56.0,136.0)] {
        keypoints[i] = [x,y,0.95];
    }
    analysis.context.poses.push(pm_ai::pose::PoseInstance {
        bbox: [25.0,20.0,71.0,140.0], keypoints, score: 0.98, reliability: 0.95,
        person_id: 0, face_index: Some(0), instance_id: None,
    });
    analysis.proxy_width = 0;
    analysis.proxy_height = 0;
    Arc::new(analysis)
}

#[test]
fn immutable_payload_key_reuses_complete_walk_and_cow_invalidates() {
    let _guard = lock_payload_cache();
    let mut analysis = Arc::new(super::tests::analysis());
    let before = analysis_payload_walks();
    let expected = compute_analysis_payload_key(&analysis);
    assert_eq!(analysis_payload_key_for_handle(&analysis), expected);
    assert_eq!(analysis_payload_walks(), before + 2);
    for _ in 0..8 {
        assert_eq!(analysis_payload_key(&analysis), expected);
        assert_eq!(analysis_payload_key_for_handle(&analysis), expected);
    }
    assert_eq!(analysis_payload_walks(), before + 2);
    // Weak identity prevents Arc::get_mut and is dissociated by make_mut, even with one owner.
    assert!(Arc::get_mut(&mut analysis).is_none());
    Arc::make_mut(&mut analysis).body_shaping_materials[0].base_fields.as_mut().unwrap()[2]
        .interleaved_xy[12345] += 0.00001;
    let changed = analysis_payload_key_for_handle(&analysis);
    assert_ne!(changed, expected);
    assert_eq!(changed, compute_analysis_payload_key(&analysis));
    let mut replacement = (*analysis).clone();
    replacement.source_width += 1;
    let replacement = Arc::new(replacement);
    assert_ne!(analysis_payload_key_for_handle(&replacement), changed);
}

#[test]
fn immutable_payload_cache_does_not_retain_analysis_or_trust_mutable_borrows() {
    let _guard = lock_payload_cache();
    let analysis = owned_analysis();
    let weak = Arc::downgrade(&analysis);
    let original = analysis_payload_key_for_handle(&analysis);
    let mut mutable = (*analysis).clone();
    assert_eq!(analysis_payload_key(&mutable), original);
    mutable.context.faces[0].landmarks[1][0] += 0.125;
    assert_ne!(analysis_payload_key(&mutable), original);
    drop(analysis);
    assert!(weak.upgrade().is_none());
    mutable.context.faces[0].landmarks[1][0] -= 0.125;
    let replacement = Arc::new(mutable);
    assert_eq!(analysis_payload_key_for_handle(&replacement), original);
}

#[test]
fn immutable_payload_dense_face_and_body_are_bitexact_to_uncached_builder() -> Result<()> {
    let _guard = lock_payload_cache();
    let analysis = owned_analysis();
    analysis_payload_key_for_handle(&analysis);
    let before = analysis_payload_walks();
    for body in [false, true] {
        let mut outputs = Vec::new();
        for strength in [-100.0, -50.0, 0.0, 50.0, 100.0, 0.0] {
            let params = if body {
                AdjustParams { long_legs: strength, ..Default::default() }
            } else {
                AdjustParams { eye_size: strength, ..Default::default() }
            };
            let direct = pm_ai::warp::build_dense_warp_with_report(&analysis,
                &masks::liquify_params_from_adjust(&params), None, 768)?;
            let cached = masks::build_dense_warp_for_params(&analysis, &params)?;
            assert_eq!((cached.width, cached.height, cached.source_width, cached.source_height),
                (direct.field.width, direct.field.height, direct.field.source_width, direct.field.source_height));
            assert_eq!(cached.xy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                direct.field.xy.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(masks::body_support_for_params(&analysis, &params)?, direct.body_support);
            if strength != 0.0 { assert!(!cached.is_identity(), "body={body}, strength={strength}, support={:?}", direct.body_support); }
            outputs.push(cached.xy);
        }
        assert_ne!(outputs[3], outputs[4], "50 and 100 must be evaluated independently");
        assert_eq!(outputs[2], outputs[5], "reset must preserve exact neutral dense bytes");
    }
    assert_eq!(analysis_payload_walks(), before, "dense and support consumers must share the immutable key");
    Ok(())
}

#[test]
fn immutable_payload_concurrent_registration_preserves_exact_key() {
    let _guard = lock_payload_cache();
    let analysis = owned_analysis();
    let expected = compute_analysis_payload_key(&analysis);
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let workers: Vec<_> = (0..8).map(|_| {
        let analysis = Arc::clone(&analysis);
        let expected = expected.clone();
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            barrier.wait();
            for _ in 0..16 {
                assert_eq!(analysis_payload_key_for_handle(&analysis), expected);
                assert_eq!(analysis_payload_key(&analysis), expected);
            }
        })
    }).collect();
    for worker in workers { worker.join().unwrap(); }
    assert_eq!(Arc::strong_count(&analysis), 1);
    assert_eq!(analysis_payload_key(&analysis), expected);
}

#[test]
fn immutable_payload_eviction_recomputes_without_stale_pointer_hits() {
    let _guard = lock_payload_cache();
    let owners: Vec<_> = (0..20).map(|index| {
        let mut analysis = owned_analysis();
        Arc::get_mut(&mut analysis).unwrap().source_width += index;
        analysis
    }).collect();
    let expected: Vec<_> = owners.iter().map(analysis_payload_key_for_handle).collect();
    let before = analysis_payload_walks();
    assert_eq!(analysis_payload_key(&owners[0]), expected[0]);
    assert_eq!(analysis_payload_walks(), before + 1, "oldest entry was evicted, so borrow must be rehashed");
    for (analysis, expected) in owners.iter().zip(expected) {
        assert_eq!(analysis_payload_key_for_handle(analysis), expected);
        assert_eq!(analysis_payload_key(analysis), expected);
    }
}

#[test]
fn immutable_payload_key_cpu_diagnostic() {
    let _guard = lock_payload_cache();
    let mut analysis = owned_analysis();
    let value = Arc::get_mut(&mut analysis).unwrap();
    value.proxy_width = 1024;
    value.proxy_height = 1024;
    value.local_tone_bank = Some(vec![0; 1024 * 1024 * 68]);
    let started = Instant::now();
    let expected = compute_analysis_payload_key(&analysis);
    let uncached_ms = started.elapsed().as_secs_f64() * 1000.0;
    analysis_payload_key_for_handle(&analysis);
    let before = analysis_payload_walks();
    let started = Instant::now();
    for _ in 0..32 { assert_eq!(analysis_payload_key(&analysis), expected); }
    let warm_ms = started.elapsed().as_secs_f64() * 1000.0 / 32.0;
    assert_eq!(analysis_payload_walks(), before);
    eprintln!("warp_dependency_key bytes={} uncached_ms={uncached_ms:.6} warm_mean_ms={warm_ms:.6} samples=32 complete_walks=0",
        analysis.local_tone_bank.as_ref().unwrap().len());
}
