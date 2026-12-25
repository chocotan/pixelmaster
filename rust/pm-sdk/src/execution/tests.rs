use super::*;
use crate::{
    runtime::{RenderContext, RenderKind},
    CancellationToken, Recipe, SdkConfig, Session,
};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc, Arc,
};
use std::time::{Duration, Instant};

fn fixture() -> (tempfile::TempDir, SourceSnapshot) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|p| p.join("rust/pm-sdk").is_dir())
        .unwrap();
    let qa =
        root.join("ml/qa/ui_preview_performance/20261210_slider_latency_v1/execution_foundation");
    std::fs::create_dir_all(&qa).unwrap();
    let dir = tempfile::tempdir_in(qa).unwrap();
    let path = dir.path().join("source.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([100u8, 120, 140, 255]))
        .save(&path)
        .unwrap();
    let metadata = std::fs::metadata(&path).unwrap();
    let snapshot = SourceSnapshot {
        verified_source_id: pm_cache::sha256_bytes(&std::fs::read(&path).unwrap()),
        path,
        stamp: (metadata.len(), metadata.modified().unwrap()),
        decoder_id: [2; 32],
        extent: [2, 2],
        encoding: pm_render_contract::SourceEncoding::GammaSrgb,
    };
    (dir, snapshot)
}
fn analysis() -> Arc<pm_ai::analyzer::PhotoAnalysis> {
    Arc::new(pm_ai::analyzer::PhotoAnalysis {
        context: Default::default(),
        source_width: 2,
        source_height: 2,
        proxy_width: 2,
        proxy_height: 2,
        person_count: 0,
        face_mask_rgba: Some(vec![3; 16]),
        local_tone_bank: Some(vec![7; 4 * 68]),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: vec![],
        slot_faces: [-1; 4],
        person_previews: std::array::from_fn(|_| None),
        face_flows: vec![],
        face_smooth_flows: vec![],
        body_slim_flows: vec![],
        body_shaping_materials: vec![],
    })
}
fn analysis_request(model: u8) -> AnalysisRequest {
    AnalysisRequest {
        model_id: [model; 32],
        preprocess_id: [5; 32],
        quality: MaterialQuality::Exact,
        required: true,
    }
}
#[test]
fn external_materials_borrow_without_retention_but_new_allocations_still_obey_quota() {
    let (_dir, snapshot) = fixture();
    let (decoded, _) = pm_engine::decode::decode_file_with_meta(&snapshot.path).unwrap();
    let source = SourceMaterial {
        source_id: snapshot.verified_source_id,
        decoder_id: snapshot.decoder_id,
        decoded: Arc::new(decoded),
        raw_metadata: None,
    };
    let manager = CacheManager::new(1, 2);
    let cancel = RequestCancellation::capture(&CancellationToken::default());
    let request = snapshot.request();
    let acquire = || {
        manager
            .acquire(&request, &cancel, |_| {
                Ok(ProducedMaterial {
                    value: source.clone(),
                    contract: request.contract.clone(),
                    producer: "installed-source",
                })
            })
            .unwrap()
    };
    let first = acquire();
    let second = acquire();
    assert_eq!(first.access, CacheAccess::Borrowed);
    assert_eq!(second.access, CacheAccess::Borrowed);
    assert!(Arc::ptr_eq(
        &first.lease.material().decoded,
        &source.decoded
    ));
    assert_ne!(first.lease.descriptor().id, second.lease.descriptor().id);
    let analysis_request = analysis_request(4);
    let first_request = analysis_request.request(&first.lease);
    assert_eq!(
        first_request.key,
        analysis_request.request(&second.lease).key
    );
    let payload = analysis();
    let acquire_analysis = || {
        manager
            .acquire(&first_request, &cancel, |_| {
                Ok(ProducedMaterial {
                    value: AnalysisMaterial {
                        source_id: snapshot.verified_source_id,
                        model_id: analysis_request.model_id,
                        preprocess_id: analysis_request.preprocess_id,
                        quality: MaterialQuality::Exact,
                        content_digest: [6; 32],
                        analysis: payload.clone(),
                        resident_bytes: analysis_resident_bytes(&payload),
                    },
                    contract: first_request.contract.clone(),
                    producer: "installed-analysis",
                })
            })
            .unwrap()
    };
    let first_analysis = acquire_analysis();
    let second_analysis = acquire_analysis();
    assert_eq!(first_analysis.access, CacheAccess::Borrowed);
    assert!(Arc::ptr_eq(
        &first_analysis.lease.material().analysis,
        &payload
    ));
    let mask = MaskRequest {
        geometry_id: [8; 32],
        policy_id: [9; 32],
        canvas: [2, 2],
        origin: [0, 0],
        extent: [2, 2],
        quality: MaterialQuality::Exact,
    };
    assert_eq!(
        mask.request(&first_analysis.lease).key,
        mask.request(&second_analysis.lease).key
    );
    assert_eq!(manager.resident_bytes(), 0);
    let error = manager
        .acquire(&request, &cancel, |_| {
            let (decoded, _) = pm_engine::decode::decode_file_with_meta(&snapshot.path).unwrap();
            Ok(ProducedMaterial {
                value: SourceMaterial {
                    source_id: snapshot.verified_source_id,
                    decoder_id: snapshot.decoder_id,
                    decoded: Arc::new(decoded),
                    raw_metadata: None,
                },
                contract: request.contract.clone(),
                producer: "new-allocation",
            })
        })
        .err()
        .unwrap();
    assert_eq!(error, MaterialError::QuotaBlocked);
    let mut invalid = source.clone();
    invalid.source_id = [99; 32];
    let error = manager
        .acquire(&request, &cancel, |_| {
            Ok(ProducedMaterial {
                value: invalid,
                contract: request.contract.clone(),
                producer: "invalid-external",
            })
        })
        .err()
        .unwrap();
    assert!(matches!(error, MaterialError::ContractMismatch(_)));
    assert_eq!(manager.resident_bytes(), 0);
}

fn cpu_config() -> SdkConfig {
    SdkConfig {
        backend: crate::Backend::Cpu,
        ..SdkConfig::default()
    }
}
fn context() -> RenderContext {
    RenderContext {
        kind: RenderKind::Preview,
        requested_width: 2,
        requested_height: 2,
        interactive: true,
        neutral: false,
        retouch_active: false,
    }
}
fn exchange(
    source: &SourceSnapshot,
    exposure: f32,
    model: Option<u8>,
    revision: u64,
) -> RenderExchange {
    let mut recipe = Recipe::default();
    recipe.params.exposure = exposure;
    RenderExchange::new(
        ImmutableRenderRequest::new(
            Arc::new(recipe),
            context(),
            source.clone(),
            RequestVersion {
                request_id: revision,
                document_epoch: 1,
                revision,
            },
            RequestCancellation::capture(&CancellationToken::default()),
            model.map(analysis_request),
        )
        .unwrap(),
    )
}
#[derive(Default)]
struct CountingSource(Arc<AtomicUsize>);
impl SourceProvider for CountingSource {
    fn load(
        &mut self,
        s: &SourceSnapshot,
        p: &ProductionContext,
    ) -> Result<SourceMaterial, MaterialError> {
        p.check_cancelled()?;
        self.0.fetch_add(1, Ordering::SeqCst);
        let (decoded, raw) = pm_engine::decode::decode_file_with_meta(&s.path)
            .map_err(|e| MaterialError::ProducerFailed(e.to_string()))?;
        Ok(SourceMaterial {
            source_id: s.verified_source_id,
            decoder_id: s.decoder_id,
            decoded: Arc::new(decoded),
            raw_metadata: raw.map(Arc::new),
        })
    }
}
struct CountingAnalysis {
    calls: Arc<AtomicUsize>,
    payload: Arc<pm_ai::analyzer::PhotoAnalysis>,
}
impl AnalysisProvider for CountingAnalysis {
    fn analyze(
        &mut self,
        r: &AnalysisRequest,
        s: &MaterialLease<SourceMaterial>,
        p: &ProductionContext,
    ) -> Result<AnalysisMaterial, MaterialError> {
        p.check_cancelled()?;
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(AnalysisMaterial {
            source_id: s.material().source_id,
            model_id: r.model_id,
            preprocess_id: r.preprocess_id,
            quality: MaterialQuality::Exact,
            content_digest: crate::cache_hub::compute_analysis_component_digest(&self.payload),
            analysis: self.payload.clone(),
            resident_bytes: analysis_resident_bytes(&self.payload),
        })
    }
}
fn run(
    registry: &StageRegistry,
    e: &mut RenderExchange,
    cache: &CacheManager,
    source: &mut dyn SourceProvider,
    analysis: &mut dyn AnalysisProvider,
) {
    registry
        .execute(
            e,
            &mut ExecutionServices {
                cache,
                source,
                analysis,
            },
        )
        .unwrap();
}

#[test]
fn actual_decode_and_analysis_arcs_are_reused_across_exposure_and_versions() {
    let (_dir, snapshot) = fixture();
    let cache = CacheManager::new(1 << 20, 4);
    let registry = StageRegistry::foundation();
    let mut source = CountingSource::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let payload = analysis();
    let mut analyzer = CountingAnalysis {
        calls: calls.clone(),
        payload: payload.clone(),
    };
    let mut a = exchange(&snapshot, 0.0, Some(3), 1);
    run(&registry, &mut a, &cache, &mut source, &mut analyzer);
    let charged = cache.resident_bytes();
    let mut b = exchange(&snapshot, 1.0, Some(3), 500);
    run(&registry, &mut b, &cache, &mut source, &mut analyzer);
    assert_eq!(source.0.load(Ordering::SeqCst), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(a.trace().len(), registry.stages().count());
    assert_eq!(b.trace().len(), a.trace().len());
    assert_eq!(
        cache.resident_bytes(),
        charged,
        "views/cloned leases do not charge the large payload again"
    );
    let sa = a.materials.source.as_ref().unwrap();
    let sb = b.materials.source.as_ref().unwrap();
    assert_eq!(sa.descriptor().id, sb.descriptor().id);
    assert!(Arc::ptr_eq(&sa.material().decoded, &sb.material().decoded));
    assert_eq!(
        a.materials.analysis.as_ref().unwrap().descriptor().id,
        b.materials.analysis.as_ref().unwrap().descriptor().id
    );
    for view in b.materials.analysis_views.iter().flatten() {
        assert!(Arc::ptr_eq(&view.lease.material().analysis, &payload));
        assert_eq!(
            view.local_tone_bank().unwrap().as_ptr(),
            payload.local_tone_bank.as_ref().unwrap().as_ptr()
        );
        assert_eq!(
            view.lease.descriptor().producer,
            "NativePhotoAnalyzer/combined-v1"
        );
    }
    for (index, trace) in b.trace().iter().enumerate().skip(2) {
        let expected = if index == 2 || index == 5 { CacheAccess::Hit } else { CacheAccess::Borrowed };
        assert!(matches!(trace.state, StageState::Ready { access, .. } if access == expected));
    }
    let mut c = exchange(&snapshot, 2.0, Some(9), 501);
    run(&registry, &mut c, &cache, &mut source, &mut analyzer);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "model change invalidates analysis only"
    );
    assert_eq!(source.0.load(Ordering::SeqCst), 1);
    assert_ne!(
        c.materials.analysis.as_ref().unwrap().descriptor().id,
        b.materials.analysis.as_ref().unwrap().descriptor().id
    );
    let diagnostics = serde_json::to_value(b.diagnostics()).unwrap();
    assert_eq!(diagnostics[2]["stageId"], "ReadFile");
    assert_eq!(diagnostics[2]["cacheLookups"], serde_json::json!(["hit"]));
    assert_eq!(
        diagnostics[2]["result"]["details"]["producer"],
        "SourceProvider/combined-read-metadata-decode-v1"
    );
    assert_eq!(a.trace()[2].cache_lookups, vec![CacheAccess::Produced]);
    for index in [2, 5] {
        let cold = &a.trace()[index].materials;
        let hit = &b.trace()[index].materials;
        assert_eq!(cold.lookups.len(), 1);
        assert_eq!(hit.lookups.len(), 1);
        assert_eq!(cold.lookups[0].request, hit.lookups[0].request);
        assert_eq!(cold.outputs, hit.outputs, "same real key must bind the same immutable allocation");
        assert_eq!(hit.lookups[0].output, hit.outputs.first().cloned());
    }
    assert_eq!(b.trace()[2].materials.lookups[0].request, LookupRequest::Artifact(snapshot.request()));
    assert_ne!(b.trace()[5].materials.lookups[0].request, c.trace()[5].materials.lookups[0].request);
    assert_eq!(b.trace()[3].materials.inputs, b.trace()[3].materials.outputs);
    assert_eq!(b.trace()[5].materials.inputs[0].id(), Some(sa.descriptor().id));
    assert_eq!(diagnostics[2]["contract"]["dependencies"], serde_json::json!(["source", "decoder"]));
    assert_eq!(diagnostics[2]["materials"]["lookups"][0]["request"]["request"],
        serde_json::to_value(snapshot.request()).unwrap());
    assert_eq!(diagnostics[2]["materials"]["lookups"][0]["output"],
        diagnostics[2]["materials"]["outputs"][0]);
    assert_eq!(diagnostics[2]["materials"]["outputs"][0]["descriptor"]["id"],
        serde_json::json!(sb.descriptor().id));
    assert_eq!(diagnostics[3]["materials"]["lookups"], serde_json::json!([]));
    assert_eq!(diagnostics[0]["materials"], serde_json::json!({"lookups": [], "inputs": [], "outputs": []}));
    assert_eq!(a.trace()[5].cache_lookups, vec![CacheAccess::Produced]);
    for (index, trace) in b.trace().iter().enumerate().skip(2) {
        if index == 2 || index == 5 { assert_eq!(trace.cache_lookups, vec![CacheAccess::Hit]); }
        else {
            assert!(trace.cache_lookups.is_empty(), "alias must not acquire/cache-hit independently");
            assert!(trace.materials.lookups.is_empty(), "aliases have no lookup request/key");
        }
    }
    assert!(Arc::ptr_eq(
        &b.materials.metadata.as_ref().unwrap().material().decoded,
        &sb.material().decoded
    ));
    std::fs::write(
        snapshot
            .path
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("diagnostics-exposure.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"testOnly": true, "stages": diagnostics}))
            .unwrap(),
    )
    .unwrap();
}

#[test]
fn session_adapters_share_existing_resources_and_delegate_cold_source() {
    let (_dir, snapshot) = fixture();
    let mut source_loader = CountingSource::default();
    let cache = CacheManager::new(1 << 20, 4);
    let acquired = cache
        .acquire(
            &snapshot.request(),
            &RequestCancellation::capture(&CancellationToken::default()),
            |p| {
                Ok(ProducedMaterial {
                    value: source_loader.load(&snapshot, p)?,
                    contract: snapshot.request().contract,
                    producer: "actual-decode",
                })
            },
        )
        .unwrap();
    let decoded = acquired.lease.material().decoded.clone();
    let payload = analysis();
    let mut session = Session::new(cpu_config()).unwrap();
    assert_eq!(session.config.backend, crate::Backend::Cpu);
    assert!(session.engine.is_none());
    session.doc.path = Some(snapshot.path.clone());
    session.doc.source_stamp = Some(snapshot.stamp);
    session.doc.source_sha256 = Some(snapshot.verified_source_id);
    session.doc.decoded = Some(decoded.clone());
    session.doc.analysis = Some(payload.clone());
    session.doc.raw_color_meta = Some(pm_engine::dcp::RawColorMeta {
        make: "fixture-camera".into(),
        model: "fixture-model".into(),
        rgb_cam: [[0.; 3]; 3],
    });
    let digest = session.cache_hub.analysis_component_digest_cached(&payload);
    let installed_contract = InstalledAnalysisContract::new(
        snapshot.verified_source_id,
        analysis_request(3),
        digest,
        analysis_resident_bytes(&payload),
        &payload,
    )
    .unwrap();
    let actual =
        SourceSnapshot::from_session(&session, snapshot.verified_source_id, snapshot.decoder_id)
            .unwrap();
    let fallback = CountingSource::default();
    let fallback_calls = fallback.0.clone();
    let mut source = SessionSourceAdapter::new(&session, &actual, fallback).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut analyzer = SessionAnalysisAdapter::from_installed(
        &session,
        Some(&installed_contract),
        CountingAnalysis {
            calls: calls.clone(),
            payload: payload.clone(),
        },
    )
    .unwrap();
    let manager = CacheManager::new(1 << 20, 4);
    let mut e = exchange(&actual, 0.3, Some(3), 1);
    run(
        &StageRegistry::foundation(),
        &mut e,
        &manager,
        &mut source,
        &mut analyzer,
    );
    assert!(Arc::ptr_eq(
        &e.materials.source.as_ref().unwrap().material().decoded,
        &decoded
    ));
    assert!(Arc::ptr_eq(
        &e.materials.analysis.as_ref().unwrap().material().analysis,
        &payload
    ));
    assert_eq!(fallback_calls.load(Ordering::SeqCst), 0);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    let source_material = e.materials.source.as_ref().unwrap().material().clone();
    let mut reused_source = SessionSourceAdapter::from_installed(
        Some(source_material.clone()),
        CountingSource::default(),
    );
    let mut reused_analyzer = SessionAnalysisAdapter::from_installed(
        &session,
        Some(&installed_contract),
        CountingAnalysis {
            calls: calls.clone(),
            payload: payload.clone(),
        },
    )
    .unwrap();
    let mut second = exchange(&actual, 0.9, Some(3), 2);
    run(
        &StageRegistry::foundation(),
        &mut second,
        &CacheManager::new(1 << 20, 4),
        &mut reused_source,
        &mut reused_analyzer,
    );
    assert!(
        Arc::ptr_eq(
            second
                .materials
                .source
                .as_ref()
                .unwrap()
                .material()
                .raw_metadata
                .as_ref()
                .unwrap(),
            source_material.raw_metadata.as_ref().unwrap()
        ),
        "per-request adapter reuses RAW metadata Arc"
    );
    assert_eq!(
        second
            .materials
            .analysis
            .as_ref()
            .unwrap()
            .material()
            .content_digest,
        digest
    );
    let mut changed_model = exchange(&actual, 0.3, Some(8), 2);
    run(
        &StageRegistry::foundation(),
        &mut changed_model,
        &manager,
        &mut source,
        &mut analyzer,
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "installed analysis must not be relabelled for a new model"
    );
    session.doc.analysis = Some(analysis());
    assert!(
        matches!(
            SessionAnalysisAdapter::from_installed(
                &session,
                Some(&installed_contract),
                CountingAnalysis {
                    calls: calls.clone(),
                    payload: payload.clone()
                }
            ),
            Err(MaterialError::ContractMismatch(_))
        ),
        "old installed summary cannot label a different Arc, even for the same source"
    );
    let cold = Session::new(cpu_config()).unwrap();
    let mut cold_adapter =
        SessionSourceAdapter::new(&cold, &actual, CountingSource(fallback_calls.clone())).unwrap();
    let mut cold_e = exchange(&actual, 0.0, None, 3);
    run(
        &StageRegistry::foundation(),
        &mut cold_e,
        &CacheManager::new(1 << 20, 4),
        &mut cold_adapter,
        &mut analyzer,
    );
    assert_eq!(
        fallback_calls.load(Ordering::SeqCst),
        1,
        "cold source must perform actual decode"
    );
    assert!(session.engine.is_none());
    assert!(cold.engine.is_none());
}

#[test]
fn keys_distinguish_source_decoder_geometry_and_field_boundaries() {
    let (_dir, snapshot) = fixture();
    let original = snapshot.request().key;
    let mut changed = snapshot.clone();
    changed.verified_source_id[0] ^= 1;
    assert_ne!(original, changed.request().key);
    changed = snapshot.clone();
    changed.decoder_id[0] ^= 1;
    assert_ne!(original, changed.request().key);
    assert_ne!(
        ArtifactKey::new("mask", 1, &[b"ab", b"c"]),
        ArtifactKey::new("mask", 1, &[b"a", b"bc"])
    );
    let base = mask_request(0);
    assert_ne!(base.key, mask_request(1).key);
    assert_ne!(
        base.contract.coordinates,
        mask_request(1).contract.coordinates
    );
    let cache = CacheManager::new(1 << 20, 4);
    let mut source = CountingSource::default();
    let mut analyzer = CountingAnalysis {
        calls: Arc::new(AtomicUsize::new(0)),
        payload: analysis(),
    };
    let mut e = exchange(&snapshot, 0.0, Some(3), 1);
    run(
        &StageRegistry::foundation(),
        &mut e,
        &cache,
        &mut source,
        &mut analyzer,
    );
    let analysis = e.materials.analysis.as_ref().unwrap();
    let mut mask = MaskRequest {
        geometry_id: [8; 32],
        policy_id: [9; 32],
        canvas: [2, 2],
        origin: [0, 0],
        extent: [2, 2],
        quality: MaterialQuality::Exact,
    };
    let request = mask.request(analysis);
    mask.geometry_id[0] ^= 1;
    assert_ne!(request.key, mask.request(analysis).key);
    mask.geometry_id = [8; 32];
    mask.policy_id[0] ^= 1;
    assert_ne!(request.key, mask.request(analysis).key);
    mask.policy_id = [9; 32];
    mask.extent = [1, 2];
    assert_ne!(request.key, mask.request(analysis).key);
    assert_ne!(
        analysis_request(3)
            .request(e.materials.source.as_ref().unwrap())
            .key,
        analysis_request(4)
            .request(e.materials.source.as_ref().unwrap())
            .key
    );
    let mut optional = analysis_request(3);
    optional.required = false;
    assert_eq!(
        optional.request(e.materials.source.as_ref().unwrap()).key,
        analysis_request(3)
            .request(e.materials.source.as_ref().unwrap())
            .key,
        "required is execution policy, not material identity"
    );
}
fn mask_request(geometry: u8) -> ArtifactRequest {
    ArtifactRequest {
        key: ArtifactKey::new("mask/projected", 1, &[&[1; 32], &[geometry; 32]]),
        contract: MaterialContract {
            kind: MaterialKind::Mask,
            version: 1,
            source_id: [1; 32],
            coordinates: CoordinateSpace::Geometry([geometry; 32]),
            canvas: [2, 2],
            origin: [0, 0],
            extent: [2, 2],
            format: MaterialFormat::MaskU8,
            quality: MaterialQuality::Exact,
            complete: true,
        },
        location: RequiredLocation::Host,
    }
}
fn mask_output(request: &ArtifactRequest) -> ProducedMaterial<MaskMaterial> {
    ProducedMaterial {
        value: MaskMaterial {
            pixels: Arc::new(vec![7; 4]),
        },
        contract: request.contract.clone(),
        producer: "mask-test",
    }
}
fn mask_acquire(cache: &CacheManager, request: &ArtifactRequest) -> AcquiredMaterial<MaskMaterial> {
    cache
        .acquire(
            request,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| Ok(mask_output(request)),
        )
        .unwrap()
}

#[test]
fn contracts_quality_and_unsupported_representations_are_not_hits() {
    let cache = CacheManager::new(4096, 4);
    let request = mask_request(0);
    let original = mask_acquire(&cache, &request);
    let observation = CacheObservation::default();
    let mut wrong = request.clone();
    wrong.contract.quality = MaterialQuality::Feedback;
    assert!(matches!(
        cache.acquire_observed::<MaskMaterial>(
            &wrong,
            &RequestCancellation::capture(&CancellationToken::default()),
            Some(&observation),
            |_| panic!("incompatible cache entry must be rejected")
        ),
        Err(MaterialError::ContractMismatch(_))
    ));
    let rejected = observation.take_materials();
    assert_eq!(rejected.lookups.len(), 1);
    assert_eq!(rejected.lookups[0].request, LookupRequest::Artifact(wrong.clone()));
    assert_eq!(rejected.lookups[0].access, None);
    assert_eq!(rejected.lookups[0].output, None);
    assert!(observation.take().is_empty());
    for location in [
        RequiredLocation::Disk,
        RequiredLocation::Gpu(GpuRepresentation {
            device_id: 1,
            device_generation: 2,
            format: 3,
            completion_dependency: 4,
        }),
    ] {
        wrong = request.clone();
        wrong.location = location;
        assert!(matches!(
            cache.acquire_observed::<MaskMaterial>(
                &wrong,
                &RequestCancellation::capture(&CancellationToken::default()),
                Some(&observation),
                |_| panic!("no fake GPU/disk provider")
            ),
            Err(MaterialError::UnsupportedRepresentation)
        ));
        assert!(observation.take_materials().lookups.is_empty(), "unsupported representations never look up");
        assert!(observation.take().is_empty());
    }
    let changed = mask_request(1);
    assert!(matches!(
        cache.acquire(
            &changed,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| {
                let mut output = mask_output(&changed);
                output.contract.quality = MaterialQuality::Feedback;
                Ok(output)
            }
        ),
        Err(MaterialError::ContractMismatch(_))
    ));
    assert!(matches!(
        cache.acquire(
            &changed,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| {
                let mut output = mask_output(&changed);
                output.value.pixels = Arc::new(vec![1]);
                Ok(output)
            }
        ),
        Err(MaterialError::ContractMismatch(_))
    ));
    assert_eq!(
        mask_acquire(&cache, &changed).access,
        CacheAccess::Produced,
        "validation failures must release singleflight"
    );
    assert_eq!(original.lease.material().pixels.as_slice(), &[7; 4]);
    let observation = CacheObservation::default();
    assert!(matches!(
        cache.acquire_observed::<SourceMaterial>(
            &request,
            &RequestCancellation::capture(&CancellationToken::default()),
            Some(&observation),
            |_| panic!("wrong type reached provider")
        ),
        Err(MaterialError::ContractMismatch(_))
    ));
    assert!(
        observation.take().is_empty(),
        "type rejection is neither a hit nor a miss"
    );
    let mut invalid = Vec::new();
    for version in [0, 2, u32::MAX] {
        let mut c = request.contract.clone();
        c.version = version;
        invalid.push(c);
    }
    let mut c = request.contract.clone();
    c.kind = MaterialKind::Source;
    invalid.push(c);
    let mut c = request.contract.clone();
    c.format = MaterialFormat::CombinedPhotoAnalysis;
    invalid.push(c);
    let mut c = request.contract.clone();
    c.coordinates = CoordinateSpace::Source;
    invalid.push(c);
    let mut c = request.contract.clone();
    c.complete = false;
    invalid.push(c);
    let mut c = request.contract.clone();
    c.canvas = [0, 2];
    invalid.push(c);
    let mut c = request.contract.clone();
    c.canvas = [u32::MAX, 2];
    c.origin = [u32::MAX, 0];
    invalid.push(c);
    let mut c = request.contract.clone();
    c.canvas = [u32::MAX; 2];
    c.extent = c.canvas;
    invalid.push(c);
    for contract in invalid {
        let malformed = ArtifactRequest {
            contract,
            ..mask_request(7)
        };
        assert!(matches!(
            cache.acquire_observed::<MaskMaterial>(
                &malformed,
                &RequestCancellation::capture(&CancellationToken::default()),
                Some(&observation),
                |_| panic!("invalid contract reached provider")
            ),
            Err(MaterialError::ContractMismatch(_))
        ));
        assert!(observation.take().is_empty());
    }
    let projected = mask_request(9);
    assert!(matches!(
        cache.acquire(
            &projected,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| {
                let mut output = mask_output(&projected);
                output.contract.coordinates = CoordinateSpace::Geometry([10; 32]);
                Ok(output)
            }
        ),
        Err(MaterialError::ContractMismatch(_))
    ));
    let mut payload = (*analysis()).clone();
    payload.retouch_patches.push(pm_ai::retouch::RetouchPatch {
        source_rect: [0, 0, 2, 2],
        rgba: vec![1; 512],
    });
    let payload = Arc::new(payload);
    let material = AnalysisMaterial {
        source_id: [1; 32],
        model_id: [2; 32],
        preprocess_id: [3; 32],
        quality: MaterialQuality::Exact,
        content_digest: [4; 32],
        analysis: payload.clone(),
        resident_bytes: (std::mem::size_of_val(payload.as_ref())
            + payload.face_mask_rgba.as_ref().unwrap().capacity()
            + payload.local_tone_bank.as_ref().unwrap().capacity()) as u64,
    };
    let analysis_contract = MaterialContract {
        kind: MaterialKind::CombinedAnalysis,
        version: 1,
        source_id: [1; 32],
        coordinates: CoordinateSpace::Source,
        canvas: [2, 2],
        origin: [0, 0],
        extent: [2, 2],
        format: MaterialFormat::CombinedPhotoAnalysis,
        quality: MaterialQuality::Exact,
        complete: true,
    };
    assert!(
        matches!(
            material.validate(&analysis_contract),
            Err(MaterialError::ContractMismatch(_))
        ),
        "provider cannot undercharge optional payloads"
    );
    let mut material = material;
    material.resident_bytes = analysis_resident_bytes(&payload);
    material.validate(&analysis_contract).unwrap();
    material.quality = MaterialQuality::Feedback;
    assert!(matches!(
        material.validate(&analysis_contract),
        Err(MaterialError::ContractMismatch(_))
    ));
}

#[test]
fn active_leases_pin_budget_and_unpinned_entries_are_evicted() {
    let bytes = mask_output(&mask_request(0)).value.resident_bytes();
    let cache = CacheManager::new(bytes, 2);
    let first = mask_acquire(&cache, &mask_request(0));
    assert_eq!(cache.resident_bytes(), bytes);
    let clone = first.lease.clone();
    assert_eq!(cache.resident_bytes(), bytes);
    let request = mask_request(1);
    assert!(matches!(
        cache.acquire(
            &request,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| Ok(mask_output(&request))
        ),
        Err(MaterialError::QuotaBlocked)
    ));
    let original_id = clone.descriptor().id;
    drop(first);
    drop(clone);
    let second = mask_acquire(&cache, &request);
    assert_eq!(cache.resident_bytes(), bytes);
    drop(second);
    assert_ne!(
        mask_acquire(&cache, &mask_request(0)).lease.descriptor().id,
        original_id,
        "instance identity changes after reproduction"
    );
    let overflow_cache = CacheManager::new(u64::MAX, 1);
    let huge_contract = MaterialContract {
        kind: MaterialKind::CombinedAnalysis,
        version: 1,
        source_id: [1; 32],
        coordinates: CoordinateSpace::Source,
        canvas: [2, 2],
        origin: [0, 0],
        extent: [2, 2],
        format: MaterialFormat::CombinedPhotoAnalysis,
        quality: MaterialQuality::Exact,
        complete: true,
    };
    let huge_request = ArtifactRequest {
        key: ArtifactKey::new("test/overflow-accounting", 1, &[]),
        contract: huge_contract.clone(),
        location: RequiredLocation::Host,
    };
    let huge = overflow_cache
        .acquire(
            &huge_request,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| {
                Ok(ProducedMaterial {
                    value: AnalysisMaterial {
                        source_id: [1; 32],
                        model_id: [2; 32],
                        preprocess_id: [3; 32],
                        quality: MaterialQuality::Exact,
                        content_digest: [4; 32],
                        analysis: analysis(),
                        resident_bytes: u64::MAX - 1,
                    },
                    contract: huge_contract,
                    producer: "test/conservative-charge",
                })
            },
        )
        .unwrap();
    assert!(
        matches!(
            overflow_cache.acquire(
                &request,
                &RequestCancellation::capture(&CancellationToken::default()),
                |_| Ok(mask_output(&request))
            ),
            Err(MaterialError::QuotaBlocked)
        ),
        "used + incoming must never wrap at u64::MAX"
    );
    assert_eq!(overflow_cache.resident_bytes(), u64::MAX - 1);
    drop(huge);
    assert_eq!(
        mask_acquire(&overflow_cache, &request).access,
        CacheAccess::Produced
    );
    assert_eq!(overflow_cache.resident_bytes(), bytes);
}

#[test]
fn same_key_singleflight_waiter_cancel_and_cancelled_producer_preserve_survivor() {
    let cache = Arc::new(CacheManager::new(4096, 1));
    let request = mask_request(0);
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let owner = CancellationToken::default();
    let owner_cancel = RequestCancellation::capture(&owner);
    let producer_cache = cache.clone();
    let producer_request = request.clone();
    let producer = std::thread::spawn(move || {
        producer_cache.acquire(&producer_request, &owner_cancel, |p| {
            started_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(3)).unwrap();
            p.check_cancelled()?;
            Ok(mask_output(&producer_request))
        })
    });
    started_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let mut incompatible = request.clone();
    incompatible.contract.quality = MaterialQuality::Feedback;
    assert!(matches!(
        cache.acquire::<MaskMaterial>(
            &incompatible,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| panic!("incompatible request must not join/restart production")
        ),
        Err(MaterialError::ContractMismatch(_))
    ));
    assert_eq!(cache.test_consumer_count(request.key), 1);
    let other = mask_request(1);
    assert!(matches!(
        cache.acquire::<MaskMaterial>(
            &other,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| panic!("pending quota must reject before computing")
        ),
        Err(MaterialError::QuotaBlocked)
    ));
    let waiter_token = CancellationToken::default();
    let waiter_cancel = RequestCancellation::capture(&waiter_token);
    let waiter_cache = cache.clone();
    let waiter_request = request.clone();
    let (cancelled_tx, cancelled_rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let observation = CacheObservation::default();
        let result = waiter_cache.acquire_observed::<MaskMaterial>(
            &waiter_request,
            &waiter_cancel,
            Some(&observation),
            |_| panic!("singleflight duplicate"),
        );
        cancelled_tx
            .send((
                matches!(result, Err(MaterialError::Cancelled)),
                observation.take(),
            ))
            .unwrap();
    });
    let survivor_cache = cache.clone();
    let survivor_request = request.clone();
    let survivor = std::thread::spawn(move || {
        survivor_cache.acquire::<MaskMaterial>(
            &survivor_request,
            &RequestCancellation::capture(&CancellationToken::default()),
            |_| panic!("singleflight duplicate"),
        )
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    while cache.test_consumer_count(request.key) != 3 {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    waiter_token.cancel();
    owner.cancel();
    let (cancelled, lookups) = cancelled_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    assert!(
        cancelled,
        "waiter cancellation must return before producer finishes"
    );
    assert_eq!(lookups, vec![CacheAccess::Shared]);
    assert_eq!(
        serde_json::to_value(&lookups).unwrap(),
        serde_json::json!(["pending"])
    );
    release_tx.send(()).unwrap();
    assert!(matches!(
        producer.join().unwrap(),
        Err(MaterialError::Cancelled)
    ));
    waiter.join().unwrap();
    let shared = survivor.join().unwrap().unwrap();
    assert_eq!(shared.access, CacheAccess::Shared);
    let hit = mask_acquire(&cache, &request);
    assert_eq!(hit.access, CacheAccess::Hit);
    assert!(Arc::ptr_eq(
        &hit.lease.material().pixels,
        &shared.lease.material().pixels
    ));
}

#[test]
fn all_cancelled_failed_and_panicking_providers_leave_retryable_misses() {
    let cache = CacheManager::new(4096, 1);
    let request = mask_request(0);
    let token = CancellationToken::default();
    let cancel = RequestCancellation::capture(&token);
    assert!(matches!(
        cache.acquire::<MaskMaterial>(&request, &cancel, |p| {
            token.cancel();
            p.check_cancelled()?;
            panic!("cancel ignored")
        }),
        Err(MaterialError::Cancelled)
    ));
    let fresh = RequestCancellation::capture(&CancellationToken::default());
    assert!(matches!(
        cache.acquire::<MaskMaterial>(&request, &fresh, |_| Err(MaterialError::Corrupt(
            "bad delegated disk payload".into()
        ))),
        Err(MaterialError::Corrupt(_))
    ));
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cache.acquire::<MaskMaterial>(&request, &fresh, |_| panic!("provider panic"))
    }));
    assert!(panic.is_err());
    assert_eq!(mask_acquire(&cache, &request).access, CacheAccess::Produced);
    for panics in [false, true] {
        let cache = Arc::new(CacheManager::new(4096, 1));
        let producer_cache = cache.clone();
        let producer_request = request.clone();
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            producer_cache.acquire::<MaskMaterial>(
                &producer_request,
                &RequestCancellation::capture(&CancellationToken::default()),
                |_| {
                    started_tx.send(()).unwrap();
                    release_rx.recv_timeout(Duration::from_secs(3)).unwrap();
                    assert!(!panics, "shared provider panic");
                    Err(MaterialError::Corrupt("shared provider failure".into()))
                },
            )
        });
        started_rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let waiter_cache = cache.clone();
        let waiter_request = request.clone();
        let waiter = std::thread::spawn(move || {
            waiter_cache.acquire::<MaskMaterial>(
                &waiter_request,
                &RequestCancellation::capture(&CancellationToken::default()),
                |_| panic!("duplicate failed producer"),
            )
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        while cache.test_consumer_count(request.key) != 2 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        release_tx.send(()).unwrap();
        let produced = producer.join();
        let waited = waiter.join().unwrap();
        if panics {
            assert!(produced.is_err());
            assert!(matches!(waited, Err(MaterialError::ProducerFailed(_))));
        } else {
            assert!(matches!(produced.unwrap(), Err(MaterialError::Corrupt(_))));
            assert!(matches!(waited, Err(MaterialError::Corrupt(_))));
        }
        assert_eq!(mask_acquire(&cache, &request).access, CacheAccess::Produced);
    }
}

#[test]
fn invalidate_analysis_preserves_source_old_leases_and_loading_producer() {
    let (_dir, snapshot) = fixture();
    let registry = StageRegistry::foundation();
    let manager = CacheManager::new(1 << 20, 4);
    let mut source = CountingSource::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let old_payload = analysis();
    let mut analyzer = CountingAnalysis {
        calls: calls.clone(),
        payload: old_payload.clone(),
    };
    let mut first = exchange(&snapshot, 0.0, Some(3), 1);
    run(&registry, &mut first, &manager, &mut source, &mut analyzer);
    let old_analysis = first.materials.analysis.as_ref().unwrap();
    let source_lease = first.materials.source.as_ref().unwrap();
    let mask = MaskRequest {
        geometry_id: [8; 32],
        policy_id: [9; 32],
        canvas: [2, 2],
        origin: [0, 0],
        extent: [2, 2],
        quality: MaterialQuality::Exact,
    };
    let old_mask_request = mask.request(old_analysis);
    let old_mask = mask_acquire(&manager, &old_mask_request);
    let mut other_source = snapshot.verified_source_id;
    other_source[0] ^= 1;
    manager.invalidate_analysis(other_source);
    let mut unchanged = exchange(&snapshot, 0.1, Some(3), 2);
    run(
        &registry,
        &mut unchanged,
        &manager,
        &mut source,
        &mut analyzer,
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "only the matching source is invalidated"
    );
    let charged = manager.resident_bytes();
    manager.invalidate_analysis(snapshot.verified_source_id);
    assert_eq!(
        manager.resident_bytes(),
        charged,
        "old active leases remain pinned and charged"
    );
    let mut fresh_payload = (*old_payload).clone();
    fresh_payload.local_tone_bank.as_mut().unwrap()[0] = 11;
    let fresh_payload = Arc::new(fresh_payload);
    analyzer.payload = fresh_payload.clone();
    let loading_key = analysis_request(3).request(source_lease).key;
    let mut installing_provider =
        |request: &AnalysisRequest,
         source: &MaterialLease<SourceMaterial>,
         production: &ProductionContext| {
            assert_eq!(manager.test_consumer_count(loading_key), 1);
            manager.invalidate_analysis(snapshot.verified_source_id);
            assert_eq!(
                manager.test_consumer_count(loading_key),
                1,
                "installation must retain its own Loading producer"
            );
            analyzer.analyze(request, source, production)
        };
    let mut fresh = exchange(&snapshot, 0.2, Some(3), 3);
    run(
        &registry,
        &mut fresh,
        &manager,
        &mut source,
        &mut installing_provider,
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(source.0.load(Ordering::SeqCst), 1);
    assert_eq!(fresh.trace()[2].cache_lookups, vec![CacheAccess::Hit]);
    assert_eq!(fresh.trace()[5].cache_lookups, vec![CacheAccess::Produced]);
    assert!(fresh
        .trace()
        .iter()
        .skip(6)
        .all(|trace| trace.cache_lookups.is_empty()));
    assert!(Arc::ptr_eq(
        &fresh.materials.source.as_ref().unwrap().material().decoded,
        &source_lease.material().decoded
    ));
    let new_analysis = fresh.materials.analysis.as_ref().unwrap();
    assert_ne!(new_analysis.descriptor().id, old_analysis.descriptor().id);
    assert!(Arc::ptr_eq(
        &new_analysis.material().analysis,
        &fresh_payload
    ));
    assert!(Arc::ptr_eq(&old_analysis.material().analysis, &old_payload));
    assert_eq!(
        old_analysis
            .material()
            .analysis
            .local_tone_bank
            .as_ref()
            .unwrap()[0],
        7
    );
    assert_eq!(
        new_analysis
            .material()
            .analysis
            .local_tone_bank
            .as_ref()
            .unwrap()[0],
        11
    );
    assert_eq!(
        mask_acquire(&manager, &old_mask_request)
            .lease
            .descriptor()
            .id,
        old_mask.lease.descriptor().id,
        "invalidation only removes analysis, never an unrelated material kind"
    );
    assert_ne!(
        mask.request(new_analysis).key,
        old_mask_request.key,
        "downstream masks follow changed analysis content"
    );
}

#[test]
fn full_chain_visits_not_required_analysis_and_rejects_changed_source_on_hit() {
    let (_dir, snapshot) = fixture();
    let registry = StageRegistry::foundation();
    let manager = CacheManager::new(1 << 20, 4);
    let mut source = CountingSource::default();
    let mut analyzer = CountingAnalysis {
        calls: Arc::new(AtomicUsize::new(0)),
        payload: analysis(),
    };
    let mut e = exchange(&snapshot, 1.0, None, 1);
    run(&registry, &mut e, &manager, &mut source, &mut analyzer);
    assert_eq!(e.trace().len(), 12);
    assert!(e
        .trace()
        .iter()
        .skip(5)
        .all(|s| s.state == StageState::Identity(IdentityReason::NotRequired)));
    assert_eq!(analyzer.calls.load(Ordering::SeqCst), 0);
    for (error, optional_allowed) in [
        (
            MaterialError::Unavailable("optional model absent".into()),
            true,
        ),
        (
            MaterialError::ProducerFailed("optional inference failed".into()),
            true,
        ),
        (MaterialError::Cancelled, false),
        (MaterialError::ContractMismatch("wrong model output"), false),
        (MaterialError::QuotaBlocked, false),
        (
            MaterialError::Corrupt("invalid delegated payload".into()),
            false,
        ),
    ] {
        let make_exchange = |required| {
            let mut request = analysis_request(3);
            request.required = required;
            RenderExchange::new(
                ImmutableRenderRequest::new(
                    Arc::new(Recipe::default()),
                    context(),
                    snapshot.clone(),
                    RequestVersion {
                        request_id: 3,
                        document_epoch: 1,
                        revision: 3,
                    },
                    RequestCancellation::capture(&CancellationToken::default()),
                    Some(request),
                )
                .unwrap(),
            )
        };
        let calls = AtomicUsize::new(0);
        let mut failing = |_: &AnalysisRequest,
                           _: &MaterialLease<SourceMaterial>,
                           _: &ProductionContext|
         -> Result<AnalysisMaterial, MaterialError> {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(error.clone())
        };
        let mut optional = make_exchange(false);
        let result = registry.execute(
            &mut optional,
            &mut ExecutionServices {
                cache: &manager,
                source: &mut source,
                analysis: &mut failing,
            },
        );
        if optional_allowed {
            result.unwrap();
            assert_eq!(optional.trace().len(), 12);
            assert_eq!(
                optional.trace()[5].state,
                StageState::Identity(IdentityReason::OptionalUnavailable)
            );
            assert_eq!(
                optional.trace()[5].cache_lookups,
                vec![CacheAccess::Produced]
            );
            assert!(optional.trace().iter().skip(6).all(|trace| trace.state
                == StageState::Identity(IdentityReason::UpstreamUnavailable)
                && trace.cache_lookups.is_empty()));
            assert!(optional.materials.analysis.is_none());
            assert!(optional
                .materials
                .analysis_views
                .iter()
                .all(Option::is_none));
        } else {
            assert_eq!(result.unwrap_err(), error);
            assert!(matches!(
                optional.trace().last().unwrap().state,
                StageState::Failed(_)
            ));
        }
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "six view stages must never retry an unavailable optional producer"
        );
        let mut required = make_exchange(true);
        assert_eq!(
            registry
                .execute(
                    &mut required,
                    &mut ExecutionServices {
                        cache: &manager,
                        source: &mut source,
                        analysis: &mut failing
                    }
                )
                .unwrap_err(),
            error
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "required request must see a real retry and the original failure"
        );
    }
    let mut recovered = exchange(&snapshot, 0.0, Some(3), 4);
    run(
        &registry,
        &mut recovered,
        &manager,
        &mut source,
        &mut analyzer,
    );
    assert_eq!(
        analyzer.calls.load(Ordering::SeqCst),
        1,
        "optional failure is request-local, never a fake cached hit"
    );
    std::fs::write(&snapshot.path, b"replacement source").unwrap();
    let mut next = exchange(&snapshot, 0.0, None, 2);
    assert!(matches!(
        registry.execute(
            &mut next,
            &mut ExecutionServices {
                cache: &manager,
                source: &mut source,
                analysis: &mut analyzer
            }
        ),
        Err(MaterialError::Unavailable(_))
    ));
    assert!(matches!(
        next.trace().last().unwrap().state,
        StageState::Failed(MaterialError::Unavailable(_))
    ));
    assert_eq!(
        source.0.load(Ordering::SeqCst),
        1,
        "stale cached pixels cannot silently pass"
    );
}

struct Probe(StageSpec);
impl RenderStage for Probe {
    fn spec(&self) -> StageSpec {
        self.0
    }
    fn execute(
        &self,
        _: &mut RenderExchange,
        _: &mut ExecutionServices<'_>,
    ) -> Result<StageState, MaterialError> {
        Ok(StageState::Identity(IdentityReason::ZeroStrength))
    }
}
fn probe(id: &'static str, order: i32, requires: &'static [&'static str]) -> Box<dyn RenderStage> {
    Box::new(Probe(StageSpec {
        id,
        order,
        requires,
        materials: StageMaterialContract::default(),
    }))
}
#[test]
fn shared_model_presets_do_not_alias_registered_components() {
    use crate::retouch::StageId;
    assert_ne!(StageId::HairFlyaway.spec().preset.key(), StageId::HairStrand.spec().preset.key());
    assert_ne!(StageId::HairFlyaway.component_id(), StageId::HairStrand.component_id());
    let registry = StageRegistry::foundation();
    let components: Vec<_> = registry.registered_components().collect();
    let ids: std::collections::HashSet<_> = components.iter().map(|c| c.id).collect();
    assert_eq!(ids.len(), components.len());
    assert!(ids.contains(StageId::HairFlyaway.component_id()));
    assert!(ids.contains(StageId::HairStrand.component_id()));
}

#[test]
fn registry_validates_dependencies_and_records_zero_identity_without_cache_hit() {
    assert!(StageRegistry::new(vec![probe("a", 1, &[]), probe("a", 2, &[])]).is_err());
    assert!(StageRegistry::new(vec![probe("a", 1, &["missing"])]).is_err());
    assert!(StageRegistry::new(vec![probe("a", 1, &["b"]), probe("b", 2, &["a"])]).is_err());
    let registry = StageRegistry::new(vec![probe("b", 0, &["a"]), probe("a", 10, &[])]).unwrap();
    assert_eq!(
        registry.stages().map(|s| s.id).collect::<Vec<_>>(),
        vec!["a", "b"]
    );
    let (_dir, snapshot) = fixture();
    let mut e = exchange(&snapshot, 0.0, None, 1);
    let mut source = CountingSource::default();
    let mut analyzer = CountingAnalysis {
        calls: Arc::new(AtomicUsize::new(0)),
        payload: analysis(),
    };
    run(
        &registry,
        &mut e,
        &CacheManager::new(4096, 1),
        &mut source,
        &mut analyzer,
    );
    assert!(e
        .trace()
        .iter()
        .all(|s| s.state == StageState::Identity(IdentityReason::ZeroStrength)));
    assert_eq!(source.0.load(Ordering::SeqCst), 0);
}
