use pm_halide_worker::service;
#[cfg(feature = "halide-aot")]
use pm_render_contract::{
    build_inpaint_bundle, AiArtifactKind, AiArtifactPayloadDescriptor, AiTransaction, AiTransform,
    InpaintBundlePatch, ReadOnlyTensorBundle, RenderParameterBlock, SealedTensorBundle,
    SourceRgbStatistics, SourceRgbStatisticsRegion, TensorBundleDescriptor, TensorDirection,
    TensorModel, TensorSlotDescriptor, TENSOR_ALIGNMENT,
};
use pm_render_contract::{
    ElementType, ErrorCode, MappingDescriptor, MappingRole, Message, ProtocolSocket,
    ReadOnlyMapping, RenderExtent, RenderPurpose, RenderRegion, RevisionSnapshot, SealedMemfd,
    SidecarKind, SidecarRevisions, SourceEncoding, SourceMetadata, WireWorkerState,
    AOT_PIPELINE_REVISION, RENDER_SCHEMA_REVISION,
};
use std::thread;
use std::time::Duration;
#[cfg(feature = "halide-aot")]
use std::time::Instant;

#[cfg(feature = "halide-aot")]
fn test_temp_root() -> std::path::PathBuf {
    let root = std::env::var_os("PM_BUILD_TMP")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&root).expect("create worker-test temp root");
    root
}

#[cfg(feature = "halide-aot")]
fn publish_test_wrapper(path: &std::path::Path, body: &str) {
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    let temporary = path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::File::create(&temporary).unwrap();
    file.write_all(body.as_bytes()).unwrap();
    file.sync_all().unwrap();
    drop(file);
    let mut permissions = std::fs::metadata(&temporary).unwrap().permissions();
    permissions.set_mode(0o700);
    std::fs::set_permissions(&temporary, permissions).unwrap();
    std::fs::rename(&temporary, path).unwrap();
    std::thread::sleep(Duration::from_millis(5));
}

#[cfg(all(feature = "halide-aot", not(any(feature = "halide-cpu", feature = "halide-opencl"))))]
#[test]
fn cuda_binary_probe_links_and_initializes_the_wrapped_runtime() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_pm-halide-worker"))
        .arg("probe")
        .output()
        .expect("run the actual linked CUDA binary");
    assert!(output.status.success(), "CUDA probe failed: {:?}", output.status);
    let response: pm_render_contract::WorkerResponse = serde_json::from_slice(&output.stdout)
        .expect("CUDA probe JSON response");
    match response {
        pm_render_contract::WorkerResponse::Probe { identity, .. } => {
            assert_eq!(identity.backend, "cuda");
            assert_eq!(identity.halide_target, "host-cuda-cuda_capability_86");
        }
        _ => panic!("expected an actual CUDA probe response"),
    }
}

fn load_source(descriptor: MappingDescriptor) -> Message {
    Message::LoadSource {
        descriptor,
        encoding: SourceEncoding::LinearSrgb,
        metadata: SourceMetadata::default(),
        source_analysis_revision: 1,
    }
}

fn snapshot(source_id: u64, source_revision: u64) -> RevisionSnapshot {
    RevisionSnapshot {
        source_id,
        source_revision,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 1,
        generation: 1,
    }
}

#[test]
fn worker_service_accepts_sealed_source_and_rejects_stale_render() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));

    client.send(1, &Message::HealthCheck, &[]).unwrap();
    let health = client.recv().unwrap();
    assert_eq!(health.request_id, 1);
    assert_eq!(
        health.message,
        Message::Health {
            state: WireWorkerState::Starting,
            source_id: None,
        }
    );

    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 2, 4, 42, 3).unwrap();
    let mut source_bytes = vec![0; 32];
    for pixel in source_bytes.chunks_exact_mut(8) {
        pixel[6..8].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    let source = SealedMemfd::create("pm-worker-source", descriptor, &source_bytes).unwrap();
    client
        .send(2, &load_source(descriptor), &[source.as_fd()])
        .unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Ack {
            acked_request_id: 2
        }
    );

    client.send(3, &Message::HealthCheck, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Health {
            state: WireWorkerState::Ready,
            source_id: Some(42),
        }
    );

    let analysis_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 1, 1, 1, 42, 1).unwrap();
    let analysis =
        SealedMemfd::create("pm-worker-source-analysis", analysis_descriptor, &[0; 4]).unwrap();
    client
        .send(
            29,
            &Message::LoadSidecar {
                kind: SidecarKind::SourceAnalysis,
                source_revision: 2,
                descriptor: analysis_descriptor,
            },
            &[analysis.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));
    client
        .send(
            30,
            &Message::LoadSidecar {
                kind: SidecarKind::SourceAnalysis,
                source_revision: 3,
                descriptor: analysis_descriptor,
            },
            &[analysis.as_fd()],
        )
        .unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Ack {
            acked_request_id: 30
        }
    );

    let sidecar_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F16, 2, 2, 1, 42, 1).unwrap();
    let sidecar = SealedMemfd::create("pm-worker-sidecar", sidecar_descriptor, &[0; 8]).unwrap();
    client
        .send(
            4,
            &Message::LoadSidecar {
                kind: SidecarKind::AiMask,
                source_revision: 3,
                descriptor: sidecar_descriptor,
            },
            &[sidecar.as_fd()],
        )
        .unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Ack {
            acked_request_id: 4
        }
    );

    let tensor_descriptor =
        MappingDescriptor::tight(MappingRole::AiTensor, ElementType::F32, 1, 1, 3, 42, 1).unwrap();
    let tensor = SealedMemfd::create("pm-worker-tensor", tensor_descriptor, &[0; 12]).unwrap();
    client
        .send(
            5,
            &Message::LoadSidecar {
                kind: SidecarKind::TensorInput,
                source_revision: 3,
                descriptor: tensor_descriptor,
            },
            &[tensor.as_fd()],
        )
        .unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Ack {
            acked_request_id: 5
        }
    );

    client
        .send(
            6,
            &Message::Render {
                snapshot: snapshot(99, 1),
                region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                purpose: RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    let missing_cache = RevisionSnapshot {
        ai_revision: 2,
        params_revision: 2,
        generation: 2,
        ..snapshot(42, 3)
    };
    client
        .send(
            7,
            &Message::Render {
                snapshot: missing_cache,
                region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                purpose: RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    let current = RevisionSnapshot {
        ai_revision: 0,
        params_revision: 2,
        generation: 2,
        sidecars: SidecarRevisions {
            ai_mask: 1,
            ..SidecarRevisions::default()
        },
        ..snapshot(42, 3)
    };

    client
        .send(
            8,
            &Message::Render {
                snapshot: current,
                region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                purpose: RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    #[cfg_attr(not(feature = "halide-aot"), allow(unused_mut))]
    let mut rendered = client.recv().unwrap();
    #[cfg(feature = "halide-aot")]
    {
        let descriptor = match rendered.message {
            Message::Frame {
                snapshot: returned,
                descriptor,
            } => {
                assert_eq!(returned, current);
                descriptor
            }
            ref other => panic!("expected U4 frame, got {other:?}"),
        };
        let mapping = ReadOnlyMapping::from_received(rendered.fds.remove(0), descriptor).unwrap();
        assert_eq!(mapping.as_slice().len(), 16);
        assert!(mapping
            .as_slice()
            .chunks_exact(4)
            .all(|pixel| pixel == [0, 0, 0, 255]));
    }
    #[cfg(not(feature = "halide-aot"))]
    assert!(matches!(
        rendered.message,
        Message::Error {
            code: ErrorCode::Unsupported,
            ..
        }
    ));

    let stale_identities = [
        RevisionSnapshot {
            source_analysis_revision: current.source_analysis_revision + 1,
            ..current
        },
        RevisionSnapshot {
            schema_revision: RENDER_SCHEMA_REVISION + 1,
            ..current
        },
        RevisionSnapshot {
            aot_revision: AOT_PIPELINE_REVISION + 1,
            ..current
        },
    ];
    for (request_id, stale) in [31u64, 32, 33].into_iter().zip(stale_identities) {
        client
            .send(
                request_id,
                &Message::Render {
                    snapshot: stale,
                    region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                    purpose: RenderPurpose::Preview,
                },
                &[],
            )
            .unwrap();
        let response = client.recv().unwrap().message;
        assert!(
            matches!(
                response,
                Message::Error {
                    code: ErrorCode::StaleRevision,
                    ..
                }
            ),
            "expected stale revision for request {request_id}, got {response:?}"
        );
    }

    client
        .send(
            9,
            &Message::Render {
                snapshot: current,
                region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                purpose: RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    let repeated = client.recv().unwrap().message;
    #[cfg(feature = "halide-aot")]
    assert!(matches!(
        repeated,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));
    #[cfg(not(feature = "halide-aot"))]
    assert!(matches!(
        repeated,
        Message::Error {
            code: ErrorCode::Unsupported,
            ..
        }
    ));

    client.send(11, &Message::GetCacheStats, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::CacheStats {
            source_builds: 1,
            source_analysis_builds: 1,
            geometry_builds: 0,
            mask_builds: 0,
            curve_builds: 0,
            renders: if cfg!(feature = "halide-aot") { 1 } else { 0 },
        }
    );

    client.send(10, &Message::Shutdown, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Ack {
            acked_request_id: 10
        }
    );
    worker_thread.join().unwrap().unwrap();
}

#[test]
fn worker_rebuilds_only_the_source_analysis_cache() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 66, 4).unwrap();
    let source = SealedMemfd::create("pm-worker-analysis", descriptor, &[0; 8]).unwrap();
    client
        .send(1, &load_source(descriptor), &[source.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));
    client
        .send(
            2,
            &Message::RebuildSourceAnalysis {
                source_id: 66,
                source_revision: 4,
                source_analysis_revision: 2,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));
    client.send(3, &Message::GetCacheStats, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::CacheStats {
            source_builds: 1,
            source_analysis_builds: 2,
            geometry_builds: 0,
            mask_builds: 0,
            curve_builds: 0,
            renders: 0,
        }
    );
    client
        .send(
            4,
            &Message::RebuildSourceAnalysis {
                source_id: 66,
                source_revision: 4,
                source_analysis_revision: 2,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));
    client.send(5, &Message::Shutdown, &[]).unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));
    worker_thread.join().unwrap().unwrap();
}

#[test]
fn worker_service_rejects_duplicate_source_revision() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 8, 1).unwrap();
    let source = SealedMemfd::create("pm-worker-reused", descriptor, &[0; 8]).unwrap();
    client
        .send(1, &load_source(descriptor), &[source.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let relabeled = MappingDescriptor {
        revision: 2,
        ..descriptor
    };
    client
        .send(2, &load_source(relabeled), &[source.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::BadDescriptor,
            ..
        }
    ));
    client.send(20, &Message::HealthCheck, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Health {
            state: WireWorkerState::Ready,
            source_id: Some(8),
        }
    );
    client.send(21, &Message::GetCacheStats, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::CacheStats {
            source_builds: 1,
            source_analysis_builds: 1,
            geometry_builds: 0,
            mask_builds: 0,
            curve_builds: 0,
            renders: 0,
        }
    );

    let duplicate = SealedMemfd::create("pm-worker-duplicate", descriptor, &[0; 8]).unwrap();
    client
        .send(3, &load_source(descriptor), &[duplicate.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));
    client.send(4, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[test]
fn worker_rejects_invalid_u4_sidecars_before_cache_execution() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let source_descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 333, 1).unwrap();
    let source = SealedMemfd::create("pm-u4-invalid-source", source_descriptor, &[0; 8]).unwrap();
    client
        .send(1, &load_source(source_descriptor), &[source.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let wrong_curve =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 4, 1, 1, 333, 1).unwrap();
    let curve = SealedMemfd::create("pm-u4-wrong-curve", wrong_curve, &[0; 16]).unwrap();
    assert!(client
        .send(
            2,
            &Message::LoadSidecar {
                kind: SidecarKind::Curve,
                source_revision: 1,
                descriptor: wrong_curve,
            },
            &[curve.as_fd()],
        )
        .is_err());

    let overflow = MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::F32,
        pm_render_contract::MAX_WARP_ANCHORS + 1,
        1,
        4,
        333,
        1,
    )
    .unwrap();
    let overflow_bytes = vec![0; overflow.byte_len_usize().unwrap()];
    let geometry =
        SealedMemfd::create("pm-u4-overflow-geometry", overflow, &overflow_bytes).unwrap();
    assert!(client
        .send(
            3,
            &Message::LoadSidecar {
                kind: SidecarKind::Geometry,
                source_revision: 1,
                descriptor: overflow,
            },
            &[geometry.as_fd()],
        )
        .is_err());

    client.send(4, &Message::GetCacheStats, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::CacheStats {
            source_builds: 1,
            source_analysis_builds: 1,
            geometry_builds: 0,
            mask_builds: 0,
            curve_builds: 0,
            renders: 0,
        }
    );
    client.send(5, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn engine_discards_a_superseded_in_flight_frame_without_restarting() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = std::sync::Arc::new(pm_engine::HalideEngine::spawn(worker).unwrap());
    let baseline = snapshot(900, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 900, 1).unwrap();
    let mut source_bytes = vec![0; 16];
    for pixel in source_bytes.chunks_exact_mut(8) {
        pixel[6..8].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    let source = SealedMemfd::create("pm-superseded-source", descriptor, &source_bytes).unwrap();
    engine.load_source(source, baseline).unwrap();

    let pid = engine.worker_pid().unwrap();
    assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGSTOP) }, 0);
    let old_engine = std::sync::Arc::clone(&engine);
    let old = thread::spawn(move || {
        old_engine
            .request_frame(baseline, RenderExtent::preview(2, 1).unwrap())
            .map(|_| ())
            .map_err(|error| error.to_string())
    });
    thread::sleep(Duration::from_millis(20));

    let newest = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let new_engine = std::sync::Arc::clone(&engine);
    let new = thread::spawn(move || {
        new_engine
            .request_frame(newest, RenderExtent::preview(2, 1).unwrap())
            .map(|frame| frame.descriptor().revision)
            .map_err(|error| error.to_string())
    });
    thread::sleep(Duration::from_millis(20));
    assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGCONT) }, 0);

    let old_error = old
        .join()
        .unwrap()
        .expect_err("the older frame must be discarded after a newer snapshot is desired");
    assert!(old_error.contains("superseded"));
    let newest_generation = new.join().unwrap().expect("the newest frame must publish");
    assert_eq!(newest_generation, newest.generation);
    assert_eq!(engine.worker_pid().unwrap(), pid);
}

#[cfg(feature = "halide-aot")]
#[test]
fn same_source_id_revision_replacement_publishes_metadata_atomically() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = std::sync::Arc::new(pm_engine::HalideEngine::spawn(worker).unwrap());
    let baseline = snapshot(901, 1);
    let source_values = [
        [0x3800u16, 0x3400, 0x3000, 0x3c00],
        [0x3400, 0x3800, 0x3000, 0x3c00],
    ];
    let source_bytes = source_values
        .into_iter()
        .flatten()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let first_descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 901, 1).unwrap();
    let first_source =
        SealedMemfd::create("pm-source-contract-first", first_descriptor, &source_bytes).unwrap();
    engine
        .load_source_with_contract(
            first_source,
            baseline,
            SourceEncoding::LinearSrgb,
            SourceMetadata {
                as_shot_kelvin: Some(2_500.0),
                as_shot_tint: Some(-100.0),
                exposure_bias:None,
            },
        )
        .unwrap();

    let replacement = RevisionSnapshot {
        source_revision: 2,
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let replacement_descriptor = MappingDescriptor {
        revision: 2,
        ..first_descriptor
    };
    let replacement_source = SealedMemfd::create(
        "pm-source-contract-replacement",
        replacement_descriptor,
        &source_bytes,
    )
    .unwrap();
    let publication_barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let parameter_barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    engine
        .set_source_publication_barrier(std::sync::Arc::clone(&publication_barrier))
        .unwrap();
    engine
        .set_parameter_resolution_barrier(std::sync::Arc::clone(&parameter_barrier))
        .unwrap();
    let loader_engine = std::sync::Arc::clone(&engine);
    let loader = thread::spawn(move || {
        loader_engine.load_source_with_contract(
            replacement_source,
            replacement,
            SourceEncoding::LinearSrgb,
            SourceMetadata {
                as_shot_kelvin: Some(12_000.0),
                as_shot_tint: Some(100.0),
                exposure_bias:None,
            },
        )
    });
    publication_barrier.wait();

    let (resolved_tx, resolved_rx) = std::sync::mpsc::channel();
    let (continue_tx, continue_rx) = std::sync::mpsc::channel();
    let parameter_coordinator = thread::spawn(move || {
        parameter_barrier.wait();
        resolved_tx.send(()).unwrap();
        continue_rx.recv().unwrap();
        parameter_barrier.wait();
    });
    let (result_tx, result_rx) = std::sync::mpsc::channel();
    let render_engine = std::sync::Arc::clone(&engine);
    let renderer = thread::spawn(move || {
        let parameters =
            pm_engine::HalideParameterSnapshot::new(2, pm_engine::AdjustParams::default(), [])
                .unwrap();
        let result = render_engine
            .request_adjusted_export_region(
                replacement,
                RenderRegion::export_tile(RenderExtent::preview(2, 1).unwrap(), 0, 0, 2, 1, 0)
                    .unwrap(),
                parameters,
            )
            .map(|frame| frame.as_slice().to_vec())
            .map_err(|error| format!("{error:#}"));
        result_tx.send(result).unwrap();
    });
    let resolved_before_publication = match resolved_rx.recv_timeout(Duration::from_millis(500)) {
        Ok(()) => true,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => false,
        Err(error) => panic!("parameter-resolution channel failed: {error}"),
    };
    publication_barrier.wait();
    loader.join().unwrap().unwrap();
    if !resolved_before_publication {
        resolved_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    continue_tx.send(()).unwrap();
    let raced = result_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    renderer.join().unwrap();
    parameter_coordinator.join().unwrap();

    let after_publication = RevisionSnapshot {
        params_revision: 3,
        generation: 3,
        ..replacement
    };
    let final_parameters =
        pm_engine::HalideParameterSnapshot::new(3, pm_engine::AdjustParams::default(), []).unwrap();
    let expected = engine
        .request_adjusted_export_region(
            after_publication,
            RenderRegion::export_tile(RenderExtent::preview(2, 1).unwrap(), 0, 0, 2, 1, 0).unwrap(),
            final_parameters,
        )
        .unwrap();
    assert_eq!(
        raced,
        expected.as_slice(),
        "revision-2 pixels were rendered with revision-1 as-shot metadata"
    );
}

#[cfg(feature = "halide-aot")]
#[test]
fn source_aot_distinguishes_encoding_and_does_not_apply_as_shot_metadata() {
    fn load_and_render(
        client: &ProtocolSocket,
        request_id: u64,
        source_id: u64,
        encoding: SourceEncoding,
        metadata: SourceMetadata,
        generation: u64,
    ) -> Vec<u8> {
        let descriptor =
            MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, source_id, 1)
                .unwrap();
        let mut bytes = Vec::new();
        for bits in [0x3800u16, 0x3800, 0x3800, 0x3c00] {
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        let source = SealedMemfd::create("pm-u3-color-source", descriptor, &bytes).unwrap();
        client
            .send(
                request_id,
                &Message::LoadSource {
                    descriptor,
                    encoding,
                    metadata,
                    source_analysis_revision: 1,
                },
                &[source.as_fd()],
            )
            .unwrap();
        assert!(matches!(
            client.recv().unwrap().message,
            Message::Ack { .. }
        ));
        let current = RevisionSnapshot {
            params_revision: generation,
            generation,
            ..snapshot(source_id, 1)
        };
        client
            .send(
                request_id + 1,
                &Message::Render {
                    snapshot: current,
                    region: RenderRegion::preview(RenderExtent::preview(1, 1).unwrap()),
                    purpose: RenderPurpose::Preview,
                },
                &[],
            )
            .unwrap();
        let mut packet = client.recv().unwrap();
        let descriptor = match packet.message {
            Message::Frame { descriptor, .. } => descriptor,
            other => panic!("expected source frame, got {other:?}"),
        };
        ReadOnlyMapping::from_received(packet.fds.remove(0), descriptor)
            .unwrap()
            .as_slice()
            .to_vec()
    }

    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let linear = load_and_render(
        &client,
        1,
        101,
        SourceEncoding::LinearSrgb,
        SourceMetadata::default(),
        1,
    );
    let gamma = load_and_render(
        &client,
        3,
        102,
        SourceEncoding::GammaSrgb,
        SourceMetadata::default(),
        2,
    );
    let metadata_only = load_and_render(
        &client,
        5,
        103,
        SourceEncoding::LinearSrgb,
        SourceMetadata {
            as_shot_kelvin: Some(2_500.0),
            as_shot_tint: Some(150.0),
            exposure_bias:None,
        },
        3,
    );
    assert_eq!(linear, metadata_only);
    assert!(
        linear[0] > gamma[0] + 40,
        "linear and gamma source paths collapsed"
    );
    assert_eq!(linear[3], 255);
    assert_eq!(gamma[3], 255);

    client.send(7, &Message::GetCacheStats, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::CacheStats {
            source_builds: 3,
            source_analysis_builds: 3,
            geometry_builds: 0,
            mask_builds: 0,
            curve_builds: 0,
            renders: 3,
        }
    );
    client.send(8, &Message::Shutdown, &[]).unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn u4_sidecar_caches_are_independent_transactional_and_revisioned() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(15)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let source_descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 2, 4, 444, 1).unwrap();
    let source = SealedMemfd::create("pm-u4-sidecar-source", source_descriptor, &[0; 32]).unwrap();
    client
        .send(1, &load_source(source_descriptor), &[source.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let ai_mask_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 2, 1, 444, 9).unwrap();
    let ai_mask =
        SealedMemfd::create("pm-u4-ai-mask", ai_mask_descriptor, &[0, 255, 255, 0]).unwrap();
    client
        .send(
            2,
            &Message::LoadSidecar {
                kind: SidecarKind::AiMask,
                source_revision: 1,
                descriptor: ai_mask_descriptor,
            },
            &[ai_mask.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let geometry_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 3, 1, 4, 444, 2).unwrap();
    let anchors = [
        0.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0,
    ];
    let anchor_bytes: Vec<u8> = anchors.into_iter().flat_map(f32::to_le_bytes).collect();
    let geometry =
        SealedMemfd::create("pm-u4-geometry", geometry_descriptor, &anchor_bytes).unwrap();
    client
        .send(
            3,
            &Message::LoadSidecar {
                kind: SidecarKind::Geometry,
                source_revision: 1,
                descriptor: geometry_descriptor,
            },
            &[geometry.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let local_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 1, 444, 3).unwrap();
    let local = SealedMemfd::create("pm-u4-local-tone", local_descriptor, &[0, 255]).unwrap();
    client
        .send(
            4,
            &Message::LoadSidecar {
                kind: SidecarKind::LocalTone,
                source_revision: 1,
                descriptor: local_descriptor,
            },
            &[local.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let subject_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 1, 444, 4).unwrap();
    let subject = SealedMemfd::create("pm-u4-subject", subject_descriptor, &[255, 0]).unwrap();
    client
        .send(
            12,
            &Message::LoadSidecar {
                kind: SidecarKind::SubjectMask,
                source_revision: 1,
                descriptor: subject_descriptor,
            },
            &[subject.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let face_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 2, 4, 444, 6).unwrap();
    let mut face_bytes = vec![0u8; face_descriptor.byte_len_usize().unwrap()];
    face_bytes[0] = 255;
    face_bytes[4] = 255;
    let face = SealedMemfd::create("pm-u6-face-mask", face_descriptor, &face_bytes).unwrap();
    client
        .send(
            14,
            &Message::LoadSidecar {
                kind: SidecarKind::FaceMask,
                source_revision: 1,
                descriptor: face_descriptor,
            },
            &[face.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let curve_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 4, 1, 4, 444, 5).unwrap();
    let curve_bytes = vec![0; curve_descriptor.byte_len_usize().unwrap()];
    let curve = SealedMemfd::create("pm-u4-curve", curve_descriptor, &curve_bytes).unwrap();
    client
        .send(
            5,
            &Message::LoadSidecar {
                kind: SidecarKind::Curve,
                source_revision: 1,
                descriptor: curve_descriptor,
            },
            &[curve.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let ghost_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..snapshot(444, 1)
    };
    client
        .send(
            13,
            &Message::Render {
                snapshot: ghost_snapshot,
                region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                purpose: RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    let first_snapshot = RevisionSnapshot {
        ai_revision: 4,
        geometry_revision: 2,
        curve_revision: 5,
        sidecars: SidecarRevisions {
            ai_mask: 9,
            geometry: 2,
            face_mask: 6,
            subject_mask: 4,
            local_tone: 3,
            curve: 5,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..snapshot(444, 1)
    };
    client
        .send(
            6,
            &Message::Render {
                snapshot: first_snapshot,
                region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                purpose: RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Frame { .. }
    ));

    let next_curve_descriptor = MappingDescriptor {
        revision: 6,
        ..curve_descriptor
    };
    let next_curve =
        SealedMemfd::create("pm-u4-curve-next", next_curve_descriptor, &curve_bytes).unwrap();
    client
        .send(
            7,
            &Message::LoadSidecar {
                kind: SidecarKind::Curve,
                source_revision: 1,
                descriptor: next_curve_descriptor,
            },
            &[next_curve.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let next_snapshot = RevisionSnapshot {
        curve_revision: 6,
        sidecars: SidecarRevisions {
            curve: 6,
            ..first_snapshot.sidecars
        },
        params_revision: 3,
        generation: 3,
        ..first_snapshot
    };
    client
        .send(
            8,
            &Message::Render {
                snapshot: next_snapshot,
                region: RenderRegion::preview(RenderExtent::preview(2, 2).unwrap()),
                purpose: RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Frame { .. }
    ));

    let stale_curve =
        SealedMemfd::create("pm-u4-curve-stale", curve_descriptor, &curve_bytes).unwrap();
    client
        .send(
            9,
            &Message::LoadSidecar {
                kind: SidecarKind::Curve,
                source_revision: 1,
                descriptor: curve_descriptor,
            },
            &[stale_curve.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    client.send(10, &Message::GetCacheStats, &[]).unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::CacheStats {
            source_builds: 1,
            source_analysis_builds: 1,
            geometry_builds: 1,
            mask_builds: 3,
            curve_builds: 2,
            renders: 2,
        }
    );
    client.send(11, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn u5_adjusted_frames_flow_through_engine_ipc_and_exact_sidecar_revisions() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let baseline = snapshot(446, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 4, 1, 4, 446, 1).unwrap();
    let source_values = [
        [0x3400u16, 0x3000, 0x2c00, 0x3c00],
        [0x3800, 0x3400, 0x3000, 0x3c00],
        [0x3a00, 0x3800, 0x3400, 0x3c00],
        [0x3c00, 0x3a00, 0x3800, 0x3c00],
    ];
    let source_bytes = source_values
        .into_iter()
        .flatten()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let source = SealedMemfd::create("pm-u5-source", descriptor, &source_bytes).unwrap();
    engine
        .load_source_with_contract(
            source,
            baseline,
            SourceEncoding::LinearSrgb,
            SourceMetadata {
                as_shot_kelvin: Some(4000.0),
                as_shot_tint: Some(12.0),
                exposure_bias:None,
            },
        )
        .unwrap();

    let neutral_parameters =
        pm_engine::HalideParameterSnapshot::new(1, pm_engine::AdjustParams::default(), []).unwrap();
    let neutral = engine
        .request_adjusted_frame(
            baseline,
            RenderExtent::preview(4, 1).unwrap(),
            neutral_parameters,
        )
        .unwrap();

    let explicit_wb_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let explicit_wb = pm_engine::AdjustParams {
        kelvin: 4000.0,
        tint: 12.0,
        ..Default::default()
    };
    let explicit_wb_parameters =
        pm_engine::HalideParameterSnapshot::new(2, explicit_wb, []).unwrap();
    let explicit_wb_frame = engine
        .request_adjusted_frame(
            explicit_wb_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            explicit_wb_parameters,
        )
        .unwrap();
    assert_eq!(neutral.as_slice(), explicit_wb_frame.as_slice());

    let exposed_snapshot = RevisionSnapshot {
        params_revision: 3,
        generation: 3,
        ..baseline
    };
    let exposure = pm_engine::AdjustParams {
        exposure: 1.0,
        ..Default::default()
    };
    let exposed_parameters = pm_engine::HalideParameterSnapshot::new(3, exposure, []).unwrap();
    let exposed = engine
        .request_adjusted_frame(
            exposed_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            exposed_parameters,
        )
        .unwrap();
    assert!(exposed.as_slice()[0] > neutral.as_slice()[0]);

    let local_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 4, 1, 1, 446, 5).unwrap();
    let local = SealedMemfd::create("pm-u5-local", local_descriptor, &[255, 255, 0, 0]).unwrap();
    engine
        .load_sidecar(SidecarKind::LocalTone, local, baseline.source_revision)
        .unwrap();
    let local_snapshot = RevisionSnapshot {
        sidecars: SidecarRevisions {
            local_tone: 5,
            ..SidecarRevisions::default()
        },
        params_revision: 4,
        generation: 4,
        ..baseline
    };
    let local_adjustment = pm_engine::AdjustParams {
        lt_mask: 1.0,
        lt_exposure: 1.0,
        ..Default::default()
    };
    let local_parameters = pm_engine::HalideParameterSnapshot::new(
        4,
        local_adjustment,
        [(SidecarKind::LocalTone, local_descriptor)],
    )
    .unwrap();
    let localized = engine
        .request_adjusted_frame(
            local_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            local_parameters,
        )
        .unwrap();
    assert!(localized.as_slice()[0] > neutral.as_slice()[0]);
    assert_eq!(&localized.as_slice()[8..16], &neutral.as_slice()[8..16]);

    let face_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 4, 1, 4, 446, 6).unwrap();
    let mut face_bytes = vec![0u8; face_descriptor.byte_len_usize().unwrap()];
    face_bytes[0] = 255;
    face_bytes[4] = 255;
    let face = SealedMemfd::create("pm-u6-portrait-face", face_descriptor, &face_bytes).unwrap();
    engine
        .load_sidecar(SidecarKind::FaceMask, face, baseline.source_revision)
        .unwrap();
    let portrait_snapshot = RevisionSnapshot {
        ai_revision: 6,
        sidecars: SidecarRevisions {
            face_mask: 6,
            local_tone: 5,
            ..SidecarRevisions::default()
        },
        params_revision: 5,
        generation: 5,
        ..baseline
    };
    let portrait_adjustment = pm_engine::AdjustParams {
        skin_smooth: 70.0,
        keep_texture: 25.0,
        skin_whiten: 60.0,
        face_bright: 40.0,
        ..Default::default()
    };
    let portrait_parameters = pm_engine::HalideParameterSnapshot::new(
        5,
        portrait_adjustment,
        [
            (SidecarKind::FaceMask, face_descriptor),
            (SidecarKind::LocalTone, local_descriptor),
        ],
    )
    .unwrap();
    let portrait = engine
        .request_adjusted_frame(
            portrait_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            portrait_parameters,
        )
        .unwrap();
    assert!(portrait.as_slice()[0] > neutral.as_slice()[0]);
    assert!(portrait.as_slice()[4] > neutral.as_slice()[4]);
    assert_eq!(&portrait.as_slice()[8..16], &neutral.as_slice()[8..16]);

    let foreign_descriptor = MappingDescriptor {
        source_id: 999,
        ..local_descriptor
    };
    let foreign_face_descriptor = MappingDescriptor {
        source_id: 999,
        ..face_descriptor
    };
    let foreign_parameters = pm_engine::HalideParameterSnapshot::new(
        6,
        pm_engine::AdjustParams::default(),
        [
            (SidecarKind::FaceMask, foreign_face_descriptor),
            (SidecarKind::LocalTone, foreign_descriptor),
        ],
    )
    .unwrap();
    let foreign_snapshot = RevisionSnapshot {
        params_revision: 6,
        generation: 6,
        ..portrait_snapshot
    };
    let foreign_error = engine
        .request_adjusted_frame(
            foreign_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            foreign_parameters,
        )
        .unwrap_err();
    assert!(foreign_error
        .to_string()
        .contains("does not exactly match the render revision snapshot"));

    let monochrome_snapshot = RevisionSnapshot {
        params_revision: 6,
        generation: 6,
        ..portrait_snapshot
    };
    let mut monochrome_adjustment = pm_engine::AdjustParams {
        saturation: -100.0,
        vibrance: 100.0,
        ..Default::default()
    };
    monochrome_adjustment.hsl[0] = [100.0, 100.0, 100.0];
    let monochrome_parameters = pm_engine::HalideParameterSnapshot::new(
        6,
        monochrome_adjustment,
        [
            (SidecarKind::FaceMask, face_descriptor),
            (SidecarKind::LocalTone, local_descriptor),
        ],
    )
    .unwrap();
    let monochrome = engine
        .request_adjusted_frame(
            monochrome_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            monochrome_parameters,
        )
        .unwrap();
    for pixel in monochrome.as_slice().chunks_exact(4) {
        assert!(pixel[0].abs_diff(pixel[1]) <= 1, "pixel={pixel:?}");
        assert!(pixel[1].abs_diff(pixel[2]) <= 1, "pixel={pixel:?}");
        assert_eq!(pixel[3], 255);
    }

    let fallback_engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let fallback_snapshot = snapshot(447, 1);
    let fallback_source = pm_engine::DecodedImage {
        width: 4,
        height: 1,
        pixels_f16: source_bytes,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "raw-without-as-shot-metadata".into(),
        exif: pm_engine::ExifInfo::default(),
    };
    fallback_engine
        .load_decoded_source(&fallback_source, fallback_snapshot)
        .unwrap();
    let fallback_parameters =
        pm_engine::HalideParameterSnapshot::new(1, pm_engine::AdjustParams::default(), []).unwrap();
    let fallback_frame = fallback_engine
        .request_adjusted_frame(
            fallback_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            fallback_parameters,
        )
        .unwrap();
    let explicit_d65_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..fallback_snapshot
    };
    let explicit_d65_parameters = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams {
            kelvin: 6_500.0,
            ..Default::default()
        },
        [],
    )
    .unwrap();
    let explicit_d65_frame = fallback_engine
        .request_adjusted_frame(
            explicit_d65_snapshot,
            RenderExtent::preview(4, 1).unwrap(),
            explicit_d65_parameters,
        )
        .unwrap();
    assert_eq!(
        fallback_frame.as_slice(),
        explicit_d65_frame.as_slice(),
        "linear RAW without as-shot metadata must resolve the sentinel to D65"
    );
}

#[cfg(feature = "halide-aot")]
#[test]
fn ai_mask_auxiliary_does_not_block_or_change_adjusted_rendering() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let baseline = snapshot(448, 1);
    let source_descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 448, 1).unwrap();
    let source = SealedMemfd::create(
        "pm-u5-ai-mask-source",
        source_descriptor,
        &[
            0x00, 0x38, 0x00, 0x34, 0x00, 0x30, 0x00, 0x3c, 0x00, 0x34, 0x00, 0x38, 0x00, 0x30,
            0x00, 0x3c,
        ],
    )
    .unwrap();
    engine.load_source(source, baseline).unwrap();

    let baseline_parameters =
        pm_engine::HalideParameterSnapshot::new(1, pm_engine::AdjustParams::default(), []).unwrap();
    let before_mask = engine
        .request_adjusted_frame(
            baseline,
            RenderExtent::preview(2, 1).unwrap(),
            baseline_parameters,
        )
        .unwrap();

    let mask_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 1, 448, 9).unwrap();
    let mask = SealedMemfd::create("pm-u5-ai-mask-auxiliary", mask_descriptor, &[255, 0]).unwrap();
    engine
        .load_sidecar(SidecarKind::AiMask, mask, baseline.source_revision)
        .unwrap();

    let after_mask_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let after_mask_parameters =
        pm_engine::HalideParameterSnapshot::new(2, pm_engine::AdjustParams::default(), []).unwrap();
    let after_mask = engine
        .request_adjusted_frame(
            after_mask_snapshot,
            RenderExtent::preview(2, 1).unwrap(),
            after_mask_parameters,
        )
        .expect("an auxiliary AI mask must not become an implicit render dependency");
    assert_eq!(
        before_mask.as_slice(),
        after_mask.as_slice(),
        "AiMask is a LaMa transaction auxiliary and must not affect U5 composition"
    );

    let claimed_render_revision = RevisionSnapshot {
        ai_revision: 9,
        sidecars: SidecarRevisions {
            ai_mask: 9,
            ..SidecarRevisions::default()
        },
        params_revision: 3,
        generation: 3,
        ..baseline
    };
    let claimed_parameters =
        pm_engine::HalideParameterSnapshot::new(3, pm_engine::AdjustParams::default(), []).unwrap();
    let claimed_error = engine
        .request_adjusted_frame(
            claimed_render_revision,
            RenderExtent::preview(2, 1).unwrap(),
            claimed_parameters,
        )
        .expect_err("AiMask must not prove a non-zero render AI revision");
    assert!(format!("{claimed_error:#}").contains("StaleRevision"));
    assert_eq!(
        engine.state().unwrap(),
        pm_render_contract::RendererState::Ready
    );
}

#[cfg(feature = "halide-aot")]
#[test]
fn worker_rejected_adjusted_snapshot_can_retry_after_render_sidecar_load() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let baseline = snapshot(449, 1);
    let source_descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 449, 1).unwrap();
    let source = SealedMemfd::create(
        "pm-u5-rejected-render-source",
        source_descriptor,
        &[
            0x00, 0x38, 0x00, 0x34, 0x00, 0x30, 0x00, 0x3c, 0x00, 0x34, 0x00, 0x38, 0x00, 0x30,
            0x00, 0x3c,
        ],
    )
    .unwrap();
    engine.load_source(source, baseline).unwrap();
    let baseline_parameters =
        pm_engine::HalideParameterSnapshot::new(1, pm_engine::AdjustParams::default(), []).unwrap();
    engine
        .request_adjusted_frame(
            baseline,
            RenderExtent::preview(2, 1).unwrap(),
            baseline_parameters,
        )
        .unwrap();
    assert_eq!(engine.active_snapshot().unwrap(), Some(baseline));

    let subject_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 1, 449, 9).unwrap();
    let candidate = RevisionSnapshot {
        ai_revision: 9,
        sidecars: SidecarRevisions {
            subject_mask: 9,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let rejected_parameters = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams::default(),
        [(SidecarKind::SubjectMask, subject_descriptor)],
    )
    .unwrap();
    let error = engine
        .request_adjusted_frame(
            candidate,
            RenderExtent::preview(2, 1).unwrap(),
            rejected_parameters,
        )
        .expect_err("missing render sidecar must be rejected by the worker");
    assert!(format!("{error:#}").contains("StaleRevision"));
    assert_eq!(engine.active_snapshot().unwrap(), Some(baseline));
    assert_eq!(
        engine.state().unwrap(),
        pm_render_contract::RendererState::Ready
    );
    let statistics = engine
        .source_rgb_statistics(
            baseline,
            SourceRgbStatisticsRegion::SourceRoi {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
        )
        .expect("source-only statistics must ignore a rejected render generation");
    assert_rgb_close(statistics, [0.214_041_14, 0.050_876_09, 0.014_349_875], 1);

    let subject = SealedMemfd::create(
        "pm-u5-rejected-render-subject",
        subject_descriptor,
        &[255, 0],
    )
    .unwrap();
    engine
        .load_sidecar(SidecarKind::SubjectMask, subject, baseline.source_revision)
        .unwrap();
    let retry_parameters = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams::default(),
        [(SidecarKind::SubjectMask, subject_descriptor)],
    )
    .unwrap();
    engine
        .request_adjusted_frame(
            candidate,
            RenderExtent::preview(2, 1).unwrap(),
            retry_parameters,
        )
        .expect("the exact corrected snapshot must publish after its sidecar is loaded");
    assert_eq!(engine.active_snapshot().unwrap(), Some(candidate));
}

#[cfg(feature = "halide-aot")]
fn f16_source(
    name: &str,
    source_id: u64,
    source_revision: u64,
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
) -> SealedMemfd {
    assert_eq!(pixels.len(), (width * height) as usize);
    let descriptor = MappingDescriptor::tight(
        MappingRole::Source,
        ElementType::F16,
        width,
        height,
        4,
        source_id,
        source_revision,
    )
    .unwrap();
    let mut bytes = Vec::with_capacity(descriptor.byte_len_usize().unwrap());
    for pixel in pixels {
        for value in pixel {
            bytes.extend_from_slice(&half::f16::from_f32(*value).to_bits().to_le_bytes());
        }
    }
    SealedMemfd::create(name, descriptor, &bytes).unwrap()
}

#[cfg(feature = "halide-aot")]
fn assert_rgb_close(actual: SourceRgbStatistics, expected: [f32; 3], samples: u32) {
    assert_eq!(actual.samples, samples);
    for (actual, expected) in actual.rgb.into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-4,
            "RGB statistic differs: actual={actual} expected={expected}"
        );
    }
}

#[cfg(feature = "halide-aot")]
#[test]
fn source_rgb_statistics_are_linear_roi_bounded_and_revision_qualified() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let source = f16_source(
        "pm-source-rgb-statistics",
        612,
        4,
        2,
        2,
        &[
            [0.1, 0.2, 0.3, 1.0],
            [0.2, 0.4, 0.6, 1.0],
            [0.3, 0.6, 0.9, 1.0],
            [0.4, 0.8, 0.5, 1.0],
        ],
    );
    let descriptor = source.descriptor();
    client
        .send(1, &load_source(descriptor), &[source.as_fd()])
        .unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Ack {
            acked_request_id: 1
        }
    );

    client
        .send(
            2,
            &Message::GetSourceRgbStatistics {
                source_id: 612,
                source_revision: 4,
                source_analysis_revision: 1,
                region: SourceRgbStatisticsRegion::SourceRoi {
                    x: 1,
                    y: 0,
                    width: 1,
                    height: 1,
                },
            },
            &[],
        )
        .unwrap();
    match client.recv().unwrap().message {
        Message::SourceRgbStatistics { statistics, .. } => {
            assert_rgb_close(statistics, [0.2, 0.4, 0.6], 1)
        }
        other => panic!("unexpected source RGB statistics response: {other:?}"),
    }

    client
        .send(
            3,
            &Message::GetSourceRgbStatistics {
                source_id: 612,
                source_revision: 4,
                source_analysis_revision: 1,
                region: SourceRgbStatisticsRegion::WholeSourceAnalysis,
            },
            &[],
        )
        .unwrap();
    match client.recv().unwrap().message {
        Message::SourceRgbStatistics { statistics, .. } => {
            assert_rgb_close(statistics, [0.25, 0.5, 0.575], 4)
        }
        other => panic!("unexpected auto-WB statistics response: {other:?}"),
    }

    client
        .send(
            4,
            &Message::GetSourceRgbStatistics {
                source_id: 612,
                source_revision: 4,
                source_analysis_revision: 2,
                region: SourceRgbStatisticsRegion::WholeSourceAnalysis,
            },
            &[],
        )
        .unwrap();
    match client.recv().unwrap().message {
        Message::Error { code, .. } => assert_eq!(code, ErrorCode::StaleRevision),
        other => panic!("stale analysis request was not rejected: {other:?}"),
    }

    client
        .send(
            5,
            &Message::GetSourceRgbStatistics {
                source_id: 612,
                source_revision: 3,
                source_analysis_revision: 1,
                region: SourceRgbStatisticsRegion::SourceRoi {
                    x: 0,
                    y: 0,
                    width: 2,
                    height: 2,
                },
            },
            &[],
        )
        .unwrap();
    match client.recv().unwrap().message {
        Message::Error { code, .. } => assert_eq!(code, ErrorCode::StaleRevision),
        other => panic!("stale statistics request was not rejected: {other:?}"),
    }

    client.send(6, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn whole_source_rgb_statistics_reject_all_extremes_as_bad_message() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let source = f16_source(
        "pm-source-rgb-statistics-extremes",
        614,
        1,
        2,
        1,
        &[[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
    );
    let descriptor = source.descriptor();
    client
        .send(1, &load_source(descriptor), &[source.as_fd()])
        .unwrap();
    assert_eq!(
        client.recv().unwrap().message,
        Message::Ack {
            acked_request_id: 1
        }
    );

    client
        .send(
            2,
            &Message::GetSourceRgbStatistics {
                source_id: 614,
                source_revision: 1,
                source_analysis_revision: 1,
                region: SourceRgbStatisticsRegion::WholeSourceAnalysis,
            },
            &[],
        )
        .unwrap();
    match client.recv().unwrap().message {
        Message::Error {
            code,
            retryable,
            detail,
        } => {
            assert_eq!(code, ErrorCode::BadMessage);
            assert!(!retryable);
            assert!(detail.contains("empty"));
        }
        other => panic!("all-extremes statistics were not rejected: {other:?}"),
    }

    client.send(3, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn halide_client_replays_source_before_retrying_rgb_statistics() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let mut client = pm_engine::HalideClient::spawn(worker).unwrap();
    let active = snapshot(613, 5);
    let source = f16_source(
        "pm-source-rgb-statistics-restart",
        613,
        5,
        1,
        1,
        &[[0.25, 0.5, 0.75, 1.0]],
    );
    client
        .load_source(
            source,
            active,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();
    let old_pid = client.worker_pid();
    assert_eq!(unsafe { libc::kill(old_pid as i32, libc::SIGKILL) }, 0);
    let statistics = client
        .source_rgb_statistics(
            active.source_analysis_revision,
            SourceRgbStatisticsRegion::SourceRoi {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
        )
        .unwrap();
    assert_rgb_close(statistics, [0.25, 0.5, 0.75], 1);
    assert_ne!(client.worker_pid(), old_pid);
}

#[cfg(feature = "halide-aot")]
#[test]
fn invalid_adjusted_parameters_do_not_restart_a_healthy_worker() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let mut client = pm_engine::HalideClient::spawn(worker).unwrap();
    let baseline = snapshot(447, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 447, 1).unwrap();
    let source = SealedMemfd::create(
        "pm-u5-invalid-parameter-source",
        descriptor,
        &[0x00, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3c],
    )
    .unwrap();
    client
        .load_source(
            source,
            baseline,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();
    let worker_pid = client.worker_pid();
    let mut invalid = RenderParameterBlock::default();
    invalid.set(0, f32::NAN);
    let error = client
        .request_adjusted_frame(baseline, RenderExtent::preview(1, 1).unwrap(), invalid)
        .unwrap_err();
    assert!(error.to_string().contains("non-finite"));
    assert_eq!(client.worker_pid(), worker_pid);
    assert_eq!(client.state(), pm_render_contract::RendererState::Ready);
    assert_eq!(client.health().unwrap().0, WireWorkerState::Ready);
}

#[cfg(feature = "halide-aot")]
#[test]
fn u6_inpaint_bundle_is_source_relative_confined_and_tile_deterministic() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let baseline = snapshot(451, 1);
    let source_descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 8, 1, 4, 451, 1).unwrap();
    let mut source_bytes = Vec::with_capacity(source_descriptor.byte_len as usize);
    for value in [
        0x3000u16, 0x3200, 0x3400, 0x3600, 0x3800, 0x3900, 0x3a00, 0x3b00,
    ] {
        for channel in [value, value, value, 0x3c00] {
            source_bytes.extend_from_slice(&channel.to_le_bytes());
        }
    }
    engine
        .load_source_with_contract(
            SealedMemfd::create("pm-u6-inpaint-source", source_descriptor, &source_bytes).unwrap(),
            baseline,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();
    let neutral = pm_engine::HalideParameterSnapshot::new(
        baseline.params_revision,
        pm_engine::AdjustParams::default(),
        [],
    )
    .unwrap();
    let before = engine
        .request_adjusted_frame(baseline, RenderExtent::preview(8, 1).unwrap(), neutral)
        .unwrap();

    let patch = [
        255, 0, 0, 255, // opaque replacement at source x=2
        0, 255, 0, 0, // transparent pixel at source x=3
        0, 0, 255, 255, // opaque replacement at source x=4
    ];
    let bundle = build_inpaint_bundle(
        8,
        1,
        baseline.source_revision,
        &[InpaintBundlePatch {
            source_rect: [2, 0, 3, 1],
            rgba: &patch,
        }],
    )
    .unwrap();
    let inpaint_descriptor = bundle.mapping_descriptor(451, 7).unwrap();
    engine
        .load_sidecar(
            SidecarKind::Inpaint,
            SealedMemfd::create("pm-u6-inpaint-bundle", inpaint_descriptor, &bundle.bytes).unwrap(),
            baseline.source_revision,
        )
        .unwrap();
    let active = RevisionSnapshot {
        ai_revision: 7,
        sidecars: SidecarRevisions {
            inpaint: 7,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let active_parameters = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams {
            blemish: 100.0,
            ..Default::default()
        },
        [(SidecarKind::Inpaint, inpaint_descriptor)],
    )
    .unwrap();
    let after = engine
        .request_adjusted_frame(
            active,
            RenderExtent::preview(8, 1).unwrap(),
            active_parameters,
        )
        .unwrap();
    for x in [0usize, 1, 3, 5, 6, 7] {
        assert_eq!(
            &after.as_slice()[x * 4..x * 4 + 4],
            &before.as_slice()[x * 4..x * 4 + 4],
            "ROI exterior and transparent pixels must remain byte-identical at x={x}"
        );
    }
    assert_ne!(&after.as_slice()[8..12], &before.as_slice()[8..12]);
    assert_ne!(&after.as_slice()[16..20], &before.as_slice()[16..20]);
    assert!(after.as_slice()[8] > after.as_slice()[9]);
    assert!(after.as_slice()[18] > after.as_slice()[16]);

    let whole_snapshot = RevisionSnapshot {
        params_revision: 3,
        generation: 3,
        ..active
    };
    let whole = engine
        .request_adjusted_export_region(
            whole_snapshot,
            RenderRegion::export_tile(RenderExtent::preview(8, 1).unwrap(), 0, 0, 8, 1, 0).unwrap(),
            pm_engine::HalideParameterSnapshot::new(
                3,
                pm_engine::AdjustParams {
            blemish: 100.0,
            ..Default::default()
        },
                [(SidecarKind::Inpaint, inpaint_descriptor)],
            )
            .unwrap(),
        )
        .unwrap();
    let left_snapshot = RevisionSnapshot {
        params_revision: 4,
        generation: 4,
        ..active
    };
    let left = engine
        .request_adjusted_export_region(
            left_snapshot,
            RenderRegion::export_tile(RenderExtent::preview(4, 1).unwrap(), 0, 0, 8, 1, 0).unwrap(),
            pm_engine::HalideParameterSnapshot::new(
                4,
                pm_engine::AdjustParams {
            blemish: 100.0,
            ..Default::default()
        },
                [(SidecarKind::Inpaint, inpaint_descriptor)],
            )
            .unwrap(),
        )
        .unwrap();
    let right_snapshot = RevisionSnapshot {
        params_revision: 5,
        generation: 5,
        ..active
    };
    let right = engine
        .request_adjusted_export_region(
            right_snapshot,
            RenderRegion::export_tile(RenderExtent::preview(4, 1).unwrap(), 4, 0, 8, 1, 0).unwrap(),
            pm_engine::HalideParameterSnapshot::new(
                5,
                pm_engine::AdjustParams {
            blemish: 100.0,
            ..Default::default()
        },
                [(SidecarKind::Inpaint, inpaint_descriptor)],
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(left.as_slice(), &whole.as_slice()[..16]);
    assert_eq!(right.as_slice(), &whole.as_slice()[16..]);

    let mut malformed_bytes = bundle.bytes.clone();
    malformed_bytes[0] ^= 0xff;
    let malformed_descriptor = MappingDescriptor {
        revision: 8,
        ..inpaint_descriptor
    };
    let malformed_error = engine
        .load_sidecar(
            SidecarKind::Inpaint,
            SealedMemfd::create(
                "pm-u6-inpaint-malformed",
                malformed_descriptor,
                &malformed_bytes,
            )
            .unwrap(),
            baseline.source_revision,
        )
        .expect_err("malformed inpaint bundle must fail before publication");
    assert!(format!("{malformed_error:#}").contains("inpaint bundle"));
    let preserved_snapshot = RevisionSnapshot {
        params_revision: 6,
        generation: 6,
        ..active
    };
    let preserved = engine
        .request_adjusted_frame(
            preserved_snapshot,
            RenderExtent::preview(8, 1).unwrap(),
            pm_engine::HalideParameterSnapshot::new(
                6,
                pm_engine::AdjustParams {
                    blemish: 100.0,
                    ..Default::default()
                },
                [(SidecarKind::Inpaint, inpaint_descriptor)],
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(preserved.as_slice(), after.as_slice());

    let replacement_source_descriptor = MappingDescriptor {
        revision: 2,
        ..source_descriptor
    };
    let replacement_snapshot = snapshot(451, 2);
    engine
        .load_source_with_contract(
            SealedMemfd::create(
                "pm-u6-inpaint-replacement-source",
                replacement_source_descriptor,
                &source_bytes,
            )
            .unwrap(),
            replacement_snapshot,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();
    let relabeled_descriptor = MappingDescriptor {
        revision: 9,
        ..inpaint_descriptor
    };
    let stale_error = engine
        .load_sidecar(
            SidecarKind::Inpaint,
            SealedMemfd::create(
                "pm-u6-inpaint-stale-relabel",
                relabeled_descriptor,
                &bundle.bytes,
            )
            .unwrap(),
            replacement_snapshot.source_revision,
        )
        .expect_err("an old bundle cannot be relabeled for a same-size source revision");
    let stale_detail = format!("{stale_error:#}");
    assert!(
        stale_detail.contains("source") && stale_detail.contains("revision"),
        "unexpected stale-bundle rejection: {stale_detail}"
    );
}

#[cfg(feature = "halide-aot")]
#[test]
fn u4_engine_tiles_match_whole_canvas_through_ipc_and_native_bridge() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let baseline = snapshot(445, 1);
    let source_descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 8, 4, 4, 445, 1).unwrap();
    let reds = [
        0x0000u16, 0x3000, 0x3400, 0x3600, 0x3800, 0x3900, 0x3a00, 0x3b00,
    ];
    let greens = [0x0000u16, 0x3400, 0x3800, 0x3a00];
    let mut source_bytes = Vec::with_capacity(source_descriptor.byte_len as usize);
    for green in greens {
        for red in reds {
            for value in [red, green, 0x3400, 0x3c00] {
                source_bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    let source =
        SealedMemfd::create("pm-u4-tile-source", source_descriptor, &source_bytes).unwrap();
    engine
        .load_source_with_contract(
            source,
            baseline,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();
    let identity = engine
        .request_frame(baseline, RenderExtent::preview(8, 4).unwrap())
        .unwrap();

    let geometry_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 3, 1, 4, 445, 2).unwrap();
    let anchors = [
        1.0f32, 1.0, 2.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0, 2.0, 7.0, 2.0,
    ];
    let geometry_bytes = anchors
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    engine
        .load_sidecar(
            SidecarKind::Geometry,
            SealedMemfd::create("pm-u4-tile-geometry", geometry_descriptor, &geometry_bytes)
                .unwrap(),
            baseline.source_revision,
        )
        .unwrap();
    let whole_snapshot = RevisionSnapshot {
        geometry_revision: 2,
        sidecars: SidecarRevisions {
            geometry: 2,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let whole = engine
        .request_frame(whole_snapshot, RenderExtent::preview(8, 4).unwrap())
        .unwrap();
    assert_ne!(
        identity.as_slice(),
        whole.as_slice(),
        "test warp must be non-identity"
    );

    let left_snapshot = RevisionSnapshot {
        params_revision: 3,
        generation: 3,
        ..whole_snapshot
    };
    let left = engine
        .request_export_region(
            left_snapshot,
            RenderRegion::export_tile(RenderExtent::preview(4, 4).unwrap(), 0, 0, 8, 4, 1).unwrap(),
        )
        .unwrap();
    let right_snapshot = RevisionSnapshot {
        params_revision: 4,
        generation: 4,
        ..whole_snapshot
    };
    let right = engine
        .request_export_region(
            right_snapshot,
            RenderRegion::export_tile(RenderExtent::preview(4, 4).unwrap(), 4, 0, 8, 4, 1).unwrap(),
        )
        .unwrap();

    for row in 0..4usize {
        let whole_row = &whole.as_slice()[row * 8 * 4..(row + 1) * 8 * 4];
        assert_eq!(
            left.as_slice()[row * 4 * 4..(row + 1) * 4 * 4],
            whole_row[..16]
        );
        assert_eq!(
            right.as_slice()[row * 4 * 4..(row + 1) * 4 * 4],
            whole_row[16..]
        );
    }
}

#[cfg(feature = "halide-aot")]
fn ai_transaction(
    model: TensorModel,
    request_id: u64,
    tensor_revision: u64,
    ai_revision: u64,
) -> AiTransaction {
    AiTransaction {
        model,
        request_id,
        source_id: 500,
        source_revision: 2,
        source_analysis_revision: 1,
        tensor_revision,
        ai_revision,
        auxiliary_revision: 77,
        transform: AiTransform {
            identity: request_id + 100,
            output_width: 2,
            output_height: 1,
            source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
    }
}

#[cfg(feature = "halide-aot")]
fn load_ai_source(client: &ProtocolSocket, request_id: u64) {
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 500, 2).unwrap();
    let mut bytes = Vec::new();
    for bits in [0x3c00u16, 0, 0, 0x3c00, 0, 0, 0x3c00, 0x3c00] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let source = SealedMemfd::create("pm-ai-source", descriptor, &bytes).unwrap();
    client
        .send(request_id, &load_source(descriptor), &[source.as_fd()])
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let mask_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 1, 500, 77).unwrap();
    let mask = SealedMemfd::create("pm-ai-mask", mask_descriptor, &[255, 0]).unwrap();
    client
        .send(
            request_id + 1,
            &Message::LoadSidecar {
                kind: SidecarKind::AiMask,
                source_revision: 2,
                descriptor: mask_descriptor,
            },
            &[mask.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));
}

#[cfg(feature = "halide-aot")]
fn output_bundle(
    transaction: &AiTransaction,
    shape: Vec<u32>,
    values: &[f32],
) -> SealedTensorBundle {
    output_bundle_slots(transaction, &[(shape, values)])
}

#[cfg(feature = "halide-aot")]
fn output_bundle_slots(
    transaction: &AiTransaction,
    outputs: &[(Vec<u32>, &[f32])],
) -> SealedTensorBundle {
    let mut payload = Vec::new();
    let mut slots = Vec::new();
    for (slot, (shape, values)) in outputs.iter().enumerate() {
        let offset = (payload.len() as u64).div_ceil(TENSOR_ALIGNMENT) * TENSOR_ALIGNMENT;
        payload.resize(offset as usize, 0);
        for value in *values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        slots.push(TensorSlotDescriptor {
            model: transaction.model,
            direction: TensorDirection::Output,
            request_id: transaction.request_id,
            slot: slot as u16,
            element_type: ElementType::F32,
            rank: shape.len() as u8,
            shape: shape.clone(),
            offset,
            length: (values.len() * 4) as u64,
            source_id: transaction.source_id,
            source_revision: transaction.source_revision,
            revision: transaction.tensor_revision,
        });
    }
    let descriptor = TensorBundleDescriptor {
        byte_len: payload.len() as u64,
        source_id: transaction.source_id,
        source_revision: transaction.source_revision,
        revision: transaction.tensor_revision,
        slots,
    };
    SealedTensorBundle::create("pm-ai-output", descriptor, &payload).unwrap()
}

#[cfg(feature = "halide-aot")]
fn prepare(client: &ProtocolSocket, transaction: &AiTransaction) -> ReadOnlyTensorBundle {
    client
        .send(
            transaction.request_id,
            &Message::PrepareAiInput {
                transaction: transaction.clone(),
            },
            &[],
        )
        .unwrap();
    let mut packet = client.recv().unwrap();
    let descriptor = match packet.message {
        Message::AiInputPrepared {
            transaction: ref returned,
            ref descriptor,
        } if returned == transaction => descriptor.clone(),
        ref other => panic!("expected prepared AI input, got {other:?}"),
    };
    ReadOnlyTensorBundle::from_received(packet.fds.remove(0), descriptor).unwrap()
}

#[cfg(feature = "halide-aot")]
fn as_f32(bytes: &[u8]) -> &[f32] {
    assert!((bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()));
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) }
}

#[cfg(feature = "halide-aot")]
#[test]
fn ai_prepare_has_exact_detection_parser_and_lama_shapes_ranges_and_padding() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(10)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    load_ai_source(&client, 1);

    for transaction in [
        ai_transaction(TensorModel::Scrfd, 20, 1, 1),
        ai_transaction(TensorModel::FaceParser, 21, 2, 2),
        ai_transaction(TensorModel::Lama, 22, 3, 3),
    ] {
        let prepared = prepare(&client, &transaction);
        let slots = &prepared.descriptor().slots;
        let (width, height) = transaction.model.input_extent();
        assert_eq!(slots[0].shape, vec![1, 3, height, width]);
        assert_eq!(slots.len(), transaction.model.input_slots() as usize);
        let values = as_f32(prepared.as_slice());
        assert!(values.iter().all(|value| value.is_finite()));
        match transaction.model {
            TensorModel::Scrfd => {
                assert_eq!(
                    values[0], 0.0,
                    "SCRFD top letterbox must be normalized zero"
                );
                assert!(values.iter().all(|value| (-1.0..=1.0).contains(value)));
            }
            TensorModel::FaceParser => {
                assert!(values.iter().all(|value| (-3.0..=3.0).contains(value)));
            }
            TensorModel::Lama => {
                let mask_offset = slots[1].offset as usize / 4;
                assert!(values[..mask_offset]
                    .iter()
                    .all(|value| (0.0..=1.0).contains(value)));
                assert!(values[mask_offset..].contains(&1.0));
                assert!(values[mask_offset..].contains(&0.0));
            }
            _ => unreachable!(),
        }
        client
            .send(
                transaction.request_id,
                &Message::CancelAiTransaction {
                    transaction: transaction.clone(),
                    reason: pm_render_contract::AiDiscardReason::Superseded,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            client.recv().unwrap().message,
            Message::AiTransactionDiscarded { .. }
        ));
        client
            .send(
                transaction.request_id,
                &Message::PrepareAiInput {
                    transaction: transaction.clone(),
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            client.recv().unwrap().message,
            Message::Error {
                code: ErrorCode::DuplicateRequest,
                ..
            }
        ));
    }
    client.send(90, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn ai_outputs_postprocess_to_typed_artifacts_and_reject_wrong_identity() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(15)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    load_ai_source(&client, 1);

    let source_snapshot = snapshot(500, 2);
    client
        .send(
            15,
            &Message::Render {
                snapshot: source_snapshot,
                region: RenderRegion::preview(RenderExtent::preview(2, 1).unwrap()),
                purpose: pm_render_contract::RenderPurpose::Preview,
            },
            &[],
        )
        .unwrap();
    let mut source_frame = client.recv().unwrap();
    let source_descriptor = match source_frame.message {
        Message::Frame { descriptor, .. } => descriptor,
        other => panic!("expected source-cache frame, got {other:?}"),
    };
    let source_frame =
        ReadOnlyMapping::from_received(source_frame.fds.remove(0), source_descriptor).unwrap();
    assert_eq!(
        source_frame.as_slice(),
        &[255, 0, 0, 255, 0, 0, 255, 255],
        "source cache must preserve packed RGBA pixel order"
    );

    let detection = ai_transaction(TensorModel::Scrfd, 30, 4, 10);
    drop(prepare(&client, &detection));
    let mut scores8 = vec![0.0f32; 12_800];
    scores8[0] = 0.9;
    scores8[1] = 0.8;
    let scores16 = vec![0.0f32; 3_200];
    let scores32 = vec![0.0f32; 800];
    let mut boxes8 = vec![0.0f32; 12_800 * 4];
    boxes8[..8].fill(1.0);
    let boxes16 = vec![0.0f32; 3_200 * 4];
    let boxes32 = vec![0.0f32; 800 * 4];
    let keypoints8 = vec![0.0f32; 12_800 * 10];
    let keypoints16 = vec![0.0f32; 3_200 * 10];
    let keypoints32 = vec![0.0f32; 800 * 10];
    let detection_output = output_bundle_slots(
        &detection,
        &[
            (vec![1, 12_800, 1], &scores8),
            (vec![1, 3_200, 1], &scores16),
            (vec![1, 800, 1], &scores32),
            (vec![1, 12_800, 4], &boxes8),
            (vec![1, 3_200, 4], &boxes16),
            (vec![1, 800, 4], &boxes32),
            (vec![1, 12_800, 10], &keypoints8),
            (vec![1, 3_200, 10], &keypoints16),
            (vec![1, 800, 10], &keypoints32),
        ],
    );
    let mut wrong = detection.clone();
    wrong.transform.identity += 1;
    client
        .send(
            detection.request_id,
            &Message::PostprocessAiOutput {
                transaction: wrong,
                descriptor: detection_output.descriptor().clone(),
            },
            &[detection_output.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));
    client
        .send(
            detection.request_id,
            &Message::PostprocessAiOutput {
                transaction: detection.clone(),
                descriptor: detection_output.descriptor().clone(),
            },
            &[detection_output.as_fd()],
        )
        .unwrap();
    let mut packet = client.recv().unwrap();
    let descriptor = match packet.message {
        Message::AiArtifact { descriptor } => descriptor,
        other => panic!("expected detection artifact, got {other:?}"),
    };
    assert_eq!(descriptor.kind, AiArtifactKind::DetectionTensors);
    assert_eq!(descriptor.transaction.ai_revision, 10);
    let tensor_descriptor = match &descriptor.payload {
        AiArtifactPayloadDescriptor::Tensor { bundle } => bundle.clone(),
        other => panic!("expected tensor artifact, got {other:?}"),
    };
    assert_eq!(tensor_descriptor.slots.len(), 9);
    assert_eq!(tensor_descriptor.slots[0].shape, vec![1, 12_800, 1]);
    assert_eq!(tensor_descriptor.slots[8].shape, vec![1, 800, 10]);
    assert_eq!(tensor_descriptor.slots[8].slot, 8);
    let artifact =
        ReadOnlyTensorBundle::from_received(packet.fds.remove(0), tensor_descriptor).unwrap();
    let faces = pm_ai::scrfd::decode_halide_artifact(
        pm_engine::HalideAiArtifact {
            descriptor,
            payload: pm_engine::HalideAiArtifactPayload::Tensor(artifact),
        },
        pm_ai::scrfd::ScrfdDecodeGeometry {
            prepared_width: 640,
            prepared_height: 640,
            source_width: 640,
            source_height: 640,
            source_from_prepared: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
    )
    .unwrap();
    assert_eq!(
        faces.len(),
        1,
        "overlapping anchors must collapse through NMS"
    );
    assert!((faces[0].score - 0.9).abs() < f32::EPSILON);
    assert_eq!(faces[0].bbox, [0.0, 0.0, 8.0, 8.0]);

    let parser = ai_transaction(TensorModel::FaceParser, 31, 5, 11);
    drop(prepare(&client, &parser));
    let pixels = 512usize * 512;
    let mut logits = vec![0.0f32; pixels * 2];
    logits[pixels..].fill(1.0);
    let parser_output = output_bundle(&parser, vec![1, 2, 512, 512], &logits);
    client
        .send(
            parser.request_id,
            &Message::PostprocessAiOutput {
                transaction: parser.clone(),
                descriptor: parser_output.descriptor().clone(),
            },
            &[parser_output.as_fd()],
        )
        .unwrap();
    let mut packet = client.recv().unwrap();
    let descriptor = match packet.message {
        Message::AiArtifact { descriptor } => descriptor,
        other => panic!("expected parser artifact, got {other:?}"),
    };
    assert_eq!(descriptor.kind, AiArtifactKind::FaceSemanticMask);
    let mapping = match descriptor.payload {
        AiArtifactPayloadDescriptor::Mapping { mapping } => mapping,
        other => panic!("expected mapping artifact, got {other:?}"),
    };
    let artifact = ReadOnlyMapping::from_received(packet.fds.remove(0), mapping).unwrap();
    assert!(artifact
        .as_slice()
        .chunks_exact(4)
        .all(|pixel| pixel == [255, 0, 0, 0]));

    let body = ai_transaction(TensorModel::BodyParser, 33, 7, 12);
    drop(prepare(&client, &body));
    let mut logits = vec![0.0f32; pixels * 16];
    logits[pixels * 12..pixels * 13].fill(1.0);
    let body_output = output_bundle(&body, vec![1, 16, 512, 512], &logits);
    client
        .send(
            body.request_id,
            &Message::PostprocessAiOutput {
                transaction: body.clone(),
                descriptor: body_output.descriptor().clone(),
            },
            &[body_output.as_fd()],
        )
        .unwrap();
    let mut packet = client.recv().unwrap();
    let descriptor = match packet.message {
        Message::AiArtifact { descriptor } => descriptor,
        other => panic!("expected body artifact, got {other:?}"),
    };
    assert_eq!(descriptor.kind, AiArtifactKind::BodySkinMask);
    let mapping = match descriptor.payload {
        AiArtifactPayloadDescriptor::Mapping { mapping } => mapping,
        other => panic!("expected mapping artifact, got {other:?}"),
    };
    assert_eq!((mapping.width, mapping.height), (2, 1));
    let artifact = ReadOnlyMapping::from_received(packet.fds.remove(0), mapping).unwrap();
    assert_eq!(artifact.as_slice(), &[255, 255]);

    let lama = ai_transaction(TensorModel::Lama, 32, 8, 13);
    drop(prepare(&client, &lama));
    let mut prediction = vec![0.0f32; 3 * 512 * 512];
    prediction[..512 * 512].fill(-20.0);
    prediction[512 * 512..2 * 512 * 512].fill(128.4);
    prediction[2 * 512 * 512..].fill(300.0);
    let lama_output = output_bundle(&lama, vec![1, 3, 512, 512], &prediction);
    client
        .send(
            lama.request_id,
            &Message::PostprocessAiOutput {
                transaction: lama.clone(),
                descriptor: lama_output.descriptor().clone(),
            },
            &[lama_output.as_fd()],
        )
        .unwrap();
    let mut packet = client.recv().unwrap();
    let descriptor = match packet.message {
        Message::AiArtifact { descriptor } => descriptor,
        other => panic!("expected LaMa artifact, got {other:?}"),
    };
    assert_eq!(descriptor.kind, AiArtifactKind::InpaintPatch);
    let mapping = match descriptor.payload {
        AiArtifactPayloadDescriptor::Mapping { mapping } => mapping,
        other => panic!("expected mapping artifact, got {other:?}"),
    };
    assert_eq!(mapping.revision, 13);
    let artifact = ReadOnlyMapping::from_received(packet.fds.remove(0), mapping).unwrap();
    assert!(
        artifact.as_slice()[1] < artifact.as_slice()[2],
        "byte-domain 128.4 green must remain below clamped 255 blue"
    );
    assert_eq!(
        &artifact.as_slice()[4..8],
        &[0, 0, 255, 0],
        "outside-mask source pixel must be immutable"
    );

    client.send(90, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn newer_ai_revision_supersedes_older_transactions_in_both_completion_orders() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(15)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    load_ai_source(&client, 1);

    let old_first = ai_transaction(TensorModel::Scrfd, 40, 20, 20);
    let new_second = ai_transaction(TensorModel::Scrfd, 41, 21, 21);
    drop(prepare(&client, &old_first));
    drop(prepare(&client, &new_second));
    let old_output = output_bundle(&old_first, vec![1, 1, 1, 1], &[1.0]);
    client
        .send(
            old_first.request_id,
            &Message::PostprocessAiOutput {
                transaction: old_first,
                descriptor: old_output.descriptor().clone(),
            },
            &[old_output.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));
    let new_output = output_bundle(&new_second, vec![1, 1, 1, 1], &[2.0]);
    client
        .send(
            new_second.request_id,
            &Message::PostprocessAiOutput {
                transaction: new_second,
                descriptor: new_output.descriptor().clone(),
            },
            &[new_output.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::AiArtifact { .. }
    ));

    let old_second = ai_transaction(TensorModel::Landmark, 42, 22, 22);
    let new_first = ai_transaction(TensorModel::Landmark, 43, 23, 23);
    drop(prepare(&client, &old_second));
    drop(prepare(&client, &new_first));
    let new_output = output_bundle(&new_first, vec![1, 1, 1, 2], &[3.0, 4.0]);
    client
        .send(
            new_first.request_id,
            &Message::PostprocessAiOutput {
                transaction: new_first,
                descriptor: new_output.descriptor().clone(),
            },
            &[new_output.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::AiArtifact { .. }
    ));
    let old_output = output_bundle(&old_second, vec![1, 1, 1, 2], &[5.0, 6.0]);
    client
        .send(
            old_second.request_id,
            &Message::PostprocessAiOutput {
                transaction: old_second,
                descriptor: old_output.descriptor().clone(),
            },
            &[old_output.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    let same_revision = (0..8)
        .map(|index| ai_transaction(TensorModel::Pose, 50 + index, 30 + index, 24))
        .collect::<Vec<_>>();
    for transaction in &same_revision {
        drop(prepare(&client, transaction));
    }
    let overflow = ai_transaction(TensorModel::Pose, 58, 38, 24);
    client
        .send(
            overflow.request_id,
            &Message::PrepareAiInput {
                transaction: overflow,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::Capacity,
            ..
        }
    ));
    let released = same_revision[0].clone();
    client
        .send(
            released.request_id,
            &Message::CancelAiTransaction {
                transaction: released,
                reason: pm_render_contract::AiDiscardReason::Cancelled,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::AiTransactionDiscarded { .. }
    ));
    let replacement = ai_transaction(TensorModel::Pose, 59, 39, 24);
    drop(prepare(&client, &replacement));
    for transaction in same_revision
        .into_iter()
        .skip(1)
        .chain(std::iter::once(replacement))
    {
        client
            .send(
                transaction.request_id,
                &Message::CancelAiTransaction {
                    transaction,
                    reason: pm_render_contract::AiDiscardReason::Cancelled,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            client.recv().unwrap().message,
            Message::AiTransactionDiscarded { .. }
        ));
    }
    let stale_after_newest_cancel = ai_transaction(TensorModel::Scrfd, 60, 40, 23);
    client
        .send(
            stale_after_newest_cancel.request_id,
            &Message::PrepareAiInput {
                transaction: stale_after_newest_cancel,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    client.send(90, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn restarted_worker_rejects_an_old_in_flight_tensor_transaction() {
    let transaction = ai_transaction(TensorModel::Scrfd, 40, 7, 13);
    let old_output = output_bundle(&transaction, vec![1, 1, 1, 1], &[1.0]);
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(10)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    load_ai_source(&client, 1);
    drop(prepare(&client, &transaction));
    drop(client);
    assert!(worker_thread.join().unwrap().is_err());

    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(10)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    load_ai_source(&client, 50);
    client
        .send(
            transaction.request_id,
            &Message::PostprocessAiOutput {
                transaction,
                descriptor: old_output.descriptor().clone(),
            },
            &[old_output.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));
    client.send(90, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn lama_auxiliary_revision_and_layout_fail_with_distinct_error_codes() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(10)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    load_ai_source(&client, 1);

    let mut stale = ai_transaction(TensorModel::Lama, 70, 1, 1);
    stale.auxiliary_revision = 78;
    client
        .send(
            stale.request_id,
            &Message::PrepareAiInput { transaction: stale },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    let prepared_then_stale = ai_transaction(TensorModel::Lama, 73, 3, 3);
    drop(prepare(&client, &prepared_then_stale));

    let malformed =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F16, 2, 1, 1, 500, 78).unwrap();
    let malformed_mask = SealedMemfd::create("pm-ai-malformed-mask", malformed, &[0; 4]).unwrap();
    client
        .send(
            71,
            &Message::LoadSidecar {
                kind: SidecarKind::AiMask,
                source_revision: 2,
                descriptor: malformed,
            },
            &[malformed_mask.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Ack { .. }
    ));

    let stale_output = output_bundle(
        &prepared_then_stale,
        vec![1, 3, 512, 512],
        &vec![0.0; 3 * 512 * 512],
    );
    client
        .send(
            prepared_then_stale.request_id,
            &Message::PostprocessAiOutput {
                transaction: prepared_then_stale,
                descriptor: stale_output.descriptor().clone(),
            },
            &[stale_output.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    let mut wrong_layout = ai_transaction(TensorModel::Lama, 72, 4, 4);
    wrong_layout.auxiliary_revision = 78;
    client
        .send(
            wrong_layout.request_id,
            &Message::PrepareAiInput {
                transaction: wrong_layout,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::BadDescriptor,
            ..
        }
    ));

    client.send(90, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn ai_in_flight_table_is_bounded_and_stale_source_is_rejected() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(15)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    load_ai_source(&client, 1);

    let mut stale = ai_transaction(TensorModel::Landmark, 60, 30, 30);
    stale.source_revision += 1;
    client
        .send(
            stale.request_id,
            &Message::PrepareAiInput { transaction: stale },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

    let models = [
        TensorModel::Scrfd,
        TensorModel::Landmark,
        TensorModel::Pose,
        TensorModel::FaceParser,
        TensorModel::BodyParser,
        TensorModel::Lama,
        TensorModel::Scrfd,
        TensorModel::Pose,
    ];
    let transactions = models
        .into_iter()
        .enumerate()
        .map(|(index, model)| ai_transaction(model, 61 + index as u64, 31 + index as u64, 31))
        .collect::<Vec<_>>();
    for transaction in &transactions {
        drop(prepare(&client, transaction));
    }
    let overflow = ai_transaction(TensorModel::Landmark, 80, 50, 31);
    client
        .send(
            overflow.request_id,
            &Message::PrepareAiInput {
                transaction: overflow,
            },
            &[],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::Capacity,
            ..
        }
    ));
    for transaction in transactions {
        client
            .send(
                transaction.request_id,
                &Message::CancelAiTransaction {
                    transaction,
                    reason: pm_render_contract::AiDiscardReason::Cancelled,
                },
                &[],
            )
            .unwrap();
        assert!(matches!(
            client.recv().unwrap().message,
            Message::AiTransactionDiscarded { .. }
        ));
    }
    client.send(90, &Message::Shutdown, &[]).unwrap();
    client.recv().unwrap();
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn halide_client_restart_replays_source_but_not_ai_transaction() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let snapshot = snapshot(500, 2);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 500, 2).unwrap();
    let source = SealedMemfd::create("pm-ai-restart-source", descriptor, &[0; 16]).unwrap();
    engine.load_source(source, snapshot).unwrap();
    let curve_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 4, 1, 4, 500, 5).unwrap();
    let curve = SealedMemfd::create(
        "pm-u4-replay-curve",
        curve_descriptor,
        &vec![0; curve_descriptor.byte_len_usize().unwrap()],
    )
    .unwrap();
    engine
        .load_sidecar(SidecarKind::Curve, curve, snapshot.source_revision)
        .unwrap();
    let prepared = engine
        .prepare_ai_input(
            TensorModel::Scrfd,
            1,
            70,
            70,
            70,
            AiTransform {
                identity: 70,
                output_width: 2,
                output_height: 1,
                source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            },
        )
        .unwrap();
    let transaction = prepared.transaction;
    drop(prepared.bundle);
    let output = output_bundle(&transaction, vec![1, 1, 1, 1], &[1.0]);
    let pid = engine.worker_pid().unwrap();
    assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGKILL) }, 0);
    let health = engine.health().unwrap();
    assert_eq!(health.1, Some(500), "source must be replayed after restart");
    let ghost_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..snapshot
    };
    let ghost_error = engine
        .request_frame(ghost_snapshot, RenderExtent::preview(2, 1).unwrap())
        .expect_err("replayed curve must not match an omitted sidecar revision");
    assert!(ghost_error.to_string().contains("StaleRevision"));
    let replay_snapshot = RevisionSnapshot {
        curve_revision: 5,
        sidecars: SidecarRevisions {
            curve: 5,
            ..SidecarRevisions::default()
        },
        params_revision: 3,
        generation: 3,
        ..snapshot
    };
    engine
        .request_frame(replay_snapshot, RenderExtent::preview(2, 1).unwrap())
        .expect("durable curve sidecar must be replayed after restart");
    let error = engine
        .postprocess_ai_output(transaction, output)
        .err()
        .expect("old in-flight transaction must be rejected");
    assert!(error.to_string().contains("StaleRevision"));
}

#[cfg(feature = "halide-aot")]
struct FakeParserExecutor;

#[cfg(feature = "halide-aot")]
impl pm_ai::tensor_boundary::PreparedModelExecutor for FakeParserExecutor {
    fn model(&self) -> TensorModel {
        TensorModel::FaceParser
    }

    fn execute_prepared(
        &mut self,
        prepared: pm_engine::PreparedAiInput,
    ) -> anyhow::Result<SealedTensorBundle> {
        let transaction = prepared.transaction;
        let bundle = pm_ai::tensor_boundary::ModelTensorBundle::from_mapping(prepared.bundle);
        let input = bundle.nchw_f32(
            TensorModel::FaceParser,
            TensorDirection::Input,
            transaction.request_id,
            0,
        )?;
        anyhow::ensure!(input.shape() == [1, 3, 512, 512]);
        let pixels = 512usize * 512;
        let mut logits = vec![0.0f32; pixels * 2];
        logits[pixels..].fill(1.0);
        pm_ai::tensor_boundary::seal_f32_outputs(
            "pm-ai-end-to-end-fake",
            transaction.source_id,
            transaction.source_revision,
            transaction.tensor_revision,
            &[pm_ai::tensor_boundary::F32TensorOutput {
                model: TensorModel::FaceParser,
                request_id: transaction.request_id,
                slot: 0,
                shape: &[1, 2, 512, 512],
                values: &logits,
            }],
        )
    }
}

#[cfg(feature = "halide-aot")]
struct FailingParserExecutor;

#[cfg(feature = "halide-aot")]
impl pm_ai::tensor_boundary::PreparedModelExecutor for FailingParserExecutor {
    fn model(&self) -> TensorModel {
        TensorModel::FaceParser
    }

    fn execute_prepared(
        &mut self,
        _prepared: pm_engine::PreparedAiInput,
    ) -> anyhow::Result<SealedTensorBundle> {
        anyhow::bail!("intentional prepared executor failure")
    }
}

#[cfg(feature = "halide-aot")]
#[test]
fn engine_pm_ai_worker_transaction_is_callable_end_to_end() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let snapshot = snapshot(500, 2);
    let mut bytes = Vec::new();
    for bits in [0x3c00u16, 0, 0, 0x3c00, 0, 0, 0x3c00, 0x3c00] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let invalid = pm_engine::DecodedImage {
        width: 2,
        height: 1,
        pixels_f16: Vec::new(),
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: pm_engine::ExifInfo::default(),
    };
    assert!(engine.load_decoded_source(&invalid, snapshot).is_err());
    let decoded = pm_engine::DecodedImage {
        width: 2,
        height: 1,
        pixels_f16: bytes,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: Some(pm_engine::AsShotWb {
            kelvin: 5_200.0,
            tint: 7.0,
        }),
        format: "test".into(),
        exif: pm_engine::ExifInfo::default(),
    };
    engine.load_decoded_source(&decoded, snapshot).unwrap();

    let mismatch = pm_ai::tensor_boundary::execute_halide_ai(
        &engine,
        &mut FakeParserExecutor,
        pm_ai::tensor_boundary::HalideAiRequest {
            model: TensorModel::Scrfd,
            source_analysis_revision: 1,
            tensor_revision: 10,
            ai_revision: 10,
            auxiliary_revision: 10,
            transform: AiTransform {
                identity: 10,
                output_width: 2,
                output_height: 1,
                source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            },
        },
    )
    .err()
    .expect("model mismatch must fail before preparation");
    assert!(mismatch.to_string().contains("executor model"));

    let executor_failure = pm_ai::tensor_boundary::execute_halide_ai(
        &engine,
        &mut FailingParserExecutor,
        pm_ai::tensor_boundary::HalideAiRequest {
            model: TensorModel::FaceParser,
            source_analysis_revision: 1,
            tensor_revision: 11,
            ai_revision: 11,
            auxiliary_revision: 11,
            transform: AiTransform {
                identity: 11,
                output_width: 512,
                output_height: 512,
                source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            },
        },
    )
    .err()
    .expect("executor failure must be reported after cancellation");
    assert!(executor_failure
        .to_string()
        .contains("prepared ONNX execution failed"));

    let artifact = pm_ai::tensor_boundary::execute_halide_ai(
        &engine,
        &mut FakeParserExecutor,
        pm_ai::tensor_boundary::HalideAiRequest {
            model: TensorModel::FaceParser,
            source_analysis_revision: 1,
            tensor_revision: 20,
            ai_revision: 21,
            auxiliary_revision: 22,
            transform: AiTransform {
                identity: 23,
                output_width: 512,
                output_height: 512,
                source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            },
        },
    )
    .unwrap();
    assert_eq!(artifact.descriptor.kind, AiArtifactKind::FaceSemanticMask);
    assert_eq!(artifact.descriptor.transaction.ai_revision, 21);
    let mapping = match artifact.payload {
        pm_engine::HalideAiArtifactPayload::Mapping(mapping) => mapping,
        pm_engine::HalideAiArtifactPayload::Tensor(_) => panic!("expected mapping artifact"),
    };
    assert!(mapping
        .as_slice()
        .chunks_exact(4)
        .all(|pixel| pixel == [255, 0, 0, 0]));
}

#[cfg(feature = "halide-aot")]
#[test]
fn explicit_retry_publishes_initial_source_metadata_contract() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let temp = test_temp_root();
    // Unique path plus write-then-rename avoids ETXTBSY under parallel test invocations.
    let token = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let wrapper = temp.join(format!("pm-worker-initial-source-retry-{token}.sh"));
    let launch_count = temp.join(format!("pm-worker-initial-source-retry-{token}.count"));
    let _ = std::fs::remove_file(&launch_count);
    let _ = std::fs::remove_file(&wrapper);
    let quoted_worker = worker.replace('\'', "'\\''");
    let quoted_count = launch_count.display().to_string().replace('\'', "'\\''");
    publish_test_wrapper(
        &wrapper,
        &format!(
            "#!/bin/sh\ncount=0\nif [ -r '{quoted_count}' ]; then count=$(cat '{quoted_count}'); fi\ncount=$((count + 1))\n(umask 077; printf '%s\\n' \"$count\" > '{quoted_count}')\nif [ \"$count\" -eq 2 ]; then exit 1; fi\nexec '{quoted_worker}' \"$@\"\n"
        ),
    );

    let engine = pm_engine::HalideEngine::spawn(&wrapper).unwrap();
    let initial_pid = engine.worker_pid().unwrap();
    assert_eq!(unsafe { libc::kill(initial_pid as i32, libc::SIGKILL) }, 0);
    let source_snapshot = snapshot(902, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 902, 1).unwrap();
    let source = SealedMemfd::create(
        "pm-initial-source-retry",
        descriptor,
        &[
            0x00, 0x38, 0x00, 0x34, 0x00, 0x30, 0x00, 0x3c, 0x00, 0x34, 0x00, 0x38, 0x00, 0x30,
            0x00, 0x3c,
        ],
    )
    .unwrap();
    let metadata = SourceMetadata {
        as_shot_kelvin: Some(5_200.0),
        as_shot_tint: Some(7.0),
        exposure_bias:None,
    };
    engine
        .load_source_with_contract(
            source,
            source_snapshot,
            SourceEncoding::LinearSrgb,
            metadata,
        )
        .expect_err("both automatic initial source-load attempts must fail");
    assert_eq!(
        engine.state().unwrap(),
        pm_render_contract::RendererState::Unavailable
    );

    engine.explicit_retry().unwrap();
    assert_eq!(
        engine.state().unwrap(),
        pm_render_contract::RendererState::Ready
    );
    let as_shot_parameters =
        pm_engine::HalideParameterSnapshot::new(1, pm_engine::AdjustParams::default(), []).unwrap();
    let as_shot = engine
        .request_adjusted_frame(
            source_snapshot,
            RenderExtent::preview(2, 1).unwrap(),
            as_shot_parameters,
        )
        .expect("explicit retry must publish the replayed source metadata contract");

    let explicit_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..source_snapshot
    };
    let explicit_parameters = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams {
            kelvin: metadata.as_shot_kelvin.unwrap(),
            tint: metadata.as_shot_tint.unwrap(),
            ..Default::default()
        },
        [],
    )
    .unwrap();
    let explicit = engine
        .request_adjusted_frame(
            explicit_snapshot,
            RenderExtent::preview(2, 1).unwrap(),
            explicit_parameters,
        )
        .unwrap();
    assert_eq!(as_shot.as_slice(), explicit.as_slice());

    drop(engine);
    std::fs::remove_file(wrapper).unwrap();
    std::fs::remove_file(launch_count).unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn mapping_history_exhaustion_restarts_durable_state_without_spending_fault_recovery() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let wrapper = test_temp_root().join(format!(
        "pm-worker-mapping-capacity-{}.sh",
        std::process::id()
    ));
    let quoted_worker = worker.replace('\'', "'\\''");
    publish_test_wrapper(
        &wrapper,
        &format!("#!/bin/sh\nPM_HALIDE_TEST_MAPPING_CAPACITY=3 exec '{quoted_worker}' \"$@\"\n"),
    );

    let engine = pm_engine::HalideEngine::spawn(&wrapper).unwrap();
    let snapshot = snapshot(500, 2);
    let mut bytes = Vec::new();
    for bits in [0x3c00u16, 0, 0, 0x3c00, 0, 0, 0x3c00, 0x3c00] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let decoded = pm_engine::DecodedImage {
        width: 2,
        height: 1,
        pixels_f16: bytes,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: None,
        format: "test".into(),
        exif: pm_engine::ExifInfo::default(),
    };
    engine.load_decoded_source(&decoded, snapshot).unwrap();

    let request = |revision| pm_ai::tensor_boundary::HalideAiRequest {
        model: TensorModel::FaceParser,
        source_analysis_revision: 1,
        tensor_revision: revision,
        ai_revision: revision,
        auxiliary_revision: revision,
        transform: AiTransform {
            identity: 100 + revision,
            output_width: 512,
            output_height: 512,
            source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
    };
    pm_ai::tensor_boundary::execute_halide_ai(&engine, &mut FakeParserExecutor, request(1))
        .unwrap();
    pm_ai::tensor_boundary::execute_halide_ai(&engine, &mut FakeParserExecutor, request(2))
        .unwrap();

    let before_sidecar_maintenance = engine.worker_pid().unwrap();
    let mask_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 1, 500, 77).unwrap();
    let mask = SealedMemfd::create("pm-capacity-ai-mask", mask_descriptor, &[255, 0]).unwrap();
    engine
        .load_sidecar(SidecarKind::AiMask, mask, snapshot.source_revision)
        .unwrap();
    assert_ne!(engine.worker_pid().unwrap(), before_sidecar_maintenance);
    assert_eq!(
        engine.last_recovery_code().unwrap(),
        Some(ErrorCode::MappingCapacity)
    );

    pm_ai::tensor_boundary::execute_halide_ai(&engine, &mut FakeParserExecutor, request(3))
        .unwrap();

    let replacement_snapshot = RevisionSnapshot {
        source_revision: 3,
        params_revision: 2,
        generation: 2,
        ..snapshot
    };
    let before_source_maintenance = engine.worker_pid().unwrap();
    engine
        .load_decoded_source(&decoded, replacement_snapshot)
        .unwrap();
    assert_ne!(engine.worker_pid().unwrap(), before_source_maintenance);

    let exhausted = match pm_ai::tensor_boundary::execute_halide_ai(
        &engine,
        &mut FakeParserExecutor,
        request(4),
    ) {
        Ok(_) => panic!("mapping-capacity postprocess must request a full AI retry"),
        Err(error) => error,
    };
    let retry = exhausted
        .downcast_ref::<pm_engine::HalideAiRetryRequired>()
        .expect("mapping capacity must return a typed full-transaction retry");
    assert_eq!(retry.code, ErrorCode::MappingCapacity);
    assert!(retry.detail.contains("durable state was replayed"));
    assert_eq!(
        engine.last_recovery_code().unwrap(),
        Some(ErrorCode::MappingCapacity)
    );

    pm_ai::tensor_boundary::execute_halide_ai(&engine, &mut FakeParserExecutor, request(5))
        .unwrap();

    let before_fault = engine.worker_pid().unwrap();
    unsafe {
        libc::kill(before_fault as libc::pid_t, libc::SIGKILL);
    }
    let next_snapshot = RevisionSnapshot {
        params_revision: 3,
        generation: 3,
        ..replacement_snapshot
    };
    engine
        .render_source_frame(next_snapshot, RenderExtent::preview(2, 1).unwrap())
        .unwrap();
    assert_ne!(engine.worker_pid().unwrap(), before_fault);

    drop(engine);
    std::fs::remove_file(wrapper).unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn retryable_renderer_failure_restarts_once_and_replays_inpaint_sidecar() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let temp = test_temp_root();
    let wrapper = temp.join(format!(
        "pm-worker-render-failure-once-{}.sh",
        std::process::id()
    ));
    let marker = temp.join(format!(
        "pm-worker-render-failure-once-{}.marker",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&marker);
    let quoted_worker = worker.replace('\'', "'\\''");
    let quoted_marker = marker.display().to_string().replace('\'', "'\\''");
    publish_test_wrapper(
        &wrapper,
        &format!(
            "#!/bin/sh\nif [ ! -e '{quoted_marker}' ]; then\n  (umask 077; : > '{quoted_marker}')\n  PM_HALIDE_TEST_RENDER_FAILURES=1 exec '{quoted_worker}' \"$@\"\nfi\nexec '{quoted_worker}' \"$@\"\n"
        ),
    );

    let engine = pm_engine::HalideEngine::spawn(&wrapper).unwrap();
    let source_snapshot = snapshot(610, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 610, 1).unwrap();
    let source = SealedMemfd::create("pm-render-failure-source", descriptor, &[0; 16]).unwrap();
    engine.load_source(source, source_snapshot).unwrap();
    let inpaint_rgba = [255, 0, 0, 255];
    let inpaint_bundle = build_inpaint_bundle(
        2,
        1,
        source_snapshot.source_revision,
        &[InpaintBundlePatch {
            source_rect: [0, 0, 1, 1],
            rgba: &inpaint_rgba,
        }],
    )
    .unwrap();
    let inpaint_descriptor = inpaint_bundle.mapping_descriptor(610, 7).unwrap();
    let inpaint = SealedMemfd::create(
        "pm-render-failure-inpaint",
        inpaint_descriptor,
        &inpaint_bundle.bytes,
    )
    .unwrap();
    engine
        .load_sidecar(
            SidecarKind::Inpaint,
            inpaint,
            source_snapshot.source_revision,
        )
        .unwrap();
    let first_pid = engine.worker_pid().unwrap();
    let render_snapshot = RevisionSnapshot {
        ai_revision: 7,
        sidecars: SidecarRevisions {
            inpaint: 7,
            ..SidecarRevisions::default()
        },
        params_revision: 2,
        generation: 2,
        ..source_snapshot
    };
    let parameters = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams {
            blemish: 100.0,
            ..Default::default()
        },
        [(SidecarKind::Inpaint, inpaint_descriptor)],
    )
    .unwrap();

    let recovered = engine
        .request_adjusted_export_region(
            render_snapshot,
            RenderRegion::export_tile(RenderExtent::preview(2, 1).unwrap(), 0, 0, 2, 1, 0).unwrap(),
            parameters,
        )
        .expect("a retryable renderer failure must restart, replay Inpaint, and retry");
    assert!(recovered.as_slice()[0] > recovered.as_slice()[1]);
    assert_ne!(engine.worker_pid().unwrap(), first_pid);
    assert_eq!(
        engine.last_recovery_code().unwrap(),
        Some(ErrorCode::RendererUnavailable)
    );
    assert_eq!(
        engine.state().unwrap(),
        pm_render_contract::RendererState::Ready
    );

    drop(engine);
    std::fs::remove_file(wrapper).unwrap();
    std::fs::remove_file(marker).unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn preview_recovery_does_not_renew_the_absolute_deadline() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let temp = test_temp_root();
    let wrapper = temp.join(format!(
        "pm-worker-preview-deadline-{}.sh",
        std::process::id()
    ));
    let marker = temp.join(format!(
        "pm-worker-preview-deadline-{}.marker",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&marker);
    let quoted_worker = worker.replace('\'', "'\\''");
    let quoted_marker = marker.display().to_string().replace('\'', "'\\''");
    publish_test_wrapper(
        &wrapper,
        &format!(
            "#!/bin/sh\nif [ ! -e '{quoted_marker}' ]; then\n  (umask 077; : > '{quoted_marker}')\n  PM_HALIDE_TEST_RENDER_FAILURES=1 exec '{quoted_worker}' \"$@\"\nfi\nPM_HALIDE_TEST_REQUEST_DELAY_MS=200 exec '{quoted_worker}' \"$@\"\n"
        ),
    );

    let engine = pm_engine::HalideEngine::spawn(&wrapper).unwrap();
    let source_snapshot = snapshot(612, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 612, 1).unwrap();
    let source = SealedMemfd::create("pm-deadline-source", descriptor, &[0; 16]).unwrap();
    engine.load_source(source, source_snapshot).unwrap();
    let render_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..source_snapshot
    };

    let started = Instant::now();
    let error = engine
        .request_frame(render_snapshot, RenderExtent::preview(2, 1).unwrap())
        .expect_err("recovery and retry must share the original preview deadline");
    let elapsed = started.elapsed();
    assert!(format!("{error:#}")
        .to_ascii_lowercase()
        .contains("deadline"));
    assert_eq!(
        engine.last_recovery_code().unwrap(),
        Some(ErrorCode::Deadline)
    );
    assert_eq!(
        engine.state().unwrap(),
        pm_render_contract::RendererState::Unavailable
    );
    assert!(
        elapsed < Duration::from_millis(450),
        "preview recovery renewed its deadline and took {elapsed:?}"
    );

    drop(engine);
    std::fs::remove_file(wrapper).unwrap();
    std::fs::remove_file(marker).unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn repeated_retryable_renderer_failure_becomes_unavailable() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let temp = test_temp_root();
    let token = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let wrapper = temp.join(format!("pm-worker-render-failure-repeat-{token}.sh"));
    let _ = std::fs::remove_file(&wrapper);
    let quoted_worker = worker.replace('\'', "'\\''");
    publish_test_wrapper(
        &wrapper,
        &format!("#!/bin/sh\nPM_HALIDE_TEST_RENDER_FAILURES=1 exec '{quoted_worker}' \"$@\"\n"),
    );

    let engine = pm_engine::HalideEngine::spawn(&wrapper).unwrap();
    let source_snapshot = snapshot(611, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 611, 1).unwrap();
    let source = SealedMemfd::create("pm-render-repeat-source", descriptor, &[0; 16]).unwrap();
    engine.load_source(source, source_snapshot).unwrap();
    let first_pid = engine.worker_pid().unwrap();
    let render_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..source_snapshot
    };

    let error = engine
        .request_export_region(
            render_snapshot,
            RenderRegion::export_tile(RenderExtent::preview(2, 1).unwrap(), 0, 0, 2, 1, 0).unwrap(),
        )
        .expect_err("a repeated retryable renderer failure must become terminal");
    assert!(error.to_string().contains("failed again"));
    assert_ne!(engine.worker_pid().unwrap(), first_pid);
    assert_eq!(
        engine.last_recovery_code().unwrap(),
        Some(ErrorCode::RendererUnavailable)
    );
    assert_eq!(
        engine.state().unwrap(),
        pm_render_contract::RendererState::Unavailable
    );

    drop(engine);
    std::fs::remove_file(wrapper).unwrap();
}

#[test]
fn worker_endpoint_can_publish_a_sealed_frame() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    let revision = RevisionSnapshot {
        source_id: 55,
        source_revision: 2,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 9,
        generation: 9,
    };
    let descriptor =
        MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 2, 1, 4, 55, 9).unwrap();
    let worker_thread = thread::spawn(move || {
        let frame = SealedMemfd::create(
            "pm-worker-output",
            descriptor,
            &[1, 2, 3, 255, 4, 5, 6, 255],
        )?;
        worker.send(
            22,
            &Message::Frame {
                snapshot: revision,
                descriptor,
            },
            &[frame.as_fd()],
        )
    });

    let mut packet = client.recv().unwrap();
    assert_eq!(packet.request_id, 22);
    assert_eq!(
        packet.message,
        Message::Frame {
            snapshot: revision,
            descriptor
        }
    );
    let output = ReadOnlyMapping::from_received(packet.fds.remove(0), descriptor).unwrap();
    assert_eq!(output.as_slice(), &[1, 2, 3, 255, 4, 5, 6, 255]);
    worker_thread.join().unwrap().unwrap();
}

#[cfg(feature = "halide-aot")]
#[test]
fn equal_parameter_revision_rejects_different_blocks() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let baseline = snapshot(701, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 701, 1).unwrap();
    let source = SealedMemfd::create(
        "pm-u6-param-identity-source",
        descriptor,
        &[
            0x00, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3c, 0x00, 0x34, 0x00, 0x34, 0x00, 0x34,
            0x00, 0x3c,
        ],
    )
    .unwrap();
    engine
        .load_source_with_contract(
            source,
            baseline,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();

    let first_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 2,
        ..baseline
    };
    let first = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams {
            grain_amount: 40.0,
            ..Default::default()
        },
        [],
    )
    .unwrap();
    engine
        .request_adjusted_frame(first_snapshot, RenderExtent::preview(2, 1).unwrap(), first)
        .unwrap();

    let same_revision_different_block = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams {
            grain_amount: 80.0,
            ..Default::default()
        },
        [],
    )
    .unwrap();
    let error = engine
        .request_adjusted_frame(
            first_snapshot,
            RenderExtent::preview(2, 1).unwrap(),
            same_revision_different_block,
        )
        .expect_err("equal params_revision must reject a different parameter block");
    let detail = format!("{error:#}");
    assert!(
        detail.contains("parameter revision") || detail.contains("StaleRevision"),
        "unexpected equal-revision rejection: {detail}"
    );

    let same_revision_same_block = pm_engine::HalideParameterSnapshot::new(
        2,
        pm_engine::AdjustParams {
            grain_amount: 40.0,
            ..Default::default()
        },
        [],
    )
    .unwrap();
    // generation must advance for a new render, but params_revision may stay if content matches
    let retry_snapshot = RevisionSnapshot {
        params_revision: 2,
        generation: 3,
        ..baseline
    };
    engine
        .request_adjusted_frame(
            retry_snapshot,
            RenderExtent::preview(2, 1).unwrap(),
            same_revision_same_block,
        )
        .expect("equal params_revision with identical block content remains accepted");
}

#[cfg(feature = "halide-aot")]
#[test]
fn face_mask_rejects_stale_source_revision_after_same_id_replacement() {
    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let engine = pm_engine::HalideEngine::spawn(worker).unwrap();
    let baseline = snapshot(702, 1);
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 702, 1).unwrap();
    let source_bytes = [
        0x00u8, 0x38, 0x00, 0x38, 0x00, 0x38, 0x00, 0x3c, 0x00, 0x34, 0x00, 0x34, 0x00, 0x34, 0x00,
        0x3c,
    ];
    engine
        .load_source_with_contract(
            SealedMemfd::create("pm-u6-facemask-source", descriptor, &source_bytes).unwrap(),
            baseline,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();
    let face_descriptor =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 2, 1, 4, 702, 5).unwrap();
    let face = SealedMemfd::create(
        "pm-u6-facemask-old",
        face_descriptor,
        &[255, 0, 0, 0, 255, 0, 0, 0],
    )
    .unwrap();
    engine
        .load_sidecar(SidecarKind::FaceMask, face, baseline.source_revision)
        .unwrap();

    let replacement = snapshot(702, 2);
    let replacement_descriptor = MappingDescriptor {
        revision: 2,
        ..descriptor
    };
    engine
        .load_source_with_contract(
            SealedMemfd::create(
                "pm-u6-facemask-replacement-source",
                replacement_descriptor,
                &source_bytes,
            )
            .unwrap(),
            replacement,
            SourceEncoding::LinearSrgb,
            SourceMetadata::default(),
        )
        .unwrap();

    let relabeled = MappingDescriptor {
        revision: 6,
        ..face_descriptor
    };
    let stale = SealedMemfd::create(
        "pm-u6-facemask-stale-relabel",
        relabeled,
        &[255, 0, 0, 0, 255, 0, 0, 0],
    )
    .unwrap();
    let error = engine
        .load_sidecar(SidecarKind::FaceMask, stale, baseline.source_revision)
        .expect_err("FaceMask from an old source revision must fail closed");
    let detail = format!("{error:#}");
    assert!(
        detail.contains("source") && detail.contains("revision"),
        "unexpected FaceMask stale rejection: {detail}"
    );
}
