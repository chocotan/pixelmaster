use super::*;

#[cfg(all(feature = "halide-aot", not(any(feature = "halide-cpu", feature = "halide-opencl", feature = "halide-metal"))))]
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

