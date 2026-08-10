use pm_halide_worker::service;
#[cfg(feature = "halide-aot")]
use pm_render_contract::{
    AiArtifactKind, AiArtifactPayloadDescriptor, AiTransaction, AiTransform, ReadOnlyTensorBundle,
    SealedTensorBundle, TensorBundleDescriptor, TensorDirection, TensorModel, TensorSlotDescriptor,
    TENSOR_ALIGNMENT,
};
use pm_render_contract::{
    ElementType, ErrorCode, MappingDescriptor, MappingRole, Message, ProtocolSocket,
    ReadOnlyMapping, RenderExtent, RenderPurpose, RevisionSnapshot, SealedMemfd, SidecarKind,
    SourceEncoding, SourceMetadata, WireWorkerState,
};
use std::thread;
use std::time::Duration;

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
        schema_revision: 1,
        aot_revision: 1,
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
    let source = SealedMemfd::create("pm-worker-source", descriptor, &[0; 32]).unwrap();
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
            30,
            &Message::LoadSidecar {
                kind: SidecarKind::SourceAnalysis,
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
                extent: RenderExtent::preview(2, 2).unwrap(),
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
                extent: RenderExtent::preview(2, 2).unwrap(),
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
        ai_revision: 1,
        params_revision: 2,
        generation: 2,
        ..snapshot(42, 3)
    };
    let stale_identities = [
        RevisionSnapshot {
            source_analysis_revision: 2,
            ..current
        },
        RevisionSnapshot {
            schema_revision: 2,
            ..current
        },
        RevisionSnapshot {
            aot_revision: 2,
            ..current
        },
    ];
    for (request_id, stale) in [31u64, 32, 33].into_iter().zip(stale_identities) {
        client
            .send(
                request_id,
                &Message::Render {
                    snapshot: stale,
                    extent: RenderExtent::preview(2, 2).unwrap(),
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
    }

    client
        .send(
            8,
            &Message::Render {
                snapshot: current,
                extent: RenderExtent::preview(2, 2).unwrap(),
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
            ref other => panic!("expected U3 frame, got {other:?}"),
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

    client
        .send(
            9,
            &Message::Render {
                snapshot: current,
                extent: RenderExtent::preview(2, 2).unwrap(),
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
                    extent: RenderExtent::preview(1, 1).unwrap(),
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

    let source_snapshot = RevisionSnapshot {
        source_id: 500,
        source_revision: 2,
        source_analysis_revision: 1,
        ai_revision: 77,
        geometry_revision: 0,
        curve_revision: 0,
        schema_revision: 1,
        aot_revision: 1,
        params_revision: 1,
        generation: 1,
    };
    client
        .send(
            15,
            &Message::Render {
                snapshot: source_snapshot,
                extent: RenderExtent::preview(2, 1).unwrap(),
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
    assert_eq!(faces[0].bbox, [0.0, 0.0, 12.0, 12.0]);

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
    let snapshot = RevisionSnapshot {
        source_id: 500,
        source_revision: 2,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        schema_revision: 1,
        aot_revision: 1,
        params_revision: 1,
        generation: 1,
    };
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 2, 1, 4, 500, 2).unwrap();
    let source = SealedMemfd::create("pm-ai-restart-source", descriptor, &[0; 16]).unwrap();
    engine.load_source(source, snapshot).unwrap();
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
    let snapshot = RevisionSnapshot {
        source_id: 500,
        source_revision: 2,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        schema_revision: 1,
        aot_revision: 1,
        params_revision: 1,
        generation: 1,
    };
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
fn mapping_history_exhaustion_restarts_durable_state_without_spending_fault_recovery() {
    use std::os::unix::fs::PermissionsExt;

    let worker = env!("CARGO_BIN_EXE_pm-halide-worker");
    let wrapper = std::env::temp_dir().join(format!(
        "pm-worker-mapping-capacity-{}.sh",
        std::process::id()
    ));
    let quoted_worker = worker.replace('\'', "'\\''");
    std::fs::write(
        &wrapper,
        format!("#!/bin/sh\nPM_HALIDE_TEST_MAPPING_CAPACITY=3 exec '{quoted_worker}' \"$@\"\n"),
    )
    .unwrap();
    let mut permissions = std::fs::metadata(&wrapper).unwrap().permissions();
    permissions.set_mode(0o700);
    std::fs::set_permissions(&wrapper, permissions).unwrap();

    let engine = pm_engine::HalideEngine::spawn(&wrapper).unwrap();
    let snapshot = RevisionSnapshot {
        source_id: 500,
        source_revision: 2,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        schema_revision: 1,
        aot_revision: 1,
        params_revision: 1,
        generation: 1,
    };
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
    engine.load_sidecar(SidecarKind::AiMask, mask).unwrap();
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
        schema_revision: 1,
        aot_revision: 1,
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
