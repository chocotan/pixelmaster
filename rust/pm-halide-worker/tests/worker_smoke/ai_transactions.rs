#[cfg(feature = "halide-aot")]
use super::*;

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

