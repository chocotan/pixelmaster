use pm_halide_worker::service;
use pm_render_contract::{
    ElementType, ErrorCode, MappingDescriptor, MappingRole, Message, ProtocolSocket,
    ReadOnlyMapping, RenderExtent, RenderPurpose, RevisionSnapshot, SealedMemfd, SidecarKind,
    WireWorkerState,
};
use std::thread;
use std::time::Duration;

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
        .send(2, &Message::LoadSource { descriptor }, &[source.as_fd()])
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
    assert!(matches!(
        client.recv().unwrap().message,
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
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::StaleRevision,
            ..
        }
    ));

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
fn worker_service_rejects_duplicate_source_revision() {
    let (client, worker) = ProtocolSocket::pair().unwrap();
    client.set_timeout(Duration::from_secs(2)).unwrap();
    let worker_thread = thread::spawn(move || service::serve(worker));
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 8, 1).unwrap();
    let source = SealedMemfd::create("pm-worker-reused", descriptor, &[0; 8]).unwrap();
    client
        .send(1, &Message::LoadSource { descriptor }, &[source.as_fd()])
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
        .send(
            2,
            &Message::LoadSource {
                descriptor: relabeled,
            },
            &[source.as_fd()],
        )
        .unwrap();
    assert!(matches!(
        client.recv().unwrap().message,
        Message::Error {
            code: ErrorCode::BadDescriptor,
            ..
        }
    ));

    let duplicate = SealedMemfd::create("pm-worker-duplicate", descriptor, &[0; 8]).unwrap();
    client
        .send(3, &Message::LoadSource { descriptor }, &[duplicate.as_fd()])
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
