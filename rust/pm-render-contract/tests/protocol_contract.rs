use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use pm_render_contract::validate_received_fd;
use pm_render_contract::{
    AiArtifactDescriptor, AiArtifactKind, AiArtifactPayloadDescriptor,
    AiDiscardReason, AiTransaction, AiTransform, CandidateCase, ElementType, FailureAction,
    GpuIdentity, Lifecycle, MappingDescriptor, MappingRole, Message, ProtocolSocket,
    ReadOnlyMapping, ReadOnlyTensorBundle, RenderExtent, RendererState, RevisionSnapshot,
    SealedMemfd, SealedTensorBundle, SidecarKind, SidecarRevisions, SourceEncoding, SourceMetadata,
    SourceRgbStatistics, SourceRgbStatisticsRegion, TensorBundleDescriptor, TensorDirection,
    TensorModel, TensorSlotDescriptor, WorkerResponse, CONTRACT_VERSION, MAX_PREVIEW_PIXELS,
    MAX_RENDER_SIDECARS, U1_EXTENTS,
};

#[test]
fn declared_u1_extents_fit_the_preview_envelope() {
    for extent in U1_EXTENTS {
        assert!(RenderExtent::preview(extent.width, extent.height).is_ok());
        assert!(extent.pixels() <= MAX_PREVIEW_PIXELS);
        assert_eq!(extent.rgba8_bytes().unwrap() as u64, extent.pixels() * 4);
    }
}

#[test]
fn preview_rejects_each_out_of_bounds_axis() {
    assert!(RenderExtent::preview(4_097, 1).is_err());
    assert!(RenderExtent::preview(1, 8_193).is_err());
    assert!(RenderExtent::preview(4_096, 6_145).is_err());
    assert!(RenderExtent::preview(0, 1).is_err());
}

#[test]
fn render_sidecar_revision_matching_excludes_ai_transaction_auxiliaries() {
    assert_eq!(
        SidecarKind::RENDER_SIDECARS,
        [
            SidecarKind::Geometry,
            SidecarKind::FaceMask,
            SidecarKind::SubjectMask,
            SidecarKind::BodyMask,
            SidecarKind::LocalTone,
            SidecarKind::LocalCurve,
            SidecarKind::LocalHsl,
            SidecarKind::CustomMask,
            SidecarKind::Curve,
            SidecarKind::ColorEditor,
            SidecarKind::Inpaint,
        ]
    );
    assert_eq!(SidecarKind::RENDER_SIDECARS.len(), MAX_RENDER_SIDECARS);
    assert!(SidecarKind::RENDER_SIDECARS
        .into_iter()
        .all(SidecarKind::is_render_sidecar));
    assert!(!SidecarKind::AiMask.is_render_sidecar());

    let baseline = SidecarRevisions::default();
    let auxiliary_changed = SidecarRevisions {
        ai_mask: 9,
        ..baseline
    };
    assert!(baseline.render_sidecars_match(auxiliary_changed));

    let render_sidecar_changed = SidecarRevisions {
        geometry: 9,
        ..baseline
    };
    assert!(!baseline.render_sidecars_match(render_sidecar_changed));
}

#[test]
fn candidate_case_is_strict() {
    assert_eq!("nan-injection".parse(), Ok(CandidateCase::NanInjection));
    assert!("nan".parse::<CandidateCase>().is_err());
}

#[test]
fn protocol_json_carries_a_version() {
    let value = serde_json::to_value(WorkerResponse::Probe {
        contract_version: CONTRACT_VERSION,
        identity: GpuIdentity {
            backend: "cuda".into(),
            device_index: 0,
            name: "test".into(),
            uuid: "00".into(),
            compute_capability_major: 12,
            compute_capability_minor: 0,
            cuda_driver_api_version: 13_000,
            nvidia_kernel_driver: "test".into(),
            halide_target: "host-cuda-cuda_capability_86".into(),
            ptx_target: "sm_86".into(),
            platform_name: String::new(),
            platform_vendor: String::new(),
            device_vendor: "NVIDIA Corporation".into(),
            device_type: "gpu".into(),
        },
    })
    .unwrap();
    assert_eq!(value["contract_version"], CONTRACT_VERSION);
}

fn snapshot(generation: u64) -> RevisionSnapshot {
    RevisionSnapshot {
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 1,
        ai_revision: 1,
        geometry_revision: 1,
        curve_revision: 1,
        sidecars: SidecarRevisions {
            geometry: 1,
            curve: 1,
            ..SidecarRevisions::default()
        },
        schema_revision: 1,
        aot_revision: 1,
        params_revision: generation,
        generation,
    }
}

#[test]
fn sealed_memfd_maps_read_only_with_exact_bounds() {
    let descriptor =
        MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 2, 2, 4, 7, 9).unwrap();
    let payload: Vec<u8> = (0..16).collect();
    let sealed = SealedMemfd::create("pm-contract-test", descriptor, &payload).unwrap();
    #[cfg(target_os = "linux")]
    assert!(rustix::fs::ftruncate(sealed.as_fd(), 1).is_err());
    let mapping = ReadOnlyMapping::from_received(sealed.into_fd(), descriptor).unwrap();
    assert_eq!(mapping.as_slice(), payload);
    assert_eq!(mapping.descriptor(), descriptor);
}

#[cfg(target_os = "linux")]
#[test]
fn unsealed_or_wrong_size_memfd_is_rejected() {
    let descriptor =
        MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 1, 1, 4, 7, 1).unwrap();
    let fd = rustix::fs::memfd_create(
        "pm-unsealed-test",
        rustix::fs::MemfdFlags::CLOEXEC | rustix::fs::MemfdFlags::ALLOW_SEALING,
    )
    .unwrap();
    rustix::fs::ftruncate(&fd, 4).unwrap();
    assert!(validate_received_fd(fd, descriptor).is_err());

    let wrong_size = rustix::fs::memfd_create(
        "pm-wrong-size-test",
        rustix::fs::MemfdFlags::CLOEXEC | rustix::fs::MemfdFlags::ALLOW_SEALING,
    )
    .unwrap();
    rustix::fs::ftruncate(&wrong_size, 8).unwrap();
    rustix::fs::fcntl_add_seals(
        &wrong_size,
        rustix::fs::SealFlags::GROW
            | rustix::fs::SealFlags::SHRINK
            | rustix::fs::SealFlags::WRITE
            | rustix::fs::SealFlags::SEAL,
    )
    .unwrap();
    assert!(validate_received_fd(wrong_size, descriptor).is_err());
}

#[test]
fn seqpacket_preserves_message_and_fd_association() {
    let (sender, receiver) = ProtocolSocket::pair().unwrap();
    let descriptor =
        MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 1, 1, 4, 7, 5).unwrap();
    let sealed = SealedMemfd::create("pm-frame-test", descriptor, &[1, 2, 3, 255]).unwrap();
    let revision = RevisionSnapshot {
        generation: 5,
        params_revision: 5,
        ..snapshot(5)
    };
    sender
        .send(
            11,
            &Message::Frame {
                snapshot: revision,
                descriptor,
            },
            &[sealed.as_fd()],
        )
        .unwrap();
    let mut packet = receiver.recv().unwrap();
    assert_eq!(packet.request_id, 11);
    assert_eq!(packet.fds.len(), 1);
    let mapping = ReadOnlyMapping::from_received(packet.fds.remove(0), descriptor).unwrap();
    assert_eq!(mapping.as_slice(), &[1, 2, 3, 255]);
}

#[test]
fn protocol_rejects_descriptor_count_mismatch_before_send() {
    let (sender, _receiver) = ProtocolSocket::pair().unwrap();
    let descriptor =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 7, 1).unwrap();
    assert!(sender
        .send(
            1,
            &Message::LoadSource {
                descriptor,
                encoding: SourceEncoding::LinearSrgb,
                metadata: SourceMetadata::default(),
                source_analysis_revision: 1,
            },
            &[],
        )
        .is_err());
    let sealed = SealedMemfd::create("pm-extra-fd", descriptor, &[0; 8]).unwrap();
    assert!(sender
        .send(2, &Message::HealthCheck, &[sealed.as_fd()])
        .is_err());
    let tensor =
        MappingDescriptor::tight(MappingRole::AiTensor, ElementType::F32, 1, 1, 1, 7, 1).unwrap();
    assert!(Message::LoadSidecar {
        kind: SidecarKind::AiMask,
        source_revision: 1,
        descriptor: tensor,
    }
    .validate()
    .is_err());
}

#[test]
fn seventeen_semantic_record_mapping_keeps_custom_slots_after_ai_records() {
    assert_eq!(pm_render_contract::local_adjustment_record(1, 16), Some(16));
    assert_eq!(pm_render_contract::local_adjustment_record(2, 0), Some(17));
    assert_eq!(pm_render_contract::local_adjustment_record(7, 0), Some(102));
    assert_eq!(
        pm_render_contract::local_adjustment_record(14, 0),
        Some(109)
    );
    assert_eq!(
        pm_render_contract::local_adjustment_address(109),
        Some((14, 0))
    );
}

#[test]
fn source_resolution_local_tone_bank_fits_protocol_envelope() {
    let descriptor = MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::U8,
        4_672,
        7_008,
        68,
        1,
        1,
    )
    .unwrap();
    assert_eq!(descriptor.byte_len, 2_226_413_568);
    assert!(SidecarKind::LocalTone.validate_capacity(descriptor).is_ok());
}

#[test]
fn mapping_envelopes_fail_before_allocation_or_mapping() {
    let maximum_source = MappingDescriptor::tight(
        MappingRole::Source,
        ElementType::F16,
        10_000,
        10_000,
        4,
        1,
        1,
    )
    .unwrap();
    assert_eq!(maximum_source.byte_len, 800_000_000);
    assert!(MappingDescriptor::tight(
        MappingRole::Source,
        ElementType::F16,
        10_001,
        10_000,
        4,
        1,
        1,
    )
    .is_err());
    assert!(
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 16_385, 1, 4, 1, 1,)
            .is_err()
    );
    assert!(
        MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 4_097, 1, 4, 1, 1,).is_err()
    );
    let overflow = MappingDescriptor {
        role: MappingRole::Source,
        element_type: ElementType::F32,
        width: u32::MAX,
        height: u32::MAX,
        channels: 256,
        row_stride_bytes: u64::MAX,
        byte_len: u64::MAX,
        source_id: 1,
        revision: 1,
    };
    assert!(overflow.validate().is_err());
    let misaligned = MappingDescriptor {
        role: MappingRole::Sidecar,
        element_type: ElementType::F16,
        width: 1,
        height: 1,
        channels: 1,
        row_stride_bytes: 3,
        byte_len: 3,
        source_id: 1,
        revision: 1,
    };
    assert!(misaligned.validate().is_err());
}

#[test]
fn sidecar_contract_rejects_padded_rows_before_mapping() {
    let tight =
        MappingDescriptor::tight(MappingRole::Sidecar, ElementType::F32, 3, 1, 4, 7, 1).unwrap();
    let padded = MappingDescriptor {
        row_stride_bytes: tight.row_stride_bytes + 16,
        byte_len: tight.byte_len + 16,
        ..tight
    };
    assert!(padded.validate().is_ok());
    assert!(Message::LoadSidecar {
        kind: SidecarKind::Geometry,
        source_revision: 1,
        descriptor: padded,
    }
    .validate()
    .is_err());
}

#[test]
fn lifecycle_allows_the_source_snapshot_only_for_the_first_frame() {
    let baseline = snapshot(1);
    let mut lifecycle = Lifecycle::default();
    lifecycle.open_source(baseline).unwrap();
    lifecycle.worker_ready().unwrap();
    lifecycle.begin_render(baseline).unwrap();
    assert!(lifecycle.accepts_frame(baseline));
    assert!(lifecycle.begin_render(baseline).is_err());
}

#[test]
fn lifecycle_rejection_keeps_last_accepted_snapshot_and_allows_exact_retry() {
    let baseline = snapshot(1);
    let candidate = snapshot(2);
    let mut lifecycle = Lifecycle::default();
    lifecycle.open_source(baseline).unwrap();
    lifecycle.worker_ready().unwrap();
    lifecycle.begin_render(baseline).unwrap();
    assert!(lifecycle.accepts_frame(baseline));

    lifecycle.begin_render(candidate).unwrap();
    assert_eq!(lifecycle.active_snapshot(), Some(baseline));
    lifecycle.render_rejected(candidate).unwrap();
    assert_eq!(lifecycle.active_snapshot(), Some(baseline));
    assert_eq!(lifecycle.state(), RendererState::Ready);
    assert!(lifecycle.resume_render(candidate).is_err());

    lifecycle.begin_render(candidate).unwrap();
    assert!(lifecycle.accepts_frame(candidate));
    assert_eq!(lifecycle.active_snapshot(), Some(candidate));
}

#[test]
fn lifecycle_stale_completion_cannot_clear_a_superseding_pending_render() {
    let baseline = snapshot(1);
    let first = snapshot(2);
    let second = snapshot(3);
    let mut lifecycle = Lifecycle::default();
    lifecycle.open_source(baseline).unwrap();
    lifecycle.worker_ready().unwrap();
    lifecycle.begin_render(baseline).unwrap();
    assert!(lifecycle.accepts_frame(baseline));

    lifecycle.begin_render(first).unwrap();
    lifecycle.begin_render(second).unwrap();
    assert_eq!(lifecycle.active_snapshot(), Some(baseline));
    assert!(!lifecycle.accepts_frame(first));
    assert!(lifecycle.render_rejected(first).is_err());
    assert_eq!(lifecycle.state(), RendererState::Rendering);
    assert_eq!(lifecycle.active_snapshot(), Some(baseline));
    assert!(lifecycle.accepts_frame(second));
    assert_eq!(lifecycle.active_snapshot(), Some(second));
}

#[test]
fn lifecycle_fault_recovery_resumes_only_the_exact_pending_snapshot() {
    let baseline = snapshot(1);
    let candidate = snapshot(2);
    let mut lifecycle = Lifecycle::default();
    lifecycle.open_source(baseline).unwrap();
    lifecycle.worker_ready().unwrap();
    lifecycle.begin_render(baseline).unwrap();
    assert!(lifecycle.accepts_frame(baseline));

    lifecycle.begin_render(candidate).unwrap();
    assert_eq!(lifecycle.active_snapshot(), Some(baseline));
    assert_eq!(lifecycle.record_failure(), FailureAction::RestartAndReplay);
    lifecycle.worker_ready().unwrap();
    assert!(lifecycle.resume_render(snapshot(3)).is_err());
    lifecycle.resume_render(candidate).unwrap();
    assert!(lifecycle.accepts_frame(candidate));
    assert_eq!(lifecycle.active_snapshot(), Some(candidate));
}

#[test]
fn lifecycle_terminal_failure_discards_pending_before_explicit_retry() {
    let baseline = snapshot(1);
    let candidate = snapshot(2);
    let mut lifecycle = Lifecycle::default();
    lifecycle.open_source(baseline).unwrap();
    lifecycle.worker_ready().unwrap();
    lifecycle.begin_render(baseline).unwrap();
    assert!(lifecycle.accepts_frame(baseline));

    lifecycle.begin_render(candidate).unwrap();
    assert_eq!(lifecycle.record_failure(), FailureAction::RestartAndReplay);
    lifecycle.worker_ready().unwrap();
    lifecycle.resume_render(candidate).unwrap();
    assert_eq!(lifecycle.record_failure(), FailureAction::BecomeUnavailable);
    assert_eq!(lifecycle.active_snapshot(), Some(baseline));

    lifecycle.explicit_retry().unwrap();
    lifecycle.worker_ready().unwrap();
    lifecycle.begin_render(candidate).unwrap();
    assert!(lifecycle.accepts_frame(candidate));
}

#[test]
fn lifecycle_rejects_stale_frames_and_allows_only_one_automatic_restart() {
    let mut lifecycle = Lifecycle::default();
    lifecycle.open_source(snapshot(1)).unwrap();
    lifecycle.worker_ready().unwrap();
    lifecycle.begin_render(snapshot(2)).unwrap();
    assert!(lifecycle
        .begin_render(RevisionSnapshot {
            schema_revision: 2,
            generation: 3,
            params_revision: 3,
            ..snapshot(2)
        })
        .is_err());
    assert!(!lifecycle.accepts_frame(snapshot(1)));
    assert!(lifecycle.accepts_frame(snapshot(2)));
    lifecycle.begin_render(snapshot(3)).unwrap();
    lifecycle.render_rejected(snapshot(3)).unwrap();
    assert!(lifecycle.resume_render(snapshot(3)).is_err());
    lifecycle.begin_render(snapshot(3)).unwrap();
    lifecycle.render_rejected(snapshot(3)).unwrap();

    lifecycle.maintenance_restart().unwrap();
    assert_eq!(lifecycle.state(), RendererState::Restarting);
    lifecycle.worker_ready().unwrap();
    assert_eq!(lifecycle.record_failure(), FailureAction::RestartAndReplay);
    lifecycle.worker_ready().unwrap();
    lifecycle
        .open_source(RevisionSnapshot {
            source_revision: 4,
            generation: 4,
            params_revision: 4,
            ..snapshot(3)
        })
        .unwrap();
    lifecycle.worker_ready().unwrap();
    assert_eq!(lifecycle.record_failure(), FailureAction::BecomeUnavailable);
    lifecycle.explicit_retry().unwrap();
    lifecycle.worker_ready().unwrap();
    assert_eq!(lifecycle.record_failure(), FailureAction::BecomeUnavailable);

    lifecycle
        .open_source(RevisionSnapshot {
            source_id: 8,
            ..snapshot(1)
        })
        .unwrap();
    assert_eq!(lifecycle.record_failure(), FailureAction::RestartAndReplay);
}

#[test]
fn source_encoding_and_metadata_are_explicit_and_bounded() {
    assert_ne!(SourceEncoding::LinearSrgb, SourceEncoding::GammaSrgb);
    assert!(SourceMetadata::default().validate().is_ok());
    assert!(SourceMetadata {
        as_shot_kelvin: Some(6500.0),
        as_shot_tint: Some(-12.5),
        ..SourceMetadata::default()
    }
    .validate()
    .is_ok());
    assert!(SourceMetadata {
        as_shot_kelvin: Some(f32::NAN),
        as_shot_tint: Some(0.0),
        ..SourceMetadata::default()
    }
    .validate()
    .is_err());
    assert!(SourceMetadata {
        as_shot_kelvin: Some(6500.0),
        as_shot_tint: None,
        ..SourceMetadata::default()
    }
    .validate()
    .is_err());
}

fn tensor_slot(slot: u16, offset: u64, shape: Vec<u32>) -> TensorSlotDescriptor {
    TensorSlotDescriptor {
        model: TensorModel::Scrfd,
        direction: TensorDirection::Input,
        request_id: 44,
        slot,
        element_type: ElementType::F32,
        rank: shape.len() as u8,
        shape,
        offset,
        length: 48,
        source_id: 7,
        source_revision: 3,
        revision: 9,
    }
}

#[test]
fn tensor_bundle_validates_nchw_shape_offsets_and_non_overlap() {
    let valid = TensorBundleDescriptor {
        byte_len: 112,
        source_id: 7,
        source_revision: 3,
        revision: 9,
        slots: vec![
            tensor_slot(0, 0, vec![1, 3, 2, 2]),
            tensor_slot(1, 64, vec![1, 3, 2, 2]),
        ],
    };
    valid.validate().unwrap();

    let mut overlap = valid.clone();
    overlap.slots[1].offset = 32;
    assert!(overlap.validate().is_err());

    let mut wrong_shape = valid.clone();
    wrong_shape.slots[0].shape = vec![1, 2, 2, 2];
    assert!(wrong_shape.validate().is_err());

    let mut wrong_rank = valid.clone();
    wrong_rank.slots[0].rank = 3;
    assert!(wrong_rank.validate().is_err());
}

#[test]
fn sealed_tensor_bundle_maps_read_only_and_preserves_slot_offsets() {
    let descriptor = TensorBundleDescriptor {
        byte_len: 112,
        source_id: 7,
        source_revision: 3,
        revision: 9,
        slots: vec![
            tensor_slot(0, 0, vec![1, 3, 2, 2]),
            tensor_slot(1, 64, vec![1, 3, 2, 2]),
        ],
    };
    let payload: Vec<u8> = (0..112).collect();
    let sealed =
        SealedTensorBundle::create("pm-tensor-bundle", descriptor.clone(), &payload).unwrap();
    #[cfg(target_os = "linux")]
    assert!(rustix::fs::ftruncate(sealed.as_fd(), 1).is_err());
    let mapped = ReadOnlyTensorBundle::from_received(sealed.into_fd(), descriptor).unwrap();
    assert_eq!(mapped.as_slice(), payload);
    assert_eq!(&mapped.as_slice()[64..112], &payload[64..112]);
}

#[test]
fn load_source_v2_and_tensor_bundle_require_exactly_one_fd() {
    let source =
        MappingDescriptor::tight(MappingRole::Source, ElementType::F16, 1, 1, 4, 7, 3).unwrap();
    let load = Message::LoadSource {
        descriptor: source,
        encoding: SourceEncoding::LinearSrgb,
        metadata: SourceMetadata::default(),
        source_analysis_revision: 1,
    };
    assert_eq!(load.expected_fds(), 1);
    load.validate().unwrap();

    let bundle = TensorBundleDescriptor {
        byte_len: 48,
        source_id: 7,
        source_revision: 3,
        revision: 9,
        slots: vec![tensor_slot(0, 0, vec![1, 3, 2, 2])],
    };
    let tensor = Message::LoadTensorBundle { descriptor: bundle };
    assert_eq!(tensor.expected_fds(), 1);
    tensor.validate().unwrap();
}

#[test]
fn packed_frame_descriptor_rejects_row_padding() {
    let packed =
        MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 3, 2, 4, 7, 1).unwrap();
    assert_eq!(packed.row_stride_bytes, 12);
    let padded = MappingDescriptor {
        row_stride_bytes: 16,
        byte_len: 32,
        ..packed
    };
    assert!(padded.validate().is_err());
}

#[test]
fn ai_transaction_messages_have_strict_one_fd_contracts_and_identity() {
    let transaction = AiTransaction {
        model: TensorModel::Scrfd,
        request_id: 44,
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
        tensor_revision: 9,
        ai_revision: 14,
        auxiliary_revision: 8,
        transform: AiTransform {
            identity: 19,
            output_width: 512,
            output_height: 512,
            source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
    };
    let prepare = Message::PrepareAiInput {
        transaction: transaction.clone(),
    };
    assert_eq!(prepare.expected_fds(), 0);
    prepare.validate().unwrap();

    let input = TensorBundleDescriptor {
        byte_len: 48,
        source_id: 7,
        source_revision: 3,
        revision: 9,
        slots: vec![tensor_slot(0, 0, vec![1, 3, 2, 2])],
    };
    let prepared = Message::AiInputPrepared {
        transaction: transaction.clone(),
        descriptor: input,
    };
    assert_eq!(prepared.expected_fds(), 1);
    prepared.validate().unwrap();

    let output = TensorBundleDescriptor {
        byte_len: 48,
        source_id: 7,
        source_revision: 3,
        revision: 9,
        slots: vec![TensorSlotDescriptor {
            direction: TensorDirection::Output,
            ..tensor_slot(0, 0, vec![1, 3, 2, 2])
        }],
    };
    let postprocess = Message::PostprocessAiOutput {
        transaction: transaction.clone(),
        descriptor: output.clone(),
    };
    assert_eq!(postprocess.expected_fds(), 1);
    postprocess.validate().unwrap();

    let tensor_artifact = Message::AiArtifact {
        descriptor: AiArtifactDescriptor {
            kind: AiArtifactKind::DetectionTensors,
            transaction: transaction.clone(),
            payload: AiArtifactPayloadDescriptor::Tensor { bundle: output },
        },
    };
    assert_eq!(tensor_artifact.expected_fds(), 1);
    tensor_artifact.validate().unwrap();
    let wrong_storage = Message::AiArtifact {
        descriptor: AiArtifactDescriptor {
            kind: AiArtifactKind::DetectionTensors,
            transaction: transaction.clone(),
            payload: AiArtifactPayloadDescriptor::Mapping {
                mapping: MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::U8,
                    1,
                    1,
                    1,
                    transaction.source_id,
                    transaction.ai_revision,
                )
                .unwrap(),
            },
        },
    };
    assert!(wrong_storage.validate().is_err());

    let cancel = Message::CancelAiTransaction {
        transaction,
        reason: AiDiscardReason::Superseded,
    };
    assert_eq!(cancel.expected_fds(), 0);
    cancel.validate().unwrap();
    assert_ne!(
        AiArtifactKind::FaceSemanticMask,
        AiArtifactKind::BodySkinMask
    );
}

#[test]
fn ai_transaction_rejects_non_finite_transform_and_zero_identity() {
    let mut transaction = AiTransaction {
        model: TensorModel::Pose,
        request_id: 91,
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
        tensor_revision: 12,
        ai_revision: 14,
        auxiliary_revision: 8,
        transform: AiTransform {
            identity: 0,
            output_width: 640,
            output_height: 640,
            source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, f32::NAN],
        },
    };
    assert!(transaction.validate().is_err());
    transaction.transform.identity = 1;
    transaction.transform.source_from_output[5] = 0.0;
    transaction.validate().unwrap();
}

#[test]
fn socket_deadline_and_peer_exit_are_bounded() {
    let (waiting, peer) = ProtocolSocket::pair().unwrap();
    waiting.set_timeout(Duration::from_millis(50)).unwrap();
    let started = Instant::now();
    assert!(waiting.recv().is_err());
    let elapsed = started.elapsed();
    assert!(elapsed >= Duration::from_millis(25));
    assert!(elapsed < Duration::from_millis(500));

    drop(peer);
    let started = Instant::now();
    assert!(waiting.recv().is_err());
    assert!(started.elapsed() < Duration::from_millis(100));
}

#[test]
fn contract_version_is_eight_for_current_wire_contract() {
    assert_eq!(CONTRACT_VERSION, 8);
}

#[test]
fn source_rgb_statistics_contract_is_bounded_finite_and_identity_qualified() {
    let valid_region = SourceRgbStatisticsRegion::SourceRoi {
        x: u32::MAX - 31,
        y: 7,
        width: 31,
        height: 32,
    };
    valid_region.validate().unwrap();
    assert!(SourceRgbStatisticsRegion::SourceRoi {
        x: 0,
        y: 0,
        width: 32,
        height: 32,
    }
    .validate()
    .is_ok());
    for invalid in [
        SourceRgbStatisticsRegion::SourceRoi {
            x: 0,
            y: 0,
            width: 0,
            height: 1,
        },
        SourceRgbStatisticsRegion::SourceRoi {
            x: 0,
            y: 0,
            width: 33,
            height: 1,
        },
        SourceRgbStatisticsRegion::SourceRoi {
            x: u32::MAX,
            y: 0,
            width: 1,
            height: 1,
        },
        SourceRgbStatisticsRegion::SourceRoi {
            x: 0,
            y: u32::MAX,
            width: 1,
            height: 1,
        },
    ] {
        assert!(invalid.validate().is_err());
    }

    let statistics = SourceRgbStatistics {
        rgb: [0.125, 1.0, 65504.0],
        samples: 1024,
    };
    statistics.validate().unwrap();
    for invalid in [
        SourceRgbStatistics {
            rgb: [0.0; 3],
            samples: 0,
        },
        SourceRgbStatistics {
            rgb: [f32::NAN, 0.0, 0.0],
            samples: 1,
        },
        SourceRgbStatistics {
            rgb: [f32::INFINITY, 0.0, 0.0],
            samples: 1,
        },
        SourceRgbStatistics {
            rgb: [-0.001, 0.0, 0.0],
            samples: 1,
        },
        SourceRgbStatistics {
            rgb: [65504.1, 0.0, 0.0],
            samples: 1,
        },
    ] {
        assert!(invalid.validate().is_err());
    }

    let request = Message::GetSourceRgbStatistics {
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
        region: valid_region,
    };
    request.validate().unwrap();
    let roundtrip: Message =
        serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();
    assert_eq!(roundtrip, request);

    for zero_identity in [
        Message::GetSourceRgbStatistics {
            source_id: 0,
            source_revision: 3,
            source_analysis_revision: 5,
            region: SourceRgbStatisticsRegion::WholeSourceAnalysis,
        },
        Message::GetSourceRgbStatistics {
            source_id: 7,
            source_revision: 0,
            source_analysis_revision: 5,
            region: SourceRgbStatisticsRegion::WholeSourceAnalysis,
        },
        Message::GetSourceRgbStatistics {
            source_id: 7,
            source_revision: 3,
            source_analysis_revision: 0,
            region: SourceRgbStatisticsRegion::WholeSourceAnalysis,
        },
    ] {
        assert!(zero_identity.validate().is_err());
    }

    let response = Message::SourceRgbStatistics {
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
        statistics,
    };
    response.validate().unwrap();
    let roundtrip: Message =
        serde_json::from_value(serde_json::to_value(&response).unwrap()).unwrap();
    assert_eq!(roundtrip, response);
}

#[test]
fn skin_color_slots_preserve_wire_layout_signed_values_and_identity() {
    use pm_render_contract::{render_parameter_index as index, RenderParameterBlock,
        RENDER_PARAMETER_FLOATS, RENDER_SCHEMA_REVISION, AOT_PIPELINE_REVISION};
    assert_eq!((RENDER_SCHEMA_REVISION, AOT_PIPELINE_REVISION), (20, 35));
    assert_eq!((index::SKIN_TEMPERATURE, index::SKIN_TINT), (1745, 1746));
    assert_eq!(
        (
            index::SILKWORM,
            index::BODY_SLIM,
            index::LONG_LEGS,
            index::FADE,
            index::SOFT_GLOW,
            index::PORTRAIT_BLUR,
            index::COLOR_DISPERSION,
            index::RADIAL_BLUR
        ),
        (1747, 1748, 1749, 1750, 1751, 1752, 1753, 1754)
    );
    let neutral = RenderParameterBlock::default();
    assert_eq!(neutral.get(index::SKIN_TEMPERATURE).to_bits(), 0.0f32.to_bits());
    assert_eq!(neutral.get(index::SKIN_TINT).to_bits(), 0.0f32.to_bits());
    assert_eq!(RENDER_PARAMETER_FLOATS, 1920);
    assert_eq!(std::mem::size_of::<RenderParameterBlock>(), 1920 * 4);
    for slot in [index::SKIN_TEMPERATURE, index::SKIN_TINT] {
        for value in [-100.0, -37.5, 100.0] {
            let mut block = neutral;
            block.set(slot, value);
            block.validate().unwrap();
            assert!(!block.bitwise_eq(&neutral), "each skin effect must change render identity");
            let restored: RenderParameterBlock = serde_json::from_slice(&serde_json::to_vec(&block).unwrap()).unwrap();
            assert!(block.bitwise_eq(&restored));
            assert_eq!(restored.get(slot), value);
            for index in 0..RENDER_PARAMETER_FLOATS {
                if index != slot {
                    assert_eq!(block.get(index).to_bits(), neutral.get(index).to_bits());
                }
            }
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -100.01, 100.01] {
            let mut block = neutral;
            block.set(slot, value);
            assert!(block.validate().is_err());
        }
    }
}

#[test]
fn render_parameter_block_default_matches_public_neutral_slots() {
    use pm_render_contract::render_parameter_index as index;
    use pm_render_contract::RenderParameterBlock;
    let block = RenderParameterBlock::default();
    assert_eq!(block.get(index::SHARPEN_RADIUS), 1.0);
    assert_eq!(block.get(index::SHARPEN_DETAIL), 25.0);
    assert_eq!(block.get(index::KEEP_TEXTURE), 50.0);
    assert_eq!(block.get(index::GRAIN_SIZE), 1.0);
    assert_eq!(block.get(index::VIGNETTE_MID), 50.0);
    assert_eq!(block.get(index::CALIBRATION_MATRIX_BASE), 1.0);
    assert_eq!(block.get(index::CALIBRATION_MATRIX_BASE + 4), 1.0);
    assert_eq!(block.get(index::CALIBRATION_MATRIX_BASE + 8), 1.0);
}
