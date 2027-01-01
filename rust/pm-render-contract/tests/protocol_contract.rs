use pm_render_contract::{
    AiArtifactDescriptor, AiArtifactKind, AiArtifactPayloadDescriptor, AiTransaction, AiTransform,
    ElementType, MappingDescriptor, MappingRole, ReadOnlyTensorBundle, RenderExtent,
    SealedTensorBundle, SidecarKind, SidecarRevisions, SourceEncoding, SourceMetadata,
    SourceRgbStatistics, SourceRgbStatisticsRegion, TensorBundleDescriptor, TensorDirection,
    TensorModel, TensorSlotDescriptor, CONTRACT_VERSION, MAX_PREVIEW_PIXELS, MAX_RENDER_SIDECARS,
    U1_EXTENTS,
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
fn ai_mask_rejects_tensor_storage() {
    let tensor =
        MappingDescriptor::tight(MappingRole::AiTensor, ElementType::F32, 1, 1, 1, 7, 1).unwrap();
    assert!(SidecarKind::AiMask.validate_capacity(tensor).is_err());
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
    assert!(SidecarKind::Geometry.validate_capacity(padded).is_err());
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
fn ai_transaction_validates_tensor_and_artifact_identity() {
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
    transaction.validate().unwrap();

    let input = TensorBundleDescriptor {
        byte_len: 48,
        source_id: 7,
        source_revision: 3,
        revision: 9,
        slots: vec![tensor_slot(0, 0, vec![1, 3, 2, 2])],
    };
    transaction
        .validate_bundle(&input, TensorDirection::Input)
        .unwrap();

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
    transaction
        .validate_bundle(&output, TensorDirection::Output)
        .unwrap();

    let tensor_artifact = AiArtifactDescriptor {
        kind: AiArtifactKind::DetectionTensors,
        transaction: transaction.clone(),
        payload: AiArtifactPayloadDescriptor::Tensor { bundle: output },
    };
    tensor_artifact.validate().unwrap();
    let wrong_storage = AiArtifactDescriptor {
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
    };
    assert!(wrong_storage.validate().is_err());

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
fn viewport_contract_version_is_eight() {
    assert_eq!(CONTRACT_VERSION, 8);
}

#[test]
fn source_rgb_statistics_contract_is_bounded_and_finite() {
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
}
