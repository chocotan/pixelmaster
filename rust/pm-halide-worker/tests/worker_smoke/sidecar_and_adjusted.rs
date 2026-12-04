#[cfg(feature = "halide-aot")]
use super::*;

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

