use super::*;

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
