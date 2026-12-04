#[cfg(feature = "halide-aot")]
use super::*;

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

