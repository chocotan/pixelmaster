    use super::*;
    use pm_render_contract::{ElementType, MappingDescriptor, MappingRole};
    use std::os::unix::process::CommandExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

    fn test_temp_root() -> PathBuf {
        let root = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&root).expect("create client-test temp root");
        root
    }

    fn snapshot(generation: u64) -> RevisionSnapshot {
        RevisionSnapshot {
            source_id: 9,
            source_revision: 1,
            source_analysis_revision: 1,
            ai_revision: 0,
            geometry_revision: 0,
            curve_revision: 0,
            sidecars: Default::default(),
            schema_revision: 1,
            aot_revision: 1,
            params_revision: generation,
            generation,
        }
    }

    #[test]
    fn worker_spawn_errors_do_not_expose_internal_execution_paths() {
        use std::os::unix::fs::PermissionsExt;

        let root = test_temp_root().join(format!(
            "pixelmaster-worker-spawn-error-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        let worker = root.join("invalid-worker");
        std::fs::write(&worker, b"#!/definitely/missing/pixelmaster-interpreter\n").unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o700)).unwrap();
        let error = spawn_transport(&worker).unwrap_err();
        let rendered = format!("{error:#}");
        assert!(rendered.contains("failed to spawn Halide worker"));
        assert!(!rendered.contains(worker.to_string_lossy().as_ref()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn forced_termination_kills_and_reaps_the_worker_process_group() {
        let root = test_temp_root().join(format!(
            "pixelmaster-worker-group-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        let descendant_pid_file = root.join("descendant-pid");
        let script = format!(
            "sleep 30 & printf '%s' $! > '{}'; wait",
            descendant_pid_file.display()
        );
        let mut command = Command::new("/bin/sh");
        command
            .arg("-c")
            .arg(script)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0);
        let mut child = command.spawn().unwrap();
        for _ in 0..100 {
            if descendant_pid_file.is_file() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let descendant: libc::pid_t = std::fs::read_to_string(&descendant_pid_file)
            .unwrap()
            .parse()
            .unwrap();
        force_terminate_child_before(&mut child, Instant::now() + Duration::from_secs(1));
        assert!(child.try_wait().unwrap().is_some());
        for _ in 0..100 {
            if unsafe { libc::kill(descendant, 0) } < 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(unsafe { libc::kill(descendant, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn only_explicit_retryable_renderer_failures_use_fault_restart() {
        for code in [ErrorCode::Deadline, ErrorCode::RendererUnavailable] {
            assert!(WorkerAttemptError {
                code,
                retryable: true,
                detail: String::new(),
            }
            .requires_fault_restart());
        }
        for (code, retryable) in [
            (ErrorCode::RendererUnavailable, false),
            (ErrorCode::MappingCapacity, true),
            (ErrorCode::BadDescriptor, true),
            (ErrorCode::StaleRevision, true),
        ] {
            assert!(!WorkerAttemptError {
                code,
                retryable,
                detail: String::new(),
            }
            .requires_fault_restart());
        }
    }

    #[test]
    fn full_canvas_portraiture_preparation_has_a_bounded_export_budget() {
        use pm_render_contract::render_parameter_index as index;
        let extent = RenderExtent::preview(1024, 1024).unwrap();
        let first = RenderRegion::export_tile(extent, 0, 0, 4688, 7028, 0).unwrap();
        let later = RenderRegion::export_tile(extent, 1024, 1024, 4688, 7028, 0).unwrap();
        let whole = RenderRegion::preview(extent);
        let mut parameters = RenderParameterBlock::default();
        assert_eq!(adjusted_export_deadline(first, &parameters), Duration::from_secs(5));
        parameters.set(index::SKIN_SMOOTH, 85.0);
        assert_eq!(adjusted_export_deadline(first, &parameters), Duration::from_secs(30));
        assert_eq!(adjusted_export_deadline(later, &parameters), Duration::from_secs(30));
        assert_eq!(adjusted_export_deadline(whole, &parameters), Duration::from_secs(5));
        parameters.set(index::SKIN_SMOOTH, 0.0);
        parameters.set(index::NEUTRAL_GRAY_STEREOSCOPIC, 70.0);
        assert_eq!(adjusted_export_deadline(later, &parameters), Duration::from_secs(30));
        assert_eq!(PREVIEW_DEADLINE, Duration::from_millis(250));
        assert_eq!(CACHE_DEADLINE, Duration::from_secs(2));
    }

    #[test]
    fn only_authenticated_opencl_portraiture_gets_the_device_compile_budget() {
        use pm_render_contract::render_parameter_index as index;
        let extent = RenderExtent::preview(128, 96).unwrap();
        let first = RenderRegion::export_tile(extent, 0, 0, 4688, 7028, 0).unwrap();
        let later = RenderRegion::export_tile(extent, 128, 96, 4688, 7028, 0).unwrap();
        let whole = RenderRegion::preview(extent);
        for (region, ordinary) in [
            (first, EXPORT_TILE_DEADLINE),
            (later, EXPORT_TILE_DEADLINE),
            (whole, EXPORT_TILE_DEADLINE),
            (whole, ADJUSTED_PREVIEW_DEADLINE),
        ] {
            for feature in [index::SKIN_SMOOTH, index::NEUTRAL_GRAY_STEREOSCOPIC] {
                for value in [0.0, 0.00001, -0.00001, 85.0, -70.0] {
                    let mut parameters = RenderParameterBlock::default();
                    parameters.set(feature, value);
                    // HDR/output format and exposure do not select the compile budget.
                    parameters.set(index::HDR_ENABLED, 1.0);
                    parameters.set(index::EXPORT_HDR, 1.0);
                    parameters.set(index::EXPOSURE, 2.0);
                    for backend in [None, Some(HalideBackend::Cpu), Some(HalideBackend::Cuda), Some(HalideBackend::Opencl)] {
                        let budget = adjusted_render_deadline(backend, region, &parameters, ordinary);
                        let expected = if backend == Some(HalideBackend::Opencl) && value.abs() > 0.00001 {
                            Duration::from_secs(120)
                        } else {
                            ordinary
                        };
                        assert_eq!(budget, expected);
                        assert!(budget <= Duration::from_secs(120));
                    }
                }
            }
        }
        let mut parameters = RenderParameterBlock::default();
        parameters.set(index::SKIN_SMOOTH, 85.0);
        for (width, height) in [(49, 96), (128, 49), (49, 49), (50, 50)] {
            let region = RenderRegion::preview(RenderExtent::preview(width, height).unwrap());
            assert_eq!(
                adjusted_render_deadline(Some(HalideBackend::Opencl), region, &parameters, ADJUSTED_PREVIEW_DEADLINE),
                Duration::from_secs(if width > 49 && height > 49 { 120 } else { 30 }),
            );
        }
        assert_eq!(PREVIEW_DEADLINE, Duration::from_millis(250));
        assert_eq!(CACHE_DEADLINE, Duration::from_secs(2));
    }

    #[test]
    fn ai_worker_round_trips_use_the_two_second_cache_deadline() {
        assert_eq!(CACHE_DEADLINE, Duration::from_secs(2));
    }

    #[test]
    fn frame_response_maps_exact_generation_and_rejects_stale_response() {
        let mut lifecycle = Lifecycle::default();
        lifecycle.open_source(snapshot(1)).unwrap();
        lifecycle.worker_ready().unwrap();
        lifecycle.begin_render(snapshot(2)).unwrap();
        let descriptor =
            MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 1, 1, 4, 9, 2).unwrap();
        let frame = SealedMemfd::create("pm-client-frame", descriptor, &[1, 2, 3, 255]).unwrap();
        let packet = Packet {
            request_id: 7,
            message: Message::Frame {
                snapshot: snapshot(2),
                descriptor,
            },
            fds: vec![frame.into_fd()],
        };
        let mapped = validate_frame_response(
            &mut lifecycle,
            7,
            snapshot(2),
            RenderExtent::preview(1, 1).unwrap(),
            ElementType::U8,
            packet,
        )
        .map_err(AttemptError::into_error)
        .unwrap();
        assert_eq!(mapped.as_slice(), &[1, 2, 3, 255]);
        assert_eq!(lifecycle.state(), RendererState::Ready);

        lifecycle.begin_render(snapshot(3)).unwrap();
        let stale_descriptor = MappingDescriptor {
            revision: 2,
            ..descriptor
        };
        let stale = SealedMemfd::create("pm-client-stale-frame", stale_descriptor, &[4, 5, 6, 255])
            .unwrap();
        let stale_packet = Packet {
            request_id: 8,
            message: Message::Frame {
                snapshot: snapshot(2),
                descriptor: stale_descriptor,
            },
            fds: vec![stale.into_fd()],
        };
        assert!(validate_frame_response(
            &mut lifecycle,
            8,
            snapshot(3),
            RenderExtent::preview(1, 1).unwrap(),
            ElementType::U8,
            stale_packet,
        )
        .is_err());
        assert_eq!(lifecycle.state(), RendererState::Rendering);
    }
