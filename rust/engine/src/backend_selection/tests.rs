    use super::*;

    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

    fn temp_root() -> PathBuf {
        let base = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&base).unwrap();
        let root = base.join(format!(
            "pixelmaster-backend-selection-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        root
    }

    fn worker(root: &Path, backend: HalideBackend, body: &str) {
        write_executable(&root.join(backend.worker_name()), body);
    }

    fn write_executable(path: &Path, body: &str) {
        use std::io::Write;

        let mut file = std::fs::File::create(path).unwrap();
        write!(file, "#!/bin/sh\n{body}\n").unwrap();
        file.sync_all().unwrap();
        drop(file);
        let mut permissions = std::fs::metadata(path).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(path, permissions).unwrap();
        // Some Linux filesystems briefly retain ETXTBSY after a writer closes.
        // Keep parallel probe fixtures deterministic without changing product retries.
        std::thread::sleep(Duration::from_millis(5));
    }

    fn successful_probe(backend: HalideBackend) -> String {
        let (
            device_index,
            name,
            capability_major,
            capability_minor,
            ptx_target,
            platform_name,
            platform_vendor,
            device_vendor,
            device_type,
        ) = match backend {
            HalideBackend::Cuda => (0, "test CUDA", 12, 0, "sm_86", "", "", "NVIDIA", "gpu"),
            HalideBackend::Metal => (
                0,
                "Apple M3 Max",
                0,
                0,
                "",
                "Metal",
                "Apple",
                "Apple",
                "gpu",
            ),
            HalideBackend::Opencl => (
                0,
                "test OpenCL",
                0,
                0,
                "",
                "test platform",
                "test vendor",
                "test vendor",
                "gpu",
            ),
            HalideBackend::Cpu => (-1, "test CPU", 0, 0, "", "", "", "", "cpu"),
        };
        format!(
            "printf '%s\\n' '{{\"kind\":\"probe\",\"contract_version\":{},\"identity\":{{\"backend\":\"{backend}\",\"device_index\":{device_index},\"name\":\"{name}\",\"uuid\":\"0123456789abcdef0123456789abcdef\",\"compute_capability_major\":{capability_major},\"compute_capability_minor\":{capability_minor},\"cuda_driver_api_version\":13030,\"nvidia_kernel_driver\":\"610.57.04\",\"halide_target\":\"{}\",\"ptx_target\":\"{ptx_target}\",\"platform_name\":\"{platform_name}\",\"platform_vendor\":\"{platform_vendor}\",\"device_vendor\":\"{device_vendor}\",\"device_type\":\"{device_type}\"}}}}'",
            CONTRACT_VERSION,
            backend.target()
        )
    }

    #[test]
    fn packaged_workers_are_discovered_without_an_override() {
        let root = temp_root();
        let bundle = root.join("pixelmaster-gpui");
        let workers = bundle.join("halide-workers");
        std::fs::create_dir_all(&workers).unwrap();
        worker(&workers, HalideBackend::Cuda, "exit 9");
        worker(&workers, HalideBackend::Cpu, &successful_probe(HalideBackend::Cpu));
        let roots = candidate_roots(&bundle.join("pixelmaster-gpui"));
        let resolved = resolve_from_roots(&roots).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        assert_eq!(resolved.path, workers.join("pm-halide-worker-cpu"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn selection_falls_back_in_strict_backend_order() {
        let root = temp_root();
        worker(&root, HalideBackend::Cuda, "exit 9");
        worker(
            &root,
            HalideBackend::Opencl,
            &successful_probe(HalideBackend::Opencl),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Opencl);
        assert_eq!(resolved.path, root.join("pm-halide-worker-opencl"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn selection_rejects_mismatched_identity_and_reaches_cpu() {
        let root = temp_root();
        worker(
            &root,
            HalideBackend::Cuda,
            &successful_probe(HalideBackend::Cpu),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cpu_probe_requires_the_explicit_sse41_baseline() {
        let root = temp_root();
        let path = root.join(HalideBackend::Cpu.worker_name());
        let portable = successful_probe(HalideBackend::Cpu);
        write_executable(&path, &portable);
        let resolved = resolve_explicit_worker(&path, Some(HalideBackend::Cpu)).unwrap();
        assert_eq!(resolved.identity.halide_target, "x86-64-linux-sse41");
        for unsupported in ["host", "x86-64-linux-avx2-sse41"] {
            write_executable(
                &path,
                &portable.replace("x86-64-linux-sse41", unsupported),
            );
            assert!(resolve_explicit_worker(&path, Some(HalideBackend::Cpu)).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn incomplete_cuda_identity_is_rejected_before_cpu_fallback() {
        let root = temp_root();
        worker(
            &root,
            HalideBackend::Cuda,
            &format!(
                "printf '%s\\n' '{{\"kind\":\"probe\",\"contract_version\":{},\"identity\":{{\"backend\":\"cuda\",\"device_index\":0,\"name\":\"device\",\"uuid\":\"\",\"compute_capability_major\":12,\"compute_capability_minor\":0,\"cuda_driver_api_version\":0,\"nvidia_kernel_driver\":\"\",\"halide_target\":\"host-cuda-cuda_capability_86\",\"ptx_target\":\"sm_86\",\"device_vendor\":\"NVIDIA\",\"device_type\":\"gpu\"}}}}'",
                CONTRACT_VERSION
            ),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn incomplete_opencl_identity_is_rejected_before_cpu_fallback() {
        let root = temp_root();
        worker(
            &root,
            HalideBackend::Opencl,
            &format!(
                "printf '%s\\n' '{{\"kind\":\"probe\",\"contract_version\":{},\"identity\":{{\"backend\":\"opencl\",\"device_index\":0,\"name\":\"device\",\"uuid\":\"\",\"compute_capability_major\":0,\"compute_capability_minor\":0,\"cuda_driver_api_version\":0,\"nvidia_kernel_driver\":\"\",\"halide_target\":\"host-opencl\",\"ptx_target\":\"\"}}}}'",
                CONTRACT_VERSION
            ),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cold_start_budget_applies_to_known_backends_and_unclassified_override() {
        let root = temp_root();
        // A misleading filename must not classify an explicit override's backend.
        let path = root.join(HalideBackend::Cpu.worker_name());
        for expected in [None, Some(HalideBackend::Opencl)] {
            let backend = expected.unwrap_or(HalideBackend::Opencl);
            write_executable(&path, &format!("sleep 2.1\n{}", successful_probe(backend)));
            let started = Instant::now();
            let resolved = resolve_explicit_worker(&path, expected).unwrap();
            assert_eq!(resolved.backend, backend);
            assert!(started.elapsed() > Duration::from_secs(2));
            assert!(started.elapsed() < probe_deadline(expected));
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pipe_deadline_reports_the_actual_startup_budget() {
        for expected in [
            None,
            Some(HalideBackend::Opencl),
            Some(HalideBackend::Cpu),
            Some(HalideBackend::Cuda),
        ] {
            let budget = probe_deadline(expected);
            let seconds = match expected {
                Some(HalideBackend::Cpu | HalideBackend::Cuda) => 2,
                _ => 20,
            };
            assert_eq!(budget, Duration::from_secs(seconds));
            let mut reader = std::io::Cursor::new(b"untrusted output");
            let error = drain_pipe(
                &mut reader,
                &mut Vec::new(),
                "stdout",
                Instant::now(),
                budget,
            )
            .unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("backend probe exceeded the {seconds}-second deadline")
            );
            assert_eq!(reader.position(), 0);
        }
    }

    #[test]
    fn timed_out_probe_is_reaped() {
        let root = temp_root();
        let path = root.join("slow-worker");
        let pid_file = root.join("pid");
        write_executable(
            &path,
            &format!(
                "printf '%s' $$ > '{}'\n{}\nsleep 30",
                pid_file.display(),
                successful_probe(HalideBackend::Opencl)
            ),
        );
        let started = Instant::now();
        let error = probe_worker(&path, None).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "backend probe exceeded the {}-second deadline",
                OPENCL_PROBE_DEADLINE.as_secs()
            )
        );
        assert!(started.elapsed() >= OPENCL_PROBE_DEADLINE);
        assert!(started.elapsed() < OPENCL_PROBE_DEADLINE + Duration::from_secs(1));
        let pid: libc::pid_t = std::fs::read_to_string(&pid_file).unwrap().parse().unwrap();
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn escaped_descendant_cannot_hold_probe_pipes_open() {
        let root = temp_root();
        let path = root.join("escaped-worker");
        let escaped_pid_file = root.join("escaped-pid");
        write_executable(
            &path,
            &format!(
                "setsid sh -c 'printf %s $$ > {}; sleep 30' &\nfor attempt in $(seq 1 100); do test -s '{}' && break; sleep 0.01; done\ntest -s '{}' || exit 8\n{}",
                escaped_pid_file.display(),
                escaped_pid_file.display(),
                escaped_pid_file.display(),
                successful_probe(HalideBackend::Cpu)
            ),
        );
        let started = Instant::now();
        let identity = probe_worker(&path, Some(HalideBackend::Cpu)).unwrap();
        assert_eq!(identity.backend, "cpu");
        assert!(started.elapsed() < Duration::from_secs(1));
        for _ in 0..100 {
            if escaped_pid_file.is_file() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let escaped_pid: libc::pid_t = std::fs::read_to_string(&escaped_pid_file)
            .unwrap()
            .parse()
            .unwrap();
        unsafe {
            libc::kill(escaped_pid, libc::SIGKILL);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn oversized_probe_output_is_rejected() {
        let root = temp_root();
        let path = root.join("noisy-worker");
        write_executable(&path, "head -c 70000 /dev/zero");
        let error = probe_worker(&path, None).unwrap_err();
        assert!(
            error.to_string().contains("output limit"),
            "unexpected oversized-probe error: {error:#}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exact_probe_output_limit_is_not_classified_as_overflow() {
        let root = temp_root();
        let path = root.join("exact-limit-worker");
        write_executable(&path, "head -c 65536 /dev/zero");
        let error = probe_worker(&path, None).unwrap_err();
        let rendered = error.to_string();
        assert!(
            rendered.contains("valid worker response"),
            "unexpected exact-limit error: {error:#}"
        );
        assert!(!rendered.contains("output limit"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn continuously_writing_probe_is_bounded_and_reaped() {
        let root = temp_root();
        let path = root.join("continuous-noisy-worker");
        let pid_file = root.join("continuous-noisy-pid");
        write_executable(
            &path,
            &format!(
                "printf '%s' $$ > {}\nwhile :; do printf '0123456789abcdef'; done",
                pid_file.display()
            ),
        );
        let started = Instant::now();
        let error = probe_worker(&path, None).unwrap_err();
        assert!(
            error.to_string().contains("output limit"),
            "unexpected continuous-probe error: {error:#}"
        );
        assert!(started.elapsed() < Duration::from_secs(1));
        let pid: libc::pid_t = std::fs::read_to_string(&pid_file).unwrap().parse().unwrap();
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_probe_does_not_echo_worker_controlled_stderr() {
        let root = temp_root();
        let path = root.join("stderr-worker");
        write_executable(&path, "printf '%s' \"$0\" >&2; exit 9");
        let error = probe_worker(&path, None).unwrap_err();
        let rendered = format!("{error:#}");
        assert!(rendered.contains("backend probe exited"));
        assert!(!rendered.contains("/proc/"));
        assert!(!rendered.contains("stderr-worker"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn backend_probe_spawn_errors_do_not_expose_internal_proc_fd_paths() {
        let error = match ProbeChild::spawn(Path::new("/proc/self/fd/2147483647")) {
            Ok(_) => panic!("invalid proc-fd path unexpectedly spawned"),
            Err(error) => error,
        };
        let rendered = format!("{error:#}");
        assert!(rendered.contains("failed to launch backend probe"));
        assert!(!rendered.contains("/proc/"));
    }

    #[test]
    fn backend_order_and_names_are_stable() {
        assert_eq!(
            HalideBackend::ORDERED,
            [
                HalideBackend::Cuda,
                HalideBackend::Metal,
                HalideBackend::Opencl,
                HalideBackend::Cpu
            ]
        );
        assert_eq!(HalideBackend::Cuda.worker_name(), "pm-halide-worker-cuda");
        assert_eq!(HalideBackend::Metal.worker_name(), "pm-halide-worker-metal");
        assert_eq!(
            HalideBackend::Opencl.worker_name(),
            "pm-halide-worker-opencl"
        );
        assert_eq!(HalideBackend::Cpu.worker_name(), "pm-halide-worker-cpu");
    }

    #[test]
    fn metal_backend_is_selected_before_cpu_and_validates_identity() {
        let root = temp_root();
        worker(
            &root,
            HalideBackend::Metal,
            &successful_probe(HalideBackend::Metal),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Metal);
        assert_eq!(resolved.path, root.join("pm-halide-worker-metal"));
        assert_eq!(resolved.identity.platform_name, "Metal");
        std::fs::remove_dir_all(root).unwrap();
    }
