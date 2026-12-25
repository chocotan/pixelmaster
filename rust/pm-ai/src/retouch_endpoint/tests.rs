use super::*;

    fn source() -> SourceRgb { SourceRgb::new(1, 1, vec![0.1, 0.4, 0.9]).unwrap() }

    /// Run in a separate process for each ORT library / CUDA visibility choice.
    #[test]
    #[ignore = "requires PM_RETOUCH_MODELS, PM_RETOUCH_TEST_IMAGE, ORT_DYLIB_PATH and PM_RETOUCH_PERFORMANCE_OUTPUT"]
    fn accelerated_runtime_provider_accuracy_and_speed() -> Result<()> {
        use std::time::Instant;
        let models = PathBuf::from(std::env::var("PM_RETOUCH_MODELS")?);
        let image_path = PathBuf::from(std::env::var("PM_RETOUCH_TEST_IMAGE")?);
        let output = PathBuf::from(std::env::var("PM_RETOUCH_PERFORMANCE_OUTPUT")?);
        std::fs::create_dir_all(&output)?;
        let edge: u32 = std::env::var("PM_RETOUCH_BENCH_EDGE").unwrap_or_else(|_| "576".into()).parse()?;
        ensure!((64..=1024).contains(&edge), "benchmark edge must be 64..=1024");
        let image = image::open(&image_path)?.resize_exact(edge, edge - 47, image::imageops::FilterType::Triangle).to_rgb32f();
        let src = SourceRgb::new(image.width() as usize, image.height() as usize, image.into_raw())?;
        let require_cuda = std::env::var("PM_RETOUCH_REQUIRE_CUDA").as_deref() == Ok("1");
        let mut results = Vec::new();
        for preset in [
            RetouchPreset::FaceTexturedSmooth,
            RetouchPreset::FaceNeutralGray,
            RetouchPreset::FaceBlemishLegacy,
        ] {
            let paths = crate::model_paths::resolve_retouch_paths(&models, preset.key());
            let mut cpu = RetouchEndpointModel::new_research(preset, paths.clone())?;
            let mut accelerated = RetouchEndpointModel::new_accelerated(preset, paths.clone())?;
            assert_eq!(accelerated.execution_provider(), None);
            assert_eq!(accelerated.process(&src, 0.0)?, src);
            assert!(!accelerated.session_loaded());
            let started = Instant::now();
            let reference = cpu.prepare(&src)?;
            let cpu_first_ms = started.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(cpu.execution_provider(), Some(RetouchExecutionProvider::Cpu));
            let started = Instant::now();
            let actual = accelerated.prepare(&src)?;
            let accelerated_first_ms = started.elapsed().as_secs_f64() * 1000.0;
            let cuda = accelerated.execution_provider() == Some(RetouchExecutionProvider::Cuda);
            ensure!(!require_cuda || cuda, "CUDA required, got CPU: {:?}", accelerated.cuda_fallback_reason());
            assert_eq!(accelerated.cuda_fallback_reason().is_none(), cuda);
            let mut max_error = 0.0f32;
            let mut absolute_error = 0.0f64;
            let mut squared_error = 0.0f64;
            let mut max_u8_error = 0i32;
            for (&a, &b) in reference.endpoint().pixels().iter().zip(actual.endpoint().pixels()) {
                let d = (a - b).abs();
                max_error = max_error.max(d);
                absolute_error += d as f64;
                squared_error += (d as f64).powi(2);
                max_u8_error = max_u8_error.max(((a * 255.0).round() as i32 - (b * 255.0).round() as i32).abs());
            }
            ensure!(max_error <= 1e-4 && max_u8_error <= 1, "CPU/CUDA endpoint error {max_error}, u8 {max_u8_error}");
            if !cuda { assert_eq!(reference.endpoint(), actual.endpoint()); }
            let mut cpu_ms = Vec::new();
            let mut accelerated_ms = Vec::new();
            for _ in 0..3 {
                let started = Instant::now();
                std::hint::black_box(cpu.prepare(&src)?);
                cpu_ms.push(started.elapsed().as_secs_f64() * 1000.0);
                let started = Instant::now();
                std::hint::black_box(accelerated.prepare(&src)?);
                accelerated_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            // Profile the identical production builder separately from timings.
            // First inference above exercises the unmodified public constructor.
            accelerated.session.take();
            let (ep, cuda_dev) = if cuda {
                match crate::session::accelerated_providers(true).into_iter().next() {
                    Some((crate::session::AcceleratedProvider::Cuda, p)) => {
                        (Some(p), crate::session::active_cuda_device_id())
                    }
                    Some((_, p)) => (Some(p), None),
                    None => (None, None),
                }
            } else {
                (None, None)
            };
            accelerated.session = Some(retouch_session_builder_with_ep(ep, cuda_dev)?
                .with_profiling(output.join(preset.key())).map_err(|e| anyhow::anyhow!("profiling: {e:?}"))?
                .commit_from_file(&paths.model).map_err(|e| anyhow::anyhow!("profile session: {e:?}"))?);
            let profiled = accelerated.prepare(&src)?;
            assert_eq!(actual.endpoint(), profiled.endpoint());
            let profile_path = accelerated.session()?.end_profiling()
                .map_err(|e| anyhow::anyhow!("end profiling: {e:?}"))?;
            let events: Vec<Value> = serde_json::from_reader(File::open(&profile_path)?)?;
            let mut providers = std::collections::BTreeMap::<String, usize>::new();
            let mut cuda_convolutions = 0;
            for event in &events {
                if let Some(provider) = event["args"]["provider"].as_str() {
                    *providers.entry(provider.to_owned()).or_default() += 1;
                    if provider == "CUDAExecutionProvider" && event["args"]["op_name"].as_str().is_some_and(|op| op.contains("Conv")) {
                        cuda_convolutions += 1;
                    }
                }
            }
            if cuda {
                ensure!(cuda_convolutions > 0, "no CUDA convolution nodes in actual ORT profile");
            } else {
                ensure!(!providers.contains_key("CUDAExecutionProvider") && providers.contains_key("CPUExecutionProvider"), "invalid CPU fallback profile");
            }
            let mut cpu_sorted = cpu_ms.clone();
            let mut accelerated_sorted = accelerated_ms.clone();
            cpu_sorted.sort_by(f64::total_cmp);
            accelerated_sorted.sort_by(f64::total_cmp);
            let result = serde_json::json!({
                "preset": preset.key(), "model_sha256": preset.identity().model_sha256,
                "provider": if cuda { "CUDAExecutionProvider" } else { "CPUExecutionProvider" },
                "cuda_fallback_reason": accelerated.cuda_fallback_reason(),
                "profile": profile_path, "profile_node_providers": providers, "cuda_convolutions": cuda_convolutions,
                "cpu_first_prepare_ms": cpu_first_ms, "accelerated_first_prepare_ms": accelerated_first_ms,
                "cpu_prepare_ms": cpu_ms, "accelerated_prepare_ms": accelerated_ms,
                "cpu_median_ms": cpu_sorted[1], "accelerated_median_ms": accelerated_sorted[1],
                "speedup": cpu_sorted[1] / accelerated_sorted[1],
                "max_absolute_error": max_error, "mean_absolute_error": absolute_error / src.pixels().len() as f64,
                "rmse": (squared_error / src.pixels().len() as f64).sqrt(), "max_u8_error": max_u8_error,
            });
            eprintln!("{result}");
            results.push(result);
        }
        let report = serde_json::json!({
            "status": "passed", "requires_cuda": require_cuda,
            "ort_library": std::env::var("ORT_DYLIB_PATH").ok(),
            "cuda_visible_devices": std::env::var("CUDA_VISIBLE_DEVICES").ok(),
            "pm_ai_cpu": std::env::var("PM_AI_CPU").ok(), "image": image_path,
            "image_sha256": file_sha(&image_path)?, "width": src.width(), "height": src.height(),
            "timing_scope": "prepare: pack + synchronous ORT inference/transfers + crop/clip + owned endpoint; 1 cold then 3 warm calls, profile excluded",
            "results": results,
        });
        std::fs::write(output.join("results.json"), serde_json::to_vec_pretty(&report)?)?;
        Ok(())
    }

    #[test]
    fn degree_zero_never_loads_ort_or_model() {
        // Bypass artifact construction solely for this unit test: any accidental
        // session initialization would try to open a deliberately nonexistent path.
        for preset in [RetouchPreset::FaceTexturedSmooth, RetouchPreset::FaceNeutralGray, RetouchPreset::FaceBlemishLegacy] {
            for prefer_cuda in [false, true] {
                let mut model = RetouchEndpointModel { preset,
                    paths: RetouchPaths::from_model("/nonexistent/not-a-model.onnx"), session: None,
                    prefer_cuda, cuda_device_override: None, strict_gpu: false,
                    execution_provider: None, cuda_fallback_reason: None,
                    verified_model: None, inference_ms: 0.0,
                    cache_dir: None, cache_store: None, warmed_shapes: Default::default() };
                let src = source();
                assert_eq!(model.process(&src, 0.0).unwrap(), src);
                assert!(!model.session_loaded());
                assert_eq!(model.execution_provider(), None);
                assert_eq!(model.cuda_fallback_reason(), None);
            }
        }
    }

    #[test]
    fn endpoint_is_clipped_then_mixed_without_second_mask_or_linear_light() {
        let src = source();
        for preset in [RetouchPreset::FaceTexturedSmooth, RetouchPreset::FaceNeutralGray, RetouchPreset::FaceBlemishLegacy] {
            let prepared = PreparedEndpoint::from_raw(&src, vec![-1.0, 0.8, 2.0], preset).unwrap();
            assert_eq!(prepared.preset(), preset);
            assert_eq!(prepared.at(0.0).unwrap(), src);
            assert_eq!(prepared.at(100.0).unwrap().pixels(), &[0.0, 0.8, 1.0]);
            let half = prepared.at(50.0).unwrap();
            for (a, b) in half.pixels().iter().zip([0.05, 0.6, 0.95]) { assert!((a-b).abs() < 1e-7); }
            let mut detached = prepared.at(100.0).unwrap();
            detached.pixels[0] = 0.7;
            assert_eq!(prepared.at(100.0).unwrap().pixels()[0], 0.0);
        }
    }

    #[test]
    fn degree_rejects_out_of_range_and_nonfinite() {
        for d in [-1.0, 101.0, f32::NAN, f32::INFINITY] { assert!(validate_degree(d).is_err()); }
        for d in [0.0, 25.0, 50.0, 75.0, 100.0] { assert!(validate_degree(d).is_ok()); }
    }

    #[test]
    fn source_and_endpoint_reject_bad_inputs() {
        assert!(SourceRgb::new(0, 1, vec![]).is_err());
        assert!(SourceRgb::new(1, 1, vec![0.0]).is_err());
        assert!(SourceRgb::new(1, 1, vec![0.0, f32::NAN, 1.0]).is_err());
        assert!(SourceRgb::new(1, 1, vec![0.0, 1.1, 1.0]).is_err());
        assert!(PreparedEndpoint::from_raw(&source(), vec![0.0, f32::INFINITY, 0.0], RetouchPreset::FaceNeutralGray).is_err());
    }

    #[test]
    fn padding_repeats_edge_and_preserves_rgb_planar_layout() {
        let src = SourceRgb::new(2, 1, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        let x = pack_nchw(&src).unwrap();
        assert_eq!(x.dim(), (1, 3, 16, 16));
        assert_eq!(x[[0, 0, 0, 0]], 0.1);
        assert_eq!(x[[0, 1, 0, 0]], 0.2);
        assert_eq!(x[[0, 2, 0, 0]], 0.3);
        assert_eq!(x[[0, 0, 15, 15]], 0.4);
        assert_eq!(x[[0, 1, 15, 15]], 0.5);
        assert_eq!(x[[0, 2, 15, 15]], 0.6);
        let data = x.as_slice().unwrap();
        assert_eq!(unpack_endpoint(&src, 16, 16, data).unwrap(), src.pixels);
    }

    #[test]
    fn arbitrary_odd_size_is_only_padded_and_cropped() {
        let src = SourceRgb::new(19, 33, vec![0.25; 19*33*3]).unwrap();
        let tensor = pack_nchw(&src).unwrap();
        assert_eq!(tensor.dim(), (1, 3, 48, 32));
        let raw = unpack_endpoint(&src, 48, 32, tensor.as_slice().unwrap()).unwrap();
        assert_eq!(raw, src.pixels);
    }

    #[test]
    fn full_100_degree_slider_is_linear_and_cached() {
        let prepared = PreparedEndpoint::from_raw(&source(), vec![0.2, 0.6, 0.8], RetouchPreset::FaceNeutralGray).unwrap();
        for d in [0.0, 25.0, 50.0, 75.0, 100.0] {
            let out = prepared.at(d).unwrap();
            for c in 0..3 {
                let expected = prepared.source.pixels[c] + (prepared.endpoint.pixels[c]-prepared.source.pixels[c])*(d/100.0);
                assert!((out.pixels[c]-expected).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn preset_keys_parse_and_unsupported_versions_are_rejected() {
        let presets = [RetouchPreset::FaceTexturedSmooth, RetouchPreset::FaceNeutralGray, RetouchPreset::FaceBlemishLegacy];
        for preset in presets {
            assert_eq!(RetouchPreset::parse(preset.key()).unwrap(), preset);
        }
        assert!(RetouchPreset::parse("blemish_v5").is_err());
    }

    #[test]
    fn detects_cuda_oom_messages() {
        assert!(is_cuda_oom_message(
            "Non-zero status code returned while running Concat node. Status Message: bfc_arena.cc:359 void* onnxruntime::BFCArena::AllocateRawInternal Failed to allocate memory for requested buffer of size 265814016"
        ));
        assert!(is_cuda_oom_message("CUDA out of memory"));
        assert!(is_cuda_oom_message("CUDNN_STATUS_ALLOC_FAILED"));
        assert!(!is_cuda_oom_message("invalid input tensor shape"));
    }

    #[test]
    fn optimized_cache_path_tracks_model_file_path_and_stamp() -> Result<()> {
        let base = digest_tests::TestDirectory::new("legacy-cache-path")?;
        let cache_dir = base.path.join("cache");
        let ort_dummy = base.path.join("libonnxruntime.so");
        std::fs::write(&ort_dummy, b"ort")?;

        let model_path = base.path.join("hair_flyaway.onnx");
        std::fs::write(&model_path, b"v2-bytes")?;
        let mut model = RetouchEndpointModel::new_research(
            RetouchPreset::HairFlyaway, RetouchPaths::from_model(&model_path),
        )?;
        let first = model.optimized_cache_path_with_runtime(&cache_dir, "CUDAExecutionProvider", &ort_dummy)?;
        let second = model.optimized_cache_path_with_runtime(&cache_dir, "CUDAExecutionProvider", &ort_dummy)?;
        assert_eq!(first, second, "unchanged ONNX must hit the same ORT cache path");

        // Replacing or appending ONNX bytes must invalidate stale compiled .ort cache.
        std::fs::write(&model_path, b"v3-updated-onnx-bytes")?;
        model.actual_model_sha256()?;
        let third = model.optimized_cache_path_with_runtime(&cache_dir, "CUDAExecutionProvider", &ort_dummy)?;
        assert_ne!(first, third, "updated ONNX file must invalidate stale compiled .ort cache");
        Ok(())
    }

    #[test]
    fn canonical_prewarm_shapes_match_stage_contracts_and_reject_2048() -> Result<()> {
        let base = std::env::temp_dir().join(format!("pm-ai-prewarm-shape-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base)?;
        let model_path = base.join("model.onnx");
        std::fs::write(&model_path, b"dummy-onnx-a")?;
        let paths = RetouchPaths::from_model(&model_path);

        let mut eye = RetouchEndpointModel::new_research(RetouchPreset::EyeRedness, paths.clone())?;
        assert_eq!(eye.canonical_prewarm_shape(), (256, 256));
        let flw = RetouchEndpointModel::new_research(RetouchPreset::FaceWrinkles, paths.clone())?;
        assert_eq!(flw.canonical_prewarm_shape(), (512, 512));
        let roi_blemish = RetouchEndpointModel::new_research(RetouchPreset::FaceBlemishLegacy, paths.clone())?;
        assert_eq!(roi_blemish.canonical_prewarm_shape(), (1024, 1024));
        let tiled = RetouchEndpointModel::new_research(RetouchPreset::FaceTexturedSmooth, paths.clone())?;
        assert_eq!(tiled.canonical_prewarm_shape(), (832, 832));

        // 2048px speculative dummy must be rejected explicitly.
        assert!(eye.prewarm_shape(2048, 2048).is_err());

        // Real model SHA updates if file replaced in place.
        let sha_before = eye.actual_model_sha256()?;
        std::fs::write(&model_path, b"dummy-onnx-b")?;
        let sha_after = eye.actual_model_sha256()?;
        assert_ne!(sha_before, sha_after);

        // LRU prune on optimized-retouch/ keeps newer peer provider artifacts intact.
        let cache_dir = base.join("cache");
        let opt_dir = cache_dir.join("optimized-retouch");
        std::fs::create_dir_all(&opt_dir)?;
        let old_cpu = opt_dir.join("qsf-cpu.ort");
        let new_cuda = opt_dir.join("qsf-cuda.ort");
        std::fs::write(&old_cpu, vec![1u8; 4096])?;
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&new_cuda, vec![2u8; 4096])?;
        let removed = RetouchEndpointModel::prune_optimized_ort_cache(&cache_dir, 5000)?;
        assert_eq!(removed, 1);
        assert!(!old_cpu.exists());
        assert!(new_cuda.exists(), "newer sibling provider .ort must survive LRU prune");

        let _ = std::fs::remove_dir_all(&base);
        Ok(())
    }

    #[test]
    fn preserved_soft_transition_locks_iris_core_and_blends_sclera_rim() -> Result<()> {
        assert_eq!(PRESERVED_CORE_THRESHOLD, 0.85);
        assert_eq!(preserve_keep_edit(0.0), 1.0);
        assert_eq!(preserve_keep_edit(PRESERVED_CORE_THRESHOLD), 0.0);
        assert_eq!(preserve_keep_edit(1.0), 0.0);
        let k_low = preserve_keep_edit(0.20);
        let k_mid = preserve_keep_edit(0.425);
        let k_high = preserve_keep_edit(0.75);
        assert!(k_low < 1.0 && k_low > k_mid && k_mid > k_high && k_high > 0.0);

        // Simulated eye ROI: px0=unmasked, px1=sclera(0.0), px2=rim(0.425), px3=iris core(0.85), px4=iris center(1.0).
        let src = SourceRgb::new(
            5,
            1,
            vec![
                0.80, 0.40, 0.40, // px0
                0.90, 0.65, 0.65, // px1 (red sclera)
                0.88, 0.62, 0.62, // px2 (limbus transition rim)
                0.22, 0.16, 0.12, // px3 (iris core edge)
                0.15, 0.10, 0.08, // px4 (iris center)
            ],
        )?;
        let mask = SourceMask::new(5, 1, vec![0.0, 1.0, 1.0, 1.0, 1.0])?;
        let preserved = SourceMask::new(5, 1, vec![0.0, 0.0, 0.425, 0.85, 1.0])?;
        let mut endpoint = vec![
            0.0, 0.0, 0.0,    // px0 unmasked
            0.90, 0.85, 0.85, // px1 sclera redness removed
            0.88, 0.82, 0.82, // px2 rim redness removed
            0.80, 0.80, 0.80, // px3 noisy network leak inside core
            0.90, 0.90, 0.90, // px4 noisy network leak inside iris center
        ];
        apply_preserved_endpoint_transition(&src, &mask, Some(&preserved), &mut endpoint);

        for px in [0usize, 3, 4] {
            for c in 0..3 {
                assert_eq!(endpoint[px * 3 + c], src.pixels()[px * 3 + c], "px{px} ch{c} leaked");
            }
        }
        assert_eq!(endpoint[3..6], [0.90, 0.85, 0.85]);
        assert!((endpoint[7] - 0.72).abs() < 1e-5, "rim edit must smooth-blend, got {}", endpoint[7]);
        Ok(())
    }

    #[test]
    fn wrinkles_v2_preset_paths_and_multihead_telemetry_match_contracts() -> Result<()> {
        let wrinkles = RetouchPreset::parse("face_wrinkles")?;
        assert_eq!(wrinkles, RetouchPreset::FaceWrinkles);
        assert_eq!(wrinkles.key(), "face_wrinkles");
        assert_eq!(wrinkles.input_channels(), 4);
        assert_eq!(wrinkles.output_channels(), 3);
        assert_eq!(wrinkles.model_bytes(), 10_514_378);
        assert_eq!(wrinkles.relative_model_path(), "exports/retouch/face_wrinkles.onnx");

        let multi = RetouchPreset::FaceBlemish;
        assert_eq!(multi.input_channels(), 4);
        assert_eq!(multi.output_channels(), 6);
        assert_eq!(multi.model_bytes(), 27_636_076);
        assert_eq!(RetouchPreset::EyeRedness.model_bytes(), 24_750_465);

        let base = std::env::temp_dir().join(format!("pm-ai-retouch-telemetry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let retouch_dir = base.join("retouch");
        std::fs::create_dir_all(&retouch_dir)?;
        let dummy_wrinkles = retouch_dir.join("face_wrinkles.onnx");
        std::fs::write(&dummy_wrinkles, vec![7u8; 4096])?;

        let resolved = crate::model_paths::resolve_retouch_paths(&base, "face_wrinkles");
        assert_eq!(resolved.model, dummy_wrinkles);

        let model = RetouchEndpointModel::new_accelerated(RetouchPreset::FaceWrinkles, resolved)?;
        let t = model.telemetry();
        assert_eq!(t.preset, RetouchPreset::FaceWrinkles);
        assert_eq!(t.input_channels, 4);
        assert_eq!(t.output_channels, 3);
        assert_eq!(t.model_weight_bytes, 4096);
        assert!(t.estimated_workspace_bytes >= 32 * 1024 * 1024);
        assert_eq!(
            t.estimated_resident_bytes,
            4096 * 2 + t.estimated_workspace_bytes
        );
        assert_eq!(t.execution_provider, None);
        assert!(t.prefers_cuda);
        if std::env::var_os("PM_AI_CPU").is_none() {
            assert_eq!(t.cuda_device_id, crate::session::active_cuda_device_id());
        }

        let _ = std::fs::remove_dir_all(&base);
        Ok(())
    }

    #[test]
    #[ignore = "requires local ml/exports/retouch ONNX models and CUDA ORT dylib"]
    fn multihead_eye_hxs_and_wrinkles_v2_cuda_execution_contract() -> Result<()> {
        let exports = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/exports");
        let w = 64usize;
        let h = 64usize;
        let mut rgb = Vec::with_capacity(w * h * 3);
        let mut mask = Vec::with_capacity(w * h);
        let mut iris_core = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                rgb.push(0.75);
                rgb.push(0.55);
                rgb.push(0.52);
                let in_mask = x >= 8 && x < 56 && y >= 8 && y < 56;
                mask.push(if in_mask { 1.0 } else { 0.0 });
                let d = ((x as f32 - 32.0).hypot(y as f32 - 32.0)) / 10.0;
                let pres = if d <= 0.65 {
                    1.0
                } else if d <= 1.25 {
                    (1.25 - d) / 0.60 * 0.70
                } else {
                    0.0
                };
                iris_core.push(pres.clamp(0.0, 1.0));
            }
        }
        let src = SourceRgb::new(w, h, rgb)?;
        let m = SourceMask::new(w, h, mask)?;
        let pres = SourceMask::new(w, h, iris_core)?;

        let multi_paths = crate::model_paths::resolve_retouch_paths(&exports, "face_blemish");
        let mut multi = RetouchEndpointModel::new_accelerated(RetouchPreset::FaceBlemish, multi_paths)?;
        let out_multi = multi.prepare_multihead_6ch(&src, &m, Some(&pres))?;
        assert_eq!(out_multi.repair_rgb.len(), w * h * 3);
        assert_eq!(out_multi.tri_masks.len(), w * h * 3);
        let multi_tel = multi.telemetry();
        assert_eq!(multi_tel.output_channels, 6);
        assert_eq!(multi_tel.model_weight_bytes, RetouchPreset::FaceBlemish.model_bytes());
        assert_eq!(multi.execution_provider(), Some(RetouchExecutionProvider::Cuda));

        let eye_paths = crate::model_paths::resolve_retouch_paths(&exports, "eye_redness");
        let mut eye = RetouchEndpointModel::new_accelerated(RetouchPreset::EyeRedness, eye_paths)?;
        let out_eye = eye.prepare_masked(&src, &m, Some(&pres))?;
        for (idx, &p) in pres.pixels().iter().enumerate() {
            if p >= PRESERVED_CORE_THRESHOLD {
                for c in 0..3 {
                    assert_eq!(
                        out_eye.endpoint().pixels()[idx * 3 + c],
                        src.pixels()[idx * 3 + c],
                        "EyeHxs core leak at px={idx}"
                    );
                }
            }
        }
        assert_eq!(eye.execution_provider(), Some(RetouchExecutionProvider::Cuda));

        let wr_paths = crate::model_paths::resolve_retouch_paths(&exports, "face_wrinkles");
        let mut wr = RetouchEndpointModel::new_accelerated(RetouchPreset::FaceWrinkles, wr_paths)?;
        let out_wr = wr.prepare_masked(&src, &m, None)?;
        assert_eq!(out_wr.endpoint().pixels().len(), w * h * 3);
        assert_eq!(wr.execution_provider(), Some(RetouchExecutionProvider::Cuda));
        assert_eq!(wr.telemetry().model_weight_bytes, RetouchPreset::FaceWrinkles.model_bytes());

        // Batched GPU inference must match single-item prepare_masked outputs identically.
        let mut rgb2 = Vec::with_capacity(w * h * 3);
        for i in 0..(w * h) {
            rgb2.push(((i % 64) as f32 / 64.0) * 0.5 + 0.25);
            rgb2.push(0.42);
            rgb2.push(0.38);
        }
        let src2 = SourceRgb::new(w, h, rgb2)?;
        let seq0 = wr.prepare_masked(&src, &m, None)?;
        let seq1 = wr.prepare_masked(&src2, &m, None)?;
        let batch = wr.prepare_masked_batch(&[(&src, &m, None), (&src2, &m, None)])?;
        assert_eq!(batch.len(), 2);
        for (idx, (a, b)) in seq0.endpoint().pixels().iter().zip(batch[0].endpoint().pixels().iter()).enumerate() {
            assert!((a - b).abs() <= 1e-4, "batch[0] mismatch at {idx}: {a} vs {b}");
        }
        for (idx, (a, b)) in seq1.endpoint().pixels().iter().zip(batch[1].endpoint().pixels().iter()).enumerate() {
            assert!((a - b).abs() <= 1e-4, "batch[1] mismatch at {idx}: {a} vs {b}");
        }
        Ok(())
    }
