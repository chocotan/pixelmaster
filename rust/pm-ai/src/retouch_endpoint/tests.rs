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
            RetouchPreset::Textured,
            RetouchPreset::NeutralGray,
            RetouchPreset::Blemish,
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
            let ep = if cuda {
                crate::session::accelerated_providers(true).into_iter().next().map(|(_, p)| p)
            } else {
                None
            };
            accelerated.session = Some(retouch_session_builder_with_ep(ep)?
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
        for preset in [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish] {
            for prefer_cuda in [false, true] {
                let mut model = RetouchEndpointModel { preset,
                    paths: RetouchPaths::from_model("/nonexistent/not-a-model.onnx"), session: None,
                    prefer_cuda, execution_provider: None, cuda_fallback_reason: None,
                    verified_stamp: None };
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
        for preset in [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish] {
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
        assert!(PreparedEndpoint::from_raw(&source(), vec![0.0, f32::INFINITY, 0.0], RetouchPreset::NeutralGray).is_err());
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
        let prepared = PreparedEndpoint::from_raw(&source(), vec![0.2, 0.6, 0.8], RetouchPreset::NeutralGray).unwrap();
        for d in [0.0, 25.0, 50.0, 75.0, 100.0] {
            let out = prepared.at(d).unwrap();
            for c in 0..3 {
                let expected = prepared.source.pixels[c] + (prepared.endpoint.pixels[c]-prepared.source.pixels[c])*(d/100.0);
                assert!((out.pixels[c]-expected).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn wrong_model_artifact_is_rejected_without_ort() {
        let path = std::env::temp_dir().join(format!("pm-retouch-wrong-model-{}.onnx", std::process::id()));
        let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        use std::io::Write;
        file.write_all(b"not an ONNX artifact").unwrap();
        drop(file);
        for preset in [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish] {
            assert!(verify_model(&path, preset).is_err());
        }
        // Exact owned fixture path, never a computed host project path.
        assert_eq!(path.parent(), Some(std::env::temp_dir().as_path()));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn fixed_preset_identities_are_distinct_and_only_three_presets_parse() {
        let presets = [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish];
        for (i, preset) in presets.iter().enumerate() {
            assert_eq!(RetouchPreset::parse(preset.key()).unwrap(), *preset);
            for other in &presets[..i] {
                assert_ne!(preset.identity().model_sha256, other.identity().model_sha256);
                assert_ne!(preset.identity().report_sha256, other.identity().report_sha256);
            }
        }
        assert!(RetouchPreset::parse("blemish_v5").is_err());
        assert_ne!(RetouchPreset::Blemish.identity().reference_manifest_sha256, REFERENCE_MANIFEST_SHA);
    }
