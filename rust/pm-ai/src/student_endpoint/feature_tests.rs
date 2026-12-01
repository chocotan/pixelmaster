use super::*;

const FEATURES: [StudentPreset; 5] = [StudentPreset::FaceSkinUnify, StudentPreset::EyeHxs,
    StudentPreset::BodyNeutralGray, StudentPreset::BodyHLSmooth, StudentPreset::Flw];

#[test]
fn feature_masks_validate_dimensions_values_and_zero_padding() -> Result<()> {
    for pixels in [vec![], vec![f32::NAN], vec![-0.1], vec![1.1]] {
        assert!(SourceMask::new(1, 1, pixels).is_err());
    }
    let src = SourceRgb::new(2, 1, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6])?;
    let mask = SourceMask::new(2, 1, vec![0.25, 1.0])?;
    let x = pack_masked_nchw(&src, &mask)?;
    assert_eq!(x.dim(), (1, 4, 16, 16));
    assert_eq!(x[[0, 3, 0, 0]], 0.25);
    assert_eq!(x[[0, 3, 0, 1]], 1.0);
    assert_eq!(x[[0, 3, 0, 2]], 0.0);
    assert_eq!(x[[0, 3, 15, 15]], 0.0);
    assert_eq!(x[[0, 0, 15, 15]], 0.4);
    assert!(pack_masked_nchw(&src, &SourceMask::new(1, 2, vec![0.0, 1.0])?).is_err());
    Ok(())
}

#[test]
fn body_neutral_degree_uses_same_cached_mask_saturation() -> Result<()> {
    let src = SourceRgb::new(5, 1, vec![0.2; 15])?;
    let mut cache = PreparedEndpoint::from_raw(&src, vec![0.8; 15], StudentPreset::BodyNeutralGray)?;
    cache.endpoint.pixels[..3].copy_from_slice(&src.pixels[..3]);
    cache.blend_mask = Some(SourceMask::new(5, 1, vec![0.0, 0.1, 0.25, 0.75, 1.0])?);
    for d in 0..=100 {
        let out = cache.at(d as f32)?;
        for (i, &m) in cache.blend_mask().unwrap().pixels().iter().enumerate() {
            let ratio = if m == 0.0 { 0.0 } else { (2.0*m*d as f32/100.0).min(1.0)/(2.0*m).min(1.0) };
            assert!((out.pixels()[3*i] - (0.2 + 0.6*ratio)).abs() < 1e-6);
        }
    }
    assert!((cache.at(50.0)?.pixels()[12] - 0.8).abs() < 1e-7);
    Ok(())
}

#[test]
fn feature_identities_parse_but_failed_body_skin_unify_is_not_allowed() {
    for preset in FEATURES {
        assert_eq!(StudentPreset::parse(preset.key()).unwrap(), preset);
        assert_eq!(preset.identity().model_sha256.len(), 64);
        assert_eq!(preset.identity().report_sha256.len(), 64);
        assert_eq!(preset.identity().teacher_manifest_sha256.len(), 64);
        assert!(preset.relative_model_path().ends_with(".onnx"));
    }
    assert!(StudentPreset::parse("body_skin_unify").is_err());
}

#[test]
fn feature_degree_zero_does_not_initialize_any_provider() -> Result<()> {
    let src = SourceRgb::new(1, 1, vec![0.1, 0.4, 0.9])?;
    let mask = SourceMask::new(1, 1, vec![1.0])?;
    for preset in FEATURES {
        let mut model = StudentEndpointModel { preset,
            paths: StudentPaths::from_model("/nonexistent/feature.onnx"), session: None,
            prefer_cuda: true, execution_provider: None, cuda_fallback_reason: None };
        assert_eq!(model.process(&src, 0.0)?, src);
        assert_eq!(model.process_masked(&src, &mask, None, 0.0)?, src);
        assert!(!model.session_loaded());
        assert_eq!(model.execution_provider(), None);
        if preset.input_channels() == 4 { assert!(model.prepare(&src).is_err()); }
        if preset == StudentPreset::BodyHLSmooth {
            assert!(model.prepare_masked(&src, &mask, None).unwrap_err().to_string().contains("qualified only"));
        }
    }
    Ok(())
}

fn float_sha(pixels: &[f32]) -> String {
    let mut h = Sha256::new();
    for value in pixels { h.update(value.to_le_bytes()); }
    format!("{:x}", h.finalize())
}

/// Python uses the actual consumers and installed ORT, with the same pinned
/// model/report/teacher allowlist instead of replaying thousands of pair commits.
#[test]
#[ignore = "requires PM_FEATURE_ROOT, PM_FEATURE_OUTPUT, ORT_DYLIB_PATH and Python numpy/onnxruntime"]
fn fixed_features_real_ort_python_reference() -> Result<()> {
    let root = PathBuf::from(std::env::var("PM_FEATURE_ROOT")?);
    let output = PathBuf::from(std::env::var("PM_FEATURE_OUTPUT")?);
    std::fs::create_dir_all(&output)?;
    let python = std::env::var("PM_FEATURE_PYTHON").unwrap_or_else(|_| "python3".into());
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/student_endpoint/runtime_reference.py");
    ensure!(std::process::Command::new(python).arg(script).arg(&root).arg(&output).status()?.success(), "Python reference failed");
    let fixtures: Value = serde_json::from_reader(File::open(output.join("reference.json"))?)?;
    let index: Value = serde_json::from_reader(File::open(root.join("exports/feature-students-strength100-index.json"))?)?;
    let width = fixtures["width"].as_u64().context("fixture width")? as usize;
    let height = fixtures["height"].as_u64().context("fixture height")? as usize;
    let read_floats = |name: &str| -> Result<Vec<f32>> {
        let bytes = std::fs::read(output.join(name))?;
        ensure!(bytes.len() % 4 == 0, "invalid float fixture");
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let src = SourceRgb::new(width, height, read_floats("source.f32")?)?;
    let mask = SourceMask::new(width, height, read_floats("mask.f32")?)?;
    let preserved = SourceMask::new(width, height, read_floats("preserved.f32")?)?;
    let zero = SourceMask::new(width, height, vec![0.0; width*height])?;
    let accelerated = std::env::var("PM_FEATURE_ACCELERATED").as_deref() == Ok("1");
    let require_cuda = std::env::var("PM_FEATURE_REQUIRE_CUDA").as_deref() == Ok("1");
    let mut results = Vec::new();
    for preset in FEATURES {
        let expected = index["models"].as_array().unwrap().iter().find(|m| m["preset"] == preset.key()).unwrap();
        assert_eq!(expected["model_sha256"], preset.identity().model_sha256);
        assert_eq!(expected["export_report"]["sha256"], preset.identity().report_sha256);
        assert_eq!(expected["model_bytes"], preset.model_bytes());
        assert_eq!(expected["model"], preset.relative_model_path());
        let paths = StudentPaths::from_model(root.join(preset.relative_model_path()));
        let started = std::time::Instant::now();
        let mut model = if accelerated { StudentEndpointModel::new_accelerated(preset, paths.clone())? }
                        else { StudentEndpointModel::new_research(preset, paths.clone())? };
        let verify_ms = started.elapsed().as_secs_f64()*1000.0;
        assert_eq!(model.process_masked(&src, &mask, Some(&preserved), 0.0)?, src);
        assert!(!model.session_loaded());
        let prepared = model.prepare_masked_unqualified_sizes(&src, &mask, Some(&preserved))?;
        ensure!(!require_cuda || model.execution_provider() == Some(StudentExecutionProvider::Cuda), "CUDA was required: {:?}", model.cuda_fallback_reason());
        let mut max_error = 0.0f32;
        let mut exact_hashes = 0;
        let mut degree_hashes = Vec::new();
        for degree in 0..=100 {
            let actual = prepared.at(degree as f32)?;
            let reference = read_floats(&format!("{}-{degree}.f32", preset.key()))?;
            assert_eq!(actual.pixels().len(), reference.len());
            let mut degree_error = 0.0f32;
            for (i, (&a, &b)) in actual.pixels().iter().zip(&reference).enumerate() {
                degree_error = degree_error.max((a-b).abs());
                if mask.pixels()[i/3] == 0.0 || preserved.pixels()[i/3] > 0.0 { assert_eq!(a, src.pixels()[i]); }
            }
            max_error = max_error.max(degree_error);
            ensure!(degree_error <= 1e-5, "{} degree{degree} Python error {degree_error}", preset.key());
            let actual_sha = float_sha(actual.pixels());
            let reference_sha = float_sha(&reference);
            assert_eq!(fixtures["models"][preset.key()]["degree_sha256"][degree.to_string()], reference_sha);
            if actual_sha == reference_sha { exact_hashes += 1; }
            degree_hashes.push(serde_json::json!({"degree":degree,"rust_sha256":actual_sha,"python_sha256":reference_sha,"max_abs":degree_error}));
        }
        let zero_cache = model.prepare_masked_unqualified_sizes(&src, &zero, None)?;
        for d in [0.0, 1.0, 25.0, 50.0, 75.0, 100.0] { assert_eq!(zero_cache.at(d)?, src); }
        // Negative pinning checks use existing files and fail before loading ORT.
        let mut wrong_report = paths.clone();
        wrong_report.report = root.join(StudentPreset::FaceSkinUnify.relative_model_path()).with_extension("onnx.export.json");
        if preset != StudentPreset::FaceSkinUnify { assert!(StudentEndpointModel::new_research(preset, wrong_report).is_err()); }
        let mut wrong_teacher = paths;
        wrong_teacher.teacher_manifest = Some(root.join("FEATURE_MODELS.md"));
        assert!(StudentEndpointModel::new_research(preset, wrong_teacher).is_err());
        results.push(serde_json::json!({"preset":preset.key(),"model_sha256":preset.identity().model_sha256,
            "report_sha256":preset.identity().report_sha256,"teacher_sha256":preset.identity().teacher_manifest_sha256,
            "provider":format!("{:?}",model.execution_provider()),"cuda_fallback_reason":model.cuda_fallback_reason(),
            "verification_ms":verify_ms,"max_absolute_error":max_error,"exact_degree_hashes":exact_hashes,
            "zero_mask_exact":true,"protected_pixels_exact":true,"degree_probes":degree_hashes}));
    }
    let report = serde_json::json!({"status":"passed","width":width,"height":height,
        "ort_library":std::env::var("ORT_DYLIB_PATH").ok(),"source_sha256":float_sha(src.pixels()),
        "scope":"fixed odd-size native tensor probes; non512 HLSmooth explicitly unqualified; actual installed ORT and real Python consumers; 101 degrees per model",
        "results":results});
    std::fs::write(output.join("results.json"), serde_json::to_vec_pretty(&report)?)?;
    eprintln!("Feature runtime evidence: {}", output.join("results.json").display());
    Ok(())
}
