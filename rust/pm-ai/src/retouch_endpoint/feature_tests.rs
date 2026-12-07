use super::*;

const FEATURES: [RetouchPreset; 5] = [RetouchPreset::FaceSkinUnify, RetouchPreset::EyeHxs,
    RetouchPreset::BodyNeutralGray, RetouchPreset::BodyHLSmooth, RetouchPreset::Flw];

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
    let mut cache = PreparedEndpoint::from_raw(&src, vec![0.8; 15], RetouchPreset::BodyNeutralGray)?;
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
fn feature_identities_and_phase2_presets_parse_cleanly() {
    for preset in FEATURES {
        assert_eq!(RetouchPreset::parse(preset.key()).unwrap(), preset);
        assert_eq!(preset.identity().model_sha256.len(), 64);
        assert_eq!(preset.identity().report_sha256.len(), 64);
        assert_eq!(preset.identity().reference_manifest_sha256.len(), 64);
        assert!(preset.relative_model_path().ends_with(".onnx"));
    }
    for key in [
        "body_skin_unify",
        "foot_veins",
        "stretch_marks",
        "tooth_repair",
        "eyelid_gen",
        "makeup_removal",
        "clavicle_enhance",
        "plump",
    ] {
        let p = RetouchPreset::parse(key).unwrap();
        assert_eq!(p.key(), key);
        assert_eq!(p.input_channels(), 4);
        assert!(p.relative_model_path().ends_with(".onnx"));
    }
}

#[test]
fn feature_degree_zero_does_not_initialize_any_provider() -> Result<()> {
    let src = SourceRgb::new(1, 1, vec![0.1, 0.4, 0.9])?;
    let mask = SourceMask::new(1, 1, vec![1.0])?;
    for preset in FEATURES {
        let mut model = RetouchEndpointModel { preset,
            paths: RetouchPaths::from_model("/nonexistent/feature.onnx"), session: None,
            prefer_cuda: true, execution_provider: None, cuda_fallback_reason: None,
            verified_stamp: None };
        assert_eq!(model.process(&src, 0.0)?, src);
        assert_eq!(model.process_masked(&src, &mask, None, 0.0)?, src);
        assert!(!model.session_loaded());
        assert_eq!(model.execution_provider(), None);
        if preset.input_channels() == 4 { assert!(model.prepare(&src).is_err()); }
        if preset == RetouchPreset::BodyHLSmooth {
            assert!(model.prepare_masked(&src, &mask, None).unwrap_err().to_string().contains("qualified only"));
        }
    }
    Ok(())
}
