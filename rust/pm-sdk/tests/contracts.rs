use pm_sdk::{Backend, PreviewOptions, Recipe, SdkConfig, Session};
use std::path::PathBuf;
fn temp(name: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("pm-sdk-{name}-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
#[test]
fn default_session_never_discovers_a_checkout_or_starts_a_worker() {
    let session = Session::new(SdkConfig::default()).unwrap();
    let caps = session.capabilities();
    assert_eq!(caps.sdk_abi_version, 1);
    assert!(!caps.models_configured);
    assert!(!caps.cache_enabled);
    assert!(caps.renderer_identity.is_none());
    assert_eq!(caps.export_formats, ["jpg", "png", "tiff", "exr"]);
    assert_eq!(caps.pixel_format, "rgba8");
    assert_eq!(caps.color_space, "srgb");
    assert_eq!(caps.hdr_export.pixel_format, "rgba-f32");
    assert_eq!(caps.hdr_export.color_space, "linear-rec709-d65");
    assert_eq!(caps.hdr_export.reference_white_nits, 100.0);
    assert_eq!(caps.hdr_export.alpha_mode, "straight");
    assert_eq!(caps.hdr_export.source_decode_pixel_format, "rgba-f16");
    assert!(!caps.hdr_export.preview);
    let halide = caps.render_backends.iter().find(|b| b.backend == "halide").unwrap();
    assert!(!halide.compiled);
    assert!(halide.supported_scopes.is_empty());
    assert!(halide.limitations.iter().any(|limit| limit.contains("Retired")));
    let wgpu = caps.render_backends.iter().find(|b| b.backend == "wgpu").unwrap();
    assert_eq!(wgpu.compiled, cfg!(feature = "wgpu-backend"));
    assert_eq!(wgpu.supported_scopes.is_empty(), !wgpu.compiled);
    assert!(wgpu.limitations.iter().any(|limit| limit.contains("100MP")));
    let json = serde_json::to_value(caps).unwrap();
    assert!(json["rendererIdentity"].is_null());
    assert_eq!(json["hdrExport"]["sourceDecodePixelFormat"], "rgba-f16");
}
#[test]
fn cancellation_is_per_session_and_resettable() {
    let mut a = Session::new(SdkConfig::default()).unwrap();
    let mut b = Session::new(SdkConfig::default()).unwrap();
    let token = a.cancellation_token();
    token.cancel();
    assert!(a
        .render_preview(&Recipe::default(), PreviewOptions::default())
        .unwrap_err()
        .to_string()
        .contains("cancelled"));
    assert!(!b
        .render_preview(&Recipe::default(), PreviewOptions::default())
        .unwrap_err()
        .to_string()
        .contains("cancelled"));
    token.reset();
    assert!(!a
        .render_preview(&Recipe::default(), PreviewOptions::default())
        .unwrap_err()
        .to_string()
        .contains("cancelled"));
    a.close();
    a.close();
}
#[test]
fn recipes_reject_future_versions_and_invalid_curves() {
    let mut recipe = Recipe::default();
    recipe.version = 99;
    assert!(recipe.validate().is_err());
    recipe.version = 1;
    recipe.curves[0] = vec![(0.5, 0.5), (0.4, 0.4)];
    assert!(recipe.validate().is_err());
    recipe.curves[0] = vec![(0.0, 0.0), (1.0, f32::NAN)];
    assert!(recipe.validate().is_err());
    recipe.curves[0] = vec![(0.0, 0.0), (1.0, 1.0)];
    assert!(recipe.validate().is_ok());
}
#[test]
fn config_and_recipe_paths_are_relative_to_their_files() {
    let dir = temp("relative");
    std::fs::write(
        dir.join("sdk.json"),
        r#"{"modelsDir":"models","retouchModelsDir":"retouch","cacheDir":"cache","ortLibrary":"ort/libonnxruntime.so","renderBackend":"wgpu","backend":"cpu"}"#,
    )
    .unwrap();
    let cfg = SdkConfig::from_file(dir.join("sdk.json")).unwrap();
    assert_eq!(cfg.models_dir, Some(dir.join("models")));
    assert_eq!(cfg.ort_library, Some(dir.join("ort/libonnxruntime.so")));
    assert_eq!(cfg.cache_dir, Some(dir.join("cache")));
    assert_eq!(cfg.retouch_models_dir, Some(dir.join("retouch")));
    assert_eq!(cfg.backend, Backend::Cpu);
    std::fs::write(
        dir.join("recipe.json"),
        r#"{"version":1,"dcpProfilePath":"profile.dcp"}"#,
    )
    .unwrap();
    let recipe = Recipe::from_file(dir.join("recipe.json")).unwrap();
    assert_eq!(recipe.dcp_profile_path, Some(dir.join("profile.dcp")));
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn retouch_controls_are_opt_in_persisted_and_validated() {
    let controls: [(&str, fn(&mut Recipe) -> &mut f32); 9] = [
        ("retouchBlemish", |r| &mut r.params.retouch_blemish),
        ("retouchBlemishLegacy", |r| &mut r.params.retouch_blemish_legacy),
        ("retouchTexturedSmooth", |r| &mut r.params.retouch_textured_smooth),
        ("retouchNeutralGray", |r| &mut r.params.retouch_neutral_gray),
        ("retouchNasolabialFolds", |r| &mut r.params.retouch_nasolabial_folds),
        ("retouchFaceSkinUnify", |r| &mut r.params.retouch_face_skin_unify),
        ("retouchBodyHLSmooth", |r| &mut r.params.retouch_body_hlsmooth),
        ("retouchBodyNeutralGray", |r| &mut r.params.retouch_body_neutral_gray),
        ("retouchEyeRedness", |r| &mut r.params.retouch_eye_redness),
    ];
    let old: Recipe = serde_json::from_str(r#"{"version":1,"params":{"exposure":0.5}}"#).unwrap();
    for mut recipe in [Recipe::default(), serde_json::from_str(r#"{"version":1}"#).unwrap(), old] {
        recipe.validate().unwrap();
        for (key, field) in controls {
            assert_eq!(*field(&mut recipe), 0.0, "{key} must default to zero");
        }
    }
    // Distinct values catch accidental aliases when all controls are saved together.
    let mut recipe = Recipe::default();
    for (index, (_, field)) in controls.iter().enumerate() {
        *field(&mut recipe) = (index + 1) as f32 * 10.0;
    }
    recipe.validate().unwrap();
    let mut restored: Recipe = serde_json::from_str(&serde_json::to_string(&recipe).unwrap()).unwrap();
    restored.validate().unwrap();
    for (index, (key, field)) in controls.iter().enumerate() {
        assert_eq!(*field(&mut restored), (index + 1) as f32 * 10.0, "{key}");
    }
    for (key, field) in controls {
        for degree in [0.0, 0.5, 50.0, 100.0] {
            let mut recipe = Recipe::default();
            *field(&mut recipe) = degree;
            recipe.validate().unwrap();
            let json = serde_json::to_value(&recipe).unwrap();
            assert_eq!(json["params"][key].as_f64(), Some(f64::from(degree)), "{key}");
            let mut restored: Recipe = serde_json::from_value(json).unwrap();
            restored.validate().unwrap();
            for (other_key, other_field) in controls {
                assert_eq!(
                    *other_field(&mut restored),
                    if other_key == key { degree } else { 0.0 },
                    "{key} must persist independently of {other_key}"
                );
            }
        }
        for bad in [-1.0, 101.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut recipe = Recipe::default();
            *field(&mut recipe) = bad;
            assert!(recipe.validate().is_err(), "{key} accepted {bad}");
        }
    }
}
#[test]
fn retired_runtime_fields_are_rejected_at_every_json_boundary() {
    let dir = temp("retired-config");
    let path = dir.join("sdk.json");
    for field in ["runtimeDir", "workerPath", "runtime_dir", "worker_path"] {
        for value in [serde_json::Value::Null, serde_json::json!("/missing")] {
            let json = serde_json::json!({field: value}).to_string();
            let error = serde_json::from_str::<SdkConfig>(&json).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
            let error = SdkConfig::from_json_with_environment(&json).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
            std::fs::write(&path, json).unwrap();
            let error = SdkConfig::from_file(&path).unwrap_err();
            assert!(error.to_string().contains(field), "{error}");
        }
    }
    let json = serde_json::to_value(SdkConfig::default()).unwrap();
    assert!(json.get("runtimeDir").is_none());
    assert!(json.get("workerPath").is_none());
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn explicit_halide_configuration_reports_retirement_before_startup() {
    let config: SdkConfig = serde_json::from_str(r#"{"renderBackend":"halide"}"#).unwrap();
    let error = Session::new(config).err().expect("Halide must fail explicitly");
    assert!(error.to_string().contains("halide is retired"));
}
