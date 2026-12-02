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
    let mut session = Session::new(SdkConfig::default()).unwrap();
    let error = session.probe_backend().unwrap_err().to_string();
    assert!(error.contains("runtimeDir or workerPath"));
    let caps = session.capabilities();
    assert_eq!(caps.sdk_abi_version, 1);
    assert!(!caps.models_configured);
    assert!(!caps.cache_enabled);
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
        .probe_backend()
        .unwrap_err()
        .to_string()
        .contains("cancelled"));
    token.reset();
    assert!(!a
        .probe_backend()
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
    std::fs::create_dir(dir.join("runtime")).unwrap();
    std::fs::write(
        dir.join("sdk.json"),
        r#"{"runtimeDir":"runtime","modelsDir":"models","retouchModelsDir":"retouch","cacheDir":"cache","backend":"cpu"}"#,
    )
    .unwrap();
    let cfg = SdkConfig::from_file(dir.join("sdk.json")).unwrap();
    assert_eq!(cfg.runtime_dir, Some(dir.join("runtime")));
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
    let controls: [(&str, fn(&mut Recipe) -> &mut f32); 8] = [
        ("retouchBlemish", |r| &mut r.params.retouch_blemish),
        ("retouchTextured", |r| &mut r.params.retouch_textured),
        ("retouchNeutralGray", |r| &mut r.params.retouch_neutral_gray),
        ("retouchFlw", |r| &mut r.params.retouch_flw),
        ("retouchFaceSkinUnify", |r| &mut r.params.retouch_face_skin_unify),
        ("retouchBodyHLSmooth", |r| &mut r.params.retouch_body_hlsmooth),
        ("retouchBodyNeutralGray", |r| &mut r.params.retouch_body_neutral_gray),
        ("retouchEyeHxs", |r| &mut r.params.retouch_eye_hxs),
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
        *field(&mut recipe) = (index + 1) as f32 * 12.5;
    }
    recipe.validate().unwrap();
    let mut restored: Recipe = serde_json::from_str(&serde_json::to_string(&recipe).unwrap()).unwrap();
    restored.validate().unwrap();
    for (index, (key, field)) in controls.iter().enumerate() {
        assert_eq!(*field(&mut restored), (index + 1) as f32 * 12.5, "{key}");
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
fn invalid_runtime_manifest_is_rejected_before_execution() {
    let dir = temp("manifest");
    std::fs::write(dir.join("runtime.json"), r#"{"sdkAbiVersion":55}"#).unwrap();
    assert!(Session::new(SdkConfig {
        runtime_dir: Some(dir.clone()),
        ..Default::default()
    })
    .is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
