use pm_sdk::{Backend, RenderBackendKind, SdkConfig, Session};
use std::{path::PathBuf, process::Command};

// Child processes keep environment fixtures isolated from parallel tests.
#[test]
fn environment_configuration_boundaries() {
    let case = std::env::var("PM_CONFIG_ENV_CASE").ok();
    match case.as_deref() {
        Some("retired") => {
            let name = std::env::var("PM_CONFIG_ENV_RETIRED").unwrap();
            for error in [
                SdkConfig::from_environment().unwrap_err(),
                SdkConfig::from_json_with_environment(r#"{"renderBackend":"wgpu"}"#).unwrap_err(),
            ] {
                let message = error.to_string();
                assert!(
                    message.contains(&name) && message.contains("retired"),
                    "{message}"
                );
            }
        }
        Some("default") => {
            let config = SdkConfig::default();
            assert_eq!(config.backend, Backend::Cpu);
            assert_eq!(config.render_backend, None);
            assert_eq!(config.pipeline_cache_slot, None);
            assert!(config.models_dir.is_none());
            assert!(config.retouch_models_dir.is_none());
            assert!(config.cache_dir.is_none());
            assert!(config.ort_library.is_none());
            let parsed = serde_json::from_str::<SdkConfig>("{}").unwrap();
            assert_eq!(
                serde_json::to_value(&parsed).unwrap(),
                serde_json::to_value(&config).unwrap()
            );
        }
        Some("valid") => {
            let config = SdkConfig::from_environment().unwrap();
            assert_eq!(config.backend, Backend::Cpu);
            assert_eq!(config.models_dir, Some(PathBuf::from("env-models")));
            assert_eq!(
                config.retouch_models_dir,
                Some(PathBuf::from("env-retouch"))
            );
            assert_eq!(config.cache_dir, Some(PathBuf::from("env-cache")));
            assert_eq!(config.ort_library, Some(PathBuf::from("env-ort")));
            let patched = SdkConfig::from_json_with_environment(
                r#"{"modelsDir":"json-models","backend":"auto","renderBackend":"wgpu","pipelineCacheSlot":"worker"}"#,
            ).unwrap();
            assert_eq!(patched.models_dir, Some(PathBuf::from("json-models")));
            assert_eq!(patched.retouch_models_dir, config.retouch_models_dir);
            assert_eq!(patched.cache_dir, config.cache_dir);
            assert_eq!(patched.ort_library, config.ort_library);
            assert_eq!(patched.backend, Backend::Auto);
            assert_eq!(patched.render_backend, Some(RenderBackendKind::Wgpu));
            let mut lazy = patched;
            lazy.cache_dir = None;
            let session = Session::new(lazy).unwrap();
            assert!(session.capabilities().renderer_identity.is_none());
            assert!(session.revision_snapshot().unwrap().is_none());
        }
        Some(other) => panic!("unknown environment case: {other}"),
        None => {
            let run = |case: &str, retired: Option<(&str, &str)>| {
                let mut child = Command::new(std::env::current_exe().unwrap());
                child
                    .args([
                        "--exact",
                        "environment_configuration_boundaries",
                        "--nocapture",
                    ])
                    .env("PM_CONFIG_ENV_CASE", case)
                    .env("PM_AI_CPU", "1")
                    .env("PM_MODELS", "env-models")
                    .env("PM_RETOUCH_MODELS", "env-retouch")
                    .env("PM_AI_CACHE_DIR", "env-cache")
                    .env("ORT_DYLIB_PATH", "env-ort")
                    .env_remove("PM_RENDER_BACKEND")
                    .env_remove("PM_RUNTIME_DIR")
                    .env_remove("PM_HALIDE_WORKER");
                if case == "default" {
                    child
                        .env("PM_RUNTIME_DIR", "/missing/retired-runtime")
                        .env("PM_HALIDE_WORKER", "/missing/retired-worker")
                        .env("PM_RENDER_BACKEND", "invalid");
                }
                if let Some((name, value)) = retired {
                    child.env("PM_CONFIG_ENV_RETIRED", name).env(name, value);
                }
                let output = child.output().unwrap();
                assert!(
                    output.status.success(),
                    "{case} {retired:?}:\n{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            };
            run("default", None);
            run("valid", None);
            for name in ["PM_RUNTIME_DIR", "PM_HALIDE_WORKER"] {
                for value in ["", "/missing/retired-resource"] {
                    run("retired", Some((name, value)));
                }
            }
        }
    }
}
