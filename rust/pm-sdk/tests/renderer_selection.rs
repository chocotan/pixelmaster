use pm_sdk::{Backend, RenderBackendKind, SdkConfig, Session};

#[test]
fn default_and_explicit_wgpu_are_lazy_without_worker_resources() {
    for render_backend in [None, Some(RenderBackendKind::Wgpu)] {
        for backend in [Backend::Auto, Backend::Cpu] {
            let session = Session::new(SdkConfig {
                runtime_dir: Some("/missing/retired-runtime".into()),
                worker_path: Some("/missing/must-not-spawn".into()),
                render_backend,
                backend,
                ..Default::default()
            }).unwrap();
            let caps = session.capabilities();
            assert!(caps.renderer_identity.is_none());
            assert!(session.revision_snapshot().unwrap().is_none());
            assert_eq!(session.config().backend, backend);
            assert_eq!(session.config().render_backend, render_backend);
        }
    }
}

#[test]
fn omitted_model_backend_is_cpu_and_explicit_auto_is_preserved() {
    assert_eq!(Backend::default(), Backend::Cpu);
    assert_eq!(SdkConfig::default().backend, Backend::Cpu);
    assert_eq!(SdkConfig::from_environment().backend, Backend::Cpu);
    for (json, expected) in [
        (r#"{}"#, Backend::Cpu),
        (r#"{"backend":"cpu"}"#, Backend::Cpu),
        (r#"{"backend":"auto"}"#, Backend::Auto),
    ] {
        let config = serde_json::from_str::<SdkConfig>(json).unwrap();
        let session = Session::new(config).unwrap();
        assert_eq!(session.config().backend, expected);
        assert!(session.capabilities().renderer_identity.is_none());
    }
}

#[test]
fn retired_halide_and_accelerator_configs_fail_without_starting_devices() {
    for json in [
        r#"{"renderBackend":"halide"}"#,
        r#"{"renderBackend":"halide","backend":"cpu","workerPath":"/missing"}"#,
        r#"{"renderBackend":"wgpu","backend":"cuda"}"#,
        r#"{"renderBackend":"wgpu","backend":"metal"}"#,
        r#"{"renderBackend":"wgpu","backend":"opencl"}"#,
    ] {
        let config = serde_json::from_str::<SdkConfig>(json).unwrap();
        assert!(Session::new(config).err().unwrap().to_string().contains("retired"));
    }
}
