use super::*;
use crate::retouch::effect_pyramid::*;

fn fixture() -> tempfile::TempDir {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/native-v8/effect-cache");
    fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

#[test]
fn cold_model_digest_uses_verified_store_and_rejects_changed_missing_or_replaced_weights() {
    let dir = fixture();
    let model = dir.path().join("fixture.onnx");
    let external = dir.path().join("fixture.onnx.data");
    fs::write(&model, b"model-a").unwrap();
    fs::write(&external, b"weights-a").unwrap();
    let hub = SessionCacheHub::new(Some(dir.path()));
    assert!(hub.model_digests_verified(&model).is_none(), "cold lookup must not hash unverified weights");
    assert!(hub.model_digests.lock().unwrap().is_empty());
    let actual = hub.model_digests(&model).unwrap();
    let cold = SessionCacheHub::new(Some(dir.path()));
    assert_eq!(cold.model_digests_verified(&model), Some(actual));
    let mtime = fs::metadata(&external).unwrap().modified().unwrap();
    fs::write(&external, b"weights-b").unwrap();
    fs::File::options().write(true).open(&external).unwrap().set_modified(mtime).unwrap();
    assert!(cold.model_digests_verified(&model).is_none(), "ctime must reject a restored mtime");
    let updated = hub.model_digests(&model).unwrap();
    assert_eq!(updated.0, actual.0, "raw model digest must survive an external-only edit");
    assert_ne!(updated.1, actual.1);
    assert_eq!(cold.model_digests_verified(&model), Some(updated));
    fs::remove_file(&external).unwrap();
    assert!(cold.model_digests_verified(&model).is_none());
    hub.model_digests(&model).unwrap();
    fs::write(&model, b"model-b").unwrap();
    assert!(cold.model_digests_verified(&model).is_none());
    fs::remove_file(&model).unwrap();
    assert!(cold.model_digests_verified(&model).is_none());
}

#[test]
fn effect_dependencies_track_only_active_presets_dcp_and_native_hlf_ignores_models() {
    let dir = fixture();
    let models = dir.path().join("models");
    fs::create_dir_all(&models).unwrap();
    let model = pm_ai::model_paths::resolve_retouch_paths(&models, "textured").model;
    fs::create_dir_all(model.parent().unwrap()).unwrap();
    fs::write(&model, b"model-a").unwrap();
    let dcp = dir.path().join("fixture.dcp");
    fs::write(&dcp, b"profile-a").unwrap();
    let config = crate::SdkConfig { retouch_models_dir: Some(models), ..Default::default() };
    let hub = SessionCacheHub::new(Some(dir.path()));
    let mut recipe = crate::Recipe::default();
    recipe.params.retouch_body_hlsmooth = 65.0;
    let native = hub.effect_render_dependency_digest(&recipe, &config, false).unwrap().unwrap();
    hub.model_digests(&model).unwrap();
    fs::write(&model, b"model-b").unwrap();
    assert_eq!(hub.effect_render_dependency_digest(&recipe, &config, false).unwrap(), Some(native));
    recipe.params.retouch_textured = 30.0;
    assert!(hub.effect_render_dependency_digest(&recipe, &config, false).unwrap().is_none());
    let active = hub.effect_render_dependency_digest(&recipe, &config, true).unwrap().unwrap();
    let cold = SessionCacheHub::new(Some(dir.path()));
    assert_eq!(cold.effect_render_dependency_digest(&recipe, &config, false).unwrap(), Some(active));
    fs::write(&model, b"model-c").unwrap();
    assert!(cold.effect_render_dependency_digest(&recipe, &config, false).unwrap().is_none());
    let active_changed = cold.effect_render_dependency_digest(&recipe, &config, true).unwrap().unwrap();
    assert_ne!(active_changed, active);
    let external = model.with_file_name(format!("{}.data", model.file_name().unwrap().to_str().unwrap()));
    fs::write(&external, b"external-a").unwrap();
    assert!(cold.effect_render_dependency_digest(&recipe, &config, false).unwrap().is_none());
    let active_external = cold.effect_render_dependency_digest(&recipe, &config, true).unwrap().unwrap();
    assert_ne!(active_external, active_changed);
    recipe.dcp_profile_path = Some(dcp.clone());
    let profile_a = cold.effect_render_dependency_digest(&recipe, &config, false).unwrap().unwrap();
    let mtime = fs::metadata(&dcp).unwrap().modified().unwrap();
    fs::write(&dcp, b"profile-b").unwrap();
    fs::File::options().write(true).open(&dcp).unwrap().set_modified(mtime).unwrap();
    let profile_b = cold.effect_render_dependency_digest(&recipe, &config, false).unwrap().unwrap();
    assert_ne!(profile_a, profile_b);
    fs::remove_file(dcp).unwrap();
    assert!(cold.effect_render_dependency_digest(&recipe, &config, false).unwrap().is_none());
}

#[test]
fn ordinary_cold_effect_hits_and_auxiliary_or_old_manifests_miss() {
    let dir = fixture();
    let path = dir.path().join("source.fixture");
    fs::write(&path, b"synthetic-source").unwrap();
    let hub = Arc::new(SessionCacheHub::new(Some(dir.path())));
    let config = crate::SdkConfig::default();
    let recipe = crate::Recipe::default();
    let id = EffectPyramidIdentity {
        source_sha256: hub.source_sha256(&path).unwrap(),
        final_recipe_digest: crate::retouch::sync_prebake::SyncEpochGuard::recipe_digest(&recipe).unwrap(),
        analysis_component_digest: [0; 32], custom_mask_digest: [0; 32], target_epoch: 1,
        render_dependency_digest: hub.effect_render_dependency_digest(&recipe, &config, false).unwrap().unwrap(),
    };
    let frame = pm_engine::Frame { width: 256, height: 256, rgba: vec![31; 256 * 256 * 4], gpu_ms: 0.0, mip: 0 };
    store_effect_pyramid(hub.store().unwrap(), &id, &frame, PinLevel::SoftBatch).unwrap();
    assert!(id.blob_key(256).starts_with("effpyr-v2-"));
    let cold = BackgroundCacheHandle { hub: Arc::new(SessionCacheHub::new(Some(dir.path()))), config };
    let lookup = |aux, masks| cold.load_effect_pyramid_preview(&path, &recipe, masks, 1, 256, aux).unwrap();
    assert_eq!(lookup(false, [0; 32]).unwrap().rgba8, frame.rgba);
    assert!(lookup(true, [0; 32]).is_none(), "manual/repair/AI-remove state cannot alias the empty scene");
    assert!(lookup(false, [8; 32]).is_none(), "custom auxiliary data is not replayable yet");
    let store = hub.store().unwrap();
    let key = id.blob_key(256);
    let blob = store.get_blob(&key, 1024 * 1024).unwrap().unwrap();
    let mut manifest: serde_json::Value = serde_json::from_slice(&blob.manifest_bytes).unwrap();
    manifest["producer"] = "older-algorithm".into();
    store.put_blob(PutBlobRequest { blob_key: &key, partition: CachePartition::EffectPyramidAndSnapshots,
        manifest_bytes: &serde_json::to_vec(&manifest).unwrap(), payload: &blob.payload, pin_level: PinLevel::SoftBatch, epoch: 1 }).unwrap();
    assert!(lookup(false, [0; 32]).is_none(), "an old algorithm must miss even under the new locator");
    manifest.as_object_mut().unwrap().remove("producer");
    manifest.as_object_mut().unwrap().remove("render_dependency_digest");
    store.put_blob(PutBlobRequest { blob_key: &key, partition: CachePartition::EffectPyramidAndSnapshots,
        manifest_bytes: &serde_json::to_vec(&manifest).unwrap(), payload: &blob.payload, pin_level: PinLevel::SoftBatch, epoch: 1 }).unwrap();
    assert!(lookup(false, [0; 32]).is_none(), "legacy incomplete manifests are incompatible");
}
