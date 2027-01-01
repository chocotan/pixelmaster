use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const QA_DIRECTORY: &str = "../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations";
static TEST_LOCK: Mutex<()> = Mutex::new(());

pub(super) struct TestDirectory {
    pub(super) path: PathBuf,
}

impl TestDirectory {
    pub(super) fn new(name: &str) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(QA_DIRECTORY)
            .join(format!("digest-{name}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn artifacts(&self) -> Result<(PathBuf, PathBuf)> {
        let model = self.path.join("synthetic.onnx");
        let runtime = self.path.join("synthetic-runtime.so");
        std::fs::write(&model, b"synthetic model A")?;
        std::fs::write(&runtime, b"synthetic runtime A")?;
        Ok((model, runtime))
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.path); }
}

#[test]
fn optimized_cache_key_v3_tracks_all_dependencies() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("key-dependencies")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let model = verify_model(&model_path)?.stamp;
    let runtime = runtime_file_digest(&runtime_path)?.stamp;
    let key = |preset,
               model: &pm_cache::FileStamp,
               provider,
               device,
               render,
               runtime: &pm_cache::FileStamp| {
        RetouchEndpointModel::optimized_cache_key(preset, model, provider, device, render, runtime)
    };
    let baseline = key(RetouchPreset::HairFlyaway, &model, "CPU", Some(0), "A", &runtime);
    let mut changed_model_len = model.clone();
    changed_model_len.byte_len += 1;
    let mut changed_model_path = model.clone();
    changed_model_path.canonical_path_bytes.push(b'x');
    let mut changed_runtime_len = runtime.clone();
    changed_runtime_len.byte_len += 1;
    let mut changed_runtime_path = runtime.clone();
    changed_runtime_path.canonical_path_bytes.push(b'x');
    for changed in [
        key(RetouchPreset::EyeRedness, &model, "CPU", Some(0), "A", &runtime),
        key(RetouchPreset::HairFlyaway, &changed_model_len, "CPU", Some(0), "A", &runtime),
        key(RetouchPreset::HairFlyaway, &changed_model_path, "CPU", Some(0), "A", &runtime),
        key(RetouchPreset::HairFlyaway, &model, "CUDA", Some(0), "A", &runtime),
        key(RetouchPreset::HairFlyaway, &model, "CPU", Some(1), "A", &runtime),
        key(RetouchPreset::HairFlyaway, &model, "CPU", Some(0), "B", &runtime),
        key(RetouchPreset::HairFlyaway, &model, "CPU", Some(0), "A", &changed_runtime_len),
        key(RetouchPreset::HairFlyaway, &model, "CPU", Some(0), "A", &changed_runtime_path),
    ] {
        assert_ne!(baseline, changed);
    }
    Ok(())
}

#[test]
fn cached_key_is_stable_across_lazy_loads_and_instances() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("reuse")?;
    let (model_path, runtime) = directory.artifacts()?;
    let mut model = RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&model_path))?;
    let cache = directory.path.join("cache");
    let first = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?;
    for _ in 0..3 {
        model.unload_session();
        model.actual_model_sha256()?;
        assert_eq!(first, model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?);
    }
    let second_model = RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&model_path))?;
    assert_eq!(first, second_model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?);
    Ok(())
}

#[test]
fn changed_model_cannot_use_or_publish_the_previous_verified_identity() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("model-change")?;
    let (model_path, runtime) = directory.artifacts()?;
    let mut model = RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&model_path))?;
    let cache = directory.path.join("cache");
    let before = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?;
    let old_sha = model.actual_model_sha256()?;
    model.execution_provider = Some(RetouchExecutionProvider::Cpu);
    model.warmed_shapes.insert(WarmedShapeKey { provider: "CPU", channels: 4, height: 16, width: 16, input_name: "rgb_mask" });
    std::fs::write(&model_path, b"changed model bytes")?;
    assert!(model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime).is_err());
    assert_ne!(old_sha, model.actual_model_sha256()?);
    assert_eq!(model.execution_provider(), None);
    assert_eq!(model.warmed_shape_count(), 0);
    assert_ne!(before, model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?);
    std::fs::remove_file(&model_path)?;
    assert!(model.actual_model_sha256().is_err());
    assert!(model.session().is_err(), "missing model must fail before initializing ORT");
    assert!(!model.session_loaded());
    Ok(())
}

#[cfg(unix)]
#[test]
fn restored_mtime_same_length_and_inode_replacement_invalidate_both_digests() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("ctime-inode")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    for path in [&model_path, &runtime_path] {
        let old = VerifiedFileDigest::from_path(path)?;
        let original_modified = std::fs::metadata(path)?.modified()?;
        let bytes = std::fs::read(path)?;
        let mut changed = bytes.clone();
        changed[0] ^= 1;
        std::fs::write(path, &changed)?;
        File::options().write(true).open(path)?.set_times(
            std::fs::FileTimes::new().set_modified(original_modified),
        )?;
        let updated = VerifiedFileDigest::from_path(path)?;
        assert_ne!(old.stamp, updated.stamp, "ctime must guard restored mtime");
        assert_ne!(old.digest, updated.digest);
        let replacement = path.with_extension("replacement");
        std::fs::write(&replacement, &changed)?;
        File::options().write(true).open(&replacement)?.set_times(
            std::fs::FileTimes::new().set_modified(original_modified),
        )?;
        std::fs::rename(replacement, path)?;
        let replaced = VerifiedFileDigest::from_path(path)?;
        assert_ne!(updated.stamp.ino, replaced.stamp.ino);
        assert_ne!(updated.digest, replaced.digest);
    }
    Ok(())
}

#[test]
fn stamp_only_changes_invalidate_cache_path() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("stamp-only")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let mut model = RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&model_path))?;
    let cache = directory.path.join("cache");
    let mut previous = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?;
    for path in [&model_path, &runtime_path] {
        let modified = std::fs::metadata(path)?.modified()? + std::time::Duration::from_secs(2);
        File::options().write(true).open(path)?.set_times(std::fs::FileTimes::new().set_modified(modified))?;
        model.actual_model_sha256()?;
        let next = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?;
        assert_ne!(previous, next);
        previous = next;
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn symlink_retargeting_cannot_reuse_another_artifacts_digest() -> Result<()> {
    use std::os::unix::fs::symlink;
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("symlink")?;
    let (first, second) = directory.artifacts()?;
    let link = directory.path.join("current-artifact");
    symlink(&first, &link)?;
    let original = VerifiedFileDigest::from_path(&link)?;
    std::fs::remove_file(&link)?;
    symlink(&second, &link)?;
    let changed = VerifiedFileDigest::from_path(&link)?;
    assert_ne!(original.stamp.canonical_path, changed.stamp.canonical_path);
    assert_ne!(original.digest, changed.digest);
    assert!(ensure_digest_current(&link, &original).is_err());
    Ok(())
}

#[test]
fn cached_runtime_invalidates_on_changes_and_propagates_missing_or_unreadable_files() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("runtime-change-errors")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let model = RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&model_path))?;
    let cache = directory.path.join("cache");
    let before = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?;
    std::fs::write(&runtime_path, b"changed runtime bytes")?;
    assert_ne!(before, model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?);
    std::fs::remove_file(&runtime_path)?;
    assert!(model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path).is_err());
    std::fs::create_dir(&runtime_path)?;
    assert!(runtime_file_digest(&runtime_path).is_err());
    std::fs::remove_dir(&runtime_path)?;
    #[cfg(unix)] {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(&runtime_path, b"unreadable runtime")?;
        runtime_file_digest(&runtime_path)?;
        std::fs::set_permissions(&runtime_path, std::fs::Permissions::from_mode(0o000))?;
        if File::open(&runtime_path).is_err() { assert!(runtime_file_digest(&runtime_path).is_err()); }
        std::fs::set_permissions(&runtime_path, std::fs::Permissions::from_mode(0o600))?;
        std::fs::set_permissions(&model_path, std::fs::Permissions::from_mode(0o000))?;
        if File::open(&model_path).is_err() {
            assert!(model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path).is_err());
        }
        std::fs::set_permissions(&model_path, std::fs::Permissions::from_mode(0o600))?;
    }
    assert!(RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&directory.path)).is_err());
    std::fs::write(&model_path, [])?;
    assert!(RetouchEndpointModel::new_research(RetouchPreset::HairFlyaway, RetouchPaths::from_model(&model_path)).is_err());
    Ok(())
}

#[test]
fn mutation_during_digest_is_rejected_and_never_cached() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("during-read")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let model = verify_model(&model_path)?;
    std::fs::write(&model_path, b"changed during model read")?;
    assert!(ensure_digest_current(&model_path, &model).unwrap_err().to_string().contains("artifact changed"));
    let runtime = runtime_file_digest(&runtime_path)?;
    std::fs::write(&runtime_path, b"changed during runtime read")?;
    assert!(ensure_digest_current(&runtime_path, &runtime).unwrap_err().to_string().contains("artifact changed"));
    let digest = runtime_file_digest(&runtime_path)?;
    assert_eq!(digest.digest, pm_cache::FileStamp::from_path(&runtime_path)?.digest());
    Ok(())
}
