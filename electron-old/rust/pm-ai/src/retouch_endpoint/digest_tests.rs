use super::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const QA_DIRECTORY: &str = "../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/next_optimizations";
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[derive(Default)]
struct DigestReads {
    files: Vec<(PathBuf, u64)>,
    replace_after_read: Option<(PathBuf, Vec<u8>)>,
}

thread_local! {
    static READS: RefCell<DigestReads> = RefCell::new(DigestReads::default());
}

pub(crate) fn observe_digest_read(path: &Path, bytes: u64) {
    READS.with(|reads| {
        let mut reads = reads.borrow_mut();
        reads.files.push((path.to_path_buf(), bytes));
        if reads.replace_after_read.as_ref().is_some_and(|(target, _)| target == path) {
            let (_, contents) = reads.replace_after_read.take().unwrap();
            std::fs::write(path, contents).unwrap();
        }
    });
}

fn take_reads() -> Vec<(PathBuf, u64)> {
    READS.with(|reads| std::mem::take(&mut reads.borrow_mut().files))
}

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

// The original eager key recipe, kept independently of optimized_cache_key.
fn eager_key(preset: RetouchPreset, model: &Path, runtime: &Path, provider: &str,
             cuda_device: Option<i32>, render_device: &str) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(b"ort-cache-v2\0");
    hash.update(preset.key().as_bytes());
    hash.update(file_sha256_digest(model)?);
    hash.update(model.to_string_lossy().as_bytes());
    hash.update(format!("{:?}", file_stamp(model)).as_bytes());
    hash.update(provider.as_bytes());
    hash.update(format!("{:?}", cuda_device).as_bytes());
    hash.update(render_device.as_bytes());
    hash.update(&ort::MINOR_VERSION.to_le_bytes());
    hash.update(file_sha256_digest(runtime)?);
    hash.update(runtime.to_string_lossy().as_bytes());
    hash.update(format!("{:?}", file_stamp(runtime)).as_bytes());
    Ok(hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[test]
fn cached_key_is_byte_identical_to_the_eager_recipe_and_tracks_all_dependencies() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("key-equivalence")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let model = verify_model(&model_path, None)?;
    let runtime = verified_file_digest(&runtime_path, None)?;
    let key = |preset, model_path: &Path, model: &VerifiedFileDigest, provider, device,
               render, runtime_path: &Path, runtime: &VerifiedFileDigest| {
        RetouchEndpointModel::optimized_cache_key(preset, model_path, model, provider, device,
                                                  render, runtime_path, runtime)
    };
    for preset in [RetouchPreset::Qsf, RetouchPreset::EyeHxs] {
        for provider in ["CPU", "CUDA", "CoreML", "DirectML"] {
            for (device, render) in [(None, "None"), (Some(0), "adapter-A"), (Some(1), "adapter-B")] {
                assert_eq!(key(preset, &model_path, &model, provider, device, render, &runtime_path, &runtime),
                           eager_key(preset, &model_path, &runtime_path, provider, device, render)?);
            }
        }
    }
    let baseline = key(RetouchPreset::Qsf, &model_path, &model, "CPU", Some(0), "A", &runtime_path, &runtime);
    let mut changed_model = model.clone();
    changed_model.sha256[0] ^= 1;
    let mut changed_runtime = runtime.clone();
    changed_runtime.sha256[0] ^= 1;
    let mut model_stamp = model.clone();
    model_stamp.stamp.as_mut().unwrap().0 += 1;
    let mut runtime_stamp = runtime.clone();
    runtime_stamp.stamp.as_mut().unwrap().0 += 1;
    for changed in [
        key(RetouchPreset::EyeHxs, &model_path, &model, "CPU", Some(0), "A", &runtime_path, &runtime),
        key(RetouchPreset::Qsf, &model_path.with_extension("other"), &model, "CPU", Some(0), "A", &runtime_path, &runtime),
        key(RetouchPreset::Qsf, &model_path, &changed_model, "CPU", Some(0), "A", &runtime_path, &runtime),
        key(RetouchPreset::Qsf, &model_path, &model_stamp, "CPU", Some(0), "A", &runtime_path, &runtime),
        key(RetouchPreset::Qsf, &model_path, &model, "CUDA", Some(0), "A", &runtime_path, &runtime),
        key(RetouchPreset::Qsf, &model_path, &model, "CPU", Some(1), "A", &runtime_path, &runtime),
        key(RetouchPreset::Qsf, &model_path, &model, "CPU", Some(0), "B", &runtime_path, &runtime),
        key(RetouchPreset::Qsf, &model_path, &model, "CPU", Some(0), "A", &runtime_path.with_extension("other"), &runtime),
        key(RetouchPreset::Qsf, &model_path, &model, "CPU", Some(0), "A", &runtime_path, &changed_runtime),
        key(RetouchPreset::Qsf, &model_path, &model, "CPU", Some(0), "A", &runtime_path, &runtime_stamp),
    ] { assert_ne!(baseline, changed); }
    Ok(())
}

#[test]
fn cached_key_reuses_model_and_runtime_bodies_across_lazy_loads() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("reuse")?;
    let (model_path, runtime) = directory.artifacts()?;
    take_reads();
    let mut model = RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&model_path))?;
    assert_eq!(take_reads().len(), 1);
    let cache = directory.path.join("cache");
    let first = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?;
    assert_eq!(take_reads(), vec![(runtime.clone(), std::fs::metadata(&runtime)?.len())]);
    for _ in 0..3 {
        model.unload_session();
        model.actual_model_sha256()?;
        assert_eq!(first, model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?);
    }
    if cfg!(unix) { assert!(take_reads().is_empty()); }
    let second_model = RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&model_path))?;
    take_reads();
    assert_eq!(first, second_model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime)?);
    if cfg!(unix) { assert!(take_reads().is_empty()); }
    Ok(())
}

#[test]
fn changed_model_cannot_use_or_publish_the_previous_verified_identity() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("model-change")?;
    let (model_path, runtime) = directory.artifacts()?;
    let mut model = RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&model_path))?;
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
        let old = verified_file_digest(path, None)?;
        let original_stamp = file_stamp(path);
        let bytes = std::fs::read(path)?;
        let mut changed = bytes.clone();
        changed[0] ^= 1;
        std::fs::write(path, &changed)?;
        File::options().write(true).open(path)?.set_times(
            std::fs::FileTimes::new().set_modified(original_stamp.unwrap().1.unwrap()),
        )?;
        assert_eq!(original_stamp, file_stamp(path));
        let updated = verified_file_digest(path, Some(&old))?;
        assert_ne!(old.stat, updated.stat, "ctime must guard restored mtime");
        assert_ne!(old.sha256, updated.sha256);
        let replacement = path.with_extension("replacement");
        std::fs::write(&replacement, &changed)?;
        File::options().write(true).open(&replacement)?.set_times(
            std::fs::FileTimes::new().set_modified(original_stamp.unwrap().1.unwrap()),
        )?;
        std::fs::rename(replacement, path)?;
        let replaced = verified_file_digest(path, Some(&updated))?;
        assert_eq!(updated.sha256, replaced.sha256);
        assert_ne!(updated.stat.file_id, replaced.stat.file_id);
    }
    Ok(())
}

#[test]
fn stamp_only_changes_reverify_both_files_and_change_the_legacy_key() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("stamp-only")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let mut model = RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&model_path))?;
    let cache = directory.path.join("cache");
    let mut previous = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?;
    for path in [&model_path, &runtime_path] {
        let modified = std::fs::metadata(path)?.modified()? + std::time::Duration::from_secs(2);
        File::options().write(true).open(path)?.set_times(std::fs::FileTimes::new().set_modified(modified))?;
        take_reads();
        model.actual_model_sha256()?;
        let next = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?;
        assert_ne!(previous, next);
        let reads = take_reads();
        if cfg!(unix) {
            assert_eq!(reads, vec![(path.clone(), std::fs::metadata(path)?.len())]);
        } else {
            assert_eq!(reads.len(), 2, "platforms without strong identity must retain full reads");
        }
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
    let original = verified_file_digest(&link, None)?;
    std::fs::remove_file(&link)?;
    symlink(&second, &link)?;
    take_reads();
    let changed = verified_file_digest(&link, Some(&original))?;
    assert_ne!(original.stat.canonical_path, changed.stat.canonical_path);
    assert_ne!(original.sha256, changed.sha256);
    assert_eq!(take_reads().len(), 1);
    assert!(ensure_digest_current(&link, &original).is_err());
    Ok(())
}

#[test]
fn cached_runtime_invalidates_on_changes_and_propagates_missing_or_unreadable_files() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("runtime-change-errors")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let model = RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&model_path))?;
    let cache = directory.path.join("cache");
    let before = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?;
    std::fs::write(&runtime_path, b"changed runtime bytes")?;
    take_reads();
    assert_ne!(before, model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?);
    assert_eq!(take_reads().len(), 1);
    std::fs::remove_file(&runtime_path)?;
    assert!(model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path).is_err());
    std::fs::create_dir(&runtime_path)?;
    assert!(runtime_file_digest(&runtime_path).is_err());
    std::fs::remove_dir(&runtime_path)?;
    #[cfg(unix)] {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(&runtime_path, b"unreadable runtime")?;
        runtime_file_digest(&runtime_path)?;
        std::fs::set_permissions(&runtime_path, std::fs::Permissions::from_mode(0))?;
        if File::open(&runtime_path).is_err() { assert!(runtime_file_digest(&runtime_path).is_err()); }
        std::fs::set_permissions(&runtime_path, std::fs::Permissions::from_mode(0o600))?;
        std::fs::set_permissions(&model_path, std::fs::Permissions::from_mode(0))?;
        if File::open(&model_path).is_err() {
            assert!(model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path).is_err());
        }
        std::fs::set_permissions(&model_path, std::fs::Permissions::from_mode(0o600))?;
    }
    assert!(RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&directory.path)).is_err());
    std::fs::write(&model_path, [])?;
    assert!(RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&model_path)).is_err());
    Ok(())
}

#[test]
fn mutation_during_digest_is_rejected_and_never_cached() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("during-read")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    READS.with(|reads| reads.borrow_mut().replace_after_read = Some((model_path.clone(), b"changed during model read".to_vec())));
    assert!(verify_model(&model_path, None).unwrap_err().to_string().contains("artifact changed"));
    READS.with(|reads| reads.borrow_mut().replace_after_read = Some((runtime_path.clone(), b"changed during runtime read".to_vec())));
    assert!(runtime_file_digest(&runtime_path).unwrap_err().to_string().contains("artifact changed"));
    take_reads();
    let digest = runtime_file_digest(&runtime_path)?;
    assert_eq!(take_reads().len(), 1, "failed verification must not publish a runtime cache entry");
    assert_eq!(digest.sha256, file_sha256_digest(&runtime_path)?);
    Ok(())
}

#[test]
fn runtime_digest_cache_is_bounded() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("bounded-runtime")?;
    let mut paths = Vec::new();
    for index in 0..5 {
        let path = directory.path.join(format!("runtime-{index}"));
        std::fs::write(&path, [index])?;
        runtime_file_digest(&path)?;
        paths.push(path);
    }
    take_reads();
    runtime_file_digest(&paths[0])?;
    assert_eq!(take_reads().len(), 1, "old runtime bodies must be evicted from the four-entry cache");
    Ok(())
}

#[test]
#[ignore = "synthetic CPU-only digest I/O probe; writes a report under the permitted QA directory"]
fn session_digest_io_probe() -> Result<()> {
    let _guard = TEST_LOCK.lock().unwrap();
    let directory = TestDirectory::new("io-probe")?;
    let (model_path, runtime_path) = directory.artifacts()?;
    let model_bytes = 2 * 1024 * 1024;
    let runtime_bytes = 3 * 1024 * 1024;
    std::fs::write(&model_path, vec![0x31; model_bytes])?;
    std::fs::write(&runtime_path, vec![0x72; runtime_bytes])?;
    take_reads();
    let mut model = RetouchEndpointModel::new_research(RetouchPreset::Qsf, RetouchPaths::from_model(&model_path))?;
    let cache = directory.path.join("cache");
    let expected = model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?;
    let cold_reads = take_reads();
    let repeats = 8;
    for _ in 0..repeats {
        model.unload_session();
        model.actual_model_sha256()?;
        assert_eq!(expected, model.optimized_cache_path_with_runtime(&cache, "CPU", &runtime_path)?);
    }
    let reused_reads = take_reads();
    for _ in 0..repeats {
        let key = eager_key(RetouchPreset::Qsf, &model_path, &runtime_path, "CPU",
                            crate::session::cuda_device_id(), &crate::session::render_device_cache_key())?;
        assert_eq!(expected.file_name().unwrap().to_string_lossy(), format!("qsf-{}.ort", &key[..24]));
    }
    let eager_reads = take_reads();
    if cfg!(unix) { assert!(reused_reads.is_empty()); }
    assert_eq!(eager_reads.len(), repeats * 2);
    let total = |reads: &[(PathBuf, u64)]| reads.iter().map(|(_, bytes)| bytes).sum::<u64>();
    let report = serde_json::json!({
        "scope": "synthetic CPU digest/key I/O only; no ORT session, GPU, model, image processing or slider latency measured",
        "provider": "CPU", "model_bytes": model_bytes, "runtime_bytes": runtime_bytes,
        "repeats": repeats, "cache_key_byte_identical": true,
        "model_sha256": model.verified_model.as_ref().unwrap().sha256.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "runtime_sha256": runtime_file_digest(&runtime_path)?.sha256.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "cold_full_reads": cold_reads.len(), "cold_hashed_bytes": total(&cold_reads),
        "reused_full_reads": reused_reads.len(), "reused_hashed_bytes": total(&reused_reads),
        "eager_full_reads": eager_reads.len(), "eager_hashed_bytes": total(&eager_reads),
        "avoided_hashed_bytes": total(&eager_reads).saturating_sub(total(&reused_reads)),
        "threads": 1, "os": std::env::consts::OS, "architecture": std::env::consts::ARCH,
    });
    let report_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(QA_DIRECTORY).join("session_digest_io_probe.json");
    std::fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    eprintln!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
