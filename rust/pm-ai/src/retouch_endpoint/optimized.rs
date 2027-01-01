//! Reuse a verified optimized graph or rebuild it once under its per-key lock.
//! Recheck after locking. Preserve device and permission errors and release the
//! lock before pruning other keys.
mod storage;
#[cfg(feature = "local-retouch")]
use super::candidate;
use super::{inference, RetouchEndpointModel, SessionContract, VerifiedRetouchModel};
use crate::model_source::ModelLoader;
use anyhow::{Context, Result};
use ort::session::Session;
use std::path::Path;
use storage::acquire_ort_key_lock;

enum OrtCacheLoadFailure {
    /// Fatal or unrecognized load error (device loss, OOM, permission denied, I/O/FD/driver) —
    /// preserve the cached `.ort` file and propagate immediately.
    Fatal,
    /// Cached `.ort` vanished concurrently (e.g. LRU prune) — rebuild without unlinking.
    Missing,
    /// Corrupt/incompatible `.ort` graph/protobuf/flatbuffer — unlink if stamp still matches, rebuild once.
    CorruptOrIncompatible,
}

fn commit_cached_ort_model(
    builder: &ort::session::builder::SessionBuilder,
    path: &Path,
) -> std::result::Result<Session, ort::Error> {
    let fast_builder = builder
        .clone()
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Disable)
        .and_then(|b| b.with_config_entry("session.use_memory_mapped_ort_model", "1"))
        .ok();
    if let Some(mut fast) = fast_builder {
        if let Ok(session) = fast.commit_from_file(path) {
            return Ok(session);
        }
    }
    builder.clone().commit_from_file(path)
}

fn classify_ort_cache_load_error(message: &str) -> OrtCacheLoadFailure {
    let lower = message.to_ascii_lowercase();
    if crate::session::is_cuda_device_loss_message(&lower)
        || inference::is_cuda_oom_message(&lower)
        || lower.contains("bad_alloc")
        || lower.contains("cannot allocate memory")
        || lower.contains("enomem")
        || lower.contains("permission denied")
        || lower.contains("access is denied")
        || lower.contains("operation not permitted")
        || lower.contains("eacces")
        || lower.contains("eperm")
    {
        return OrtCacheLoadFailure::Fatal;
    }
    if lower.contains("no such file")
        || lower.contains("does not exist")
        || lower.contains("file doesn't exist")
        || lower.contains("enoent")
    {
        return OrtCacheLoadFailure::Missing;
    }
    const CORRUPT_OR_INCOMPATIBLE_PATTERNS: &[&str] = &[
        "protobuf",
        "invalid_protobuf",
        "flatbuffer",
        "corrupt",
        "invalid model",
        "invalid graph",
        "invalid_graph",
        "ort format",
        "unsupported opset",
        "deserializ",
        "failed to parse",
        "unexpected eof",
        "truncated",
        "bad magic",
    ];
    if CORRUPT_OR_INCOMPATIBLE_PATTERNS
        .iter()
        .any(|pattern| lower.contains(pattern))
    {
        return OrtCacheLoadFailure::CorruptOrIncompatible;
    }
    OrtCacheLoadFailure::Fatal
}

impl RetouchEndpointModel {
    pub(super) fn load_optimized(
        &self,
        contract: SessionContract,
        builder: ort::session::builder::SessionBuilder,
        provider: &str,
        cuda_device: Option<i32>,
    ) -> Result<Session> {
        let verified_ref = self
            .verified_model
            .as_ref()
            .context("retouch model has no verified digest")?;
        // Explicit candidates must run the exact pinned bytes, not a path or derived graph.
        #[cfg(feature = "local-retouch")]
        let key = if matches!(contract, SessionContract::GlassesGate) {
            "glasses_gate"
        } else {
            self.preset.key()
        };
        #[cfg(feature = "local-retouch")]
        if let Some(bytes) = candidate::bytes(key, verified_ref)? {
            let mut builder = builder;
            return builder
                .commit_from_memory(&bytes)
                .with_context(|| format!("load pinned {key} candidate"));
        }
        let source = ModelLoader::from_verified_file_with_external(
            &self.paths.model,
            &verified_ref.graph,
            verified_ref
                .external_data
                .as_ref()
                .map(|(ext_path, ext_digest)| (ext_path.as_path(), ext_digest)),
        )?;
        let Some(directory) = &self.cache_dir else {
            return source.load(builder).context("load retouch model");
        };
        let (path, runtime_stamp) =
            match crate::session::ensure_ort_library_file().and_then(|runtime| {
                self.optimized_cache_target_with_runtime(directory, provider, cuda_device, &runtime)
            }) {
                Ok(target) => target,
                Err(error) => {
                    eprintln!("[pm-ai] optimized cache unavailable: {error:#}");
                    return source.load(builder).context("load retouch model");
                }
            };
        // Cross-process `.ort` disk reuse requires strong Unix inode/ctime stamps for
        // the ONNX model, optional external `.data` weights, and the loaded ORT shared library.
        if !(verified_ref.is_strong() && runtime_stamp.is_strong()) {
            return source.load(builder).context("load retouch model");
        }
        if let Ok(ort_stamp) = pm_cache::FileStamp::from_path(&path) {
            match commit_cached_ort_model(&builder, &path) {
                Ok(session) => match contract.validate(&session) {
                    Ok(()) => return Ok(session),
                    Err(error) => {
                        eprintln!("[pm-ai] discard invalid optimized graph contract: {error:#}");
                        return self.rebuild_optimized_under_lock(
                            contract,
                            directory,
                            &path,
                            Some(&ort_stamp),
                            verified_ref,
                            &source,
                            builder,
                        );
                    }
                },
                Err(error) => {
                    let msg = format!("{error:?}");
                    match classify_ort_cache_load_error(&msg) {
                        OrtCacheLoadFailure::Fatal => {
                            anyhow::bail!("failed loading optimized retouch graph: {error:?}");
                        }
                        OrtCacheLoadFailure::Missing => {}
                        OrtCacheLoadFailure::CorruptOrIncompatible => {
                            eprintln!(
                                "[pm-ai] discard corrupt/incompatible optimized graph: {error:?}"
                            );
                            return self.rebuild_optimized_under_lock(
                                contract,
                                directory,
                                &path,
                                Some(&ort_stamp),
                                verified_ref,
                                &source,
                                builder,
                            );
                        }
                    }
                }
            }
        }
        self.rebuild_optimized_under_lock(
            contract,
            directory,
            &path,
            None,
            verified_ref,
            &source,
            builder,
        )
    }

    fn rebuild_optimized_under_lock(
        &self,
        contract: SessionContract,
        directory: &Path,
        path: &Path,
        corrupt_stamp: Option<&pm_cache::FileStamp>,
        verified_ref: &VerifiedRetouchModel,
        source: &ModelLoader,
        builder: ort::session::builder::SessionBuilder,
    ) -> Result<Session> {
        let lock_path = path.with_extension("lock");
        let lock_guard = match acquire_ort_key_lock(&lock_path) {
            Ok(guard) => guard,
            Err(error) => {
                eprintln!("[pm-ai] optimized cache lock unavailable: {error:#}");
                return source.load(builder).context("load retouch model");
            }
        };
        if let Some(bad_stamp) = corrupt_stamp {
            if pm_cache::FileStamp::from_path(path).ok().as_ref() == Some(bad_stamp) {
                let _ = std::fs::remove_file(path);
            }
        }
        // Re-check `.ort` after acquiring lock in case a peer just published it.
        if let Ok(ort_stamp) = pm_cache::FileStamp::from_path(path) {
            match commit_cached_ort_model(&builder, path) {
                Ok(session) => match contract.validate(&session) {
                    Ok(()) => return Ok(session),
                    Err(error) => {
                        eprintln!(
                            "[pm-ai] discard invalid optimized graph contract under lock: {error:#}"
                        );
                        if pm_cache::FileStamp::from_path(path).ok().as_ref() == Some(&ort_stamp) {
                            let _ = std::fs::remove_file(path);
                        }
                    }
                },
                Err(error) => {
                    let msg = format!("{error:?}");
                    match classify_ort_cache_load_error(&msg) {
                        OrtCacheLoadFailure::Fatal => {
                            anyhow::bail!("failed loading optimized retouch graph: {error:?}");
                        }
                        OrtCacheLoadFailure::Missing => {}
                        OrtCacheLoadFailure::CorruptOrIncompatible => {
                            eprintln!(
                                "[pm-ai] discard corrupt/incompatible optimized graph under lock: {error:?}"
                            );
                            if pm_cache::FileStamp::from_path(path).ok().as_ref()
                                == Some(&ort_stamp)
                            {
                                let _ = std::fs::remove_file(path);
                            }
                        }
                    }
                }
            }
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid optimized cache filename")?;
        let temporary = path.with_file_name(format!(
            "{stem}.{}.{}.pending.ort",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let optimized = builder
            .clone()
            .with_optimized_model_path(&temporary)
            .and_then(|b| b.with_config_entry("session.save_model_format", "ORT"));
        let session = match optimized {
            Ok(opt_builder) => source.load(opt_builder),
            Err(error) => {
                drop(lock_guard);
                eprintln!("[pm-ai] optimized graph options unavailable: {error:?}");
                return source.load(builder).context("load retouch model");
            }
        };
        match session {
            Ok(session) => {
                if let Err(error) = contract.validate(&session) {
                    let _ = std::fs::remove_file(&temporary);
                    return Err(error);
                }
                if let Err(error) = verified_ref.ensure_current(&self.paths.model) {
                    let _ = std::fs::remove_file(&temporary);
                    return Err(error);
                }
                let published = match std::fs::rename(&temporary, path) {
                    Ok(()) => true,
                    Err(error) => {
                        eprintln!("[pm-ai] optimized graph cache write: {error}");
                        let _ = std::fs::remove_file(&temporary);
                        false
                    }
                };
                // Release the per-key build lock before running cross-key LRU pruning.
                drop(lock_guard);
                if published {
                    let _ = Self::prune_optimized_ort_cache(
                        directory,
                        pm_cache::CachePartition::OrtOptimizedGraph.cap_bytes(),
                    );
                }
                Ok(session)
            }
            Err(error) => {
                let _ = std::fs::remove_file(&temporary);
                drop(lock_guard);
                let msg = format!("{error:#}");
                if crate::session::is_cuda_device_loss_message(&msg)
                    || inference::is_cuda_oom_message(&msg)
                {
                    return Err(error);
                }
                eprintln!("[pm-ai] optimized graph serialization failed: {error:?}");
                source.load(builder).context("load retouch model")
            }
        }
    }
}
