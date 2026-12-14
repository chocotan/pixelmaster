use super::CACHE_MAGIC;
use crate::analyzer::{AnalysisScope, MODEL_REVISION};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const MODELSET_SALT: &[u8] = &*b"pm-ai-modelset-cache-v2\0";
const BASE_SCOPE_TAG: &[u8] = b"analysis-scope:base-v1\0";

// Base person/face/clothes analysis models (excludes body-shaping models).
pub(super) const BASE_ANALYSIS_MODEL_FILES: [&str; 9] = [
    "scrfd_2.5g_bnkps.onnx",
    "landmark_2d106.onnx",
    "yolov8n_pose.onnx",
    crate::body_parser::MODEL_FILENAME,
    "face_parsing_segnext22.onnx",
    "face_slim_flow.onnx",
    "face_smooth_flow.onnx",
    "pm_landmark_142.onnx",
    "pm_landmark_ext52.onnx",
];

// Keep in sync with the files loaded by NativePhotoAnalyzer::analyze.
pub(super) const ANALYSIS_MODEL_FILES: [&str; 13] = [
    "scrfd_2.5g_bnkps.onnx",
    "landmark_2d106.onnx",
    "yolov8n_pose.onnx",
    crate::body_parser::MODEL_FILENAME,
    "face_parsing_segnext22.onnx",
    "face_slim_flow.onnx",
    "face_smooth_flow.onnx",
    "body_slim_flow.onnx",
    "pm_landmark_142.onnx",
    "pm_landmark_ext52.onnx",
    crate::body_condition_v1::MODEL_FILENAME,
    crate::body_shaping_v1::MODEL_FILENAME,
    crate::body_shaping_local_v1::MODEL_FILENAME,
];

fn model_files_for_scope(scope: AnalysisScope) -> &'static [&'static str] {
    match scope {
        AnalysisScope::Base => &BASE_ANALYSIS_MODEL_FILES,
        AnalysisScope::Full => &ANALYSIS_MODEL_FILES,
    }
}

/// Identity of one cacheable analysis.
///
/// Build it with [`AnalysisCacheKey::for_photo`] right before reading or
/// writing; a key built from stale metadata simply misses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalysisCacheKey {
    pub(super) path: PathBuf,
    /// (mtime nanoseconds since UNIX_EPOCH, byte length) of the photo.
    pub(super) photo_meta: (u64, u64),
    pub(super) photo_sha256: [u8; 32],
    pub(super) modelset: [u8; 32],
    pub(super) scope: AnalysisScope,
}

impl AnalysisCacheKey {
    /// Resolve the full-scope cache identity of `path` for the models under `models_dir`.
    ///
    /// Returns `None` when the photo or model directory metadata cannot be
    /// read; callers must then skip caching entirely for that call, because a
    /// cache entry could neither be validated nor safely keyed.
    pub fn for_photo(path: &Path, models_dir: &Path) -> Option<Self> {
        Self::for_photo_with_scope(path, models_dir, AnalysisScope::Full)
    }

    pub fn for_photo_with_scope(
        path: &Path,
        models_dir: &Path,
        scope: AnalysisScope,
    ) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        Some(Self {
            path: path.to_path_buf(),
            photo_meta: (u64::try_from(mtime).ok()?, meta.len()),
            photo_sha256: file_sha256(path)?,
            modelset: modelset_key_for_scope(models_dir, scope)?,
            scope,
        })
    }

    /// Build a full-scope cache identity reusing pre-computed `(photo_sha256, modelset)` digests
    /// (avoiding redundant multi-megabyte RAW hashing and model directory scans).
    pub fn from_digests(path: &Path, photo_sha256: [u8; 32], modelset: [u8; 32]) -> Option<Self> {
        Self::from_digests_with_scope(path, photo_sha256, modelset, AnalysisScope::Full)
    }

    pub fn from_digests_with_scope(
        path: &Path,
        photo_sha256: [u8; 32],
        modelset: [u8; 32],
        scope: AnalysisScope,
    ) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        Some(Self {
            path: path.to_path_buf(),
            photo_meta: (u64::try_from(mtime).ok()?, meta.len()),
            photo_sha256,
            modelset,
            scope,
        })
    }

    pub const fn scope(&self) -> AnalysisScope {
        self.scope
    }

    /// The verified model set that produced or validated this analysis entry.
    pub fn modelset_digest(&self) -> [u8; 32] {
        self.modelset
    }

    /// The file this entry lives in, or `None` when no cache directory is
    /// configured (`PM_AI_CACHE_DIR`, `XDG_CACHE_HOME` or `HOME`).
    pub fn path(&self) -> Option<PathBuf> {
        Some(cache_file_in(self, &cache_root()?))
    }
}

fn file_sha256(path: &Path) -> Option<[u8; 32]> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 { break; }
        hash.update(&buffer[..count]);
    }
    Some(hash.finalize().into())
}

/// Cheap version guard for the same files consumed by `modelset_key`.
/// Contents are hashed only when one of these file identities changes.
pub fn modelset_file_stamps(models_dir: &Path) -> Option<Vec<Option<pm_cache::SourceFileStat>>> {
    modelset_file_stamps_for_scope(models_dir, AnalysisScope::Full)
}

pub fn modelset_file_stamps_for_scope(
    models_dir: &Path,
    scope: AnalysisScope,
) -> Option<Vec<Option<pm_cache::SourceFileStat>>> {
    let directory = std::fs::canonicalize(models_dir).ok()?;
    model_files_for_scope(scope).iter().map(|name| {
        let Some(path) = crate::model_paths::resolve_runtime_model_file(&directory, name) else {
            return Some(None);
        };
        match std::fs::metadata(&path) {
            Ok(meta) if meta.is_file() => pm_cache::stat_file(&path).ok().map(Some),
            Ok(_) => None,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match path.symlink_metadata() {
                    Err(missing) if missing.kind() == std::io::ErrorKind::NotFound => Some(None),
                    _ => None,
                }
            }
            Err(_) => None,
        }
    }).collect()
}

/// Hash the canonical directory, input versions, metadata and contents of all present models
/// in a single parallel pass, returning both the modelset digest and every verified file hash so
/// downstream model loaders avoid redundant multi-hundred-MB SHA-256 passes.
pub fn modelset_key_with_file_hashes(
    models_dir: &Path,
) -> Option<([u8; 32], Vec<(PathBuf, pm_cache::SourceFileStat, [u8; 32])>)> {
    modelset_key_with_file_hashes_for_scope(models_dir, AnalysisScope::Full)
}

pub fn modelset_key_with_file_hashes_for_scope(
    models_dir: &Path,
    scope: AnalysisScope,
) -> Option<([u8; 32], Vec<(PathBuf, pm_cache::SourceFileStat, [u8; 32])>)> {
    let directory = std::fs::canonicalize(models_dir).ok()?;
    let directory_bytes = directory.as_os_str().as_encoded_bytes();
    let model_files = model_files_for_scope(scope);

    enum EntryState {
        Present {
            canonical: PathBuf,
            len: u64,
            mtime_nanos: u128,
            stat: pm_cache::SourceFileStat,
            sha: [u8; 32],
        },
        Missing,
    }

    // Resolve paths and hash present weights in parallel using the shared verified file cache.
    let mut paths: Vec<(&str, Option<PathBuf>, Option<(u64, u128)>)> = Vec::with_capacity(model_files.len());
    for &name in model_files {
        let Some(path) = crate::model_paths::resolve_runtime_model_file(&directory, name) else {
            paths.push((name, None, None));
            continue;
        };
        match std::fs::metadata(&path) {
            Ok(meta) if meta.is_file() => {
                let mtime = meta
                    .modified()
                    .ok()?
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()?
                    .as_nanos();
                paths.push((name, Some(path), Some((meta.len(), mtime))));
            }
            Ok(_) => return None,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match path.symlink_metadata() {
                    Err(missing) if missing.kind() == std::io::ErrorKind::NotFound => {
                        paths.push((name, Some(path), None));
                    }
                    _ => return None,
                }
            }
            Err(_) => return None,
        }
    }

    let entries: Option<Vec<(&str, EntryState)>> = std::thread::scope(|scope_threads| {
        let handles: Vec<_> = paths
            .iter()
            .map(|(name, path_opt, meta_opt)| {
                let name = *name;
                let meta_opt = *meta_opt;
                scope_threads.spawn(move || -> Option<(&str, EntryState)> {
                    let (Some(path), Some((len, mtime_nanos))) = (path_opt.as_ref(), meta_opt) else {
                        return Some((name, EntryState::Missing));
                    };
                    let canonical = std::fs::canonicalize(path).ok()?;
                    let (sha, stat) = crate::model_manifest::cached_or_compute_file_sha256(&canonical).ok()?;
                    Some((
                        name,
                        EntryState::Present {
                            canonical,
                            len,
                            mtime_nanos,
                            stat,
                            sha,
                        },
                    ))
                })
            })
            .collect();
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(h.join().ok()??);
        }
        Some(out)
    });
    let entries = entries?;

    let mut hash = Sha256::new();
    if scope == AnalysisScope::Base {
        hash.update(BASE_SCOPE_TAG);
    } else {
        hash.update(crate::body_condition_v1::INPUT_VERSION.as_bytes());
        hash.update(crate::body_shaping_v1::INPUT_VERSION.as_bytes());
        hash.update(crate::body_shaping_local_v1::INPUT_VERSION.as_bytes());
        hash.update(crate::body_shaping_scene::RGB_RECONSTRUCTION_VERSION.as_bytes());
    }
    hash.update((directory_bytes.len() as u64).to_le_bytes());
    hash.update(directory_bytes);
    let mut file_hashes = Vec::new();
    for (name, state) in entries {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        match state {
            EntryState::Present {
                canonical,
                len,
                mtime_nanos,
                stat,
                sha,
            } => {
                hash.update([1]);
                hash.update(len.to_le_bytes());
                hash.update(mtime_nanos.to_le_bytes());
                hash.update(sha);
                file_hashes.push((canonical, stat, sha));
            }
            EntryState::Missing => hash.update([0]),
        }
    }
    Some((hash.finalize().into(), file_hashes))
}

/// Hash the canonical directory, input versions, metadata and contents of all present models.
/// Missing models hash as absent so installing one invalidates a detector-only cache.
pub fn modelset_key(models_dir: &Path) -> Option<[u8; 32]> {
    modelset_key_for_scope(models_dir, AnalysisScope::Full)
}

pub fn modelset_key_for_scope(models_dir: &Path, scope: AnalysisScope) -> Option<[u8; 32]> {
    modelset_key_with_file_hashes_for_scope(models_dir, scope).map(|(digest, _)| digest)
}

fn cache_identity(key: &AnalysisCacheKey) -> Sha256 {
    let mut hash = Sha256::new();
    hash.update(MODELSET_SALT);
    if key.scope == AnalysisScope::Base {
        hash.update(BASE_SCOPE_TAG);
    }
    if crate::analysis_models::face_parser_uses_cuda_heuristic() {
        hash.update(b"face-parser:cuda-heuristic\0");
    }
    hash.update(CACHE_MAGIC);
    hash.update(MODEL_REVISION.as_bytes());
    hash.update(key.photo_sha256);
    hash.update(key.modelset);
    hash
}

/// Cache location under an explicit per-session root; never changes env vars.
pub fn cache_file_in(key: &AnalysisCacheKey, root: &Path) -> PathBuf {
    let mut hash = cache_identity(key);
    hash.update(key.path.as_os_str().as_encoded_bytes());
    let name = hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    root.join(format!("{name}.bin"))
}

fn cache_root() -> Option<PathBuf> {
    std::env::var_os("PM_AI_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
                .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
                .or_else(|| {
                    std::env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join(".cache"))
                })
                .map(|dir| dir.join("pixelmaster").join("ai"))
        })
}

pub fn store_blob_key(key: &AnalysisCacheKey) -> String {
    let hash = cache_identity(key);
    let hex: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    format!("pmaic11-{hex}")
}
