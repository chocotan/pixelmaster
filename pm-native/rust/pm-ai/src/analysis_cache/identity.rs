use super::CACHE_MAGIC;
use crate::analyzer::{AnalysisScope, MODEL_REVISION};
use crate::{model_manifest::ModelArtifact, model_paths::ModelCatalogSnapshot};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

pub const MODELSET_SALT: &[u8] = &*b"pm-ai-modelset-cache-v2\0";
const BASE_SCOPE_TAG: &[u8] = b"analysis-scope:base-v1\0";

// Legacy inventory fixtures. Runtime membership comes from the request catalog.
#[cfg(test)]
pub(super) const ANALYSIS_MODEL_FILES: [&str; 13] = [
    "scrfd_2.5g_bnkps.onnx",
    "landmark_2d106.onnx",
    "yolov8n_pose.onnx",
    crate::body_parser::MODEL_FILENAME,
    "face_parsing_segnext22_det_v2.onnx",
    "face_slim_flow.onnx",
    "face_smooth_flow.onnx",
    "body_slim_flow.onnx",
    "pm_landmark_142.onnx",
    "pm_landmark_ext52.onnx",
    crate::body_condition_v1::MODEL_FILENAME,
    crate::body_shaping_v1::MODEL_FILENAME,
    crate::body_shaping_local_v1::MODEL_FILENAME,
];

struct ModelFile<'a> {
    id: &'static str,
    revision: &'a str,
    external: &'a str,
    pin: Option<&'a ModelArtifact>,
    path: Option<PathBuf>,
}

fn model_files_for_scope<'a>(
    catalog: &'a ModelCatalogSnapshot,
    directory: &Path,
    scope: AnalysisScope,
) -> Option<(Vec<ModelFile<'a>>, bool)> {
    catalog.validate_analysis(scope).ok()?;
    let mut files = Vec::new();
    let mut incomplete = false;
    for binding in catalog.bindings(scope) {
        let Some(record) = &binding.record else { continue };
        let path = binding.installed_path(directory).ok()?;
        incomplete |= binding.entry.required && path.is_none();
        let id = binding.kind.id();
        let revision = record.source.revision.as_str();
        let pin = &record.artifact;
        files.push(ModelFile { id, revision, external: "", pin: Some(pin), path: path.clone() });
        if let Some(path) = path {
            for (external, data) in &pin.external_data {
                files.push(ModelFile {
                    id, revision, external, pin: Some(data), path: Some(path.with_file_name(external)),
                });
            }
        }
    }
    if incomplete {
        if ModelCatalogSnapshot::entered().is_some() {
            return None;
        }
        // Legacy, standalone inventory also tracks unregistered development candidates.
        for binding in catalog.bindings(scope).filter(|b| b.record.is_none()) {
            files.push(ModelFile {
                id: binding.kind.id(), revision: "", external: "", pin: None,
                path: binding.installed_path(directory).ok()?,
            });
        }
    }
    Some((files, incomplete))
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
    let catalog = ModelCatalogSnapshot::capture().ok()?;
    let (files, _) = model_files_for_scope(&catalog, &directory, scope)?;
    files.iter().map(|file| {
        file.path.as_deref().map(pm_cache::stat_file).transpose().ok()
    }).collect()
}

/// Hash graphs and declared initializers in stable adapter order. Return the file hashes
/// from the same pass for the SDK's per-file digest cache.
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
    let catalog = ModelCatalogSnapshot::capture().ok()?;
    let (files, incomplete) = model_files_for_scope(&catalog, &directory, scope)?;
    let entries = std::thread::scope(|threads| {
        let handles: Vec<_> = files.iter().filter_map(|file| {
            let path = file.path.as_deref()?;
            Some(threads.spawn(move || {
                let canonical = path.canonicalize().ok()?;
                let (sha, stat) = crate::model_manifest::cached_or_compute_file_sha256(&canonical).ok()?;
                if pm_cache::stat_file(path).ok()? != stat {
                    return None;
                }
                Some((file, canonical, stat, sha))
            }))
        }).collect();
        handles.into_iter().map(|h| h.join().ok()?).collect::<Option<Vec<_>>>()
    })?;

    let mut hash = Sha256::new();
    hash.update(b"pm-analysis-modelset-v3\0");
    if scope == AnalysisScope::Base {
        hash.update(BASE_SCOPE_TAG);
    } else {
        hash.update(crate::body_condition_v1::INPUT_VERSION.as_bytes());
        hash.update(crate::body_shaping_v1::INPUT_VERSION.as_bytes());
        hash.update(crate::body_shaping_local_v1::INPUT_VERSION.as_bytes());
        hash.update(crate::body_shaping_scene::RGB_RECONSTRUCTION_VERSION.as_bytes());
    }
    // Standalone inventory callers can compare incomplete/unverified installations.
    // These keys must never be usable by an entered, manifest-verified request.
    if incomplete {
        hash.update(b"inventory\0");
        hash.update(catalog.fingerprint(scope));
        let directory_bytes = directory.as_os_str().as_encoded_bytes();
        hash.update((directory_bytes.len() as u64).to_le_bytes());
        hash.update(directory_bytes);
    }
    let mut file_hashes = Vec::new();
    for (file, canonical, stat, sha) in entries {
        if !incomplete || !file.external.is_empty() {
            let pin = file.pin?;
            if pin.bytes != stat.byte_len || !pin.matches_sha(&sha) {
                return None;
            }
        } else {
            hash.update(stat.mtime_ns.to_le_bytes());
        }
        for field in [file.id, file.revision, file.external] {
            hash.update((field.len() as u64).to_le_bytes());
            hash.update(field.as_bytes());
        }
        hash.update(stat.byte_len.to_le_bytes());
        hash.update(sha);
        file_hashes.push((canonical, stat, sha));
    }
    Some((hash.finalize().into(), file_hashes))
}

/// For an entered request, only verified, active weights contribute to the content key.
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
