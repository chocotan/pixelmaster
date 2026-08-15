#[cfg(test)]
use crate::core::regions::{describe_regions, describe_regions_with_context};
use crate::core::regions::{
    validate_region_graph, validate_region_identity, validate_runtime_masks, RuntimeMasks,
    LEGACY_RUNTIME_PRODUCER,
};
use anyhow::{Context, Result};
use pm_domain::{
    RegionGraph, RegionKind, RegionState, SourceFingerprint, SOURCE_FINGERPRINT_SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const REGION_MANIFEST_SCHEMA_VERSION: u32 = 3;
const ZSTD_LEVEL: i32 = 3;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy)]
pub struct SourceFingerprintRevisions<'a> {
    pub decoder_revision: &'a str,
    pub profile_revision: &'a str,
    pub crop_revision: &'a str,
}

pub struct ImmutableSourceSnapshot {
    file: tempfile::NamedTempFile,
    pub fingerprint: SourceFingerprint,
}

impl ImmutableSourceSnapshot {
    pub fn path(&self) -> &Path {
        self.file.path()
    }
}

/// Copy one source into an immutable private snapshot while computing its fingerprint. Decoding
/// the returned path therefore consumes exactly the bytes named by `fingerprint`, even if the
/// original path is atomically replaced during analysis.
pub fn snapshot_source(
    path: impl AsRef<Path>,
    revisions: SourceFingerprintRevisions<'_>,
) -> Result<ImmutableSourceSnapshot> {
    let path = path.as_ref();
    let suffix = path
        .extension()
        .map(|extension| format!(".{}", extension.to_string_lossy()))
        .unwrap_or_else(|| ".img".into());
    let mut snapshot = tempfile::Builder::new()
        .prefix("pixelmaster-region-source-")
        .suffix(&suffix)
        .tempfile()
        .context("创建区域分析源快照失败")?;
    let mut source =
        File::open(path).with_context(|| format!("打开源文件失败: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut byte_len = 0u64;
    let mut chunk = vec![0u8; 1024 * 1024]; // 堆分配：栈上 1 MiB 数组会在分析线程耗尽栈（栈探针 SIGSEGV）
    loop {
        let count = source
            .read(&mut chunk)
            .with_context(|| format!("读取源文件失败: {}", path.display()))?;
        if count == 0 {
            break;
        }
        snapshot
            .write_all(&chunk[..count])
            .context("写入区域分析源快照失败")?;
        hasher.update(&chunk[..count]);
        byte_len = byte_len
            .checked_add(count as u64)
            .context("源文件长度溢出")?;
    }
    snapshot.flush().context("刷新区域分析源快照失败")?;
    snapshot
        .as_file()
        .sync_all()
        .context("同步区域分析源快照失败")?;
    let mut orientation_reader =
        BufReader::new(snapshot.reopen().context("重新打开区域分析源快照失败")?);
    let orientation = pm_engine::read_source_orientation(&mut orientation_reader);
    let fingerprint = SourceFingerprint {
        schema_version: SOURCE_FINGERPRINT_SCHEMA_VERSION,
        content_sha256: format!("{:x}", hasher.finalize()),
        byte_len,
        orientation,
        decoder_route: pm_engine::source_decoder_route(path).into(),
        decoder_revision: revisions.decoder_revision.into(),
        profile_revision: revisions.profile_revision.into(),
        crop_revision: revisions.crop_revision.into(),
    };
    fingerprint.validate()?;
    anyhow::ensure!(
        pm_engine::source_decoder_route(snapshot.path()) == fingerprint.decoder_route,
        "源快照扩展名改变了解码路由"
    );
    Ok(ImmutableSourceSnapshot {
        file: snapshot,
        fingerprint,
    })
}

/// Compute content identity from one opened file stream. The scheduler can call
/// `recompute_source_fingerprint` before publication to close its path-level TOCTOU window.
pub fn compute_source_fingerprint(
    path: impl AsRef<Path>,
    revisions: SourceFingerprintRevisions<'_>,
) -> Result<SourceFingerprint> {
    let path = path.as_ref();
    let file = File::open(path).with_context(|| format!("打开源文件失败: {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut byte_len = 0u64;
    let mut chunk = vec![0u8; 1024 * 1024]; // 堆分配：栈上 1 MiB 数组会在分析线程耗尽栈（栈探针 SIGSEGV）
    loop {
        let count = reader
            .read(&mut chunk)
            .with_context(|| format!("读取源文件失败: {}", path.display()))?;
        if count == 0 {
            break;
        }
        byte_len = byte_len
            .checked_add(count as u64)
            .context("源文件长度溢出")?;
        hasher.update(&chunk[..count]);
    }

    reader
        .seek(SeekFrom::Start(0))
        .with_context(|| format!("重置源文件读取位置失败: {}", path.display()))?;
    let orientation = pm_engine::read_source_orientation(&mut reader);
    let fingerprint = SourceFingerprint {
        schema_version: SOURCE_FINGERPRINT_SCHEMA_VERSION,
        content_sha256: format!("{:x}", hasher.finalize()),
        byte_len,
        orientation,
        decoder_route: pm_engine::source_decoder_route(path).into(),
        decoder_revision: revisions.decoder_revision.into(),
        profile_revision: revisions.profile_revision.into(),
        crop_revision: revisions.crop_revision.into(),
    };
    fingerprint.validate()?;
    Ok(fingerprint)
}

pub fn recompute_source_fingerprint(
    path: impl AsRef<Path>,
    revisions: SourceFingerprintRevisions<'_>,
) -> Result<SourceFingerprint> {
    compute_source_fingerprint(path, revisions)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionArtifactDependencies {
    pub geometry_digest: String,
    pub face_digest: String,
    pub body_digest: String,
}

impl RegionArtifactDependencies {
    fn validate(&self) -> Result<()> {
        for (name, digest) in [
            ("geometry", self.geometry_digest.as_str()),
            ("face", self.face_digest.as_str()),
            ("body", self.body_digest.as_str()),
        ] {
            anyhow::ensure!(
                is_sha256(digest),
                "{name} artifact dependency digest 必须是小写 SHA-256"
            );
        }
        Ok(())
    }
}

pub struct RegionRepositoryCommit<'a> {
    pub source: &'a SourceFingerprint,
    pub dependencies: &'a RegionArtifactDependencies,
    pub geometry_state: RegionState,
    pub ai_context: Option<&'a pm_ai::AIContext>,
    /// Canonical graph owned by the caller; the repository must preserve it verbatim.
    pub graph: &'a RegionGraph,
    pub masks: &'a RuntimeMasks,
}

#[derive(Debug, Clone)]
pub struct LoadedRegionSnapshot {
    pub source_key: String,
    pub geometry_state: RegionState,
    pub ai_context: Option<pm_ai::AIContext>,
    /// Validated stored identity history, even when geometry dependencies are stale. Reconciliation
    /// may consume it, but runtime rendering and geometry cache-hit decisions must not.
    pub previous_identity_context: Option<pm_ai::AIContext>,
    /// Owned exactly once so callers can move it into the existing RuntimeRegionStore.
    pub masks: RuntimeMasks,
    pub graph: RegionGraph,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionArtifact {
    Geometry,
    Face,
    Body,
    LocalTone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactIssueReason {
    DependencyChanged,
    BlobMissing,
    BlobUnreadable,
    BlobTruncated,
    BlobDecompressionFailed,
    BlobDecompressedLengthMismatch,
    BlobHashMismatch,
    InvalidBlobReference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArtifactIssue {
    pub artifact: RegionArtifact,
    pub reason: ArtifactIssueReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepositoryMissReason {
    ManifestNotFound,
    ManifestUnreadable,
    InvalidSourceFingerprint,
    InvalidDependencies,
    InvalidManifest,
    SourceMismatch,
}

#[derive(Debug, Clone)]
pub enum RegionLoadOutcome {
    Miss {
        reason: RepositoryMissReason,
    },
    Hit(LoadedRegionSnapshot),
    Stale {
        snapshot: LoadedRegionSnapshot,
        issues: Vec<ArtifactIssue>,
    },
}

impl RegionLoadOutcome {
    pub fn snapshot(&self) -> Option<&LoadedRegionSnapshot> {
        match self {
            Self::Miss { .. } => None,
            Self::Hit(snapshot) | Self::Stale { snapshot, .. } => Some(snapshot),
        }
    }

    pub fn into_snapshot(self) -> Option<LoadedRegionSnapshot> {
        match self {
            Self::Miss { .. } => None,
            Self::Hit(snapshot) | Self::Stale { snapshot, .. } => Some(snapshot),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RegionRepository {
    root: PathBuf,
}

impl RegionRepository {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn open_global(home_dir: impl AsRef<Path>) -> Result<Self> {
        let home_dir = home_dir.as_ref();
        anyhow::ensure!(
            home_dir.is_absolute(),
            "PixelMaster home 目录必须是绝对路径"
        );
        let root = home_dir
            .join("PixelMaster")
            .join(".cache")
            .join("regions-v1");
        fs::create_dir_all(root.join("manifests"))
            .with_context(|| format!("创建全局区域仓库失败: {}", root.display()))?;
        fs::create_dir_all(root.join("objects"))
            .with_context(|| format!("创建全局区域仓库失败: {}", root.display()))?;
        Ok(Self::new(root))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn commit(&self, commit: &RegionRepositoryCommit<'_>) -> Result<()> {
        self.commit_with_before_manifest(commit, || Ok(()))
    }

    fn commit_with_before_manifest<F>(
        &self,
        commit: &RegionRepositoryCommit<'_>,
        before_manifest: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        commit.source.validate()?;
        commit.dependencies.validate()?;
        validate_runtime_masks(commit.masks).map_err(anyhow::Error::msg)?;
        validate_geometry_payload(&commit.geometry_state, commit.ai_context)?;
        validate_region_graph(commit.graph, commit.masks).map_err(anyhow::Error::msg)?;
        validate_region_identity(
            commit.graph,
            commit.masks,
            commit.ai_context,
            &commit.source.cache_key(),
        )
        .map_err(anyhow::Error::msg)?;
        let (face, face_object) = encode_mask_artifact(
            &commit.masks.face_state,
            commit.masks.face_rgba.as_deref(),
            &commit.dependencies.face_digest,
        )?;
        let (body, body_object) = encode_mask_artifact(
            &commit.masks.body_state,
            commit.masks.body_rgba.as_deref(),
            &commit.dependencies.body_digest,
        )?;
        let (local_tone, local_tone_object) = encode_mask_artifact(
            &commit.masks.local_tone_state,
            commit.masks.local_tone_bank.as_deref(),
            &commit.dependencies.body_digest,
        )?;
        let manifest = StoredManifest {
            schema_version: REGION_MANIFEST_SCHEMA_VERSION,
            source: commit.source.clone(),
            source_width: commit.masks.source_width,
            source_height: commit.masks.source_height,
            width: commit.masks.width,
            height: commit.masks.height,
            body_mode: commit.masks.body_mode,
            body_slot_face_indices: commit.masks.body_slot_face_indices,
            geometry: StoredGeometryArtifact {
                dependency_digest: commit.dependencies.geometry_digest.clone(),
                state: commit.geometry_state.clone(),
                ai_context: commit.ai_context.cloned(),
            },
            face,
            body,
            local_tone,
            region_graph: commit.graph.clone(),
        };
        // Serialize before publishing any objects so malformed geometry cannot leave orphans.
        let manifest_bytes =
            serde_json::to_vec_pretty(&manifest).context("序列化区域仓储 manifest 失败")?;

        fs::create_dir_all(self.manifests_dir()).context("创建区域 manifest 目录失败")?;
        if let Some(object) = face_object.as_ref() {
            self.write_object(object)?;
        }
        if let Some(object) = body_object.as_ref() {
            self.write_object(object)?;
        }
        if let Some(object) = local_tone_object.as_ref() {
            self.write_object(object)?;
        }
        before_manifest()?;

        let manifest_path = self.manifest_path(&commit.source.cache_key());
        atomic_replace(&manifest_path, &manifest_bytes)
            .with_context(|| format!("提交区域 manifest 失败: {}", manifest_path.display()))
    }

    pub fn load(
        &self,
        source: &SourceFingerprint,
        dependencies: &RegionArtifactDependencies,
    ) -> RegionLoadOutcome {
        if source.validate().is_err() {
            return RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidSourceFingerprint,
            };
        }
        if dependencies.validate().is_err() {
            return RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidDependencies,
            };
        }
        let source_key = source.cache_key();
        let manifest_path = self.manifest_path(&source_key);
        let manifest_bytes = match fs::read(&manifest_path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return RegionLoadOutcome::Miss {
                    reason: RepositoryMissReason::ManifestNotFound,
                };
            }
            Err(_) => {
                return RegionLoadOutcome::Miss {
                    reason: RepositoryMissReason::ManifestUnreadable,
                };
            }
        };
        let manifest: StoredManifest = match serde_json::from_slice(&manifest_bytes) {
            Ok(manifest) => manifest,
            Err(_) => {
                return RegionLoadOutcome::Miss {
                    reason: RepositoryMissReason::InvalidManifest,
                };
            }
        };
        if manifest.schema_version != REGION_MANIFEST_SCHEMA_VERSION
            || manifest.source.validate().is_err()
            || !is_sha256(&manifest.geometry.dependency_digest)
            || !is_sha256(&manifest.face.dependency_digest)
            || !is_sha256(&manifest.body.dependency_digest)
            || !is_sha256(&manifest.local_tone.dependency_digest)
            || manifest.region_graph.validate().is_err()
            || validate_geometry_payload(
                &manifest.geometry.state,
                manifest.geometry.ai_context.as_ref(),
            )
            .is_err()
        {
            return RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidManifest,
            };
        }
        if manifest.source != *source {
            return RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::SourceMismatch,
            };
        }
        let rgba_len = match expected_rgba_len(manifest.width, manifest.height) {
            Some(length) => length,
            None => {
                return RegionLoadOutcome::Miss {
                    reason: RepositoryMissReason::InvalidManifest,
                };
            }
        };
        let local_tone_len = match expected_mask_len(
            manifest.width,
            manifest.height,
            crate::core::regions::LOCAL_TONE_CHANNELS,
        ) {
            Some(length) => length,
            None => {
                return RegionLoadOutcome::Miss {
                    reason: RepositoryMissReason::InvalidManifest,
                };
            }
        };

        let mut issues = Vec::new();
        let previous_identity_context = manifest.geometry.ai_context.clone();
        let (geometry_state, ai_context) =
            if manifest.geometry.dependency_digest == dependencies.geometry_digest {
                (
                    manifest.geometry.state.clone(),
                    manifest.geometry.ai_context.clone(),
                )
            } else {
                issues.push(ArtifactIssue {
                    artifact: RegionArtifact::Geometry,
                    reason: ArtifactIssueReason::DependencyChanged,
                });
                (RegionState::Stale, None)
            };

        let face = self.load_mask_artifact(
            RegionArtifact::Face,
            &manifest.face,
            &dependencies.face_digest,
            rgba_len,
        );
        if let Some(issue) = face.issue {
            issues.push(issue);
        }
        let body = self.load_mask_artifact(
            RegionArtifact::Body,
            &manifest.body,
            &dependencies.body_digest,
            rgba_len,
        );
        if let Some(issue) = body.issue {
            issues.push(issue);
        }
        let local_tone = self.load_mask_artifact(
            RegionArtifact::LocalTone,
            &manifest.local_tone,
            &dependencies.body_digest,
            local_tone_len,
        );
        if let Some(issue) = local_tone.issue {
            issues.push(issue);
        }

        let body_has_payload = body.payload.is_some() && local_tone.payload.is_some();
        let masks = RuntimeMasks {
            source_width: manifest.source_width,
            source_height: manifest.source_height,
            width: manifest.width,
            height: manifest.height,
            face_rgba: face.payload,
            face_state: face.state.clone(),
            body_rgba: body.payload,
            body_state: body.state.clone(),
            local_tone_bank: local_tone.payload,
            local_tone_state: local_tone.state.clone(),
            body_mode: if body_has_payload {
                manifest.body_mode
            } else {
                0
            },
            body_slot_face_indices: if body_has_payload {
                manifest.body_slot_face_indices
            } else {
                [-1; 4]
            },
        };
        // This is intentionally the same validation gate used before runtime publication.
        if validate_runtime_masks(&masks).is_err()
            || validate_region_graph(&manifest.region_graph, &masks).is_err()
            || validate_region_identity(
                &manifest.region_graph,
                &masks,
                manifest.geometry.ai_context.as_ref(),
                &source_key,
            )
            .is_err()
        {
            return RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidManifest,
            };
        }

        let mut graph = manifest.region_graph;
        if face.overridden {
            override_graph_state(&mut graph, RegionArtifact::Face, &face.state);
        }
        if body.overridden {
            override_graph_state(&mut graph, RegionArtifact::Body, &body.state);
        }
        if local_tone.overridden {
            override_graph_state(&mut graph, RegionArtifact::LocalTone, &local_tone.state);
        }
        if validate_region_graph(&graph, &masks).is_err() {
            return RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidManifest,
            };
        }
        let complete = geometry_state.is_completed_cache_hit()
            && masks.face_state.is_completed_cache_hit()
            && masks.body_state.is_completed_cache_hit()
            && masks.local_tone_state.is_completed_cache_hit();
        let snapshot = LoadedRegionSnapshot {
            source_key,
            geometry_state,
            ai_context,
            previous_identity_context,
            masks,
            graph,
        };
        if complete && issues.is_empty() {
            RegionLoadOutcome::Hit(snapshot)
        } else {
            RegionLoadOutcome::Stale { snapshot, issues }
        }
    }

    fn load_mask_artifact(
        &self,
        artifact: RegionArtifact,
        stored: &StoredMaskArtifact,
        current_dependency: &str,
        expected_len: usize,
    ) -> LoadedMaskArtifact {
        if stored.dependency_digest != current_dependency {
            return LoadedMaskArtifact::stale(artifact, ArtifactIssueReason::DependencyChanged);
        }
        match (&stored.state, stored.blob.as_ref()) {
            (RegionState::Ready { .. }, Some(blob)) => match self.read_object(blob, expected_len) {
                Ok(payload) => LoadedMaskArtifact {
                    state: stored.state.clone(),
                    payload: Some(payload),
                    issue: None,
                    overridden: false,
                },
                Err(reason) => LoadedMaskArtifact::stale(artifact, reason),
            },
            (RegionState::Ready { .. }, None) => {
                LoadedMaskArtifact::stale(artifact, ArtifactIssueReason::InvalidBlobReference)
            }
            (_, Some(_)) => {
                LoadedMaskArtifact::stale(artifact, ArtifactIssueReason::InvalidBlobReference)
            }
            (_, None) => LoadedMaskArtifact {
                state: stored.state.clone(),
                payload: None,
                issue: None,
                overridden: false,
            },
        }
    }

    fn write_object(&self, object: &EncodedObject) -> Result<()> {
        let path = self.object_path(&object.blob.sha256);
        if path.exists()
            && self
                .read_object(&object.blob, object.blob.raw_byte_len as usize)
                .is_ok()
        {
            return Ok(());
        }
        atomic_replace(&path, &object.compressed)
            .with_context(|| format!("写入区域对象失败: {}", path.display()))
    }

    fn read_object(
        &self,
        blob: &BlobRef,
        expected_len: usize,
    ) -> std::result::Result<Vec<u8>, ArtifactIssueReason> {
        if !is_sha256(&blob.sha256) || blob.raw_byte_len != expected_len as u64 {
            return Err(ArtifactIssueReason::InvalidBlobReference);
        }
        let path = self.object_path(&blob.sha256);
        let compressed = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(ArtifactIssueReason::BlobMissing);
            }
            Err(_) => return Err(ArtifactIssueReason::BlobUnreadable),
        };
        if compressed.len() < 4 {
            return Err(ArtifactIssueReason::BlobTruncated);
        }
        let decoder = zstd::stream::read::Decoder::new(Cursor::new(compressed))
            .map_err(|_| ArtifactIssueReason::BlobDecompressionFailed)?;
        let limit = (expected_len as u64).saturating_add(1);
        let mut limited = decoder.take(limit);
        let mut raw = Vec::with_capacity(expected_len);
        limited
            .read_to_end(&mut raw)
            .map_err(|_| ArtifactIssueReason::BlobDecompressionFailed)?;
        if raw.len() != expected_len {
            return Err(ArtifactIssueReason::BlobDecompressedLengthMismatch);
        }
        if sha256_hex(&raw) != blob.sha256 {
            return Err(ArtifactIssueReason::BlobHashMismatch);
        }
        Ok(raw)
    }

    fn manifests_dir(&self) -> PathBuf {
        self.root.join("manifests")
    }

    fn manifest_path(&self, source_key: &str) -> PathBuf {
        self.manifests_dir().join(format!("{source_key}.json"))
    }

    fn object_path(&self, sha256: &str) -> PathBuf {
        let prefix = sha256.get(..2).unwrap_or("invalid");
        self.root
            .join("objects")
            .join(prefix)
            .join(format!("{sha256}.zst"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredManifest {
    schema_version: u32,
    source: SourceFingerprint,
    source_width: u32,
    source_height: u32,
    width: u32,
    height: u32,
    body_mode: u8,
    body_slot_face_indices: [i32; 4],
    geometry: StoredGeometryArtifact,
    face: StoredMaskArtifact,
    body: StoredMaskArtifact,
    local_tone: StoredMaskArtifact,
    region_graph: RegionGraph,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredGeometryArtifact {
    dependency_digest: String,
    state: RegionState,
    ai_context: Option<pm_ai::AIContext>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StoredMaskArtifact {
    dependency_digest: String,
    state: RegionState,
    blob: Option<BlobRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BlobRef {
    /// SHA-256 of the decoded RGBA payload. The first valid zstd representation wins.
    sha256: String,
    raw_byte_len: u64,
}

struct EncodedObject {
    blob: BlobRef,
    compressed: Vec<u8>,
}

struct LoadedMaskArtifact {
    state: RegionState,
    payload: Option<Vec<u8>>,
    issue: Option<ArtifactIssue>,
    overridden: bool,
}

impl LoadedMaskArtifact {
    fn stale(artifact: RegionArtifact, reason: ArtifactIssueReason) -> Self {
        Self {
            state: RegionState::Stale,
            payload: None,
            issue: Some(ArtifactIssue { artifact, reason }),
            overridden: true,
        }
    }
}

fn encode_mask_artifact(
    state: &RegionState,
    rgba: Option<&[u8]>,
    dependency_digest: &str,
) -> Result<(StoredMaskArtifact, Option<EncodedObject>)> {
    let object = match rgba {
        Some(raw) => {
            let compressed = zstd::stream::encode_all(Cursor::new(raw), ZSTD_LEVEL)
                .context("压缩区域 RGBA 失败")?;
            Some(EncodedObject {
                blob: BlobRef {
                    sha256: sha256_hex(raw),
                    raw_byte_len: raw.len() as u64,
                },
                compressed,
            })
        }
        None => None,
    };
    let stored = StoredMaskArtifact {
        dependency_digest: dependency_digest.into(),
        state: state.clone(),
        blob: object.as_ref().map(|object| object.blob.clone()),
    };
    Ok((stored, object))
}

fn validate_geometry_payload(
    state: &RegionState,
    context: Option<&pm_ai::AIContext>,
) -> Result<()> {
    if state.is_completed_cache_hit() {
        anyhow::ensure!(context.is_some(), "completed geometry 缺少 AIContext");
    } else {
        anyhow::ensure!(context.is_none(), "未完成 geometry 不能携带 AIContext");
    }
    Ok(())
}

fn override_graph_state(graph: &mut RegionGraph, artifact: RegionArtifact, state: &RegionState) {
    for node in &mut graph.nodes {
        if node.provenance.producer != LEGACY_RUNTIME_PRODUCER {
            continue;
        }
        let matches = match artifact {
            RegionArtifact::Geometry => false,
            RegionArtifact::Face => node.kind != RegionKind::BodySkin,
            RegionArtifact::Body | RegionArtifact::LocalTone => node.kind == RegionKind::BodySkin,
        };
        if matches {
            node.state = state.clone();
        }
    }
}

fn expected_rgba_len(width: u32, height: u32) -> Option<usize> {
    expected_mask_len(width, height, 4)
}

fn expected_mask_len(width: u32, height: u32, channels: usize) -> Option<usize> {
    if width == 0 || height == 0 || channels == 0 {
        return None;
    }
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(channels)
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn atomic_replace(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "target has no parent")
    })?;
    fs::create_dir_all(parent)?;
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("region-object");
    let temp_path = parent.join(format!(".{filename}.tmp-{}-{sequence}", std::process::id()));
    let result = (|| {
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp_path, path)?;
        sync_directory(parent)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> std::io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(not(unix))]
fn sync_directory(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pm_domain::CoverageSummary;
    use tempfile::TempDir;

    fn test_temp_dir() -> TempDir {
        let root = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        fs::create_dir_all(&root).expect("create repository-test temp root");
        tempfile::Builder::new()
            .prefix("pm-region-repository-")
            .tempdir_in(root)
            .expect("create repository-test temp directory")
    }

    fn revisions() -> SourceFingerprintRevisions<'static> {
        SourceFingerprintRevisions {
            decoder_revision: pm_engine::SOURCE_DECODER_REVISION,
            profile_revision: "profile-v1",
            crop_revision: "crop-v1",
        }
    }

    fn dependencies() -> RegionArtifactDependencies {
        RegionArtifactDependencies {
            geometry_digest: "1".repeat(64),
            face_digest: "2".repeat(64),
            body_digest: "3".repeat(64),
        }
    }

    fn context() -> pm_ai::AIContext {
        pm_ai::AIContext {
            faces: Vec::new(),
            poses: Vec::new(),
            model: "fixture-geometry".into(),
            source_key: None,
            identity_ledger: Vec::new(),
        }
    }

    fn identity_context(source: &SourceFingerprint, id: pm_domain::InstanceId) -> pm_ai::AIContext {
        pm_ai::AIContext {
            faces: vec![pm_ai::Face {
                bbox: [0.0, 0.0, 10.0, 10.0],
                score: 1.0,
                kps: [[0.0; 2]; 5],
                landmarks: Vec::new(),
                skin_tone: [0.5; 3],
                regions: None,
                person_id: Some(0),
                instance_id: Some(id),
            }],
            poses: Vec::new(),
            model: "identity-fixture".into(),
            source_key: Some(source.cache_key()),
            identity_ledger: vec![pm_ai::reconcile::IdentityRecord {
                id,
                state: pm_domain::InstanceState::Active,
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            }],
        }
    }

    fn masks(face: Option<Vec<u8>>, body: Option<Vec<u8>>, body_mode: u8) -> RuntimeMasks {
        RuntimeMasks::from_analysis(
            2,
            1,
            face,
            RegionState::Empty,
            body,
            RegionState::Empty,
            body_mode,
            [-1; 4],
        )
    }

    fn fingerprint(temp: &TempDir) -> SourceFingerprint {
        let path = temp.path().join("source.bin");
        fs::write(&path, b"fixture source bytes").unwrap();
        compute_source_fingerprint(path, revisions()).unwrap()
    }

    fn commit_fixture(
        repository: &RegionRepository,
        source: &SourceFingerprint,
        dependencies: &RegionArtifactDependencies,
        geometry_state: RegionState,
        ai_context: Option<&pm_ai::AIContext>,
        masks: &RuntimeMasks,
    ) {
        let graph = describe_regions(masks);
        repository
            .commit(&RegionRepositoryCommit {
                source,
                dependencies,
                geometry_state,
                ai_context,
                graph: &graph,
                masks,
            })
            .unwrap();
    }

    #[test]
    fn fingerprint_misses_equal_length_replacement_and_hits_after_move() {
        let temp = test_temp_dir();
        let original_path = temp.path().join("original.jpg");
        let moved_path = temp.path().join("moved.jpg");
        fs::write(&original_path, b"same-length-A").unwrap();
        let original = compute_source_fingerprint(&original_path, revisions()).unwrap();
        fs::rename(&original_path, &moved_path).unwrap();
        let moved = recompute_source_fingerprint(&moved_path, revisions()).unwrap();
        assert_eq!(moved, original);
        assert_eq!(moved.cache_key(), original.cache_key());
        assert_eq!(moved.orientation, 1);

        let raw_route_path = temp.path().join("same-content.dng");
        fs::copy(&moved_path, &raw_route_path).unwrap();
        let raw_route = compute_source_fingerprint(&raw_route_path, revisions()).unwrap();
        assert_eq!(raw_route.content_sha256, moved.content_sha256);
        assert_ne!(raw_route.decoder_route, moved.decoder_route);
        assert_ne!(raw_route.cache_key(), moved.cache_key());

        fs::write(&moved_path, b"same-length-B").unwrap();
        let replaced = recompute_source_fingerprint(&moved_path, revisions()).unwrap();
        assert_eq!(replaced.byte_len, original.byte_len);
        assert_ne!(replaced.content_sha256, original.content_sha256);
        assert_ne!(replaced.cache_key(), original.cache_key());
    }

    #[test]
    fn immutable_source_snapshot_keeps_fingerprint_and_decode_bytes_together() {
        let temp = test_temp_dir();
        let source_path = temp.path().join("source.jpg");
        fs::write(&source_path, b"source-version-A").unwrap();
        let snapshot = snapshot_source(&source_path, revisions()).unwrap();
        assert_eq!(fs::read(snapshot.path()).unwrap(), b"source-version-A");
        assert_eq!(snapshot.fingerprint.byte_len, 16);

        fs::write(&source_path, b"source-version-B").unwrap();
        assert_eq!(fs::read(snapshot.path()).unwrap(), b"source-version-A");
        assert_ne!(
            recompute_source_fingerprint(&source_path, revisions()).unwrap(),
            snapshot.fingerprint
        );
    }

    #[test]
    fn global_repository_uses_only_the_fixed_home_cache_root() {
        let temp = test_temp_dir();
        let repository = RegionRepository::open_global(temp.path()).unwrap();
        assert_eq!(
            repository.root(),
            temp.path().join("PixelMaster/.cache/regions-v1")
        );
        assert!(repository.root().join("manifests").is_dir());
        assert!(repository.root().join("objects").is_dir());
        assert!(RegionRepository::open_global("relative-home").is_err());
    }

    #[test]
    fn commit_and_load_roundtrip_preserves_ready_zero_empty_context_and_graph() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let masks = masks(Some(vec![0; 8]), None, 0);
        let mut expected_graph = describe_regions(&masks);
        let parent = expected_graph.nodes[0].id;
        expected_graph.nodes[1].parents.push(parent);
        expected_graph.nodes[1].provenance.revision = "canonical-test-v1".into();
        repository
            .commit(&RegionRepositoryCommit {
                source: &source,
                dependencies: &dependencies,
                geometry_state: RegionState::Empty,
                ai_context: Some(&context),
                graph: &expected_graph,
                masks: &masks,
            })
            .unwrap();

        let loaded = repository.load(&source, &dependencies);
        let RegionLoadOutcome::Hit(snapshot) = loaded else {
            panic!("expected repository hit: {loaded:?}");
        };
        assert_eq!(snapshot.source_key, source.cache_key());
        assert!(matches!(snapshot.geometry_state, RegionState::Empty));
        assert_eq!(snapshot.ai_context.as_ref().unwrap().model, context.model);
        assert_eq!(
            snapshot.previous_identity_context.as_ref().unwrap().model,
            context.model
        );
        assert_eq!(snapshot.masks, masks);
        assert_eq!(snapshot.graph, expected_graph);
        assert!(matches!(
            snapshot.masks.face_state,
            RegionState::Ready {
                coverage: CoverageSummary::Zero
            }
        ));
        assert!(matches!(snapshot.masks.body_state, RegionState::Empty));
        validate_runtime_masks(&snapshot.masks).unwrap();

        let manifest_json =
            fs::read_to_string(repository.manifest_path(&source.cache_key())).unwrap();
        assert!(manifest_json.contains("\"schemaVersion\": 3"));
        assert!(manifest_json.contains("\"sourceWidth\": 2"));
        assert!(manifest_json.contains("\"sourceHeight\": 1"));
        assert!(!manifest_json.contains("faceRgba"));
        assert!(!manifest_json.contains("bodyRgba"));
        assert!(!manifest_json.contains("[0,0,0,0,0,0,0,0]"));
    }

    #[test]
    fn manifest_v3_roundtrip_preserves_source_extent_separate_from_proxy() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let masks = RuntimeMasks::from_analysis_with_source(
            6000,
            4000,
            1024,
            683,
            None,
            RegionState::Empty,
            None,
            RegionState::Empty,
            0,
            [-1; 4],
        );
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Empty,
            Some(&context),
            &masks,
        );
        let RegionLoadOutcome::Hit(snapshot) = repository.load(&source, &dependencies) else {
            panic!("v3 source extent should roundtrip");
        };
        assert_eq!(snapshot.masks.source_width, 6000);
        assert_eq!(snapshot.masks.source_height, 4000);
        assert_eq!((snapshot.masks.width, snapshot.masks.height), (1024, 683));
        assert!(snapshot
            .graph
            .nodes
            .iter()
            .all(|node| { node.extent.width == 6000 && node.extent.height == 4000 }));
    }

    #[test]
    fn hierarchical_local_tone_bank_roundtrips_independently_of_beauty_rgba() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let body = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let local_tone: Vec<u8> = (0..2 * crate::core::regions::LOCAL_TONE_CHANNELS)
            .map(|value| value as u8)
            .collect();
        let masks = RuntimeMasks::from_analysis_with_source_and_local(
            2,
            1,
            2,
            1,
            None,
            RegionState::Empty,
            Some(body.clone()),
            RegionState::Empty,
            Some(local_tone.clone()),
            RegionState::Empty,
            2,
            [0, 1, -1, -1],
        );
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Empty,
            Some(&context),
            &masks,
        );

        let RegionLoadOutcome::Hit(snapshot) = repository.load(&source, &dependencies) else {
            panic!("hierarchical local-tone bank should roundtrip");
        };
        assert_eq!(snapshot.masks.body_rgba.as_deref(), Some(body.as_slice()));
        assert_eq!(
            snapshot.masks.local_tone_bank.as_deref(),
            Some(local_tone.as_slice())
        );
        assert_eq!(snapshot.masks.body_slot_face_indices, [0, 1, -1, -1]);

        let manifest: StoredManifest = serde_json::from_slice(
            &fs::read(repository.manifest_path(&source.cache_key())).unwrap(),
        )
        .unwrap();
        assert_ne!(
            manifest.body.blob.as_ref().unwrap().sha256,
            manifest.local_tone.blob.as_ref().unwrap().sha256
        );
    }

    #[test]
    fn pre_v3_manifest_without_local_tone_is_a_safe_miss() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let masks = masks(None, None, 0);
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Empty,
            Some(&context),
            &masks,
        );
        let path = repository.manifest_path(&source.cache_key());
        let mut value: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.insert("schemaVersion".into(), 2.into());
        object.remove("localTone");
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(matches!(
            repository.load(&source, &dependencies),
            RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidManifest
            }
        ));
    }

    #[test]
    fn pre_v2_manifest_without_source_extent_is_a_safe_miss() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let masks = masks(None, None, 0);
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Empty,
            Some(&context),
            &masks,
        );
        let path = repository.manifest_path(&source.cache_key());
        let mut value: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.insert("schemaVersion".into(), 1.into());
        object.remove("sourceWidth");
        object.remove("sourceHeight");
        fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(matches!(
            repository.load(&source, &dependencies),
            RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidManifest
            }
        ));
    }

    #[test]
    fn project_reopen_hydrates_the_single_runtime_store_without_rederiving_graph() {
        let temp = test_temp_dir();
        let root = temp.path().join("cache");
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let masks = masks(Some(vec![1; 8]), Some(vec![2; 8]), 1);
        let mut graph = describe_regions(&masks);
        graph.nodes[0].provenance.revision = "persisted-canonical-v9".into();
        RegionRepository::new(&root)
            .commit(&RegionRepositoryCommit {
                source: &source,
                dependencies: &dependencies,
                geometry_state: RegionState::Ready {
                    coverage: CoverageSummary::Unknown,
                },
                ai_context: Some(&context),
                graph: &graph,
                masks: &masks,
            })
            .unwrap();

        let reopened = RegionRepository::new(&root);
        let RegionLoadOutcome::Hit(snapshot) = reopened.load(&source, &dependencies) else {
            panic!("reopened project should hit persistent regions");
        };
        let mut runtime = crate::core::regions::RuntimeRegionStore::default();
        let hydrated = runtime
            .hydrate_persisted(
                "/moved/photo.jpg".into(),
                Some(snapshot.source_key),
                snapshot.masks,
                snapshot.graph,
            )
            .unwrap();
        assert_eq!(hydrated.graph.as_ref(), &graph);
        assert!(runtime
            .get_for_source("/moved/photo.jpg", &source.cache_key())
            .is_some());
    }

    #[test]
    fn changing_only_face_dependency_keeps_body_and_geometry_hydratable() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let face = vec![1, 0, 0, 0, 0, 0, 0, 0];
        let body = vec![7, 0, 0, 0, 8, 0, 0, 0];
        let masks = masks(Some(face), Some(body.clone()), 1);
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Ready {
                coverage: CoverageSummary::NonZero,
            },
            Some(&context),
            &masks,
        );

        let mut changed = dependencies.clone();
        changed.face_digest = "4".repeat(64);
        let loaded = repository.load(&source, &changed);
        let RegionLoadOutcome::Stale { snapshot, issues } = loaded else {
            panic!("expected partial stale outcome: {loaded:?}");
        };
        assert_eq!(
            issues,
            vec![ArtifactIssue {
                artifact: RegionArtifact::Face,
                reason: ArtifactIssueReason::DependencyChanged,
            }]
        );
        assert!(snapshot.ai_context.is_some());
        assert!(matches!(snapshot.geometry_state, RegionState::Ready { .. }));
        assert!(snapshot.masks.face_rgba.is_none());
        assert!(matches!(snapshot.masks.face_state, RegionState::Stale));
        assert_eq!(snapshot.masks.body_rgba.as_deref(), Some(body.as_slice()));
        assert_eq!(snapshot.masks.body_mode, 1);
        assert!(snapshot
            .graph
            .nodes
            .iter()
            .filter(|node| node.kind != RegionKind::BodySkin)
            .all(|node| matches!(node.state, RegionState::Stale)));
        assert!(snapshot
            .graph
            .nodes
            .iter()
            .filter(|node| node.kind == RegionKind::BodySkin)
            .all(|node| matches!(node.state, RegionState::Ready { .. })));
        validate_runtime_masks(&snapshot.masks).unwrap();
    }

    #[test]
    fn geometry_dependency_change_hides_only_ai_context() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let mut context = context();
        context.source_key = Some(source.cache_key());
        context
            .identity_ledger
            .push(pm_ai::reconcile::IdentityRecord {
                id: pm_domain::InstanceId::from_bytes([7; 16]).unwrap(),
                state: pm_domain::InstanceState::Active,
                observation: pm_ai::reconcile::IdentityObservation {
                    face: Some(pm_ai::reconcile::FaceIdentityObservation {
                        bbox: [1.0, 2.0, 30.0, 40.0],
                        keypoints: [[3.0, 4.0]; 5],
                        landmarks: vec![[5.0, 6.0]],
                    }),
                    pose: None,
                },
            });
        let masks = masks(Some(vec![1; 8]), None, 0);
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Ready {
                coverage: CoverageSummary::NonZero,
            },
            Some(&context),
            &masks,
        );

        let mut changed = dependencies.clone();
        changed.geometry_digest = "5".repeat(64);
        let RegionLoadOutcome::Stale { snapshot, issues } = repository.load(&source, &changed)
        else {
            panic!("expected geometry stale");
        };
        assert_eq!(issues[0].artifact, RegionArtifact::Geometry);
        assert!(snapshot.ai_context.is_none());
        assert!(matches!(snapshot.geometry_state, RegionState::Stale));
        let previous = snapshot.previous_identity_context.unwrap();
        assert_eq!(previous.source_key, context.source_key);
        assert_eq!(previous.identity_ledger, context.identity_ledger);
        assert_eq!(
            previous.identity_ledger[0].observation,
            context.identity_ledger[0].observation
        );
        assert_eq!(snapshot.masks, masks);
    }

    #[test]
    fn failed_state_remains_retryable_instead_of_becoming_empty() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let mut masks = masks(None, None, 0);
        masks.face_state = RegionState::Failed {
            code: "onnx-run".into(),
        };
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Empty,
            Some(&context),
            &masks,
        );

        let RegionLoadOutcome::Stale { snapshot, issues } = repository.load(&source, &dependencies)
        else {
            panic!("failed artifacts are not completed hits");
        };
        assert!(issues.is_empty());
        assert!(snapshot.masks.face_state.is_retryable());
        assert!(!snapshot.masks.face_state.is_completed_cache_hit());
    }

    struct CorruptionFixture {
        _temp: TempDir,
        repository: RegionRepository,
        source: SourceFingerprint,
        dependencies: RegionArtifactDependencies,
    }

    impl CorruptionFixture {
        fn new() -> Self {
            let temp = test_temp_dir();
            let repository = RegionRepository::new(temp.path().join("cache"));
            let source = fingerprint(&temp);
            let dependencies = dependencies();
            let context = context();
            let masks = masks(Some(vec![9; 8]), None, 0);
            commit_fixture(
                &repository,
                &source,
                &dependencies,
                RegionState::Empty,
                Some(&context),
                &masks,
            );
            Self {
                _temp: temp,
                repository,
                source,
                dependencies,
            }
        }

        fn manifest(&self) -> StoredManifest {
            let bytes = fs::read(self.repository.manifest_path(&self.source.cache_key())).unwrap();
            serde_json::from_slice(&bytes).unwrap()
        }

        fn face_blob_path(&self, manifest: &StoredManifest) -> PathBuf {
            self.repository
                .object_path(&manifest.face.blob.as_ref().unwrap().sha256)
        }

        fn assert_face_issue(&self, expected: ArtifactIssueReason) {
            let loaded = self.repository.load(&self.source, &self.dependencies);
            let RegionLoadOutcome::Stale { snapshot, issues } = loaded else {
                panic!("corrupt blob must degrade safely: {loaded:?}");
            };
            assert_eq!(
                issues,
                vec![ArtifactIssue {
                    artifact: RegionArtifact::Face,
                    reason: expected,
                }]
            );
            assert!(snapshot.masks.face_rgba.is_none());
            assert!(matches!(snapshot.masks.face_state, RegionState::Stale));
            assert!(matches!(snapshot.masks.body_state, RegionState::Empty));
            validate_runtime_masks(&snapshot.masks).unwrap();
        }
    }

    #[test]
    fn missing_truncated_hash_mismatch_and_length_mismatch_blobs_are_recoverable() {
        let fixture = CorruptionFixture::new();
        let manifest = fixture.manifest();
        fs::remove_file(fixture.face_blob_path(&manifest)).unwrap();
        fixture.assert_face_issue(ArtifactIssueReason::BlobMissing);

        let fixture = CorruptionFixture::new();
        let manifest = fixture.manifest();
        fs::write(fixture.face_blob_path(&manifest), [1, 2]).unwrap();
        fixture.assert_face_issue(ArtifactIssueReason::BlobTruncated);

        let fixture = CorruptionFixture::new();
        let manifest = fixture.manifest();
        let wrong = zstd::stream::encode_all(Cursor::new(vec![8; 8]), ZSTD_LEVEL).unwrap();
        let blob_path = fixture.face_blob_path(&manifest);
        fs::write(&blob_path, &wrong).unwrap();
        fixture.assert_face_issue(ArtifactIssueReason::BlobHashMismatch);

        let fixture = CorruptionFixture::new();
        let manifest = fixture.manifest();
        let short = zstd::stream::encode_all(Cursor::new(vec![9; 7]), ZSTD_LEVEL).unwrap();
        let blob_path = fixture.face_blob_path(&manifest);
        fs::write(&blob_path, &short).unwrap();
        fixture.assert_face_issue(ArtifactIssueReason::BlobDecompressedLengthMismatch);
    }

    #[test]
    fn failure_before_manifest_keeps_previous_snapshot_reachable() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let original = masks(Some(vec![1; 8]), None, 0);
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Empty,
            Some(&context),
            &original,
        );
        let manifest_path = repository.manifest_path(&source.cache_key());
        let manifest_before = fs::read(&manifest_path).unwrap();

        let replacement = masks(Some(vec![2; 8]), None, 0);
        let replacement_graph = describe_regions(&replacement);
        let result = repository.commit_with_before_manifest(
            &RegionRepositoryCommit {
                source: &source,
                dependencies: &dependencies,
                geometry_state: RegionState::Empty,
                ai_context: Some(&context),
                graph: &replacement_graph,
                masks: &replacement,
            },
            || anyhow::bail!("injected failure before manifest publication"),
        );
        assert!(result.is_err());
        assert_eq!(fs::read(&manifest_path).unwrap(), manifest_before);
        let RegionLoadOutcome::Hit(snapshot) = repository.load(&source, &dependencies) else {
            panic!("previous manifest should remain loadable");
        };
        assert_eq!(snapshot.masks, original);
    }

    #[test]
    fn identical_face_and_body_rgba_share_one_content_addressed_blob() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let shared = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let masks = masks(Some(shared.clone()), Some(shared), 1);
        commit_fixture(
            &repository,
            &source,
            &dependencies,
            RegionState::Empty,
            Some(&context),
            &masks,
        );
        let manifest: StoredManifest = serde_json::from_slice(
            &fs::read(repository.manifest_path(&source.cache_key())).unwrap(),
        )
        .unwrap();
        assert_eq!(
            manifest.face.blob.as_ref().unwrap().sha256,
            manifest.body.blob.as_ref().unwrap().sha256
        );
        let prefix_dir = repository
            .root()
            .join("objects")
            .join(&manifest.face.blob.as_ref().unwrap().sha256[..2]);
        assert_eq!(fs::read_dir(prefix_dir).unwrap().count(), 1);
    }

    #[test]
    fn repository_rejects_graph_context_identity_mismatch_on_commit_and_load() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let project_id = pm_domain::InstanceId::from_bytes([1; 16]).unwrap();
        let sidecar_id = pm_domain::InstanceId::from_bytes([2; 16]).unwrap();
        let project = identity_context(&source, project_id);
        let sidecar = identity_context(&source, sidecar_id);
        let masks = RuntimeMasks::from_analysis(
            2,
            1,
            None,
            RegionState::Empty,
            Some(vec![1; 8]),
            RegionState::Empty,
            2,
            [0, -1, -1, -1],
        );
        let project_graph = describe_regions_with_context(&masks, Some(&project));
        let sidecar_graph = describe_regions_with_context(&masks, Some(&sidecar));

        let mismatched = repository.commit(&RegionRepositoryCommit {
            source: &source,
            dependencies: &dependencies,
            geometry_state: RegionState::Ready {
                coverage: CoverageSummary::Unknown,
            },
            ai_context: Some(&project),
            graph: &sidecar_graph,
            masks: &masks,
        });
        assert!(mismatched.is_err());
        assert!(!repository.manifest_path(&source.cache_key()).exists());

        repository
            .commit(&RegionRepositoryCommit {
                source: &source,
                dependencies: &dependencies,
                geometry_state: RegionState::Ready {
                    coverage: CoverageSummary::Unknown,
                },
                ai_context: Some(&project),
                graph: &project_graph,
                masks: &masks,
            })
            .unwrap();
        let manifest_path = repository.manifest_path(&source.cache_key());
        let mut manifest: StoredManifest =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        manifest.region_graph = sidecar_graph;
        fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(matches!(
            repository.load(&source, &dependencies),
            RegionLoadOutcome::Miss {
                reason: RepositoryMissReason::InvalidManifest
            }
        ));
    }

    #[test]
    fn invalid_runtime_masks_are_rejected_before_manifest_publication() {
        let temp = test_temp_dir();
        let repository = RegionRepository::new(temp.path().join("cache"));
        let source = fingerprint(&temp);
        let dependencies = dependencies();
        let context = context();
        let invalid = RuntimeMasks {
            source_width: 2,
            source_height: 1,
            width: 2,
            height: 1,
            face_rgba: Some(vec![1; 7]),
            face_state: RegionState::Ready {
                coverage: CoverageSummary::NonZero,
            },
            body_rgba: None,
            body_state: RegionState::Empty,
            local_tone_bank: None,
            local_tone_state: RegionState::Empty,
            body_mode: 0,
            body_slot_face_indices: [-1; 4],
        };
        let invalid_graph = describe_regions(&invalid);
        let result = repository.commit(&RegionRepositoryCommit {
            source: &source,
            dependencies: &dependencies,
            geometry_state: RegionState::Empty,
            ai_context: Some(&context),
            graph: &invalid_graph,
            masks: &invalid,
        });
        assert!(result.is_err());
        assert!(!repository.manifest_path(&source.cache_key()).exists());
    }
}
