//! ONNX artifact sources, independent of execution providers and device residency.
//!
//! File-backed sources derive their identity from `pm_cache::FileStamp` without reading
//! the entire `.onnx` body into Rust memory or SHA-256 hashing disk files, and commit
//! directly via `SessionBuilder::commit_from_file`. Memory-backed sources hash their
//! in-memory bytes cleanly. Callers must declare external ONNX `location` names as
//! normalized relative paths; symlinks escaping the model parent directory are rejected.

use anyhow::{ensure, Context, Result};
use ort::session::{builder::SessionBuilder, Session};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(test)]
mod tests;

/// Storage for an ONNX graph or an external initializer file, never a device choice.
#[derive(Clone, Debug)]
pub enum ModelData {
    File(PathBuf),
    Memory(Arc<[u8]>),
}

impl ModelData {
    pub fn file_path(&self) -> Option<&Path> {
        match self {
            Self::File(path) => Some(path),
            Self::Memory(_) => None,
        }
    }
}

/// `name` is the exact relative `location` stored in the ONNX external_data entry.
#[derive(Clone, Debug)]
pub struct ExternalInitializer {
    pub name: String,
    pub data: ModelData,
}

/// Graph plus the complete caller-declared set of external initializer files.
/// No graph parsing is performed to check completeness or reject unused declarations.
#[derive(Clone, Debug)]
pub struct ModelSource {
    pub graph: ModelData,
    pub external_initializers: Vec<ExternalInitializer>,
}

impl ModelSource {
    pub fn file(path: impl Into<PathBuf>) -> Self {
        Self {
            graph: ModelData::File(path.into()),
            external_initializers: Vec::new(),
        }
    }

    pub fn memory(bytes: Arc<[u8]>) -> Self {
        Self {
            graph: ModelData::Memory(bytes),
            external_initializers: Vec::new(),
        }
    }

    pub fn file_path(&self) -> Option<&Path> {
        self.graph.file_path()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalInitializerIdentity {
    pub name: String,
    pub sha256: [u8; 32],
}

/// Graph/weight identity digests; provider and allocation/residency are separate axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSourceIdentity {
    pub graph_sha256: [u8; 32],
    /// Sorted by exact ONNX location, independent of injection order.
    pub external_initializers: Vec<ExternalInitializerIdentity>,
}

impl ModelSourceIdentity {
    /// Stable identity key including all explicitly supplied external initializer entries.
    pub fn sha256(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"pm-ai-model-source-v1\0");
        hash.update(self.graph_sha256);
        for external in &self.external_initializers {
            hash.update((external.name.len() as u64).to_le_bytes());
            hash.update(external.name.as_bytes());
            hash.update(external.sha256);
        }
        hash.finalize().into()
    }
}

/// A validated source snapshot. Recreate after changing a file; stale sources fail load.
/// The supplied builder owns EP, precision, threading and optimization policy.
/// This service never selects a provider or retries a failed load on another provider.
pub struct ModelLoader {
    source: ModelSource,
    identity: ModelSourceIdentity,
    graph_file: Option<VerifiedFileDigest>,
    external_files: Vec<Option<VerifiedFileDigest>>,
}

impl ModelLoader {
    pub fn new(mut source: ModelSource) -> Result<Self> {
        let mut names = HashSet::new();
        for external in &source.external_initializers {
            validate_external_name(&external.name)?;
            ensure!(
                names.insert(&external.name),
                "duplicate external initializer location: {}",
                external.name
            );
        }
        source
            .external_initializers
            .sort_by(|a, b| a.name.cmp(&b.name));
        let (graph_sha256, graph_file) = verify_data(&source.graph)?;
        let model_parent = graph_file
            .as_ref()
            .and_then(|g| g.stamp.canonical_path.parent())
            .map(Path::to_path_buf);
        let mut external_files = Vec::new();
        let mut external_initializers = Vec::new();
        for external in &source.external_initializers {
            let (sha256, file) = verify_data(&external.data)
                .with_context(|| format!("external initializer {}", external.name))?;
            if let (Some(parent), Some(ext_digest)) = (&model_parent, &file) {
                ensure!(
                    ext_digest.stamp.canonical_path.starts_with(parent),
                    "external initializer {} escapes model directory {}",
                    external.name,
                    parent.display()
                );
            }
            external_files.push(file);
            external_initializers.push(ExternalInitializerIdentity {
                name: external.name.clone(),
                sha256,
            });
        }
        Ok(Self {
            source,
            identity: ModelSourceIdentity {
                graph_sha256,
                external_initializers,
            },
            graph_file,
            external_files,
        })
    }

    pub fn identity(&self) -> &ModelSourceIdentity {
        &self.identity
    }

    pub fn source(&self) -> &ModelSource {
        &self.source
    }

    pub(crate) fn from_verified_file(path: &Path, digest: &VerifiedFileDigest) -> Self {
        Self {
            source: ModelSource::file(path),
            identity: ModelSourceIdentity {
                graph_sha256: digest.digest,
                external_initializers: Vec::new(),
            },
            graph_file: Some(digest.clone()),
            external_files: Vec::new(),
        }
    }

    pub(crate) fn from_verified_file_with_external(
        path: &Path,
        digest: &VerifiedFileDigest,
        external: Option<(&Path, &VerifiedFileDigest)>,
    ) -> Result<Self> {
        let mut loader = Self::from_verified_file(path, digest);
        if let Some((ext_path, ext_digest)) = external {
            let ext_name = ext_path
                .file_name()
                .and_then(|name| name.to_str())
                .with_context(|| {
                    format!(
                        "external initializer filename is not valid UTF-8: {}",
                        ext_path.display()
                    )
                })?
                .to_owned();
            validate_external_name(&ext_name)?;
            loader.source.external_initializers.push(ExternalInitializer {
                name: ext_name.clone(),
                data: ModelData::File(ext_path.to_path_buf()),
            });
            loader
                .identity
                .external_initializers
                .push(ExternalInitializerIdentity {
                    name: ext_name,
                    sha256: ext_digest.digest,
                });
            loader.external_files.push(Some(ext_digest.clone()));
        }
        Ok(loader)
    }

    pub fn load(&self, mut builder: SessionBuilder) -> Result<Session> {
        self.ensure_current()?;
        let model_parent = self
            .graph_file
            .as_ref()
            .and_then(|g| g.stamp.canonical_path.parent());
        for (external, file) in self
            .source
            .external_initializers
            .iter()
            .zip(&self.external_files)
        {
            // When both graph and external initializer are on disk at the exact model-relative
            // location `<model_parent>/<external.name>`, ORT's `commit_from_file` reads the
            // sibling file natively without duplicating it into Rust heap memory.
            if let (Some(parent), Some(ext_digest)) = (model_parent, file.as_ref()) {
                let native_target = parent.join(&external.name);
                if std::fs::canonicalize(&native_target).ok().as_deref()
                    == Some(ext_digest.stamp.canonical_path.as_path())
                {
                    continue;
                }
            }
            let bytes = read_initializer(&external.data, file.as_ref())?;
            builder = builder
                .with_external_initializer_file_in_memory(&external.name, Cow::Owned(bytes))
                .map_err(|e| {
                    anyhow::anyhow!("register external initializer {}: {e:?}", external.name)
                })?;
        }
        self.ensure_current()?;
        let session = match &self.source.graph {
            ModelData::File(path) => builder.commit_from_file(path),
            ModelData::Memory(bytes) => builder.commit_from_memory(bytes),
        }
        .map_err(|e| anyhow::anyhow!("load ONNX model source: {e:?}"));
        self.ensure_current()?;
        // ORT AddExternalInitializersFromMemory copies buffers into the graph at
        // session creation; builder-owned buffers can then be freed (C API contract).
        session
    }

    fn ensure_current(&self) -> Result<()> {
        if let (ModelData::File(path), Some(digest)) = (&self.source.graph, &self.graph_file) {
            ensure_digest_current(path, digest)?;
        }
        for (external, digest) in self
            .source
            .external_initializers
            .iter()
            .zip(&self.external_files)
        {
            if let (ModelData::File(path), Some(digest)) = (&external.data, digest) {
                ensure_digest_current(path, digest)?;
            }
        }
        Ok(())
    }
}

fn validate_external_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty()
            && !name.contains(['\\', ':', '\0'])
            && name
                .split('/')
                .all(|part| !part.is_empty() && part != "." && part != ".."),
        "external initializer location must be a normalized relative path: {name:?}"
    );
    Ok(())
}

fn verify_data(data: &ModelData) -> Result<([u8; 32], Option<VerifiedFileDigest>)> {
    match data {
        ModelData::File(path) => {
            let metadata = path
                .metadata()
                .with_context(|| format!("open model source {}", path.display()))?;
            ensure!(
                metadata.is_file() && metadata.len() > 0,
                "model source must be a nonempty file"
            );
            let digest = VerifiedFileDigest::from_path(path)?;
            Ok((digest.digest, Some(digest)))
        }
        ModelData::Memory(bytes) => {
            ensure!(!bytes.is_empty(), "model source bytes must be nonempty");
            Ok((Sha256::digest(bytes).into(), None))
        }
    }
}

fn read_initializer(data: &ModelData, digest: Option<&VerifiedFileDigest>) -> Result<Vec<u8>> {
    match data {
        ModelData::Memory(bytes) => Ok(bytes.to_vec()),
        ModelData::File(path) => {
            let digest = digest.context("file source has no verified digest")?;
            ensure_digest_current(path, digest)?;
            let bytes = std::fs::read(path)
                .with_context(|| format!("read model source {}", path.display()))?;
            ensure_digest_current(path, digest)?;
            Ok(bytes)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifiedFileDigest {
    pub(crate) stamp: pm_cache::FileStamp,
    pub(crate) digest: [u8; 32],
}

impl VerifiedFileDigest {
    pub(crate) fn from_path(path: &Path) -> Result<Self> {
        let stamp = pm_cache::FileStamp::from_path(path)
            .with_context(|| format!("stat artifact {}", path.display()))?;
        File::open(&stamp.canonical_path)
            .with_context(|| format!("open artifact {}", path.display()))?;
        let digest = stamp.digest();
        Ok(Self { stamp, digest })
    }
}

pub(crate) fn ensure_digest_current(path: &Path, expected: &VerifiedFileDigest) -> Result<()> {
    let current = VerifiedFileDigest::from_path(path)?;
    ensure!(
        current.stamp == expected.stamp,
        "artifact changed while verifying {}",
        path.display()
    );
    Ok(())
}
