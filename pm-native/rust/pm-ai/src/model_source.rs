//! ONNX artifact sources, independent of execution providers and device residency.
//!
//! Files and immutable memory use the same content identity when their graph and
//! declared external initializer bytes match. Callers must declare every external
//! ONNX `location` to obtain a complete identity; this module does not parse ONNX.
//! File loading retains ORT's model-relative external lookup for compatibility.
//! Memory loading never retries as a file, but is not a filesystem sandbox: ORT
//! may attempt to resolve undeclared locations. NativePhotoAnalyzer's injected
//! analysis provider uses this source contract; standalone model constructors
//! using `session::pm_session*` still load directly.

use anyhow::{ensure, Context, Result};
use ort::session::{builder::SessionBuilder, Session};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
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

/// Actual graph/weight digests; provider and allocation/residency are separate axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSourceIdentity {
    pub graph_sha256: [u8; 32],
    /// Sorted by exact ONNX location, independent of injection order.
    pub external_initializers: Vec<ExternalInitializerIdentity>,
}

impl ModelSourceIdentity {
    /// Stable content key including all explicitly supplied external initializer files.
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

/// A verified source snapshot. Recreate after changing a file; stale sources fail load.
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
        let mut external_files = Vec::new();
        let mut external_initializers = Vec::new();
        for external in &source.external_initializers {
            let (sha256, file) = verify_data(&external.data)
                .with_context(|| format!("external initializer {}", external.name))?;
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
                graph_sha256: digest.sha256,
                external_initializers: Vec::new(),
            },
            graph_file: Some(digest.clone()),
            external_files: Vec::new(),
        }
    }

    pub fn load(&self, mut builder: SessionBuilder) -> Result<Session> {
        self.ensure_current()?;
        for (external, file) in self
            .source
            .external_initializers
            .iter()
            .zip(&self.external_files)
        {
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
            let digest = verified_file_digest(path, None)?;
            Ok((digest.sha256, Some(digest)))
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

#[derive(Clone, Debug)]
pub(crate) struct VerifiedFileDigest {
    pub(crate) stat: pm_cache::SourceFileStat,
    // Keep the original optimized key's Debug bytes, independently of the stronger reuse guard.
    pub(crate) stamp: Option<(u64, Option<std::time::SystemTime>)>,
    pub(crate) sha256: [u8; 32],
}

pub(crate) fn file_stamp(path: &Path) -> Option<(u64, Option<std::time::SystemTime>)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.len(), meta.modified().ok()))
}

pub(crate) fn file_sha256_digest(path: &Path) -> Result<[u8; 32]> {
    let mut f = File::open(path).with_context(|| format!("open artifact {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    #[cfg(test)]
    let mut bytes_hashed = 0u64;
    loop {
        let n = f.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        h.update(&buffer[..n]);
        #[cfg(test)]
        {
            bytes_hashed += n as u64;
        }
    }
    #[cfg(test)]
    crate::retouch_endpoint::digest_tests::observe_digest_read(path, bytes_hashed);
    Ok(h.finalize().into())
}

pub(crate) fn ensure_digest_current(path: &Path, digest: &VerifiedFileDigest) -> Result<()> {
    File::open(path).with_context(|| format!("open artifact {}", path.display()))?;
    ensure!(
        pm_cache::stat_file(path)? == digest.stat && file_stamp(path) == digest.stamp,
        "artifact changed while verifying {}",
        path.display()
    );
    Ok(())
}

pub(crate) fn verified_file_digest(
    path: &Path,
    cached: Option<&VerifiedFileDigest>,
) -> Result<VerifiedFileDigest> {
    let stat = pm_cache::stat_file(path)?;
    let stamp = file_stamp(path);
    // SourceFileStat has no inode/ctime identity on non-Unix; keep full reads there.
    let cached =
        cached.filter(|digest| stat.file_id != 0 && digest.stat == stat && digest.stamp == stamp);
    let sha256 = match cached {
        Some(digest) => digest.sha256,
        None => file_sha256_digest(path)?,
    };
    let digest = VerifiedFileDigest {
        stat,
        stamp,
        sha256,
    };
    ensure_digest_current(path, &digest)?;
    Ok(digest)
}
