//! Resolve the graph, optional external weights and their verified on-disk identity.
use crate::model_source::{ensure_digest_current, VerifiedFileDigest};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct RetouchPaths {
    pub model: PathBuf,
    pub report: PathBuf,
    /// Optional provenance metadata, never a model-loading requirement.
    pub reference_manifest: Option<PathBuf>,
}

impl RetouchPaths {
    pub fn from_model(model: impl AsRef<Path>) -> Self {
        let model = model.as_ref().to_path_buf();
        let mut report = model.as_os_str().to_owned();
        report.push(".export.json");
        Self {
            model,
            report: report.into(),
            reference_manifest: None,
        }
    }
}

pub(super) fn runtime_file_digest(path: &Path) -> Result<VerifiedFileDigest> {
    VerifiedFileDigest::from_path(path)
}

pub(super) fn verify_model(path: &Path) -> Result<VerifiedFileDigest> {
    let metadata = path
        .metadata()
        .with_context(|| format!("open retouch model {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() > 0,
        "retouch model must be a nonempty file"
    );
    VerifiedFileDigest::from_path(path)
}

fn external_data_candidate(model_path: &Path) -> Option<PathBuf> {
    let mut os = model_path.as_os_str().to_os_string();
    os.push(".data");
    let candidate = PathBuf::from(os);
    candidate.is_file().then_some(candidate)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VerifiedRetouchModel {
    pub(super) graph: VerifiedFileDigest,
    pub(super) external_data: Option<(PathBuf, VerifiedFileDigest)>,
}

impl VerifiedRetouchModel {
    pub(super) fn ensure_current(&self, model_path: &Path) -> Result<()> {
        ensure_digest_current(model_path, &self.graph)?;
        match &self.external_data {
            Some((ext_path, ext_digest)) => ensure_digest_current(ext_path, ext_digest)?,
            None => ensure!(
                external_data_candidate(model_path).is_none(),
                "external retouch weights appeared while verifying {}",
                model_path.display()
            ),
        }
        Ok(())
    }

    pub(super) fn combined_digest(&self) -> [u8; 32] {
        let Some((_, ext)) = &self.external_data else {
            return self.graph.digest;
        };
        let mut hash = Sha256::new();
        hash.update(b"pm-retouch-model-v1\0");
        hash.update(self.graph.digest);
        hash.update(ext.digest);
        hash.finalize().into()
    }

    pub(super) fn total_bytes(&self) -> u64 {
        self.graph.stamp.byte_len.saturating_add(
            self.external_data
                .as_ref()
                .map_or(0, |(_, ext)| ext.stamp.byte_len),
        )
    }

    pub(super) fn is_strong(&self) -> bool {
        self.graph.stamp.is_strong()
            && self
                .external_data
                .as_ref()
                .is_none_or(|(_, ext)| ext.stamp.is_strong())
    }
}

pub(super) fn verify_retouch_model(path: &Path) -> Result<VerifiedRetouchModel> {
    let graph = verify_model(path)?;
    let external_data = match external_data_candidate(path) {
        Some(ext_path) => {
            let ext_digest = VerifiedFileDigest::from_path(&ext_path).with_context(|| {
                format!("verify external retouch weights {}", ext_path.display())
            })?;
            Some((ext_path, ext_digest))
        }
        None => None,
    };
    Ok(VerifiedRetouchModel {
        graph,
        external_data,
    })
}
