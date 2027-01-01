//! One catalog and set of file versions for the entire provider chain.
use super::*;
use std::collections::BTreeMap;

pub(super) struct ResolvedModel<'a> {
    pub(super) kind: AnalysisModelKind,
    pub(super) strict: bool,
    pub(super) catalog: &'a ModelCatalogSnapshot,
    pub(super) name: &'a str,
    pub(super) manifest_id: &'a str,
    pub(super) revision: &'a str,
    pub(super) path: PathBuf,
    pub(super) stamp: FileStamp,
    pub(super) sha: [u8; 32],
    pub(super) external_stamps: Vec<(PathBuf, FileStamp)>,
    pub(super) external: Option<[u8; 32]>,
    model_bytes: u64,
}

impl<'a> ResolvedModel<'a> {
    pub(super) fn read(
        kind: AnalysisModelKind,
        strict: bool,
        catalog: &'a ModelCatalogSnapshot,
        path: PathBuf,
    ) -> Result<Self> {
        let stamp = FileStamp::from_path(&path)
            .with_context(|| format!("stat analysis model {}", path.display()))?;
        let sha = stamp.digest();
        let record = catalog.analysis_record(kind);
        let mut paths = BTreeMap::new();
        if let Some(rec) = record {
            // Required siblings must survive from resolution through session
            // creation. A disappearing template must fail the same way as a weight.
            for (name, _) in rec.sibling_artifacts() {
                paths.insert(name.clone(), path.with_file_name(name));
            }
        }
        if let Some(ext) = crate::cache_hub::external_weights_candidate(&path) {
            if let Some(name) = ext.file_name().and_then(|s| s.to_str()) {
                paths.entry(name.to_string()).or_insert(ext);
            }
        }

        let mut model_bytes = stamp.byte_len;
        let mut external_stamps = Vec::with_capacity(paths.len());
        // The lexicographic order and the absence of a digest for an empty set
        // are both part of the existing session key.
        let mut entries = Vec::with_capacity(paths.len());
        for (name, sibling) in &paths {
            let sibling_stamp = FileStamp::from_path(sibling).with_context(|| {
                format!("stat analysis companion {}", sibling.display())
            })?;
            model_bytes = model_bytes.saturating_add(sibling_stamp.byte_len);
            entries.push((name.as_str(), sibling_stamp.digest()));
            external_stamps.push((sibling.clone(), sibling_stamp));
        }
        let external = if entries.is_empty() {
            None
        } else {
            Some(pm_cache::sha256_bytes(&serde_json::to_vec(&entries)?))
        };
        Ok(Self {
            kind,
            strict,
            catalog,
            name: record.map_or_else(|| kind.filename(), |r| r.filename.as_str()),
            manifest_id: record.map_or_else(|| kind.id(), |r| r.id.as_str()),
            revision: record.map_or("local", |r| r.source.revision.as_str()),
            path,
            stamp,
            sha,
            external_stamps,
            external,
            model_bytes,
        })
    }

    pub(super) fn host_estimate(&self) -> u64 {
        self.model_bytes
            .saturating_add(self.model_bytes / 2)
            .saturating_add(160 * 1024 * 1024)
    }

    pub(super) fn verify_after_load(&self) -> Result<()> {
        let post_stamp = FileStamp::from_path(&self.path)
            .with_context(|| format!("stat analysis model {} after load", self.path.display()))?;
        let external_unchanged = companions_unchanged(&self.external_stamps)
            && crate::cache_hub::external_weights_candidate(&self.path)
                .is_none_or(|ext| self.external_stamps.iter().any(|(p, _)| p == &ext));
        ensure!(
            post_stamp == self.stamp && external_unchanged,
            "analysis model changed during load"
        );
        Ok(())
    }

    pub(super) fn trace_targets(
        &self,
        targets: &[crate::runtime::ExecutionTarget],
        started: Option<std::time::Instant>,
    ) {
        trace::event("model", || {
            json!({
                "model": self.name,
                "strict": self.strict,
                "providers": targets.iter().map(|t| t.display_label()).collect::<Vec<_>>(),
                "manifest_id": self.manifest_id,
                "revision": self.revision,
                "sha256": trace::hex(self.sha),
                "external_sha256": self.external.map(trace::hex),
                "model_bytes": self.model_bytes,
                "resolve_ms": trace::ms(started),
            })
        });
    }
}

pub(super) fn companions_unchanged(stamps: &[(PathBuf, FileStamp)]) -> bool {
    stamps
        .iter()
        .all(|(path, stamp)| FileStamp::from_path(path).ok().as_ref() == Some(stamp))
}
