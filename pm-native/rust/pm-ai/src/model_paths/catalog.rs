//! Request-local selection from the compiled analysis adapters and reviewed manifest.

use super::{cached_default, ModelPathsConfig, RuntimeModelEntry};
use crate::{
    analysis_models::AnalysisModelKind,
    analyzer::AnalysisScope,
    model_manifest::{self, ModelRecord},
};
use anyhow::{ensure, Context, Result};
use serde::de::{Error, MapAccess, Visitor};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fmt,
    marker::PhantomData,
    path::{Component, Path, PathBuf},
    rc::Rc,
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Clone)]
pub struct ModelCatalogSnapshot(Arc<Catalog>);

struct Catalog {
    config: ModelPathsConfig,
    analysis: BTreeMap<&'static str, AnalysisBinding>,
    fingerprint: [u8; 32],
    base: [u8; 32],
    full: [u8; 32],
}

pub(crate) struct AnalysisBinding {
    pub kind: AnalysisModelKind,
    pub entry: RuntimeModelEntry,
    pub record: Option<ModelRecord>,
    scope: AnalysisScope,
}

impl AnalysisBinding {
    /// Return absence only for an actually missing file, not an invalid link or directory.
    pub(crate) fn installed_path(&self, directory: &Path) -> Result<Option<PathBuf>> {
        let path = super::configured_file(directory, &self.entry);
        if matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            return Ok(None);
        }
        let root = directory.canonicalize()?;
        let allowed = if path.starts_with(directory.join("../ml/exports/body_condition_v1")) {
            root.parent()
                .context("missing condition export root")?
                .join("ml/exports/body_condition_v1")
        } else {
            root
        };
        let check = |file: &Path| -> Result<()> {
            let actual = file
                .canonicalize()
                .with_context(|| format!("resolve {}", file.display()))?;
            ensure!(
                actual.starts_with(&allowed) && actual.is_file(),
                "{}: invalid model file or link: {}",
                self.kind.id(),
                file.display()
            );
            Ok(())
        };
        check(&path)?;
        if let Some(record) = &self.record {
            model_manifest::check_companion(record, &path)?;
            for name in record.artifact.external_data.keys() {
                check(&path.with_file_name(name))?;
            }
        }
        Ok(Some(path))
    }
}

impl fmt::Debug for ModelCatalogSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ModelCatalogSnapshot")
            .field(&self.catalog_fingerprint())
            .finish()
    }
}

thread_local! {
    static ACTIVE: RefCell<Vec<Option<ModelCatalogSnapshot>>> = const { RefCell::new(Vec::new()) };
}

/// Thread-bound. Enter a clone of the snapshot separately on each worker.
#[must_use]
pub struct ModelCatalogGuard {
    index: usize,
    _local: PhantomData<Rc<()>>,
}

impl Drop for ModelCatalogGuard {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|stack| {
            stack[self.index] = None;
            while matches!(stack.last(), Some(None)) {
                stack.pop();
            }
        });
    }
}

impl ModelCatalogSnapshot {
    /// Inherit an entered request, otherwise select the current paths once. No weight I/O.
    pub fn capture() -> Result<Self> {
        if let Some(active) = Self::entered() {
            return Ok(active);
        }
        let Some(path) = std::env::var_os("PM_MODEL_PATHS_CONFIG").map(PathBuf::from) else {
            static DEFAULT: OnceLock<ModelCatalogSnapshot> = OnceLock::new();
            if let Some(snapshot) = DEFAULT.get() {
                return Ok(snapshot.clone());
            }
            let snapshot = Self::from_config(cached_default()?.clone())?;
            return Ok(DEFAULT.get_or_init(|| snapshot).clone());
        };
        // Compare the actual small config, not a path or an mtime (in-place rollback).
        static LAST: Mutex<Option<(Vec<u8>, ModelCatalogSnapshot)>> = Mutex::new(None);
        let bytes = std::fs::read(&path)
            .with_context(|| format!("read PM_MODEL_PATHS_CONFIG {}", path.display()))?;
        if let Some((previous, snapshot)) = &*LAST.lock().unwrap_or_else(|e| e.into_inner()) {
            if previous == &bytes {
                return Ok(snapshot.clone());
            }
        }
        let config = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse PM_MODEL_PATHS_CONFIG {}", path.display()))?;
        let snapshot = Self::from_config(config)?;
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some((bytes, snapshot.clone()));
        Ok(snapshot)
    }

    pub(crate) fn entered() -> Option<Self> {
        ACTIVE.with_borrow(|stack| stack.last().cloned().flatten())
    }

    pub fn enter(&self) -> ModelCatalogGuard {
        ACTIVE.with_borrow_mut(|stack| {
            let index = stack.len();
            stack.push(Some(self.clone()));
            ModelCatalogGuard {
                index,
                _local: PhantomData,
            }
        })
    }

    /// A candidate may select versions, never supply its own trusted digests or adapters.
    pub fn from_config(config: ModelPathsConfig) -> Result<Self> {
        ensure!(config.schema_version == 1, "unsupported model paths schema");
        for id in config.pretrained.keys() {
            ensure!(
                !config.custom.contains_key(id),
                "duplicate runtime model: {id}"
            );
        }
        let defaults = cached_default()?;
        let manifest = model_manifest::verification_manifest()?;
        let mut analysis = BTreeMap::new();
        for &(kind, id, scope) in AnalysisModelKind::ADAPTERS {
            let original = defaults
                .pretrained
                .get(id)
                .or_else(|| defaults.custom.get(id))
                .with_context(|| format!("missing original adapter: {id}"))?;
            let entry = config.pretrained.get(id).or_else(|| config.custom.get(id));
            let required = original.required
                || manifest
                    .models
                    .iter()
                    .any(|m| m.filename == kind.filename() && m.required);
            let Some(entry) = entry.filter(|e| e.enabled) else {
                ensure!(
                    !required,
                    "required analysis model missing or disabled: {id}"
                );
                continue;
            };
            ensure!(
                !required || entry.required,
                "cannot downgrade required model: {id}"
            );
            ensure!(
                entry.category == original.category,
                "wrong model category: {id}"
            );
            validate_path(kind, entry)?;
            let record = if let Some(pin) = &entry.manifest_id {
                let baseline = manifest.models.iter().filter(|m| {
                    m.filename == kind.filename() && original.manifest_id == entry.manifest_id
                });
                // A non-default release needs an explicit revision and an adapter-specific
                // review. Neither filename coincidence nor a path-supplied SHA is authority.
                let candidates = manifest
                    .analysis_versions
                    .get(id)
                    .into_iter()
                    .flatten()
                    .filter(|_| entry.version.is_some());
                let record = baseline
                    .chain(candidates)
                    .find(|m| {
                        m.id == *pin
                            && entry
                                .version
                                .as_ref()
                                .is_none_or(|v| v == &m.source.revision)
                    })
                    .with_context(|| {
                        format!(
                            "{id}: unreviewed or incompatible model {pin} {:?}",
                            entry.version
                        )
                    })?;
                ensure!(
                    record.filename == entry.filename,
                    "{id}: manifest filename mismatch"
                );
                ensure!(
                    !entry.development_only
                        && record.compliance.approval != "blocked"
                        && record.artifact.bytes > 0,
                    "{id}: unavailable model {pin}"
                );
                ensure!(
                    !record.required || entry.required,
                    "{id}: required manifest model"
                );
                if let Some(data) = &entry.data_path {
                    ensure!(
                        record.artifact.external_data.keys().any(|name| {
                            Path::new(&entry.path).with_file_name(name) == Path::new(data)
                        }),
                        "{id}: external data path not pinned: {data}"
                    );
                }
                Some(record.clone())
            } else {
                ensure!(
                    original.development_only
                        && entry.development_only
                        && !entry.required
                        && entry.filename == kind.filename()
                        && entry.data_path.is_none()
                        && entry.version.is_none(),
                    "{id}: missing manifestId"
                );
                None
            };
            analysis.insert(
                id,
                AnalysisBinding {
                    kind,
                    entry: entry.clone(),
                    record,
                    scope,
                },
            );
        }
        let digest = |scope: AnalysisScope| -> Result<[u8; 32]> {
            let mut hash = Sha256::new();
            hash.update(b"pm-analysis-bindings-v1\0");
            hash.update([u8::from(scope.includes_body_shaping())]);
            for (id, binding) in &analysis {
                if scope.satisfies(binding.scope) {
                    let pin = binding
                        .record
                        .as_ref()
                        .map(|m| (&m.source.revision, &m.artifact, &m.compliance.approval));
                    hash.update(serde_json::to_vec(&(id, &binding.entry, pin))?);
                }
            }
            Ok(hash.finalize().into())
        };
        let base = digest(AnalysisScope::Base)?;
        let full = digest(AnalysisScope::Full)?;
        let mut hash = Sha256::new();
        hash.update(b"pm-model-catalog-v1\0");
        hash.update(full);
        hash.update(serde_json::to_vec(&config)?);
        Ok(Self(Arc::new(Catalog {
            config,
            analysis,
            fingerprint: hash.finalize().into(),
            base,
            full,
        })))
    }

    pub fn config(&self) -> &ModelPathsConfig {
        &self.0.config
    }

    /// Exact reviewed release selected for this adapter, without opening any files.
    pub fn analysis_record(&self, kind: AnalysisModelKind) -> Option<&ModelRecord> {
        self.binding(kind)?.record.as_ref()
    }

    /// For request routing and existence caches, not a pixel content key.
    pub fn catalog_fingerprint(&self) -> [u8; 32] {
        self.0.fingerprint
    }

    pub fn fingerprint(&self, scope: AnalysisScope) -> [u8; 32] {
        match scope {
            AnalysisScope::Base => self.0.base,
            AnalysisScope::Full => self.0.full,
        }
    }

    pub(crate) fn binding(&self, kind: AnalysisModelKind) -> Option<&AnalysisBinding> {
        self.0.analysis.get(kind.id())
    }

    pub(super) fn runtime_entry(
        &self,
        key: &str,
    ) -> Option<(&RuntimeModelEntry, Option<&AnalysisBinding>)> {
        for &(kind, id, _) in AnalysisModelKind::ADAPTERS {
            let binding = self.binding(kind);
            if key == id
                || key == kind.filename()
                || binding.is_some_and(|b| key == b.entry.filename || key == b.entry.path)
            {
                let selected = binding.filter(|b| b.record.is_some())?;
                return Some((&selected.entry, Some(selected)));
            }
        }
        let entry = super::find_runtime_entry(self.config(), key)?;
        let original = super::find_runtime_entry(cached_default().ok()?, &entry.filename)?;
        (entry.enabled
            && !entry.development_only
            && entry.manifest_id.is_some()
            && entry.manifest_id == original.manifest_id
            && !AnalysisModelKind::ADAPTERS
                .iter()
                .any(|(kind, _, _)| kind.filename() == entry.filename))
        .then_some((entry, None))
    }

    pub(crate) fn bindings(&self, scope: AnalysisScope) -> impl Iterator<Item = &AnalysisBinding> {
        self.0
            .analysis
            .values()
            .filter(move |b| scope.satisfies(b.scope))
    }

    /// Probe only the requested scope. No ORT sessions or device allocations.
    pub fn available_analysis_models(
        &self,
        directory: &Path,
        scope: AnalysisScope,
    ) -> Result<Vec<AnalysisModelKind>> {
        let _guard = self.enter();
        let mut models = Vec::new();
        for binding in self.bindings(scope) {
            if binding.kind.resolve(directory)?.is_some() {
                models.push(binding.kind);
            }
        }
        Ok(models)
    }
}

fn validate_path(kind: AnalysisModelKind, entry: &RuntimeModelEntry) -> Result<()> {
    let path = Path::new(&entry.path);
    let condition = kind == AnalysisModelKind::BodyCondition
        && path.parent() == Some(Path::new("../ml/exports/body_condition_v1"));
    ensure!(
        (condition || path.components().all(|c| matches!(c, Component::Normal(_))))
            && !entry.path.contains(['\\', ':', '\0'])
            && path.file_name().and_then(|s| s.to_str()) == Some(entry.filename.as_str()),
        "{}: invalid model path {}",
        kind.id(),
        entry.path
    );
    Ok(())
}

// Serde's default BTreeMap visitor silently replaces a duplicate binding.
pub(super) fn unique_entries<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> Result<BTreeMap<String, RuntimeModelEntry>, D::Error> {
    struct Entries;
    impl<'de> Visitor<'de> for Entries {
        type Value = BTreeMap<String, RuntimeModelEntry>;

        fn expecting(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt.write_str("unique model bindings")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut entries = BTreeMap::new();
            while let Some((id, entry)) = map.next_entry::<String, RuntimeModelEntry>()? {
                if entries.contains_key(&id) {
                    return Err(A::Error::custom(format!("duplicate model binding: {id}")));
                }
                entries.insert(id, entry);
            }
            Ok(entries)
        }
    }
    de.deserialize_map(Entries)
}
