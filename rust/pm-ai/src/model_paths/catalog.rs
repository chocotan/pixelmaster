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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedRuntimeBinding {
    pub path: PathBuf,
    pub manifest_id: String,
    pub revision: String,
    pub artifact_digest: [u8; 32],
}

fn record_artifact_digest(record: &ModelRecord) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"pm-model-binding-v1\0");
    hash.update(record.id.as_bytes());
    hash.update([0]);
    hash.update(record.filename.as_bytes());
    hash.update([0]);
    hash.update(record.source.revision.as_bytes());
    hash.update([0]);
    hash.update(record.artifact.sha256.as_bytes());
    hash.update(record.artifact.bytes.to_le_bytes());
    for (name, ext) in record.sibling_artifacts() {
        // The same file in a different role changes the adapter contract.
        hash.update([if record.companions.contains_key(name) { 2 } else { 1 }]);
        hash.update(name.as_bytes());
        hash.update([0]);
        hash.update(ext.sha256.as_bytes());
        hash.update(ext.bytes.to_le_bytes());
    }
    hash.finalize().into()
}

#[derive(Clone)]
pub struct ModelCatalogSnapshot(Arc<Catalog>);

struct Catalog {
    config: ModelPathsConfig,
    analysis: BTreeMap<&'static str, AnalysisBinding>,
    analysis_errors: BTreeMap<&'static str, (AnalysisScope, String)>,
    disabled_required: Vec<AnalysisModelKind>,
    auxiliary: BTreeMap<&'static str, ModelRecord>,
    retouch: BTreeMap<String, model_manifest::RetouchRelease>,
    #[cfg(feature = "local-retouch")]
    local: BTreeMap<String, model_manifest::LocalPin>,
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
    /// A requested revision is a content pin. Keep ordinary discovery cheap
    /// for adapters without a selected version. Successful checks are cached
    /// by file identity and the expected digest.
    pub(crate) fn verify_installation(&self, path: &Path) -> Result<()> {
        let record = self.record.as_ref().context("missing analysis model record")?;
        if self.entry.version.is_some() {
            model_manifest::verify_file_integrity(record, path)
        } else {
            model_manifest::verify_file(record, path)
        }
    }

    /// Return absence only for an actually missing file, not an invalid link or directory.
    pub(crate) fn installed_path(&self, directory: &Path) -> Result<Option<PathBuf>> {
        self.entry.installed_path(directory, self.record.as_ref())
    }
}

impl RuntimeModelEntry {
    fn installed_path(
        &self,
        directory: &Path,
        record: Option<&ModelRecord>,
    ) -> Result<Option<PathBuf>> {
        let path = super::configured_file(directory, self);
        if matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
            return Ok(None);
        }
        let root = std::fs::canonicalize(directory)?;
        let allowed = if path.starts_with(directory.join("../ml/exports/body_condition")) {
            let cond_root = root
                .parent()
                .context("missing condition export root")?
                .join("ml/exports/body_condition");
            std::fs::canonicalize(&cond_root)
                .with_context(|| format!("resolve condition export root {}", cond_root.display()))?
        } else {
            root
        };
        let check = |file: &Path| -> Result<()> {
            let actual = std::fs::canonicalize(file)
                .with_context(|| format!("resolve {}", file.display()))?;
            let meta = std::fs::metadata(&actual)
                .with_context(|| format!("stat {}", actual.display()))?;
            ensure!(
                actual.starts_with(&allowed) && meta.is_file() && meta.len() > 0,
                "{}: invalid or empty model file or link: {}",
                self.filename,
                file.display()
            );
            Ok(())
        };
        check(&path)?;
        if let Some(record) = record {
            for (name, _) in record.sibling_artifacts() {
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
        let snapshot = Self::capture_runtime()?;
        snapshot.validate_base()?;
        Ok(snapshot)
    }

    /// Pin all bindings once; a tool must not require unrelated analysis adapters.
    pub fn capture_runtime() -> Result<Self> {
        if let Some(active) = Self::entered() {
            return Ok(active);
        }
        Self::current_runtime()
    }

    /// Residency follows the live directory, not a worker's pinned export.
    pub fn current_runtime() -> Result<Self> {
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
        let snapshot = Self::resolve_config(config)?;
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
        let snapshot = Self::resolve_config(config)?;
        snapshot.validate_analysis(AnalysisScope::Full)?;
        Ok(snapshot)
    }

    pub fn validate_base(&self) -> Result<()> {
        self.validate_analysis(AnalysisScope::Base)
    }

    pub fn validate_analysis(&self, scope: AnalysisScope) -> Result<()> {
        for (required, error) in self.0.analysis_errors.values() {
            ensure!(!scope.satisfies(*required), "{error}");
        }
        for kind in &self.0.disabled_required {
            ensure!(
                !scope.satisfies(kind.scope()),
                "required analysis model missing or disabled: {}",
                kind.id()
            );
        }
        Ok(())
    }

    fn resolve_config(config: ModelPathsConfig) -> Result<Self> {
        ensure!(config.schema_version == 1, "unsupported model paths schema");
        for (id, entry) in config.pretrained.iter().chain(&config.custom) {
            if entry.enabled {
                model_manifest::ensure_not_retired(&entry.filename)?;
                ensure!(id != "landmark_2d106", "旧关键点配置 {id} 已退休，请更新模型包");
                ensure!(id != "yolov8n_pose", "旧姿态配置 {id} 已退休，请更新模型包");
            }
        }
        for id in config.pretrained.keys() {
            ensure!(
                !config.custom.contains_key(id),
                "duplicate runtime model: {id}"
            );
        }
        let defaults = cached_default()?;
        let manifest = model_manifest::verification_manifest()?;
        let mut analysis = BTreeMap::new();
        let mut analysis_errors = BTreeMap::new();
        let mut disabled_required = Vec::new();
        let resolve =
            |kind: AnalysisModelKind, id: &'static str, scope| -> Result<Option<AnalysisBinding>> {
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
                let Some(entry) = entry else {
                    ensure!(
                        !required,
                        "required analysis model missing or disabled: {id}"
                    );
                    return Ok(None);
                };
                if !entry.enabled && !required {
                    return Ok(None);
                }
                ensure!(
                    !required || entry.required,
                    "cannot downgrade required model: {id}"
                );
                ensure!(
                    entry.category == original.category,
                    "wrong model category: {id}"
                );
                validate_path(id, entry)?;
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
                Ok(Some(AnalysisBinding {
                    kind,
                    entry: entry.clone(),
                    record,
                    scope,
                }))
            };
        for &(kind, id, scope) in AnalysisModelKind::ADAPTERS {
            match resolve(kind, id, scope) {
                // An explicit, reviewed deactivation stops new requests but is
                // still authority to drain the old instance after its last lease.
                Ok(Some(binding)) if !binding.entry.enabled => disabled_required.push(kind),
                Ok(Some(binding)) => {
                    analysis.insert(id, binding);
                }
                Ok(None) => {}
                Err(error) => {
                    analysis_errors.insert(id, (scope, format!("{error:#}")));
                }
            }
        }
        // Only the compiled adapter can select its approved file. Invalid optional
        // bindings must not disable unrelated work or revive a flat install.
        let mut auxiliary = BTreeMap::new();
        for (id, original) in defaults.pretrained.iter().chain(&defaults.custom) {
            if AnalysisModelKind::ADAPTERS
                .iter()
                .any(|(_, name, _)| name == id)
            {
                continue;
            }
            let Some(entry) = config.pretrained.get(id).or_else(|| config.custom.get(id)) else {
                continue;
            };
            let Some(record) = manifest
                .models
                .iter()
                .find(|m| m.filename == original.filename)
            else {
                continue;
            };
            if entry.enabled
                && !entry.development_only
                && entry.category == original.category
                && entry.filename == original.filename
                && entry.manifest_id == original.manifest_id
                && entry.manifest_id.as_ref() == Some(&record.id)
                && entry
                    .version
                    .as_ref()
                    .is_none_or(|v| v == &record.source.revision)
                && record.compliance.approval == "approved"
                && entry.data_path.as_ref().is_none_or(|data| {
                    record
                        .artifact
                        .external_data
                        .keys()
                        .any(|name| Path::new(&entry.path).with_file_name(name) == Path::new(data))
                })
                && validate_path(id, entry).is_ok()
            {
                auxiliary.insert(id.as_str(), record.clone());
            }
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
                    if let Some(record) = binding.record.as_ref().filter(|m| !m.companions.is_empty()) {
                        hash.update(serde_json::to_vec(&record.companions)?);
                    }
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
        #[cfg(feature = "local-retouch")]
        let local = {
            let pins = model_manifest::LocalPin::inventory()?;
            ensure!(pins.keys().all(|k| !manifest.retouch_releases.contains_key(k)
                && defaults.retouch_models.contains_key(k)), "local retouch pin conflicts with release or adapter");
            hash.update(include_bytes!("../../../../config/local-retouch.json"));
            pins
        };
        Ok(Self(Arc::new(Catalog {
            config,
            analysis,
            analysis_errors,
            disabled_required,
            auxiliary,
            #[cfg(feature = "local-retouch")]
            local,
            retouch: manifest.retouch_releases,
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

    /// Enumerate only the reviewed versions selected by this catalog, keyed by adapter filename.
    pub fn selected_analysis_records(&self) -> impl Iterator<Item = (&'static str, &ModelRecord)> {
        self.0.analysis.values().filter_map(|binding| {
            Some((binding.kind.filename(), binding.record.as_ref()?))
        })
    }

    /// Invalid replacements are not authority to retire an accepted release.
    pub fn retires_analysis(&self, kind: AnalysisModelKind, loaded: &Self) -> bool {
        if Arc::ptr_eq(&self.0, &loaded.0)
            || self
                .0
                .analysis_errors
                .values()
                .any(|(scope, _)| kind.scope().satisfies(*scope))
        {
            return false;
        }
        let Some(current) = self.analysis_record(kind) else {
            let id = kind.id();
            return self
                .config()
                .pretrained
                .get(id)
                .or_else(|| self.config().custom.get(id))
                .is_none_or(|entry| !entry.enabled);
        };
        loaded.analysis_record(kind).is_some_and(|old| {
            current.id != old.id
                || current.filename != old.filename
                || current.source.revision != old.source.revision
                || current.artifact != old.artifact
                || current.companions != old.companions
        })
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

    pub(super) fn runtime_entry(&self, key: &str) -> Option<(&RuntimeModelEntry, &ModelRecord)> {
        for &(kind, id, _) in AnalysisModelKind::ADAPTERS {
            let binding = self.binding(kind);
            if key == id
                || key == kind.filename()
                || binding.is_some_and(|b| key == b.entry.filename || key == b.entry.path)
            {
                let selected = binding?;
                return Some((&selected.entry, selected.record.as_ref()?));
            }
        }
        let config = self.config();
        self.0.auxiliary.iter().find_map(|(&id, record)| {
            let entry = config
                .pretrained
                .get(id)
                .or_else(|| config.custom.get(id))?;
            (key == id || key == entry.filename || key == entry.path).then_some((entry, record))
        })
    }

    fn installed_model(&self, directory: &Path, key: &str) -> Result<(PathBuf, &ModelRecord)> {
        let (entry, record) = self
            .runtime_entry(key)
            .with_context(|| format!("{key}: missing, disabled or incompatible model binding"))?;
        let path = entry
            .installed_path(directory, Some(record))?
            .with_context(|| format!("{key}: model file missing"))?;
        Ok((path, record))
    }

    /// Pinned identity of the graph and all declared sibling artifacts, without file I/O.
    pub fn binding_digest(&self, key: &str) -> Option<[u8; 32]> {
        let (_, record) = self.runtime_entry(key)?;
        Some(record_artifact_digest(record))
    }

    pub(crate) fn analysis_binding_digest(&self, kind: AnalysisModelKind) -> Option<[u8; 32]> {
        self.analysis_record(kind).map(record_artifact_digest)
    }

    /// Probe an installed binding without hashing every weight on photo open.
    pub fn runtime_path(&self, directory: &Path, key: &str) -> Result<PathBuf> {
        Ok(self.installed_model(directory, key)?.0)
    }

    /// Verify regular non-empty file containment and return its path + `FileStamp` binding digest.
    pub fn verified_runtime_binding(
        &self,
        directory: &Path,
        key: &str,
    ) -> Result<VerifiedRuntimeBinding> {
        let (path, record) = self.installed_model(directory, key)?;
        model_manifest::verify_file(record, &path)?;
        let artifact_digest = runtime_file_stamp_digest(&path, record)?;
        Ok(VerifiedRuntimeBinding {
            path,
            manifest_id: record.id.clone(),
            revision: record.source.revision.clone(),
            artifact_digest,
        })
    }

    /// Local paired retouch weights are independent of distributable analysis adapters.
    pub fn hair_smooth_paths(&self, directory: &Path) -> Result<[PathBuf; 2]> {
        let resolve = |id: &str| -> Result<PathBuf> {
            let entry = self.config().custom.get(id).with_context(|| format!("missing {id}"))?;
            let expected = cached_default()?.custom.get(id).context("missing Hair Smooth adapter")?;
            ensure!(
                entry.enabled
                    && entry.filename == expected.filename
                    && entry.category == expected.category
                    && entry.version == expected.version
                    && entry.manifest_id == expected.manifest_id
                    && entry.development_only == expected.development_only
                    && entry.data_path.is_none(),
                "invalid {id} binding"
            );
            validate_path(id, entry)?;
            entry.installed_path(directory, None)?.with_context(|| format!("missing {id} weight"))
        };
        Ok([resolve("hair_smooth_coarse")?, resolve("hair_smooth_detail")?])
    }

    pub fn verify_hair_smooth_head(&self, directory: &Path, key: &str) -> Result<()> {
        let index = match key {
            "hair_smooth_coarse" => 0,
            "hair_smooth_detail" => 1,
            _ => anyhow::bail!("invalid Hair Smooth head {key}"),
        };
        let record = model_manifest::find_by_filename(&format!("{key}.onnx"))?;
        model_manifest::verify_file_integrity(&record, &self.hair_smooth_paths(directory)?[index])
    }

    /// Native Jawline roles ordered front, side, side_hd.
    pub fn jawline_paths(&self, directory: &Path) -> Result<[PathBuf; 3]> {
        let resolve = |id: &str| -> Result<PathBuf> {
            let entry = self.config().custom.get(id).with_context(|| format!("missing {id}"))?;
            let expected = cached_default()?.custom.get(id).context("missing Jawline adapter")?;
            ensure!(
                entry.enabled
                    && entry.filename == expected.filename
                    && entry.category == expected.category
                    && entry.required == expected.required
                    && entry.version == expected.version
                    && entry.manifest_id == expected.manifest_id
                    && entry.development_only == expected.development_only
                    && entry.data_path.is_none(),
                "invalid {id} binding"
            );
            validate_path(id, entry)?;
            #[cfg(feature = "local-retouch")]
            if id == "jawline_side" {
                if let Some((path, _)) = crate::jawline::SIDE_OVERRIDE.get() {
                    return Ok(path.clone());
                }
            }
            entry.installed_path(directory, None)?.with_context(|| format!("missing {id} weight"))
        };
        Ok([
            resolve("jawline_front")?,
            resolve("jawline_side")?,
            resolve("jawline_side_hd")?,
        ])
    }

    pub fn verify_jawline_head(&self, directory: &Path, key: &str) -> Result<()> {
        let index = match key {
            "jawline_front" => 0,
            "jawline_side" => 1,
            "jawline_side_hd" => 2,
            _ => anyhow::bail!("invalid Jawline head {key}"),
        };
        let record = model_manifest::find_by_filename(&format!("{key}.onnx"))?;
        model_manifest::verify_file_integrity(&record, &self.jawline_paths(directory)?[index])
    }

    pub fn clothes_pair_paths(&self, dir: &Path) -> Result<[PathBuf; 2]> {
        let path = |key| -> Result<PathBuf> {
            let binding = self.verified_retouch_binding(dir, key).map_err(anyhow::Error::msg)?;
            ensure!(binding.path == std::fs::canonicalize(dir.join(format!("retouch/{key}.onnx")))?,
                "{key} must use its canonical model path");
            Ok(binding.path)
        };
        Ok([path("clothes_wrinkle_guide")?, path("clothes_wrinkle_repair")?])
    }

    /// Eye bag main, aegyosal mask and alignment data form one local inference contract.
    pub fn verify_qyd_pair(&self, directory: &Path) -> Result<()> {
        let root = std::fs::canonicalize(directory)?;
        for key in ["eye_bag", "eye_aegyosal_seg"] {
            let binding = self.verified_retouch_binding(directory, key).map_err(anyhow::Error::msg)?;
            let record = model_manifest::find_by_filename(&format!("{key}.onnx"))?;
            model_manifest::verify_file_integrity(&record, &binding.path)?;
        }
        let template = std::fs::canonicalize(root.join("retouch/eye_bag.template.bin"))?;
        ensure!(template.starts_with(&root), "EyeBag template escapes model root");
        super::load_pinned_lm194(&template, super::EYE_BAG_TEMPLATE_SHA256)
            .context("EyeBag alignment template mismatch")?;
        Ok(())
    }

    /// Routing uses the compiled inventory (manifest release or `local-retouch` pin).
    pub fn has_retouch_release(&self, preset: &str) -> bool {
        #[cfg(feature = "local-retouch")]
        if self.0.local.contains_key(preset) {
            return true;
        }
        self.0.retouch.contains_key(preset)
    }

    /// Verify canonical containment and non-empty regular `.onnx` file under `directory`,
    /// returning a `FileStamp`-based binding identity without SHA-256 or `.export.json` gates.
    pub fn verified_retouch_binding(
        &self,
        directory: &Path,
        preset: &str,
    ) -> Result<VerifiedRuntimeBinding, String> {
        self.retouch_binding(directory, preset)
            .map_err(|e| format!("精修模型 {preset}: {e:#}"))
    }

    fn retouch_relative_path(&self, preset: &str) -> Result<String> {
        if let Some(entry) = self.config().retouch_models.get(preset) {
            validate_retouch_relative_path(preset, &entry.model)?;
            Ok(entry.model.clone())
        } else {
            ensure!(
                !preset.is_empty()
                    && preset
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-'),
                "非法精修预设名: {preset}"
            );
            Ok(format!("retouch/{preset}.onnx"))
        }
    }

    /// A missing optional graph can allow GPU fallback. An invalid binding,
    /// broken link or unreadable file must reach the regular verification path.
    pub fn retouch_graph_missing(&self, directory: &Path, preset: &str) -> bool {
        let Ok(rel) = self.retouch_relative_path(preset) else { return false };
        directory.join(rel).symlink_metadata()
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    }

    fn retouch_binding(&self, directory: &Path, preset: &str) -> Result<VerifiedRuntimeBinding> {
        let rel_model = self.retouch_relative_path(preset)?;
        let root = std::fs::canonicalize(directory)
            .with_context(|| format!("模型目录不可用 {}", directory.display()))?;
        let file = root.join(&rel_model);
        let actual = std::fs::canonicalize(&file)
            .with_context(|| format!("文件缺失或不可访问 {}", file.display()))?;
        let meta = std::fs::metadata(&actual)
            .with_context(|| format!("读取精修模型元数据失败 {}", actual.display()))?;
        ensure!(
            actual.starts_with(&root) && meta.is_file() && meta.len() > 0,
            "非法或空的精修文件或链接: {rel_model}"
        );
        let stamp = pm_cache::FileStamp::from_metadata(actual.clone(), &meta)
            .with_context(|| format!("读取精修模型标识失败 {}", actual.display()))?;
        let artifact_digest = stamp.digest();
        #[cfg(feature = "local-retouch")]
        if let Some(pin) = self.0.local.get(preset) {
            return Ok(VerifiedRuntimeBinding {
                path: actual,
                manifest_id: preset.into(),
                revision: format!("local-{}", &pin.model.sha256[..16]),
                artifact_digest,
            });
        }
        if let Some(release) = self.0.retouch.get(preset) {
            return Ok(VerifiedRuntimeBinding {
                path: actual,
                manifest_id: release.model.id.clone(),
                revision: release.model.source.revision.clone(),
                artifact_digest,
            });
        }
        Ok(VerifiedRuntimeBinding {
            path: actual,
            manifest_id: preset.into(),
            revision: "local".into(),
            artifact_digest,
        })
    }

    /// Recheck regular file presence and canonical containment under `directory`.
    pub fn verified_runtime_path(&self, directory: &Path, key: &str) -> Result<PathBuf> {
        Ok(self.verified_runtime_binding(directory, key)?.path)
    }

    pub(crate) fn bindings(&self, scope: AnalysisScope) -> impl Iterator<Item = &AnalysisBinding> {
        self.0
            .analysis
            .values()
            .filter(move |b| scope.satisfies(b.scope))
    }

    pub fn required_analysis_models(
        &self,
        scope: AnalysisScope,
    ) -> impl Iterator<Item = AnalysisModelKind> + '_ {
        self.bindings(scope)
            .filter(|binding| binding.entry.required)
            .map(|binding| binding.kind)
    }

    /// Fast stat-only preflight check; never reads or SHA-256 hashes weight contents.
    pub fn preflight_weight(
        &self,
        kind: AnalysisModelKind,
        directory: &Path,
        active: &dyn Fn() -> bool,
    ) -> Result<()> {
        ensure!(active(), "weight preflight interrupted");
        let binding = self.binding(kind).context("missing analysis binding")?;
        let record = binding.record.as_ref().context("missing model record")?;
        let path = binding
            .installed_path(directory)?
            .context("missing weight")?;
        model_manifest::verify_file_while(record, &path, active)
    }

    /// Probe only the requested scope. No ORT sessions or device allocations.
    pub fn available_analysis_models(
        &self,
        directory: &Path,
        scope: AnalysisScope,
    ) -> Result<Vec<AnalysisModelKind>> {
        self.validate_analysis(scope)?;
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

fn runtime_file_stamp_digest(path: &Path, record: &ModelRecord) -> Result<[u8; 32]> {
    let stamp = pm_cache::FileStamp::from_path(path)
        .with_context(|| format!("读取模型文件状态失败: {}", path.display()))?;
    let mut siblings = record.sibling_artifacts().peekable();
    if siblings.peek().is_none() {
        return Ok(stamp.digest());
    }
    let mut hash = Sha256::new();
    hash.update(b"pm-model-stamp-binding-v1\0");
    hash.update(stamp.digest());
    for (name, _) in siblings {
        let sibling = path.with_file_name(name);
        let sibling_stamp = pm_cache::FileStamp::from_path(&sibling)
            .with_context(|| format!("读取模型配套文件状态失败: {}", sibling.display()))?;
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update(sibling_stamp.digest());
    }
    Ok(hash.finalize().into())
}

fn validate_retouch_relative_path(preset: &str, rel: &str) -> Result<()> {
    let path = Path::new(rel);
    ensure!(
        !rel.is_empty()
            && !rel.contains(['\\', ':', '\0'])
            && rel.ends_with(".onnx")
            && path.components().all(|c| matches!(c, Component::Normal(_))),
        "{preset}: invalid retouch model path {rel}"
    );
    Ok(())
}

fn validate_path(id: &str, entry: &RuntimeModelEntry) -> Result<()> {
    let path = Path::new(&entry.path);
    let condition = id == AnalysisModelKind::BodyCondition.id()
        && path.parent() == Some(Path::new("../ml/exports/body_condition"));
    ensure!(
        (condition || path.components().all(|c| matches!(c, Component::Normal(_))))
            && !entry.path.contains(['\\', ':', '\0'])
            && path.file_name().and_then(|s| s.to_str()) == Some(entry.filename.as_str()),
        "{}: invalid model path {}",
        id,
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
