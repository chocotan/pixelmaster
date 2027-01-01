//! Reuse the decoded table, never just a path supplied by an editor.
use super::{CubeLut3D, FilmLutCatalog, CUSTOM_GLOBAL_LUT_ID};
use crate::local_pro_grading::LocalProGradingBank;
use anyhow::{ensure, Context, Result};
use pm_cache::{FileStamp, SmallLru};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

type Digest32 = [u8; 32];

#[derive(Clone)]
pub(super) struct LoadedLut {
    pub(super) table: Arc<CubeLut3D>,
    digest: Digest32,
}

impl LoadedLut {
    // A film catalog update can affect a different entry. Identify only the
    // selected table, including the input range used by the shader.
    pub(super) fn new(table: CubeLut3D) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"cube-lut/rgba32f/v1");
        hash.update(table.size.to_le_bytes());
        for v in table.domain_min.into_iter().chain(table.domain_max) {
            hash.update(v.to_le_bytes());
        }
        for pixel in &table.data {
            hash.update(pixel.map(f32::to_le_bytes).as_flattened());
        }
        Self {
            table: Arc::new(table),
            digest: hash.finalize().into(),
        }
    }
}

fn file_version(path: &Path) -> Result<Digest32> {
    let stamp = FileStamp::from_path(path)
        .with_context(|| format!("stat LUT resource {}", path.display()))?;
    if stamp.is_strong() {
        return Ok(stamp.digest());
    }
    // A path, length and mtime cannot distinguish same-size replacements.
    pm_cache::stream_file_sha256(path)
}

pub(super) fn custom_lut(path: &Path) -> Result<LoadedLut> {
    type EntryCache = Mutex<SmallLru<(PathBuf, Digest32), LoadedLut>>;
    static CACHE: OnceLock<EntryCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(16)));
    let version = file_version(path)?;
    let key = (path.to_owned(), version);
    SmallLru::try_get_or_insert_with(cache, key, || {
        let lut = LoadedLut::new(CubeLut3D::from_file(path)?);
        ensure!(
            file_version(path)? == version,
            "LUT changed while loading {}",
            path.display()
        );
        Ok(lut)
    })
}

struct FilmCatalogVersion {
    manifest: Digest32,
    bundle: Digest32,
    catalog: Arc<FilmLutCatalog>,
}

pub(super) fn film_catalog() -> Result<Arc<FilmLutCatalog>> {
    static CACHE: Mutex<Option<Arc<FilmCatalogVersion>>> = Mutex::new(None);
    let dir = FilmLutCatalog::discover_dir().context("assets/luts/film_luts_v1.pmlut not found")?;
    let path = dir.join("manifest.json");
    let manifest = file_version(&path)?;
    let last = CACHE.lock().unwrap_or_else(|p| p.into_inner()).clone();
    if let Some(hit) = last {
        if hit.catalog.dir == dir
            && hit.manifest == manifest
            && file_version(&hit.catalog.bundle_path)? == hit.bundle
        {
            return Ok(Arc::clone(&hit.catalog));
        }
    }
    let catalog = Arc::new(FilmLutCatalog::load_from_dir(&dir)?);
    let bundle = file_version(&catalog.bundle_path)?;
    ensure!(
        file_version(&path)? == manifest,
        "film LUT catalog changed while loading"
    );
    let entry = FilmCatalogVersion {
        manifest,
        bundle,
        catalog: Arc::clone(&catalog),
    };
    let old = CACHE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .replace(Arc::new(entry));
    drop(old);
    Ok(catalog)
}

pub(super) fn global_lut(id: u32, path: Option<&Path>) -> Result<Option<LoadedLut>> {
    match id {
        0 => Ok(None),
        CUSTOM_GLOBAL_LUT_ID => path.map(custom_lut).transpose(),
        _ => film_catalog()?.loaded(id).map(Some),
    }
}

#[cfg(feature = "wgpu-backend")]
pub(crate) fn resolve_local_lut(spec: &str) -> Result<Arc<CubeLut3D>> {
    let spec = spec.trim();
    if spec.starts_with("builtin:") {
        // Procedural local presets are immutable for a given build.
        static BUILTINS: OnceLock<Mutex<SmallLru<String, Arc<CubeLut3D>>>> = OnceLock::new();
        let cache = BUILTINS.get_or_init(|| Mutex::new(SmallLru::new(32)));
        return SmallLru::try_get_or_insert_with(cache, spec.to_owned(), || {
            CubeLut3D::resolve_ref(spec).map(Arc::new)
        });
    }
    Ok(custom_lut(Path::new(spec))?.table)
}

/// The renderer and its caches must agree when a retained path is inactive.
pub fn active_global_lut_id(params: &crate::AdjustParams) -> Option<u32> {
    let id = params.global_lut_id.round().max(0.0) as u32;
    (id > 0 && params.global_lut_strength > 1e-4).then_some(id)
}

/// Identity of the effective film or user table.
pub fn global_lut_digest(
    params: &crate::AdjustParams,
    path: Option<&Path>,
) -> Result<Option<Digest32>> {
    let Some(id) = active_global_lut_id(params) else {
        return Ok(None);
    };
    Ok(Some(
        global_lut(id, path)?
            .context("active custom LUT has no file path")?
            .digest,
    ))
}

/// Runtime identity of active local tables, in deterministic record order.
/// Built-ins are already identified by the recipe and compiled producer.
pub fn local_lut_digest(bank: &LocalProGradingBank) -> Result<Option<Digest32>> {
    let mut inputs = None;
    for (&record, entry) in bank {
        if !entry.has_lut() {
            continue;
        }
        let spec = entry
            .lut_3d
            .path
            .as_deref()
            .context("missing local LUT path")?
            .trim();
        if !spec.starts_with("builtin:") {
            let hash = inputs.get_or_insert_with(Sha256::new);
            hash.update([record]);
            hash.update(custom_lut(Path::new(spec))?.digest);
        }
    }
    Ok(inputs.map(|hash| hash.finalize().into()))
}
