//! Preview, project preparation and export share the same SDK model roots and cache.
use crate::beauty;
use anyhow::{ensure, Context, Result};
use pm_engine::{project::PhotoEntry, PM_LOCAL_ADJUSTMENT_HSL_VALUES as HSL};
use pm_render_contract::{
    CustomMaskDocument, LOCAL_ADJUSTMENT_AI_RECORDS as RECORDS,
    LOCAL_ADJUSTMENT_VALUE_COUNT as CONTROLS,
};
use pm_sdk::{
    all_stage_capabilities, AnalysisSummary, Backend, ModelCatalogSnapshot, PipelineCacheSlotKind,
    RetouchStageCapability, SdkConfig, Session,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

fn path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

fn exe_dir() -> Option<PathBuf> {
    env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

fn count_retouch_onnx(dir: &Path) -> Option<usize> {
    let retouch = dir.join("retouch");
    if !retouch.is_dir() {
        return None;
    }
    let count = fs::read_dir(&retouch)
        .ok()?
        .flatten()
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
                && entry.metadata().is_ok_and(|meta| meta.is_file() && meta.len() > 0)
        })
        .count();
    Some(count)
}

fn retouch_dir(exe: Option<&Path>, bundled: &Path) -> Option<PathBuf> {
    // PM_RETOUCH_MODELS points at the parent of retouch/. Never fall through a bad override.
    if let Some(dir) = path("PM_RETOUCH_MODELS") {
        return dir.join("retouch").is_dir().then_some(dir);
    }
    let repo_exports = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/exports");
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(4);
    if let Some(exe) = exe {
        candidates.push(exe.join("models"));
        candidates.push(exe.join("ml/exports"));
    }
    candidates.push(bundled.to_owned());
    candidates.push(repo_exports);
    // Prefer the most complete retouch model directory, keeping candidate precedence on ties so
    // packaged bundles win immediately while dev checkouts do not get trapped by partial models/retouch/.
    let mut best: Option<(usize, PathBuf)> = None;
    for dir in candidates {
        let Some(count) = count_retouch_onnx(&dir) else {
            continue;
        };
        if best.as_ref().is_none_or(|(best_count, _)| count > *best_count) {
            best = Some((count, dir));
        }
    }
    best.map(|(_, dir)| dir)
}

fn bundled_ort_library(exe: Option<&Path>, bundled: &Path) -> Option<PathBuf> {
    let lib_name = format!("{}onnxruntime{}", env::consts::DLL_PREFIX, env::consts::DLL_SUFFIX);
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(4);
    if let Some(exe) = exe {
        candidates.push(exe.join("models/onnxruntime-gpu/lib").join(&lib_name));
        candidates.push(exe.join("onnxruntime-gpu/lib").join(&lib_name));
        candidates.push(exe.join(&lib_name));
    }
    candidates.push(bundled.join("onnxruntime-gpu/lib").join(&lib_name));
    candidates.into_iter().find(|p| p.is_file())
}

pub fn config(slot: PipelineCacheSlotKind) -> SdkConfig {
    let exe = exe_dir();
    let bundled = exe
        .as_ref()
        .map(|dir| dir.join("models"))
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let models = path("PM_MODELS").unwrap_or_else(|| bundled.clone());
    let cache = path("PM_AI_CACHE_DIR").or_else(|| {
        path("XDG_CACHE_HOME")
            .or_else(|| path("HOME").map(|p| p.join(".cache")))
            .map(|p| p.join("pixelmaster-native/ai"))
    });
    let ort = path("ORT_DYLIB_PATH").or_else(|| bundled_ort_library(exe.as_deref(), &bundled));
    SdkConfig {
        models_dir: Some(models),
        retouch_models_dir: retouch_dir(exe.as_deref(), &bundled),
        cache_dir: cache,
        ort_library: ort,
        backend: Backend::Auto,
        pipeline_cache_slot: Some(slot),
        ..Default::default()
    }
}

pub enum Availability {
    Available,
    Missing,
    Unreviewed(String),
}

pub type BeautyAvailability = BTreeMap<&'static str, Availability>;

fn stage_capabilities() -> &'static BTreeMap<&'static str, RetouchStageCapability> {
    static CAPABILITIES: OnceLock<BTreeMap<&'static str, RetouchStageCapability>> = OnceLock::new();
    CAPABILITIES.get_or_init(|| {
        let mut map = BTreeMap::new();
        for cap in all_stage_capabilities() {
            map.entry(cap.preset_key)
                .and_modify(|existing: &mut RetouchStageCapability| {
                    existing.allow_gpu_fallback |= cap.allow_gpu_fallback;
                    existing.requires_face |= cap.requires_face;
                })
                .or_insert(cap);
        }
        map
    })
}

fn allows_gpu_fallback(effect: beauty::Effect) -> bool {
    stage_capabilities()
        .get(effect.key)
        .map_or(effect.fallback_gpu, |cap| cap.allow_gpu_fallback)
}

fn uses_gpu_fallback(
    snapshot: &ModelCatalogSnapshot,
    dir: Option<&Path>,
    effect: beauty::Effect,
) -> bool {
    if !allows_gpu_fallback(effect) || snapshot.has_retouch_release(effect.key) {
        return false;
    }
    !dir.is_some_and(|d| {
        d.join("retouch")
            .join(format!("{}.onnx", effect.key))
            .is_file()
    })
}

fn check_non_empty_file(path: &Path, rel: &str) -> Result<()> {
    let meta = fs::metadata(path).with_context(|| format!("无法读取模型 {rel}"))?;
    ensure!(
        meta.is_file() && meta.len() > 0,
        "模型文件为空或不是普通文件：{rel}"
    );
    Ok(())
}

fn verify_contained_retouch_file(dir: &Path, key: &str) -> Result<()> {
    let rel = format!("retouch/{key}.onnx");
    let root = dir
        .canonicalize()
        .with_context(|| format!("模型目录不可用 {}", dir.display()))?;
    let candidate = root.join(&rel);
    let actual = candidate
        .canonicalize()
        .with_context(|| format!("缺少模型 {rel}"))?;
    ensure!(actual.starts_with(&root), "非法精修模型路径：{rel}");
    check_non_empty_file(&actual, &rel)
}

fn verify(snapshot: &ModelCatalogSnapshot, dir: &Path, key: &str) -> Result<()> {
    let rel = format!("retouch/{key}.onnx");
    if let Ok(binding) = snapshot.verified_retouch_binding(dir, key) {
        return check_non_empty_file(&binding.path, &rel);
    }
    verify_contained_retouch_file(dir, key)
}

/// Probing retouch model files belongs on a worker, never in the egui paint loop.
pub fn beauty_availability(dir: Option<&Path>) -> BeautyAvailability {
    let catalog = ModelCatalogSnapshot::capture_runtime();
    let mut seen = BTreeSet::new();
    beauty::effects()
        .filter(|effect| seen.insert(effect.key))
        .map(|effect| {
            let key = effect.key;
            let state = match (&catalog, dir) {
                (Ok(snapshot), _) if uses_gpu_fallback(snapshot, dir, effect) => {
                    Availability::Available
                }
                (_, None) => Availability::Missing,
                (Err(error), _) => Availability::Unreviewed(format!("{error:#}")),
                (Ok(snapshot), Some(dir)) => match verify(snapshot, dir, key) {
                    Ok(()) => Availability::Available,
                    Err(_)
                        if dir
                            .join("retouch")
                            .join(format!("{key}.onnx"))
                            .try_exists()
                            .is_ok_and(|exists| !exists) =>
                    {
                        Availability::Missing
                    }
                    Err(error) => Availability::Unreviewed(format!("{error:#}")),
                },
            };
            (key, state)
        })
        .collect()
}

/// Validate active retouch models with fast file-presence checks before SDK parameter routing.
pub fn verify_beauty(
    catalog: &ModelCatalogSnapshot,
    dir: Option<&Path>,
    effects: impl IntoIterator<Item = beauty::Effect>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for effect in effects {
        if !seen.insert(effect.key) || uses_gpu_fallback(catalog, dir, effect) {
            continue;
        }
        let dir = dir.with_context(|| {
            format!(
                "{}缺少模型 retouch/{}.onnx，请检查 PM_RETOUCH_MODELS",
                effect.label, effect.key
            )
        })?;
        verify(catalog, dir, effect.key)
            .with_context(|| format!("{}模型不可用（{}）", effect.label, effect.key))?;
    }
    Ok(())
}

// The last custom records can have curves and HSL without needing portrait inference.
pub fn required(photo: &PhotoEntry, doc: &CustomMaskDocument) -> bool {
    let p = &photo.params;
    beauty::is_active(p)
        || doc.requires_semantics()
        || p.lt_adjustment_bank[..RECORDS * CONTROLS]
            .iter()
            .any(|v| *v != 0.)
        || p.lt_hsl_bank[..RECORDS * HSL].iter().any(|v| *v != 0.)
        || p.lt_curve_active[..RECORDS].iter().any(|v| *v != 0)
        || photo.local_curves.keys().any(|&i| (i as usize) < RECORDS)
}

/// Reopened documents and exports can render without the user visiting the local panel.
pub fn restore(
    session: &mut Session,
    photo: &PhotoEntry,
    doc: &CustomMaskDocument,
    interest: Option<pm_sdk::CancellationToken>,
) -> Result<Option<AnalysisSummary>> {
    if session.analysis_snapshot().is_some() || !required(photo, doc) {
        return Ok(None);
    }
    if interest.is_some() && env::var_os("PM_DESKTOP_TRACE").is_some() {
        eprintln!(
            "[local-masks] request restore file={:?}",
            photo.path.file_name()
        );
    }
    let mut job = session.prepare_local_masks(false)?;
    if let Some(interest) = interest {
        job = job.with_interest(interest);
    }
    let outcome = Session::run_prepared_analysis(job).context("恢复人像识别失败")?;
    let summary = session.commit_prepared_analysis(outcome.clone())?;
    ensure!(summary.has_masks, "无法恢复此照片的语义蒙版");
    outcome.persist();
    Ok(Some(summary))
}
