//! Preview, project preparation and export share the same SDK model roots and cache.
use crate::beauty;
use anyhow::{ensure, Context, Result};
use pm_engine::{project::PhotoEntry, PM_LOCAL_ADJUSTMENT_HSL_VALUES as HSL};
use pm_render_contract::{
    CustomMaskDocument, LOCAL_ADJUSTMENT_AI_RECORDS as RECORDS,
    LOCAL_ADJUSTMENT_VALUE_COUNT as CONTROLS,
};
use pm_sdk::{
    AnalysisSummary, Backend, ModelCatalogSnapshot, PipelineCacheSlotKind, SdkConfig, Session,
};
use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
};

fn path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
}

fn retouch_dir(bundled: &Path) -> Option<PathBuf> {
    // PM_RETOUCH_MODELS points at the parent of retouch/. Never fall through a bad override.
    let dir = path("PM_RETOUCH_MODELS").unwrap_or_else(|| {
        if cfg!(feature = "local-retouch") {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/exports")
        } else {
            bundled.to_owned()
        }
    });
    dir.join("retouch").is_dir().then_some(dir)
}

pub fn config(slot: PipelineCacheSlotKind) -> SdkConfig {
    let bundled = env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.join("models")))
        .filter(|p| p.is_dir())
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let models = path("PM_MODELS").unwrap_or_else(|| bundled.clone());
    let cache = path("PM_AI_CACHE_DIR").or_else(|| {
        path("XDG_CACHE_HOME")
            .or_else(|| path("HOME").map(|p| p.join(".cache")))
            .map(|p| p.join("pixelmaster-native/ai"))
    });
    let ort = path("ORT_DYLIB_PATH").or_else(|| {
        let lib = bundled.join("onnxruntime-gpu/lib").join(format!(
            "{}onnxruntime{}",
            env::consts::DLL_PREFIX,
            env::consts::DLL_SUFFIX
        ));
        lib.is_file().then_some(lib)
    });
    SdkConfig {
        models_dir: Some(models),
        retouch_models_dir: retouch_dir(&bundled),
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

fn verify(snapshot: &ModelCatalogSnapshot, dir: &Path, key: &str) -> Result<()> {
    snapshot
        .verified_retouch_binding(dir, key)
        .map_err(anyhow::Error::msg)?;
    Ok(())
}

/// Hashing the initial release set belongs on a worker, never in the egui paint loop.
pub fn beauty_availability(dir: Option<&Path>) -> BeautyAvailability {
    let catalog = ModelCatalogSnapshot::capture_runtime();
    let mut seen = std::collections::BTreeSet::new();
    beauty::effects()
        .filter(|effect| seen.insert(effect.key))
        .map(|effect| {
            let key = effect.key;
            let state = match (&catalog, dir) {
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

/// Validate the requested fields before SDK parameter routing, including warm cache hits.
pub fn verify_beauty(
    catalog: &ModelCatalogSnapshot,
    dir: Option<&Path>,
    effects: impl IntoIterator<Item = beauty::Effect>,
) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    for effect in effects {
        if !seen.insert(effect.key) {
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
