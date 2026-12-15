//! Local masks share one model set and analysis cache between display and export.
use anyhow::{ensure, Context, Result};
use pm_engine::{project::PhotoEntry, PM_LOCAL_ADJUSTMENT_HSL_VALUES as HSL};
use pm_render_contract::{
    CustomMaskDocument, LOCAL_ADJUSTMENT_AI_RECORDS as RECORDS,
    LOCAL_ADJUSTMENT_VALUE_COUNT as CONTROLS,
};
use pm_sdk::{AnalysisSummary, Backend, PipelineCacheSlotKind, SdkConfig, Session};
use std::{
    env,
    path::{Path, PathBuf},
};

fn path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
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
        cache_dir: cache,
        ort_library: ort,
        backend: Backend::Auto,
        pipeline_cache_slot: Some(slot),
        ..Default::default()
    }
}

// The last custom records can have curves and HSL without needing portrait inference.
pub fn required(photo: &PhotoEntry, doc: &CustomMaskDocument) -> bool {
    let p = &photo.params;
    doc.requires_semantics()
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
    let outcome = Session::run_prepared_analysis(job).context("恢复局部识别失败")?;
    let summary = session.commit_prepared_analysis(outcome.clone())?;
    ensure!(summary.has_masks, "无法恢复此照片的语义蒙版");
    outcome.persist();
    Ok(Some(summary))
}
