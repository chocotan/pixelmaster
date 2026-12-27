//! Offline AI Smart Culling verification & benchmark runner.
//!
//! Runs `pm_sdk::culling::analyze_culling_batch` cold + warm (cache hit check) over a folder
//! of RAW/JPEG/PNG photos and writes structured metrics JSON for quantitative assertions
//! and contact-sheet generation.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result};
use pm_sdk::{
    culling::{analyze_culling_batch, CullingBatchRequest, CullingConfig},
    CancellationToken,
};

fn is_supported(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "jpg" | "jpeg" | "png" | "tif" | "tiff" | "webp" | "arw" | "cr3" | "cr2" | "nef" | "dng"
    )
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = PathBuf::from("ml/qa/ai_culling_verify/dataset");
    let mut models_dir = PathBuf::from("models");
    let mut cache_dir = PathBuf::from("ml/qa/ai_culling_verify/cache");
    let mut out_json = PathBuf::from("ml/qa/ai_culling_verify/results.json");
    let mut ort_lib: Option<PathBuf> = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => {
                i += 1;
                dir = PathBuf::from(args.get(i).context("--dir value")?);
            }
            "--models" => {
                i += 1;
                models_dir = PathBuf::from(args.get(i).context("--models value")?);
            }
            "--cache" => {
                i += 1;
                cache_dir = PathBuf::from(args.get(i).context("--cache value")?);
            }
            "--out-json" => {
                i += 1;
                out_json = PathBuf::from(args.get(i).context("--out-json value")?);
            }
            "--ort" => {
                i += 1;
                ort_lib = Some(PathBuf::from(args.get(i).context("--ort value")?));
            }
            other => anyhow::bail!("unknown arg: {other}"),
        }
        i += 1;
    }

    if ort_lib.is_none() {
        let bundled = models_dir.join("onnxruntime-gpu/lib/libonnxruntime.so");
        if bundled.is_file() {
            ort_lib = Some(bundled);
        }
    }

    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .with_context(|| format!("read {}", dir.display()))?
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| is_supported(p))
        .collect();
    paths.sort();
    anyhow::ensure!(!paths.is_empty(), "no photos found in {}", dir.display());

    // Clear cache so Pass 1 measures true cold analysis.
    let _ = fs::remove_dir_all(&cache_dir);
    fs::create_dir_all(&cache_dir)?;

    let cancel = CancellationToken::default();
    let req1 = CullingBatchRequest::new(paths.clone(), models_dir.clone())
        .with_cache_dir(Some(cache_dir.clone()))
        .with_ort_library(ort_lib.clone())
        .with_config(CullingConfig::default());

    let progress_cb = Arc::new(|p: pm_sdk::culling::CullingProgress| {
        eprintln!(
            "[culling-verify] {}/{} (cache={}, fail={}) {}",
            p.completed,
            p.total,
            p.cached_hits,
            p.failed,
            p.current_file.as_deref().unwrap_or("")
        );
    });

    let cold = analyze_culling_batch(req1, &cancel, Some(progress_cb))?;

    println!(
        "\n=== COLD RUN: {} photos in {} ms (fresh={}, cache={}, fail={}, groups={}, picks={}, closed={}, blurry={}) ===",
        cold.items.len(),
        cold.elapsed_ms,
        cold.analyzed_fresh,
        cold.cached_hits,
        cold.failed,
        cold.group_count,
        cold.pick_count,
        cold.closed_eye_count,
        cold.blurry_count,
    );
    println!(
        "{:<30} {:>6} {:>6} {:>6} {:>6} {:>6} {:>8} {:>9} {:<10}",
        "File", "Score", "Focus", "EAR", "Closed", "Blurry", "Group", "Best", "Status"
    );
    for entry in &cold.items {
        let name = entry
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy();
        match &entry.result {
            Ok(r) => {
                let grp = match (r.group_id, r.group_rank, r.group_size) {
                    (Some(g), Some(rk), Some(sz)) => format!("G{g} {rk}/{sz}"),
                    _ => "-".into(),
                };
                println!(
                    "{:<30} {:>6.1} {:>6.1} {:>6.3} {:>6} {:>6} {:>8} {:>9} {:?}",
                    name,
                    r.overall_score,
                    r.focus_score,
                    r.min_ear,
                    r.eyes_closed,
                    r.is_blurry,
                    grp,
                    r.is_group_best,
                    r.status,
                );
            }
            Err(err) => println!("{:<30} ERROR: {err}", name),
        }
    }

    // Pass 2: Warm cache hit verification.
    let req2 = CullingBatchRequest::new(paths, models_dir)
        .with_cache_dir(Some(cache_dir))
        .with_ort_library(ort_lib)
        .with_config(CullingConfig::default());
    let warm = analyze_culling_batch(req2, &cancel, None)?;
    println!(
        "\n=== WARM CACHE RUN: {} photos in {} ms (fresh={}, cache={}, fail={}) ===",
        warm.items.len(),
        warm.elapsed_ms,
        warm.analyzed_fresh,
        warm.cached_hits,
        warm.failed,
    );
    anyhow::ensure!(
        warm.cached_hits == warm.items.len() && warm.analyzed_fresh == 0,
        "expected 100% cache hit on warm run, got cache={} fresh={}",
        warm.cached_hits,
        warm.analyzed_fresh
    );

    if let Some(parent) = out_json.parent() {
        fs::create_dir_all(parent)?;
    }
    let payload = serde_json::json!({
        "coldElapsedMs": cold.elapsed_ms,
        "warmElapsedMs": warm.elapsed_ms,
        "warmCachedHits": warm.cached_hits,
        "report": cold,
    });
    fs::write(&out_json, serde_json::to_vec_pretty(&payload)?)?;
    println!("Wrote {}", out_json.display());
    Ok(())
}
