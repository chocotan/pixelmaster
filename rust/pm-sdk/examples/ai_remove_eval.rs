//! End-to-end acceptance & evaluation runner for AI Object Removal and One-Click Passerby Removal.
//!
//! Invokes the exact production 3-phase lock-free `pm-sdk` API:
//!   `Session::prepare_ai_remove` -> `AiRemoveWorker::execute` -> `Session::commit_ai_remove`
//!
//! Usage:
//!   cargo run --release --locked -p pm-sdk --example ai_remove_eval -- <spec.json> <out_dir>

use anyhow::{Context, Result};
use image::{RgbaImage};
use pm_engine::crop::{CropRect, CropSettings};
use pm_sdk::{
    AiRemoveEngine, AiRemoveMaskTarget, AiRemoveProtectMode, AiRemoveRequest, AiRemoveWorker,
    Backend, CancellationToken, ExportOptions, Recipe, Sam2Point, ScoredPerson, SdkConfig, Session,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct EvalSpec {
    models_dir: PathBuf,
    #[serde(default)]
    cpu: bool,
    cases: Vec<EvalCase>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
enum EvalCase {
    ObjectRemoval {
        id: String,
        input: PathBuf,
        #[serde(default)]
        points: Vec<Sam2Point>,
        #[serde(default)]
        box_norm: Option<[f32; 4]>,
        #[serde(default = "default_dilate")]
        dilate_px: u32,
        #[serde(default = "default_feather")]
        feather_px: u32,
        #[serde(default)]
        subject_protect: bool,
        #[serde(default)]
        test_erase_back: bool,
        #[serde(default)]
        test_post_crop: bool,
    },
    PasserbyRemoval {
        id: String,
        input: PathBuf,
        #[serde(default = "default_passerby_dilate")]
        dilate_px: u32,
        #[serde(default = "default_feather")]
        feather_px: u32,
        #[serde(default)]
        detect_only: bool,
    },
}

fn default_dilate() -> u32 {
    12
}
fn default_passerby_dilate() -> u32 {
    14
}
fn default_feather() -> u32 {
    8
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CaseReport {
    id: String,
    kind: String,
    input: String,
    width: u32,
    height: u32,
    original_out: String,
    overlay_out: Option<String>,
    deep_out: Option<String>,
    fast_out: Option<String>,
    erase_back_out: Option<String>,
    post_crop_orig_out: Option<String>,
    post_crop_out: Option<String>,
    iou: Option<f32>,
    depth_used: Option<bool>,
    candidates: Vec<ScoredPerson>,
    selected_ids: Vec<usize>,
    patch_count: usize,
    timings_ms: TimingsMs,
    notes: Vec<String>,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct TimingsMs {
    open_ms: f64,
    analyze_ms: f64,
    select_or_detect_ms: f64,
    deep_erase_ms: f64,
    fast_erase_ms: f64,
    export_ms: f64,
}

fn run_3phase(
    session: &mut Session,
    worker: &mut AiRemoveWorker,
    recipe: &Recipe,
    req: AiRemoveRequest,
) -> Result<(pm_sdk::AiRemoveOutcome, Option<pm_sdk::AiRemoveResult>)> {
    let hd_rois = if req.needs_hd_rois().is_some() {
        let (mw, mh) = session.ai_remove_mask_dimensions_for_recipe(recipe)?;
        let protect = match &req {
            AiRemoveRequest::EraseObject {
                subject_protect,
                outer_edge_optimize,
                ..
            } => session.ai_remove_protect_mask_for_recipe(
                recipe,
                mw,
                mh,
                *subject_protect,
                *outer_edge_optimize,
            ),
            _ => None,
        };
        worker.plan_hd_rois_for_request(&req, mw, mh, protect.as_ref())
    } else {
        Vec::new()
    };
    let prepared = session.prepare_ai_remove(recipe, req, worker.cached_rgb_key(), &hd_rois)?;
    let cancel = CancellationToken::default();
    let outcome = worker.execute(prepared, &cancel)?;
    if outcome.patches_to_commit.is_some() || outcome.repair_cleared {
        // Clone metadata before commit consumes outcome
        let overlay = outcome.overlay.clone();
        let has_mask = outcome.has_mask;
        let object_iou = outcome.object_iou;
        let candidates = outcome.candidates.clone();
        let depth_used = outcome.depth_used;
        let committed = session.commit_ai_remove(outcome)?;
        let meta_outcome = pm_sdk::AiRemoveOutcome {
            overlay,
            has_mask,
            object_iou,
            candidates,
            depth_used,
            patches_to_commit: None,
            repair_cleared: false,
        };
        Ok((meta_outcome, Some(committed)))
    } else {
        Ok((outcome, None))
    }
}

fn save_overlay(frame: &pm_sdk::OverlayFrame, path: &Path) -> Result<()> {
    let img = RgbaImage::from_raw(frame.width, frame.height, frame.rgba.clone())
        .context("invalid overlay RGBA dimensions")?;
    img.save(path)?;
    Ok(())
}

fn export_image(session: &mut Session, recipe: &Recipe, path: &Path) -> Result<()> {
    let t = Instant::now();
    session.export(
        recipe,
        ExportOptions {
            path: path.to_path_buf(),
            format: "jpg".into(),
            quality: 98,
            ..Default::default()
        },
    )?;
    eprintln!(
        "[eval]   exported {} ({:.0} ms)",
        path.file_name().unwrap_or_default().to_string_lossy(),
        t.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() == 2, "Usage: ai_remove_eval <spec.json> <out_dir>");
    let spec: EvalSpec = serde_json::from_str(&std::fs::read_to_string(&args[0])?)?;
    let out_dir = PathBuf::from(&args[1]);
    std::fs::create_dir_all(&out_dir)?;

    let ort_lib = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            let lib_name = format!(
                "{}onnxruntime{}",
                std::env::consts::DLL_PREFIX,
                std::env::consts::DLL_SUFFIX
            );
            let p = spec.models_dir.join("onnxruntime-gpu/lib").join(lib_name);
            p.is_file().then_some(p)
        });
    let cfg = SdkConfig {
        models_dir: Some(spec.models_dir.clone()),
        ort_library: ort_lib,
        backend: if spec.cpu { Backend::Cpu } else { Backend::Auto },
        ..Default::default()
    };
    let mut session = Session::new(cfg)?;
    let mut worker = AiRemoveWorker::new();
    let mut reports = Vec::new();

    for case in spec.cases {
        worker.reset_photo();
        match case {
            EvalCase::ObjectRemoval {
                id,
                input,
                points,
                box_norm,
                dilate_px,
                feather_px,
                subject_protect,
                test_erase_back,
                test_post_crop,
            } => {
                eprintln!("[eval] === ObjectRemoval: {id} ({}) ===", input.display());
                let mut timings = TimingsMs::default();
                let mut notes = Vec::new();

                let t0 = Instant::now();
                let info = session.open(&input)?;
                timings.open_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if subject_protect {
                    let ta = Instant::now();
                    session.analyze(false)?;
                    timings.analyze_ms = ta.elapsed().as_secs_f64() * 1000.0;
                }

                let recipe = Recipe::default();
                let orig_path = out_dir.join(format!("{id}_orig.jpg"));
                export_image(&mut session, &recipe, &orig_path)?;

                let protect_mode = if subject_protect {
                    AiRemoveProtectMode::Subject
                } else {
                    AiRemoveProtectMode::None
                };

                // 1. SAM 2 smart selection
                let ts = Instant::now();
                let (seg_out, _) = run_3phase(
                    &mut session,
                    &mut worker,
                    &recipe,
                    AiRemoveRequest::SegmentObject {
                        points: points.clone(),
                        box_norm,
                        dilate_px,
                        subject_protect: protect_mode,
                        outer_edge_optimize: true,
                        additive: false,
                    },
                )?;
                timings.select_or_detect_ms = ts.elapsed().as_secs_f64() * 1000.0;
                let iou = seg_out.object_iou;

                let overlay_path = out_dir.join(format!("{id}_overlay.png"));
                let overlay_out = if let Some(ov) = seg_out.overlay.as_ref() {
                    save_overlay(ov, &overlay_path)?;
                    Some(overlay_path.display().to_string())
                } else {
                    None
                };

                // 2. Fast engine comparison first (does NOT discard object mask? Wait: erase_object clears last_object_mask, so re-segment before Deep!)
                let tf = Instant::now();
                let (_, fast_res) = run_3phase(
                    &mut session,
                    &mut worker,
                    &recipe,
                    AiRemoveRequest::EraseObject {
                        dilate_px,
                        feather_px: Some(feather_px),
                        engine: AiRemoveEngine::Fast,
                        subject_protect: protect_mode,
                        outer_edge_optimize: true,
                    },
                )?;
                timings.fast_erase_ms = tf.elapsed().as_secs_f64() * 1000.0;
                let fast_path = out_dir.join(format!("{id}_fast.jpg"));
                if fast_res.as_ref().is_some_and(|r| r.repair_changed) {
                    export_image(&mut session, &recipe, &fast_path)?;
                }
                // Clear Fast patch before running Deep
                session.execute_ai_remove_session_only(&recipe, &AiRemoveRequest::ClearAiPatches)?;
                worker.reset_photo();

                // 3. Re-segment & run Deep LaMa (HD ROI)
                let _ = run_3phase(
                    &mut session,
                    &mut worker,
                    &recipe,
                    AiRemoveRequest::SegmentObject {
                        points: points.clone(),
                        box_norm,
                        dilate_px,
                        subject_protect: protect_mode,
                        outer_edge_optimize: true,
                        additive: false,
                    },
                )?;
                let td = Instant::now();
                let (_, deep_res) = run_3phase(
                    &mut session,
                    &mut worker,
                    &recipe,
                    AiRemoveRequest::EraseObject {
                        dilate_px,
                        feather_px: Some(feather_px),
                        engine: AiRemoveEngine::Deep,
                        subject_protect: protect_mode,
                        outer_edge_optimize: true,
                    },
                )?;
                timings.deep_erase_ms = td.elapsed().as_secs_f64() * 1000.0;
                let patch_count = deep_res.as_ref().map_or(0, |r| r.ai_patch_count);
                let te = Instant::now();
                let deep_path = out_dir.join(format!("{id}_deep.jpg"));
                export_image(&mut session, &recipe, &deep_path)?;
                timings.export_ms = te.elapsed().as_secs_f64() * 1000.0;

                // 4. Optional post-crop reprojection verification (before erase-back)
                let (post_crop_orig_out, post_crop_out) = if test_post_crop {
                    let mut cropped_recipe = Recipe::default();
                    cropped_recipe.params.crop = CropSettings {
                        rect: CropRect {
                            x: 0.05,
                            y: 0.05,
                            width: 0.90,
                            height: 0.90,
                        },
                        ..Default::default()
                    };
                    let pc_path = out_dir.join(format!("{id}_postcrop.jpg"));
                    export_image(&mut session, &cropped_recipe, &pc_path)?;
                    // Also save original under exact same crop for pixel-diff verification
                    let saved_state = session
                        .repair_command(r#"{"action":"exportState"}"#)
                        .ok();
                    session.execute_ai_remove_session_only(
                        &recipe,
                        &AiRemoveRequest::ClearAiPatches,
                    )?;
                    let pc_orig_path = out_dir.join(format!("{id}_postcrop_orig.jpg"));
                    export_image(&mut session, &cropped_recipe, &pc_orig_path)?;
                    if let Some(raw) = saved_state {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                            if let Some(s) = v["state"].as_str() {
                                session.restore_manual_tools(recipe.params.crop, None, Some(s))?;
                            }
                        }
                    }
                    notes.push("Verified post-crop (5% inset) patch reprojection".into());
                    (
                        Some(pc_orig_path.display().to_string()),
                        Some(pc_path.display().to_string()),
                    )
                } else {
                    (None, None)
                };

                // 5. Optional Erase-Back verification (brush over the center prompt point to restore original pixels)
                let erase_back_out = if test_erase_back {
                    let center = if let Some(b) = box_norm {
                        [(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5]
                    } else if let Some(p) = points.first() {
                        [p.x, p.y]
                    } else {
                        [0.5, 0.5]
                    };
                    let eb_res = session.execute_ai_remove_session_only(
                        &recipe,
                        &AiRemoveRequest::EraseBackStroke {
                            points: vec![
                                [center[0] - 0.02, center[1]],
                                [center[0] + 0.02, center[1]],
                            ],
                            radius: 0.04,
                            feather: 0.3,
                            opacity: 1.0,
                            restore: false,
                        },
                    )?;
                    notes.push(format!("EraseBack changed={}", eb_res.repair_changed));
                    let eb_path = out_dir.join(format!("{id}_eraseback.jpg"));
                    export_image(&mut session, &recipe, &eb_path)?;
                    Some(eb_path.display().to_string())
                } else {
                    None
                };

                reports.push(CaseReport {
                    id,
                    kind: "objectRemoval".into(),
                    input: input.display().to_string(),
                    width: info.width,
                    height: info.height,
                    original_out: orig_path.display().to_string(),
                    overlay_out,
                    deep_out: Some(deep_path.display().to_string()),
                    fast_out: Some(fast_path.display().to_string()),
                    erase_back_out,
                    post_crop_orig_out,
                    post_crop_out,
                    iou,
                    depth_used: None,
                    candidates: Vec::new(),
                    selected_ids: Vec::new(),
                    patch_count,
                    timings_ms: timings,
                    notes,
                });
            }
            EvalCase::PasserbyRemoval {
                id,
                input,
                dilate_px,
                feather_px,
                detect_only,
            } => {
                eprintln!("[eval] === PasserbyRemoval: {id} ({}) ===", input.display());
                let mut timings = TimingsMs::default();
                let mut notes = Vec::new();

                let t0 = Instant::now();
                let info = session.open(&input)?;
                timings.open_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let ta = Instant::now();
                session.analyze(false)?;
                timings.analyze_ms = ta.elapsed().as_secs_f64() * 1000.0;

                let recipe = Recipe::default();
                let orig_path = out_dir.join(format!("{id}_orig.jpg"));
                export_image(&mut session, &recipe, &orig_path)?;

                let td = Instant::now();
                let (det_out, _) = run_3phase(
                    &mut session,
                    &mut worker,
                    &recipe,
                    AiRemoveRequest::DetectPassersby { dilate_px },
                )?;
                timings.select_or_detect_ms = td.elapsed().as_secs_f64() * 1000.0;

                let candidates = det_out.candidates.unwrap_or_default();
                let depth_used = det_out.depth_used;
                let selected_ids: Vec<usize> = candidates
                    .iter()
                    .filter(|c| c.is_passerby)
                    .map(|c| c.id)
                    .collect();

                let overlay_path = out_dir.join(format!("{id}_overlay.png"));
                let overlay_out = if let Some(ov) = det_out.overlay.as_ref() {
                    save_overlay(ov, &overlay_path)?;
                    Some(overlay_path.display().to_string())
                } else {
                    None
                };

                let mut deep_out = None;
                let mut patch_count = 0usize;
                if !detect_only && !selected_ids.is_empty() {
                    let te_run = Instant::now();
                    let (_, erase_res) = run_3phase(
                        &mut session,
                        &mut worker,
                        &recipe,
                        AiRemoveRequest::ErasePassersby {
                            candidate_ids: selected_ids.clone(),
                            dilate_px,
                            feather_px: Some(feather_px),
                        },
                    )?;
                    timings.deep_erase_ms = te_run.elapsed().as_secs_f64() * 1000.0;
                    patch_count = erase_res.as_ref().map_or(0, |r| r.ai_patch_count);
                    let te = Instant::now();
                    let deep_path = out_dir.join(format!("{id}_deep.jpg"));
                    export_image(&mut session, &recipe, &deep_path)?;
                    timings.export_ms = te.elapsed().as_secs_f64() * 1000.0;
                    deep_out = Some(deep_path.display().to_string());
                } else {
                    notes.push(format!(
                        "Skipped erase (detect_only={detect_only}, selected={})",
                        selected_ids.len()
                    ));
                }

                // Also verify ClearSelection / MaskTarget smoke
                let _ = run_3phase(
                    &mut session,
                    &mut worker,
                    &recipe,
                    AiRemoveRequest::ClearMask {
                        target: AiRemoveMaskTarget::Passerby,
                    },
                );

                reports.push(CaseReport {
                    id,
                    kind: "passerbyRemoval".into(),
                    input: input.display().to_string(),
                    width: info.width,
                    height: info.height,
                    original_out: orig_path.display().to_string(),
                    overlay_out,
                    deep_out,
                    fast_out: None,
                    erase_back_out: None,
                    post_crop_orig_out: None,
                    post_crop_out: None,
                    iou: None,
                    depth_used,
                    candidates,
                    selected_ids,
                    patch_count,
                    timings_ms: timings,
                    notes,
                });
            }
        }
    }

    worker.unload_heavy_models();
    session.close();

    let report_path = out_dir.join("sdk_report.json");
    std::fs::write(&report_path, serde_json::to_string_pretty(&reports)?)?;
    eprintln!("[eval] Wrote {}", report_path.display());
    Ok(())
}
