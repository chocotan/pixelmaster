//! Permanent Real-GPU SDK probe for AI Local Masks, Silent-Fallback Fault Injection,
//! Scene/Pet 12-class Segmentation, and Body Warp Zero-Fold Verification.
//!
//! Usage:
//!   cargo run --release -p pm-sdk --features local-retouch --example ai_mask_regression_probe -- \
//!     <out_dir> <portrait_2p> <portrait_sony> <pet_img> <outdoor_sky_img>

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage};
use pm_ai::scene_seg::SceneClass;
use pm_sdk::{AdjustParams, Backend, PreviewOptions, Recipe, SdkConfig, Session};

const PREVIEW_EDGE: u32 = 1024;

fn save_overlay(
    path: &Path,
    bw: u32,
    bh: u32,
    base_rgba: &[u8],
    mw: u32,
    mh: u32,
    alpha: &[u8],
    tint: [u8; 3],
) -> Result<()> {
    let mut rgb = RgbImage::new(bw, bh);
    for y in 0..bh {
        let my = ((y as u64 * mh as u64) / bh.max(1) as u64).min(mh.saturating_sub(1) as u64) as usize;
        for x in 0..bw {
            let mx = ((x as u64 * mw as u64) / bw.max(1) as u64).min(mw.saturating_sub(1) as u64) as usize;
            let a = f32::from(alpha[my * mw as usize + mx]) / 255.0 * 0.58;
            let off = ((y * bw + x) * 4) as usize;
            let mix = |b: u8, t: u8| (f32::from(b) * (1.0 - a) + f32::from(t) * a).round() as u8;
            rgb.put_pixel(
                x,
                y,
                Rgb([
                    mix(base_rgba[off], tint[0]),
                    mix(base_rgba[off + 1], tint[1]),
                    mix(base_rgba[off + 2], tint[2]),
                ]),
            );
        }
    }
    rgb.save(path)?;
    Ok(())
}

/// Measure mean mask alpha (`0..1`) inside each detected face bounding box (`[x1, y1, x2, y2]` in source coords).
fn face_box_stats(
    src_w: u32,
    src_h: u32,
    bboxes: &[[f32; 4]],
    mw: u32,
    mh: u32,
    alpha: &[u8],
) -> Vec<f64> {
    let mut out = Vec::with_capacity(bboxes.len());
    for &[x1, y1, x2, y2] in bboxes {
        // Inner 70% core of face bbox so hair/background edges outside face box don't skew face core check
        let cx = 0.5 * (x1 + x2);
        let cy = 0.5 * (y1 + y2);
        let hw = (x2 - x1) * 0.35;
        let hh = (y2 - y1) * 0.35;
        let mx0 = (((cx - hw) / src_w.max(1) as f32) * mw as f32).floor().max(0.0) as u32;
        let my0 = (((cy - hh) / src_h.max(1) as f32) * mh as f32).floor().max(0.0) as u32;
        let mx1 = (((cx + hw) / src_w.max(1) as f32) * mw as f32).ceil().min(mw as f32) as u32;
        let my1 = (((cy + hh) / src_h.max(1) as f32) * mh as f32).ceil().min(mh as f32) as u32;
        let mut sum = 0.0_f64;
        let mut cnt = 0.0_f64;
        for y in my0..my1 {
            let row = y as usize * mw as usize;
            for x in mx0..mx1 {
                sum += f64::from(alpha[row + x as usize]) / 255.0;
                cnt += 1.0;
            }
        }
        out.push(if cnt > 0.0 { sum / cnt } else { 0.0 });
    }
    out
}

/// Compute exact cell Jacobian fold count (`det(J) <= 0`) and `min_det` on a dense `gw x gh` warp grid.
fn warp_grid_folds(gw: u32, gh: u32, data: &[f32]) -> (usize, f32) {
    let w = gw as usize;
    let h = gh as usize;
    let du_step = 1.0 / (w.saturating_sub(1).max(1) as f32);
    let dv_step = 1.0 / (h.saturating_sub(1).max(1) as f32);
    let at = |x: usize, y: usize| -> (f32, f32) {
        let i = (y * w + x) * 2;
        let u = x as f32 * du_step + data[i];
        let v = y as f32 * dv_step + data[i + 1];
        (u, v)
    };
    let mut folds = 0usize;
    let mut min_det = f32::INFINITY;
    for y in 0..h.saturating_sub(1) {
        for x in 0..w.saturating_sub(1) {
            let (u00, v00) = at(x, y);
            let (u10, v10) = at(x + 1, y);
            let (u01, v01) = at(x, y + 1);
            let (u11, v11) = at(x + 1, y + 1);
            let dudx = ((u10 - u00) + (u11 - u01)) * 0.5 / du_step;
            let dudy = ((u01 - u00) + (u11 - u10)) * 0.5 / dv_step;
            let dvdx = ((v10 - v00) + (v11 - v01)) * 0.5 / du_step;
            let dvdy = ((v01 - v00) + (v11 - v10)) * 0.5 / dv_step;
            let det = dudx * dvdy - dudy * dvdx;
            if det < min_det {
                min_det = det;
            }
            if det <= 0.0 {
                folds += 1;
            }
        }
    }
    (folds, min_det)
}

fn symlink_file(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if dst.exists() || dst.symlink_metadata().is_ok() {
        let _ = fs::remove_file(dst);
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(src, dst)?;
    #[cfg(not(unix))]
    fs::copy(src, dst)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 5,
        "Usage: ai_mask_regression_probe <out_dir> <portrait_2p> <portrait_sony> <pet_img> <outdoor_sky_img>"
    );
    let out_dir = PathBuf::from(&args[0]);
    let portrait_2p = PathBuf::from(&args[1]);
    let portrait_sony = PathBuf::from(&args[2]);
    let pet_img = PathBuf::from(&args[3]);
    let outdoor_sky_img = PathBuf::from(&args[4]);
    fs::create_dir_all(&out_dir)?;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let models_dir = repo_root.join("models");
    let ort_lib = models_dir.join("onnxruntime-gpu/lib/libonnxruntime.so");

    // -------------------------------------------------------------------------
    // 1. Fault-Injection Check: broken Base analysis models MUST return Err (ZERO Depth+SAM2 fallback!)
    // -------------------------------------------------------------------------
    let broken_models = out_dir.join("broken_models_dir");
    if broken_models.exists() {
        let _ = fs::remove_dir_all(&broken_models);
    }
    // Populate ONLY Depth + SAM2 so if ai_local.rs swallowed PhotoAnalysis errors, Depth+SAM2 would succeed!
    for rel in [
        "pretrained/depth/depth_anything_v2_vits.onnx",
        "pretrained/sam2/sam2_hiera_tiny_encoder.onnx",
        "pretrained/sam2/sam2_hiera_tiny_decoder.onnx",
    ] {
        let src = models_dir.join(rel);
        if src.is_file() {
            symlink_file(&src, &broken_models.join(rel))?;
        }
    }
    let broken_cfg = SdkConfig {
        models_dir: Some(broken_models.clone()),
        retouch_models_dir: Some(broken_models),
        ort_library: ort_lib.is_file().then_some(ort_lib.clone()),
        backend: Backend::Auto,
        ..Default::default()
    };
    let mut broken_sess = Session::new(broken_cfg)?;
    broken_sess.open(&portrait_2p)?;
    let fi_subj = broken_sess.compute_subject_mask();
    let fi_bg = broken_sess.compute_background_mask();
    let fi_sky = broken_sess.compute_sky_mask();
    let fi_subj_err = fi_subj.as_ref().err().map(|e| format!("{e:#}"));
    let fi_bg_err = fi_bg.as_ref().err().map(|e| format!("{e:#}"));
    let fi_sky_err = fi_sky.as_ref().err().map(|e| format!("{e:#}"));
    eprintln!(
        "[probe] Fault-Injection (broken Base models): subj_err={} bg_err={} sky_err={}",
        fi_subj_err.is_some(),
        fi_bg_err.is_some(),
        fi_sky_err.is_some()
    );
    broken_sess.close();

    // -------------------------------------------------------------------------
    // 2. Healthy Real-GPU Session
    // -------------------------------------------------------------------------
    let cfg = SdkConfig {
        models_dir: Some(models_dir.clone()),
        retouch_models_dir: Some(models_dir),
        ort_library: ort_lib.is_file().then_some(ort_lib),
        backend: Backend::Auto,
        ..Default::default()
    };
    let mut session = Session::new(cfg)?;

    // (A) 383A0158.CR3 (2-person portrait)
    let info_2p = session.open(&portrait_2p)?;
    let frame_2p = session.render_preview(
        &Recipe::default(),
        PreviewOptions {
            max_width: PREVIEW_EDGE,
            max_height: PREVIEW_EDGE,
            neutral_compare: false,
        },
    )?;
    let subj_2p = session.compute_subject_mask()?;
    let bg_2p = session.compute_background_mask()?;
    let sky_2p = session.compute_sky_mask()?;
    let (_, summary_2p, snap_2p) = session
        .installed_analysis_snapshot()
        .context("missing analysis snapshot after compute_subject_mask on 383A0158")?;
    let bboxes_2p: Vec<[f32; 4]> = snap_2p
        .context
        .faces
        .iter()
        .map(|f| f.bbox)
        .collect();
    let face_subj_2p = face_box_stats(info_2p.width, info_2p.height, &bboxes_2p, subj_2p.width, subj_2p.height, &subj_2p.alpha);
    let face_bg_2p = face_box_stats(info_2p.width, info_2p.height, &bboxes_2p, bg_2p.width, bg_2p.height, &bg_2p.alpha);
    save_overlay(
        &out_dir.join("383A0158_subj_overlay.jpg"),
        frame_2p.width,
        frame_2p.height,
        &frame_2p.rgba,
        subj_2p.width,
        subj_2p.height,
        &subj_2p.alpha,
        [238, 43, 75],
    )?;
    save_overlay(
        &out_dir.join("383A0158_bg_overlay.jpg"),
        frame_2p.width,
        frame_2p.height,
        &frame_2p.rgba,
        bg_2p.width,
        bg_2p.height,
        &bg_2p.alpha,
        [238, 43, 75],
    )?;

    // Also run Full analysis on 383A0158.CR3 to verify 0 Jacobian folds for shoulderWidth=-100 & littleHead=+100
    session.analyze(false)?;
    let base_p = AdjustParams::default();
    let mut sh_p = AdjustParams::default();
    sh_p.shoulder_width = -100.0;
    let (sh_gw, sh_gh, sh_data) = session
        .compute_warp_grid(&base_p, &sh_p, 256, 256)?
        .context("missing shoulder_width warp grid")?;
    let (sh_folds, sh_min_det) = warp_grid_folds(sh_gw, sh_gh, &sh_data);

    let mut lh_p = AdjustParams::default();
    lh_p.little_head = 100.0;
    let (lh_gw, lh_gh, lh_data) = session
        .compute_warp_grid(&base_p, &lh_p, 256, 256)?
        .context("missing little_head warp grid")?;
    let (lh_folds, lh_min_det) = warp_grid_folds(lh_gw, lh_gh, &lh_data);
    eprintln!(
        "[probe] 383A0158 body warp: shoulder-100 folds={sh_folds} min_det={sh_min_det:.4}; littleHead+100 folds={lh_folds} min_det={lh_min_det:.4}"
    );

    // (B) DSC08947.ARW
    let info_sony = session.open(&portrait_sony)?;
    let frame_sony = session.render_preview(
        &Recipe::default(),
        PreviewOptions {
            max_width: PREVIEW_EDGE,
            max_height: PREVIEW_EDGE,
            neutral_compare: false,
        },
    )?;
    let subj_sony = session.compute_subject_mask()?;
    let bg_sony = session.compute_background_mask()?;
    let (_, summary_sony, snap_sony) = session
        .installed_analysis_snapshot()
        .context("missing analysis snapshot on DSC08947")?;
    let bboxes_sony: Vec<[f32; 4]> = snap_sony
        .context
        .faces
        .iter()
        .map(|f| f.bbox)
        .collect();
    let face_subj_sony = face_box_stats(info_sony.width, info_sony.height, &bboxes_sony, subj_sony.width, subj_sony.height, &subj_sony.alpha);
    let face_bg_sony = face_box_stats(info_sony.width, info_sony.height, &bboxes_sony, bg_sony.width, bg_sony.height, &bg_sony.alpha);
    save_overlay(
        &out_dir.join("DSC08947_bg_overlay.jpg"),
        frame_sony.width,
        frame_sony.height,
        &frame_sony.rgba,
        bg_sony.width,
        bg_sony.height,
        &bg_sony.alpha,
        [238, 43, 75],
    )?;

    // (C) Pet photo (non-portrait Depth+SAM2 + ScenePet Cat)
    session.open(&pet_img)?;
    let frame_pet = session.render_preview(
        &Recipe::default(),
        PreviewOptions {
            max_width: PREVIEW_EDGE,
            max_height: PREVIEW_EDGE,
            neutral_compare: false,
        },
    )?;
    let subj_pet = session.compute_subject_mask()?;
    let cat_pet = session.compute_scene_pet_mask(&[SceneClass::Cat])?;
    save_overlay(
        &out_dir.join("pet_cat_overlay.jpg"),
        frame_pet.width,
        frame_pet.height,
        &frame_pet.rgba,
        cat_pet.width,
        cat_pet.height,
        &cat_pet.alpha,
        [238, 43, 75],
    )?;

    // (D) Outdoor Sky photo
    session.open(&outdoor_sky_img)?;
    let frame_sky = session.render_preview(
        &Recipe::default(),
        PreviewOptions {
            max_width: PREVIEW_EDGE,
            max_height: PREVIEW_EDGE,
            neutral_compare: false,
        },
    )?;
    let sky_out = session.compute_sky_mask()?;
    save_overlay(
        &out_dir.join("outdoor_sky_overlay.jpg"),
        frame_sky.width,
        frame_sky.height,
        &frame_sky.rgba,
        sky_out.width,
        sky_out.height,
        &sky_out.alpha,
        [30, 144, 255],
    )?;

    let metrics = serde_json::json!({
        "fault_injection": {
            "subject_errored": fi_subj_err.is_some(),
            "background_errored": fi_bg_err.is_some(),
            "sky_errored": fi_sky_err.is_some(),
            "subject_err_msg": fi_subj_err,
            "background_err_msg": fi_bg_err,
            "sky_err_msg": fi_sky_err,
        },
        "portrait_383A0158": {
            "faces_count": summary_2p.faces_count,
            "poses_count": summary_2p.poses_count,
            "subject_cov": subj_2p.coverage,
            "bg_cov": bg_2p.coverage,
            "indoor_sky_cov": sky_2p.coverage,
            "subject_used_person": subj_2p.used_person_semantics,
            "subject_used_depth_sam2": subj_2p.used_depth_sam2,
            "bg_used_person": bg_2p.used_person_semantics,
            "bg_used_depth_sam2": bg_2p.used_depth_sam2,
            "face_subject_covs": face_subj_2p,
            "face_bg_leaks": face_bg_2p,
            "face_min_subject_cov": face_subj_2p.iter().copied().fold(1.0_f64, f64::min),
            "face_max_bg_leak": face_bg_2p.iter().copied().fold(0.0_f64, f64::max),
        },
        "portrait_DSC08947": {
            "faces_count": summary_sony.faces_count,
            "subject_cov": subj_sony.coverage,
            "bg_cov": bg_sony.coverage,
            "subject_used_person": subj_sony.used_person_semantics,
            "subject_used_depth_sam2": subj_sony.used_depth_sam2,
            "face_subject_covs": face_subj_sony,
            "face_bg_leaks": face_bg_sony,
            "face_min_subject_cov": face_subj_sony.iter().copied().fold(1.0_f64, f64::min),
            "face_max_bg_leak": face_bg_sony.iter().copied().fold(0.0_f64, f64::max),
        },
        "pet_cat": {
            "subject_cov": subj_pet.coverage,
            "used_person": subj_pet.used_person_semantics,
            "used_depth_sam2": subj_pet.used_depth_sam2,
            "scene_cat_cov": cat_pet.coverage,
        },
        "outdoor_sky": {
            "sky_cov": sky_out.coverage,
        },
        "body_warp_383A0158": {
            "shoulder_m100_folds": sh_folds,
            "shoulder_m100_min_det": sh_min_det,
            "little_head_p100_folds": lh_folds,
            "little_head_p100_min_det": lh_min_det,
        }
    });
    fs::write(
        out_dir.join("probe_metrics.json"),
        serde_json::to_string_pretty(&metrics)?,
    )?;
    eprintln!("[probe] Saved metrics & overlays to {}", out_dir.display());
    session.close();
    Ok(())
}
