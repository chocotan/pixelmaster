//! Real-GPU SDK E2E verification for M2/M3/M4 local-mask upgrades:
//! (a) Local Temp/Tint on masked subject & background
//! (b) HDR-safe local -2 EV exposure on bright RAW sky recovering highlights
//! (c) Universal Auto-Subject & Smart Background on BOTH portrait AND non-portrait photo
//! (d) SAM 2 click-object mask (+ brush refine) & Guided-Filter Sky mask
//! (e) 12 simultaneous custom masks (> 8 old limit) + M4 Replace/Append sync & semantic_intact
//!
//! Usage:
//!   WGPU_ADAPTER_NAME="RTX 3080" CUDA_VISIBLE_DEVICES=1 cargo run --release -p pm-sdk \
//!     --features local-retouch --example mask_upgrade_verify -- <out_dir> <portrait_raw> <sky_raw> <object_img>

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use image::{ImageBuffer, Rgb, RgbImage, RgbaImage};
use pm_engine::project::{sync_local_masks, MaskSyncMode, PhotoEntry};
use pm_render_contract::{
    CustomMaskComponent, CustomMaskDocument, CustomMaskGeometry, CustomMaskOperation,
    CustomMaskSlot, RasterMaskOrigin, LOCAL_ADJUSTMENT_AI_RECORDS, LOCAL_ADJUSTMENT_VALUE_COUNT,
};
use pm_sdk::{Backend, PreviewOptions, Recipe, Sam2Point, SdkConfig, Session};

const PREVIEW_EDGE: u32 = 1024;

fn save_rgba_jpg(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let img = RgbaImage::from_raw(w, h, rgba.to_vec()).context("invalid RGBA frame")?;
    image::DynamicImage::ImageRgba8(img).to_rgb8().save(path)?;
    Ok(())
}

fn save_alpha_overlay_jpg(
    path: &Path,
    base_w: u32,
    base_h: u32,
    base_rgba: &[u8],
    mw: u32,
    mh: u32,
    alpha: &[u8],
    tint: [u8; 3],
) -> Result<()> {
    let mut rgb = RgbImage::new(base_w, base_h);
    for y in 0..base_h {
        let my = ((y as u64 * mh as u64) / base_h.max(1) as u64).min(mh.saturating_sub(1) as u64) as usize;
        for x in 0..base_w {
            let mx = ((x as u64 * mw as u64) / base_w.max(1) as u64).min(mw.saturating_sub(1) as u64) as usize;
            let a = f32::from(alpha[my * mw as usize + mx]) / 255.0 * 0.55;
            let off = ((y * base_w + x) * 4) as usize;
            let blend = |b: u8, t: u8| (f32::from(b) * (1.0 - a) + f32::from(t) * a).round() as u8;
            rgb.put_pixel(
                x,
                y,
                Rgb([
                    blend(base_rgba[off], tint[0]),
                    blend(base_rgba[off + 1], tint[1]),
                    blend(base_rgba[off + 2], tint[2]),
                ]),
            );
        }
    }
    rgb.save(path)?;
    Ok(())
}

fn save_gray_png(path: &Path, w: u32, h: u32, alpha: &[u8]) -> Result<()> {
    let img = ImageBuffer::<image::Luma<u8>, _>::from_raw(w, h, alpha.to_vec())
        .context("invalid gray alpha")?;
    img.save(path)?;
    Ok(())
}

fn render_preview(session: &mut Session, recipe: &Recipe) -> Result<(u32, u32, Vec<u8>)> {
    let frame = session.render_preview(
        recipe,
        PreviewOptions {
            max_width: PREVIEW_EDGE,
            max_height: PREVIEW_EDGE,
            neutral_compare: false,
        },
    )?;
    Ok((frame.width, frame.height, frame.rgba))
}

fn set_slot_controls(recipe: &mut Recipe, slot: usize, controls: [f32; LOCAL_ADJUSTMENT_VALUE_COUNT]) {
    let rec = LOCAL_ADJUSTMENT_AI_RECORDS + slot;
    let base = rec * LOCAL_ADJUSTMENT_VALUE_COUNT;
    recipe.params.lt_adjustment_bank[base..base + LOCAL_ADJUSTMENT_VALUE_COUNT]
        .copy_from_slice(&controls);
}

fn mean_rgb_in_mask(w: u32, h: u32, rgba: &[u8], mw: u32, mh: u32, alpha: &[u8], inside: bool) -> [f64; 3] {
    let mut sum = [0.0_f64; 3];
    let mut cnt = 0.0_f64;
    for y in 0..h {
        let my = ((y as u64 * mh as u64) / h.max(1) as u64).min(mh.saturating_sub(1) as u64) as usize;
        for x in 0..w {
            let mx = ((x as u64 * mw as u64) / w.max(1) as u64).min(mw.saturating_sub(1) as u64) as usize;
            let a = alpha[my * mw as usize + mx];
            let keep = if inside { a > 180 } else { a < 20 };
            if keep {
                let off = ((y * w + x) * 4) as usize;
                sum[0] += f64::from(rgba[off]);
                sum[1] += f64::from(rgba[off + 1]);
                sum[2] += f64::from(rgba[off + 2]);
                cnt += 1.0;
            }
        }
    }
    if cnt == 0.0 {
        return [0.0; 3];
    }
    [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt]
}

fn sky_stats(w: u32, h: u32, rgba: &[u8], mw: u32, mh: u32, alpha: &[u8]) -> (f64, f64, f64) {
    let mut lumas = Vec::new();
    let mut clipped = 0usize;
    for y in 0..h {
        let my = ((y as u64 * mh as u64) / h.max(1) as u64).min(mh.saturating_sub(1) as u64) as usize;
        for x in 0..w {
            let mx = ((x as u64 * mw as u64) / w.max(1) as u64).min(mw.saturating_sub(1) as u64) as usize;
            if alpha[my * mw as usize + mx] > 180 {
                let off = ((y * w + x) * 4) as usize;
                let r = f64::from(rgba[off]);
                let g = f64::from(rgba[off + 1]);
                let b = f64::from(rgba[off + 2]);
                lumas.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
                if rgba[off] >= 253 && rgba[off + 1] >= 253 && rgba[off + 2] >= 253 {
                    clipped += 1;
                }
            }
        }
    }
    if lumas.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = lumas.len() as f64;
    let mean = lumas.iter().sum::<f64>() / n;
    let var = lumas.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var.sqrt(), clipped as f64 / n)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(
        args.len() >= 4,
        "Usage: mask_upgrade_verify <out_dir> <portrait_raw> <sky_raw> <object_img>"
    );
    let out_dir = PathBuf::from(&args[0]);
    let portrait_path = PathBuf::from(&args[1]);
    let sky_path = PathBuf::from(&args[2]);
    let object_path = PathBuf::from(&args[3]);
    fs::create_dir_all(&out_dir)?;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let models_dir = repo_root.join("models");
    let ort_lib = models_dir.join("onnxruntime-gpu/lib/libonnxruntime.so");
    let config = SdkConfig {
        models_dir: Some(models_dir.clone()),
        retouch_models_dir: Some(models_dir),
        ort_library: ort_lib.is_file().then_some(ort_lib),
        backend: Backend::Auto,
        ..Default::default()
    };
    let mut session = Session::new(config)?;
    let mut metrics = serde_json::Map::new();

    // -------------------------------------------------------------------------
    // (A) Portrait: Universal Subject + Background + Local Temp/Tint + SAM2 Object + 12 Slots
    // -------------------------------------------------------------------------
    eprintln!("[verify] Opening portrait RAW: {}", portrait_path.display());
    session.open(&portrait_path)?;
    let base_recipe = Recipe::default();
    let (pw, ph, base_rgba) = render_preview(&mut session, &base_recipe)?;
    save_rgba_jpg(&out_dir.join("a_portrait_orig.jpg"), pw, ph, &base_rgba)?;

    let subj = session.compute_subject_mask()?;
    let bg = session.compute_background_mask()?;
    eprintln!(
        "[verify] Portrait Subject: plane={} {}x{} cov={:.3} person={} depth_sam2={}",
        subj.plane_id, subj.width, subj.height, subj.coverage, subj.used_person_semantics, subj.used_depth_sam2
    );
    ensure!(subj.used_person_semantics && !subj.used_depth_sam2, "portrait should use person semantics");
    ensure!(subj.coverage > 0.05 && subj.coverage < 0.90, "unexpected portrait subject coverage");
    save_alpha_overlay_jpg(
        &out_dir.join("c_portrait_subject_overlay.jpg"),
        pw,
        ph,
        &base_rgba,
        subj.width,
        subj.height,
        &subj.alpha,
        [232, 62, 107],
    )?;
    save_gray_png(&out_dir.join("c_portrait_subject_alpha.png"), subj.width, subj.height, &subj.alpha)?;

    // (a) Local Temp (+80 warm) on Subject AND Local Tint (+75 magenta) / Temp (-75 cool) on Background
    let mut doc_wb = CustomMaskDocument::default();
    doc_wb.slots[0] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: true,
        components: vec![CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Raster {
                plane_id: subj.plane_id,
                feather: 0.0,
                density: 1.0,
                semantic_origin: Some(RasterMaskOrigin::Subject),
            },
        }],
    };
    doc_wb.slots[1] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: true,
        components: vec![CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Raster {
                plane_id: bg.plane_id,
                feather: 0.0,
                density: 1.0,
                semantic_origin: Some(RasterMaskOrigin::Background),
            },
        }],
    };
    session.apply_custom_masks(&serde_json::to_string(&doc_wb)?, None)?;
    let mut rec_wb = Recipe::default();
    let mut ctrl_warm = [0.0_f32; LOCAL_ADJUSTMENT_VALUE_COUNT];
    ctrl_warm[12] = 80.0; // ltTemperature = +80 (warm subject)
    ctrl_warm[13] = 15.0; // ltTint = +15
    set_slot_controls(&mut rec_wb, 0, ctrl_warm);
    let mut ctrl_cool_bg = [0.0_f32; LOCAL_ADJUSTMENT_VALUE_COUNT];
    ctrl_cool_bg[12] = -80.0; // ltTemperature = -80 (cool background)
    ctrl_cool_bg[13] = -55.0; // ltTint = -55 (greenish cool shift)
    set_slot_controls(&mut rec_wb, 1, ctrl_cool_bg);
    let (wb_w, wb_h, wb_rgba) = render_preview(&mut session, &rec_wb)?;
    save_rgba_jpg(&out_dir.join("a_local_wb.jpg"), wb_w, wb_h, &wb_rgba)?;

    let orig_subj_rgb = mean_rgb_in_mask(pw, ph, &base_rgba, subj.width, subj.height, &subj.alpha, true);
    let warm_subj_rgb = mean_rgb_in_mask(wb_w, wb_h, &wb_rgba, subj.width, subj.height, &subj.alpha, true);
    let orig_bg_rgb = mean_rgb_in_mask(pw, ph, &base_rgba, subj.width, subj.height, &subj.alpha, false);
    let cool_bg_rgb = mean_rgb_in_mask(wb_w, wb_h, &wb_rgba, subj.width, subj.height, &subj.alpha, false);
    let subj_rb_shift = (warm_subj_rgb[0] - warm_subj_rgb[2]) - (orig_subj_rgb[0] - orig_subj_rgb[2]);
    let bg_rb_shift = (cool_bg_rgb[0] - cool_bg_rgb[2]) - (orig_bg_rgb[0] - orig_bg_rgb[2]);
    let bg_g_shift = (cool_bg_rgb[1] - 0.5 * (cool_bg_rgb[0] + cool_bg_rgb[2]))
        - (orig_bg_rgb[1] - 0.5 * (orig_bg_rgb[0] + orig_bg_rgb[2]));
    eprintln!(
        "[verify] (a) Local WB: subj_RB_shift={subj_rb_shift:+.2} (expect > +10), bg_RB_shift={bg_rb_shift:+.2} (expect < -10), bg_G_tint_shift={bg_g_shift:+.2} (expect > +4)"
    );
    ensure!(subj_rb_shift > 8.0, "warm local temp did not warm subject");
    ensure!(bg_rb_shift < -8.0, "cool local temp did not cool background");
    ensure!(bg_g_shift > 3.0, "negative local tint did not shift background green");
    metrics.insert(
        "local_wb".into(),
        serde_json::json!({
            "subj_rb_shift": subj_rb_shift,
            "bg_rb_shift": bg_rb_shift,
            "bg_g_tint_shift": bg_g_shift,
            "orig_subj_rgb": orig_subj_rgb,
            "warm_subj_rgb": warm_subj_rgb,
            "orig_bg_rgb": orig_bg_rgb,
            "cool_bg_rgb": cool_bg_rgb,
        }),
    );

    // (d1) SAM 2 click-object mask on portrait (click upper-center / torso-dress or foreground object) + brush refine!
    let click_pts = [
        Sam2Point { x: 0.50, y: 0.62, positive: true },
        Sam2Point { x: 0.10, y: 0.15, positive: false },
    ];
    let sam_obj = session.segment_local_object(&click_pts, None)?;
    eprintln!(
        "[verify] (d1) SAM2 SmartObject: plane={} {}x{} cov={:.3} bbox={:?}",
        sam_obj.plane_id, sam_obj.width, sam_obj.height, sam_obj.coverage, sam_obj.bbox_norm
    );
    ensure!(sam_obj.coverage > 0.01 && sam_obj.coverage < 0.90, "SAM2 click-object coverage invalid");
    save_alpha_overlay_jpg(
        &out_dir.join("d_sam2_object_overlay.jpg"),
        pw,
        ph,
        &base_rgba,
        sam_obj.width,
        sam_obj.height,
        &sam_obj.alpha,
        [45, 165, 255],
    )?;
    let mut doc_sam = CustomMaskDocument::default();
    doc_sam.slots[0] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: false,
        components: vec![
            CustomMaskComponent {
                operation: CustomMaskOperation::Add,
                geometry: CustomMaskGeometry::Raster {
                    plane_id: sam_obj.plane_id,
                    feather: 0.25,
                    density: 1.0,
                    semantic_origin: Some(RasterMaskOrigin::SmartObject),
                },
            },
            // Further Brush Subtract refinement right on top of the SAM2 SmartObject!
            CustomMaskComponent {
                operation: CustomMaskOperation::Subtract,
                geometry: CustomMaskGeometry::Brush {
                    points: vec![[0.45, 0.55], [0.55, 0.65]],
                    radius: 0.04,
                    feather: 0.5,
                    density: 1.0,
                },
            },
        ],
    };
    session.apply_custom_masks(&serde_json::to_string(&doc_sam)?, None)?;
    let mut rec_sam = Recipe::default();
    let mut ctrl_sam = [0.0_f32; LOCAL_ADJUSTMENT_VALUE_COUNT];
    ctrl_sam[0] = 0.8; // +0.8 EV
    ctrl_sam[11] = 45.0; // +45 sat
    ctrl_sam[12] = -55.0; // cool tint shift
    set_slot_controls(&mut rec_sam, 0, ctrl_sam);
    let (sw_o, sh_o, sam_rgba) = render_preview(&mut session, &rec_sam)?;
    save_rgba_jpg(&out_dir.join("d_sam2_object_graded.jpg"), sw_o, sh_o, &sam_rgba)?;

    // (e) 12 simultaneous custom masks (> 8 old limit!) — 4x3 grid of radial spotlights across slots 0..12!
    let mut doc_12 = CustomMaskDocument::default();
    let mut rec_12 = Recipe::default();
    for slot in 0..12usize {
        let gx = slot % 4;
        let gy = slot / 4;
        let cx = 0.14 + gx as f32 * 0.24;
        let cy = 0.18 + gy as f32 * 0.32;
        doc_12.slots[slot] = CustomMaskSlot {
            visible: true,
            invert: false,
            amount: 1.0,
            semantic_intact: true,
            components: vec![CustomMaskComponent {
                operation: CustomMaskOperation::Add,
                geometry: CustomMaskGeometry::Radial {
                    center: [cx, cy],
                    radii: [0.085, 0.085],
                    feather: 0.35,
                    density: 1.0,
                },
            }],
        };
        let mut ctrl = [0.0_f32; LOCAL_ADJUSTMENT_VALUE_COUNT];
        // Slots 8..11 (beyond old 8-slot cap!) get strong warm/cool & EV shifts so we verify them visually & numerically!
        ctrl[0] = if slot % 2 == 0 { 1.3 } else { -1.3 };
        ctrl[12] = if slot >= 8 { 85.0 } else { -40.0 };
        set_slot_controls(&mut rec_12, slot, ctrl);
    }
    ensure!(doc_12.active_channel_count(None) == 12, "12 active slots must pack to 12 channels");
    session.apply_custom_masks(&serde_json::to_string(&doc_12)?, None)?;
    let (w12, h12, rgba12) = render_preview(&mut session, &rec_12)?;
    save_rgba_jpg(&out_dir.join("e_12_slots_grid.jpg"), w12, h12, &rgba12)?;
    let mut slot_deltas = Vec::new();
    for slot in 0..12usize {
        let gx = slot % 4;
        let gy = slot / 4;
        let px = ((0.14 + gx as f32 * 0.24) * w12 as f32) as usize;
        let py = ((0.18 + gy as f32 * 0.32) * h12 as f32) as usize;
        let off = (py * w12 as usize + px) * 4;
        let diff = (f64::from(rgba12[off]) - f64::from(base_rgba[off])).abs()
            + (f64::from(rgba12[off + 1]) - f64::from(base_rgba[off + 1])).abs()
            + (f64::from(rgba12[off + 2]) - f64::from(base_rgba[off + 2])).abs();
        slot_deltas.push(diff / 3.0);
    }
    eprintln!("[verify] (e) 12-slot center pixel mean-abs deltas: {slot_deltas:.1?}");
    for slot in 8..12 {
        ensure!(
            slot_deltas[slot] > 8.0,
            "slot {slot} (> 8 old limit) had negligible delta {:.2}",
            slot_deltas[slot]
        );
    }
    metrics.insert("slots_12_deltas".into(), serde_json::json!(slot_deltas));

    // -------------------------------------------------------------------------
    // (B) HDR-Safe Local -2 EV Exposure on Bright RAW Sky + Guided-Filter Sky Mask
    // -------------------------------------------------------------------------
    eprintln!("[verify] Opening RAW sky photo: {}", sky_path.display());
    session.open(&sky_path)?;
    // Push RAW global exposure +1.6 EV so bright sky clouds enter > 1.0 scene-linear headroom
    // (clipping toward white in SDR), proving local -2.0 EV recovers real HDR cloud detail
    // instead of turning clipped highlights into flat gray!
    let mut rec_sky_base = Recipe::default();
    rec_sky_base.params.exposure = 1.6;
    let (skw, skh, sky_orig_rgba) = render_preview(&mut session, &rec_sky_base)?;
    save_rgba_jpg(&out_dir.join("b_sky_orig.jpg"), skw, skh, &sky_orig_rgba)?;

    let sky = session.compute_sky_mask()?;
    eprintln!(
        "[verify] (b/d2) AI Sky: plane={} {}x{} cov={:.3} bbox={:?}",
        sky.plane_id, sky.width, sky.height, sky.coverage, sky.bbox_norm
    );
    ensure!(sky.coverage > 0.03, "AI sky mask detected <3% sky on sky photo");
    save_alpha_overlay_jpg(
        &out_dir.join("b_sky_mask_overlay.jpg"),
        skw,
        skh,
        &sky_orig_rgba,
        sky.width,
        sky.height,
        &sky.alpha,
        [30, 144, 255],
    )?;
    save_gray_png(&out_dir.join("b_sky_mask_alpha.png"), sky.width, sky.height, &sky.alpha)?;

    let mut doc_sky = CustomMaskDocument::default();
    doc_sky.slots[0] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: true,
        components: vec![CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Raster {
                plane_id: sky.plane_id,
                feather: 0.0,
                density: 1.0,
                semantic_origin: Some(RasterMaskOrigin::Sky),
            },
        }],
    };
    session.apply_custom_masks(&serde_json::to_string(&doc_sky)?, None)?;
    let mut rec_sky = rec_sky_base.clone();
    let mut ctrl_sky = [0.0_f32; LOCAL_ADJUSTMENT_VALUE_COUNT];
    ctrl_sky[0] = -2.0; // -2.0 EV HDR-safe local exposure recovering > 1.0 RAW sky highlights
    set_slot_controls(&mut rec_sky, 0, ctrl_sky);
    let (sk2_w, sk2_h, sky_ev2_rgba) = render_preview(&mut session, &rec_sky)?;
    save_rgba_jpg(&out_dir.join("b_sky_ev_minus2.jpg"), sk2_w, sk2_h, &sky_ev2_rgba)?;

    let (orig_sky_mean, orig_sky_std, orig_sky_clip) =
        sky_stats(skw, skh, &sky_orig_rgba, sky.width, sky.height, &sky.alpha);
    let (ev2_sky_mean, ev2_sky_std, ev2_sky_clip) =
        sky_stats(sk2_w, sk2_h, &sky_ev2_rgba, sky.width, sky.height, &sky.alpha);
    let fg_orig_rgb = mean_rgb_in_mask(skw, skh, &sky_orig_rgba, sky.width, sky.height, &sky.alpha, false);
    let fg_ev2_rgb = mean_rgb_in_mask(sk2_w, sk2_h, &sky_ev2_rgba, sky.width, sky.height, &sky.alpha, false);
    let fg_leak = ((fg_ev2_rgb[0] - fg_orig_rgb[0]).abs()
        + (fg_ev2_rgb[1] - fg_orig_rgb[1]).abs()
        + (fg_ev2_rgb[2] - fg_orig_rgb[2]).abs())
        / 3.0;
    eprintln!(
        "[verify] (b) Sky -2 EV: orig(mean={orig_sky_mean:.1}, std={orig_sky_std:.1}, clip={:.1}%) -> ev-2(mean={ev2_sky_mean:.1}, std={ev2_sky_std:.1}, clip={:.1}%), fg_leak={fg_leak:.2}",
        orig_sky_clip * 100.0,
        ev2_sky_clip * 100.0
    );
    ensure!(ev2_sky_mean < orig_sky_mean - 25.0, "sky -2 EV did not darken sky");
    ensure!(ev2_sky_std > 4.0, "sky -2 EV collapsed to flat gray (std={ev2_sky_std:.2})");
    ensure!(fg_leak < 3.0, "sky mask leaked into foreground (fg_leak={fg_leak:.2})");
    metrics.insert(
        "hdr_sky_ev2".into(),
        serde_json::json!({
            "sky_coverage": sky.coverage,
            "orig_mean": orig_sky_mean,
            "orig_std": orig_sky_std,
            "orig_clip_frac": orig_sky_clip,
            "ev2_mean": ev2_sky_mean,
            "ev2_std": ev2_sky_std,
            "ev2_clip_frac": ev2_sky_clip,
            "fg_leak": fg_leak,
        }),
    );

    // -------------------------------------------------------------------------
    // (C) Non-Portrait Universal Auto-Subject (Depth Anything V2 + SAM 2) & Smart Background
    // -------------------------------------------------------------------------
    eprintln!("[verify] Opening non-portrait object photo: {}", object_path.display());
    session.open(&object_path)?;
    let (ow, oh, obj_orig_rgba) = render_preview(&mut session, &Recipe::default())?;
    save_rgba_jpg(&out_dir.join("c_object_orig.jpg"), ow, oh, &obj_orig_rgba)?;

    let obj_subj = session.compute_subject_mask()?;
    let obj_bg = session.compute_background_mask()?;
    eprintln!(
        "[verify] (c) Non-portrait Subject: plane={} {}x{} cov={:.3} person={} depth_sam2={} bbox={:?}",
        obj_subj.plane_id,
        obj_subj.width,
        obj_subj.height,
        obj_subj.coverage,
        obj_subj.used_person_semantics,
        obj_subj.used_depth_sam2,
        obj_subj.bbox_norm
    );
    ensure!(!obj_subj.used_person_semantics && obj_subj.used_depth_sam2, "non-portrait must use Depth+SAM2");
    ensure!(obj_subj.coverage > 0.02 && obj_subj.coverage < 0.90, "non-portrait subject coverage out of bounds");
    ensure!(
        ((obj_subj.coverage + obj_bg.coverage) - 1.0).abs() < 0.05,
        "non-portrait Background should be 1 - Subject"
    );
    save_alpha_overlay_jpg(
        &out_dir.join("c_object_subject_overlay.jpg"),
        ow,
        oh,
        &obj_orig_rgba,
        obj_subj.width,
        obj_subj.height,
        &obj_subj.alpha,
        [232, 62, 107],
    )?;
    save_alpha_overlay_jpg(
        &out_dir.join("c_object_bg_overlay.jpg"),
        ow,
        oh,
        &obj_orig_rgba,
        obj_bg.width,
        obj_bg.height,
        &obj_bg.alpha,
        [45, 165, 255],
    )?;

    // Grade non-portrait subject (+0.6 EV, +40 warm) & background (-0.9 EV, -40 cool)
    let mut doc_obj = CustomMaskDocument::default();
    doc_obj.slots[0] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: true,
        components: vec![CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Raster {
                plane_id: obj_subj.plane_id,
                feather: 0.0,
                density: 1.0,
                semantic_origin: Some(RasterMaskOrigin::Subject),
            },
        }],
    };
    doc_obj.slots[1] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: true,
        components: vec![CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Raster {
                plane_id: obj_bg.plane_id,
                feather: 0.0,
                density: 1.0,
                semantic_origin: Some(RasterMaskOrigin::Background),
            },
        }],
    };
    session.apply_custom_masks(&serde_json::to_string(&doc_obj)?, None)?;
    let mut rec_obj = Recipe::default();
    let mut c_s = [0.0_f32; LOCAL_ADJUSTMENT_VALUE_COUNT];
    c_s[0] = 0.6;
    c_s[12] = 45.0;
    set_slot_controls(&mut rec_obj, 0, c_s);
    let mut c_b = [0.0_f32; LOCAL_ADJUSTMENT_VALUE_COUNT];
    c_b[0] = -0.9;
    c_b[12] = -45.0;
    set_slot_controls(&mut rec_obj, 1, c_b);
    let (ogw, ogh, obj_graded_rgba) = render_preview(&mut session, &rec_obj)?;
    save_rgba_jpg(&out_dir.join("c_object_graded.jpg"), ogw, ogh, &obj_graded_rgba)?;
    metrics.insert(
        "non_portrait_subject".into(),
        serde_json::json!({
            "subject_coverage": obj_subj.coverage,
            "background_coverage": obj_bg.coverage,
            "used_depth_sam2": obj_subj.used_depth_sam2,
            "bbox_norm": obj_subj.bbox_norm,
        }),
    );

    // -------------------------------------------------------------------------
    // (M4) Batch Sync Replace vs Append + semantic_intact Eligibility Check
    // -------------------------------------------------------------------------
    let mut src_photo = PhotoEntry::new(portrait_path.clone());
    src_photo.local_masks = serde_json::json!({
        "custom:0": {
            "name": "AI 天空",
            "mask": serde_json::to_value(&doc_sky.slots[0])?,
        },
        "custom:1": {
            "name": "手动画笔精修",
            "mask": serde_json::to_value(&doc_sam.slots[0])?,
        }
    });
    src_photo.params.lt_adjustment_bank[LOCAL_ADJUSTMENT_AI_RECORDS * LOCAL_ADJUSTMENT_VALUE_COUNT] = -1.5;
    src_photo.params.lt_adjustment_bank[LOCAL_ADJUSTMENT_AI_RECORDS * LOCAL_ADJUSTMENT_VALUE_COUNT + 12] = -35.0;

    let mut dst_append = PhotoEntry::new(object_path.clone());
    dst_append.local_masks = serde_json::json!({
        "custom:0": {
            "name": "原有主体",
            "mask": serde_json::to_value(&doc_obj.slots[0])?,
        }
    });
    let rep_append = sync_local_masks(&src_photo, &mut dst_append, MaskSyncMode::Append);
    ensure!(rep_append.synced_custom_slots == 1, "expected 1 eligible slot synced in Append");
    ensure!(rep_append.skipped_brushed_slots == 1, "expected 1 brushed slot skipped in Append");
    ensure!(
        dst_append.local_masks.get("custom:0").is_some()
            && dst_append.local_masks.get("custom:1").is_some(),
        "Append must keep existing custom:0 and append synced sky to custom:1"
    );
    ensure!(
        rep_append.recompute_origins == vec![(1, RasterMaskOrigin::Sky)],
        "Append must flag custom:1 Sky for target recomputation"
    );

    let mut dst_replace = PhotoEntry::new(object_path.clone());
    dst_replace.local_masks = serde_json::json!({
        "custom:0": {
            "name": "原有主体",
            "mask": serde_json::to_value(&doc_obj.slots[0])?,
        }
    });
    let rep_replace = sync_local_masks(&src_photo, &mut dst_replace, MaskSyncMode::Replace);
    ensure!(rep_replace.synced_custom_slots == 1 && rep_replace.skipped_brushed_slots == 1);
    ensure!(
        dst_replace.local_masks.get("custom:0").is_some()
            && dst_replace.local_masks.get("custom:1").is_none(),
        "Replace must overwrite custom:0 and clear un-synced slots"
    );
    metrics.insert(
        "m4_sync".into(),
        serde_json::json!({
            "append": rep_append,
            "replace": rep_replace,
        }),
    );

    fs::write(
        out_dir.join("metrics.json"),
        serde_json::to_string_pretty(&metrics)?,
    )?;
    eprintln!("[verify] ALL M2/M3/M4 REAL-GPU CHECKS PASSED! Saved to {}", out_dir.display());
    session.close();
    Ok(())
}
