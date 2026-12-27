//! Multi-person instance partitioning SDK visual & quantitative verifier.
//!
//! Usage:
//!   PM_AI_CPU=1 cargo run --release -p pm-sdk --features local-retouch \
//!     --example multiperson_mask_verify -- <out_dir> <img1> [<img2> ...]

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage};
use pm_render_contract::semantics::LocalToneSemantic;
use pm_sdk::{Backend, PreviewOptions, Recipe, SdkConfig, Session};

const PREVIEW_EDGE: u32 = 1024;
const CRIMSON: [u8; 3] = [238, 43, 75];

fn blend_rgba_overlay(
    path: &Path,
    bw: u32,
    bh: u32,
    base_rgba: &[u8],
    ow: u32,
    oh: u32,
    overlay_rgba: &[u8],
) -> Result<()> {
    let mut rgb = RgbImage::new(bw, bh);
    for y in 0..bh {
        let oy = ((y as u64 * oh as u64) / bh.max(1) as u64).min(oh.saturating_sub(1) as u64) as usize;
        for x in 0..bw {
            let ox = ((x as u64 * ow as u64) / bw.max(1) as u64).min(ow.saturating_sub(1) as u64) as usize;
            let o_off = (oy * ow as usize + ox) * 4;
            let a = (f32::from(overlay_rgba[o_off + 3]) / 140.0).clamp(0.0, 1.0) * 0.62;
            let b_off = ((y * bw + x) * 4) as usize;
            let mix = |b: u8, t: u8| (f32::from(b) * (1.0 - a) + f32::from(t) * a).round() as u8;
            rgb.put_pixel(
                x,
                y,
                Rgb([
                    mix(base_rgba[b_off], CRIMSON[0]),
                    mix(base_rgba[b_off + 1], CRIMSON[1]),
                    mix(base_rgba[b_off + 2], CRIMSON[2]),
                ]),
            );
        }
    }
    rgb.save(path)?;
    Ok(())
}

fn blend_alpha_overlay(
    path: &Path,
    bw: u32,
    bh: u32,
    base_rgba: &[u8],
    mw: u32,
    mh: u32,
    alpha: &[u8],
) -> Result<()> {
    let mut rgb = RgbImage::new(bw, bh);
    for y in 0..bh {
        let my = ((y as u64 * mh as u64) / bh.max(1) as u64).min(mh.saturating_sub(1) as u64) as usize;
        for x in 0..bw {
            let mx = ((x as u64 * mw as u64) / bw.max(1) as u64).min(mw.saturating_sub(1) as u64) as usize;
            let a = (f32::from(alpha[my * mw as usize + mx]) / 255.0) * 0.62;
            let b_off = ((y * bw + x) * 4) as usize;
            let mix = |b: u8, t: u8| (f32::from(b) * (1.0 - a) + f32::from(t) * a).round() as u8;
            rgb.put_pixel(
                x,
                y,
                Rgb([
                    mix(base_rgba[b_off], CRIMSON[0]),
                    mix(base_rgba[b_off + 1], CRIMSON[1]),
                    mix(base_rgba[b_off + 2], CRIMSON[2]),
                ]),
            );
        }
    }
    rgb.save(path)?;
    Ok(())
}

fn save_base_rgb(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let mut rgb = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            rgb.put_pixel(x, y, Rgb([rgba[o], rgba[o + 1], rgba[o + 2]]));
        }
    }
    rgb.save(path)?;
    Ok(())
}

fn face_core_mean(
    src_w: u32,
    src_h: u32,
    bbox: [f32; 4],
    pw: usize,
    ph: usize,
    plane: &[u8],
) -> f64 {
    let cx = 0.5 * (bbox[0] + bbox[2]);
    let cy = 0.5 * (bbox[1] + bbox[3]);
    let hw = (bbox[2] - bbox[0]) * 0.35;
    let hh = (bbox[3] - bbox[1]) * 0.35;
    let x0 = (((cx - hw) / src_w.max(1) as f32) * pw as f32).floor().clamp(0.0, pw as f32) as usize;
    let y0 = (((cy - hh) / src_h.max(1) as f32) * ph as f32).floor().clamp(0.0, ph as f32) as usize;
    let x1 = (((cx + hw) / src_w.max(1) as f32) * pw as f32).ceil().clamp(0.0, pw as f32) as usize;
    let y1 = (((cy + hh) / src_h.max(1) as f32) * ph as f32).ceil().clamp(0.0, ph as f32) as usize;
    let mut sum = 0.0;
    let mut cnt = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += f64::from(plane[y * pw + x]) / 255.0;
            cnt += 1.0;
        }
    }
    if cnt > 0.0 { sum / cnt } else { 0.0 }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "Usage: multiperson_mask_verify <out_dir> <img1> [<img2> ...]");
    let out_dir = PathBuf::from(&args[0]);
    let masks_dir = out_dir.join("masks");
    fs::create_dir_all(&masks_dir)?;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let models_dir = repo_root.join("models");
    let ort_lib = models_dir.join("onnxruntime-gpu/lib/libonnxruntime.so");
    let cfg = SdkConfig {
        models_dir: Some(models_dir.clone()),
        retouch_models_dir: Some(models_dir),
        ort_library: ort_lib.is_file().then_some(ort_lib),
        backend: Backend::Auto,
        ..Default::default()
    };
    let mut session = Session::new(cfg)?;
    let mut photo_reports = Vec::new();

    for img_arg in &args[1..] {
        let img_path = PathBuf::from(img_arg);
        let stem = img_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("photo")
            .to_string();
        let pdir = masks_dir.join(&stem);
        fs::create_dir_all(&pdir)?;

        let info = session.open(&img_path)?;
        let frame = session.render_preview(
            &Recipe::default(),
            PreviewOptions {
                max_width: PREVIEW_EDGE,
                max_height: PREVIEW_EDGE,
                neutral_compare: false,
            },
        )?;
        save_base_rgb(&pdir.join("original.jpg"), frame.width, frame.height, &frame.rgba)?;

        let subj = session.compute_subject_mask()?;
        let bg = session.compute_background_mask()?;
        blend_alpha_overlay(
            &pdir.join("subject_ai.jpg"),
            frame.width,
            frame.height,
            &frame.rgba,
            subj.width,
            subj.height,
            &subj.alpha,
        )?;
        blend_alpha_overlay(
            &pdir.join("background_ai.jpg"),
            frame.width,
            frame.height,
            &frame.rgba,
            bg.width,
            bg.height,
            &bg.alpha,
        )?;

        for (mask_id, filename) in [(0u32, "all_people.jpg"), (2u32, "person_1.jpg"), (3u32, "person_2.jpg")] {
            if let Some(ov) = session.local_overlay(mask_id, 0)? {
                blend_rgba_overlay(
                    &pdir.join(filename),
                    frame.width,
                    frame.height,
                    &frame.rgba,
                    ov.width,
                    ov.height,
                    &ov.rgba,
                )?;
            }
        }

        let (_, summary, snap) = session
            .installed_analysis_snapshot()
            .with_context(|| format!("missing analysis snapshot on {stem}"))?;
        let bank = snap.bank().context("missing semantic bank")?;
        let pw = snap.proxy_width as usize;
        let ph = snap.proxy_height as usize;
        let n = pw * ph;
        let person_ch = LocalToneSemantic::WholePerson as usize;

        let extract_slot = |slot: usize| -> Vec<u8> {
            let mut out = vec![0u8; n];
            if slot < bank.slots() {
                let [x0, y0, x1, y1] = bank.rect(slot);
                for y in y0..y1 {
                    for x in x0..x1 {
                        out[y * pw + x] = bank.slot(y * pw + x, slot)[person_ch];
                    }
                }
            }
            out
        };

        let s0 = extract_slot(0);
        let s1 = extract_slot(1);
        let mut union = vec![0u8; n];
        let mut bg_plane = vec![0u8; n];
        for i in 0..n {
            let mut u = 0u8;
            for s in 0..bank.slots() {
                let [x0, y0, x1, y1] = bank.rect(s);
                let x = i % pw;
                let y = i / pw;
                if x >= x0 && x < x1 && y >= y0 && y < y1 {
                    u = u.max(bank.slot(i, s)[person_ch]);
                }
            }
            union[i] = u;
            bg_plane[i] = bank.background(i);
        }

        let rect0 = if bank.slots() > 0 { bank.rect(0) } else { [0; 4] };
        let rect1 = if bank.slots() > 1 { bank.rect(1) } else { [0; 4] };

        let s0_cov = s0.iter().filter(|&&v| v >= 128).count() as f64 / n as f64;
        let s1_cov = s1.iter().filter(|&&v| v >= 128).count() as f64 / n as f64;
        let union_cnt = union.iter().filter(|&&v| v >= 128).count().max(1);
        let overlap_cnt = (0..n).filter(|&i| s0[i] >= 128 && s1[i] >= 128).count();
        let overlap_pct = overlap_cnt as f64 / union_cnt as f64 * 100.0;

        // Vertical straight-line razor cut check along slot 1's left crop edge (rect1[0])
        // and slot 0's right crop edge (rect0[2] - 1).
        let mut s1_left_cut_rows = 0usize;
        let mut s1_left_cut_on_s0_rows = 0usize;
        if rect1[0] > 0 && rect1[0] < pw {
            let x = rect1[0];
            for y in rect1[1]..rect1[3] {
                let v_in = s1[y * pw + x];
                let v_out = s1[y * pw + (x - 1)];
                if v_in >= 64 && v_out == 0 {
                    s1_left_cut_rows += 1;
                    if s0[y * pw + (x - 1)] >= 128 {
                        s1_left_cut_on_s0_rows += 1;
                    }
                }
            }
        }
        let mut s0_right_cut_on_s1_rows = 0usize;
        if rect0[2] > 0 && rect0[2] < pw {
            let x = rect0[2] - 1;
            for y in rect0[1]..rect0[3] {
                if s0[y * pw + x] >= 64 && s0[y * pw + (x + 1)] == 0 && s1[y * pw + (x + 1)] >= 128 {
                    s0_right_cut_on_s1_rows += 1;
                }
            }
        }

        // Interior touching frontier seamlessness check: at every pixel where slot 0 and slot 1
        // meet inside foreground (surrounded by solid foreground neighbors >= 220, excluding the
        // outer anti-aliased silhouette edge against background), union coverage must stay >= 200
        // and background <= 55 (ZERO seam or gap).
        let mut touching_frontier = 0usize;
        let mut seam_dip_px = 0usize;
        let mut seam_bg_leak_px = 0usize;
        for y in 1..ph.saturating_sub(1) {
            for x in 1..pw.saturating_sub(1) {
                let i = y * pw + x;
                let a = s0[i];
                let b = s1[i];
                if a.max(b) < 64 {
                    continue;
                }
                let u_min4 = union[i - 1]
                    .min(union[i + 1])
                    .min(union[i - pw])
                    .min(union[i + pw]);
                if u_min4 < 220 {
                    continue;
                }
                let (s0_adj, s1_adj) = (
                    s0[i - 1].max(s0[i + 1]).max(s0[i - pw]).max(s0[i + pw]),
                    s1[i - 1].max(s1[i + 1]).max(s1[i - pw]).max(s1[i + pw]),
                );
                let touches = (a >= 128 && s1_adj >= 220) || (b >= 128 && s0_adj >= 220);
                if touches {
                    touching_frontier += 1;
                    if union[i] < 200 {
                        seam_dip_px += 1;
                    }
                    if bg_plane[i] > 55 {
                        seam_bg_leak_px += 1;
                    }
                }
            }
        }

        let faces = &snap.context.faces;
        let s0_own_face = faces
            .first()
            .map_or(0.0, |f| face_core_mean(info.width, info.height, f.bbox, pw, ph, &s0));
        let s0_other_face_leak = faces
            .get(1)
            .map_or(0.0, |f| face_core_mean(info.width, info.height, f.bbox, pw, ph, &s0));
        let s1_own_face = faces
            .get(1)
            .map_or(0.0, |f| face_core_mean(info.width, info.height, f.bbox, pw, ph, &s1));
        let s1_other_face_leak = faces
            .first()
            .map_or(0.0, |f| face_core_mean(info.width, info.height, f.bbox, pw, ph, &s1));

        let passed = snap.person_count >= 2
            && s0_own_face >= 0.90
            && s1_own_face >= 0.90
            && s0_other_face_leak <= 0.02
            && s1_other_face_leak <= 0.02
            && s1_left_cut_on_s0_rows <= 4
            && s0_right_cut_on_s1_rows <= 4
            && seam_dip_px == 0
            && seam_bg_leak_px == 0;

        eprintln!(
            "[verify] {stem}: people={} faces={} poses={} rect0={rect0:?} rect1={rect1:?} \
             s0_cov={:.1}% s1_cov={:.1}% overlap={:.2}% cut_s1_on_s0={s1_left_cut_on_s0_rows} \
             cut_s0_on_s1={s0_right_cut_on_s1_rows} face_leaks=({:.4},{:.4}) \
             touching={touching_frontier} seam_dip={seam_dip_px} bg_leak={seam_bg_leak_px} passed={passed}",
            snap.person_count,
            summary.faces_count,
            summary.poses_count,
            s0_cov * 100.0,
            s1_cov * 100.0,
            overlap_pct,
            s0_other_face_leak,
            s1_other_face_leak,
        );

        photo_reports.push(serde_json::json!({
            "stem": stem,
            "path": img_arg,
            "passed": passed,
            "person_count": snap.person_count,
            "faces_count": summary.faces_count,
            "poses_count": summary.poses_count,
            "proxy_hw": [ph, pw],
            "rect0": rect0,
            "rect1": rect1,
            "slot0_cov_pct": (s0_cov * 1000.0).round() / 10.0,
            "slot1_cov_pct": (s1_cov * 1000.0).round() / 10.0,
            "overlap_pct": (overlap_pct * 100.0).round() / 100.0,
            "s0_own_face": (s0_own_face * 10000.0).round() / 10000.0,
            "s1_own_face": (s1_own_face * 10000.0).round() / 10000.0,
            "s0_other_face_leak": (s0_other_face_leak * 10000.0).round() / 10000.0,
            "s1_other_face_leak": (s1_other_face_leak * 10000.0).round() / 10000.0,
            "s1_left_cut_rows": s1_left_cut_rows,
            "s1_left_cut_on_s0_rows": s1_left_cut_on_s0_rows,
            "s0_right_cut_on_s1_rows": s0_right_cut_on_s1_rows,
            "touching_frontier_px": touching_frontier,
            "seam_dip_px": seam_dip_px,
            "seam_bg_leak_px": seam_bg_leak_px,
            "subject_cov": subj.coverage,
            "bg_cov": bg.coverage,
        }));
    }

    fs::write(
        out_dir.join("multiperson_metrics.json"),
        serde_json::to_string_pretty(&serde_json::json!({ "photos": photo_reports }))?,
    )?;
    session.close();
    Ok(())
}
