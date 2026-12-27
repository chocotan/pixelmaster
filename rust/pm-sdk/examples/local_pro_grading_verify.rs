//! Real-GPU SDK E2E verification for Track 3:
//! - Part B1: Local Point Color (Oklab LCh targeted color shift strictly inside mask, 0.00 u8 leak outside)
//! - Part B2: Local 3D LUT (built-in preset + custom `.cube` file + strength=0 neutrality + 0.00 u8 leak)
//! - Part B3: Local Detail (edge-masked Unsharp Mask sharpness, bilateral Luma/Chroma Denoise, De-Moire)
//! - Part A:  Rust `SceneSegmenter` + Fast Guided Filter live mask extraction + local grading end-to-end
//!
//! Usage:
//!   WGPU_ADAPTER_NAME="RTX 3080" CUDA_VISIBLE_DEVICES=1 cargo run --release -p pm-sdk \
//!     --features local-retouch --example local_pro_grading_verify -- \
//!     <out_dir> <portrait_photo> <outdoor_photo> <pet_photo> [scene_pet_seg.onnx]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use image::{Rgb, RgbImage, RgbaImage};
use pm_ai::scene_seg::{SceneClass, SceneSegmenter, DEFAULT_GUIDED_EPS, DEFAULT_GUIDED_RADIUS};
use pm_engine::local_pro_grading::{
    LocalDetailParams, LocalLut3DRef, LocalPointColor, LocalProGradingRecord,
};
use pm_render_contract::{
    CustomMaskComponent, CustomMaskDocument, CustomMaskGeometry, CustomMaskOperation,
    CustomMaskSlot, RasterMaskOrigin, LOCAL_ADJUSTMENT_AI_RECORDS,
};
use pm_sdk::{Backend, PreviewOptions, Recipe, SdkConfig, Session};

const PREVIEW_EDGE: u32 = 1024;

fn save_rgba_jpg(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let img = RgbaImage::from_raw(w, h, rgba.to_vec()).context("invalid RGBA frame")?;
    image::DynamicImage::ImageRgba8(img).to_rgb8().save(path)?;
    Ok(())
}

fn save_rgba_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let img = RgbaImage::from_raw(w, h, rgba.to_vec()).context("invalid RGBA frame")?;
    image::DynamicImage::ImageRgba8(img).to_rgb8().save(path)?;
    Ok(())
}

fn save_gray_png(path: &Path, w: u32, h: u32, gray: &[u8]) -> Result<()> {
    let img = image::GrayImage::from_raw(w, h, gray.to_vec()).context("invalid gray buffer")?;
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

fn make_left_half_mask_doc(slot_index: usize) -> CustomMaskDocument {
    // Clean vertical linear gradient with sharp band at x=0.46..0.54 so left (x < 0.38) is alpha=1
    // and right (x > 0.62) is strictly alpha=0.
    let mut doc = CustomMaskDocument::default();
    doc.slots[slot_index] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: true,
        components: vec![CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Linear {
                start: [0.46, 0.5],
                end: [0.54, 0.5],
                feather: 0.0,
                density: 1.0,
            },
        }],
    };
    doc
}

fn make_raster_mask_doc(
    slot_index: usize,
    plane_id: u16,
    origin: RasterMaskOrigin,
) -> CustomMaskDocument {
    let mut doc = CustomMaskDocument::default();
    doc.slots[slot_index] = CustomMaskSlot {
        visible: true,
        invert: false,
        amount: 1.0,
        semantic_intact: true,
        components: vec![CustomMaskComponent {
            operation: CustomMaskOperation::Add,
            geometry: CustomMaskGeometry::Raster {
                plane_id,
                feather: 0.0,
                density: 1.0,
                semantic_origin: Some(origin),
            },
        }],
    };
    doc
}

fn apply_doc(session: &mut Session, doc: &CustomMaskDocument) -> Result<()> {
    session.apply_custom_masks(&serde_json::to_string(doc)?, None)?;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct RegionDelta {
    inside_mean_abs: f64,
    inside_p99: f64,
    inside_max: u8,
    outside_mean_abs: f64,
    outside_max: u8,
}

/// Measure pixel deltas inside (`x < 0.38`) vs strictly outside (`x > 0.62`) of the left-half linear mask.
fn measure_half_split_delta(w: u32, h: u32, base: &[u8], out: &[u8]) -> RegionDelta {
    let mut in_deltas = Vec::new();
    let mut in_sum = 0.0_f64;
    let mut in_max = 0u8;
    let mut out_sum = 0.0_f64;
    let mut out_cnt = 0.0_f64;
    let mut out_max = 0u8;

    let x_in_end = ((w as f32 * 0.38) as u32).max(1);
    let x_out_start = ((w as f32 * 0.62) as u32).min(w.saturating_sub(1));

    for y in 4..h.saturating_sub(4) {
        for x in 4..w.saturating_sub(4) {
            let off = ((y * w + x) * 4) as usize;
            let dr = base[off].abs_diff(out[off]);
            let dg = base[off + 1].abs_diff(out[off + 1]);
            let db = base[off + 2].abs_diff(out[off + 2]);
            let m = dr.max(dg).max(db);
            let avg = (f64::from(dr) + f64::from(dg) + f64::from(db)) / 3.0;
            if x < x_in_end {
                in_deltas.push(m);
                in_sum += avg;
                in_max = in_max.max(m);
            } else if x > x_out_start {
                out_sum += avg;
                out_cnt += 1.0;
                out_max = out_max.max(m);
            }
        }
    }
    in_deltas.sort_unstable();
    let p99 = if in_deltas.is_empty() {
        0.0
    } else {
        f64::from(in_deltas[(in_deltas.len() * 99) / 100])
    };
    RegionDelta {
        inside_mean_abs: if in_deltas.is_empty() {
            0.0
        } else {
            in_sum / in_deltas.len() as f64
        },
        inside_p99: p99,
        inside_max: in_max,
        outside_mean_abs: if out_cnt > 0.0 { out_sum / out_cnt } else { 0.0 },
        outside_max: out_max,
    }
}

fn measure_alpha_mask_delta(
    w: u32,
    h: u32,
    base: &[u8],
    out: &[u8],
    mw: u32,
    mh: u32,
    alpha: &[u8],
) -> RegionDelta {
    let mut in_deltas = Vec::new();
    let mut in_sum = 0.0_f64;
    let mut in_max = 0u8;
    let mut out_sum = 0.0_f64;
    let mut out_cnt = 0.0_f64;
    let mut out_max = 0u8;

    for y in 2..h.saturating_sub(2) {
        let my = ((y as u64 * mh as u64) / h.max(1) as u64).min(mh.saturating_sub(1) as u64) as usize;
        for x in 2..w.saturating_sub(2) {
            let mx = ((x as u64 * mw as u64) / w.max(1) as u64).min(mw.saturating_sub(1) as u64) as usize;
            let a = alpha[my * mw as usize + mx];
            let off = ((y * w + x) * 4) as usize;
            let dr = base[off].abs_diff(out[off]);
            let dg = base[off + 1].abs_diff(out[off + 1]);
            let db = base[off + 2].abs_diff(out[off + 2]);
            let m = dr.max(dg).max(db);
            let avg = (f64::from(dr) + f64::from(dg) + f64::from(db)) / 3.0;
            if a >= 200 {
                in_deltas.push(m);
                in_sum += avg;
                in_max = in_max.max(m);
            } else if a == 0 {
                out_sum += avg;
                out_cnt += 1.0;
                out_max = out_max.max(m);
            }
        }
    }
    in_deltas.sort_unstable();
    let p99 = if in_deltas.is_empty() {
        0.0
    } else {
        f64::from(in_deltas[(in_deltas.len() * 99) / 100])
    };
    RegionDelta {
        inside_mean_abs: if in_deltas.is_empty() {
            0.0
        } else {
            in_sum / in_deltas.len() as f64
        },
        inside_p99: p99,
        inside_max: in_max,
        outside_mean_abs: if out_cnt > 0.0 { out_sum / out_cnt } else { 0.0 },
        outside_max: out_max,
    }
}

/// Measure mean Laplacian high-frequency energy inside `x in [x0, x1), y in [y0, y1)`.
fn laplacian_energy(w: u32, h: u32, rgba: &[u8], x0: u32, x1: u32, y0: u32, y1: u32) -> f64 {
    let luma = |x: u32, y: u32| -> f64 {
        let off = ((y * w + x) * 4) as usize;
        0.2126 * f64::from(rgba[off]) + 0.7152 * f64::from(rgba[off + 1]) + 0.0722 * f64::from(rgba[off + 2])
    };
    let mut sum = 0.0_f64;
    let mut cnt = 0.0_f64;
    for y in y0.max(1)..y1.min(h.saturating_sub(1)) {
        for x in x0.max(1)..x1.min(w.saturating_sub(1)) {
            let lap = (4.0 * luma(x, y) - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1)).abs();
            sum += lap;
            cnt += 1.0;
        }
    }
    sum / cnt.max(1.0)
}

/// Write a real `.cube` 3D LUT (17^3 Teal-Cool cinematic grade) for file-based Local 3D LUT testing.
fn write_test_cube_lut(path: &Path) -> Result<()> {
    let n = 17usize;
    let mut s = String::from("TITLE \"Local Pro Teal Cinema\"\nLUT_3D_SIZE 17\nDOMAIN_MIN 0.0 0.0 0.0\nDOMAIN_MAX 1.0 1.0 1.0\n");
    for bi in 0..n {
        let b = bi as f32 / (n - 1) as f32;
        for gi in 0..n {
            let g = gi as f32 / (n - 1) as f32;
            for ri in 0..n {
                let r = ri as f32 / (n - 1) as f32;
                let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let sh = (1.0 - y).powi(2);
                let hi = y.powi(2);
                let nr = (r - 0.14 * sh + 0.12 * hi).clamp(0.0, 1.0);
                let ng = (g + 0.05 * sh + 0.04 * hi).clamp(0.0, 1.0);
                let nb = (b + 0.18 * sh - 0.12 * hi).clamp(0.0, 1.0);
                s.push_str(&format!("{nr:.6} {ng:.6} {nb:.6}\n"));
            }
        }
    }
    fs::write(path, s)?;
    Ok(())
}

/// Generate a realistic synthetic high-ISO noisy shadow + crisp step-edge test image (768x512)
/// so bilateral luma/chroma denoise can be verified quantitatively (noise drop + edge preservation).
fn write_noise_stress_png(path: &Path) -> Result<()> {
    let (w, h) = (768u32, 512u32);
    let mut img = RgbImage::new(w, h);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_f = || -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    };
    for y in 0..h {
        for x in 0..w {
            // Left and right halves are symmetric copies with flat dark background + sharp bright bars.
            let lx = if x < w / 2 { x } else { x - w / 2 };
            let in_bar = (lx >= 150 && lx <= 230 && y >= 96 && y <= 416)
                || (lx >= 70 && lx <= 310 && y >= 220 && y <= 290);
            let base = if in_bar {
                [192.0_f32, 168.0, 146.0]
            } else {
                [58.0_f32, 62.0, 72.0]
            };
            let n_luma = (next_f() + next_f()) * 11.0;
            let n_r = (next_f() + next_f()) * 14.0;
            let n_g = (next_f() + next_f()) * 6.0;
            let n_b = (next_f() + next_f()) * 15.0;
            let r = (base[0] + n_luma + n_r).clamp(0.0, 255.0).round() as u8;
            let g = (base[1] + n_luma + n_g).clamp(0.0, 255.0).round() as u8;
            let b = (base[2] + n_luma + n_b).clamp(0.0, 255.0).round() as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    img.save(path)?;
    Ok(())
}

/// Generate a realistic fine-suit pinstripe fabric + false rainbow moire stress image (768x512)
/// so local De-Moire can be verified quantitatively (false chroma drop + pinstripe luma retention).
fn write_moire_stress_png(path: &Path) -> Result<()> {
    let (w, h) = (768u32, 512u32);
    let mut img = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32;
            let fy = y as f32;
            // Fine 2-pixel alternating suit weave (high-frequency luminance pattern).
            let stripe = ((fx * std::f32::consts::PI * 0.95).sin() * 28.0)
                + ((fy * std::f32::consts::PI * 0.85).cos() * 14.0);
            let base_l = 126.0 + stripe;
            // Classic Bayer color moire interference fringes (low-medium frequency rainbow magenta/cyan).
            let phase = fx * 0.14 + fy * 0.08 + (fx * 0.025).sin() * 2.4;
            let chroma_r = phase.sin() * 44.0;
            let chroma_g = (phase + 2.094).sin() * 34.0;
            let chroma_b = (phase + 4.188).sin() * 46.0;
            let r = (base_l + chroma_r).clamp(0.0, 255.0).round() as u8;
            let g = (base_l + chroma_g).clamp(0.0, 255.0).round() as u8;
            let b = (base_l + chroma_b).clamp(0.0, 255.0).round() as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    img.save(path)?;
    Ok(())
}

fn channel_std(w: u32, rgba: &[u8], x0: u32, x1: u32, y0: u32, y1: u32) -> (f64, f64) {
    let mut l_vals = Vec::new();
    let mut c_vals = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let off = ((y * w + x) * 4) as usize;
            let r = f64::from(rgba[off]);
            let g = f64::from(rgba[off + 1]);
            let b = f64::from(rgba[off + 2]);
            let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let rg = r - g;
            let bg = b - g;
            l_vals.push(l);
            c_vals.push((rg * rg + bg * bg).sqrt());
        }
    }
    let std_of = |vals: &[f64]| -> f64 {
        let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len().max(1) as f64;
        var.sqrt()
    };
    let mean_c = c_vals.iter().sum::<f64>() / c_vals.len().max(1) as f64;
    (std_of(&l_vals), mean_c)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 5,
        "Usage: local_pro_grading_verify <out_dir> <portrait_photo> <outdoor_photo> <pet_photo> [scene_pet_seg.onnx]"
    );
    let out_dir = PathBuf::from(&args[1]);
    let portrait_path = PathBuf::from(&args[2]);
    let outdoor_path = PathBuf::from(&args[3]);
    let pet_path = PathBuf::from(&args[4]);
    let scene_model_path = args.get(5).map(PathBuf::from);
    fs::create_dir_all(&out_dir)?;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let models_dir = repo_root.join("models");
    let ort_lib = models_dir.join("onnxruntime-gpu/lib/libonnxruntime.so");
    if ort_lib.is_file() {
        let _ = pm_ai::session::configure_ort_library(&ort_lib);
    }
    let cfg = SdkConfig {
        models_dir: Some(models_dir.clone()),
        retouch_models_dir: Some(models_dir),
        ort_library: ort_lib.is_file().then_some(ort_lib),
        backend: Backend::Auto,
        ..Default::default()
    };
    let mut session = Session::new(cfg)?;
    let custom_rec = LOCAL_ADJUSTMENT_AI_RECORDS as u8; // custom:0 = record 102

    // =========================================================================
    // 1. REAL PORTRAIT PHOTO: Local Point Color + Local 3D LUT + Local Sharpness
    // =========================================================================
    println!("[1/4] Testing Local Point Color, Local 3D LUT & Local Sharpness on {}", portrait_path.display());
    session.open(&portrait_path)?;
    apply_doc(&mut session, &make_left_half_mask_doc(0))?;

    let base_recipe = Recipe::default();
    let (pw, ph, base_rgba) = render_preview(&mut session, &base_recipe)?;
    save_rgba_jpg(&out_dir.join("01_portrait_base.jpg"), pw, ph, &base_rgba)?;

    // Sample a real color inside the left half (x=0.22, y=0.50) so Local Point Color targets actual photo pixels.
    let sx = ((pw as f32 * 0.22) as u32).min(pw - 1);
    let sy = ((ph as f32 * 0.50) as u32).min(ph - 1);
    let soff = ((sy * pw + sx) * 4) as usize;
    let sample_srgb = [
        f32::from(base_rgba[soff]) / 255.0,
        f32::from(base_rgba[soff + 1]) / 255.0,
        f32::from(base_rgba[soff + 2]) / 255.0,
    ];
    let mut pc_swatch = LocalPointColor::from_srgb(sample_srgb);
    pc_swatch.hue_shift = 75.0;
    pc_swatch.sat_shift = 60.0;
    pc_swatch.lum_shift = -12.0;
    pc_swatch.range = 70.0;

    let mut pc_recipe = Recipe::default();
    pc_recipe.local_pro_grading.insert(
        custom_rec,
        LocalProGradingRecord {
            point_colors: vec![pc_swatch],
            ..Default::default()
        },
    );
    let (_, _, pc_rgba) = render_preview(&mut session, &pc_recipe)?;
    save_rgba_jpg(&out_dir.join("02_local_point_color.jpg"), pw, ph, &pc_rgba)?;
    let pc_delta = measure_half_split_delta(pw, ph, &base_rgba, &pc_rgba);
    println!("  Local Point Color: {pc_delta:?}");
    ensure!(
        pc_delta.inside_p99 >= 12.0 && pc_delta.outside_max == 0,
        "Local Point Color gate failed: {pc_delta:?}"
    );

    // Local 3D LUT (built-in golden_hour preset at strength=0.85)
    let mut lut_builtin_recipe = Recipe::default();
    lut_builtin_recipe.local_pro_grading.insert(
        custom_rec,
        LocalProGradingRecord {
            lut_3d: LocalLut3DRef {
                path: Some("builtin:golden_hour".into()),
                strength: 0.85,
            },
            ..Default::default()
        },
    );
    let (_, _, lut_builtin_rgba) = render_preview(&mut session, &lut_builtin_recipe)?;
    save_rgba_jpg(&out_dir.join("03_local_lut_builtin.jpg"), pw, ph, &lut_builtin_rgba)?;
    let lut_builtin_delta = measure_half_split_delta(pw, ph, &base_rgba, &lut_builtin_rgba);
    println!("  Local 3D LUT (builtin:golden_hour): {lut_builtin_delta:?}");
    ensure!(
        lut_builtin_delta.inside_mean_abs >= 1.2
            && lut_builtin_delta.inside_p99 >= 10.0
            && lut_builtin_delta.outside_max == 0,
        "Local 3D LUT builtin gate failed: {lut_builtin_delta:?}"
    );

    // Local 3D LUT (real .cube file from disk at strength=0.90)
    let cube_path = out_dir.join("custom_teal_cinema.cube");
    write_test_cube_lut(&cube_path)?;
    let mut lut_file_recipe = Recipe::default();
    lut_file_recipe.local_pro_grading.insert(
        custom_rec,
        LocalProGradingRecord {
            lut_3d: LocalLut3DRef {
                path: Some(cube_path.to_string_lossy().into_owned()),
                strength: 0.90,
            },
            ..Default::default()
        },
    );
    let (_, _, lut_file_rgba) = render_preview(&mut session, &lut_file_recipe)?;
    save_rgba_jpg(&out_dir.join("04_local_lut_cube_file.jpg"), pw, ph, &lut_file_rgba)?;
    let lut_file_delta = measure_half_split_delta(pw, ph, &base_rgba, &lut_file_rgba);
    println!("  Local 3D LUT (.cube file): {lut_file_delta:?}");
    ensure!(
        lut_file_delta.inside_mean_abs >= 3.0
            && lut_file_delta.inside_p99 >= 10.0
            && lut_file_delta.outside_max == 0,
        "Local 3D LUT .cube file gate failed: {lut_file_delta:?}"
    );

    // Strength = 0.0 neutrality check
    let mut neutral_lut_recipe = Recipe::default();
    neutral_lut_recipe.local_pro_grading.insert(
        custom_rec,
        LocalProGradingRecord {
            lut_3d: LocalLut3DRef {
                path: Some("builtin:golden_hour".into()),
                strength: 0.0,
            },
            ..Default::default()
        },
    );
    let (_, _, neutral_rgba) = render_preview(&mut session, &neutral_lut_recipe)?;
    let neutral_delta = measure_half_split_delta(pw, ph, &base_rgba, &neutral_rgba);
    println!("  Local 3D LUT neutrality (strength=0): {neutral_delta:?}");
    ensure!(
        neutral_delta.inside_max == 0 && neutral_delta.outside_max == 0,
        "Neutrality gate failed: {neutral_delta:?}"
    );

    // Local Sharpness (edge-masked unsharp mask)
    let mut sharp_recipe = Recipe::default();
    sharp_recipe.local_pro_grading.insert(
        custom_rec,
        LocalProGradingRecord {
            detail: LocalDetailParams {
                sharpness: 85.0,
                sharpness_radius: 1.5,
                sharpness_masking: 15.0,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let (_, _, sharp_rgba) = render_preview(&mut session, &sharp_recipe)?;
    save_rgba_jpg(&out_dir.join("05_local_sharpness.jpg"), pw, ph, &sharp_rgba)?;
    let sharp_delta = measure_half_split_delta(pw, ph, &base_rgba, &sharp_rgba);
    let base_lap = laplacian_energy(pw, ph, &base_rgba, 8, (pw as f32 * 0.38) as u32, 8, ph - 8);
    let sharp_lap = laplacian_energy(pw, ph, &sharp_rgba, 8, (pw as f32 * 0.38) as u32, 8, ph - 8);
    let lap_gain_pct = (sharp_lap / base_lap.max(1e-6) - 1.0) * 100.0;
    println!("  Local Sharpness: {sharp_delta:?}, lap_energy={base_lap:.2} -> {sharp_lap:.2} (+{lap_gain_pct:.1}%)");
    ensure!(
        lap_gain_pct >= 12.0 && sharp_delta.outside_max == 0,
        "Local Sharpness gate failed: gain={lap_gain_pct:.1}%, delta={sharp_delta:?}"
    );

    // =========================================================================
    // 2. LOCAL BILATERAL LUMA & CHROMA DENOISE STRESS TEST
    // =========================================================================
    println!("[2/4] Testing Local Luma & Chroma Denoise");
    let noise_png = out_dir.join("06_noise_base.png");
    write_noise_stress_png(&noise_png)?;
    session.open(&noise_png)?;
    apply_doc(&mut session, &make_left_half_mask_doc(0))?;
    let (nw, nh, noise_base) = render_preview(&mut session, &Recipe::default())?;
    let mut denoise_recipe = Recipe::default();
    denoise_recipe.local_pro_grading.insert(
        custom_rec,
        LocalProGradingRecord {
            detail: LocalDetailParams {
                denoise_luma: 85.0,
                denoise_chroma: 90.0,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let (_, _, denoise_out) = render_preview(&mut session, &denoise_recipe)?;
    save_rgba_png(&out_dir.join("07_local_denoise.png"), nw, nh, &denoise_out)?;
    let denoise_delta = measure_half_split_delta(nw, nh, &noise_base, &denoise_out);
    // Measure noise std in flat shadow corner (x=16..120, y=16..180) inside left mask.
    let (base_l_std, base_c_mag) = channel_std(nw, &noise_base, 16, 120, 16, 180);
    let (dn_l_std, dn_c_mag) = channel_std(nw, &denoise_out, 16, 120, 16, 180);
    let luma_drop_pct = (1.0 - dn_l_std / base_l_std.max(1e-6)) * 100.0;
    let chroma_drop_pct = (1.0 - dn_c_mag / base_c_mag.max(1e-6)) * 100.0;
    println!(
        "  Local Denoise: luma_std={base_l_std:.2}->{dn_l_std:.2} (-{luma_drop_pct:.1}%), chroma={base_c_mag:.2}->{dn_c_mag:.2} (-{chroma_drop_pct:.1}%), outside_max={}",
        denoise_delta.outside_max
    );
    ensure!(
        luma_drop_pct >= 35.0 && chroma_drop_pct >= 30.0 && denoise_delta.outside_max == 0,
        "Local Denoise gate failed"
    );

    // =========================================================================
    // 3. LOCAL DE-MOIRE FABRIC STRESS TEST
    // =========================================================================
    println!("[3/4] Testing Local De-Moire");
    let moire_png = out_dir.join("08_moire_base.png");
    write_moire_stress_png(&moire_png)?;
    session.open(&moire_png)?;
    apply_doc(&mut session, &make_left_half_mask_doc(0))?;
    let (mw, mh, moire_base) = render_preview(&mut session, &Recipe::default())?;
    let mut moire_recipe = Recipe::default();
    moire_recipe.local_pro_grading.insert(
        custom_rec,
        LocalProGradingRecord {
            detail: LocalDetailParams {
                moire: 95.0,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let (_, _, moire_out) = render_preview(&mut session, &moire_recipe)?;
    save_rgba_png(&out_dir.join("09_local_demoire.png"), mw, mh, &moire_out)?;
    let moire_delta = measure_half_split_delta(mw, mh, &moire_base, &moire_out);
    let (m_base_l, m_base_c) = channel_std(mw, &moire_base, 20, 260, 20, 480);
    let (m_out_l, m_out_c) = channel_std(mw, &moire_out, 20, 260, 20, 480);
    let moire_chroma_drop = (1.0 - m_out_c / m_base_c.max(1e-6)) * 100.0;
    let moire_luma_keep = m_out_l / m_base_l.max(1e-6);
    println!(
        "  Local De-Moire: chroma={m_base_c:.2}->{m_out_c:.2} (-{moire_chroma_drop:.1}%), luma_keep={moire_luma_keep:.2}, outside_max={}",
        moire_delta.outside_max
    );
    ensure!(
        moire_chroma_drop >= 40.0 && moire_luma_keep >= 0.65 && moire_delta.outside_max == 0,
        "Local De-Moire gate failed"
    );

    // =========================================================================
    // 4. RUST SceneSegmenter + Guided Filter + Local Grading E2E
    // =========================================================================
    let mut scene_json = serde_json::Value::Null;
    if let Some(model_path) = scene_model_path.filter(|p| p.is_file()) {
        println!("[4/4] Testing Rust SceneSegmenter (CPU 6T) + Guided Filter + Local Grading");
        // Stage checkpoints under the filename required by the loader.
        let model_for_rust = if model_path.file_name().and_then(|s| s.to_str()) == Some("scene_pet_seg.onnx") {
            model_path.clone()
        } else {
            let link = out_dir.join("scene_pet_seg.onnx");
            let _ = fs::remove_file(&link);
            #[cfg(unix)]
            std::os::unix::fs::symlink(fs::canonicalize(&model_path)?, &link)?;
            #[cfg(not(unix))]
            fs::copy(&model_path, &link)?;
            link
        };
        let mut seg = SceneSegmenter::new_cpu(model_for_rust.to_str().context("non-UTF8 path")?)?;

        // 4a. Pet photo: extract Dog/Cat mask -> apply golden_hour 3D LUT strictly on pet
        let pet_rgb = image::open(&pet_path)?.to_rgb8();
        let _ = seg.segment(&pet_rgb)?; // warmup
        let mut times_ms = Vec::new();
        let mut pet_out = None;
        for _ in 0..8 {
            let t0 = Instant::now();
            let o = seg.segment(&pet_rgb)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            pet_out = Some(o);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let cpu_p50_ms = times_ms[times_ms.len() / 2];
        let pet_out = pet_out.unwrap();
        let pet_classes = pet_out.detected_classes(0.01);
        println!("  Rust SceneSegmenter 6T CPU p50={cpu_p50_ms:.2} ms | pet classes={pet_classes:?}");
        let pet_mask = pet_out.classes_mask_refined(
            &pet_rgb,
            &SceneClass::PETS,
            DEFAULT_GUIDED_RADIUS,
            DEFAULT_GUIDED_EPS,
        );
        save_gray_png(&out_dir.join("10_pet_scene_mask.png"), pet_mask.width(), pet_mask.height(), pet_mask.as_raw())?;

        session.open(&pet_path)?;
        let plane_id = session.register_custom_raster_mask(
            pet_mask.width(),
            pet_mask.height(),
            pet_mask.as_raw().clone(),
            Some(RasterMaskOrigin::SmartObject),
        )?;
        apply_doc(&mut session, &make_raster_mask_doc(0, plane_id, RasterMaskOrigin::SmartObject))?;
        let (ptw, pth, pet_base) = render_preview(&mut session, &Recipe::default())?;
        save_rgba_jpg(&out_dir.join("11_pet_base.jpg"), ptw, pth, &pet_base)?;
        let mut pet_grade = Recipe::default();
        pet_grade.local_pro_grading.insert(
            custom_rec,
            LocalProGradingRecord {
                lut_3d: LocalLut3DRef {
                    path: Some("builtin:golden_hour".into()),
                    strength: 0.85,
                },
                detail: LocalDetailParams {
                    sharpness: 60.0,
                    sharpness_radius: 1.2,
                    sharpness_masking: 20.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let (_, _, pet_graded) = render_preview(&mut session, &pet_grade)?;
        save_rgba_jpg(&out_dir.join("12_pet_graded.jpg"), ptw, pth, &pet_graded)?;
        let pet_delta = measure_alpha_mask_delta(
            ptw, pth, &pet_base, &pet_graded, pet_mask.width(), pet_mask.height(), pet_mask.as_raw(),
        );
        println!("  Pet SceneSeg + Local Grade: {pet_delta:?}");

        // 4b. Outdoor photo: extract Vegetation + Sky masks -> apply rich_foliage LUT on vegetation
        let out_rgb = image::open(&outdoor_path)?.to_rgb8();
        let scene_out = seg.segment(&out_rgb)?;
        let outdoor_classes = scene_out.detected_classes(0.01);
        println!("  Outdoor detected classes={outdoor_classes:?}");
        let top_class = outdoor_classes
            .first()
            .map(|(c, _)| *c)
            .unwrap_or(SceneClass::Vegetation);
        let veg_mask = scene_out.class_mask_refined(
            &out_rgb,
            top_class,
            DEFAULT_GUIDED_RADIUS,
            DEFAULT_GUIDED_EPS,
        );
        save_gray_png(&out_dir.join("13_outdoor_scene_mask.png"), veg_mask.width(), veg_mask.height(), veg_mask.as_raw())?;
        session.open(&outdoor_path)?;
        let out_plane = session.register_custom_raster_mask(
            veg_mask.width(),
            veg_mask.height(),
            veg_mask.as_raw().clone(),
            Some(RasterMaskOrigin::SmartObject),
        )?;
        apply_doc(&mut session, &make_raster_mask_doc(0, out_plane, RasterMaskOrigin::SmartObject))?;
        let (ow, oh, out_base) = render_preview(&mut session, &Recipe::default())?;
        save_rgba_jpg(&out_dir.join("14_outdoor_base.jpg"), ow, oh, &out_base)?;
        let mut out_grade = Recipe::default();
        out_grade.local_pro_grading.insert(
            custom_rec,
            LocalProGradingRecord {
                lut_3d: LocalLut3DRef {
                    path: Some("builtin:rich_foliage".into()),
                    strength: 0.90,
                },
                ..Default::default()
            },
        );
        let (_, _, out_graded) = render_preview(&mut session, &out_grade)?;
        save_rgba_jpg(&out_dir.join("15_outdoor_graded.jpg"), ow, oh, &out_graded)?;
        let out_delta = measure_alpha_mask_delta(
            ow, oh, &out_base, &out_graded, veg_mask.width(), veg_mask.height(), veg_mask.as_raw(),
        );
        println!("  Outdoor SceneSeg ({top_class:?}) + Local Grade: {out_delta:?}");

        scene_json = serde_json::json!({
            "model": model_path.display().to_string(),
            "rust_cpu_p50_ms": cpu_p50_ms,
            "pet_classes": pet_classes.iter().map(|(c, v)| (c.key(), v)).collect::<Vec<_>>(),
            "pet_inside_mean_abs": pet_delta.inside_mean_abs,
            "pet_outside_max": pet_delta.outside_max,
            "outdoor_classes": outdoor_classes.iter().map(|(c, v)| (c.key(), v)).collect::<Vec<_>>(),
            "outdoor_target_class": top_class.key(),
            "outdoor_inside_mean_abs": out_delta.inside_mean_abs,
            "outdoor_outside_max": out_delta.outside_max,
        });
    }

    let metrics = serde_json::json!({
        "local_point_color": {
            "inside_mean_abs": pc_delta.inside_mean_abs,
            "inside_p99": pc_delta.inside_p99,
            "outside_mean_abs": pc_delta.outside_mean_abs,
            "outside_max": pc_delta.outside_max,
        },
        "local_lut_builtin": {
            "preset": "builtin:golden_hour",
            "inside_mean_abs": lut_builtin_delta.inside_mean_abs,
            "inside_p99": lut_builtin_delta.inside_p99,
            "outside_mean_abs": lut_builtin_delta.outside_mean_abs,
            "outside_max": lut_builtin_delta.outside_max,
        },
        "local_lut_cube_file": {
            "inside_mean_abs": lut_file_delta.inside_mean_abs,
            "inside_p99": lut_file_delta.inside_p99,
            "outside_mean_abs": lut_file_delta.outside_mean_abs,
            "outside_max": lut_file_delta.outside_max,
        },
        "local_lut_neutral": {
            "inside_max": neutral_delta.inside_max,
            "outside_max": neutral_delta.outside_max,
        },
        "local_sharpness": {
            "base_laplacian": base_lap,
            "sharp_laplacian": sharp_lap,
            "lap_gain_pct": lap_gain_pct,
            "outside_max": sharp_delta.outside_max,
        },
        "local_denoise": {
            "luma_std_before": base_l_std,
            "luma_std_after": dn_l_std,
            "luma_drop_pct": luma_drop_pct,
            "chroma_before": base_c_mag,
            "chroma_after": dn_c_mag,
            "chroma_drop_pct": chroma_drop_pct,
            "outside_max": denoise_delta.outside_max,
        },
        "local_demoire": {
            "chroma_before": m_base_c,
            "chroma_after": m_out_c,
            "chroma_drop_pct": moire_chroma_drop,
            "luma_retention": moire_luma_keep,
            "outside_max": moire_delta.outside_max,
        },
        "scene_pet_seg_rust": scene_json,
    });
    fs::write(out_dir.join("metrics.json"), serde_json::to_string_pretty(&metrics)?)?;
    println!("ALL VERIFICATION GATES PASSED -> {}", out_dir.display());
    Ok(())
}
