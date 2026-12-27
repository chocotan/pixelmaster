//! Headless real-GPU SDK verification for Track A:
//! Native Sony `.ARW` SR2 Creative Look Engine + Donor `.ARW` Cross-Camera 3×3 Sensor Bridge.
//!
//! Run:
//!   PIXELMASTER_CAMERA_LOOKS_DIR=ml/qa/sony_creative_look_verify/donor_cfg \
//!     cargo run --release -p pm-sdk --example sony_creative_look_verify

use anyhow::{Context, Result};
use pm_engine::sony_sr2::{
    available_donor_looks, import_donor_arw, parse_sony_sr2, CreativeLookIlluminant, SonyLookCode,
};
use pm_sdk::{PreviewOptions, Recipe, SdkConfig, Session};
use std::path::{Path, PathBuf};

fn save_preview(session: &mut Session, recipe: &Recipe, out: &Path, edge: u32) -> Result<(u32, u32, f64)> {
    let frame = session.render_preview(
        recipe,
        PreviewOptions {
            max_width: edge,
            max_height: edge,
            neutral_compare: false,
        },
    )?;
    let img = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
        .context("preview RGBA buffer mismatch")?;
    image::DynamicImage::ImageRgba8(img)
        .to_rgb8()
        .save(out)
        .with_context(|| format!("failed to save {}", out.display()))?;
    Ok((frame.width, frame.height, frame.gpu_ms))
}

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .context("locate repo root")?
        .to_path_buf();
    let out_dir = root.join("ml/qa/sony_creative_look_verify");
    let renders_dir = out_dir.join("renders");
    let donor_dir = out_dir.join("donor_cfg");
    std::fs::create_dir_all(&renders_dir)?;
    if donor_dir.exists() {
        let _ = std::fs::remove_dir_all(&donor_dir);
    }
    std::fs::create_dir_all(&donor_dir)?;
    // Safety: single-threaded startup before any SDK threads spawn.
    std::env::set_var("PIXELMASTER_CAMERA_LOOKS_DIR", &donor_dir);

    let sony_arw = root.join("example-arw/DSC08947.ARW");
    let canon_cr3 = root.join("example-arw/383A0158.CR3");
    let donor_a7m5 = root.join("ml/build/research_sony_look_bridge/chart/SonyChart.ARW");
    let edge = 1080u32;

    // Extract embedded in-camera JPEG from DSC08947.ARW
    if let Some(jpeg_bytes) = pm_engine::raw::extract_thumb_jpeg(&sony_arw) {
        std::fs::write(renders_dir.join("dsc08947_embedded.jpg"), &jpeg_bytes)?;
    }

    // Parse native SR2 directly for diagnostic reporting
    let sr2_dsc = parse_sony_sr2(&sony_arw)?.context("DSC08947.ARW must contain SR2 tables")?;
    eprintln!(
        "[verify] DSC08947.ARW model={} shot_look={:?} native_looks={} weights={:?}",
        sr2_dsc.camera_model,
        sr2_dsc.shot_look,
        sr2_dsc.looks.len(),
        sr2_dsc.chroma_weights
    );

    let cfg = SdkConfig::default();
    let mut session = Session::new(cfg)?;
    let info_sony = session.open(&sony_arw)?;
    eprintln!(
        "[verify] Opened Sony {} {}x{} sony_sr2={:?}",
        info_sony.camera_model, info_sony.width, info_sony.height, info_sony.sony_sr2
    );

    let mut records = Vec::new();

    // Baseline (Creative Look OFF)
    let base_recipe = Recipe::default();
    let (w, h, ms) = save_preview(
        &mut session,
        &base_recipe,
        &renders_dir.join("dsc08947_baseline.png"),
        edge,
    )?;
    records.push(serde_json::json!({
        "photo": "DSC08947.ARW", "name": "baseline", "look": "OFF",
        "width": w, "height": h, "gpu_ms": ms,
    }));

    // Test 1 & Test 2A: All 10 native looks on DSC08947.ARW
    for cal in &sr2_dsc.looks {
        let mut r = Recipe::default();
        r.params.creative_look_id = cal.code.id() as f32;
        r.params.creative_look_strength = 100.0;
        r.params.creative_look_illuminant = CreativeLookIlluminant::Auto.as_f32();
        let fname = format!("dsc08947_native_{}.png", cal.code.code());
        let (w, h, ms) = save_preview(&mut session, &r, &renders_dir.join(&fname), edge)?;
        eprintln!("[verify] DSC08947 native {:3} -> {} ({w}x{h}, {ms:.2} ms)", cal.code.code(), fname);
        records.push(serde_json::json!({
            "photo": "DSC08947.ARW", "name": format!("native_{}", cal.code.code()),
            "look": cal.code.code(), "source": "InCamera", "illuminant": "Auto",
            "strength": 100.0, "width": w, "height": h, "gpu_ms": ms,
        }));
    }

    // Strength 50% linearity check on VV2 + Live RAW sliders check (VV2 + Exposure +0.5 + Highlights -40)
    {
        let mut r50 = Recipe::default();
        r50.params.creative_look_id = SonyLookCode::Vv2.id() as f32;
        r50.params.creative_look_strength = 50.0;
        let (w, h, ms) = save_preview(
            &mut session,
            &r50,
            &renders_dir.join("dsc08947_native_VV2_str50.png"),
            edge,
        )?;
        records.push(serde_json::json!({
            "photo": "DSC08947.ARW", "name": "native_VV2_str50", "look": "VV2",
            "strength": 50.0, "width": w, "height": h, "gpu_ms": ms,
        }));

        let mut r_live = Recipe::default();
        r_live.params.creative_look_id = SonyLookCode::Vv2.id() as f32;
        r_live.params.creative_look_strength = 100.0;
        r_live.params.exposure = 0.50;
        r_live.params.highlights = -40.0;
        r_live.params.shadows = 35.0;
        let (w, h, ms) = save_preview(
            &mut session,
            &r_live,
            &renders_dir.join("dsc08947_native_VV2_live_sliders.png"),
            edge,
        )?;
        records.push(serde_json::json!({
            "photo": "DSC08947.ARW", "name": "native_VV2_live_sliders", "look": "VV2",
            "strength": 100.0, "exposure": 0.5, "highlights": -40.0, "shadows": 35.0,
            "width": w, "height": h, "gpu_ms": ms,
        }));
    }

    // Test 2B: All 4 Illuminant modes on FL (strongest chroma delta across Daylight/Warm/Fluorescent)
    for illum in CreativeLookIlluminant::ALL {
        let mut r = Recipe::default();
        r.params.creative_look_id = SonyLookCode::Fl.id() as f32;
        r.params.creative_look_strength = 100.0;
        r.params.creative_look_illuminant = illum.as_f32();
        let fname = format!("dsc08947_FL_illum_{:?}.png", illum);
        let (w, h, ms) = save_preview(&mut session, &r, &renders_dir.join(&fname), edge)?;
        eprintln!("[verify] DSC08947 FL {:?} -> {} ({ms:.2} ms)", illum, fname);
        records.push(serde_json::json!({
            "photo": "DSC08947.ARW", "name": format!("FL_{:?}", illum),
            "look": "FL", "illuminant": format!("{:?}", illum),
            "width": w, "height": h, "gpu_ms": ms,
        }));
    }

    // Test 3A: Import real ILCE-7M5 donor ARW (containing genuine FL2 & FL3!) into isolated donor_cfg
    let donor_summary = if donor_a7m5.is_file() {
        import_donor_arw(&donor_a7m5)?
    } else {
        import_donor_arw(&sony_arw)?
    };
    eprintln!(
        "[verify] Imported donor {} ({} looks: {:?})",
        donor_summary.camera_model,
        donor_summary.looks.len(),
        donor_summary.looks
    );
    let avail_donors: Vec<String> = available_donor_looks()
        .into_iter()
        .map(|d| format!("{}({})", d.code.code(), d.donor_model))
        .collect();
    eprintln!("[verify] Donor library available: {:?}", avail_donors);

    // Apply donor-bridged FL2 and FL3 onto DSC08947.ARW (A7C2, which lacks FL2/FL3 natively!)
    for code in [SonyLookCode::Fl2, SonyLookCode::Fl3] {
        if donor_summary.looks.iter().any(|l| l == code.code()) {
            let mut r = Recipe::default();
            r.params.creative_look_id = code.id() as f32;
            r.params.creative_look_strength = 100.0;
            let fname = format!("dsc08947_donor_{}.png", code.code());
            let (w, h, ms) = save_preview(&mut session, &r, &renders_dir.join(&fname), edge)?;
            eprintln!("[verify] DSC08947 donor-bridged {} -> {} ({ms:.2} ms)", code.code(), fname);
            records.push(serde_json::json!({
                "photo": "DSC08947.ARW", "name": format!("donor_{}", code.code()),
                "look": code.code(), "source": "Bridged",
                "donor_model": donor_summary.camera_model,
                "width": w, "height": h, "gpu_ms": ms,
            }));
        }
    }

    // Test 3B: Open Canon 383A0158.CR3 and apply donor-bridged looks via 3×3 sensor bridge!
    let info_canon = session.open(&canon_cr3)?;
    eprintln!(
        "[verify] Opened Canon {} {}x{} sony_sr2={:?}",
        info_canon.camera_model, info_canon.width, info_canon.height, info_canon.sony_sr2
    );
    let (cw, ch, cms) = save_preview(
        &mut session,
        &Recipe::default(),
        &renders_dir.join("canon_baseline.png"),
        edge,
    )?;
    records.push(serde_json::json!({
        "photo": "383A0158.CR3", "name": "baseline", "look": "OFF",
        "width": cw, "height": ch, "gpu_ms": cms,
    }));

    for code in [
        SonyLookCode::St,
        SonyLookCode::Pt,
        SonyLookCode::Vv2,
        SonyLookCode::Fl,
        SonyLookCode::Fl2,
        SonyLookCode::Fl3,
        SonyLookCode::In,
        SonyLookCode::Sh,
        SonyLookCode::Bw,
        SonyLookCode::Se,
    ] {
        if !donor_summary.looks.iter().any(|l| l == code.code()) {
            continue;
        }
        let mut r = Recipe::default();
        r.params.creative_look_id = code.id() as f32;
        r.params.creative_look_strength = 100.0;
        let fname = format!("canon_donor_{}.png", code.code());
        let (w, h, ms) = save_preview(&mut session, &r, &renders_dir.join(&fname), edge)?;
        eprintln!("[verify] Canon CR3 donor-bridged {:3} -> {} ({ms:.2} ms)", code.code(), fname);
        records.push(serde_json::json!({
            "photo": "383A0158.CR3", "name": format!("donor_{}", code.code()),
            "look": code.code(), "source": "Bridged",
            "donor_model": donor_summary.camera_model,
            "width": w, "height": h, "gpu_ms": ms,
        }));
    }

    session.close();

    let meta = serde_json::json!({
        "sony_photo": {
            "path": sony_arw.display().to_string(),
            "camera_model": info_sony.camera_model,
            "width": info_sony.width,
            "height": info_sony.height,
            "as_shot_wb": info_sony.as_shot_wb,
            "exposure_bias": info_sony.exposure_bias,
            "sony_sr2": info_sony.sony_sr2,
            "sr2_chroma_weights": sr2_dsc.chroma_weights,
        },
        "canon_photo": {
            "path": canon_cr3.display().to_string(),
            "camera_model": info_canon.camera_model,
            "width": info_canon.width,
            "height": info_canon.height,
            "as_shot_wb": info_canon.as_shot_wb,
            "exposure_bias": info_canon.exposure_bias,
            "sony_sr2": info_canon.sony_sr2,
        },
        "donor_imported": donor_summary,
        "runs": records,
    });
    std::fs::write(
        out_dir.join("sdk_runs.json"),
        serde_json::to_vec_pretty(&meta)?,
    )?;
    eprintln!("[verify] Done! Wrote {}", out_dir.join("sdk_runs.json").display());
    Ok(())
}
