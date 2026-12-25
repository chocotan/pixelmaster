//! Crown (`hair_crown` / `hair_crown_top`) evaluation dump used by `ml/eval/hair_crown`.
//!
//! `cargo run --release -p pm-sdk --example crown_field -- MODELS_DIR OUT_DIR TAG:hair_crown=V[,hair_crown_top=V] ... -- IMAGE...`
//!
//! Per image it runs the native analysis once (CPU when `PM_AI_CPU=1`), then for every parameter
//! set builds the production dense warp field (`field_<tag>.f32`, little-endian interleaved
//! `(dx, dy)` in source pixels) and the SDK live-preview relative grid
//! (`sdkgrid_<tag>.f32`, from `compute_warp_grid_for_analysis`), plus semantic planes and
//! `meta.json`, under `OUT_DIR/<stem>/`.
use anyhow::{bail, Context, Result};
use pm_ai::analysis_cache::{self, AnalysisCacheKey};
use pm_ai::analysis_models::{AnalysisModel, AnalysisModelKind, AnalysisModelProvider};
use pm_ai::analyzer::{AnalysisScope, NativePhotoAnalyzer};
use pm_ai::warp::{build_dense_warp_field, LiquifyParams};
use pm_engine::AdjustParams;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

struct BatchModels {
    root: std::path::PathBuf,
    sessions: Mutex<std::collections::BTreeMap<u8, Arc<Mutex<AnalysisModel>>>>,
}

impl AnalysisModelProvider for BatchModels {
    fn with_model(
        &self,
        kind: AnalysisModelKind,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<()> {
        let mut sessions = self.sessions.lock().unwrap();
        let model = match sessions.entry(kind as u8) {
            std::collections::btree_map::Entry::Occupied(e) => e.get().clone(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let Some(path) = kind.resolve(&self.root)? else {
                    return Ok(());
                };
                let ep = kind.providers(false)[0];
                e.insert(Arc::new(Mutex::new(kind.load(&path, ep)?))).clone()
            }
        };
        drop(sessions);
        let mut session = model.lock().unwrap();
        run(&mut session)
    }
}

const PLANES: [(usize, &str); 14] = [
    (0, "person"),
    (1, "clothes"),
    (3, "face_skin"),
    (5, "hair"),
    (6, "brows"),
    (7, "eyes"),
    (8, "lips"),
    (9, "teeth"),
    (10, "all_mouth"),
    (11, "background"),
    (12, "all_face"),
    (14, "oral_cavity"),
    (15, "eye_white"),
    (16, "iris"),
];

fn parse_set(spec: &str) -> Result<(String, LiquifyParams, AdjustParams)> {
    let (tag, rest) = spec.split_once(':').context("set must be TAG:key=value,...")?;
    let mut p = LiquifyParams::default();
    let mut a = AdjustParams::default();
    for kv in rest.split(',').filter(|s| !s.is_empty()) {
        let (key, value) = kv.split_once('=').context("key=value expected")?;
        let v: f32 = value.parse()?;
        match key {
            "hair_crown" => {
                p.hair_crown = v;
                a.hair_crown = v;
            }
            "hair_crown_top" => {
                p.hair_crown_top = v;
                a.hair_crown_top = v;
            }
            "hairline" => {
                p.hairline = v;
                a.hairline = v;
            }
            "hair_volume" => {
                p.hair_volume = v;
                a.hair_volume = v;
            }
            "hair_volume_left" => {
                p.hair_volume_left = v;
                a.hair_volume_left = v;
            }
            "hair_volume_right" => {
                p.hair_volume_right = v;
                a.hair_volume_right = v;
            }
            _ => bail!("unsupported key {key}"),
        }
    }
    Ok((tag.to_string(), p, a))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let split = args.iter().position(|a| a == "--").context("missing `--` before images")?;
    anyhow::ensure!(split >= 3, "usage: crown_field MODELS OUT SET... -- IMAGE...");
    let models = &args[0];
    let models_path = Path::new(models);
    let analysis_cache_dir = std::env::var_os("PM_CROWN_ANALYSIS_CACHE").map(PathBuf::from);
    let out_root = PathBuf::from(&args[1]);
    let sets = args[2..split].iter().map(|s| parse_set(s)).collect::<Result<Vec<_>>>()?;
    let images = &args[split + 1..];
    let mut analyzer = NativePhotoAnalyzer::with_provider(
        models,
        Arc::new(BatchModels { root: models.into(), sessions: Mutex::default() }),
    );
    for image in images {
        let path = Path::new(image);
        let out = out_root.join(path.file_stem().context("image stem")?);
        if out.join("meta.json").exists() {
            eprintln!("[crown_field] skip {image} (done)");
            continue;
        }
        if let Err(e) = dump_one(&mut analyzer, models_path, analysis_cache_dir.as_deref(), path, &out, &sets) {
            eprintln!("[crown_field] FAILED {image}: {e:#}");
        }
    }
    Ok(())
}

fn dump_one(
    analyzer: &mut NativePhotoAnalyzer,
    models_dir: &Path,
    analysis_cache_dir: Option<&Path>,
    path: &Path,
    out: &Path,
    sets: &[(String, LiquifyParams, AdjustParams)],
) -> Result<()> {
    let started = std::time::Instant::now();
    let cache_key = analysis_cache_dir
        .and_then(|_| AnalysisCacheKey::for_photo_with_scope(path, models_dir, AnalysisScope::Base));
    let (analysis, from_cache) = if let (Some(dir), Some(key)) = (analysis_cache_dir, cache_key.as_ref()) {
        if let Some(cached) = analysis_cache::read_in(key, dir) {
            (cached, true)
        } else {
            let decoded = pm_engine::decode_file(path)?;
            let fresh = analyzer.analyze_with_scope(&decoded, AnalysisScope::Base)?;
            analysis_cache::write_in(key, &fresh, dir);
            (fresh, false)
        }
    } else {
        let decoded = pm_engine::decode_file(path)?;
        (analyzer.analyze_with_scope(&decoded, AnalysisScope::Base)?, false)
    };
    let analysis_ms = started.elapsed().as_millis();
    std::fs::create_dir_all(out)?;
    if let Some(bank) = analysis.bank() {
        let width = analysis.proxy_width as usize;
        for (semantic, name) in PLANES {
            let mut plane = vec![0u8; width * analysis.proxy_height as usize];
            if semantic == pm_ai::body_parser::LocalToneSemantic::Background as usize {
                for (pixel, dst) in plane.iter_mut().enumerate() {
                    *dst = bank.background(pixel);
                }
            } else {
                for slot in 0..bank.slots() {
                    let [x0, y0, x1, y1] = bank.rect(slot);
                    for y in y0..y1 {
                        for pixel in y * width + x0..y * width + x1 {
                            plane[pixel] = plane[pixel].max(bank.slot(pixel, slot)[semantic]);
                        }
                    }
                }
            }
            image::save_buffer(
                out.join(format!("{name}.png")),
                &plane,
                analysis.proxy_width,
                analysis.proxy_height,
                image::ExtendedColorType::L8,
            )?;
        }
    }
    if analysis.proxy_width > 0 && analysis.proxy_height > 0 {
        let pixels = analysis.proxy_width as usize * analysis.proxy_height as usize;
        let hat = analysis
            .hat_mask
            .as_deref()
            .filter(|m| m.len() == pixels);
        let zeros;
        let buf: &[u8] = if let Some(m) = hat {
            m
        } else {
            zeros = vec![0u8; pixels];
            &zeros
        };
        image::save_buffer(
            out.join("hat.png"),
            buf,
            analysis.proxy_width,
            analysis.proxy_height,
            image::ExtendedColorType::L8,
        )?;
    }
    let analysis = Arc::new(analysis);
    pm_ai::warp::register_analysis_warp_identity(&analysis);
    pm_ai::warp::prewarm_semantic_guard(&analysis, None, 768);
    pm_ai::warp::prewarm_semantic_guard(&analysis, None, 192);
    // Warm the identity body-grid cache once (matching production session load before slider drag).
    let _ = build_dense_warp_field(&analysis, &LiquifyParams::default(), None)?;
    let mut fields = serde_json::Map::new();
    for (tag, params, adjust) in sets {
        let t = std::time::Instant::now();
        let field = build_dense_warp_field(&analysis, params, None)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let bytes: Vec<u8> = field.xy.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("field_{tag}.f32")), bytes)?;
        let t_drag = std::time::Instant::now();
        let (gw, gh, grid) =
            pm_sdk::compute_warp_grid_for_analysis(&analysis, &AdjustParams::default(), adjust, 128, 128)?;
        let drag_ms = t_drag.elapsed().as_secs_f64() * 1000.0;
        std::fs::write(
            out.join(format!("sdkgrid_{tag}.f32")),
            grid.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )?;
        fields.insert(
            tag.clone(),
            serde_json::json!({
                "w": field.width, "h": field.height, "identity": field.is_identity(),
                "build_ms": ms, "drag_build_ms": drag_ms,
                "sdk_grid_w": gw, "sdk_grid_h": gh,
            }),
        );
    }
    let faces: Vec<_> = analysis
        .context
        .faces
        .iter()
        .map(|f| {
            serde_json::json!({
                "bbox": f.bbox, "landmarks": f.landmarks, "landmarks194": f.landmarks_194,
            })
        })
        .collect();
    std::fs::write(
        out.join("meta.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "source_width": analysis.source_width, "source_height": analysis.source_height,
            "proxy_width": analysis.proxy_width, "proxy_height": analysis.proxy_height,
            "slot_faces": analysis.slot_faces().as_slice(), "faces": faces, "fields": fields,
            "analysis_ms": analysis_ms,
        }))?,
    )?;
    println!("{} faces={} analysis_ms={analysis_ms} cached={from_cache}", path.display(), analysis.context.faces.len());
    Ok(())
}
