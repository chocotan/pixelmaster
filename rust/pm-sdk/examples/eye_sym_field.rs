//! Eye-symmetry (`eye_sym`) production warp evaluation harness used by `ml/eval/eye_sym`.
//!
//! Modes:
//!   1. `--batch-cache FACES_JSON MASKS_RAW_DIR OUT_DIR`
//!      Builds real `PhotoAnalysis` payloads (including the 4x17 `local_tone_bank` with `AllFace`
//!      eyewear encoding) from cached multi-face landmarks and face-parsing planes, runs production
//!      `pm_ai::warp::build_dense_warp_field` for `eye_sym=100`, and dumps binary `(w, h, xy)`
//!      displacement fields for full-dataset regression.
//!   2. `--live-e2e MODELS_DIR OUT_DIR IMAGE...`
//!      Runs live `NativePhotoAnalyzer::analyze_with_scope(..., AnalysisScope::Base)` per image,
//!      builds production 768px `DenseWarpField`s across `eye_sym_ref ∈ {0, 1, 2}` and combined
//!      `sym_liquify=100 + eye_sym=100`, plus the live SDK preview relative grid
//!      (`pm_sdk::compute_warp_grid_for_analysis`), and writes `live_meta.json` + binary fields.
use anyhow::{bail, Context, Result};
use pm_ai::analysis_cache::{self, AnalysisCacheKey};
use pm_ai::analysis_models::{AnalysisModel, AnalysisModelKind, AnalysisModelProvider};
use pm_ai::analyzer::{AnalysisScope, NativePhotoAnalyzer, PhotoAnalysis};
use pm_ai::body_parser::{
    LocalToneSemantic, LOCAL_TONE_CHANNELS, LOCAL_TONE_PERSON_SLOTS, LOCAL_TONE_SEMANTICS,
};
use pm_ai::warp::{build_dense_warp_field, register_analysis_warp_identity, DenseWarpField, LiquifyParams};
use pm_ai::{AIContext, Face};
use pm_engine::AdjustParams;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const MASK_GRID: usize = 256;
const MASK_PLANES: usize = 11;

struct BatchModels {
    root: PathBuf,
    cpu_only: bool,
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
                let ep = kind.providers(self.cpu_only)[0];
                e.insert(Arc::new(Mutex::new(kind.load(&path, ep)?))).clone()
            }
        };
        drop(sessions);
        let mut session = model.lock().unwrap();
        run(&mut session)
    }
}

#[derive(Deserialize)]
struct CacheRoot {
    images: Vec<CacheImage>,
}

#[derive(Deserialize)]
struct CacheImage {
    stem: String,
    filename: String,
    width: u32,
    height: u32,
    faces: Vec<CacheFace>,
}

#[derive(Deserialize)]
struct CacheFace {
    face_idx: usize,
    bbox: [f32; 4],
    score: f32,
    pose_euler: [f32; 3],
    parse_rect: [u32; 3],
    lm106: Vec<[f32; 2]>,
    lm194: Option<Vec<[f32; 2]>>,
}

fn write_field_bin(path: &Path, field: &DenseWarpField) -> Result<()> {
    let mut bytes = Vec::with_capacity(16 + field.xy.len() * 4);
    bytes.extend_from_slice(&field.width.to_le_bytes());
    bytes.extend_from_slice(&field.height.to_le_bytes());
    bytes.extend_from_slice(&field.source_width.to_le_bytes());
    bytes.extend_from_slice(&field.source_height.to_le_bytes());
    for v in &field.xy {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

fn proxy_dims_768(sw: u32, sh: u32) -> (u32, u32) {
    let cap = 768u32;
    let longest = sw.max(sh);
    if longest <= cap {
        (sw.max(2), sh.max(2))
    } else {
        let scale = cap as f32 / longest as f32;
        (
            ((sw as f32 * scale).round() as u32).max(2),
            ((sh as f32 * scale).round() as u32).max(2),
        )
    }
}

fn build_analysis_from_cache(irec: &CacheImage, masks_raw_dir: &Path) -> Result<PhotoAnalysis> {
    let (sw, sh) = (irec.width, irec.height);
    let (pw, ph) = proxy_dims_768(sw, sh);
    let pixels = (pw as usize) * (ph as usize);
    let mut bank = vec![0u8; pixels * LOCAL_TONE_CHANNELS];
    let bg_ch = LocalToneSemantic::Background as usize;
    for px in 0..pixels {
        for slot in 0..LOCAL_TONE_PERSON_SLOTS {
            bank[px * LOCAL_TONE_CHANNELS + slot * LOCAL_TONE_SEMANTICS + bg_ch] = 255;
        }
    }

    let mut slot_faces = [-1i32; 4];
    let mut faces = Vec::with_capacity(irec.faces.len());
    let sx = pw as f32 / sw.max(1) as f32;
    let sy = ph as f32 / sh.max(1) as f32;

    for (fi, cf) in irec.faces.iter().enumerate() {
        let kps = if cf.lm106.len() == 106 {
            [cf.lm106[38], cf.lm106[88], cf.lm106[86], cf.lm106[52], cf.lm106[61]]
        } else {
            [[0.0; 2]; 5]
        };
        faces.push(Face {
            bbox: cf.bbox,
            score: cf.score,
            kps,
            landmarks: cf.lm106.clone(),
            landmarks_194: cf.lm194.clone(),
            pose_euler: Some(cf.pose_euler),
            skin_tone: [0.55, 0.50, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        });
        let slot = fi.min(LOCAL_TONE_PERSON_SLOTS - 1);
        if fi < LOCAL_TONE_PERSON_SLOTS {
            slot_faces[slot] = fi as i32;
        }

        let raw_path = masks_raw_dir.join(format!("{}_f{}.u8", irec.stem, cf.face_idx));
        let raw = std::fs::read(&raw_path)
            .with_context(|| format!("missing unpacked face-parsing plane {}", raw_path.display()))?;
        anyhow::ensure!(
            raw.len() == MASK_GRID * MASK_GRID * MASK_PLANES,
            "unexpected plane byte len {} in {}",
            raw.len(),
            raw_path.display()
        );

        let [rx0, ry0, rside] = cf.parse_rect;
        if rside == 0 {
            continue;
        }
        let px0 = ((rx0 as f32 * sx).floor() as isize).clamp(0, pw as isize - 1) as usize;
        let py0 = ((ry0 as f32 * sy).floor() as isize).clamp(0, ph as isize - 1) as usize;
        let px1 = (((rx0 + rside) as f32 * sx).ceil() as isize).clamp(0, pw as isize) as usize;
        let py1 = (((ry0 + rside) as f32 * sy).ceil() as isize).clamp(0, ph as isize) as usize;
        let inv_side = MASK_GRID as f32 / rside as f32;

        for py in py0..py1 {
            let src_y = (py as f32 + 0.5) / sy - 0.5;
            let my = ((src_y - ry0 as f32) * inv_side - 0.5).clamp(0.0, (MASK_GRID - 1) as f32);
            let my0 = my.floor() as usize;
            let my1 = (my0 + 1).min(MASK_GRID - 1);
            let ty = my - my0 as f32;
            for px in px0..px1 {
                let src_x = (px as f32 + 0.5) / sx - 0.5;
                let mx = ((src_x - rx0 as f32) * inv_side - 0.5).clamp(0.0, (MASK_GRID - 1) as f32);
                let mx0 = mx.floor() as usize;
                let mx1 = (mx0 + 1).min(MASK_GRID - 1);
                let tx = mx - mx0 as f32;

                let mut vals = [0u8; MASK_PLANES];
                let i00 = (my0 * MASK_GRID + mx0) * MASK_PLANES;
                let i10 = (my0 * MASK_GRID + mx1) * MASK_PLANES;
                let i01 = (my1 * MASK_GRID + mx0) * MASK_PLANES;
                let i11 = (my1 * MASK_GRID + mx1) * MASK_PLANES;
                for c in 0..MASK_PLANES {
                    let top = raw[i00 + c] as f32 + (raw[i10 + c] as f32 - raw[i00 + c] as f32) * tx;
                    let bot = raw[i01 + c] as f32 + (raw[i11 + c] as f32 - raw[i01 + c] as f32) * tx;
                    vals[c] = (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8;
                }
                // Plane order: [0:bg, 1:face_skin, 2:glasses, 3:eyes_all, 4:brows,
                //               5:hair, 6:lips_mouth_teeth, 7:neck, 8:hat_cloth, 9:iris, 10:eye_white]
                let bg = vals[0];
                let face_skin = vals[1];
                let glasses = vals[2];
                let eyes = vals[3];
                let brows = vals[4];
                let hair = vals[5];
                let lips_all = vals[6];
                let neck = vals[7];
                let clothes = vals[8];
                let iris = vals[9];
                let eye_white = vals[10];
                let eye_sum = (eyes as u16).max(eye_white as u16 + iris as u16);
                let all_face = (face_skin as u16
                    + brows as u16
                    + eye_sum
                    + lips_all as u16
                    + glasses as u16)
                    .min(255) as u8;
                let person = 255u8
                    .saturating_sub(bg)
                    .max(all_face)
                    .max(neck)
                    .max(hair)
                    .max(clothes);

                let base = (py * pw as usize + px) * LOCAL_TONE_CHANNELS + slot * LOCAL_TONE_SEMANTICS;
                let mut set_max = |sem: LocalToneSemantic, v: u8| {
                    let idx = base + sem as usize;
                    bank[idx] = bank[idx].max(v);
                };
                set_max(LocalToneSemantic::WholePerson, person);
                set_max(LocalToneSemantic::Clothes, clothes);
                set_max(LocalToneSemantic::FaceSkin, face_skin);
                set_max(LocalToneSemantic::AllSkin, face_skin.max(neck));
                set_max(LocalToneSemantic::NeckSkin, neck);
                set_max(LocalToneSemantic::Hair, hair);
                set_max(LocalToneSemantic::Brows, brows);
                set_max(LocalToneSemantic::Eyes, eye_sum.min(255) as u8);
                set_max(LocalToneSemantic::EyeWhite, eye_white);
                set_max(LocalToneSemantic::Iris, iris);
                set_max(LocalToneSemantic::Lips, lips_all);
                set_max(LocalToneSemantic::Mouth, lips_all);
                set_max(LocalToneSemantic::AllFace, all_face);
                let bg_idx = base + bg_ch;
                bank[bg_idx] = bank[bg_idx].min(bg);
            }
        }
    }

    Ok(PhotoAnalysis {
        context: AIContext {
            faces,
            poses: Vec::new(),
            ..AIContext::default()
        },
        source_width: sw,
        source_height: sh,
        proxy_width: pw,
        proxy_height: ph,
        person_count: irec.faces.len().min(LOCAL_TONE_PERSON_SLOTS) as u32,
        face_mask_rgba: None,
        local_tone_bank: Some(bank),
        hat_mask: None,
        fine_masks: Default::default(),
        retouch_patches: Vec::new(),
        slot_faces,
        person_previews: [None, None, None, None],
        face_flows: Vec::new(),
        face_smooth_flows: Vec::new(),
        body_slim_flows: Vec::new(),
        body_shaping_materials: Vec::new(),
    })
}

fn run_batch_cache(faces_json: &Path, masks_raw_dir: &Path, out_dir: &Path) -> Result<()> {
    let raw_json = std::fs::read_to_string(faces_json)?;
    let root: CacheRoot = serde_json::from_str(&raw_json)?;
    std::fs::create_dir_all(out_dir)?;

    let p = LiquifyParams {
        eye_sym: 100.0,
        eye_sym_hori: 100.0,
        eye_sym_size: 100.0,
        eye_sym_ref: 0.0,
        ..LiquifyParams::default()
    };

    let started = std::time::Instant::now();
    let mut timings = serde_json::Map::new();
    for (idx, irec) in root.images.iter().enumerate() {
        if irec.faces.is_empty() {
            continue;
        }
        let analysis = build_analysis_from_cache(irec, masks_raw_dir)?;
        let t0 = std::time::Instant::now();
        let field = build_dense_warp_field(&analysis, &p, None)?;
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        write_field_bin(&out_dir.join(format!("{}.bin", irec.stem)), &field)?;
        timings.insert(
            irec.stem.clone(),
            serde_json::json!({
                "filename": irec.filename,
                "w": field.width,
                "h": field.height,
                "identity": field.is_identity(),
                "build_ms": (build_ms * 100.0).round() / 100.0,
            }),
        );
        if (idx + 1) % 40 == 0 || idx + 1 == root.images.len() {
            eprintln!(
                "[eye_sym_field] batch {}/{} elapsed={:.1}s",
                idx + 1,
                root.images.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    std::fs::write(
        out_dir.join("batch_meta.json"),
        serde_json::to_vec_pretty(&timings)?,
    )?;
    Ok(())
}

fn measure_preview_export_diff(
    field: &DenseWarpField,
    gw: u32,
    gh: u32,
    grid: &[f32],
    sw: f32,
    sh: f32,
) -> (f32, f32) {
    let gw_u = gw as usize;
    let gh_u = gh as usize;
    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    let mut cnt = 0usize;
    for y in 0..gh_u {
        let v = (y as f32 + 0.5) / gh as f32;
        let sy = v * sh - 0.5;
        for x in 0..gw_u {
            let u = (x as f32 + 0.5) / gw as f32;
            let sx = u * sw - 0.5;
            let i = (y * gw_u + x) * 2;
            let gdx = grid[i] * sw;
            let gdy = grid[i + 1] * sh;
            let (fdx, fdy) = field.sample_at_source(sx, sy);
            let err = (gdx - fdx).hypot(gdy - fdy);
            max_err = max_err.max(err);
            sum_err += err as f64;
            cnt += 1;
        }
    }
    (max_err, (sum_err / cnt.max(1) as f64) as f32)
}

fn run_live_e2e(models_dir: &Path, out_dir: &Path, images: &[String]) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let cpu_only = std::env::var("PM_AI_CPU").is_ok_and(|v| v == "1");
    let analysis_cache_dir = std::env::var_os("PM_EYE_SYM_ANALYSIS_CACHE").map(PathBuf::from);
    let mut analyzer = NativePhotoAnalyzer::with_provider(
        models_dir,
        Arc::new(BatchModels {
            root: models_dir.to_path_buf(),
            cpu_only,
            sessions: Mutex::default(),
        }),
    );

    let variants: &[(&str, f32, f32, f32)] = &[
        ("ref0", 100.0, 0.0, 0.0),
        ("ref1", 100.0, 1.0, 0.0),
        ("ref2", 100.0, 2.0, 0.0),
        ("sym_only", 0.0, 0.0, 100.0),
        ("sym_plus_eye", 100.0, 0.0, 100.0),
    ];

    let mut report = serde_json::Map::new();
    for img_str in images {
        let path = Path::new(img_str);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid image filename")?;
        let stem_dir = out_dir.join(stem);
        std::fs::create_dir_all(&stem_dir)?;

        let started = std::time::Instant::now();
        let cache_key = analysis_cache_dir.as_ref().and_then(|_| {
            AnalysisCacheKey::for_photo_with_scope(path, models_dir, AnalysisScope::Base)
        });
        let analysis = if let (Some(dir), Some(key)) = (analysis_cache_dir.as_deref(), cache_key.as_ref()) {
            if let Some(cached) = analysis_cache::read_in(key, dir) {
                cached
            } else {
                let decoded = pm_engine::decode_file(path)?;
                let fresh = analyzer.analyze_with_scope(&decoded, AnalysisScope::Base)?;
                analysis_cache::write_in(key, &fresh, dir);
                fresh
            }
        } else {
            let decoded = pm_engine::decode_file(path)?;
            analyzer.analyze_with_scope(&decoded, AnalysisScope::Base)?
        };
        let analysis_ms = started.elapsed().as_millis();
        let analysis = Arc::new(analysis);
        register_analysis_warp_identity(&analysis);

        let sw = analysis.source_width as f32;
        let sh = analysis.source_height as f32;
        let mut var_map = serde_json::Map::new();

        for &(tag, eye_sym, eye_sym_ref, sym_liquify) in variants {
            let lp = LiquifyParams {
                eye_sym,
                eye_sym_hori: 100.0,
                eye_sym_size: 100.0,
                eye_sym_ref,
                sym_liquify,
                ..LiquifyParams::default()
            };
            let mut adj = AdjustParams::default();
            adj.eye_sym = eye_sym;
            adj.eye_sym_hori = 100.0;
            adj.eye_sym_size = 100.0;
            adj.eye_sym_ref = eye_sym_ref;
            adj.sym_liquify = sym_liquify;

            let t0 = std::time::Instant::now();
            let field = build_dense_warp_field(&analysis, &lp, None)?;
            let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
            write_field_bin(&stem_dir.join(format!("field_{tag}.bin")), &field)?;

            let max_disp = field
                .xy
                .chunks_exact(2)
                .map(|c| c[0].hypot(c[1]))
                .fold(0.0f32, f32::max);

            let (preview_max_err, preview_mean_err) = if tag == "ref0" {
                let (gw, gh, grid) = pm_sdk::compute_warp_grid_for_analysis(
                    &analysis,
                    &AdjustParams::default(),
                    &adj,
                    128,
                    128,
                )?;
                measure_preview_export_diff(&field, gw, gh, &grid, sw, sh)
            } else {
                (0.0, 0.0)
            };

            var_map.insert(
                tag.to_string(),
                serde_json::json!({
                    "w": field.width,
                    "h": field.height,
                    "identity": field.is_identity(),
                    "max_disp_px": (max_disp * 100.0).round() / 100.0,
                    "build_ms": (build_ms * 100.0).round() / 100.0,
                    "preview_vs_export_max_px": (preview_max_err * 1000.0).round() / 1000.0,
                    "preview_vs_export_mean_px": (preview_mean_err * 1000.0).round() / 1000.0,
                }),
            );
        }

        let faces_json: Vec<_> = analysis
            .context
            .faces
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                serde_json::json!({
                    "face_idx": fi,
                    "bbox": f.bbox,
                    "score": f.score,
                    "pose_euler": f.pose_euler,
                    "lm106": f.landmarks,
                    "lm194": f.landmarks_194,
                })
            })
            .collect();

        let img_meta = serde_json::json!({
            "filename": path.file_name().and_then(|s| s.to_str()).unwrap_or(stem),
            "source_width": analysis.source_width,
            "source_height": analysis.source_height,
            "proxy_width": analysis.proxy_width,
            "proxy_height": analysis.proxy_height,
            "slot_faces": analysis.slot_faces,
            "analysis_ms": analysis_ms,
            "faces": faces_json,
            "variants": var_map,
        });
        std::fs::write(
            stem_dir.join("meta.json"),
            serde_json::to_vec_pretty(&img_meta)?,
        )?;
        report.insert(stem.to_string(), img_meta);
        eprintln!(
            "[eye_sym_field] live-e2e {stem} faces={} analysis_ms={analysis_ms}",
            analysis.context.faces.len()
        );
    }

    std::fs::write(
        out_dir.join("live_report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        bail!("usage: eye_sym_field --batch-cache FACES_JSON MASKS_RAW_DIR OUT_DIR | --live-e2e MODELS_DIR OUT_DIR IMAGE...");
    }
    match args[0].as_str() {
        "--batch-cache" => {
            anyhow::ensure!(args.len() == 4, "expected 3 arguments after --batch-cache");
            run_batch_cache(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3]))
        }
        "--live-e2e" => {
            anyhow::ensure!(args.len() >= 4, "expected MODELS_DIR OUT_DIR IMAGE... after --live-e2e");
            run_live_e2e(Path::new(&args[1]), Path::new(&args[2]), &args[3..])
        }
        other => bail!("unknown mode {other}"),
    }
}
