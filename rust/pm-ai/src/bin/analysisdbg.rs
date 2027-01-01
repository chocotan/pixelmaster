use anyhow::{Context, Result};
use pm_ai::analyzer::{AnalysisScope, NativePhotoAnalyzer};

use pm_ai::analysis_models::{AnalysisModel, AnalysisModelKind, AnalysisModelProvider};
use std::sync::{Arc, Mutex};

// A batch uses one fixed model directory and one explicitly selected EP per model.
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
                eprintln!("[batch] {} {ep}", kind.id());
                e.insert(Arc::new(Mutex::new(kind.load(&path, ep)?)))
                    .clone()
            }
        };
        drop(sessions);
        let mut session = model.lock().unwrap();
        run(&mut session)
    }
}

fn main() -> Result<()> {
    let models = std::env::args().nth(1).expect("models dir");
    let images: Vec<_> = std::env::args().skip(2).collect();
    anyhow::ensure!(!images.is_empty(), "image path required");
    let mut analyzer = if images.len() > 1 {
        NativePhotoAnalyzer::with_provider(
            &models,
            Arc::new(BatchModels {
                root: models.clone().into(),
                sessions: Mutex::default(),
            }),
        )
    } else {
        NativePhotoAnalyzer::new(&models)
    };
    for image in &images {
        let path = std::path::Path::new(image);
        let mut output = std::env::var_os("PM_AI_DEBUG_OUTPUT_DIR").map(std::path::PathBuf::from);
        if let Some(dir) = &mut output {
            if images.len() > 1 {
                dir.push(path.file_stem().unwrap());
            }
        }
        let _trace = pm_ai::portrait_trace::enter(pm_ai::portrait_trace::start(None));
        pm_ai::portrait_trace::event("analysis_input", || serde_json::json!({"path":image}));
        analyze(&mut analyzer, models.as_ref(), path, output)?;
    }
    Ok(())
}

fn analyze(
    analyzer: &mut NativePhotoAnalyzer,
    models: &std::path::Path,
    path: &std::path::Path,
    output: Option<std::path::PathBuf>,
) -> Result<()> {
    let decoded = pm_engine::decode_file(path)?;
    let started = std::time::Instant::now();
    let scope = if std::env::var_os("PM_AI_DEBUG_BASE").is_some() {
        AnalysisScope::Base
    } else {
        AnalysisScope::Full
    };
    let result = analyzer.analyze_with_scope(&decoded, scope)?;
    if let (Some(bank), Some(output)) = (result.bank(), output) {
        let materials = &result.body_shaping_materials;
        std::fs::create_dir_all(&output)?;
        // PNG planes are unions useful for inspection. They do not contain
        // owner identity or hand masks. A replay needs the native payload.
        if std::env::var_os("PM_AI_DEBUG_NATIVE").is_some() {
            use pm_ai::analysis_cache::{self, AnalysisCacheKey};
            let key = AnalysisCacheKey::for_photo_with_scope(&path.canonicalize()?, models, scope)
                .context("cannot identify original photo and models")?;
            let store = output.join("native");
            analysis_cache::write_in(&key, &result, &store);
            anyhow::ensure!(
                analysis_cache::cache_file_in(&key, &store).is_file(),
                "failed to store native analysis for {}",
                path.display()
            );
        }
        std::fs::write(
            output.join("coordinates.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "source_width": result.source_width, "source_height": result.source_height,
                "proxy_width": result.proxy_width, "proxy_height": result.proxy_height,
                "slot_faces": result.slot_faces().as_slice(), "context": result.context,
                "pose_slots": (0..result.context.poses.len()).map(|i| result.owner_for_pose(i)).collect::<Vec<_>>(),
                "body_shaping": {"materials":materials.len(),
                    "base_fields":materials.iter().filter(|m|m.base_fields.is_some()).count(),
                    "local_masks":materials.iter().filter(|m|m.local_mask.is_some()).count(),
                    "feedback_scopes":materials.iter().map(|m|m.feedback_scopes.len()).sum::<usize>()},
            }))?,
        )?;
        let width = result.proxy_width as usize;
        let pixels = width * result.proxy_height as usize;
        let slot0: Vec<_> = (0..pixels).map(|p| bank.byte(p, 0)).collect();
        image::save_buffer(
            output.join("slot0-person.png"),
            &slot0,
            result.proxy_width,
            result.proxy_height,
            image::ExtendedColorType::L8,
        )?;
        let names = [
            "person",
            "clothes",
            "all_skin",
            "face_skin",
            "body_skin",
            "hair",
            "brows",
            "eyes",
            "lips",
            "teeth",
            "all_mouth",
            "background",
            "all_face",
            "neck_skin",
            "oral_cavity",
            "eye_white",
            "iris",
        ];
        for (semantic, name) in names.into_iter().enumerate() {
            if semantic >= 2 && std::env::var_os("PM_AI_DEBUG_PERSON_ONLY").is_some() {
                break;
            }
            let mut plane = vec![0u8; pixels];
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
                output.join(format!("{semantic:02}-{name}.png")),
                &plane,
                result.proxy_width,
                result.proxy_height,
                image::ExtendedColorType::L8,
            )?;
        }
        for (index, patch) in result.retouch_patches.iter().enumerate() {
            image::save_buffer(
                output.join(format!("retouch-{index}.png")),
                &patch.rgba,
                patch.source_rect[2],
                patch.source_rect[3],
                image::ExtendedColorType::Rgba8,
            )?;
        }
    }
    println!(
        "faces={} poses={} persons={} proxy={}x{} face_mask={} tone_bank={} retouch_patches={} elapsed={}ms model={}",
        result.context.faces.len(),
        result.context.poses.len(),
        result.person_count,
        result.proxy_width,
        result.proxy_height,
        result.face_mask_rgba.as_ref().map_or(0, Vec::len),
        result.local_tone_bank.as_ref().map_or(0, Vec::len),
        result.retouch_patches.len(),
        started.elapsed().as_millis(),
        result.context.model,
    );
    Ok(())
}
