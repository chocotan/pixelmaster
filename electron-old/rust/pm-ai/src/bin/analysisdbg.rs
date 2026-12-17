use anyhow::Result;
use pm_ai::analyzer::NativePhotoAnalyzer;

fn main() -> Result<()> {
    let models = std::env::args().nth(1).expect("models dir");
    let image = std::env::args().nth(2).expect("image path");
    let decoded = pm_engine::decode_file(std::path::Path::new(&image))?;
    let mut analyzer = NativePhotoAnalyzer::new(models);
    let started = std::time::Instant::now();
    let result = analyzer.analyze(&decoded)?;
    if let (Some(bank), Some(output)) = (
        result.local_tone_bank.as_ref(),
        std::env::var_os("PM_AI_DEBUG_OUTPUT_DIR"),
    ) {
        let output = std::path::PathBuf::from(output);
        std::fs::create_dir_all(&output)?;
        std::fs::write(output.join("coordinates.json"), serde_json::to_vec_pretty(&serde_json::json!({
            "source_width": result.source_width, "source_height": result.source_height,
            "proxy_width": result.proxy_width, "proxy_height": result.proxy_height,
            "slot_faces": result.slot_faces, "context": result.context,
        }))?)?;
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
            let plane = bank
                .chunks_exact(pm_ai::body_parser::LOCAL_TONE_CHANNELS)
                .map(|pixel| {
                    (0..pm_ai::body_parser::LOCAL_TONE_PERSON_SLOTS)
                        .map(|person| {
                            pixel[person * pm_ai::body_parser::LOCAL_TONE_SEMANTICS + semantic]
                        })
                        .max()
                        .unwrap_or(0)
                })
                .collect::<Vec<_>>();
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
