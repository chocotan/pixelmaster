use anyhow::Result;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: bodydbg <model.onnx> <image>");
    let img = image::open(&args[2])?.to_rgb8();
    let mut parser = pm_ai::body_parser::BodyParser::new(&args[1])?;
    let crop = parser.parse_frame(&img)?;
    // All-skin union view for eyeballing.
    let mut all_skin = vec![0u8; (crop.out_width * crop.out_height) as usize];
    const SKIN: &[u8] = &[3, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 20, 21, 22];
    for (i, class) in crop.classes.iter().enumerate() {
        all_skin[i] = u8::from(SKIN.contains(class)) * 255;
    }
    let output = std::env::var_os("PM_AI_DEBUG_OUTPUT_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("PM_BUILD_ROOT")
                .map(|root| std::path::PathBuf::from(root).join("debug/ai"))
        })
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| std::path::PathBuf::from("."))
                .join("build/debug/ai")
        })
        .join("pm_body_mask.png");
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    image::save_buffer(
        &output,
        &all_skin,
        crop.out_width,
        crop.out_height,
        image::ExtendedColorType::L8,
    )?;
    Ok(())
}
