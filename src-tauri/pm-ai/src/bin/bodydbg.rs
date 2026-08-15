use anyhow::Result;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: bodydbg <model.onnx> <image>");
    let img = image::open(&args[2])?.to_rgb8();
    let mut parser = pm_ai::body_parser::BodyParser::new(&args[1])?;
    let masks = parser.parse(&img)?;
    let all_skin = masks
        .interleaved
        .chunks_exact(pm_ai::body_parser::LOCAL_TONE_SEMANTICS)
        .map(|pixel| pixel[pm_ai::body_parser::LocalToneSemantic::AllSkin as usize])
        .collect::<Vec<_>>();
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
        img.width(),
        img.height(),
        image::ExtendedColorType::L8,
    )?;
    Ok(())
}
