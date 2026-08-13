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
    image::save_buffer(
        "/tmp/pm_body_mask.png",
        &all_skin,
        img.width(),
        img.height(),
        image::ExtendedColorType::L8,
    )?;
    Ok(())
}
