use anyhow::Result;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    anyhow::ensure!(args.len() == 3, "usage: bodydbg <model.onnx> <image>");
    let img = image::open(&args[2])?.to_rgb8();
    let mut parser = pm_ai::body_parser::BodyParser::new(&args[1])?;
    let mask = parser.parse(&img)?;
    image::save_buffer(
        "/tmp/pm_body_mask.png",
        &mask,
        img.width(),
        img.height(),
        image::ExtendedColorType::L8,
    )?;
    Ok(())
}
