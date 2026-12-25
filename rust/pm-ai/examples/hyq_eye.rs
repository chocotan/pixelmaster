//! Inspect both heads of an explicitly supplied, fixed-size single-eye model.
use anyhow::{ensure, Context, Result};
use pm_ai::retouch_endpoint::{HyqEyeModel, RetouchPaths};
use std::{env, fs, io::Write, path::Path};

fn write_floats(path: &Path, values: &[f32]) -> Result<()> {
    let mut output = std::io::BufWriter::new(fs::File::create_new(path)?);
    for value in values {
        output.write_all(&value.to_le_bytes())?;
    }
    output.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    ensure!(
        (4..=5).contains(&args.len()),
        "usage: hyq_eye MODEL.onnx EYE.rgb8 OUT_DIR cpu|cuda:N [CACHE_DIR]"
    );
    let device = args[3].to_str().context("invalid device")?;
    let cuda = match device {
        "cpu" => None,
        value => Some(
            value
                .strip_prefix("cuda:")
                .context("expected cuda:N")?
                .parse()?,
        ),
    };
    let eye = fs::read(&args[1])?;
    let out = Path::new(&args[2]);
    ensure!(!out.try_exists()?, "output path already exists");
    let mut model = HyqEyeModel::new_research(RetouchPaths::from_model(&args[0]), cuda)?;
    model.set_cache_dir(args.get(4).map(Into::into));
    let digest = model.actual_model_sha256()?;
    model.prewarm()?;
    let heads = model.infer_hyq_eye(&eye)?;
    ensure!(
        digest == model.actual_model_sha256()?,
        "model changed during inference"
    );
    let provider = model
        .execution_provider()
        .context("HYQ session was unloaded")?
        .label();
    fs::create_dir(out)?;
    write_floats(&out.join("rgb.hwc.f32le"), &heads.rgb)?;
    write_floats(&out.join("mask.hw.f32le"), &heads.mask)?;
    let metadata = serde_json::json!({
        "model_sha256": digest.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "provider": provider, "cuda_ordinal": cuda, "io_bytes": HyqEyeModel::IO_BYTES,
    });
    fs::write(
        out.join("inference.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    println!("{metadata}");
    Ok(())
}
