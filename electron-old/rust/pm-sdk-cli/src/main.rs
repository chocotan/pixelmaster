mod args;

use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{anyhow, Context, Result};
use image::{DynamicImage, ImageFormat, RgbaImage};
use pm_sdk::{ExportOptions, PendingExport, PreviewOptions, Recipe, SdkConfig, Session};
use serde::Serialize;

use args::Command;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("pixelmaster: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let command = args::parse(std::env::args_os().skip(1)).map_err(|error| anyhow!(error))?;
    match command {
        Command::Help => {
            io::stdout().lock().write_all(args::HELP.as_bytes())?;
        }
        Command::Defaults => print_json(&Recipe::default())?,
        Command::Probe { config } => {
            let mut session = create_session(config)?;
            print_json(&session.probe_backend()?)?;
        }
        Command::Analyze {
            input,
            config,
            force,
        } => {
            let mut session = create_session(config)?;
            session
                .open(&input)
                .with_context(|| format!("open input {}", input.display()))?;
            print_json(&session.analyze(force).context("analyze input photo")?)?;
        }
        Command::Render {
            input,
            config,
            recipe,
            output,
            analyze,
            preview,
        } => {
            let format = output_format(&output)?;
            if preview.is_some() {
                pm_sdk::check_export_path(&input, &output)?;
            }
            let recipe = match recipe {
                Some(path) => Recipe::from_file(&path)
                    .with_context(|| format!("load recipe {}", path.display()))?,
                None => Recipe::default(),
            };
            let mut session = create_session(config)?;
            session
                .open(&input)
                .with_context(|| format!("open input {}", input.display()))?;
            if analyze {
                session
                    .analyze(false)
                    .context("analyze input before rendering")?;
            }
            if let Some(edge) = preview {
                let frame = session
                    .render_preview(
                        &recipe,
                        PreviewOptions {
                            max_width: edge,
                            max_height: edge,
                            neutral_compare: false,
                        },
                    )
                    .context("render preview")?;
                write_preview(&output, &format, frame.width, frame.height, frame.rgba)?
                    .commit(&session)?;
                print_json(&serde_json::json!({
                    "path": output,
                    "width": frame.width,
                    "height": frame.height,
                    "gpuMs": frame.gpu_ms,
                    "preview": true,
                }))?;
            } else {
                let result = session
                    .export(
                        &recipe,
                        ExportOptions {
                            path: output,
                            format,
                            quality: 95,
                        },
                    )
                    .context("export full-resolution image")?;
                print_json(&result)?;
            }
        }
    }
    Ok(())
}

fn create_session(config: Option<PathBuf>) -> Result<Session> {
    let config = match config {
        Some(path) => SdkConfig::from_file(&path)
            .with_context(|| format!("load SDK configuration {}", path.display()))?,
        None => SdkConfig::default(),
    };
    Session::new(config).context("initialize PixelMaster SDK")
}

fn print_json(value: &impl Serialize) -> Result<()> {
    let mut stdout = io::stdout().lock();
    serde_json::to_writer_pretty(&mut stdout, value).context("serialize command result")?;
    stdout.write_all(b"\n").context("write command result")
}

fn output_format(path: &Path) -> Result<String> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("jpg" | "jpeg") => Ok("jpg".into()),
        Some("png") => Ok("png".into()),
        Some("tif" | "tiff") => Ok("tiff".into()),
        _ => Err(anyhow!(
            "unsupported output extension for {}; expected .jpg, .jpeg, .png, .tif, or .tiff",
            path.display()
        )),
    }
}

fn write_preview<'a>(
    path: &'a Path,
    format: &str,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
) -> Result<PendingExport<'a>> {
    anyhow::ensure!(width > 0 && height > 0, "SDK returned an empty preview");
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .context("preview byte length overflow")?;
    anyhow::ensure!(
        rgba.len() == expected,
        "SDK preview byte length {} does not match {}x{} RGBA8 ({expected} bytes)",
        rgba.len(),
        width,
        height
    );
    let image = RgbaImage::from_raw(width, height, rgba).context("invalid SDK preview layout")?;
    let image = DynamicImage::ImageRgba8(image);
    PendingExport::encode(path, |file| {
        let mut writer = BufWriter::new(file);
        match format {
            // JPEG cannot encode RGBA; discard the alpha only at the encoding boundary.
            "jpg" => image.to_rgb8().write_to(&mut writer, ImageFormat::Jpeg)?,
            "png" => image.write_to(&mut writer, ImageFormat::Png)?,
            "tiff" => image.write_to(&mut writer, ImageFormat::Tiff)?,
            _ => return Err(anyhow!("unsupported preview format {format}")),
        }
        writer.flush()?;
        Ok(())
    })
    .with_context(|| format!("write preview {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_extensions_are_validated_before_processing() {
        for (name, format) in [
            ("photo.JPG", "jpg"),
            ("photo.jpeg", "jpg"),
            ("photo.png", "png"),
            ("photo.tif", "tiff"),
            ("photo.tiff", "tiff"),
        ] {
            assert_eq!(output_format(Path::new(name)).unwrap(), format);
        }
        assert!(output_format(Path::new("photo")).is_err());
        assert!(output_format(Path::new("photo.webp")).is_err());
    }

    #[test]
    fn rejects_truncated_preview_before_creating_output() {
        let result = write_preview(Path::new("unused-preview.png"), "png", 2, 2, vec![0; 15]);
        assert!(result.unwrap_err().to_string().contains("byte length"));
    }
}
