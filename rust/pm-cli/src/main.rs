//! Headless PixelMaster CLI (`pm-cli info | render | batch`) wrapping `pm_sdk::Session`.

use anyhow::{bail, Context, Result};
use pm_engine::{
    presets::{self, EditPreset},
    ExportColorSpace,
};
use pm_sdk::{ExportDeliveryOptions, ExportOptions, Recipe, SdkConfig, Session, WatermarkPosition};
use std::path::{Path, PathBuf};

const PHOTO_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "webp", "arw", "cr2", "cr3", "nef", "nrw", "dng", "orf",
    "raf", "rw2", "pef", "srw", "x3f", "erf", "kdc", "mrw", "raw", "rwl", "iiq",
];

#[derive(Debug, PartialEq)]
enum CliCommand {
    Info {
        input: PathBuf,
    },
    Render {
        input: PathBuf,
        output: PathBuf,
        opts: RenderCliOpts,
    },
    Batch {
        input_dir: PathBuf,
        output_dir: PathBuf,
        opts: RenderCliOpts,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct RenderCliOpts {
    preset: Option<PathBuf>,
    format: String,
    quality: u32,
    max_edge: Option<u32>,
    color_space: ExportColorSpace,
    max_kb: Option<u32>,
    border_pct: f32,
    watermark: Option<String>,
    overwrite: bool,
}

impl Default for RenderCliOpts {
    fn default() -> Self {
        Self {
            preset: None,
            format: "jpg".into(),
            quality: 95,
            max_edge: None,
            color_space: ExportColorSpace::Srgb,
            max_kb: None,
            border_pct: 0.0,
            watermark: None,
            overwrite: true,
        }
    }
}

fn parse_color_space(s: &str) -> Result<ExportColorSpace> {
    match s.to_ascii_lowercase().as_str() {
        "srgb" => Ok(ExportColorSpace::Srgb),
        "p3" | "display-p3" | "display_p3" => Ok(ExportColorSpace::DisplayP3),
        "adobe" | "adobergb" | "adobe-rgb" | "adobe_rgb" => Ok(ExportColorSpace::AdobeRgb),
        _ => bail!("unsupported color space '{s}' (expected srgb, p3, adobe)"),
    }
}

fn parse_render_opts(args: &[String]) -> Result<(RenderCliOpts, Option<PathBuf>)> {
    let mut opts = RenderCliOpts::default();
    let mut out = None;
    let mut i = 0;
    while i < args.len() {
        let take = |idx: usize| -> Result<&str> {
            args.get(idx + 1)
                .map(String::as_str)
                .with_context(|| format!("missing value after {}", args[idx]))
        };
        match args[i].as_str() {
            "-o" | "--output" => {
                out = Some(PathBuf::from(take(i)?));
                i += 2;
            }
            "--preset" => {
                opts.preset = Some(PathBuf::from(take(i)?));
                i += 2;
            }
            "--format" => {
                opts.format = take(i)?.to_ascii_lowercase();
                i += 2;
            }
            "--quality" => {
                opts.quality = take(i)?.parse::<u32>()?.clamp(1, 100);
                i += 2;
            }
            "--max-edge" => {
                opts.max_edge = Some(take(i)?.parse::<u32>()?);
                i += 2;
            }
            "--color-space" => {
                opts.color_space = parse_color_space(take(i)?)?;
                i += 2;
            }
            "--max-kb" => {
                opts.max_kb = Some(take(i)?.parse::<u32>()?);
                i += 2;
            }
            "--border" => {
                opts.border_pct = take(i)?.parse::<f32>()?;
                i += 2;
            }
            "--watermark" => {
                opts.watermark = Some(take(i)?.to_owned());
                i += 2;
            }
            "--no-overwrite" => {
                opts.overwrite = false;
                i += 1;
            }
            other => bail!("unknown argument: {other}"),
        }
    }
    Ok((opts, out))
}

fn parse_args(args: &[String]) -> Result<CliCommand> {
    let cmd = args.first().map(String::as_str).unwrap_or("--help");
    match cmd {
        "info" => {
            let input = args.get(1).map(PathBuf::from).context("usage: pm-cli info <input>")?;
            Ok(CliCommand::Info { input })
        }
        "render" => {
            let input = args.get(1).map(PathBuf::from).context("usage: pm-cli render <input> -o <output> [opts]")?;
            let (opts, out) = parse_render_opts(&args[2..])?;
            let output = out.context("pm-cli render requires -o <output>")?;
            Ok(CliCommand::Render { input, output, opts })
        }
        "batch" => {
            let input_dir = args.get(1).map(PathBuf::from).context("usage: pm-cli batch <input_dir> -o <output_dir> [opts]")?;
            let (opts, out) = parse_render_opts(&args[2..])?;
            let output_dir = out.context("pm-cli batch requires -o <output_dir>")?;
            Ok(CliCommand::Batch {
                input_dir,
                output_dir,
                opts,
            })
        }
        _ => bail!(
            "Usage:\n  pm-cli info <input>\n  pm-cli render <input> -o <output> [--preset <.xmp|.pmpreset>] [--format jpg|png|tiff|jxl] [--max-edge px] [--color-space srgb|p3|adobe] [--max-kb kb] [--border pct] [--watermark text]\n  pm-cli batch <input_dir> -o <output_dir> [same options]"
        ),
    }
}

fn load_preset_recipe(preset_path: Option<&Path>, is_raw: bool) -> Result<Recipe> {
    let mut recipe = Recipe::default();
    let Some(path) = preset_path else {
        return Ok(recipe);
    };
    let preset: EditPreset = if presets::xmp::is_xmp_file(path) {
        presets::xmp::load_xmp_preset(path)?.preset
    } else {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read preset {}", path.display()))?;
        serde_json::from_slice(&bytes)
            .with_context(|| format!("parse preset JSON {}", path.display()))?
    };
    let (params, curves) = preset.apply_with_strength(recipe.params, &recipe.curves, is_raw, 100.0)?;
    recipe.params = params;
    recipe.curves = curves;
    Ok(recipe)
}

fn default_session_config() -> SdkConfig {
    let models_dir = [PathBuf::from("models"), PathBuf::from("../models")]
        .into_iter()
        .find(|p| p.is_dir());
    SdkConfig {
        models_dir,
        ..SdkConfig::default()
    }
}

fn build_delivery(opts: &RenderCliOpts) -> ExportDeliveryOptions {
    ExportDeliveryOptions {
        color_space: opts.color_space,
        max_file_size_kb: opts.max_kb,
        max_long_edge: opts.max_edge,
        border_width_pct: opts.border_pct,
        border_color_rgb: [255, 255, 255],
        watermark_text: opts.watermark.clone(),
        watermark_image_path: None,
        watermark_opacity: 0.72,
        watermark_position: WatermarkPosition::BottomRight,
    }
}

fn run_single_render(
    session: &mut Session,
    input: &Path,
    output: &Path,
    opts: &RenderCliOpts,
) -> Result<()> {
    let info = session.open(input)?;
    let recipe = load_preset_recipe(opts.preset.as_deref(), info.is_raw)?;
    let delivery = build_delivery(opts);
    let res = session.export_with_delivery(
        &recipe,
        ExportOptions {
            path: output.to_path_buf(),
            format: opts.format.clone(),
            quality: opts.quality,
            include_metadata: true,
            strip_gps: false,
            overwrite: opts.overwrite,
        },
        delivery,
    )?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "input": input,
            "output": res.out_path,
            "width": res.width,
            "height": res.height,
            "bytes": res.bytes_written,
            "ms": res.ms,
        }))?
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = parse_args(&args)?;
    let mut session = Session::new(default_session_config())?;
    match cmd {
        CliCommand::Info { input } => {
            let info = session.open(&input)?;
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
        CliCommand::Render {
            input,
            output,
            opts,
        } => {
            run_single_render(&mut session, &input, &output, &opts)?;
        }
        CliCommand::Batch {
            input_dir,
            output_dir,
            opts,
        } => {
            anyhow::ensure!(input_dir.is_dir(), "{} is not a directory", input_dir.display());
            std::fs::create_dir_all(&output_dir)?;
            let mut inputs: Vec<PathBuf> = std::fs::read_dir(&input_dir)?
                .filter_map(|e| e.ok().map(|v| v.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| PHOTO_EXTS.contains(&e.to_ascii_lowercase().as_str()))
                })
                .collect();
            inputs.sort();
            for input in &inputs {
                let stem = input.file_stem().unwrap_or_default().to_string_lossy();
                let out_path = output_dir.join(format!("{stem}.{}", opts.format));
                run_single_render(&mut session, input, &out_path, &opts)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_info_render_and_batch_commands() {
        let info = parse_args(&["info".into(), "shot.arw".into()]).unwrap();
        assert_eq!(
            info,
            CliCommand::Info {
                input: PathBuf::from("shot.arw")
            }
        );

        let render = parse_args(&[
            "render".into(),
            "in.cr3".into(),
            "-o".into(),
            "out.jxl".into(),
            "--format".into(),
            "jxl".into(),
            "--color-space".into(),
            "p3".into(),
            "--max-edge".into(),
            "2048".into(),
            "--border".into(),
            "4".into(),
            "--watermark".into(),
            "Studio".into(),
        ])
        .unwrap();
        match render {
            CliCommand::Render { output, opts, .. } => {
                assert_eq!(output, PathBuf::from("out.jxl"));
                assert_eq!(opts.format, "jxl");
                assert_eq!(opts.color_space, ExportColorSpace::DisplayP3);
                assert_eq!(opts.max_edge, Some(2048));
                assert_eq!(opts.border_pct, 4.0);
                assert_eq!(opts.watermark.as_deref(), Some("Studio"));
            }
            _ => panic!("expected Render"),
        }

        let batch = parse_args(&[
            "batch".into(),
            "raws".into(),
            "-o".into(),
            "out".into(),
            "--preset".into(),
            "warm.xmp".into(),
        ])
        .unwrap();
        assert!(matches!(batch, CliCommand::Batch { .. }));
    }
}
