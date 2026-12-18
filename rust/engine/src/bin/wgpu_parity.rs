//! Phase 0: compare wgpu source sampling with the real Halide SourcePreview.
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use pm_engine::{decode_file, DecodedImage, ExifInfo};
use pm_gpu_engine::WgpuRenderEngine;
use pm_render_contract::{RenderExtent, SourceEncoding};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf, process::Command};

const REFERENCE_API: &str = "NativeSourceCache::build/render";
const HELP: &str = "wgpu_parity --reference PATH [--output DIR] [--image PATH ...] [--min-psnr DB]\n\
--reference must point to the sourcepreview CLI, never the product worker.\n\
Defaults: synthetic gamma/linear source tests, output ../ml/qa/wgpu-phase0, PSNR >= 65 dB.\n\
--image is repeatable and adds decoded raster/RAW tests using bare SourcePreview (no product tone).\n\
--self-test checks metrics and CLI without opening a GPU or reference executable.";

struct Options {
    reference: Option<PathBuf>,
    output: PathBuf,
    images: Vec<PathBuf>,
    min_psnr: f64,
}

fn options(args: impl Iterator<Item = String>) -> Result<Options> {
    let mut args = args.peekable();
    let mut result = Options {
        reference: None,
        output: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase0"),
        images: Vec::new(),
        min_psnr: 65.0,
    };
    while let Some(arg) = args.next() {
        ensure!(
            matches!(
                arg.as_str(),
                "--reference" | "--output" | "--image" | "--min-psnr"
            ),
            "unknown argument: {arg}"
        );
        let value = args
            .next()
            .with_context(|| format!("missing value for {arg}"))?;
        ensure!(
            !value.is_empty() && !value.starts_with("--"),
            "missing value for {arg}"
        );
        match arg.as_str() {
            "--reference" => result.reference = Some(value.into()),
            "--output" => result.output = value.into(),
            "--image" => result.images.push(value.into()),
            "--min-psnr" => {
                result.min_psnr = value
                    .parse()
                    .context("--min-psnr must be a finite positive number")?;
                ensure!(
                    result.min_psnr.is_finite() && result.min_psnr > 0.0,
                    "--min-psnr must be a finite positive number"
                );
            }
            _ => unreachable!(),
        }
    }
    Ok(result)
}

#[derive(Debug, Serialize)]
struct Metrics {
    mse_rgb_lsb: f64,
    psnr_db: Option<f64>,
    max_delta_lsb: u8,
    max_alpha_delta_lsb: u8,
    differing_pixels: usize,
}

fn metrics(reference: &[u8], actual: &[u8]) -> Result<Metrics> {
    ensure!(
        !reference.is_empty() && reference.len() % 4 == 0 && reference.len() == actual.len(),
        "metrics require equally sized nonempty RGBA8 frames"
    );
    let mut squared = 0.0;
    let mut max_delta = 0;
    let mut max_alpha_delta = 0;
    let mut differing_pixels = 0;
    for (a, b) in reference.chunks_exact(4).zip(actual.chunks_exact(4)) {
        differing_pixels += usize::from(a != b);
        for channel in 0..4 {
            let delta = a[channel].abs_diff(b[channel]);
            max_delta = max_delta.max(delta);
            if channel == 3 {
                max_alpha_delta = max_alpha_delta.max(delta);
            } else {
                squared += f64::from(delta).powi(2);
            }
        }
    }
    let mse = squared / (reference.len() / 4 * 3) as f64;
    Ok(Metrics {
        mse_rgb_lsb: mse,
        psnr_db: (mse > 0.0).then(|| 10.0 * (255.0_f64.powi(2) / mse).log10()),
        max_delta_lsb: max_delta,
        max_alpha_delta_lsb: max_alpha_delta,
        differing_pixels,
    })
}

fn passed(metrics: &Metrics, min_psnr: f64) -> bool {
    metrics.max_alpha_delta_lsb == 0 && metrics.psnr_db.is_none_or(|psnr| psnr >= min_psnr)
}

fn expected_mip(mut width: u32, mut height: u32, output_width: u32, output_height: u32) -> usize {
    let mut mip = 0;
    while mip < 14
        && (width > 1 || height > 1)
        && (width > output_width * 2 || height > output_height * 2)
    {
        width = width.div_ceil(2);
        height = height.div_ceil(2);
        mip += 1;
    }
    mip
}

fn synthetic(width: u32, height: u32, encoding: SourceEncoding) -> DecodedImage {
    // Include both transfer-function knees, near-black, quantization ties and HDR highlights.
    let levels = [
        0.0, 0.00001, 0.0003, 0.0031308, 0.01, 0.04045, 0.18, 0.5, 0.999, 1.0, 1.25, 4.0,
    ];
    let mut bytes = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                let value = if y % 3 == 0 {
                    levels[((x + c * 3 + y) as usize) % levels.len()]
                } else if y % 3 == 1 {
                    ((x * 17 + y * 31 + c * 73) % 1024) as f32 / 1023.0
                } else {
                    (x as f32 + c as f32 / 3.0) / width as f32
                };
                bytes.extend_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
            }
            bytes.extend_from_slice(&f16::ONE.to_bits().to_le_bytes());
        }
    }
    DecodedImage {
        width,
        height,
        pixels_f16: bytes,
        encoding,
        as_shot_wb: None,
        format: "synthetic".into(),
        exif: ExifInfo::default(),
        optical: None,
    }
}

#[derive(Serialize)]
struct Case {
    name: String,
    source: String,
    encoding: SourceEncoding,
    source_size: [u32; 2],
    output_size: [u32; 2],
    wgpu_mip: usize,
    expected_halide_mip: usize,
    halide_ms: f64,
    wgpu_ms: f64,
    metrics: Metrics,
    passed: bool,
    halide_png: String,
    wgpu_png: String,
    difference_png: String,
}

struct Runner {
    reference: PathBuf,
    wgpu: WgpuRenderEngine,
    output: PathBuf,
    min_psnr: f64,
    cases: Vec<Case>,
}

impl Runner {
    fn source(
        &mut self,
        name: &str,
        source: &str,
        decoded: &DecodedImage,
        sizes: &[(u32, u32)],
    ) -> Result<()> {
        let input_dir = self.output.join("reference-input");
        let raw_dir = self.output.join("reference-output").join(name);
        fs::create_dir_all(&input_dir)?;
        fs::create_dir_all(&raw_dir)?;
        let input = input_dir.join(format!("{name}.f16"));
        fs::write(&input, &decoded.pixels_f16)?;
        let mut command = Command::new(&self.reference);
        command
            .arg("--input")
            .arg(&input)
            .arg("--width")
            .arg(decoded.width.to_string())
            .arg("--height")
            .arg(decoded.height.to_string())
            .arg("--encoding")
            .arg(if decoded.encoding == SourceEncoding::GammaSrgb {
                "gamma"
            } else {
                "linear"
            })
            .arg("--output")
            .arg(&raw_dir);
        for &(width, height) in sizes {
            RenderExtent::preview(width, height)?;
            let raw = raw_dir.join(format!("{width}x{height}.rgba"));
            if raw.exists() {
                fs::remove_file(raw)?;
            }
            command.arg("--size").arg(format!("{width}x{height}"));
        }
        let result = command
            .output()
            .context("execute bare SourcePreview reference")?;
        ensure!(
            result.status.success(),
            "SourcePreview reference failed for {name}: {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr)
        );
        let native: serde_json::Value = serde_json::from_slice(&result.stdout)
            .context("parse SourcePreview reference report")?;
        ensure!(
            native["reference"]["api"] == REFERENCE_API,
            "unexpected reference API"
        );
        let frames = native["frames"]
            .as_array()
            .context("reference omitted frames")?;
        ensure!(
            frames.len() == sizes.len(),
            "reference returned unexpected frame count"
        );
        self.wgpu.load_source(
            decoded.width,
            decoded.height,
            &decoded.pixels_f16,
            decoded.encoding,
        )?;
        for (&(width, height), frame) in sizes.iter().zip(frames) {
            ensure!(
                frame["width"] == width && frame["height"] == height,
                "reference frame dimensions differ"
            );
            let reference = fs::read(raw_dir.join(format!("{width}x{height}.rgba")))?;
            ensure!(
                reference.len() == RenderExtent::preview(width, height)?.rgba8_bytes()?,
                "reference returned unexpected frame layout"
            );
            let halide_ms = frame["elapsed_ms"]
                .as_f64()
                .context("reference omitted frame timing")?;
            let gpu = self.wgpu.render_preview_rgba(width, height)?;
            ensure!(
                (gpu.width, gpu.height) == (width, height),
                "wgpu returned unexpected output dimensions"
            );
            let stats = metrics(&reference, &gpu.rgba)?;
            let expected_halide_mip = expected_mip(decoded.width, decoded.height, width, height);
            let pass = passed(&stats, self.min_psnr) && gpu.mip as usize == expected_halide_mip;
            let stem = format!("{name}-{width}x{height}");
            let halide_png = format!("{stem}-halide.png");
            let wgpu_png = format!("{stem}-wgpu.png");
            let difference_png = format!("{stem}-difference-x16.png");
            for (filename, rgba) in [
                (&halide_png, reference.as_slice()),
                (&wgpu_png, gpu.rgba.as_slice()),
            ] {
                image::save_buffer(
                    self.output.join(filename),
                    rgba,
                    width,
                    height,
                    image::ColorType::Rgba8,
                )?;
            }
            let difference: Vec<u8> = reference
                .as_slice()
                .chunks_exact(4)
                .zip(gpu.rgba.chunks_exact(4))
                .flat_map(|(a, b)| {
                    [
                        a[0].abs_diff(b[0]).saturating_mul(16),
                        a[1].abs_diff(b[1]).saturating_mul(16),
                        a[2].abs_diff(b[2]).saturating_mul(16),
                        255,
                    ]
                })
                .collect();
            image::save_buffer(
                self.output.join(&difference_png),
                &difference,
                width,
                height,
                image::ColorType::Rgba8,
            )?;
            eprintln!(
                "{stem}: PSNR {:?} dB, max delta {} LSB, {}",
                stats.psnr_db,
                stats.max_delta_lsb,
                if pass { "PASS" } else { "FAIL" }
            );
            self.cases.push(Case {
                name: stem,
                source: source.into(),
                encoding: decoded.encoding,
                source_size: [decoded.width, decoded.height],
                output_size: [width, height],
                wgpu_mip: gpu.mip as usize,
                expected_halide_mip,
                halide_ms,
                wgpu_ms: gpu.elapsed_ms,
                metrics: stats,
                passed: pass,
                halide_png,
                wgpu_png,
                difference_png,
            });
        }
        Ok(())
    }
}

fn self_test() -> Result<()> {
    let exact = metrics(&[0, 1, 2, 255], &[0, 1, 2, 255])?;
    assert!(exact.psnr_db.is_none() && passed(&exact, 65.0));
    assert!(serde_json::to_string(&exact)?.contains("\"psnr_db\":null"));
    let one = metrics(&[0, 0, 0, 255], &[1, 1, 1, 255])?;
    assert!((one.psnr_db.unwrap() - 48.1308036086791).abs() < 1e-9);
    assert!(!passed(&one, 65.0) && one.max_delta_lsb == 1 && one.differing_pixels == 1);
    let alpha = metrics(&[0, 0, 0, 255], &[0, 0, 0, 254])?;
    assert!(!passed(&alpha, 65.0));
    assert!(metrics(&[], &[]).is_err());
    assert!(metrics(&[0; 4], &[0; 3]).is_err());
    assert!(metrics(&[0; 3], &[0; 3]).is_err());
    for bad in ["NaN", "inf", "-1", "0", "abc", "1e999"] {
        assert!(options(["--min-psnr".into(), bad.into()].into_iter()).is_err());
    }
    assert!(options(["--reference".into()].into_iter()).is_err());
    assert!(options(["--worker".into(), "legacy-worker".into()].into_iter()).is_err());
    assert!(options(["--unknown".into()].into_iter()).is_err());
    let parsed = options(
        ["--image", "a.jpg", "--image", "b.dng"]
            .map(String::from)
            .into_iter(),
    )?;
    assert_eq!(parsed.images.len(), 2);
    assert_eq!(expected_mip(65, 33, 65, 33), 0);
    assert_eq!(expected_mip(64, 32, 32, 16), 0);
    assert_eq!(expected_mip(65, 33, 32, 16), 1);
    assert_eq!(expected_mip(257, 131, 32, 16), 3);
    assert_eq!(expected_mip(1, 1, 1, 1), 0);
    let src = synthetic(65, 3, SourceEncoding::LinearSrgb);
    assert_eq!(src.pixels_f16.len(), 65 * 3 * 8);
    assert!(src
        .pixels_f16
        .chunks_exact(8)
        .all(|p| p[6..8] == f16::ONE.to_bits().to_le_bytes()));
    eprintln!("wgpu_parity self-test passed");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["--help"] || args == ["-h"] {
        println!("{HELP}");
        return Ok(());
    }
    if args == ["--self-test"] {
        return self_test();
    }
    let opts = options(args.into_iter())?;
    for image in &opts.images {
        ensure!(image.is_file(), "image does not exist: {}", image.display());
    }
    let reference = fs::canonicalize(opts.reference.context(
        "--reference PATH is required; use the sourcepreview CLI, not pm-halide-worker",
    )?)
    .context("resolve existing SourcePreview reference CLI")?;
    let reference_sha256 = format!("{:x}", Sha256::digest(fs::read(&reference)?));
    let probe = Command::new(&reference)
        .arg("--probe")
        .output()
        .context("probe SourcePreview reference CLI")?;
    ensure!(
        probe.status.success(),
        "reference --probe failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let reference_metadata: serde_json::Value =
        serde_json::from_slice(&probe.stdout).context("invalid reference probe JSON")?;
    ensure!(
        reference_metadata["api"] == REFERENCE_API && reference_metadata["schema_version"] == 1,
        "--reference must be the sourcepreview CLI exposing {REFERENCE_API}"
    );
    fs::create_dir_all(&opts.output)?;
    let mut runner = Runner {
        reference: reference.clone(),
        wgpu: WgpuRenderEngine::new()?,
        output: fs::canonicalize(opts.output)?,
        min_psnr: opts.min_psnr,
        cases: Vec::new(),
    };
    for encoding in [SourceEncoding::GammaSrgb, SourceEncoding::LinearSrgb] {
        let label = if encoding == SourceEncoding::GammaSrgb {
            "gamma"
        } else {
            "linear"
        };
        for (width, height) in [(1, 1), (63, 37), (64, 35), (65, 33), (127, 67), (257, 131)] {
            let mut sizes = vec![(width, height)];
            for divisor in [2, 3, 4, 8] {
                let extent = ((width / divisor).max(1), (height / divisor).max(1));
                if !sizes.contains(&extent) {
                    sizes.push(extent);
                }
            }
            runner.source(
                &format!("synthetic-{label}-{width}x{height}"),
                "synthetic",
                &synthetic(width, height, encoding),
                &sizes,
            )?;
        }
        let mut gray = synthetic(17, 9, encoding);
        for pixel in gray.pixels_f16.chunks_exact_mut(8) {
            for channel in 0..3 {
                pixel[channel * 2..channel * 2 + 2]
                    .copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
            }
        }
        runner.source(
            &format!("constant-{label}-midgray"),
            "synthetic",
            &gray,
            &[(17, 9), (5, 3), (1, 1)],
        )?;
    }
    for (index, path) in opts.images.iter().enumerate() {
        let decoded = decode_file(path).with_context(|| format!("decode {}", path.display()))?;
        // Bound real-image output while retaining the original source and its complete mip pyramid.
        let scale = (1024.0 / f64::from(decoded.width.max(decoded.height))).min(1.0);
        let size = (
            (f64::from(decoded.width) * scale).round().max(1.0) as u32,
            (f64::from(decoded.height) * scale).round().max(1.0) as u32,
        );
        let mut sizes = vec![size];
        let small = ((size.0 / 3).max(1), (size.1 / 3).max(1));
        if !sizes.contains(&small) {
            sizes.push(small);
        }
        runner.source(
            &format!("image-{index}"),
            &path.to_string_lossy(),
            &decoded,
            &sizes,
        )?;
    }
    let passed = runner.cases.iter().all(|case| case.passed);
    let report = serde_json::json!({
        "schema_version": 1, "scope": "bare Halide SourcePreview vs wgpu source sampling; no RAW product tone mapping",
        "metric_channels": "RGB", "psnr_null_meaning": "zero RGB error; PSNR is positive infinity (JSON null)",
        "difference_png_scale": 16, "min_psnr_db": runner.min_psnr,
        "halide_reference": {"path": reference, "sha256": reference_sha256, "native": reference_metadata},
        "wgpu_adapter": runner.wgpu.backend_identity(),
        "passed": passed, "cases": runner.cases,
    });
    let report_path = runner.output.join("report.json");
    fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    println!(
        "{}",
        serde_json::json!({"report": report_path, "passed": passed})
    );
    if !passed {
        bail!(
            "wgpu source parity gate failed; see {}",
            report_path.display()
        );
    }
    Ok(())
}
