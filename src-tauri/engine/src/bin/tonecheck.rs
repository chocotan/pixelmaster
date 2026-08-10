//! Real-RAW visual sweep for the complete grading chain.
//!
//! Usage:
//! cargo run -p pm-engine --release --bin tonecheck -- [RAW] [OUTPUT_DIR]

use anyhow::{Context, Result};
use image::{imageops, Rgba, RgbaImage};
use pm_engine::{decode_file, AdjustParams, CurvePreset, Engine};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy)]
enum CurveSetup {
    Linear,
    SCurve,
    Fade,
    RgbSplit,
}

struct Preset {
    name: &'static str,
    params: AdjustParams,
    curve: CurveSetup,
    local_mask: bool,
}

#[derive(Clone, Copy)]
struct Stats {
    mean: f64,
    stddev: f64,
    near_black: f64,
    near_white: f64,
    red_mean: f64,
    green_mean: f64,
    blue_mean: f64,
}

fn stats(image: &RgbaImage) -> Stats {
    let count = (image.width() * image.height()).max(1) as f64;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    let mut near_black = 0u64;
    let mut near_white = 0u64;
    let mut channels = [0.0f64; 3];
    for pixel in image.pixels() {
        let rgb = [
            pixel[0] as f64 / 255.0,
            pixel[1] as f64 / 255.0,
            pixel[2] as f64 / 255.0,
        ];
        let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
        sum += luma;
        sum_sq += luma * luma;
        near_black += u64::from(luma <= 0.005);
        near_white += u64::from(luma >= 0.995);
        for channel in 0..3 {
            channels[channel] += rgb[channel];
        }
    }
    let mean = sum / count;
    Stats {
        mean,
        stddev: (sum_sq / count - mean * mean).max(0.0).sqrt(),
        near_black: near_black as f64 / count,
        near_white: near_white as f64 / count,
        red_mean: channels[0] / count,
        green_mean: channels[1] / count,
        blue_mean: channels[2] / count,
    }
}

fn presets() -> Vec<Preset> {
    let d = AdjustParams::default();
    let mut result = vec![
        Preset {
            name: "default-as-shot",
            params: d,
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "wb-cool-4000k",
            params: AdjustParams {
                kelvin: 4000.0,
                tint: -10.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "wb-warm-9000k",
            params: AdjustParams {
                kelvin: 9000.0,
                tint: 20.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "exposure-minus-2",
            params: AdjustParams {
                exposure: -2.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "exposure-plus-highlight-recovery",
            params: AdjustParams {
                exposure: 1.5,
                highlights: -100.0,
                whites: -45.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "contrast-plus-brightness",
            params: AdjustParams {
                contrast: 60.0,
                brightness: 25.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "contrast-flat",
            params: AdjustParams {
                contrast: -65.0,
                brightness: 10.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "four-zone-recovery",
            params: AdjustParams {
                highlights: -100.0,
                shadows: 100.0,
                whites: -70.0,
                blacks: 45.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "levels-master",
            params: AdjustParams {
                levels_in_black: 0.035,
                levels_in_white: 0.96,
                levels_gamma: 1.25,
                levels_out_black: 0.015,
                levels_out_white: 0.985,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "curve-s",
            params: d,
            curve: CurveSetup::SCurve,
            local_mask: false,
        },
        Preset {
            name: "curve-fade",
            params: d,
            curve: CurveSetup::Fade,
            local_mask: false,
        },
        Preset {
            name: "curve-rgb-split",
            params: d,
            curve: CurveSetup::RgbSplit,
            local_mask: false,
        },
        Preset {
            name: "vibrance-color",
            params: AdjustParams {
                vibrance: 70.0,
                saturation: 15.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "detail-dehaze",
            params: AdjustParams {
                texture: 45.0,
                clarity: 35.0,
                dehaze: 55.0,
                sharpen: 65.0,
                sharpen_radius: 1.1,
                sharpen_detail: 45.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "denoise",
            params: AdjustParams {
                noise_reduction: 70.0,
                color_noise: 70.0,
                sharpen: 25.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "color-grading-teal-orange",
            params: AdjustParams {
                cg_sh_h: 210.0,
                cg_sh_s: 35.0,
                cg_sh_l: -8.0,
                cg_mid_h: 28.0,
                cg_mid_s: 12.0,
                cg_hi_h: 42.0,
                cg_hi_s: 30.0,
                cg_hi_l: 8.0,
                cg_blend: 45.0,
                cg_balance: 5.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "calibration-primary-shift",
            params: AdjustParams {
                calib_rh: 35.0,
                calib_rs: 25.0,
                calib_gh: -20.0,
                calib_gs: 15.0,
                calib_bh: 30.0,
                calib_bs: -15.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "grain-vignette",
            params: AdjustParams {
                grain_amount: 35.0,
                grain_size: 1.2,
                vignette: -35.0,
                vignette_mid: 55.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "local-subject",
            params: AdjustParams {
                lt_mask: 1.0,
                lt_exposure: 0.8,
                lt_shadows: 25.0,
                lt_clarity: 15.0,
                lt_vibrance: 12.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: true,
        },
        Preset {
            name: "local-background",
            params: AdjustParams {
                lt_mask: 2.0,
                lt_exposure: -0.65,
                lt_dehaze: 20.0,
                lt_saturation: -20.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: true,
        },
    ];

    let mut levels_rgb = d.levels_rgb;
    levels_rgb[0] = [0.02, 0.98, 1.10, 0.0, 0.96];
    levels_rgb[2] = [0.0, 1.0, 0.90, 0.02, 1.0];
    result.insert(
        9,
        Preset {
            name: "levels-rgb",
            params: AdjustParams { levels_rgb, ..d },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
    );

    let mut hsl = d.hsl;
    hsl[0] = [8.0, -8.0, 6.0];
    hsl[1] = [-6.0, 20.0, 12.0];
    hsl[2] = [-5.0, -15.0, 8.0];
    hsl[3] = [12.0, 18.0, -8.0];
    hsl[4] = [-8.0, 12.0, 5.0];
    hsl[5] = [10.0, 24.0, -10.0];
    hsl[6] = [-10.0, 10.0, 0.0];
    hsl[7] = [6.0, 12.0, 4.0];
    result.insert(
        14,
        Preset {
            name: "hsl-eight-sector",
            params: AdjustParams { hsl, ..d },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
    );

    let mut ce_selections = d.ce_selections;
    ce_selections[0] = [
        1.0, 22.0, 70.0, 48.0, 16.0, 45.0, 35.0, 45.0, -8.0, 18.0, 8.0, 25.0,
    ];
    ce_selections[1] = [
        1.0, 225.0, 55.0, 38.0, 20.0, 50.0, 40.0, 50.0, 10.0, 20.0, -8.0, 15.0,
    ];
    result.insert(
        16,
        Preset {
            name: "color-editor-two-selections",
            params: AdjustParams { ce_selections, ..d },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
    );
    result.insert(
        17,
        Preset {
            name: "color-editor-mask",
            params: AdjustParams {
                ce_selections,
                ce_show_mask: 1.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
    );
    result
}

fn apply_curve(engine: &Engine, setup: CurveSetup) {
    for channel in 0..4 {
        engine.set_curve_points(channel, &[(0.0, 0.0), (1.0, 1.0)]);
    }
    match setup {
        CurveSetup::Linear => {}
        CurveSetup::SCurve => engine.set_curve(CurvePreset::SCurve),
        CurveSetup::Fade => engine.set_curve(CurvePreset::Fade),
        CurveSetup::RgbSplit => {
            engine.set_curve_points(1, &[(0.0, 0.0), (0.45, 0.36), (1.0, 1.0)]);
            engine.set_curve_points(3, &[(0.0, 0.04), (0.55, 0.64), (1.0, 0.98)]);
        }
    }
}

fn ellipse_mask(width: u32, height: u32) -> Vec<u8> {
    let mut mask = vec![0u8; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / width.max(1) as f32;
            let v = y as f32 / height.max(1) as f32;
            let dx = (u - 0.49) / 0.25;
            let dy = (v - 0.52) / 0.48;
            let distance = (dx * dx + dy * dy).sqrt();
            let value = ((1.08 - distance) / 0.16).clamp(0.0, 1.0);
            mask[(y * width + x) as usize] = (value * 255.0).round() as u8;
        }
    }
    mask
}

const DIGITS: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111],
    [0b010, 0b110, 0b010, 0b010, 0b111],
    [0b111, 0b001, 0b111, 0b100, 0b111],
    [0b111, 0b001, 0b111, 0b001, 0b111],
    [0b101, 0b101, 0b111, 0b001, 0b001],
    [0b111, 0b100, 0b111, 0b001, 0b111],
    [0b111, 0b100, 0b111, 0b101, 0b111],
    [0b111, 0b001, 0b010, 0b010, 0b010],
    [0b111, 0b101, 0b111, 0b101, 0b111],
    [0b111, 0b101, 0b111, 0b001, 0b111],
];

fn draw_index(image: &mut RgbaImage, index: usize, x: u32, y: u32) {
    let digits = if index >= 10 {
        vec![index / 10, index % 10]
    } else {
        vec![index]
    };
    for (position, digit) in digits.into_iter().enumerate() {
        for (row, bits) in DIGITS[digit].into_iter().enumerate() {
            for column in 0..3 {
                if bits & (1 << (2 - column)) == 0 {
                    continue;
                }
                for sy in 0..3 {
                    for sx in 0..3 {
                        image.put_pixel(
                            x + position as u32 * 13 + column * 3 + sx,
                            y + row as u32 * 3 + sy,
                            Rgba([255, 255, 255, 255]),
                        );
                    }
                }
            }
        }
    }
}

fn default_raw() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../example-arw/DSC08947.ARW")
}

fn main() -> Result<()> {
    pollster::block_on(async {
        let args: Vec<_> = std::env::args_os().collect();
        let raw_path = args.get(1).map(PathBuf::from).unwrap_or_else(default_raw);
        let output_dir = args
            .get(2)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/tmp/pixelmaster-tonecheck"));
        anyhow::ensure!(
            raw_path.is_file(),
            "RAW input is missing: {}",
            raw_path.display()
        );
        std::fs::create_dir_all(&output_dir)
            .with_context(|| format!("create {}", output_dir.display()))?;

        println!("decoding {}", raw_path.display());
        let decoded = decode_file(&raw_path)?;
        let out_width = 512u32;
        let out_height = ((decoded.height as f64 / decoded.width as f64) * out_width as f64)
            .round()
            .max(1.0) as u32;
        let engine = Engine::new().await?;
        engine.load_source(&decoded);
        let local_mask = ellipse_mask(out_width, out_height);
        let presets = presets();
        let thumb_width = 192u32;
        let thumb_height =
            ((out_height as f64 / out_width as f64) * thumb_width as f64).round() as u32;
        let columns = 4u32;
        let rows = (presets.len() as u32).div_ceil(columns);
        let cell_width = thumb_width + 8;
        let cell_height = thumb_height + 30;
        let mut contact = RgbaImage::from_pixel(
            columns * cell_width + 8,
            rows * cell_height + 8,
            Rgba([238, 240, 244, 255]),
        );
        let mut manifest = String::from(
            "index\tname\tmean\tstddev\tnear_black\tnear_white\tred_mean\tgreen_mean\tblue_mean\tgpu_ms\tmip\n",
        );

        for (index, preset) in presets.into_iter().enumerate() {
            apply_curve(&engine, preset.curve);
            if preset.local_mask {
                engine.set_body_mask(out_width, out_height, &local_mask);
            } else {
                engine.set_body_mask(1, 1, &[0]);
            }
            let frame = engine.render_rgba(out_width, out_height, &preset.params)?;
            let image = RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
                .context("valid rendered frame")?;
            let measurement = stats(&image);
            let filename = format!("{index:02}-{}.png", preset.name);
            image.save(output_dir.join(&filename))?;
            writeln!(
                manifest,
                "{index}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.3}\t{}",
                preset.name,
                measurement.mean,
                measurement.stddev,
                measurement.near_black,
                measurement.near_white,
                measurement.red_mean,
                measurement.green_mean,
                measurement.blue_mean,
                frame.gpu_ms,
                frame.mip,
            )?;
            let thumb = imageops::resize(
                &image,
                thumb_width,
                thumb_height,
                imageops::FilterType::Triangle,
            );
            let column = index as u32 % columns;
            let row = index as u32 / columns;
            let origin_x = 8 + column * cell_width;
            let origin_y = 8 + row * cell_height;
            imageops::overlay(
                &mut contact,
                &thumb,
                origin_x.into(),
                (origin_y + 22).into(),
            );
            for yy in origin_y..origin_y + 22 {
                for xx in origin_x..origin_x + thumb_width {
                    contact.put_pixel(xx, yy, Rgba([28, 31, 38, 255]));
                }
            }
            draw_index(&mut contact, index, origin_x + 6, origin_y + 3);
            println!(
                "{index:02} {:<30} mean={:.3} black={:.4}% white={:.4}% gpu={:.2}ms",
                preset.name,
                measurement.mean,
                measurement.near_black * 100.0,
                measurement.near_white * 100.0,
                frame.gpu_ms,
            );
        }
        engine.set_body_mask(1, 1, &[0]);
        std::fs::write(output_dir.join("manifest.tsv"), manifest)?;
        contact.save(output_dir.join("contact-sheet.png"))?;
        println!("wrote {}", output_dir.display());
        Ok(())
    })
}
