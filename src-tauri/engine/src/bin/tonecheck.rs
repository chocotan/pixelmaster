//! Real-RAW visual sweep for the complete grading chain.
//!
//! Usage:
//! cargo run -p pm-engine --release --bin tonecheck -- [RAW] [OUTPUT_DIR]

#[path = "tonecheck/provenance.rs"]
mod tonecheck_provenance;

use tonecheck_provenance::{HalideProvenance, PerformanceMeasurement, PinnedInput};

use anyhow::{Context, Result};
use image::{imageops, Rgba, RgbaImage};
use pm_engine::{
    decode_file_with_route, AdjustParams, CurvePreset, Engine, HalideEngine,
    HalideParameterSnapshot,
};
use pm_render_contract::{
    build_inpaint_bundle, ElementType, InpaintBundlePatch, MappingDescriptor, MappingRole,
    RenderExtent, RevisionSnapshot, SealedMemfd, SidecarKind, SidecarRevisions,
    AOT_PIPELINE_REVISION, RENDER_SCHEMA_REVISION,
};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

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
            name: "u6-final-combined",
            params: AdjustParams {
                texture: 20.0,
                clarity: 18.0,
                dehaze: 15.0,
                sharpen: 30.0,
                noise_reduction: 20.0,
                color_noise: 20.0,
                skin_smooth: 55.0,
                blemish: 20.0,
                keep_texture: 45.0,
                deoil: 25.0,
                skin_texture: 12.0,
                skin_glow: 18.0,
                skin_whiten: 12.0,
                skin_ruddy: 10.0,
                face_bright: 15.0,
                face_skin_uniform: 30.0,
                grain_amount: 45.0,
                grain_size: 1.8,
                vignette: -28.0,
                vignette_mid: 48.0,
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

struct SweepFrame {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    gpu_ms: f32,
    mip: u32,
}

const HALIDE_WARMUP_COUNT: usize = 1;

fn halide_measured_sequence_index(sample_index: usize) -> usize {
    HALIDE_WARMUP_COUNT + sample_index
}

enum SweepRenderer {
    Wgpu(Engine),
    Halide {
        engine: HalideEngine,
        source_id: u64,
        source_revision: u64,
        local_descriptor: MappingDescriptor,
        face_descriptor: MappingDescriptor,
        inpaint_descriptor: MappingDescriptor,
        export_schedule: bool,
    },
}

impl SweepRenderer {
    fn schedule_name(&self) -> &'static str {
        match self {
            Self::Wgpu(_) => "wgpu",
            Self::Halide {
                export_schedule: true,
                ..
            } => "halide-export",
            Self::Halide {
                export_schedule: false,
                ..
            } => "halide-preview",
        }
    }

    fn uses_halide_export_schedule(&self) -> bool {
        matches!(
            self,
            Self::Halide {
                export_schedule: true,
                ..
            }
        )
    }

    fn halide_worker_pid(&self) -> Result<u32> {
        match self {
            Self::Halide { engine, .. } => engine.worker_pid(),
            Self::Wgpu(_) => anyhow::bail!("wgpu sweep does not have a Halide worker process"),
        }
    }

    fn warm_up(
        &self,
        warmup_index: usize,
        preset: &Preset,
        width: u32,
        height: u32,
        local_mask: &[u8],
    ) -> Result<f32> {
        anyhow::ensure!(
            matches!(self, Self::Halide { .. }),
            "only the Halide sweep has an explicit warm-up phase"
        );
        Ok(self
            .render_sequence(warmup_index, preset, width, height, local_mask, false)?
            .gpu_ms)
    }

    fn render_sample(
        &self,
        sample_index: usize,
        preset: &Preset,
        width: u32,
        height: u32,
        local_mask: &[u8],
    ) -> Result<SweepFrame> {
        let sequence_index = if matches!(self, Self::Halide { .. }) {
            halide_measured_sequence_index(sample_index)
        } else {
            sample_index
        };
        self.render_sequence(sequence_index, preset, width, height, local_mask, true)
    }

    fn render_sequence(
        &self,
        sequence_index: usize,
        preset: &Preset,
        width: u32,
        height: u32,
        local_mask: &[u8],
        capture_pixels: bool,
    ) -> Result<SweepFrame> {
        match self {
            Self::Wgpu(engine) => {
                apply_curve(engine, preset.curve);
                if preset.local_mask {
                    engine.set_body_mask(width, height, local_mask);
                } else {
                    engine.set_body_mask(1, 1, &[0]);
                }
                let frame = engine.render_rgba(width, height, &preset.params)?;
                Ok(SweepFrame {
                    width: frame.width,
                    height: frame.height,
                    rgba: frame.rgba,
                    gpu_ms: frame.gpu_ms as f32,
                    mip: frame.mip,
                })
            }
            Self::Halide {
                engine,
                source_id,
                source_revision,
                local_descriptor,
                face_descriptor,
                inpaint_descriptor,
                export_schedule,
            } => {
                let curve_revision = 10 + sequence_index as u64;
                let curve_values = curve_lut(preset.curve, 256);
                let curve_bytes = curve_values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                let curve_descriptor = MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    256,
                    1,
                    4,
                    *source_id,
                    curve_revision,
                )?;
                let curve = SealedMemfd::create(
                    "pm-halide-tonecheck-curve",
                    curve_descriptor,
                    &curve_bytes,
                )?;
                engine.load_sidecar(SidecarKind::Curve, curve, *source_revision)?;
                let snapshot = RevisionSnapshot {
                    source_id: *source_id,
                    source_revision: *source_revision,
                    source_analysis_revision: 1,
                    ai_revision: inpaint_descriptor.revision,
                    geometry_revision: 0,
                    curve_revision,
                    sidecars: SidecarRevisions {
                        face_mask: face_descriptor.revision,
                        local_tone: local_descriptor.revision,
                        curve: curve_revision,
                        inpaint: inpaint_descriptor.revision,
                        ..SidecarRevisions::default()
                    },
                    schema_revision: RENDER_SCHEMA_REVISION,
                    aot_revision: AOT_PIPELINE_REVISION,
                    params_revision: sequence_index as u64 + 2,
                    generation: sequence_index as u64 + 2,
                };
                let parameters = HalideParameterSnapshot::new(
                    snapshot.params_revision,
                    preset.params,
                    [
                        (SidecarKind::FaceMask, *face_descriptor),
                        (SidecarKind::LocalTone, *local_descriptor),
                        (SidecarKind::Curve, curve_descriptor),
                        (SidecarKind::Inpaint, *inpaint_descriptor),
                    ],
                )?;
                let started = Instant::now();
                let mapping = if *export_schedule {
                    let extent = RenderExtent::preview(width, height)?;
                    let region = pm_render_contract::RenderRegion::export_tile(
                        extent, 0, 0, width, height, 0,
                    )?;
                    engine.request_adjusted_export_region(snapshot, region, parameters)?
                } else {
                    engine.request_adjusted_frame(
                        snapshot,
                        RenderExtent::preview(width, height)?,
                        parameters,
                    )?
                };
                let render_ms = started.elapsed().as_secs_f32() * 1000.0;
                let rgba = if capture_pixels {
                    mapping.as_slice().to_vec()
                } else {
                    Vec::new()
                };
                Ok(SweepFrame {
                    width,
                    height,
                    rgba,
                    gpu_ms: render_ms,
                    mip: 0,
                })
            }
        }
    }
}

fn curve_lut(setup: CurveSetup, samples: usize) -> Vec<f32> {
    fn sample_points(points: &[(f32, f32)], x: f32) -> f32 {
        let upper = points
            .iter()
            .position(|point| point.0 >= x)
            .unwrap_or(points.len() - 1);
        if upper == 0 {
            return points[0].1;
        }
        let lower = upper - 1;
        let span = (points[upper].0 - points[lower].0).max(1e-6);
        let t = ((x - points[lower].0) / span).clamp(0.0, 1.0);
        points[lower].1 + (points[upper].1 - points[lower].1) * t
    }

    let identity = [(0.0, 0.0), (1.0, 1.0)];
    let master: &[(f32, f32)] = match setup {
        CurveSetup::SCurve => &[(0.0, 0.0), (0.25, 0.18), (0.75, 0.82), (1.0, 1.0)],
        CurveSetup::Fade => &[(0.0, 0.06), (0.35, 0.32), (0.75, 0.78), (1.0, 0.96)],
        _ => &identity,
    };
    let red: &[(f32, f32)] = match setup {
        CurveSetup::RgbSplit => &[(0.0, 0.0), (0.45, 0.36), (1.0, 1.0)],
        _ => &identity,
    };
    let blue: &[(f32, f32)] = match setup {
        CurveSetup::RgbSplit => &[(0.0, 0.04), (0.55, 0.64), (1.0, 0.98)],
        _ => &identity,
    };
    let mut values = Vec::with_capacity(samples * 4);
    for sample in 0..samples {
        let x = sample as f32 / (samples - 1).max(1) as f32;
        values.extend([
            sample_points(master, x),
            sample_points(red, x),
            x,
            sample_points(blue, x),
        ]);
    }
    values
}

fn halide_renderer(
    worker: &Path,
    decoded: &pm_engine::DecodedImage,
    width: u32,
    height: u32,
    local_mask: &[u8],
) -> Result<SweepRenderer> {
    let source_id = 9_001;
    let source_revision = 1;
    let baseline = RevisionSnapshot {
        source_id,
        source_revision,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 1,
        generation: 1,
    };
    let engine = HalideEngine::spawn(worker)?;
    engine.load_decoded_source(decoded, baseline)?;
    let local_descriptor = MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::U8,
        width,
        height,
        1,
        source_id,
        5,
    )?;
    let local = SealedMemfd::create(
        "pm-halide-tonecheck-local-mask",
        local_descriptor,
        local_mask,
    )?;
    engine.load_sidecar(SidecarKind::LocalTone, local, source_revision)?;
    let face_descriptor = MappingDescriptor::tight(
        MappingRole::Sidecar,
        ElementType::U8,
        width,
        height,
        4,
        source_id,
        6,
    )?;
    let face_bytes = local_mask
        .iter()
        .flat_map(|coverage| [*coverage, 0, 0, 0])
        .collect::<Vec<_>>();
    let face = SealedMemfd::create(
        "pm-halide-tonecheck-face-mask",
        face_descriptor,
        &face_bytes,
    )?;
    engine.load_sidecar(SidecarKind::FaceMask, face, source_revision)?;

    let patch_width = decoded.width.min(1_024);
    let patch_height = decoded.height.min(1_024);
    let patch_x = (decoded.width - patch_width) / 2;
    let patch_y = (decoded.height - patch_height) / 2;
    let mut patch_rgba =
        vec![0u8; usize::try_from(u64::from(patch_width) * u64::from(patch_height) * 4)?];
    for y in 0..patch_height {
        for x in 0..patch_width {
            let offset =
                usize::try_from((u64::from(y) * u64::from(patch_width) + u64::from(x)) * 4)?;
            let covered = x >= 16 && y >= 16 && x + 16 < patch_width && y + 16 < patch_height;
            patch_rgba[offset..offset + 4].copy_from_slice(&[
                220,
                40,
                160,
                if covered { 255 } else { 0 },
            ]);
        }
    }
    let inpaint_bundle = build_inpaint_bundle(
        decoded.width,
        decoded.height,
        source_revision,
        &[InpaintBundlePatch {
            source_rect: [patch_x, patch_y, patch_width, patch_height],
            rgba: &patch_rgba,
        }],
    )?;
    let inpaint_descriptor = inpaint_bundle.mapping_descriptor(source_id, 7)?;
    let inpaint = SealedMemfd::create(
        "pm-halide-tonecheck-inpaint",
        inpaint_descriptor,
        &inpaint_bundle.bytes,
    )?;
    engine.load_sidecar(SidecarKind::Inpaint, inpaint, source_revision)?;
    Ok(SweepRenderer::Halide {
        engine,
        source_id,
        source_revision,
        local_descriptor,
        face_descriptor,
        inpaint_descriptor,
        export_schedule: std::env::var_os("PM_TONECHECK_EXPORT_SCHEDULE")
            .is_some_and(|value| value == "1"),
    })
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

fn is_preview_qualification_extent(width: u32, height: u32) -> bool {
    width == 4096 && height == 6141 && u64::from(width) * u64::from(height) == 25_153_536
}

fn halide_preview_total_budget_ms() -> Result<f32> {
    let mut preview_latency = false;
    for line in include_str!("../../../pm-halide-worker/halide/resource-budget.toml").lines() {
        let line = line.trim();
        if line.starts_with('[') {
            preview_latency = line == "[latency_ms]";
        } else if preview_latency {
            if let Some(value) = line.strip_prefix("maximum_total_p95 = ") {
                let value = value.trim_matches('"');
                return value
                    .strip_suffix("ms")
                    .unwrap_or(value)
                    .parse()
                    .context("preview latency budget must be numeric");
            }
        }
    }
    anyhow::bail!("resource budget is missing latency_ms.maximum_total_p95")
}

fn nearest_rank_p95(mut values: Vec<f32>) -> Result<f32> {
    anyhow::ensure!(!values.is_empty(), "tonecheck produced no latency samples");
    values.sort_by(f32::total_cmp);
    let rank = values.len().saturating_mul(95).div_ceil(100).max(1);
    Ok(values[rank - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halide_measurements_follow_the_unmeasured_warmup() {
        assert!(HALIDE_WARMUP_COUNT > 0);
        assert_eq!(halide_measured_sequence_index(0), HALIDE_WARMUP_COUNT);
        assert_eq!(halide_measured_sequence_index(23), 24);
    }

    #[test]
    fn only_the_near_limit_sony_extent_qualifies_for_preview_sla() {
        assert!(is_preview_qualification_extent(4096, 6141));
        assert!(!is_preview_qualification_extent(512, 768));
        assert!(!is_preview_qualification_extent(4096, 6140));
    }

    #[test]
    fn nearest_rank_p95_uses_only_the_supplied_measurements() {
        let measured = (1..=24).map(|value| value as f32).collect();
        assert_eq!(nearest_rank_p95(measured).unwrap(), 23.0);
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
        anyhow::ensure!(raw_path.is_file(), "RAW input is missing");
        std::fs::create_dir_all(&output_dir)
            .with_context(|| format!("create {}", output_dir.display()))?;

        let pinned_input = PinnedInput::snapshot(&raw_path)?;
        println!("decoding sealed input sha256={}", pinned_input.sha256());
        let decoded = decode_file_with_route(pinned_input.path(), &raw_path)?;
        if let Some(path) = std::env::var_os("PM_TONECHECK_DUMP_SOURCE") {
            std::fs::write(PathBuf::from(path), &decoded.pixels_f16)?;
        }
        let out_width = std::env::var("PM_TONECHECK_WIDTH")
            .ok()
            .map(|value| value.parse::<u32>())
            .transpose()
            .context("PM_TONECHECK_WIDTH must be an integer")?
            .unwrap_or(512);
        anyhow::ensure!(
            (1..=4096).contains(&out_width),
            "tonecheck width is out of range"
        );
        let out_height = ((decoded.height as f64 / decoded.width as f64) * out_width as f64)
            .round()
            .max(1.0) as u32;
        let local_mask = ellipse_mask(out_width, out_height);
        let save_frames =
            std::env::var_os("PM_TONECHECK_SAVE_FRAMES").is_none_or(|value| value != "0");
        let mut halide_provenance = None;
        let renderer = if let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") {
            let worker = PathBuf::from(worker);
            anyhow::ensure!(
                worker.is_file(),
                "PM_HALIDE_WORKER is missing: {}",
                worker.display()
            );
            let canonical_aot_dir = std::env::var_os("PM_HALIDE_CANONICAL_AOT_DIR")
                .map(PathBuf::from)
                .context(
                    "Halide tonecheck requires PM_HALIDE_CANONICAL_AOT_DIR for exact provenance",
                )?;
            let provenance = HalideProvenance::verify(&worker, &canonical_aot_dir)?;
            println!(
                "rendering through provenance-verified Halide worker sha256={}",
                provenance.worker_sha256()
            );
            let renderer = halide_renderer(
                provenance.measured_worker_path(),
                &decoded,
                out_width,
                out_height,
                &local_mask,
            )?;
            provenance.verify_measured_process(renderer.halide_worker_pid()?)?;
            halide_provenance = Some(provenance);
            renderer
        } else {
            let engine = Engine::new().await?;
            engine.load_source(&decoded);
            SweepRenderer::Wgpu(engine)
        };
        let is_halide = matches!(&renderer, SweepRenderer::Halide { .. });
        let is_halide_export = renderer.uses_halide_export_schedule();
        let presets = presets();
        let warmup_count = if is_halide {
            anyhow::ensure!(
                HALIDE_WARMUP_COUNT > 0,
                "Halide warmed-preview qualification requires an explicit warm-up"
            );
            for warmup_index in 0..HALIDE_WARMUP_COUNT {
                let preset = &presets[warmup_index % presets.len()];
                let warmup_ms =
                    renderer.warm_up(warmup_index, preset, out_width, out_height, &local_mask)?;
                println!(
                    "Halide U5 warm-up {}/{} completed in {warmup_ms:.3}ms (excluded)",
                    warmup_index + 1,
                    HALIDE_WARMUP_COUNT
                );
            }
            HALIDE_WARMUP_COUNT
        } else {
            0
        };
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
        let mut manifest = format!(
            "# schedule\t{}\n# warmup_count\t{warmup_count}\n# measured_sample_count\t{}\nindex\tname\tmean\tstddev\tnear_black\tnear_white\tred_mean\tgreen_mean\tblue_mean\tgpu_ms\tmip\n",
            renderer.schedule_name(),
            presets.len()
        );

        let mut render_latencies = Vec::with_capacity(presets.len());

        for (index, preset) in presets.into_iter().enumerate() {
            let frame =
                renderer.render_sample(index, &preset, out_width, out_height, &local_mask)?;
            render_latencies.push(frame.gpu_ms);
            let image = RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
                .context("valid rendered frame")?;
            let measurement = stats(&image);
            let filename = format!("{index:02}-{}.png", preset.name);
            if save_frames {
                image.save(output_dir.join(&filename))?;
            }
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
        std::fs::write(output_dir.join("manifest.tsv"), manifest)?;
        contact.save(output_dir.join("contact-sheet.png"))?;
        if let Some(provenance) = halide_provenance {
            let measured_sample_count = render_latencies.len();
            let p95 = nearest_rank_p95(render_latencies)?;
            let qualifies_preview =
                !is_halide_export && is_preview_qualification_extent(out_width, out_height);
            let budget = qualifies_preview
                .then(halide_preview_total_budget_ms)
                .transpose()?;
            let measured_process_executable_sha256 =
                provenance.verify_measured_process(renderer.halide_worker_pid()?)?;
            let report = provenance.performance_report(
                measured_process_executable_sha256,
                PerformanceMeasurement {
                    schedule: renderer.schedule_name(),
                    width: out_width,
                    height: out_height,
                    warmup_count,
                    measured_sample_count,
                    maximum_total_p95_budget_ms: budget,
                    measured_total_p95_ms: p95,
                    input_sha256: pinned_input.sha256().to_owned(),
                },
            )?;
            std::fs::write(
                output_dir.join("performance-report.json"),
                serde_json::to_vec_pretty(&report)?,
            )?;
            if is_halide_export {
                println!("Halide warmed export diagnostic p95={p95:.3}ms warmups={warmup_count}");
            } else if let Some(budget) = budget {
                println!(
                    "Halide warmed preview p95={p95:.3}ms budget={budget:.3}ms warmups={warmup_count}"
                );
                anyhow::ensure!(
                    p95 <= budget,
                    "Halide warmed preview p95 {p95:.3}ms exceeds {budget:.3}ms resource budget"
                );
            } else {
                println!(
                    "Halide warmed preview diagnostic p95={p95:.3}ms warmups={warmup_count} (non-qualifying extent {out_width}x{out_height})"
                );
            }
        }
        println!("wrote {}", output_dir.display());
        Ok(())
    })
}
