//! Real-RAW visual sweep for the complete grading chain.
//!
//! Usage:
//! cargo run -p pm-engine --release --bin tonecheck -- [RAW] [OUTPUT_DIR]

#[path = "tonecheck/provenance.rs"]
mod tonecheck_provenance;

use tonecheck_provenance::{HalideProvenance, PerformanceMeasurement, PinnedInput};

use anyhow::{Context, Result};
use image::{imageops, Rgba, RgbaImage};
use pm_engine::visual_regression::{
    ellipse_mask_value, load_visual_suite, publish_visual_render_session, LoadedVisualSuite,
    VisualCurve,
};
use pm_engine::{
    decode_file_with_route, AdjustParams, HalideEngine, HalideParameterSnapshot,
    PinnedWorkerExecutable,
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
    name: String,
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
            name: "default-as-shot".into(),
            params: d,
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "wb-cool-4000k".into(),
            params: AdjustParams {
                kelvin: 4000.0,
                tint: -10.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "wb-warm-9000k".into(),
            params: AdjustParams {
                kelvin: 9000.0,
                tint: 20.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "exposure-minus-2".into(),
            params: AdjustParams {
                exposure: -2.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "exposure-plus-highlight-recovery".into(),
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
            name: "contrast-plus-brightness".into(),
            params: AdjustParams {
                contrast: 60.0,
                brightness: 25.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "contrast-flat".into(),
            params: AdjustParams {
                contrast: -65.0,
                brightness: 10.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "four-zone-recovery".into(),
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
            name: "levels-master".into(),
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
            name: "curve-s".into(),
            params: d,
            curve: CurveSetup::SCurve,
            local_mask: false,
        },
        Preset {
            name: "curve-fade".into(),
            params: d,
            curve: CurveSetup::Fade,
            local_mask: false,
        },
        Preset {
            name: "curve-rgb-split".into(),
            params: d,
            curve: CurveSetup::RgbSplit,
            local_mask: false,
        },
        Preset {
            name: "vibrance-color".into(),
            params: AdjustParams {
                vibrance: 70.0,
                saturation: 15.0,
                ..d
            },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
        Preset {
            name: "detail-dehaze".into(),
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
            name: "denoise".into(),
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
            name: "color-grading-teal-orange".into(),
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
            name: "calibration-primary-shift".into(),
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
            name: "u6-final-combined".into(),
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
            name: "local-subject".into(),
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
            name: "local-background".into(),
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
            name: "levels-rgb".into(),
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
            name: "hsl-eight-sector".into(),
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
            name: "color-editor-two-selections".into(),
            params: AdjustParams { ce_selections, ..d },
            curve: CurveSetup::Linear,
            local_mask: false,
        },
    );
    result.insert(
        17,
        Preset {
            name: "color-editor-mask".into(),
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

fn presets_from_visual_suite(loaded: &LoadedVisualSuite) -> Vec<Preset> {
    loaded
        .suite
        .cases
        .iter()
        .map(|case| Preset {
            name: case.id.clone(),
            params: case.params,
            curve: match case.curve {
                VisualCurve::Linear => CurveSetup::Linear,
                VisualCurve::SCurve => CurveSetup::SCurve,
                VisualCurve::Fade => CurveSetup::Fade,
                VisualCurve::RgbSplit => CurveSetup::RgbSplit,
            },
            local_mask: case.local_mask,
        })
        .collect()
}

fn ellipse_mask(width: u32, height: u32) -> Vec<u8> {
    let mut mask = vec![0u8; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            mask[(y * width + x) as usize] = ellipse_mask_value(x, y, width, height);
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

struct SweepRenderer {
    engine: HalideEngine,
    source_id: u64,
    source_revision: u64,
    local_descriptor: MappingDescriptor,
    face_descriptor: MappingDescriptor,
    inpaint_descriptor: MappingDescriptor,
    export_schedule: bool,
}

impl SweepRenderer {
    fn schedule_name(&self) -> &'static str {
        if self.export_schedule {
            "halide-export"
        } else {
            "halide-preview"
        }
    }

    fn uses_halide_export_schedule(&self) -> bool {
        self.export_schedule
    }

    fn halide_worker_pid(&self) -> Result<u32> {
        self.engine.worker_pid()
    }

    fn warm_up(
        &self,
        warmup_index: usize,
        preset: &Preset,
        width: u32,
        height: u32,
        local_mask: &[u8],
    ) -> Result<f32> {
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
        let sequence_index = halide_measured_sequence_index(sample_index);
        self.render_sequence(sequence_index, preset, width, height, local_mask, true)
    }

    fn render_sequence(
        &self,
        sequence_index: usize,
        preset: &Preset,
        width: u32,
        height: u32,
        _local_mask: &[u8],
        capture_pixels: bool,
    ) -> Result<SweepFrame> {
        anyhow::ensure!(
            preset.local_mask == (preset.params.lt_mask > 0.5),
            "tonecheck preset local-mask declaration disagrees with lt_mask"
        );
        let SweepRenderer {
            engine,
            source_id,
            source_revision,
            local_descriptor,
            face_descriptor,
            inpaint_descriptor,
            export_schedule,
        } = self;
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
        let curve =
            SealedMemfd::create("pm-halide-tonecheck-curve", curve_descriptor, &curve_bytes)?;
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
            let region =
                pm_render_contract::RenderRegion::export_tile(extent, 0, 0, width, height, 0)?;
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
    worker: PinnedWorkerExecutable,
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
    let engine = HalideEngine::spawn_pinned(worker)?;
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
    Ok(SweepRenderer {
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

fn enforce_qualification_budget(p95: f32, budget: Option<f32>) -> Result<()> {
    if let Some(budget) = budget {
        anyhow::ensure!(
            p95 <= budget,
            "Halide warmed preview p95 {p95:.3}ms exceeds {budget:.3}ms resource budget"
        );
    }
    Ok(())
}

fn publish_qualified_performance_report(
    output_dir: &Path,
    bytes: &[u8],
    p95: f32,
    budget: Option<f32>,
) -> Result<()> {
    enforce_qualification_budget(p95, budget)?;
    let final_path = output_dir.join("performance-report.json");
    let temporary_path = output_dir.join(format!(
        ".performance-report.json.{}.tmp",
        std::process::id()
    ));
    std::fs::write(&temporary_path, bytes)?;
    std::fs::rename(&temporary_path, &final_path)?;
    Ok(())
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

    #[test]
    fn qualifying_report_is_published_only_after_the_budget_passes() {
        let temp_root = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&temp_root).unwrap();
        let root = temp_root.join(format!(
            "pixelmaster-tonecheck-report-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let report = root.join("performance-report.json");

        assert!(publish_qualified_performance_report(&root, b"failure", 51.0, Some(50.0)).is_err());
        assert!(!report.exists());
        assert!(std::fs::read_dir(&root).unwrap().all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".tmp")));

        publish_qualified_performance_report(&root, b"pass", 49.0, Some(50.0)).unwrap();
        assert_eq!(std::fs::read(&report).unwrap(), b"pass");
        std::fs::remove_dir_all(root).unwrap();
    }
}

fn default_raw() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../example-arw/DSC08947.ARW")
}

struct TonecheckArguments {
    raw_path: PathBuf,
    output_dir: PathBuf,
    preset_manifest: Option<PathBuf>,
}

fn default_output_dir() -> PathBuf {
    let build_root = std::env::var_os("PM_BUILD_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("build")
        });
    build_root.join("tonecheck")
}

fn parse_arguments() -> Result<TonecheckArguments> {
    let mut positional = Vec::new();
    let mut preset_manifest = None;
    let mut arguments = std::env::args_os().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == "--preset-manifest" {
            anyhow::ensure!(
                preset_manifest.is_none(),
                "duplicate --preset-manifest option"
            );
            preset_manifest = Some(
                arguments
                    .next()
                    .map(PathBuf::from)
                    .context("--preset-manifest requires a path")?,
            );
        } else if argument.to_string_lossy().starts_with("--") {
            anyhow::bail!("unknown tonecheck option: {}", argument.to_string_lossy());
        } else {
            positional.push(PathBuf::from(argument));
        }
    }
    anyhow::ensure!(
        positional.len() <= 2,
        "tonecheck accepts at most RAW and output paths"
    );
    Ok(TonecheckArguments {
        raw_path: positional.first().cloned().unwrap_or_else(default_raw),
        output_dir: positional
            .get(1)
            .cloned()
            .unwrap_or_else(default_output_dir),
        preset_manifest,
    })
}

#[cfg(unix)]
fn restrict_private_output_umask() {
    // SAFETY: tonecheck is single-threaded here, before it creates output files
    // or starts the worker process. The process-local umask only tightens modes.
    unsafe {
        libc::umask(0o077);
    }
}

#[cfg(not(unix))]
fn restrict_private_output_umask() {}

#[cfg(unix)]
fn set_private_directory(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
        .with_context(|| format!("chmod 0700 {}", path.display()))
}

#[cfg(not(unix))]
fn set_private_directory(_path: &Path) -> Result<()> {
    Ok(())
}

#[cfg(unix)]
fn set_private_file(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("chmod 0600 {}", path.display()))
}

#[cfg(not(unix))]
fn set_private_file(_path: &Path) -> Result<()> {
    Ok(())
}

fn main() -> Result<()> {
    restrict_private_output_umask();
    let arguments = parse_arguments()?;
    let raw_path = arguments.raw_path;
    let output_dir = arguments.output_dir;
    let visual_suite = arguments
        .preset_manifest
        .as_deref()
        .map(load_visual_suite)
        .transpose()?;
    anyhow::ensure!(raw_path.is_file(), "RAW input is missing");
    std::fs::create_dir_all(&output_dir)
        .with_context(|| format!("create {}", output_dir.display()))?;
    set_private_directory(&output_dir)?;

    let pinned_input = PinnedInput::snapshot(&raw_path)?;
    if let Some(loaded) = &visual_suite {
        anyhow::ensure!(
            pinned_input.sha256() == loaded.suite.input_sha256,
            "visual suite input SHA-256 does not match sealed RAW"
        );
    }
    println!("decoding sealed input sha256={}", pinned_input.sha256());
    let decoded = decode_file_with_route(pinned_input.path(), &raw_path)?;
    if let Some(path) = std::env::var_os("PM_TONECHECK_DUMP_SOURCE") {
        let path = PathBuf::from(path);
        std::fs::write(&path, &decoded.pixels_f16)?;
        set_private_file(&path)?;
    }
    let configured_width = std::env::var("PM_TONECHECK_WIDTH")
        .ok()
        .map(|value| value.parse::<u32>())
        .transpose()
        .context("PM_TONECHECK_WIDTH must be an integer")?;
    if let (Some(width), Some(loaded)) = (configured_width, &visual_suite) {
        anyhow::ensure!(
            width == loaded.suite.render_width,
            "PM_TONECHECK_WIDTH does not match visual suite render_width"
        );
    }
    let out_width = visual_suite
        .as_ref()
        .map(|loaded| loaded.suite.render_width)
        .or(configured_width)
        .unwrap_or(512);
    anyhow::ensure!(
        (1..=4096).contains(&out_width),
        "tonecheck width is out of range"
    );
    let out_height = ((decoded.height as f64 / decoded.width as f64) * out_width as f64)
        .round()
        .max(1.0) as u32;
    let local_mask = ellipse_mask(out_width, out_height);
    let save_frames = std::env::var_os("PM_TONECHECK_SAVE_FRAMES").is_none_or(|value| value != "0");
    anyhow::ensure!(
        visual_suite.is_none() || save_frames,
        "visual suite rendering requires PM_TONECHECK_SAVE_FRAMES=1"
    );
    let worker = std::env::var_os("PM_HALIDE_WORKER")
        .map(PathBuf::from)
        .context("tonecheck requires PM_HALIDE_WORKER; the retired wgpu path has been deleted")?;
    anyhow::ensure!(
        worker.is_file(),
        "PM_HALIDE_WORKER is missing: {}",
        worker.display()
    );
    let canonical_aot_dir = std::env::var_os("PM_HALIDE_CANONICAL_AOT_DIR")
        .map(PathBuf::from)
        .context("Halide tonecheck requires PM_HALIDE_CANONICAL_AOT_DIR for exact provenance")?;
    let mut provenance = HalideProvenance::verify(&worker, &canonical_aot_dir)?;
    println!(
        "rendering through provenance-verified Halide worker sha256={}",
        provenance.worker_sha256()
    );
    let renderer = halide_renderer(
        provenance.take_measured_worker()?,
        &decoded,
        out_width,
        out_height,
        &local_mask,
    )?;
    provenance.verify_worker_process(renderer.halide_worker_pid()?)?;
    let halide_provenance = Some(provenance);
    let is_halide_export = renderer.uses_halide_export_schedule();
    let presets = visual_suite
        .as_ref()
        .map(presets_from_visual_suite)
        .unwrap_or_else(presets);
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
    let warmup_count = HALIDE_WARMUP_COUNT;
    let thumb_width = 192u32;
    let thumb_height = ((out_height as f64 / out_width as f64) * thumb_width as f64).round() as u32;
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
    let mut visual_frames = Vec::new();

    for (index, preset) in presets.into_iter().enumerate() {
        let frame = renderer.render_sample(index, &preset, out_width, out_height, &local_mask)?;
        render_latencies.push(frame.gpu_ms);
        let image = RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
            .context("valid rendered frame")?;
        let measurement = stats(&image);
        let filename = format!("{index:02}-{}.png", preset.name);
        if save_frames {
            let path = output_dir.join(&filename);
            image.save(&path)?;
            set_private_file(&path)?;
        }
        if visual_suite.is_some() {
            visual_frames.push((preset.name.clone(), filename.clone()));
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
    let manifest_path = output_dir.join("manifest.tsv");
    std::fs::write(&manifest_path, manifest)?;
    set_private_file(&manifest_path)?;
    let contact_path = output_dir.join("contact-sheet.png");
    contact.save(&contact_path)?;
    set_private_file(&contact_path)?;
    if let Some(provenance) = halide_provenance {
        let measured_sample_count = render_latencies.len();
        let p95 = nearest_rank_p95(render_latencies)?;
        let qualifies_preview =
            !is_halide_export && is_preview_qualification_extent(out_width, out_height);
        let budget = qualifies_preview
            .then(halide_preview_total_budget_ms)
            .transpose()?;
        let measured_process = provenance.verify_measured_process(renderer.halide_worker_pid()?)?;
        let report = provenance.performance_report(
            measured_process,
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
        let report_bytes = serde_json::to_vec_pretty(&report)?;
        publish_qualified_performance_report(&output_dir, &report_bytes, p95, budget)?;
        set_private_file(&output_dir.join("performance-report.json"))?;
        if is_halide_export {
            println!("Halide warmed export diagnostic p95={p95:.3}ms warmups={warmup_count}");
        } else if let Some(budget) = budget {
            println!(
                "Halide warmed preview p95={p95:.3}ms budget={budget:.3}ms warmups={warmup_count}"
            );
        } else {
            println!(
                "Halide warmed preview diagnostic p95={p95:.3}ms warmups={warmup_count} (non-qualifying extent {out_width}x{out_height})"
            );
        }
    }
    if let Some(loaded) = &visual_suite {
        let backend = std::env::var("PM_VISUAL_BACKEND")
            .context("visual suite rendering requires PM_VISUAL_BACKEND")?;
        publish_visual_render_session(&output_dir, loaded, &backend, &visual_frames)?;
    }
    println!("wrote {}", output_dir.display());
    Ok(())
}
