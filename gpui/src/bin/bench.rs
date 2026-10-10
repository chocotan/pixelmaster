use anyhow::{Context, Result};
use pm_engine::{decode_file, encode_jpeg_turbo, AdjustParams, CurvePreset, ProductHalideEngine};
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

const RUNS: usize = 5;
const BATCH_SIZE: usize = 100;
const PREVIEW_EDGE: u32 = 1536;
const FINAL_EDGE: u32 = 4096;
const JPEG_QUALITY: u8 = 95;
const PREVIEW_P95_LIMIT_MS: f64 = 150.0;
const FINAL_P95_LIMIT_MS: f64 = 1_000.0;
const BATCH_TOTAL_LIMIT_MS: f64 = 300_000.0;

#[derive(Clone, Copy)]
struct Control {
    name: &'static str,
    apply: fn(&mut AdjustParams),
}

#[derive(Clone, Copy)]
struct Sample {
    e2e_ms: f64,
    gpu_ms: f64,
}

#[derive(Default, Clone, Copy)]
struct Summary {
    median_ms: f64,
    p95_ms: f64,
    median_gpu_ms: f64,
}

#[derive(Default, Clone, Copy)]
struct BatchStage {
    total_ms: f64,
    average_ms: f64,
}

#[derive(Default, Clone, Copy)]
struct BatchSummary {
    total_ms: f64,
    decode: BatchStage,
    load: BatchStage,
    render: BatchStage,
    jpeg: BatchStage,
}

struct BatchRow {
    index: usize,
    decode_ms: f64,
    load_ms: f64,
    render_ms: f64,
    gpu_ms: f64,
    jpeg_ms: f64,
    total_ms: f64,
}

#[derive(Default)]
struct XorShift(u64);

impl XorShift {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x as u32) as f32 / u32::MAX as f32
    }

    fn signed(&mut self, range: f32) -> f32 {
        (self.next_f32() * 2.0 - 1.0) * range
    }
}

fn controls() -> [Control; 13] {
    [
        Control {
            name: "exposure",
            apply: |p| p.exposure = 1.0,
        },
        Control {
            name: "contrast",
            apply: |p| p.contrast = 50.0,
        },
        Control {
            name: "highlights",
            apply: |p| p.highlights = -50.0,
        },
        Control {
            name: "shadows",
            apply: |p| p.shadows = 50.0,
        },
        Control {
            name: "whites",
            apply: |p| p.whites = 35.0,
        },
        Control {
            name: "blacks",
            apply: |p| p.blacks = -35.0,
        },
        Control {
            name: "texture",
            apply: |p| p.texture = 40.0,
        },
        Control {
            name: "clarity",
            apply: |p| p.clarity = 40.0,
        },
        Control {
            name: "dehaze",
            apply: |p| p.dehaze = 40.0,
        },
        Control {
            name: "vibrance",
            apply: |p| p.vibrance = 50.0,
        },
        Control {
            name: "saturation",
            apply: |p| p.saturation = 35.0,
        },
        Control {
            name: "brightness",
            apply: |p| p.brightness = 25.0,
        },
        Control {
            name: "white_balance",
            apply: |p| p.temperature = 35.0,
        },
    ]
}

fn dimensions_for_edge(width: u32, height: u32, edge: u32) -> (u32, u32) {
    if width >= height {
        (
            edge,
            ((height as u64 * edge as u64) / width as u64).max(1) as u32,
        )
    } else {
        (
            ((width as u64 * edge as u64) / height as u64).max(1) as u32,
            edge,
        )
    }
}

fn summarize(samples: &[Sample]) -> Summary {
    let mut e2e = samples.iter().map(|s| s.e2e_ms).collect::<Vec<_>>();
    let mut gpu = samples.iter().map(|s| s.gpu_ms).collect::<Vec<_>>();
    e2e.sort_by(f64::total_cmp);
    gpu.sort_by(f64::total_cmp);
    Summary {
        median_ms: e2e[e2e.len() / 2],
        p95_ms: e2e[e2e.len() - 1],
        median_gpu_ms: gpu[gpu.len() / 2],
    }
}

fn sample_render(
    engine: &ProductHalideEngine,
    params: &AdjustParams,
    width: u32,
    height: u32,
    curve: bool,
) -> Result<Sample> {
    let started = Instant::now();
    if curve {
        engine
            .set_curve(CurvePreset::SCurve)
            .context("set S-curve")?;
    }
    let frame = engine
        .render_rgba(width, height, params)
        .with_context(|| format!("render {width}x{height}"))?;
    Ok(Sample {
        e2e_ms: started.elapsed().as_secs_f64() * 1000.0,
        gpu_ms: frame.gpu_ms,
    })
}

fn measure_control(
    engine: &ProductHalideEngine,
    control: Option<Control>,
    width: u32,
    height: u32,
) -> Result<Summary> {
    engine
        .set_curve(CurvePreset::Linear)
        .context("reset curve")?;
    let mut samples = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let mut params = AdjustParams::default();
        let curve = control.is_none();
        if let Some(control) = control {
            (control.apply)(&mut params);
        }
        samples.push(sample_render(engine, &params, width, height, curve)?);
    }
    Ok(summarize(&samples))
}

fn random_params(rng: &mut XorShift) -> AdjustParams {
    AdjustParams {
        exposure: rng.signed(1.5),
        contrast: rng.signed(60.0),
        highlights: rng.signed(60.0),
        shadows: rng.signed(60.0),
        whites: rng.signed(45.0),
        blacks: rng.signed(45.0),
        texture: rng.signed(35.0),
        clarity: rng.signed(35.0),
        dehaze: rng.signed(35.0),
        vibrance: rng.signed(50.0),
        saturation: rng.signed(35.0),
        brightness: rng.signed(25.0),
        temperature: rng.signed(35.0),
        ..AdjustParams::default()
    }
}

fn run_batch(engine: &ProductHalideEngine, raw: &Path) -> Result<(BatchSummary, Vec<BatchRow>)> {
    let batch_started = Instant::now();
    let mut rows = Vec::with_capacity(BATCH_SIZE);
    let mut rng = XorShift(0x504d_4245_4e43_4831);
    for index in 0..BATCH_SIZE {
        let started = Instant::now();
        let decode_started = Instant::now();
        let decoded = decode_file(raw).with_context(|| format!("decode batch item {index}"))?;
        let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;

        let load_started = Instant::now();
        engine
            .load_source(&decoded)
            .with_context(|| format!("load batch item {index}"))?;
        let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;

        let params = random_params(&mut rng);
        let render_started = Instant::now();
        let frame = engine
            .export_rgba(&params)
            .with_context(|| format!("export batch item {index}"))?;
        let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;

        let jpeg_started = Instant::now();
        let (jpeg, _) = encode_jpeg_turbo(&frame, JPEG_QUALITY as i32)
            .with_context(|| format!("encode batch item {index}"))?;
        let jpeg_ms = jpeg_started.elapsed().as_secs_f64() * 1000.0;
        black_box(jpeg.len());
        rows.push(BatchRow {
            index,
            decode_ms,
            load_ms,
            render_ms,
            gpu_ms: frame.gpu_ms,
            jpeg_ms,
            total_ms: started.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let total_ms = batch_started.elapsed().as_secs_f64() * 1000.0;
    let sums = rows.iter().fold([0.0; 5], |mut sums, row| {
        sums[0] += row.decode_ms;
        sums[1] += row.load_ms;
        sums[2] += row.render_ms;
        sums[3] += row.jpeg_ms;
        sums[4] += row.gpu_ms;
        sums
    });
    let count = BATCH_SIZE as f64;
    Ok((
        BatchSummary {
            total_ms,
            decode: BatchStage {
                total_ms: sums[0],
                average_ms: sums[0] / count,
            },
            load: BatchStage {
                total_ms: sums[1],
                average_ms: sums[1] / count,
            },
            render: BatchStage {
                total_ms: sums[2],
                average_ms: sums[2] / count,
            },
            jpeg: BatchStage {
                total_ms: sums[3],
                average_ms: sums[3] / count,
            },
        },
        rows,
    ))
}

fn fmt_ms(value: f64) -> String {
    format!("{value:.2}")
}

fn control_row(name: &str, preview: Summary, final_render: Summary, output: &mut String) {
    let _ = writeln!(
        output,
        "| {name} | {} | {} | {} | {} | {} | {} |",
        fmt_ms(preview.median_ms),
        fmt_ms(preview.p95_ms),
        fmt_ms(preview.median_gpu_ms),
        fmt_ms(final_render.median_ms),
        fmt_ms(final_render.p95_ms),
        fmt_ms(final_render.median_gpu_ms),
    );
}

fn bottleneck(batch: BatchSummary) -> (&'static str, f64) {
    let stages = [
        ("decode", batch.decode.average_ms),
        ("load_source", batch.load.average_ms),
        ("export/render", batch.render.average_ms),
        ("jpeg", batch.jpeg.average_ms),
    ];
    stages
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or(("unknown", 0.0))
}

fn write_report(
    report_path: &Path,
    raw: &Path,
    worker: &str,
    source_size: (u32, u32),
    preview_size: (u32, u32),
    final_size: (u32, u32),
    matrix: &[(String, Summary, Summary)],
    batch: BatchSummary,
) -> Result<()> {
    let mut report = String::new();
    let _ = writeln!(report, "# PixelMaster gpui 性能基准\n");
    let _ = writeln!(report, "- 构建：`release`（非调试）");
    let _ = writeln!(report, "- worker：`{worker}`");
    let _ = writeln!(report, "- RAW：`{}`", raw.display());
    let _ = writeln!(report, "- 源尺寸：{}×{}", source_size.0, source_size.1);
    let _ = writeln!(
        report,
        "- 交互帧：{}×{}；终渲帧：{}×{}",
        preview_size.0, preview_size.1, final_size.0, final_size.1
    );
    let _ = writeln!(
        report,
        "- 单图每项 {} 次，表中 P95 对 5 次样本取最大值。\n",
        RUNS
    );

    report.push_str("## 单图延迟矩阵\n\n");
    report.push_str("| 调整项 | 1536 中位数 e2e ms | 1536 P95 e2e ms | 1536 中位数 gpu_ms | 4096 中位数 e2e ms | 4096 P95 e2e ms | 4096 中位数 gpu_ms |\n|---|---:|---:|---:|---:|---:|---:|\n");
    for (name, preview, final_render) in matrix {
        control_row(name, *preview, *final_render, &mut report);
    }

    let per_minute = if batch.total_ms > 0.0 {
        BATCH_SIZE as f64 * 60_000.0 / batch.total_ms
    } else {
        0.0
    };
    report.push_str("\n## 批量吞吐\n\n");
    report.push_str("| 项目 | 总耗时 ms | 平均每张 ms |\n|---|---:|---:|\n");
    let _ = writeln!(
        report,
        "| 100 张 decode→load_source→export_rgba→encode_jpeg(q95) | {} | {} |",
        fmt_ms(batch.total_ms),
        fmt_ms(batch.total_ms / BATCH_SIZE as f64)
    );
    let _ = writeln!(
        report,
        "| decode | {} | {} |",
        fmt_ms(batch.decode.total_ms),
        fmt_ms(batch.decode.average_ms)
    );
    let _ = writeln!(
        report,
        "| load_source | {} | {} |",
        fmt_ms(batch.load.total_ms),
        fmt_ms(batch.load.average_ms)
    );
    let _ = writeln!(
        report,
        "| export/render | {} | {} |",
        fmt_ms(batch.render.total_ms),
        fmt_ms(batch.render.average_ms)
    );
    let _ = writeln!(
        report,
        "| encode_jpeg | {} | {} |",
        fmt_ms(batch.jpeg.total_ms),
        fmt_ms(batch.jpeg.average_ms)
    );
    let _ = writeln!(
        report,
        "\n吞吐：**{per_minute:.2} 张/分钟**。worker 启动时间未计入批量总耗时，JPEG 未写盘。\n"
    );

    let (stage, stage_ms) = bottleneck(batch);
    let max_preview = matrix.iter().map(|(_, p, _)| p.p95_ms).fold(0.0, f64::max);
    let max_final = matrix.iter().map(|(_, _, f)| f.p95_ms).fold(0.0, f64::max);
    report.push_str("## 瓶颈分析与优化\n\n");
    let _ = writeln!(report, "批量最大平均阶段为 **{stage}**（{stage_ms:.2} ms/张）。decode、load、export/render、JPEG 已独立计时；兼容字段 `gpu_ms` 包含 worker 请求、执行、readback 和映射复制，不能作为纯 GPU 内核耗时，不包含 host decode/load/JPEG。\n");
    if max_preview > PREVIEW_P95_LIMIT_MS {
        report.push_str("1536 交互帧超过建议门槛，优先检查桥接层提交合并、GPU worker 队列等待和每帧 RGBA 拷贝；当前基准不修改像素语义。\n");
    } else {
        report.push_str("1536 交互帧处于建议门槛内；桥接层已有 latest-wins/settle，当前没有可由此基准安全确认的冗余优化。\n");
    }
    if batch.decode.average_ms > batch.render.average_ms * 0.2 {
        report.push_str("decode 占批量时间较高；可在 UI 导出队列中按源身份复用已解码源，但必须在确认源未变化后才跳过重复 load_source。\n");
    }
    if batch.jpeg.average_ms > batch.render.average_ms * 0.2 {
        report.push_str(
            "JPEG 占批量时间较高；可评估 turbo 编码 feature，但应以同质量输出和实际吞吐复测。\n",
        );
    }
    report.push_str("本轮未改变引擎像素语义，也未把未经测量的缓存优化混入基线；如实施上述调度优化，应保留本报告作为 baseline 并重新跑同一 100 张队列。\n\n");

    report.push_str("## 建议回归门槛\n\n");
    report.push_str("| 指标 | 门槛 | 本次结果 |\n|---|---:|---:|\n");
    let _ = writeln!(
        report,
        "| 1536 交互帧矩阵最大 P95 e2e | ≤ {:.0} ms | {} ms |",
        PREVIEW_P95_LIMIT_MS,
        fmt_ms(max_preview)
    );
    let _ = writeln!(
        report,
        "| 4096 终渲矩阵最大 P95 e2e | ≤ {:.0} ms | {} ms |",
        FINAL_P95_LIMIT_MS,
        fmt_ms(max_final)
    );
    let _ = writeln!(
        report,
        "| 批量 100 张总耗时 | ≤ {:.0} ms | {} ms |",
        BATCH_TOTAL_LIMIT_MS,
        fmt_ms(batch.total_ms)
    );
    report.push_str("\n门禁脚本：`scripts/perf-bench.sh`。\n");

    if let Some(parent) = report_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(report_path, report)?;
    Ok(())
}

fn main() -> Result<()> {
    let raw = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("PM_EXAMPLE_RAW").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("example-arw/DSC08947.ARW"));
    let report_path = std::env::var_os("PM_BENCH_REPORT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("build/runtime/bench-report.md"));
    anyhow::ensure!(raw.is_file(), "RAW does not exist: {}", raw.display());
    let worker = ProductHalideEngine::resolve_worker()?;
    let worker_label = format!("{} ({})", worker.backend, worker.path.display());
    let engine = ProductHalideEngine::spawn_resolved(worker)?;
    let decoded = decode_file(&raw).with_context(|| format!("decode {}", raw.display()))?;
    let source_size = (decoded.width, decoded.height);
    engine
        .load_source(&decoded)
        .context("load benchmark source")?;
    let preview_size = dimensions_for_edge(decoded.width, decoded.height, PREVIEW_EDGE);
    let final_size = dimensions_for_edge(decoded.width, decoded.height, FINAL_EDGE);
    let warmup = engine.render_rgba(preview_size.0, preview_size.1, &AdjustParams::default())?;
    black_box(warmup.rgba.len());

    let mut matrix = Vec::new();
    for control in controls() {
        let preview = measure_control(&engine, Some(control), preview_size.0, preview_size.1)
            .with_context(|| format!("measure {} preview", control.name))?;
        let final_render = measure_control(&engine, Some(control), final_size.0, final_size.1)
            .with_context(|| format!("measure {} final", control.name))?;
        matrix.push((control.name.to_string(), preview, final_render));
    }
    let preview = measure_control(&engine, None, preview_size.0, preview_size.1)
        .context("measure curve preview")?;
    let final_render = measure_control(&engine, None, final_size.0, final_size.1)
        .context("measure curve final")?;
    matrix.push(("curve".into(), preview, final_render));

    let (batch, rows) = run_batch(&engine, &raw).context("run 100-image batch")?;
    write_report(
        &report_path,
        &raw,
        &worker_label,
        source_size,
        preview_size,
        final_size,
        &matrix,
        batch,
    )?;

    println!("report: {}", report_path.display());
    println!(
        "source: {}x{}; preview: {}x{}; final: {}x{}",
        source_size.0, source_size.1, preview_size.0, preview_size.1, final_size.0, final_size.1
    );
    println!(
        "batch: {:.2} ms total, {:.2} images/min",
        batch.total_ms,
        BATCH_SIZE as f64 * 60_000.0 / batch.total_ms
    );
    for row in rows.iter().take(3) {
        println!(
            "batch sample {}: total={:.2} decode={:.2} load={:.2} render={:.2} jpeg={:.2}",
            row.index, row.total_ms, row.decode_ms, row.load_ms, row.render_ms, row.jpeg_ms
        );
    }
    Ok(())
}
