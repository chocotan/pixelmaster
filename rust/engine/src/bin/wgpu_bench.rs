//! Direct Rust backend benchmark. SDK/N-API end-to-end acceptance remains separate.
use anyhow::{ensure, Context, Result};
use pm_engine::{decode_file, AdjustParams, RenderBackend, WgpuBackend};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};

struct Options {
    image: PathBuf,
    output: PathBuf,
    samples: usize,
}
fn options(args: impl Iterator<Item = String>) -> Result<Options> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut result = Options {
        image: root.join("example-arw/DSC08947.ARW"),
        output: root.join("ml/qa/wgpu-phase1/performance"),
        samples: 20,
    };
    let mut args = args;
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .with_context(|| format!("missing value for {flag}"))?;
        ensure!(!value.starts_with("--"), "missing value for {flag}");
        match flag.as_str() {
            "--image" => result.image = value.into(),
            "--output" => result.output = value.into(),
            "--samples" => {
                result.samples = value.parse()?;
                ensure!(
                    (3..=500).contains(&result.samples),
                    "samples must be 3..500"
                );
            }
            _ => anyhow::bail!("unknown argument {flag}"),
        }
    }
    Ok(result)
}
fn percentile(values: &[f64], fraction: f64) -> f64 {
    let index = ((values.len() as f64 * fraction).ceil() as usize).saturating_sub(1);
    values[index.min(values.len() - 1)]
}
fn statistics(values: &[f64]) -> Value {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    json!({"samples":values.len(), "minimum_ms":sorted[0],
        "mean_ms":values.iter().sum::<f64>() / values.len() as f64,
        "p50_ms":percentile(&sorted,0.5), "p95_ms":percentile(&sorted,0.95),
        "maximum_ms":sorted[sorted.len()-1]})
}
fn dimensions(width: u32, height: u32, edge: u32) -> (u32, u32) {
    let scale = f64::from(edge) / f64::from(width.max(height));
    (
        (f64::from(width) * scale).round().max(1.) as u32,
        (f64::from(height) * scale).round().max(1.) as u32,
    )
}
fn set_tick(backend: &WgpuBackend, kind: &str, tick: usize) -> Result<AdjustParams> {
    let mut p = AdjustParams::default();
    let t = (tick % 21) as f32;
    match kind {
        "exposure" => p.exposure = -0.5 + t * 0.05,
        "saturation" => p.saturation = -10. + t,
        "highlights" => p.highlights = 10. + t,
        "curve" => backend.set_curve_points(
            0,
            &[(0., 0.), (0.25, 0.20 + t * 0.002), (0.75, 0.80), (1., 1.)],
        )?,
        _ => unreachable!(),
    }
    Ok(p)
}
fn series(backend: &WgpuBackend, size: (u32, u32), kind: &str, samples: usize) -> Result<Value> {
    backend.set_curve_points(0, &[(0., 0.), (1., 1.)])?;
    for tick in 0..3 {
        let p = set_tick(backend, kind, tick)?;
        backend.render_preview_rgba(size.0, size.1, &p)?;
    }
    let mut wall = Vec::with_capacity(samples);
    let mut engine = Vec::with_capacity(samples);
    let mut dispatches = Vec::with_capacity(samples);
    let mut hits = Vec::with_capacity(samples);
    let mut bytes = Vec::with_capacity(samples);
    for tick in 3..samples + 3 {
        let start = Instant::now();
        let p = set_tick(backend, kind, tick)?;
        let frame = backend.render_preview_rgba(size.0, size.1, &p)?;
        wall.push(start.elapsed().as_secs_f64() * 1000.);
        engine.push(frame.gpu_ms);
        let stats = backend.graph_stats()?;
        dispatches.push(stats.dispatches);
        hits.push(stats.hits);
        bytes.push(backend.resident_gpu_bytes()?);
    }
    Ok(
        json!({"kind":kind,"size":[size.0,size.1],"wall":statistics(&wall),
        "engine_wall":statistics(&engine),"dispatches":dispatches,"cache_hits":hits,
        "tracked_gpu_bytes":bytes,"tracked_gpu_peak_bytes":bytes.iter().max(),
        "tail_only_recompute":if kind=="curve"||kind=="saturation" {Some(dispatches.iter().all(|&n|n<=1))} else {None}}),
    )
}
fn self_test() -> Result<()> {
    let s = statistics(&[4., 1., 3., 2.]);
    assert_eq!(s["p50_ms"], 2.);
    assert_eq!(s["p95_ms"], 4.);
    assert_eq!(dimensions(4688, 7028, 1024), (683, 1024));
    for sample in ["0", "2", "501", "NaN"] {
        assert!(options(["--samples".into(), sample.into()].into_iter()).is_err());
    }
    assert!(options(["--image".into()].into_iter()).is_err());
    println!("wgpu_bench self-test passed");
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--self-test"] {
        return self_test();
    }
    let opts = options(args.into_iter())?;
    std::fs::create_dir_all(&opts.output)?;
    let report_path = opts.output.join("direct-backend.json");
    if report_path.exists() {
        std::fs::remove_file(&report_path)?;
    }
    let source = decode_file(&opts.image)?;
    let size = (source.width, source.height);
    let source_info = json!({"path":opts.image,"size":[size.0,size.1],"encoding":source.encoding,
        "format":source.format,"as_shot_wb":source.as_shot_wb.map(|wb|[wb.kelvin,wb.tint]),
        "exposure_bias":source.exif.exposure_bias,
        "file_sha256":format!("{:x}",Sha256::digest(std::fs::read(&opts.image)?)),
        "source_megapixels":f64::from(size.0)*f64::from(size.1)/1_000_000.});
    let backend = WgpuBackend::new()?;
    let started = Instant::now();
    backend.load_source(&source)?;
    let load_ms = started.elapsed().as_secs_f64() * 1000.;
    drop(source);
    let mut results = Vec::new();
    for edge in [1024, 2560] {
        let size = dimensions(size.0, size.1, edge);
        for kind in ["exposure", "saturation", "curve", "highlights"] {
            let result = match series(&backend, size, kind, opts.samples) {
                Ok(mut row) => {
                    row["target_edge"] = json!(edge);
                    row["latency_target_ms"] = json!(if edge == 1024 { 3.0 } else { 15.0 });
                    row["latency_target_met"] = json!(
                        row["wall"]["p95_ms"].as_f64().unwrap()
                            <= if edge == 1024 { 3.0 } else { 15.0 }
                    );
                    eprintln!(
                        "{kind} {edge}: p95 {}ms, tracked peak {}B",
                        row["wall"]["p95_ms"], row["tracked_gpu_peak_bytes"]
                    );
                    row
                }
                Err(error) => {
                    eprintln!("{kind} {edge} failed: {error:#}");
                    let _ = backend.trim_vram(true);
                    json!({"kind":kind,"target_edge":edge,"error":format!("{error:#}"),"latency_target_met":false})
                }
            };
            results.push(result);
        }
    }
    let passed = results
        .iter()
        .all(|r| r["latency_target_met"] == true && r["tail_only_recompute"] != false);
    let report = json!({"schema_version":1,"scope":"direct Rust RenderBackend including parameter validation, upload/dispatch/readback; not SDK/N-API end-to-end",
        "metric":"wall-clock p95 after 3 warmup ticks; engine gpu_ms is also wall time, not GPU timestamps",
        "memory_scope":"tracked texture/staging/LUT/sidecar reservations; excludes driver and internal upload heaps, not physical VRAM",
        "pid":std::process::id(),"profile":if cfg!(debug_assertions){"debug"}else{"release"},
        "binary_sha256":format!("{:x}",Sha256::digest(std::fs::read(std::env::current_exe()?)?)),
        "adapter":backend.backend_identity(),"source":source_info,
        "load_source_ms":load_ms,"passed":passed,"cases":results});
    std::fs::write(&report_path, serde_json::to_vec_pretty(&report)?)?;
    println!("{}", json!({"report":report_path,"passed":passed}));
    ensure!(
        passed,
        "direct-backend latency or cache gate not met; see {}",
        report_path.display()
    );
    Ok(())
}
