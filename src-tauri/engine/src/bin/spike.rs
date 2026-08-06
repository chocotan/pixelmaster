//! M0 spike benchmark: wgpu offscreen render + readback + frame transport.
//!
//! Validates the NFR-critical path: can a single wgpu stack produce a
//! WebView-ready frame fast enough for 50-60fps slider interaction on a
//! mid-range GPU (here: Radeon 680M, well below the RTX 3060 / M1 target)?
//!
//! Three transport strategies are measured per output size:
//!   A. raw RGBA readback only (WebView putImageData / shared-memory path)
//!   B. readback + libjpeg-turbo (SIMD) encode
//!   C. readback + pure-Rust jpeg-encoder (baseline, expected to fail)
//!
//! Usage: cargo run -p pm-engine --release --bin spike [--frames N]

use anyhow::Result;
use pm_engine::{encode_jpeg, AdjustParams, Engine};

#[cfg(feature = "turbo")]
use pm_engine::encode_jpeg_turbo;

struct Row {
    label: String,
    gpu_mean: f64,
    gpu_p95: f64,
    turbo_ms: f64,
    turbo_fps: f64,
    raw_fps: f64,
    pure_ms: f64,
    jpeg_kb: f64,
}

fn bench(engine: &Engine, w: u32, h: u32, frames: usize) -> Result<Row> {
    let params = AdjustParams {
        exposure: 0.35,
        contrast: 12.0,
        saturation: -4.0,
        highlights: -28.0,
        shadows: 18.0,
        temperature: -6.0,
        ..Default::default()
    };
    for _ in 0..10 {
        let f = engine.render_rgba(w, h, &params)?;
        #[cfg(feature = "turbo")]
        let _ = encode_jpeg_turbo(&f, 90)?;
        #[cfg(not(feature = "turbo"))]
        let _ = encode_jpeg(&f, 90)?;
    }
    let mut gpu = Vec::with_capacity(frames);
    let mut turbo = Vec::with_capacity(frames);
    let mut pure = Vec::with_capacity(frames);
    let mut jpeg_kb = 0.0;
    for _ in 0..frames {
        let f = engine.render_rgba(w, h, &params)?;
        gpu.push(f.gpu_ms);
        #[cfg(feature = "turbo")]
        {
            let (buf, t) = encode_jpeg_turbo(&f, 90)?;
            turbo.push(t);
            jpeg_kb = buf.len() as f64 / 1024.0;
        }
        let (buf, p) = encode_jpeg(&f, 90)?;
        pure.push(p);
        #[cfg(not(feature = "turbo"))]
        {
            turbo.push(p);
            jpeg_kb = buf.len() as f64 / 1024.0;
        }
    }
    gpu.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let gpu_mean = mean(&gpu);
    let turbo_mean = mean(&turbo);
    Ok(Row {
        label: format!("{w}x{h}"),
        gpu_mean,
        gpu_p95: gpu[(gpu.len() as f64 * 0.95) as usize],
        turbo_ms: turbo_mean,
        turbo_fps: 1000.0 / (gpu_mean + turbo_mean),
        raw_fps: 1000.0 / gpu_mean,
        pure_ms: mean(&pure),
        jpeg_kb,
    })
}

fn main() -> Result<()> {
    // `--decode <path>`: decode a real file, render one 1080p frame, report.
    if let Some(i) = std::env::args().position(|a| a == "--decode") {
        let path = std::env::args().nth(i + 1).expect("--decode <path>");
        return pollster::block_on(async {
            let t0 = std::time::Instant::now();
            let img = pm_engine::decode_file(std::path::Path::new(&path))?;
            let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let engine = Engine::new().await?;
            engine.load_source(&img);
            println!(
                "decoded: {}x{} {} ({}) in {:.0}ms — mips: {}",
                img.width,
                img.height,
                img.format,
                path,
                dec_ms,
                engine.mip_count()
            );
            println!("exif: {:?}", img.exif);
            let f = engine.render_rgba(512, 717, &AdjustParams::default())?;
            println!("render 512x717 from mip {} in {:.1}ms", f.mip, f.gpu_ms);
            let (jpeg, enc_ms) = encode_jpeg(&f, 90)?;
            std::fs::write("/tmp/pm-decode-test.jpg", &jpeg)?;
            println!("jpeg: {} KiB in {:.0}ms -> /tmp/pm-decode-test.jpg", jpeg.len() / 1024, enc_ms);
            Ok(())
        });
    }

    let frames: usize = std::env::args()
        .position(|a| a == "--frames")
        .and_then(|i| std::env::args().nth(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(120);

    pollster::block_on(async {
        // synthetic 24MP "RAW" frame (6000x4000, rgba16float — same size class as A7R4)
        let engine = Engine::new_synthetic(6000, 4000).await?;
        println!("PixelMaster M0 spike — wgpu render + readback + frame transport");
        println!(
            "source frame: {:?} rgba16float (24MP synthetic, A7R4 size class)",
            engine.source_size()
        );
        println!("frames per measurement: {frames} (after 10 warmup)\n");
        println!(
            "{:<12} {:>9} {:>9} {:>10} {:>9} {:>10} {:>10} {:>9}",
            "output", "gpu+rb", "gpu p95", "turbo ms", "raw fps", "turbo fps", "pure rs ms", "jpeg KiB"
        );
        for (w, h) in [(1280u32, 720u32), (1920, 1080), (2560, 1440), (3840, 2160)] {
            let r = bench(&engine, w, h, frames)?;
            println!(
                "{:<12} {:>9.2} {:>9.2} {:>10.2} {:>9.1} {:>10.1} {:>10.1} {:>9.0}",
                r.label, r.gpu_mean, r.gpu_p95, r.turbo_ms, r.raw_fps, r.turbo_fps, r.pure_ms, r.jpeg_kb
            );
        }
        println!("\nNFR target: interactive preview >= 50 fps (total <= 20ms/frame)");
        println!("raw fps   = gpu render + readback only (WebView putImageData / shared-memory)");
        println!("turbo fps = above + libjpeg-turbo encode (blob -> createImageBitmap)");
        Ok(())
    })
}
