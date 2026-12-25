//! CPU regression and bounded IO measurement; no adapter or model is opened.
use super::*;

fn exercise(width: u32, height: u32, edge: u32) -> Result<()> {
    let _fork = crate::private_spool::test_fork::no_fork();
    let root = std::path::PathBuf::from(std::env::var_os("PM_SPOOL_QA_ROOT").unwrap_or_else(||
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml/qa/wgpu-phase3/spool-race-safe").into_os_string()));
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let directory = root.join(format!("spool-cpu-{}-{}", std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&directory)?;
    let descriptor = SourceDescriptor {
        extent: RenderExtent { width, height }, identity: (71, 9),
        encoding: pm_render_contract::SourceEncoding::LinearSrgb, element_type: ElementType::F32,
    };
    let quota = RawDiskQuota::new(descriptor.extent.pixels() * 16);
    let value = |x: u32, y: u32, c: usize| {
        // Includes HDR, negative and non-unit alpha values, all exactly representable.
        (i64::from(x) * 11 - i64::from(y) * 7 + c as i64 * 65537) as f32 / 32.
    };
    let windows = || (0..height).step_by(edge as usize).flat_map(|y|
        (0..width).step_by(edge as usize).map(move |x| SourceWindow {
            origin: [x, y], extent: RenderExtent { width: edge.min(width-x), height: edge.min(height-y) },
        }));
    let mut spool = ParentSpool::new(quota.reserve(&directory.join("pixels"), descriptor.extent.pixels()*16)?, descriptor, edge)?;
    let started = std::time::Instant::now();
    let mut write_io_ms = 0.;
    for w in windows() {
        let values: Vec<f32> = (0..w.extent.height).flat_map(|y| (0..w.extent.width).flat_map(move |x|
            (0..4).map(move |c| value(w.origin[0]+x, w.origin[1]+y, c)))).collect();
        let io = std::time::Instant::now();
        spool.write(w, &values)?;
        write_io_ms += io.elapsed().as_secs_f64()*1000.;
    }
    let io = std::time::Instant::now();
    spool.seal()?;
    write_io_ms += io.elapsed().as_secs_f64()*1000.;
    let write_ms = started.elapsed().as_secs_f64()*1000.;
    let mut bytes = vec![0; edge as usize*edge as usize*16];
    let mut tile_io_ms = 0.;
    let started = std::time::Instant::now();
    for w in windows() {
        let bytes = &mut bytes[..w.byte_len(descriptor)?];
        let io = std::time::Instant::now();
        spool.read_window(w, bytes)?;
        tile_io_ms += io.elapsed().as_secs_f64()*1000.;
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            let x = w.origin[0] + (i/4) as u32 % w.extent.width;
            let y = w.origin[1] + (i/4) as u32 / w.extent.width;
            assert_eq!(f32::from_ne_bytes(chunk.try_into().unwrap()).to_bits(), value(x,y,i%4).to_bits());
        }
    }
    let tiles_ms = started.elapsed().as_secs_f64()*1000.;
    let started = std::time::Instant::now();
    let mut row_io_ms = 0.;
    bytes.resize(width as usize*16, 0);
    for y in 0..height {
        let io = std::time::Instant::now();
        spool.read_window(SourceWindow { origin: [0,y], extent: RenderExtent { width, height: 1 } }, &mut bytes)?;
        row_io_ms += io.elapsed().as_secs_f64()*1000.;
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            assert_eq!(f32::from_ne_bytes(chunk.try_into().unwrap()).to_bits(), value((i/4) as u32,y,i%4).to_bits());
        }
    }
    let rows_ms = started.elapsed().as_secs_f64()*1000.;
    for w in [
        SourceWindow { origin: [0,1], extent: RenderExtent { width, height: 3 } },
        SourceWindow { origin: [1,1], extent: RenderExtent { width: width-2, height: 3 } },
    ] {
        bytes.resize(w.byte_len(descriptor)?, 0);
        spool.read_window(w, &mut bytes)?;
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            assert_eq!(f32::from_ne_bytes(chunk.try_into().unwrap()).to_bits(),
                value(w.origin[0] + (i/4) as u32 % w.extent.width,
                    w.origin[1] + (i/4) as u32 / w.extent.width, i%4).to_bits());
        }
    }
    drop(spool);
    assert_eq!(quota.used_bytes(), 0);
    std::fs::remove_dir_all(directory)?;
    eprintln!("RAW_SPOOL_CPU {{\"width\":{width},\"height\":{height},\"edge\":{edge},\"write_io_ms\":{write_io_ms},\"tile_read_io_ms\":{tile_io_ms},\"row_read_io_ms\":{row_io_ms},\"write_with_generation_ms\":{write_ms},\"tile_read_with_bitcheck_ms\":{tiles_ms},\"row_read_with_bitcheck_ms\":{rows_ms}}}");
    Ok(())
}

#[test]
fn parent_spool_odd_windows_and_rows_preserve_every_f32_bit() -> Result<()> {
    exercise(13, 9, 4)?;
    exercise(3, 9, 4)
}

#[test]
#[ignore = "CPU-only full-crop IO measurement; enable explicitly with PM_RAW_SPOOL_CPU_QA"]
fn full_crop_spool_cpu_profile() -> Result<()> {
    ensure!(std::env::var_os("PM_RAW_SPOOL_CPU_QA").is_some(), "CPU spool profile requires explicit opt-in");
    exercise(4024, 6048, 512)
}
