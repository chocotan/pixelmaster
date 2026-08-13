use anyhow::Result;
#[cfg(feature = "halide-aot")]
use pm_halide_worker::runtime::NativeSourceCache;
#[cfg(feature = "halide-aot")]
use pm_render_contract::{
    ElementType, MappingDescriptor, MappingRole, RenderExtent, RenderParameterBlock, RenderPurpose,
    RenderRegion, SealedMemfd, SidecarKind, SourceEncoding,
};
#[cfg(feature = "halide-aot")]
use std::time::Instant;

#[cfg(feature = "halide-aot")]
fn percentile(mut values: Vec<f64>, percentile: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let index = ((values.len() as f64 * percentile).ceil() as usize)
        .saturating_sub(1)
        .min(values.len() - 1);
    values[index]
}

fn main() -> Result<()> {
    #[cfg(not(feature = "halide-aot"))]
    anyhow::bail!("u5bench requires --features halide-aot");

    #[cfg(feature = "halide-aot")]
    {
        let source_width = std::env::var("PM_U5_BENCH_SOURCE_WIDTH")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(1024);
        let source_height = std::env::var("PM_U5_BENCH_SOURCE_HEIGHT")
            .ok()
            .map(|value| value.parse::<usize>())
            .transpose()?
            .unwrap_or(1536);
        let extent = RenderExtent::preview(4096, 6144)?;
        let region = RenderRegion::preview(extent);
        let source = if let Some(path) = std::env::var_os("PM_U5_BENCH_SOURCE_FILE") {
            let bytes = std::fs::read(path)?;
            anyhow::ensure!(
                bytes.len() == source_width * source_height * 8,
                "benchmark source file does not match its declared extent"
            );
            bytes
        } else {
            let mut bytes = vec![0u8; source_width * source_height * 8];
            for (index, pixel) in bytes.chunks_exact_mut(8).enumerate() {
                let value = 0x3000u16 + u16::try_from(index % 2048).unwrap_or(0);
                pixel[0..2].copy_from_slice(&value.to_le_bytes());
                pixel[2..4].copy_from_slice(&(value.saturating_add(0x0100)).to_le_bytes());
                pixel[4..6].copy_from_slice(&(value.saturating_add(0x0200)).to_le_bytes());
                pixel[6..8].copy_from_slice(&0x3c00u16.to_le_bytes());
            }
            bytes
        };
        let mut cache = NativeSourceCache::build(
            &source,
            source_width as u32,
            source_height as u32,
            SourceEncoding::LinearSrgb,
        )?;
        if std::env::var_os("PM_U5_BENCH_MASK").is_some() {
            let mask = vec![127u8; usize::try_from(extent.pixels())?];
            cache.load_local_tone(
                SidecarKind::LocalTone,
                &mask,
                extent.width,
                extent.height,
                1,
            )?;
        }
        let parameters = RenderParameterBlock::default();
        let mut native_ms = Vec::new();
        let mut publish_ms = Vec::new();
        let mut direct_frame_ms = Vec::new();
        let mut checksum = 0u64;
        for sample in 0..12u64 {
            let started = Instant::now();
            let rgba = cache.render_adjusted_region(region, RenderPurpose::Preview, &parameters)?;
            native_ms.push(started.elapsed().as_secs_f64() * 1000.0);

            let descriptor = MappingDescriptor::tight(
                MappingRole::Frame,
                ElementType::U8,
                extent.width,
                extent.height,
                4,
                1,
                sample + 1,
            )?;
            let started = Instant::now();
            let mapping = SealedMemfd::create("pm-u5-benchmark-frame", descriptor, &rgba)?;
            publish_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            checksum ^= mapping.descriptor().byte_len;
        }
        for sample in 0..12u64 {
            let descriptor = MappingDescriptor::tight(
                MappingRole::Frame,
                ElementType::U8,
                extent.width,
                extent.height,
                4,
                1,
                sample + 101,
            )?;
            let started = Instant::now();
            let mapping =
                SealedMemfd::create_with("pm-u5-direct-benchmark-frame", descriptor, |rgba| {
                    cache.render_adjusted_region_into(
                        region,
                        RenderPurpose::Preview,
                        &parameters,
                        rgba,
                    )
                })?;
            direct_frame_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            checksum ^= mapping.descriptor().byte_len;
        }
        println!(
            "native_p50_ms={:.3} native_p95_ms={:.3} publish_p50_ms={:.3} publish_p95_ms={:.3} direct_frame_p50_ms={:.3} direct_frame_p95_ms={:.3} checksum={checksum}",
            percentile(native_ms.clone(), 0.50),
            percentile(native_ms, 0.95),
            percentile(publish_ms.clone(), 0.50),
            percentile(publish_ms, 0.95),
            percentile(direct_frame_ms.clone(), 0.50),
            percentile(direct_frame_ms, 0.95),
        );
        Ok(())
    }
}
