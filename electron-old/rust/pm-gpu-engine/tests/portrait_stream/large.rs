use super::support::*;
use crate::{
    export::SourceReader,
    portrait_stream::*,
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use pm_render_contract::RenderExtent;
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    time::Instant,
};
fn run(edge: u32, grids: &[u32]) {
    let ctx = GpuContext::new().unwrap();
    let base = qa().join(format!("actual-{edge}"));
    assert!(
        base.join("input-pins.json").is_file(),
        "run ml/tools/prepare_portrait_stream.py --edge {edge}"
    );
    let mut case = case("raw-photo-moist-positive-clarity");
    let extent = RenderExtent {
        width: edge,
        height: edge,
    };
    let mut source = case.epoch.source;
    source.extent = extent;
    case.source = Reader::open(&base.join("s2-neutral-source.f32"), source, 16);
    let mut fields = case.epoch.fields;
    fields.extent = extent;
    case.fields = Reader::open(&base.join("fields.f32"), fields, 16);
    case.epoch.source = source;
    case.epoch.fields = fields;
    case.epoch.prepared.key.canvas = [edge, edge];
    case.epoch.pins.source = hash(&case.source.path);
    if let Some(m) = &mut case.epoch.moisture {
        m.pyramid.prepared = case.epoch.prepared.clone();
        m.fields = Some(fields);
        m.source_hash = case.epoch.pins.source;
    }
    let mut prior = None;
    for grid in grids {
        let start = Instant::now();
        let plan = case.plan(*grid);
        let (counts, ledger) = ledger();
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        let resident = pool.reserve_external(65536).unwrap();
        let dir = base.join(format!("private-{grid}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut progress =
            fs::File::create(base.join(format!("grid-{grid}-progress.log"))).unwrap();
        let mut candidate = plan
            .run(
                &ctx,
                &mut pool,
                &mut case.inputs(),
                &dir,
                ledger.clone(),
                |_, event| {
                    if event.point == StreamPoint::BeforeStage {
                        writeln!(
                            progress,
                            "stage {} {} elapsed={:.3}",
                            event.ordinal,
                            event.entry,
                            start.elapsed().as_secs_f64()
                        )?;
                        progress.flush()?;
                    }
                    Ok(())
                },
            )
            .unwrap();
        let stats = candidate.stats().clone();
        assert_eq!(
            stats.stage_pixels.len(),
            plan.composition().dispatch_count()
        );
        assert!(stats.stage_pixels.len() >= 50);
        let output_path = base.join(format!("grid-{grid}-output-{}.f32", std::process::id()));
        let mut output = fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&output_path)
            .unwrap();
        output.set_len(extent.pixels() * 16).unwrap();
        let mut pixels = 0;
        {
            let mut reader = candidate.output().unwrap();
            for core in plan.windows() {
                let mut bytes = vec![0; core.extent.pixels() as usize * 16];
                reader.read_window(core, &mut bytes).unwrap();
                let mut original = vec![0; bytes.len()];
                case.source.read_window(core, &mut original).unwrap();
                for (a, b) in bytes.chunks_exact(16).zip(original.chunks_exact(16)) {
                    assert_eq!(&a[12..16], &b[12..16], "straight alpha exactly once");
                    assert!(a
                        .chunks_exact(4)
                        .all(|v| f32::from_ne_bytes(v.try_into().unwrap()).is_finite()));
                }
                for (dy, row) in bytes
                    .chunks_exact(core.extent.width as usize * 16)
                    .enumerate()
                {
                    output
                        .seek(SeekFrom::Start(
                            ((u64::from(core.origin[1]) + dy as u64) * u64::from(edge)
                                + u64::from(core.origin[0]))
                                * 16,
                        ))
                        .unwrap();
                    output.write_all(row).unwrap();
                }
                pixels += core.extent.pixels();
            }
        }
        output.sync_all().unwrap();
        assert_eq!(pixels, extent.pixels());
        let digest = hash(&output_path);
        if let Some(p) = prior {
            assert_eq!(digest, p, "large two-grid F32 exact");
        }
        prior = Some(digest);
        let peak = counts.peak.lock().unwrap().clone();
        let stage_readout = stats
            .stage_pixels
            .iter()
            .map(|(i, n, p)| format!("{{\"ordinal\":{i},\"entry\":\"{n}\",\"pixels\":{p}}}"))
            .collect::<Vec<_>>()
            .join(",");
        let sha = digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        fs::write(base.join(format!("grid-{grid}-execution.json")),format!("{{\"width\":{edge},\"height\":{edge},\"grid\":{grid},\"output_pixels_read\":{pixels},\"output_sha256\":\"{sha}\",\"full_s3\":true,\"stage_count\":{},\"stages\":[{stage_readout}],\"pool_peak_bytes\":{},\"host_peak_bytes\":{},\"spool_peak_bytes\":{},\"max_source_read_pixels\":{},\"max_fields_read_pixels\":{},\"seconds\":{},\"native_100mp_comparison\":false,\"native_large_comparison\":false,\"alpha_exact\":true}}\n",stats.stage_pixels.len(),stats.pool_peak_bytes,peak.host_bytes,peak.spool_bytes,case.source.max_read,case.fields.max_read,start.elapsed().as_secs_f64())).unwrap();
        eprintln!(
            "ACTUAL {edge}² grid={grid} stages={} pixels_read={pixels} seconds={} peak={}",
            stats.stage_pixels.len(),
            start.elapsed().as_secs_f64(),
            stats.pool_peak_bytes
        );
        drop(candidate);
        drop(resident);
        assert_eq!(pool.allocated_bytes(), 0);
        assert_eq!(
            *counts.live.lock().unwrap(),
            crate::export::portrait_checkpoint::CheckpointMemory::default()
        );
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
    }
}
#[test]
#[ignore = "actual 2053x2053 full all-controls S3, two real grids, bounded F32 output read"]
fn actual_2053_squared_full_s3_output_read() {
    run(2053, &[256, 512]);
}
#[test]
#[ignore = "actual 10000x10000 full all-controls S3; output read, no Native100MP comparison"]
fn actual_100mp_full_s3_output_read() {
    run(10000, &[512]);
}
