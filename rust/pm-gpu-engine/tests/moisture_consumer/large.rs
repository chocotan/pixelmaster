use super::*;
use std::io::Write;
#[test]
#[ignore = "actual 10000x10000 GPU pixel execution, 2GB row-streamed inputs"]
fn actual_100mp_full_consumer_pixel_execution() {
    let ctx = GpuContext::new().unwrap();
    let base = root().join("actual-100mp");
    let mut e = epoch(
        10000,
        10000,
        257,
        193,
        MaskProjection::SourceFields,
        43.,
        82.,
    );
    pin_epoch(&mut e, &base);
    let p = ConsumerPlan::new(e.clone(), 512).unwrap();
    let native = MoisturePlan::new(
        10000,
        10000,
        &MoistureParams {
            face_amount: 43.,
            body_amount: 82.,
            ..Default::default()
        },
        MaskCoverage::Present,
    )
    .unwrap();
    let pp = PyramidPlan::new(e.pyramid.clone(), 512, &native).unwrap();
    let ledger = Arc::new(Ledger::unlimited());
    ledger.limits.lock().unwrap().0 = 384 * 1024 * 1024;
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let dir = private(&base.join(format!("private-{}", std::process::id())));
    let mut w = FileReader::new(
        &base.join("working.rgba8"),
        e.pyramid.working_descriptor(),
        4,
    );
    let mut progress = fs::File::create(base.join("progress.log")).unwrap();
    let pyramid = {
        let mut working = PreMoistureWorking::new(&mut w, e.pyramid.clone()).unwrap();
        pp.run(&ctx, &mut pool, &mut working, &dir, ledger.clone(), |_| {
            Ok(())
        })
        .unwrap()
    };
    let pyramid_stats = pyramid.stats().clone();
    writeln!(progress, "105 complete: {:?}", pyramid_stats.stage_pixels).unwrap();
    progress.flush().unwrap();
    assert_eq!(
        pyramid_stats.stage_pixels,
        pp.stages().map(|s| s.extent.pixels())
    );
    let mut mask = FileReader::new(&base.join("mask.rgba8"), e.mask, 4);
    let mut fields = FileReader::new(&base.join("fields.f32"), e.fields.unwrap(), 16);
    let mut inputs = ConsumerInputs {
        working: &mut w,
        mask: &mut mask,
        fields: Some(&mut fields),
    };
    let start = std::time::Instant::now();
    let c = p
        .run(
            &ctx,
            &mut pool,
            pyramid,
            &mut inputs,
            &dir,
            ledger.clone(),
            |_, event| {
                if event.point == ConsumerPoint::BeforeStage
                    || event.point == ConsumerPoint::AfterSeal
                {
                    writeln!(
                        progress,
                        "{:?} {} {} elapsed={:.3}",
                        event.point,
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
    let stats = c.stats().clone();
    assert_eq!(stats.stage_pixels.len(), p.stages().len());
    for (actual, stage) in stats.stage_pixels.iter().zip(p.stages()) {
        assert_eq!(*actual, (stage.ordinal, stage.entry, stage.extent.pixels()));
    }
    let mut accepted = None;
    c.accept(
        &ctx,
        &e,
        &inputs,
        |_, _| Ok(()),
        |c| {
            accepted = Some(c);
            Ok(())
        },
    )
    .unwrap();
    drop(inputs);
    let mut reader = accepted.as_mut().unwrap().working().unwrap();
    let extent = reader.descriptor().extent;
    let mut pixels = 0;
    let path=base.join("gpu.rgba8");let mut artifact=fs::File::create(&path).unwrap();
    for window in p.windows(extent) {
        let mut bytes = vec![0; window.extent.pixels() as usize * 4];
        reader.read_window(window, &mut bytes).unwrap();
        write_spool_tile(&mut artifact,extent,window,4,&bytes);
        assert!(bytes.chunks_exact(4).all(|p| p[3] == 0));
        pixels += window.extent.pixels();
    }
    assert_eq!(pixels, 100_000_000);
    drop(artifact);
    drop(reader);
    let hash = std::process::Command::new("sha256sum")
        .arg(&path)
        .output()
        .unwrap();
    assert!(hash.status.success());
    let hash = String::from_utf8(hash.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned();
    assert!(w.max_pixels <= 512 * 512 && fields.max_pixels <= 512 * 512);
    assert!(pool.peak_allocated_bytes() <= DEFAULT_TEXTURE_BUDGET && pool.allocated_bytes() == 0);
    let cumulative = *ledger.state.lock().unwrap();
    drop(accepted);
    assert_eq!(*ledger.state.lock().unwrap(), (0, 0));
    assert!(fs::read_dir(dir).unwrap().next().is_none());
    let counts = stats
        .stage_pixels
        .iter()
        .map(|(n, s, p)| format!("{{\"ordinal\":{n},\"entry\":\"{s}\",\"pixels\":{p}}}"))
        .collect::<Vec<_>>();
    fs::write(base.join("execution.json"),format!("{{\"pixel_execution\":true,\"width\":10000,\"height\":10000,\"output_pixels_read\":{pixels},\"output_sha256\":\"{hash}\",\"pyramid_pixels\":{:?},\"stages\":[{}],\"tiles\":{},\"pool_peak_bytes\":{},\"cumulative_host_bytes\":{},\"cumulative_disk_bytes\":{},\"max_working_gather_pixels\":{},\"max_fields_gather_pixels\":{},\"seconds\":{},\"native_100mp_comparison\":false}}\n",
        pyramid_stats.stage_pixels,counts.join(","),stats.tiles,stats.pool_peak_bytes,cumulative.0,cumulative.1,w.max_pixels,fields.max_pixels,start.elapsed().as_secs_f64())).unwrap();
}
