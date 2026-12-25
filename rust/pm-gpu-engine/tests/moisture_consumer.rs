//! Actual registered public production library only. No path-copied implementation.
#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
#[path = "moisture_consumer/failures.rs"]
mod failures;
#[path = "moisture_consumer/large.rs"]
mod large;
#[path = "moisture_consumer/support.rs"]
mod support;
use pm_gpu_engine::{
    export::{moisture_consumer::*, moisture_pyramid::*, SourceReader},
    passes::portrait_beauty::{
        moisture::{MoistureParams, MoisturePlan},
        resource_plan::MaskCoverage,
    },
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use std::{fs, sync::Arc};
use support::*;
#[test]
fn actual_public_sources_and_complete_plan() {
    let sources = actual_shader_sources().unwrap();
    assert_eq!(
        sources,
        shader_sources_from_components(
            include_str!("../src/shaders/s3_moisture_masks.wgsl"),
            include_str!("../src/shaders/s3_moisture_filter.wgsl"),
            &pm_gpu_engine::passes::portrait_beauty::moisture::byte_shader_sources()[1]
        )
        .unwrap()
    );
    for (i, s) in sources.iter().enumerate() {
        let module =
            naga::front::wgsl::parse_str(s).unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        fs::create_dir_all(root()).unwrap();
        fs::write(root().join(format!("consumer-{i}.actual.wgsl")), s).unwrap();
    }
    assert!(shader_sources_from_components("drift", "drift", "drift").is_err());
    let p = ConsumerPlan::new(
        epoch(
            10000,
            10000,
            10000,
            10000,
            MaskProjection::SourceFields,
            43.,
            82.,
        ),
        512,
    )
    .unwrap();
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
    assert_eq!(p.stages().len() + 5, native.dispatches());
    assert_eq!(
        p.stages().iter().filter(|s| s.entry == "directed").count(),
        3
    );
    assert!(
        p.memory_plan().unwrap().buffer_bytes + p.memory_plan().unwrap().texture_bytes
            < DEFAULT_TEXTURE_BUDGET
    );
    let mut foreign = p.stages()[0].clone();
    foreign.ordinal = 0;
    assert!(p
        .footprint(&foreign, 0, p.windows(foreign.extent).next().unwrap())
        .is_err());
    for stage in p.stages() {
        for core in p.windows(stage.extent) {
            for binding in 0..6 {
                if stage.inputs[binding].is_some() {
                    let f = p.footprint(stage, binding, core).unwrap();
                    assert!(f.pixels() < 2 * (512 + 12u64).pow(2));
                }
            }
        }
    }
}
#[test]
#[ignore = "GPU + current pinned Native provider fixtures"]
fn native_complete_consumer_all_planes_two_grids() {
    let ctx = GpuContext::new().unwrap();
    let base = root();
    let mut reports = vec![];
    let mut cases = 0;
    for line in fs::read_to_string(base.join("cases.tsv")).unwrap().lines() {
        let v: Vec<_> = line.split_whitespace().collect();
        let name = v[0];
        if std::env::var("PM_MOISTURE_CASE").is_ok_and(|only| only != name) {
            continue;
        }
        let n = |i: usize| v[i].parse::<u32>().unwrap();
        let (w, h, mw, mh) = (n(1), n(2), n(3), n(4));
        let projection = if n(5) == 1 {
            MaskProjection::OriginalCanvas
        } else {
            MaskProjection::SourceFields
        };
        let face: f32 = v[6].parse().unwrap();
        let body: f32 = v[7].parse().unwrap();
        let dir = base.join(name);
        for edge in [n(8), n(9)] {
            let mut e = epoch(w, h, mw, mh, projection, face, body);
            pin_epoch(&mut e, &dir);
            let plan = ConsumerPlan::new(e.clone(), edge).unwrap();
            let native = MoisturePlan::new(
                w,
                h,
                &MoistureParams {
                    face_amount: face,
                    body_amount: body,
                    ..Default::default()
                },
                MaskCoverage::Present,
            )
            .unwrap();
            let pp = PyramidPlan::new(e.pyramid.clone(), edge, &native).unwrap();
            let ledger = Arc::new(Ledger::unlimited());
            let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
            pool.reserve_assets(1024).unwrap();
            let private = private(&dir.join(format!("private-{edge}")));
            let mut working = FileReader::new(
                &dir.join("working.rgba8"),
                e.pyramid.working_descriptor(),
                4,
            );
            let pyramid = {
                let mut input = PreMoistureWorking::new(&mut working, e.pyramid.clone()).unwrap();
                pp.run(
                    &ctx,
                    &mut pool,
                    &mut input,
                    &private,
                    ledger.clone(),
                    |_| Ok(()),
                )
                .unwrap()
            };
            let old105 = *ledger.state.lock().unwrap();
            let mut mask = FileReader::new(&dir.join("mask.rgba8"), e.mask, 4);
            let mut fields = FileReader::new(&dir.join("fields.f32"), e.fields.unwrap(), 16);
            let mut inputs = ConsumerInputs {
                working: &mut working,
                mask: &mut mask,
                fields: Some(&mut fields),
            };
            let mut c = plan
                .run(
                    &ctx,
                    &mut pool,
                    pyramid,
                    &mut inputs,
                    &private,
                    ledger.clone(),
                    |_, _| Ok(()),
                )
                .unwrap();
            let m = plan.memory_plan().unwrap();
            assert_eq!(
                *ledger.state.lock().unwrap(),
                (old105.0 + m.host_bytes, old105.1 + m.spool_bytes)
            );
            assert_eq!(pool.allocated_bytes(), 1024);
            let mut intermediate_reports = Vec::new();
            for stage in plan.stages() {
                if let Some(id) = stage.output {
                    let mut r = c.plane(id).unwrap();
                    if stage.extent.pixels() > r.max_window_pixels() {
                        let mut sentinel = [197u8; 4];
                        assert!(r
                            .read_window(
                                pm_gpu_engine::export::SourceWindow {
                                    origin: [0, 0],
                                    extent: stage.extent
                                },
                                &mut sentinel
                            )
                            .is_err());
                        assert_eq!(sentinel, [197; 4]);
                    }
                    intermediate_reports.push(format!("{{\"ordinal\":{},\"level\":{},\"entry\":\"{}\",\"pixels\":{},\"words\":{}}}", stage.ordinal, stage.level, stage.entry, stage.extent.pixels(), r.descriptor().words()));
                    let mut artifact=fs::File::create(dir.join(format!("stage-{}-edge-{edge}.gpu.words", stage.ordinal))).unwrap();
                    let expected = dir.join(format!("level-{}-{}.words", stage.level, stage.entry));
                    for window in plan.windows(stage.extent) {
                        let mut actual = vec![
                            0;
                            window.extent.pixels() as usize
                                * r.descriptor().words() as usize
                                * 4
                        ];
                        r.read_window(window, &mut actual).unwrap();
                        write_spool_tile(&mut artifact,stage.extent,window,r.descriptor().words() as usize*4,&actual);
                        let reference = read_tile(
                            &expected,
                            stage.extent,
                            window,
                            r.descriptor().words() as usize * 4,
                        );
                        assert!(
                            actual == reference,
                            "Native words {name} edge{edge} {} lv{} window{window:?} first={:?}",
                            stage.entry,
                            stage.level,
                            actual
                                .chunks_exact(4)
                                .zip(reference.chunks_exact(4))
                                .position(|(a, b)| a != b)
                        );
                    }
                }
            }
            let mut reader = c.working().unwrap();
            let extent = reader.descriptor().extent;
            if extent.pixels() > reader.max_window_pixels() {
                let mut sentinel = [197u8; 4];
                assert!(reader
                    .read_window(
                        pm_gpu_engine::export::SourceWindow {
                            origin: [0, 0],
                            extent
                        },
                        &mut sentinel
                    )
                    .is_err());
                assert_eq!(sentinel, [197; 4]);
            }
            let mut artifact=fs::File::create(dir.join(format!("edge-{edge}.gpu.rgba8"))).unwrap();
            let mut max = 0u8;
            let mut square = 0u64;
            for window in plan.windows(extent) {
                let mut actual = vec![0; window.extent.pixels() as usize * 4];
                reader.read_window(window, &mut actual).unwrap();
                write_spool_tile(&mut artifact,extent,window,4,&actual);
                let reference = read_tile(&dir.join(&reference_fixture::name("reference.rgb8")), extent, window, 3);
                for (p, t) in actual.chunks_exact(4).zip(reference.chunks_exact(3)) {
                    assert_eq!(p[3], 0);
                    for ch in 0..3 {
                        let d = p[ch].abs_diff(t[ch]);
                        max = max.max(d);
                        square += u64::from(d) * u64::from(d);
                    }
                }
            }
            drop(reader);
            let psnr = if square == 0 {
                f64::INFINITY
            } else {
                10. * (255f64.powi(2) * extent.pixels() as f64 * 3. / square as f64).log10()
            };
            assert!(
                max <= 1
                    && psnr
                        >= if name.contains("photo") || name.contains("raw") {
                            65.
                        } else {
                            54.
                        },
                "final Native {name}: max={max} PSNR={psnr}"
            );
            drop(artifact);
            let stats = c.stats().clone();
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
            drop(accepted);
            drop(inputs);
            assert_eq!(*ledger.state.lock().unwrap(), (0, 0));
            assert!(fs::read_dir(&private).unwrap().next().is_none());
            assert!(working.max_pixels <= u64::from(edge).pow(2));
            assert!(fields.max_pixels <= u64::from(edge).pow(2));
            reports.push(format!("{{\"case\":\"{name}\",\"edge\":{edge},\"max\":{max},\"psnr\":{},\"word_mismatches\":0,\"tiles\":{},\"pool_peak_bytes\":{},\"host_reserved_bytes\":{},\"spool_reserved_bytes\":{},\"source_max_gather_pixels\":{},\"stages\":[{}]}}",
                if psnr.is_finite(){psnr.to_string()}else{"null".into()},stats.tiles,stats.pool_peak_bytes,stats.host_reserved_bytes,stats.spool_reserved_bytes,working.max_pixels,intermediate_reports.join(",")));
            eprintln!(
                "complete Native {name} edge{edge} max={max} PSNR={psnr} tiles={} peak={}",
                stats.tiles, stats.pool_peak_bytes
            );
        }
        cases += 1;
    }
    if std::env::var("PM_MOISTURE_CASE").is_err() {
        assert!(cases >= 24);
    }
    fs::write(
        base.join("gpu-report.json"),
        format!(
            "{{\"device\":\"{}\",\"cases\":[{}]}}\n",
            ctx.identity.name,
            reports.join(",")
        ),
    )
    .unwrap();
}
