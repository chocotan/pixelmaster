//! Compiles against registered production library, never #[path] production copies.
use pm_gpu_engine as engine;
#[path = "oracle.rs"]
mod oracle;
use oracle::{read_tile, whole, write_spool_tile};
#[path = "support.rs"]
mod support;
use pm_gpu_engine::{
    export::moisture_pyramid::*,
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use std::{fs, sync::Arc};
use support::*;
#[test]
fn pure_actual_source_and_100mp_planning() {
    let source = actual_shader_source().unwrap();
    assert_eq!(
        source,
        shader_source_from_components(
            &pm_gpu_engine::passes::portrait_beauty::moisture::byte_shader_sources()[0]
        )
        .unwrap()
    );
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert!(shader_source_from_components("not production source").is_err());
    let p = plan(epoch(10000, 10000), 512);
    let m = p.memory_plan().unwrap();
    assert!(m.texture_bytes + m.buffer_bytes < DEFAULT_TEXTURE_BUDGET);
    assert_eq!(p.stages()[0].extent.width, 10048);
    assert!(p.stages()[0].extent.pixels() * 8 > DEFAULT_TEXTURE_BUDGET);
    assert!(m.spool_bytes > 1_000_000_000);
    assert!(m.host_bytes < 32 * 1024 * 1024);
    assert!(std::mem::size_of::<NativeYuv>() == 8);
    fs::create_dir_all(root()).unwrap();
    fs::write(root().join("pyramid.actual.wgsl"), source).unwrap();
    fs::write(root().join("planning-100mp.json"),format!("{{\"source_pixels\":100000000,\"pixel_execution\":false,\"stage_pixels\":{:?},\"texture_bytes\":{},\"buffer_bytes\":{},\"host_bytes\":{},\"spool_bytes\":{}}}\n",p.stages().map(|s|s.extent.pixels()),m.texture_bytes,m.buffer_bytes,m.host_bytes,m.spool_bytes)).unwrap();
}
#[test]
#[ignore = "GPU + prepare_moisture_pyramid.py current Native fixtures"]
fn native_five_levels_and_whole_gpu_exact_24_cases() {
    let ctx = GpuContext::new().unwrap();
    let base = root();
    let mut reports = Vec::new();
    let mut count = 0;
    let ledger = Arc::new(Ledger::unlimited());
    for line in fs::read_to_string(base.join("cases.tsv")).unwrap().lines() {
        let v: Vec<_> = line.split_whitespace().collect();
        let name = v[0];
        let w: u32 = v[1].parse().unwrap();
        let h: u32 = v[2].parse().unwrap();
        let edge: u32 = v[3].parse().unwrap();
        let dir = base.join(name);
        let e = epoch(w, h);
        let p = plan(e.clone(), edge);
        whole(&ctx, &dir, w, h, p.stages());
        let mut edges = vec![edge];
        if ["odd-seams", "prepared-photo", "prepared-raw"].contains(&name) {
            edges.push(97);
        }
        if name == "stream-4mp" {
            edges.push(256);
        }
        for edge in edges {
            let p = plan(e.clone(), edge);
            let m = p.memory_plan().unwrap();
            let private = directory(&dir.join(format!("private-{edge}")));
            let mut source = FileSource::new(&dir.join("working.rgba8"), &e);
            let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
            pool.reserve_assets(1024).unwrap();
            let mut working = PreMoistureWorking::new(&mut source, e.clone()).unwrap();
            let mut candidate = p
                .run(
                    &ctx,
                    &mut pool,
                    &mut working,
                    &private,
                    ledger.clone(),
                    |_| Ok(()),
                )
                .unwrap();
            assert_eq!(pool.allocated_bytes(), 1024);
            assert_eq!(*ledger.state.lock().unwrap(), (m.host_bytes, m.spool_bytes));
            assert_eq!(
                candidate.stats().stage_pixels,
                p.stages().map(|s| s.extent.pixels())
            );
            for level in PyramidLevel::ALL {
                let lv = level as usize;
                let mut reader = candidate.level(level).unwrap();
                assert_eq!(reader.descriptor().epoch, e);
                let mut artifact=fs::File::create(dir.join(format!("stage-{lv}.edge-{edge}.window-gpu.native2word"))).unwrap();
                for tile in p.windows(level) {
                    let mut actual = vec![NativeYuv::default(); tile.extent.pixels() as usize];
                    reader.read_window(tile, &mut actual).unwrap();
                    let bytes: &[u8] = bytemuck::cast_slice(&actual);
                    write_spool_tile(&mut artifact,p.stages()[lv].extent,tile,8,bytes);
                    for kind in ["native2word", "whole-gpu.native2word"] {
                        let expected = read_tile(
                            &dir.join(format!("stage-{lv}.{kind}")),
                            p.stages()[lv].extent,
                            tile,
                        );
                        assert!(
                            bytes == expected,
                            "{name} edge={edge} level={lv} tile={tile:?} first word mismatch {:?}",
                            bytes
                                .chunks_exact(4)
                                .zip(expected.chunks_exact(4))
                                .position(|(a, b)| a != b)
                        );
                    }
                }
            }
            let stats = candidate.stats().clone();
            let mut accepted = None;
            candidate
                .accept(
                    &ctx,
                    &e,
                    &working,
                    |_| Ok(()),
                    |c| {
                        accepted = Some(c);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(*ledger.state.lock().unwrap(), (m.host_bytes, m.spool_bytes));
            drop(accepted);
            drop(working);
            assert_eq!(*ledger.state.lock().unwrap(), (0, 0));
            assert!(fs::read_dir(&private).unwrap().next().is_none());
            assert!(source.max_pixels <= u64::from(edge) * u64::from(edge));
            reports.push(format!("{{\"case\":\"{name}\",\"width\":{w},\"height\":{h},\"edge\":{edge},\"stage_pixels\":{:?},\"tiles\":{},\"pool_peak_bytes\":{},\"host_reserved_bytes\":{},\"spool_reserved_bytes\":{},\"source_max_gather_pixels\":{},\"native_word_mismatches\":0,\"whole_gpu_word_mismatches\":0}}",stats.stage_pixels,stats.tiles,stats.pool_peak_bytes,stats.host_reserved_bytes,stats.spool_reserved_bytes,source.max_pixels));
            eprintln!(
                "exact Native+wholeGPU {name} edge={edge} pixels={:?} pool_peak={} host={} disk={}",
                stats.stage_pixels,
                stats.pool_peak_bytes,
                stats.host_reserved_bytes,
                stats.spool_reserved_bytes
            );
        }
        count += 1;
    }
    assert!(count >= 24);
    for lv in 0..5 {
        let f = |n: &str| {
            fs::read_dir(base.join(n))
                .unwrap()
                .map(|p| p.unwrap().path())
                .find(|p| {
                    p.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with(&format!("stage-{lv}.edge-31.window"))
                })
                .unwrap()
        };
        assert_eq!(
            fs::read(f("alpha-zero")).unwrap(),
            fs::read(f("alpha-full")).unwrap()
        );
        assert_eq!(
            fs::read(f("alpha-zero")).unwrap(),
            fs::read(f("alpha-random")).unwrap()
        );
    }
    fs::write(base.join("gpu-report.json"),format!("{{\"device\":\"{}\",\"cases\":[{}],\"native_current_runtime_exact\":true,\"scope\":\"original five-level packed pyramid only\"}}\n",ctx.identity.name,reports.join(","))).unwrap();
}
