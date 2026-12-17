#[path = "../../../test-support/reference_fixture.rs"]
mod reference_fixture;
use crate::{cases, raw_denoise::*};
use pm_gpu_engine::{
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
fn read(ctx: &GpuContext, buffer: &wgpu::Buffer) -> Vec<f32> {
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("reserved RAW readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = ctx.device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(buffer, 0, &b, 0, b.size());
    ctx.queue.submit([e.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    b.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let floats = b
        .slice(..)
        .get_mapped_range()
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    b.unmap();
    floats
}
fn floats(path: impl AsRef<Path>) -> Vec<f32> {
    fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn save(path: impl AsRef<Path>, values: &[f32]) {
    fs::write(path, bytemuck::cast_slice(values)).unwrap();
}
fn suffix(p: &Path, s: &str) -> PathBuf {
    PathBuf::from(format!("{}{s}", p.display()))
}
fn fixture(p: &Path, c: &cases::Case, r: &PreparedRaw) {
    let m = &c.metadata;
    let d = c.descriptor;
    let out = r.output_region();
    let acc = r.accumulator_region();
    let mut meta = format!(
        "{} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",
        d.width,
        d.height,
        m.orientation,
        out[0],
        out[1],
        out[2],
        out[3],
        acc[0],
        acc[1],
        acc[2],
        acc[3],
        m.black_pattern_width,
        m.black_pattern_height,
        c.amount,
        r.tile_indices().len()
    );
    let last = *m.tiles(d.width, d.height).last().unwrap();
    for i in r.tile_indices() {
        let [x, y] = r.tile_origin(*i).unwrap();
        meta += &format!(
            "{i} {x} {y} {} {} {} {}\n",
            u8::from(x > 0),
            u8::from(x < last[0]),
            u8::from(y > 0),
            u8::from(y < last[1])
        );
    }
    fs::write(suffix(p, ".meta"), meta).unwrap();
    fs::write(suffix(p, ".raw-u16"), bytemuck::cast_slice(&c.raw)).unwrap();
    fs::write(
        suffix(p, ".pattern"),
        bytemuck::cast_slice(&m.black_pattern),
    )
    .unwrap();
    save(suffix(p, ".original"), &c.original);
    let mut cal = vec![f32::from(m.red_offset[0]), f32::from(m.red_offset[1])];
    cal.extend(m.cfa_channels.iter().flatten().map(|v| f32::from(*v)));
    cal.push(m.black as f32);
    cal.extend(m.channel_black.map(|v| v as f32));
    cal.push(m.white_level as f32);
    cal.extend(m.daylight_wb);
    cal.extend(m.rgb_cam.iter().flatten());
    save(suffix(p, ".calibration"), &cal);
}
fn compare(p: &Path, label: &str, gpu: &[f32], reference: &[f32], abs: f64, rel: f64) -> String {
    assert_eq!(gpu.len(), reference.len());
    let mut max = 0.0f64;
    let mut sq = 0.0;
    let mut max_relative = 0.0f64;
    for (&g, &t) in gpu.iter().zip(reference) {
        assert!(g.is_finite() && t.is_finite(), "non-finite {label}");
        let delta = (f64::from(g) - f64::from(t)).abs();
        assert!(
            delta <= abs + rel * f64::from(t).abs(),
            "{} {label}: gpu {g} reference {t} delta {delta} gate {}",
            p.display(),
            abs + rel * f64::from(t).abs()
        );
        max = max.max(delta);
        sq += delta * delta;
        max_relative = max_relative.max(delta / f64::from(t).abs().max(1.0e-12));
    }
    format!("{{\"stage\":\"{label}\",\"samples\":{},\"max_abs\":{max},\"rms\":{},\"max_relative\":{max_relative},\"abs_gate\":{abs},\"relative_gate\":{rel}}}",gpu.len(),(sq/gpu.len() as f64).sqrt())
}
#[test]
#[ignore = "requires GPU + actual AOT archives; PM_GPU_INDEX=0 --ignored --test-threads=1"]
fn real_aot_parity_cases_and_transaction_failure_guards() {
    let reference =
        std::env::var_os("PM_RAW_DENOISE_REFERENCE").expect("run ml/tools/verify_raw_denoise.sh");
    let dir = PathBuf::from(std::env::var_os("PM_RAW_DENOISE_QA").expect("QA directory required"));
    fs::create_dir_all(&dir).unwrap();
    let _ = fs::remove_file(dir.join("report.json"));
    let ctx = GpuContext::new().unwrap();
    eprintln!("RAW adapter: {:?}", ctx.identity);
    let pass = RawDenoisePass::new(&ctx.device);
    ctx.check().unwrap();
    let mut reports = Vec::new();
    for c in cases::cases() {
        let p = dir.join(&c.name);
        let prepared = PreparedRaw::new(c.descriptor, &c.metadata, c.roi).unwrap();
        fixture(&p, &c, &prepared);
        assert!(Command::new(&reference)
            .arg(&p)
            .arg("prepare")
            .status()
            .unwrap()
            .success());
        let plan = prepared.resource_plan().clone();
        let indices = prepared.tile_indices().to_vec();
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        pool.reserve_sidecars(plan.total_bytes).unwrap();
        pool.reserve_staging(plan.readback_bytes).unwrap();
        assert_eq!(
            pool.allocated_bytes(),
            plan.total_bytes + plan.readback_bytes
        );
        let reservation = pool.allocated_bytes();
        assert!(pool.reserve_sidecars(DEFAULT_TEXTURE_BUDGET).is_err());
        assert_eq!(pool.allocated_bytes(), reservation);
        assert!(RawResources::new(&ctx.device, prepared.clone(), plan.total_bytes - 1).is_err());
        let mut r = RawResources::new(&ctx.device, prepared, plan.total_bytes).unwrap();
        let key = RawJobKey {
            source_id: c.descriptor.source_id,
            source_revision: c.descriptor.revision,
            ai_revision: 17,
        };
        let stale = RawJobKey {
            ai_revision: 18,
            ..key
        };
        assert!(r.model_input(key).is_err());
        assert!(pass.develop(&ctx.device, &ctx.queue, &mut r, key).is_err());
        r.begin(&ctx.device, &ctx.queue, key).unwrap();
        assert!(pass.develop(&ctx.device, &ctx.queue, &mut r, key).is_err());
        let mut stages = Vec::new();
        let mut max_bayer_dn = 0.0f64;
        for &index in &indices {
            let tile = suffix(&p, &format!(".tile-{index}"));
            assert!(pass
                .prepare(&ctx.device, &ctx.queue, &mut r, stale, index, &c.raw)
                .is_err());
            assert!(pass
                .prepare(
                    &ctx.device,
                    &ctx.queue,
                    &mut r,
                    key,
                    index,
                    &c.raw[..c.raw.len() - 1]
                )
                .is_err());
            pass.prepare(&ctx.device, &ctx.queue, &mut r, key, index, &c.raw)
                .unwrap();
            let input = read(&ctx, r.model_input(key).unwrap().buffer);
            save(suffix(&tile, ".gpu-input"), &input);
            let reference_input = floats(suffix(&tile, &reference_fixture::name(".reference-input")));
            stages.push(compare(
                &p,
                "prepare",
                &input,
                &reference_input,
                1.3e-7,
                1.3e-7,
            ));
            let raw_dn = input
                .iter()
                .zip(&reference_input)
                .map(|(a, b)| {
                    f64::from((a - b).abs()) * f64::from(c.metadata.white_level - c.metadata.black)
                })
                .fold(0.0f64, f64::max);
            max_bayer_dn = max_bayer_dn.max(raw_dn);
            assert!(
                raw_dn <= 0.016,
                "Bayer normalization error {raw_dn} integer DN"
            );
            let prediction = cases::prediction(&reference_input, c.kind, index);
            save(suffix(&tile, ".prediction"), &prediction);
            if index == indices[0] {
                let previous = read(&ctx, r.accumulator(key).unwrap());
                let mut bad = prediction.clone();
                bad[3001] = f32::NAN;
                assert!(pass
                    .finish(&ctx.device, &ctx.queue, &mut r, key, index, &bad)
                    .is_err());
                bad[3001] = f32::INFINITY;
                assert!(pass
                    .finish(&ctx.device, &ctx.queue, &mut r, key, index, &bad)
                    .is_err());
                assert!(pass
                    .finish(&ctx.device, &ctx.queue, &mut r, stale, index, &prediction)
                    .is_err());
                assert!(pass
                    .finish(&ctx.device, &ctx.queue, &mut r, key, index + 1, &prediction)
                    .is_err());
                assert!(pass
                    .finish(
                        &ctx.device,
                        &ctx.queue,
                        &mut r,
                        key,
                        index,
                        &prediction[..prediction.len() - 1]
                    )
                    .is_err());
                assert_eq!(
                    read(&ctx, r.accumulator(key).unwrap()),
                    previous,
                    "failed predictions must preserve accumulator"
                );
            }
            pass.finish(&ctx.device, &ctx.queue, &mut r, key, index, &prediction)
                .unwrap();
            save(
                suffix(&tile, ".gpu-gain"),
                &read(&ctx, r.gain_buffer(key).unwrap())[..3],
            );
            save(
                suffix(&tile, ".gpu-finished"),
                &read(&ctx, r.finished_tile(key).unwrap().buffer),
            );
            assert!(pass
                .finish(&ctx.device, &ctx.queue, &mut r, key, index, &prediction)
                .is_err());
        }
        pass.develop(&ctx.device, &ctx.queue, &mut r, key).unwrap();
        save(
            suffix(&p, ".gpu-accumulator"),
            &read(&ctx, r.accumulator(key).unwrap()),
        );
        save(
            suffix(&p, ".gpu-cleaned"),
            &read(&ctx, r.cleaned(key).unwrap()),
        );
        for amount in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            assert!(pass
                .blend(&ctx.device, &ctx.queue, &mut r, key, &c.original, amount)
                .is_err());
        }
        let mut bad = c.original.clone();
        bad[0] = f32::NAN;
        assert!(pass
            .blend(&ctx.device, &ctx.queue, &mut r, key, &bad, c.amount)
            .is_err());
        let blended = pass
            .blend(&ctx.device, &ctx.queue, &mut r, key, &c.original, c.amount)
            .unwrap();
        let blended = read(&ctx, blended);
        save(suffix(&p, ".gpu-blended"), &blended);
        if c.amount == 0.0 {
            assert_eq!(
                blended, c.original,
                "amount zero must preserve all finite original components"
            );
        }
        assert!(Command::new(&reference)
            .arg(&p)
            .arg("full")
            .status()
            .unwrap()
            .success());
        for &index in &indices {
            let tile = suffix(&p, &format!(".tile-{index}"));
            stages.push(compare(
                &p,
                "gain",
                &floats(suffix(&tile, ".gpu-gain")),
                &floats(suffix(&tile, &reference_fixture::name(".reference-gain"))),
                0.25,
                2.0e-7,
            ));
            stages.push(compare(
                &p,
                "finish",
                &floats(suffix(&tile, ".gpu-finished")),
                &floats(suffix(&tile, &reference_fixture::name(".reference-finished"))),
                2.0e-6,
                2.0e-6,
            ));
        }
        for stage in ["accumulator", "cleaned", "blended"] {
            stages.push(compare(
                &p,
                stage,
                &floats(suffix(&p, &format!(".gpu-{stage}"))),
                &floats(suffix(&p, &reference_fixture::name(&format!(".reference-{stage}")))),
                3.0e-6,
                2.0e-6,
            ));
        }
        ctx.check().unwrap();
        eprintln!(
            "{}: {} tiles, {} reserved bytes: passed",
            c.name,
            indices.len(),
            pool.allocated_bytes()
        );
        reports.push(format!("{{\"name\":\"{}\",\"tiles\":{},\"cfa_red_offset\":[{},{}],\"flip\":{},\"amount\":{},\"gpu_data_bytes\":{},\"readback_bytes\":{},\"max_bayer_dn_error\":{max_bayer_dn},\"stages\":[{}]}}",c.name,indices.len(),c.metadata.red_offset[0],c.metadata.red_offset[1],c.metadata.orientation,c.amount,plan.total_bytes,plan.readback_bytes,stages.join(",")));
        let before = read(&ctx, r.cleaned(key).unwrap());
        let wrong = RawJobKey {
            source_revision: 99,
            ..key
        };
        assert!(r.begin(&ctx.device, &ctx.queue, wrong).is_err());
        assert_eq!(read(&ctx, r.cleaned(key).unwrap()), before);
        r.begin(&ctx.device, &ctx.queue, stale).unwrap();
        assert!(r.cleaned(key).is_err());
        assert!(r.cleaned(stale).is_err());
        assert!(read(&ctx, r.accumulator(stale).unwrap())
            .iter()
            .all(|v| *v == 0.0));
        drop(r);
        pool.reserve_sidecars(0).unwrap();
        pool.reserve_staging(0).unwrap();
        assert_eq!(pool.allocated_bytes(), 0);
    }
    fs::write(dir.join("report.json"),format!("{{\"reference\":\"prebuilt Halide CPU AOT six native generators\",\"prediction_source\":\"deterministic millionfold camera RGB fixtures; no model inference\",\"adapter\":\"{}\",\"cases\":[{}],\"passed\":true}}",ctx.identity.name,reports.join(","))).unwrap();
}
