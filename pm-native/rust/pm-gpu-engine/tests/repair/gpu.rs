use super::{cases, repair::*};
use pm_gpu_engine::{
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use pm_render_contract::{build_inpaint_bundle_with_flags, InpaintBundlePatch};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn fixture(
    prefix: &Path,
    c: &cases::Case,
    p: &PreparedRepair,
    atlas: &pm_render_contract::BuiltInpaintBundle,
) {
    let u = p.uniforms();
    let [w, h] = p.output_extent();
    fs::write(
        prefix.with_extension("source"),
        bytemuck::cast_slice(&c.source),
    )
    .unwrap();
    fs::write(prefix.with_extension("atlas"), &atlas.bytes).unwrap();
    fs::write(prefix.with_extension("params"), bytemuck::bytes_of(u)).unwrap();
    fs::write(
        prefix.with_extension("operation.txt"),
        format!("{:?}\n", p.task()),
    )
    .unwrap();
    let points = match p.task() {
        RepairTask::Patch(op) | RepairTask::Scores(op) => op.points.clone(),
        _ => vec![[0.0; 2]],
    };
    fs::write(
        prefix.with_extension("points"),
        bytemuck::cast_slice(&points),
    )
    .unwrap();
    let catchlight = u.flags[1];
    fs::write(
        prefix.with_extension("meta"),
        format!(
            "{} {} {} {} {} {} {} {} {} {} {} {}\n{} {} {} {} {} {} {} {} {} {} {}\n",
            c.width,
            c.height,
            atlas.width,
            atlas.height,
            points.len(),
            u.operation[0],
            u.roi[0],
            u.roi[1],
            w,
            h,
            u.operation[3],
            u.flags[2],
            u.brush[0],
            u.brush[1],
            u.brush[2],
            u.offset_eye[0],
            u.offset_eye[1],
            u.offset_eye[3],
            u.eye[0],
            u.eye[1],
            catchlight,
            u.eye[2],
            u.eye[3]
        ),
    )
    .unwrap();
    if let Some(display) = &c.display {
        fs::write(prefix.with_extension("display"), display).unwrap();
    }
    if u.operation[3] != 1 {
        let original: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    let sx = if u.operation[3] >= 4 {
                        ((x as f32 + 0.5) * c.width as f32 / w as f32) as u32
                    } else {
                        x + u.roi[0]
                    };
                    let sy = if u.operation[3] >= 4 {
                        ((y as f32 + 0.5) * c.height as f32 / h as f32) as u32
                    } else {
                        y + u.roi[1]
                    };
                    let v =
                        c.source[(sy.min(c.height - 1) * c.width + sx.min(c.width - 1)) as usize];
                    std::array::from_fn::<_, 4, _>(|channel| {
                        if channel == 3 {
                            255
                        } else {
                            let v = v[channel].clamp(0.0, 1.0);
                            ((if v <= 0.0031308 {
                                v * 12.92
                            } else {
                                1.055 * v.powf(1.0 / 2.4) - 0.055
                            }) * 255.0)
                                .round() as u8
                        }
                    })
                })
            })
            .collect();
        fs::write(
            prefix.with_extension("original"),
            c.display.as_ref().unwrap_or(&original),
        )
        .unwrap();
    }
}
fn readback(ctx: &GpuContext, buffer: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("caller repair readback"),
        size: bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
    ctx.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let bytes = staging.slice(..).get_mapped_range().to_vec();
    staging.unmap();
    bytes
}
#[test]
#[ignore = "real GPU + existing CPU AOT; run ml/tools/verify_wgpu_repair.sh PM_GPU_INDEX=0 single-thread"]
fn native_aot_parity_and_transaction_guards() {
    let reference =
        std::env::var_os("PM_REPAIR_REFERENCE").expect("run ml/tools/verify_wgpu_repair.sh");
    let qa = std::env::var_os("PM_REPAIR_QA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/repair")
        });
    fs::create_dir_all(&qa).unwrap();
    let _ = fs::remove_file(qa.join("report.json"));
    fs::write(
        qa.join("test-executable.txt"),
        std::env::current_exe()
            .unwrap()
            .to_string_lossy()
            .as_bytes(),
    )
    .unwrap();
    let ctx = GpuContext::new().unwrap();
    eprintln!("repair GPU: {:?}", ctx.identity);
    let pass = RepairPass::new(&ctx.device);
    ctx.check().unwrap();
    let mut reports = Vec::new();
    let mut peak = 0;
    for c in cases::cases() {
        let p = PreparedRepair::new(cases::EPOCH, [c.width, c.height], c.task.clone()).unwrap();
        let plan = p.resource_plan();
        peak = peak.max(plan.total_bytes);
        let refs: Vec<_> = c
            .patches
            .iter()
            .map(|(rect, bytes)| InpaintBundlePatch {
                source_rect: *rect,
                rgba: bytes,
            })
            .collect();
        let atlas = build_inpaint_bundle_with_flags(
            c.width,
            c.height,
            cases::EPOCH.source_revision,
            &refs,
            if refs.is_empty() { 0 } else { 1 },
        )
        .unwrap();
        let descriptor = atlas
            .mapping_descriptor(cases::EPOCH.source_id, cases::EPOCH.inpaint_revision)
            .unwrap();
        let accepted = AcceptedRepairs::new(cases::EPOCH, descriptor, &atlas.bytes).unwrap();
        let source = LinearSource::new(cases::EPOCH, c.width, c.height, &c.source).unwrap();
        let prefix = qa.join(&c.name);
        fixture(&prefix, &c, &p, &atlas);
        assert!(
            Command::new(&reference)
                .arg(&prefix)
                .status()
                .unwrap()
                .success(),
            "reference {}",
            c.name
        );
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        pool.reserve_sidecars(plan.total_bytes - plan.readback_bytes)
            .unwrap();
        pool.reserve_staging(plan.readback_bytes).unwrap();
        assert_eq!(pool.allocated_bytes(), plan.total_bytes);
        let buffers: Vec<_> = plan
            .buffers()
            .into_iter()
            .map(|size| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("caller budgeted repair resource"),
                    size,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let resources = RepairBuffers {
            gather: &buffers[0],
            points: &buffers[1],
            scratch: [&buffers[2], &buffers[3], &buffers[4]],
            output: &buffers[5],
        };
        let gathered = gather(
            &p,
            &source,
            Some(&accepted),
            c.display.as_deref(),
            plan.total_bytes,
        )
        .unwrap();
        upload_inputs(&ctx.queue, &p, &resources, &gathered, plan.total_bytes).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &p,
                cases::EPOCH,
                &resources,
                plan.total_bytes - 1
            )
            .is_err());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &p,
                RepairEpoch {
                    inpaint_revision: cases::EPOCH.inpaint_revision + 1,
                    ..cases::EPOCH
                },
                &resources,
                plan.total_bytes
            )
            .is_err());
        pass.encode(
            &ctx.device,
            &mut encoder,
            &p,
            cases::EPOCH,
            &resources,
            plan.total_bytes,
        )
        .unwrap();
        ctx.queue.submit([encoder.finish()]);
        let actual = readback(&ctx, &buffers[5], plan.output_bytes);
        ctx.check().unwrap();
        let expected = fs::read(prefix.with_extension("native")).unwrap();
        fs::write(prefix.with_extension("gpu"), &actual).unwrap();
        let mut max = 0;
        let mut mse = 0.0;
        let mut score_error = 0.0f32;
        let mut psnr = 999.0;
        if matches!(p.task(), RepairTask::Scores(_)) {
            let native: Vec<f32> = expected
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let gpu: Vec<f32> = actual
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            for (&a, &b) in native.iter().zip(&gpu) {
                if a >= 1e29 {
                    assert_eq!(a, b, "invalid candidate sentinel");
                    continue;
                }
                score_error = score_error.max((a - b).abs());
                assert!(
                    (a - b).abs() <= 0.0005 + a.abs() * 0.00002,
                    "score {}: native={a} gpu={b}",
                    c.name
                );
            }
            let best = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            assert_eq!(
                best(&native),
                best(&gpu),
                "auto source selection changed: {}",
                c.name
            );
        } else {
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                let d = a.abs_diff(b);
                max = max.max(d);
                mse += f64::from(d).powi(2);
                if i % 4 == 3 {
                    assert_eq!(a, b, "coverage alpha {}", c.name);
                }
                if matches!(p.task(), RepairTask::Dust(_)) && (i % 4 == 0 || i % 4 == 2) {
                    assert_eq!(a, b, "dust class {}", c.name);
                }
            }
            mse /= actual.len() as f64;
            if mse > 0.0 {
                psnr = 10.0 * (255.0f64.powi(2) / mse).log10();
            }
            let gate = if [
                "opacity-zero",
                "red-eye-not-found",
                "pet-eye-not-found",
                "source-preview",
            ]
            .contains(&c.name.as_str())
            {
                65.0
            } else {
                54.0
            };
            assert!(
                max <= 1 && psnr >= gate,
                "{}: max={max} PSNR={psnr} gate={gate}",
                c.name
            );
        }
        eprintln!(
            "{} max={max} psnr={psnr:.4} score_error={score_error:.8} bytes={}",
            c.name, plan.total_bytes
        );
        reports.push(format!("{{\"name\":\"{}\",\"max_lsb\":{max},\"psnr_db\":{psnr},\"score_max_abs\":{score_error},\"tracked_bytes\":{},\"width\":{},\"height\":{},\"kind\":{}}}",c.name,plan.total_bytes,p.output_extent()[0],p.output_extent()[1],p.uniforms().operation[3]));
        assert_eq!(source.epoch(), cases::EPOCH);
    }
    fs::write(qa.join("report.json"),format!("{{\"component_only\":true,\"reference\":\"existing CPU Halide AOT\",\"sdr_psnr_gate\":54,\"neutral_psnr_gate\":65,\"max_lsb_gate\":1,\"peak_fixture_tracked_bytes\":{peak},\"cases\":[{}]}}\n",reports.join(","))).unwrap();
    fs::write(qa.join("adapter.txt"), format!("{:?}\n", ctx.identity)).unwrap();
}
