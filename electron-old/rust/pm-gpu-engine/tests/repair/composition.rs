use super::{cases::EPOCH, repair::*};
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
fn texture(ctx: &GpuContext, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("caller S1 compose fixture"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, t: &wgpu::Texture, data: &[[f32; 4]]) {
    ctx.queue.write_texture(
        t.as_image_copy(),
        bytemuck::cast_slice(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width() * 16),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
fn read(ctx: &GpuContext, t: &wgpu::Texture, pixel_bytes: u32) -> Vec<u8> {
    let stride = (t.width() * pixel_bytes).div_ceil(256) * 256;
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride) * u64::from(t.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = ctx.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &b,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(t.height()),
            },
        },
        t.size(),
    );
    ctx.queue.submit([e.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    b.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let bytes = b
        .slice(..)
        .get_mapped_range()
        .chunks_exact(stride as usize)
        .flat_map(|row| row[..(t.width() * pixel_bytes) as usize].iter().copied())
        .collect();
    b.unmap();
    bytes
}
fn floats(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn encoded(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    ((if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }) * 255.0)
        .round() as u8
}
#[test]
#[ignore = "real GPU and small production-graph JIT; run ml/tools/verify_wgpu_repair.sh single-thread"]
fn source_geometry_composition_matches_native_jit() {
    let reference =
        std::env::var_os("PM_REPAIR_COMPOSITION_REFERENCE").expect("run repair verification script");
    let qa = std::env::var_os("PM_REPAIR_QA")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/repair")
        });
    let ctx = GpuContext::new().unwrap();
    let pass = RepairCompositionPass::new(&ctx.device);
    ctx.check().unwrap();
    let mut reports = vec![];
    for index in 0..9 {
        let prefix = qa.join(format!("composition-{index}"));
        let (w, h) = (18u32, 14u32);
        let (sw, sh) = if index == 5 {
            (16384u32, 4u32)
        } else {
            (96u32, 80u32)
        };
        let rect = if index == 5 {
            [15990, 0, 80, 4]
        } else {
            [25, 20, 40, 40]
        };
        let patch: Vec<u8> = (0..rect[2] * rect[3])
            .flat_map(|k| {
                [
                    ((k * 13) % 256) as u8,
                    ((k * 37 + 77) % 256) as u8,
                    ((k * 19 + 22) % 256) as u8,
                    if index == 8 { (k % 256) as u8 } else { 255 },
                ]
            })
            .collect();
        let transparent = [180, 80, 25, 0].repeat(12 * 12);
        let mut refs = vec![];
        if index != 0 {
            refs.push(InpaintBundlePatch {
                source_rect: rect,
                rgba: &patch,
            });
        }
        if index == 4 {
            refs.push(InpaintBundlePatch {
                source_rect: [37, 29, 12, 12],
                rgba: &transparent,
            });
        }
        let flags = if index == 2 || index == 7 || index == 8 {
            1
        } else if index == 4 {
            2
        } else {
            0
        };
        let bundle =
            build_inpaint_bundle_with_flags(sw, sh, EPOCH.source_revision, &refs, flags).unwrap();
        let descriptor = bundle
            .mapping_descriptor(EPOCH.source_id, EPOCH.inpaint_revision)
            .unwrap();
        let accepted = AcceptedRepairs::new(EPOCH, descriptor, &bundle.bytes).unwrap();
        let blemish = if index == 1 || index == 2 { 0.0 } else { 35.0 };
        let p = PreparedComposition::new(&accepted, [w, h], blemish).unwrap();
        let plan: CompositionPlan = p.resource_plan();
        assert_eq!(p.epoch(), EPOCH);
        assert_eq!(plan.image_bytes, u64::from(w) * u64::from(h) * 52);
        let scene: Vec<[f32; 4]> = (0..w * h)
            .map(|k| {
                [
                    0.05 + k as f32 / 220.0,
                    0.1 + k as f32 / 180.0,
                    1.3 - k as f32 / 410.0,
                    0.31,
                ]
            })
            .collect();
        let geometry: Vec<[f32; 4]> = (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    let (sx, sy) = if index == 5 {
                        (16000.25 + x as f32 * 2.125, 0.6 + y as f32 * 0.2)
                    } else if index == 6 {
                        (-1.0 + x as f32 * 6.125, -0.6 + y as f32 * 6.875)
                    } else if index == 7 {
                        (
                            25.0 + x as f32 * 2.1 + y as f32 * 0.4,
                            55.0 - x as f32 * 0.7 - y as f32 * 1.8,
                        )
                    } else {
                        (23.75 + x as f32 * 2.5, 18.125 + y as f32 * 3.0)
                    };
                    [(sx + 0.5) / sw as f32, (sy + 0.5) / sh as f32, 0.0, 1.0]
                })
            })
            .collect();
        fs::write(
            prefix.with_extension("compose-meta"),
            format!(
                "{sw} {sh} {} {} {w} {h} {blemish}\n",
                bundle.width, bundle.height
            ),
        )
        .unwrap();
        fs::write(prefix.with_extension("scene"), bytemuck::cast_slice(&scene)).unwrap();
        fs::write(
            prefix.with_extension("geometry"),
            bytemuck::cast_slice(&geometry),
        )
        .unwrap();
        fs::write(prefix.with_extension("atlas"), &bundle.bytes).unwrap();
        assert!(Command::new(&reference)
            .arg(&prefix)
            .status()
            .unwrap()
            .success());
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        pool.reserve_sidecars(plan.total_bytes).unwrap();
        pool.reserve_staging(u64::from((w * 16).div_ceil(256) * 256) * u64::from(h))
            .unwrap();
        let input = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
        let fields = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
        let output = texture(&ctx, w, h, wgpu::TextureFormat::Rgba32Float);
        let coverage = texture(&ctx, w, h, wgpu::TextureFormat::R32Float);
        let atlas = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: plan.atlas_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let metadata = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: plan.metadata_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        upload(&ctx, &input, &scene);
        upload(&ctx, &fields, &geometry);
        let r = CompositionResources {
            scene: &input,
            geometry: SourceGeometry {
                epoch: EPOCH,
                texture: &fields,
            },
            atlas: &atlas,
            metadata: &metadata,
            output: &output,
            coverage: &coverage,
        };
        upload_composition(&ctx.queue, &p, &accepted, &r, plan.total_bytes).unwrap();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &p,
                EPOCH,
                &r,
                plan.total_bytes - 1
            )
            .is_err());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &p,
                RepairEpoch {
                    source_revision: 8,
                    ..EPOCH
                },
                &r,
                plan.total_bytes
            )
            .is_err());
        let wrong_geometry = CompositionResources {
            geometry: SourceGeometry {
                epoch: EPOCH,
                texture: &coverage,
            },
            ..r
        };
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &p,
                EPOCH,
                &wrong_geometry,
                plan.total_bytes
            )
            .is_err());
        let alias = CompositionResources {
            output: &input,
            geometry: SourceGeometry {
                epoch: EPOCH,
                texture: &fields,
            },
            ..r
        };
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &p,
                EPOCH,
                &alias,
                plan.total_bytes
            )
            .is_err());
        pass.encode(&ctx.device, &mut encoder, &p, EPOCH, &r, plan.total_bytes)
            .unwrap();
        ctx.queue.submit([encoder.finish()]);
        let actual = read(&ctx, &output, 16);
        let cov = read(&ctx, &coverage, 4);
        ctx.check().unwrap();
        fs::write(prefix.with_extension("compose-gpu"), &actual).unwrap();
        fs::write(prefix.with_extension("coverage-gpu"), &cov).unwrap();
        let native = fs::read(prefix.with_extension("compose-native")).unwrap();
        let native_cov = fs::read(prefix.with_extension("coverage-native")).unwrap();
        let mut max_linear = 0.0f32;
        let mut max_byte = 0u8;
        let mut mse = 0.0;
        for (k, (a, b)) in floats(&actual).into_iter().zip(floats(&native)).enumerate() {
            max_linear = max_linear.max((a - b).abs());
            if k % 4 == 3 {
                assert_eq!(a, b);
                continue;
            }
            let d = encoded(a).abs_diff(encoded(b));
            max_byte = max_byte.max(d);
            mse += f64::from(d).powi(2);
        }
        let max_coverage = floats(&cov)
            .into_iter()
            .zip(floats(&native_cov))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let psnr = if mse == 0.0 {
            999.0
        } else {
            10.0 * (255.0f64.powi(2) / (mse / f64::from(w * h * 3))).log10()
        };
        assert!(max_linear<=0.000002 && max_coverage<=0.000001 && max_byte<=1 && psnr>=if index<=1 {65.0}else{54.0},"composition {index} linear={max_linear} coverage={max_coverage} byte={max_byte} psnr={psnr}");
        eprintln!("composition-{index}: linear={max_linear:.9} coverage={max_coverage:.9} maxLSB={max_byte} psnr={psnr}");
        reports.push(format!("{{\"name\":\"composition-{index}\",\"max_linear\":{max_linear},\"max_coverage\":{max_coverage},\"max_lsb\":{max_byte},\"psnr_db\":{psnr},\"width\":{w},\"height\":{h},\"tracked_bytes\":{}}}",pool.allocated_bytes()));
    }
    fs::write(qa.join("composition-report.json"),format!("{{\"component_only\":true,\"reference\":\"CPU JIT production composition.h\",\"cases\":[{}]}}\n",reports.join(","))).unwrap();
}
