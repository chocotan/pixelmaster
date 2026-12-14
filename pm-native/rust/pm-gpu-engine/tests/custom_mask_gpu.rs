pub use pm_gpu_engine::aux;
use pm_gpu_engine::aux::custom_mask;
mod custom_mask_cases;
use aux::local_controls::{upload_mask, PackedMask};
use custom_mask::*;
use pm_gpu_engine::{
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use pm_render_contract::SourceEncoding;
use std::{fs, path::Path, process::Command};

fn texture(ctx: &GpuContext, w: u32, h: u32, source: bool) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("custom mask caller-owned fixture"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if source {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        usage: if source {
            wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING
        } else {
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
        },
        view_formats: &[],
    })
}
fn read_buffer(ctx: &GpuContext, buffer: &wgpu::Buffer) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let data = buffer.slice(..).get_mapped_range().to_vec();
    buffer.unmap();
    data
}
fn bank_read(ctx: &GpuContext, pool: &mut TexturePool, bank: &wgpu::Buffer) -> Vec<u8> {
    pool.reserve_staging(bank.size()).unwrap();
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bank readback"),
        size: bank.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = ctx.device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(bank, 0, &b, 0, bank.size());
    ctx.queue.submit([e.finish()]);
    let data = read_buffer(ctx, &b);
    pool.reserve_staging(0).unwrap();
    data
}
fn overlay_read(ctx: &GpuContext, pool: &mut TexturePool, texture: &wgpu::Texture) -> Vec<u8> {
    let stride = (texture.width() * 4).div_ceil(256) * 256;
    pool.reserve_staging(u64::from(stride) * u64::from(texture.height()))
        .unwrap();
    let b = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("overlay readback"),
        size: u64::from(stride) * u64::from(texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = ctx.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &b,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(texture.height()),
            },
        },
        texture.size(),
    );
    ctx.queue.submit([e.finish()]);
    let data = read_buffer(ctx, &b)
        .chunks_exact(stride as usize)
        .flat_map(|r| r[..texture.width() as usize * 4].iter().copied())
        .collect();
    pool.reserve_staging(0).unwrap();
    data
}
fn delta(a: &[u8], b: &[u8]) -> (u8, usize) {
    assert_eq!(a.len(), b.len());
    (
        a.iter()
            .zip(b)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0),
        a.iter().zip(b).filter(|(a, b)| a != b).count(),
    )
}
fn fixture(prefix: &Path, c: &custom_mask_cases::Case) {
    let r = &c.request;
    let e = r.proxy_extent();
    let controls = r.document.pack_controls().unwrap();
    let overlay = r.overlay_descriptor().unwrap();
    let (ow, oh) = overlay.map_or((0, 0), |d| (d.width, d.height));
    let (aw, ah, semantics) = c.semantics.clone().unwrap_or((1, 1, vec![0; 68]));
    fs::write(
        prefix.with_extension("meta"),
        format!(
            "{} {} {} {} {} {} {} {} {} {} {}",
            r.source_width,
            r.source_height,
            e.width,
            e.height,
            aw,
            ah,
            controls.records.len(),
            ow,
            oh,
            r.diagnostic_slot.map_or(-1, i32::from),
            i32::from(c.encoding == SourceEncoding::GammaSrgb)
        ),
    )
    .unwrap();
    fs::write(prefix.with_extension("source"), &c.source).unwrap();
    fs::write(prefix.with_extension("semantics"), semantics).unwrap();
    fs::write(
        prefix.with_extension("records"),
        bytemuck::cast_slice(&controls.records),
    )
    .unwrap();
    fs::write(
        prefix.with_extension("slots"),
        bytemuck::cast_slice(&controls.slots),
    )
    .unwrap();
    let affine = r.diagnostic_transform.as_ref().map_or(
        [
            r.source_width as f32 / e.width as f32,
            0.0,
            0.0,
            0.0,
            r.source_height as f32 / e.height as f32,
            0.0,
        ],
        |t| t.source_from_output,
    );
    fs::write(
        prefix.with_extension("affine"),
        bytemuck::cast_slice(&affine),
    )
    .unwrap();
}
#[test]
#[ignore = "requires GPU/native AOT reference; PM_GPU_INDEX=0 --ignored --test-threads=1"]
fn gpu_bank_and_overlay_match_native_aot_for_ordered_components_and_original_source() {
    let reference = std::env::var_os("PM_CUSTOM_MASK_REFERENCE")
        .expect("run ml/tools/verify_wgpu_custom_mask.sh");
    let dir = std::env::var_os("PM_CUSTOM_MASK_QA")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase3/custom-mask")
        });
    fs::create_dir_all(&dir).unwrap();
    let _ = fs::remove_file(dir.join("report.json"));
    let ctx = GpuContext::new().unwrap();
    eprintln!("Custom mask adapter: {:?}", ctx.identity);
    let pass = CustomMaskPass::new(&ctx.device);
    ctx.check().unwrap();
    let mut reports = vec![];
    for c in custom_mask_cases::cases() {
        let prefix = dir.join(&c.name);
        fixture(&prefix, &c);
        assert!(Command::new(&reference)
            .arg(&prefix)
            .status()
            .unwrap()
            .success());
        let p = PreparedMask::new(&c.request, u64::from(c.semantics.is_some())).unwrap();
        let plan = p
            .resource_plan(c.semantics.as_ref().map(|(w, h, _)| {
                aux::local_controls::MaskMetadata {
                    width: *w,
                    height: *h,
                    channels: 68,
                }
            }))
            .unwrap();
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        pool.reserve_sidecars(plan.total_bytes).unwrap();
        assert_eq!(pool.allocated_bytes(), plan.total_bytes);
        let ai = c.semantics.as_ref().map(|(w, h, data)| {
            upload_mask(
                &ctx.device,
                aux::local_controls::MaskMetadata {
                    width: *w,
                    height: *h,
                    channels: 68,
                },
                data,
                data.len() as u64,
            )
            .unwrap()
        });
        let m = p.metadata();
        let source_texture = texture(&ctx, p.source_extent().0, p.source_extent().1, true);
        let source = upload_source(
            &ctx.queue,
            &p,
            &source_texture,
            &c.source,
            c.encoding,
            plan.source_bytes,
        )
        .unwrap();
        assert_eq!(source.original_encoding, c.encoding);
        let bank = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("budgeted packed eight-slot mask bank"),
            size: plan.bank_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output = PackedMask {
            buffer: &bank,
            metadata: m,
            byte_len: plan.bank_bytes,
        };
        let overlay = c
            .request
            .overlay_descriptor()
            .unwrap()
            .map(|d| texture(&ctx, d.width, d.height, false));
        // Failed candidates record no dispatch and leave the previously published bytes intact.
        ctx.queue
            .write_buffer(&bank, 0, &vec![0x59; plan.bank_bytes as usize]);
        let mut e = ctx.device.create_command_encoder(&Default::default());
        assert!(pass
            .encode(
                &ctx.device,
                &mut e,
                &p,
                &source,
                ai.as_ref().map(|m| m.as_mask()),
                output,
                overlay.as_ref(),
                plan.total_bytes - 1
            )
            .is_err());
        if c.name == "linear" {
            let bad_output = PackedMask {
                byte_len: output.byte_len - 1,
                ..output
            };
            assert!(pass
                .encode(
                    &ctx.device,
                    &mut e,
                    &p,
                    &source,
                    None,
                    bad_output,
                    overlay.as_ref(),
                    plan.total_bytes
                )
                .is_err());
            let bad_capacity = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("invalid short bank"),
                size: 8,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            assert!(pass
                .encode(
                    &ctx.device,
                    &mut e,
                    &p,
                    &source,
                    None,
                    PackedMask {
                        buffer: &bad_capacity,
                        ..output
                    },
                    overlay.as_ref(),
                    plan.total_bytes
                )
                .is_err());
            assert!(pass
                .encode(
                    &ctx.device,
                    &mut e,
                    &p,
                    &source,
                    None,
                    output,
                    None,
                    plan.total_bytes
                )
                .is_err());
            let mut stale = c.request.clone();
            stale.source_revision += 1;
            assert!(pass
                .encode(
                    &ctx.device,
                    &mut e,
                    &PreparedMask::new(&stale, 0).unwrap(),
                    &source,
                    None,
                    output,
                    overlay.as_ref(),
                    plan.total_bytes
                )
                .is_err());
            assert!(upload_source(
                &ctx.queue,
                &p,
                &source_texture,
                &c.source,
                c.encoding,
                plan.source_bytes - 1
            )
            .is_err());
            let mut overflow = c.request.clone();
            overflow.diagnostic_transform = Some(pm_render_contract::AiTransform {
                identity: 1,
                output_width: 67,
                output_height: 39,
                source_from_output: [f32::MAX, 0.0, 0.0, 0.0, 1.0, 0.0],
            });
            assert!(pass
                .encode(
                    &ctx.device,
                    &mut e,
                    &PreparedMask::new(&overflow, 0).unwrap(),
                    &source,
                    None,
                    output,
                    overlay.as_ref(),
                    plan.total_bytes
                )
                .is_err());
        }
        if c.request.document.requires_semantics() {
            assert!(pass
                .encode(
                    &ctx.device,
                    &mut e,
                    &p,
                    &source,
                    None,
                    output,
                    overlay.as_ref(),
                    plan.total_bytes
                )
                .is_err());
        }
        ctx.queue.submit([e.finish()]);
        assert!(bank_read(&ctx, &mut pool, &bank).iter().all(|b| *b == 0x59));
        let mut e = ctx.device.create_command_encoder(&Default::default());
        pass.encode(
            &ctx.device,
            &mut e,
            &p,
            &source,
            ai.as_ref().map(|m| m.as_mask()),
            output,
            overlay.as_ref(),
            plan.total_bytes,
        )
        .unwrap();
        ctx.queue.submit([e.finish()]);
        let actual = bank_read(&ctx, &mut pool, &bank);
        fs::write(prefix.with_extension("wgpu-bank"), &actual).unwrap();
        let native = fs::read(prefix.with_extension("native-bank")).unwrap();
        let (max_bank, changed) = delta(&actual, &native);
        let mut max_overlay = 0;
        let mut overlay_changed = 0;
        if let Some(t) = &overlay {
            let actual = overlay_read(&ctx, &mut pool, t);
            fs::write(prefix.with_extension("wgpu-overlay"), &actual).unwrap();
            let native = fs::read(prefix.with_extension("native-overlay")).unwrap();
            (max_overlay, overlay_changed) = delta(&actual, &native);
        }
        let mut gather_error = 0.0f32;
        if p.source_extent() != (1, 1) {
            let native = fs::read(prefix.with_extension("native-gather")).unwrap();
            let gathered = gather_source(&p, &c.source, c.encoding).unwrap();
            for (a, b) in bytemuck::cast_slice::<_, f32>(&gathered)
                .iter()
                .zip(native.chunks_exact(4))
            {
                let b = f32::from_le_bytes(b.try_into().unwrap());
                gather_error = gather_error.max((a - b).abs());
            }
            assert!(gather_error <= 0.0001, "{} gather {gather_error}", c.name);
        }
        eprintln!("{}: bank max={max_bank}, changed={changed}; overlay max={max_overlay}, changed={overlay_changed}; gather={gather_error}",c.name);
        ctx.check().unwrap();
        assert!(max_bank <= 1, "{} bank exceeds 1 U8 LSB", c.name);
        assert!(max_overlay <= 1, "{} overlay exceeds 1 U8 LSB", c.name);
        let key = p.key();
        reports.push(format!("{{\"case\":\"{}\",\"bank_max\":{max_bank},\"bank_changed\":{changed},\"overlay_max\":{max_overlay},\"overlay_changed\":{overlay_changed},\"gather_max_abs\":{gather_error},\"live_bytes\":{},\"source_id\":{},\"source_revision\":{},\"mask_revision\":{},\"semantic_revision\":{},\"controls_hash\":\"{:016x}\"}}",c.name,plan.total_bytes,key.source_id,key.source_revision,key.mask_revision,key.semantic_revision,key.controls_hash));
    }
    fs::write(dir.join("report.json"),format!("{{\"reference\":\"existing CPU AOT source/raster/overlay\",\"adapter\":\"{}\",\"max_u8_gate\":1,\"passed\":{},\"cases\":[{}]}}",ctx.identity.name,reports.len(),reports.join(",\n"))).unwrap();
}
