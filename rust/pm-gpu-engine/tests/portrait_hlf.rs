#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
pub use pm_gpu_engine::{graph, texture_pool, uniforms::beauty};
use pm_gpu_engine::passes::{portrait_beauty, precision};
use beauty::BeautyParams;
use pm_gpu_engine::{graph::node::RenderPassNode, texture_pool::TexturePool, GpuContext};
use portrait_beauty::{
    resource_plan::{BeautyResourcePlan, BeautyResources, MaskCoverage},
    BeautyDispatch, BeautyInputs, FrequencyPass,
};
use std::{fs, path::Path};
#[test]
fn production_hlfreq_shader_validates() {
    let source =
        precision::nearest_even_fp16(include_str!("../src/shaders/s3_hlfreq.wgsl"), "linear_out");
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 7);
}
#[test]
fn resource_plan_identity_validation_hash_and_lifetimes() {
    let mut p = BeautyParams::default();
    assert!(
        BeautyResourcePlan::new(1024, 683, &p, MaskCoverage::Present)
            .unwrap()
            .is_identity()
    );
    p.face_hl[0] = 81.;
    let plan = BeautyResourcePlan::new(1024, 683, &p, MaskCoverage::Present).unwrap();
    assert_eq!(plan.dispatches, 7);
    assert_eq!(plan.images.len(), 7);
    assert_eq!(plan.temporary_bytes(), 1024 * 683 * 20);
    assert!(plan
        .images
        .iter()
        .all(|image| image.first_dispatch <= image.last_dispatch
            && image.last_dispatch < 7
            && image.halo <= 111));
    let original = graph::node::fingerprint(&bytemuck::bytes_of(&p));
    for i in 0..std::mem::size_of::<BeautyParams>() / 4 {
        let mut edited = p;
        let words: &mut [f32] = bytemuck::cast_slice_mut(std::slice::from_mut(&mut edited));
        words[i] += 1.;
        assert_ne!(
            graph::node::fingerprint(&bytemuck::bytes_of(&edited)),
            original,
            "unhashed S3 control {i}"
        );
    }
    p.smooth[0] = 20.;
    assert!(BeautyResourcePlan::new(1024, 683, &p, MaskCoverage::Present).is_err());
    assert!(BeautyResourcePlan::new(1024, 683, &p, MaskCoverage::Empty)
        .unwrap()
        .is_identity());
    p.face_hl[0] = f32::NAN;
    assert!(p.validate().is_err());
}
fn texture(device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("portrait S3 parity"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}
fn upload(ctx: &GpuContext, t: &wgpu::Texture, bytes: &[u8], bpp: u32) {
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width() * bpp),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
fn read(ctx: &GpuContext, mut encoder: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<u8> {
    let bpp = if t.format() == wgpu::TextureFormat::Rgba16Float {
        8
    } else {
        4
    };
    let stride = (t.width() * bpp).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("portrait readback"),
        size: u64::from(stride) * u64::from(t.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(t.height()),
            },
        },
        t.size(),
    );
    ctx.queue.submit(Some(encoder.finish()));
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let out = mapped
        .chunks_exact(stride as usize)
        .flat_map(|row| row[..t.width() as usize * bpp as usize].iter().copied())
        .collect();
    drop(mapped);
    buffer.unmap();
    out
}
fn encoded_rgb(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(8)
        .flat_map(|pixel| {
            (0..3).map(move |c| {
                let x = half::f16::from_bits(u16::from_le_bytes(
                    pixel[c * 2..c * 2 + 2].try_into().unwrap(),
                ))
                .to_f32()
                .max(0.);
                let encoded = if x <= 0.0031308 {
                    x * 12.92
                } else {
                    1.055 * x.powf(1. / 2.4) - 0.055
                };
                (encoded.clamp(0., 1.) * 255. + 0.5).floor() as u8
            })
        })
        .collect()
}
fn sha(path: &Path) -> String {
    let out = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .into()
}
fn ppm(path: &Path, rgb: &[u8], w: u32, h: u32) {
    let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
    bytes.extend_from_slice(rgb);
    fs::write(path, bytes).unwrap();
}
#[test]
#[ignore = "requires explicitly selected GPU and production JIT fixtures: python ml/tools/prepare_portrait_hlf_parity.py"]
fn gpu_portrait_hlfreq_matches_actual_halide_helper() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase2/portrait");
    let report = dir.join("report.json");
    if report.exists() {
        fs::remove_file(&report).unwrap();
    }
    let provenance = fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();
    let index = fs::read_to_string(dir.join("cases.tsv")).unwrap();
    for file in ["cases.tsv", "source.f16", "mask.rgba8", "face_mask.rgba8"] {
        assert!(
            provenance.contains(&sha(&dir.join(file))),
            "stale production fixture {file}"
        );
    }
    let (w, h) = (127, 67);
    let source = fs::read(dir.join("source.f16")).unwrap();
    let masks = fs::read(dir.join("face_mask.rgba8")).unwrap();
    let ctx = GpuContext::new().unwrap();
    let pass = FrequencyPass::new(&ctx.device).unwrap();
    let input = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    let output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    let mask = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Unorm);
    let fields = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let uv: Vec<[f32; 4]> = (0..w * h)
        .map(|i| [(i % w) as f32 + 0.5, (i / w) as f32 + 0.5, 0., 0.])
        .map(|v| [v[0] / w as f32, v[1] / h as f32, 0., 0.])
        .collect();
    upload(&ctx, &input, &source, 8);
    upload(&ctx, &mask, &masks, 4);
    upload(&ctx, &fields, bytemuck::cast_slice(&uv), 16);
    let inputs = BeautyInputs {
        face_mask: Some(&mask),
        source_fields: Some(&fields),
        coverage: MaskCoverage::Present,
        mask_revision: 1,
        geometry_revision: 1,
        canvas: [w, h],
        tile_origin: [0, 0],
    };
    let mut pool = TexturePool::new(u64::from(w) * u64::from(h) * 20);
    let mut reports = Vec::new();
    let mut failures = Vec::new();
    for row in index.lines() {
        let values: Vec<_> = row.split_whitespace().collect();
        assert_eq!(values.len(), 7);
        let name = values[0];
        let v: Vec<f32> = values[1..].iter().map(|x| x.parse().unwrap()).collect();
        let p = BeautyParams {
            face_hl: [v[0], v[1], v[2], 0.],
            body_hl: [v[3], v[4], v[5], 0.],
            ..Default::default()
        };
        let plan = BeautyResourcePlan::new(w, h, &p, inputs.coverage).unwrap();
        let temporary: Vec<_> = plan
            .allocation_keys()
            .iter()
            .map(|key| pool.acquire(&ctx.device, *key).unwrap())
            .collect();
        let resources = if temporary.is_empty() {
            None
        } else {
            Some(BeautyResources {
                images: std::array::from_fn(|i| {
                    &temporary[plan.allocation_slot(plan.images[i].id)].texture
                }),
            })
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let node = portrait_beauty::BeautyNode::new(&pass, p, inputs, resources).unwrap();
        assert_eq!(node.id(), graph::node::NodeId::PortraitBeauty);
        assert_eq!(node.parameters(), bytemuck::bytes_of(&p));
        assert_eq!(node.is_identity(), plan.is_identity());
        node.encode(&ctx.device, &mut encoder, &input, &output)
            .unwrap();
        let dispatch = if node.is_identity() {
            BeautyDispatch::Bypassed
        } else {
            BeautyDispatch::Encoded {
                dispatches: plan.dispatches,
            }
        };
        let bytes = if dispatch == BeautyDispatch::Bypassed {
            ctx.queue.submit(Some(encoder.finish()));
            source.clone()
        } else {
            read(&ctx, encoder, &output)
        };
        for (a, b) in bytes.chunks_exact(8).zip(source.chunks_exact(8)) {
            assert_eq!(&a[6..8], &b[6..8], "S3 alpha must preserve source bits");
        }
        let actual = encoded_rgb(&bytes);
        let native_path = dir.join(reference_fixture::name(&format!("{name}.reference.rgb8")));
        assert!(provenance.contains(&sha(&native_path)));
        let expected = fs::read(native_path).unwrap();
        assert_eq!(actual.len(), expected.len());
        let mut max = 0u8;
        let mut squared = 0u64;
        let mut diff = Vec::new();
        for (a, b) in actual.iter().zip(&expected) {
            let d = a.abs_diff(*b);
            max = max.max(d);
            squared += u64::from(d) * u64::from(d);
            diff.push(d.saturating_mul(16));
        }
        let psnr = if squared == 0 {
            f64::INFINITY
        } else {
            10. * (255f64.powi(2) / (squared as f64 / actual.len() as f64)).log10()
        };
        let ok = max <= 1 && psnr >= 52.;
        if !ok {
            failures.push(name.to_owned());
        }
        eprintln!("S3 production HLFreq {name}: max={max} psnr={psnr:.3} {dispatch:?}");
        ppm(&dir.join(format!("{name}-gpu.ppm")), &actual, w, h);
        ppm(&dir.join(reference_fixture::name(&format!("{name}-reference.ppm"))), &expected, w, h);
        ppm(&dir.join(format!("{name}-diff-x16.ppm")), &diff, w, h);
        fs::write(dir.join(format!("{name}.gpu.f16")), bytes).unwrap();
        reports.push(format!("{{\"case\":\"{name}\",\"max_delta\":{max},\"psnr_db\":{},\"temporary_bytes\":{},\"dispatches\":{},\"passed\":{ok}}}",if psnr.is_finite() {psnr.to_string()} else {"null".into()},plan.temporary_bytes(),plan.dispatches));
        drop(node);
        for image in temporary {
            pool.recycle(image);
        }
    }
    assert_eq!(pool.allocation_count(), 5);
    assert_eq!(pool.allocated_bytes(), u64::from(w) * u64::from(h) * 20);
    let shader_sha = sha(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders/s3_hlfreq.wgsl"));
    fs::write(report,format!("{{\"scope\":\"S3 face/body HLFreq against actual production Halide helper JIT, other beauty controls zero; not full S3 completion\",\"adapter\":\"{}\",\"shader_sha256\":\"{shader_sha}\",\"max_delta_lsb\":1,\"minimum_psnr_db\":52,\"reference\":{provenance},\"cases\":[{}]}}",ctx.identity.name,reports.join(","))).unwrap();
    ctx.check().unwrap();
    assert!(
        failures.is_empty(),
        "S3 native HLFreq mismatches: {failures:?}"
    );
}
