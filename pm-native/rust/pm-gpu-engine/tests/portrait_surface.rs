#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
pub use pm_gpu_engine::{graph, texture_pool, uniforms::beauty};
use pm_gpu_engine::passes::{portrait_beauty, precision};
#[path = "portrait/support.rs"]
mod support;
use beauty::surface::SurfaceParams;
use pm_gpu_engine::{graph::node::RenderPassNode, texture_pool::TexturePool, GpuContext};
use portrait_beauty::{
    resource_plan::MaskCoverage,
    surface_plan::{SurfacePlan, SurfaceResources},
    BeautyDispatch, BeautyInputs, SurfacePass,
};
use std::{fs, path::Path};
use support::*;
use wgpu::util::DeviceExt;
#[test]
fn surface_shader_and_resource_reuse_are_valid() {
    let source =
        precision::nearest_even_fp16(include_str!("../src/shaders/s3_surface.wgsl"), "linear_out");
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 6);
    let mut p = SurfaceParams::default();
    assert!(SurfacePlan::new(127, 67, &p, MaskCoverage::Present)
        .unwrap()
        .is_identity());
    p.effects[0] = 81.;
    for (w, h, count) in [(127, 67, 8), (4096, 4096, 12)] {
        let plan = SurfacePlan::new(w, h, &p, MaskCoverage::Present).unwrap();
        assert_eq!(plan.stages.len(), count);
        assert_eq!(plan.allocation_keys().len(), 6);
        assert_eq!(plan.temporary_bytes(), u64::from(w) * u64::from(h) * 24);
        for (i, a) in plan.images.iter().enumerate() {
            for b in &plan.images[i + 1..] {
                if plan.allocation_slot(a.id) == plan.allocation_slot(b.id) {
                    assert!(
                        a.last_dispatch < b.first_dispatch || b.last_dispatch < a.first_dispatch
                    );
                }
            }
        }
    }
    let mut full = beauty::BeautyParams::default();
    full.smooth[0] = 37.;
    assert!(SurfaceParams::try_from(&full).is_ok());
    full.repair[1] = 10.;
    assert!(SurfaceParams::try_from(&full).is_err());
}
#[test]
#[ignore = "requires explicitly selected GPU and python ml/tools/prepare_portrait_surface_parity.py"]
fn gpu_surface_matches_production_portrait_helper() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase2/portrait/surface");
    let report = dir.join("report.json");
    if report.exists() {
        fs::remove_file(&report).unwrap();
    }
    let reference = fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();
    let cases = fs::read_to_string(dir.join("cases.tsv")).unwrap();
    for name in ["source.f16", "mask.rgba8", "face_mask.rgba8", "cases.tsv"] {
        assert!(
            reference.contains(&sha(&dir.join(name))),
            "stale surface fixture {name}"
        );
    }
    let (w, h) = (127, 67);
    let source = fs::read(dir.join("source.f16")).unwrap();
    let mask_bytes = fs::read(dir.join("face_mask.rgba8")).unwrap();
    let ctx = GpuContext::new().unwrap();
    let pass = SurfacePass::new(&ctx.device).unwrap();
    let input = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    let output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
    let mask = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Unorm);
    let fields = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
    let uv: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            [
                ((i % w) as f32 + 0.5) / w as f32,
                ((i / w) as f32 + 0.5) / h as f32,
                0.,
                0.,
            ]
        })
        .collect();
    upload(&ctx, &input, &source, 8);
    upload(&ctx, &mask, &mask_bytes, 4);
    upload(&ctx, &fields, bytemuck::cast_slice(&uv), 16);
    let mut pool = TexturePool::new(u64::from(w) * u64::from(h) * 24 + 65536);
    pool.reserve_assets(65536).unwrap();
    let high_lut = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S3 exact high-frequency LUT"),
            contents: portrait_beauty::surface_lut::high_frequency_codes(),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let inputs = BeautyInputs {
        face_mask: Some(&mask),
        source_fields: Some(&fields),
        coverage: MaskCoverage::Present,
        mask_revision: 1,
        geometry_revision: 0,
        canvas: [w, h],
        tile_origin: [0, 0],
    };
    let mut reports = Vec::new();
    let mut failed = Vec::new();
    for row in cases.lines() {
        let values: Vec<_> = row.split_whitespace().collect();
        let name = values[0];
        let v: Vec<f32> = values[1..].iter().map(|v| v.parse().unwrap()).collect();
        let p = SurfaceParams {
            effects: [v[0], v[1], v[2], v[3]],
        };
        let plan = SurfacePlan::new(w, h, &p, inputs.coverage).unwrap();
        let images: Vec<_> = plan
            .allocation_keys()
            .iter()
            .map(|key| pool.acquire(&ctx.device, *key).unwrap())
            .collect();
        let resources = if images.is_empty() {
            None
        } else {
            Some(SurfaceResources {
                images: std::array::from_fn(|i| {
                    &images[plan.allocation_slot(plan.images[i].id)].texture
                }),
                high_lut: &high_lut,
                high_lut_revision: 1,
            })
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let node = portrait_beauty::SurfaceNode::new(&pass, p, inputs, resources).unwrap();
        assert_eq!(node.parameters(), bytemuck::bytes_of(&p));
        assert_eq!(node.is_identity(), plan.is_identity());
        node.encode(&ctx.device, &mut encoder, &input, &output)
            .unwrap();
        let dispatch = if node.is_identity() {
            BeautyDispatch::Bypassed
        } else {
            BeautyDispatch::Encoded {
                dispatches: plan.stages.len() as u8,
            }
        };
        let bytes = if dispatch == BeautyDispatch::Bypassed {
            ctx.queue.submit(Some(encoder.finish()));
            source.clone()
        } else {
            read(&ctx, encoder, &output)
        };
        for (a, b) in bytes.chunks_exact(8).zip(source.chunks_exact(8)) {
            assert_eq!(&a[6..8], &b[6..8], "surface alpha");
        }
        if name == "smooth-oil-base" {
            for (i, image) in images.iter().enumerate() {
                let encoder = ctx.device.create_command_encoder(&Default::default());
                fs::write(
                    dir.join(format!("{name}.physical{i}.gpu.rgba8")),
                    read(&ctx, encoder, &image.texture),
                )
                .unwrap();
            }
        }
        let actual = encoded_rgb(&bytes);
        let path = dir.join(reference_fixture::name(&format!("{name}.reference.rgb8")));
        assert!(reference.contains(&sha(&path)));
        let expected = fs::read(path).unwrap();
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
            failed.push(name.to_string());
        }
        eprintln!("production surface {name}: max={max} psnr={psnr:.3} {dispatch:?}");
        fs::write(dir.join(format!("{name}.gpu.f16")), bytes).unwrap();
        ppm(&dir.join(format!("{name}-gpu.ppm")), &actual, w, h);
        ppm(&dir.join(reference_fixture::name(&format!("{name}-reference.ppm"))), &expected, w, h);
        ppm(&dir.join(format!("{name}-diff-x16.ppm")), &diff, w, h);
        reports.push(format!("{{\"case\":\"{name}\",\"max_delta\":{max},\"psnr_db\":{},\"temporary_bytes\":{},\"dispatches\":{},\"passed\":{ok}}}",if psnr.is_finite() {psnr.to_string()} else {"null".into()},plan.temporary_bytes(),plan.stages.len()));
        drop(node);
        for image in images {
            pool.recycle(image);
        }
    }
    assert_eq!(pool.allocation_count(), 6);
    assert_eq!(
        pool.allocated_bytes(),
        u64::from(w) * u64::from(h) * 24 + 65536
    );
    let shader_sha =
        sha(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders/s3_surface.wgsl"));
    fs::write(report,format!("{{\"scope\":\"production portrait.h skin_smooth/neutralgray/deoil JIT versus S3 surface GPU plugin, not full S3\",\"gpu\":\"{}\",\"shader_sha256\":\"{shader_sha}\",\"max_delta_lsb\":1,\"minimum_psnr_db\":52,\"reference\":{reference},\"cases\":[{}]}}",ctx.identity.name,reports.join(","))).unwrap();
    ctx.check().unwrap();
    assert!(failed.is_empty(), "surface native mismatches: {failed:?}");
}
