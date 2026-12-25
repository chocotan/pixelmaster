#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
pub use pm_gpu_engine::{graph, texture_pool, uniforms::beauty};
use pm_gpu_engine::passes::{portrait_beauty, precision};
#[path = "portrait/support.rs"]
mod support;
use pm_gpu_engine::{graph::node::RenderPassNode, texture_pool::TexturePool, GpuContext};
use portrait_beauty::{
    clarity::{ClarityParams, ClarityPass, ClarityPlan, ClarityResources},
    resource_plan::MaskCoverage,
    BeautyInputs,
};
use std::{fs, path::Path};
use support::*;
#[test]
fn clarity_layout_naga_halo_and_identity_are_valid() {
    let source =
        precision::nearest_even_fp16(include_str!("../src/shaders/s3_clarity.wgsl"), "linear_out");
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap();
    let mut p = ClarityParams::default();
    assert!(ClarityPlan::new(127, 67, &p, MaskCoverage::Present)
        .unwrap()
        .keys
        .is_empty());
    p.amount = 73.;
    let plan = ClarityPlan::new(127, 67, &p, MaskCoverage::Present).unwrap();
    assert_eq!(plan.keys.len(), 2);
    assert_eq!(plan.temporary_bytes(), 127 * 67 * 8);
    assert_eq!(plan.halo, 2);
    assert!(ClarityPlan::new(127, 67, &p, MaskCoverage::Empty)
        .unwrap()
        .keys
        .is_empty());
    p.amount = f32::NAN;
    assert!(p.validate().is_err());
}
#[test]
#[ignore = "requires explicitly selected GPU and python ml/tools/prepare_portrait_clarity_parity.py"]
fn gpu_clarity_matches_actual_production_helper() {
    let dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase2/portrait/clarity");
    let report = dir.join("report.json");
    if report.exists() {
        fs::remove_file(&report).unwrap();
    }
    let provenance = fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();
    let index = fs::read_to_string(dir.join("cases.tsv")).unwrap();
    for file in ["source.f16", "face_mask.rgba8", "cases.tsv"] {
        assert!(provenance.contains(&sha(&dir.join(file))));
    }
    let (w, h) = (127, 67);
    let source = fs::read(dir.join("source.f16")).unwrap();
    let mask_bytes = fs::read(dir.join("face_mask.rgba8")).unwrap();
    let ctx = GpuContext::new().unwrap();
    let pass = ClarityPass::new(&ctx.device).unwrap();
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
    let inputs = BeautyInputs {
        face_mask: Some(&mask),
        source_fields: Some(&fields),
        coverage: MaskCoverage::Present,
        mask_revision: 1,
        geometry_revision: 0,
        canvas: [w, h],
        tile_origin: [0, 0],
    };
    let mut pool = TexturePool::new(1024 * 1024);
    let mut rows = Vec::new();
    let mut failures = Vec::new();
    for row in index.lines() {
        let fields: Vec<_> = row.split_whitespace().collect();
        let name = fields[0];
        let p = ClarityParams {
            amount: fields[1].parse().unwrap(),
            ..Default::default()
        };
        let plan = ClarityPlan::new(w, h, &p, inputs.coverage).unwrap();
        let images: Vec<_> = plan
            .keys
            .iter()
            .map(|key| pool.acquire(&ctx.device, *key).unwrap())
            .collect();
        let resources = if images.is_empty() {
            None
        } else {
            Some(ClarityResources {
                source: &images[0].texture,
                masks: &images[1].texture,
            })
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let node = portrait_beauty::ClarityNode::new(&pass, p, inputs, resources).unwrap();
        assert_eq!(node.parameters(), bytemuck::bytes_of(&p));
        assert_eq!(node.is_identity(), plan.keys.is_empty());
        node.encode(&ctx.device, &mut encoder, &input, &output)
            .unwrap();
        let bytes = if plan.keys.is_empty() {
            ctx.queue.submit(Some(encoder.finish()));
            source.clone()
        } else {
            read(&ctx, encoder, &output)
        };
        for (a, b) in bytes.chunks_exact(8).zip(source.chunks_exact(8)) {
            assert_eq!(&a[6..8], &b[6..8]);
        }
        let actual = encoded_rgb(&bytes);
        let reference_file = dir.join(reference_fixture::name(&format!("{name}.reference.rgb8")));
        assert!(provenance.contains(&sha(&reference_file)));
        let expected = fs::read(reference_file).unwrap();
        let mut max = 0u8;
        let mut square = 0u64;
        let mut diff = Vec::new();
        for (a, b) in actual.iter().zip(&expected) {
            let d = a.abs_diff(*b);
            max = max.max(d);
            square += u64::from(d) * u64::from(d);
            diff.push(d.saturating_mul(16));
        }
        let psnr = if square == 0 {
            f64::INFINITY
        } else {
            10. * (255f64.powi(2) / (square as f64 / actual.len() as f64)).log10()
        };
        let ok = max <= 1 && psnr >= 52.;
        if !ok {
            failures.push(name.to_owned());
        }
        ppm(&dir.join(format!("{name}-gpu.ppm")), &actual, w, h);
        ppm(&dir.join(reference_fixture::name(&format!("{name}-reference.ppm"))), &expected, w, h);
        ppm(&dir.join(format!("{name}-diff-x16.ppm")), &diff, w, h);
        fs::write(dir.join(format!("{name}.gpu.f16")), bytes).unwrap();
        eprintln!("production clarity {name}: max={max} psnr={psnr:.3}");
        rows.push(format!("{{\"case\":\"{name}\",\"max_delta\":{max},\"psnr_db\":{},\"temporary_bytes\":{},\"passed\":{ok}}}",if psnr.is_finite() {psnr.to_string()} else {"null".into()},plan.temporary_bytes()));
        for image in images {
            pool.recycle(image);
        }
    }
    assert_eq!(pool.allocation_count(), 2);
    assert!(pool.reuse_count() >= 2);
    let p = ClarityParams {
        amount: 73.,
        ..Default::default()
    };
    let plan = ClarityPlan::new(w, h, &p, MaskCoverage::Present).unwrap();
    let one = plan.temporary_bytes() / 2;
    let mut small = TexturePool::new(one);
    let first = small.acquire(&ctx.device, plan.keys[0]).unwrap();
    assert!(small.acquire(&ctx.device, plan.keys[1]).is_err());
    assert_eq!(small.allocated_bytes(), one);
    small.discard(first);
    assert_eq!(small.allocated_bytes(), 0);
    let a = pool.acquire(&ctx.device, plan.keys[0]).unwrap();
    let b = pool.acquire(&ctx.device, plan.keys[1]).unwrap();
    let valid = ClarityResources {
        source: &a.texture,
        masks: &b.texture,
    };
    let before = read(
        &ctx,
        ctx.device.create_command_encoder(&Default::default()),
        &output,
    );
    for bad in [
        BeautyInputs {
            face_mask: None,
            ..inputs
        },
        BeautyInputs {
            canvas: [w + 1, h],
            ..inputs
        },
        BeautyInputs {
            tile_origin: [1, 0],
            ..inputs
        },
    ] {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        assert!(pass
            .encode(
                &ctx.device,
                &mut encoder,
                &input,
                &output,
                &p,
                &bad,
                Some(&valid)
            )
            .is_err());
    }
    let alias = ClarityResources {
        source: &a.texture,
        masks: &a.texture,
    };
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    assert!(pass
        .encode(
            &ctx.device,
            &mut encoder,
            &input,
            &output,
            &p,
            &inputs,
            Some(&alias)
        )
        .is_err());
    let after = read(
        &ctx,
        ctx.device.create_command_encoder(&Default::default()),
        &output,
    );
    assert_eq!(
        before, after,
        "failed clarity request changed the last good image"
    );
    pool.recycle(a);
    pool.recycle(b);
    let empty = BeautyInputs {
        face_mask: None,
        source_fields: None,
        coverage: MaskCoverage::Empty,
        ..inputs
    };
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pass.encode(&ctx.device, &mut encoder, &input, &output, &p, &empty, None)
        .unwrap();
    ctx.queue.submit(Some(encoder.finish()));
    let shader_sha =
        sha(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders/s3_clarity.wgsl"));
    fs::write(report,format!("{{\"scope\":\"late S3 skin clarity versus actual production portrait.h JIT, other beauty controls zero\",\"gpu\":\"{}\",\"shader_sha256\":\"{shader_sha}\",\"max_delta_lsb\":1,\"minimum_psnr_db\":52,\"reference\":{provenance},\"cases\":[{}]}}",ctx.identity.name,rows.join(","))).unwrap();
    ctx.check().unwrap();
    assert!(
        failures.is_empty(),
        "clarity native mismatches: {failures:?}"
    );
}
