#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::{
    graph::node::RenderPassNode,
    passes::{
        portrait_beauty::{
            moisture::{
                MoistureInputs, MoistureNode, MoistureParams, MoisturePass, MoisturePlan,
                MoistureResources, SourcePrecision,
            },
            resource_plan::MaskCoverage,
            BeautyInputs,
        },
        precision,
    },
    texture_pool::TexturePool,
    GpuContext,
};
#[path = "portrait/support.rs"]
mod support;
use wgpu::util::DeviceExt;
use std::{fs, path::Path};
use support::*;
#[test]
fn fixed_point_modules_and_live_buffer_plan_validate() {
    for raw in [
        include_str!("../src/shaders/s3_moisture_pyramid.wgsl"),
        include_str!("../src/shaders/s3_moisture_masks.wgsl"),
        include_str!("../src/shaders/s3_moisture_filter.wgsl"),
        include_str!("../src/shaders/s3_moisture_up.wgsl"),
    ] {
        let source = if raw.contains("textureStore(linear_out,") {
            precision::nearest_even_fp16(raw, "linear_out")
        } else {
            raw.to_owned()
        };
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
    let p = MoistureParams {
        face_amount: 73.,
        body_amount: 37.,
        ..Default::default()
    };
    for (w, h, padded) in [
        (127, 67, [128, 128]),
        (37, 19, [64, 64]),
        (2560, 1707, [2560, 1728]),
    ] {
        let plan = MoisturePlan::new(w, h, &p, MaskCoverage::Present).unwrap();
        assert_eq!(plan.padded, padded);
        assert_eq!(plan.local_filter_radius(), 191);
        assert!(plan.requires_full_canvas());
        assert!(matches!(plan.dependency(),pm_gpu_engine::passes::portrait_beauty::moisture::MoistureDependency::FullCanvasOriginalPyramidGuide {local_filter_radius:191,pyramid_phase:64}));
        assert!(plan.dispatches() >= 25);
        assert!(plan.temporary_bytes() < 384 * 1024 * 1024);
        let unshared: u64 = plan.images.iter().map(|image| image.bytes()).sum();
        assert!(plan.temporary_bytes() < unshared);
        for (i, a) in plan.images.iter().enumerate() {
            for b in &plan.images[i + 1..] {
                if a.slot == b.slot {
                    assert!(a.last < b.first || b.last < a.first);
                }
            }
        }
    }
    assert!(MoisturePlan::new(u32::MAX, 1, &p, MaskCoverage::Present).is_err());
    assert!(MoisturePlan::new(0, 67, &p, MaskCoverage::Present).is_err());
    assert!(MoisturePlan::new(16384, 16384, &p, MaskCoverage::Present).is_err());
    assert!(MoisturePlan::new(127, 67, &p, MaskCoverage::Empty)
        .unwrap()
        .is_identity());
    assert!(
        MoisturePlan::new(127, 67, &MoistureParams::default(), MaskCoverage::Present)
            .unwrap()
            .is_identity()
    );
}
#[test]
#[ignore = "requires explicitly selected GPU and externally configured native fixtures"]
fn gpu_fixed_point_moisture_matches_actual_runtime() {
    let ctx = GpuContext::new().unwrap();
    let pass = MoisturePass::new(&ctx.device).unwrap();
    let table_data=pm_gpu_engine::passes::portrait_beauty::moisture::table_bytes();
    let tables=ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {label:Some("S3 explicit immutable moisture tables"),contents:&table_data,usage:wgpu::BufferUsages::STORAGE});
    for directory in ["moisture", "moisture-small", "moisture-hdr"] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml/qa/wgpu-phase2/portrait")
            .join(directory);
        let report = dir.join("report.json");
        if report.exists() {
            fs::remove_file(&report).unwrap();
        }
        let provenance = fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();
        let index = fs::read_to_string(dir.join("cases.tsv")).unwrap();
        let extent = fs::read_to_string(dir.join("extent.tsv")).unwrap();
        let dims: Vec<u32> = extent
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let (w, h) = (dims[0], dims[1]);
        for name in ["source.f16", "face_mask.rgba8", "cases.tsv", "extent.tsv"] {
            assert!(
                provenance.contains(&sha(&dir.join(name))),
                "stale native moisture fixture {name}"
            );
        }
        let source = fs::read(dir.join("source.f16")).unwrap();
        let raw_mask = fs::read(dir.join("face_mask.rgba8")).unwrap();
        let mask = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Unorm);
        upload(&ctx, &mask, &raw_mask, 4);
        let fields = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba16Float);
        let mut results = Vec::new();
        for source_precision in [SourcePrecision::LinearRgba16, SourcePrecision::LinearRgba32] {
            let input = texture(&ctx.device, w, h, source_precision.format());
            if source_precision == SourcePrecision::LinearRgba16 {
                upload(&ctx, &input, &source, 8);
            } else {
                let floats: Vec<f32> = source
                    .chunks_exact(2)
                    .map(|v| {
                        half::f16::from_bits(u16::from_le_bytes(v.try_into().unwrap())).to_f32()
                    })
                    .collect();
                upload(&ctx, &input, bytemuck::cast_slice(&floats), 16);
            }
            let active = MoistureParams {
                face_amount: 73.,
                ..Default::default()
            };
            let allocation = MoisturePlan::new(w, h, &active, MaskCoverage::Present).unwrap();
            let mut pool = TexturePool::new(allocation.temporary_bytes()+528);
            pool.reserve_pipeline_assets(528).unwrap();
            pool.reserve_sidecars(allocation.temporary_bytes()).unwrap();
            let buffers: Vec<_> = allocation
                .slots
                .iter()
                .map(|slot| {
                    ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("S3 caller-budgeted packed moisture image"),
                        size: slot.bytes,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
                .collect();
            for row in index.lines() {
                let values: Vec<_> = row.split_whitespace().collect();
                let name = values[0];
                let p = MoistureParams {
                    face_amount: values[1].parse().unwrap(),
                    body_amount: values[2].parse().unwrap(),
                    ..Default::default()
                };
                let flip = values[3] == "1";
                let uv: Vec<[f32; 4]> = (0..w * h)
                    .map(|i| {
                        let x = ((i % w) as f32 + 0.5) / w as f32;
                        [
                            if flip { 1. - x } else { x },
                            ((i / w) as f32 + 0.5) / h as f32,
                            0.,
                            0.,
                        ]
                    })
                    .collect();
                upload(&ctx, &fields, bytemuck::cast_slice(&uv), 16);
                let inputs = MoistureInputs {
                    beauty: BeautyInputs {
                        face_mask: Some(&mask),
                        source_fields: Some(&fields),
                        coverage: MaskCoverage::Present,
                        mask_revision: 1,
                        geometry_revision: if flip { 2 } else { 0 },
                        canvas: [w, h],
                        tile_origin: [0, 0],
                    },
                    source_precision,
                };
                let plan = MoisturePlan::new(w, h, &p, MaskCoverage::Present).unwrap();
                let resources = if plan.is_identity() {
                    None
                } else {
                    Some(MoistureResources {
                        buffers: buffers.iter().collect(),
                        tables:&tables,table_revision:1,
                    })
                };
                let node = MoistureNode::new(&pass, p, inputs, resources).unwrap();
                assert_eq!(node.parameters(), bytemuck::bytes_of(&p));
                assert_eq!(node.is_identity(), plan.is_identity());
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                node.encode(&ctx.device, &mut encoder, &input, &output)
                    .unwrap();
                let bytes = if node.is_identity() {
                    ctx.queue.submit(Some(encoder.finish()));
                    source.clone()
                } else {
                    read(&ctx, encoder, &output)
                };
                for (a, b) in bytes.chunks_exact(8).zip(source.chunks_exact(8)) {
                    assert_eq!(&a[6..8], &b[6..8], "moisture alpha");
                }
                let actual = encoded_rgb(&bytes);
                let reference = dir.join(reference_fixture::name(&format!("{name}.reference.rgb8")));
                assert!(provenance.contains(&sha(&reference)));
                let mut expected = fs::read(reference).unwrap();
                assert_eq!(
                    actual.len(),
                    expected.len(),
                    "native moisture frame extent mismatch"
                );
                if directory == "moisture-hdr" {
                    for pixel in 0..(w * h) as usize {
                        for channel in 0..3 {
                            let offset = pixel * 8 + channel * 2;
                            let source_value = half::f16::from_bits(u16::from_le_bytes(
                                source[offset..offset + 2].try_into().unwrap(),
                            ))
                            .to_f32();
                            if source_value > 1. {
                                let v = expected[pixel * 3 + channel] as f32 / 255.;
                                let linear = if v <= 0.04045 {
                                    v / 12.92
                                } else {
                                    ((v + 0.055) / 1.055).powf(2.4)
                                };
                                let reference = half::f16::from_f32(linear + source_value - 1.);
                                let actual = u16::from_le_bytes(
                                    bytes[offset..offset + 2].try_into().unwrap(),
                                );
                                assert!(
                                    actual.abs_diff(reference.to_bits()) <= 1,
                                    "HDR residual lost at {pixel}/{channel}"
                                );
                                let x = reference.to_f32();
                                let encoded = if x <= 0.0031308 {
                                    x * 12.92
                                } else {
                                    1.055 * x.powf(1. / 2.4) - 0.055
                                };
                                expected[pixel * 3 + channel] =
                                    (encoded.clamp(0., 1.) * 255. + 0.5).floor() as u8;
                            }
                        }
                    }
                }
                let mut max = 0u8;
                let mut square = 0u64;
                let mut difference = Vec::new();
                for (a, b) in actual.iter().zip(&expected) {
                    let d = a.abs_diff(*b);
                    max = max.max(d);
                    square += u64::from(d) * u64::from(d);
                    difference.push(d.saturating_mul(16));
                }
                let psnr = if square == 0 {
                    f64::INFINITY
                } else {
                    10. * (255f64.powi(2) / (square as f64 / actual.len() as f64)).log10()
                };
                let ok = max <= 1 && psnr >= 52.;
                eprintln!("fixed moisture {directory} {source_precision:?} {name}: max={max} psnr={psnr:.3} buffers={} bytes={} dispatches={}",plan.slots.len(),plan.temporary_bytes(),plan.dispatches());
                let label = format!("{name}-{source_precision:?}");
                ppm(&dir.join(format!("{label}-gpu.ppm")), &actual, w, h);
                ppm(&dir.join(reference_fixture::name(&format!("{name}-reference.ppm"))), &expected, w, h);
                ppm(
                    &dir.join(format!("{label}-diff-x16.ppm")),
                    &difference,
                    w,
                    h,
                );
                fs::write(dir.join(format!("{label}.gpu.f16")), bytes).unwrap();
                results.push((ok,format!("{{\"case\":\"{name}\",\"precision\":\"{source_precision:?}\",\"max_delta\":{max},\"psnr_db\":{},\"temporary_bytes\":{},\"physical_buffers\":{},\"dispatches\":{},\"passed\":{ok}}}",if psnr.is_finite() {psnr.to_string()} else {"null".into()},plan.temporary_bytes(),plan.slots.len(),plan.dispatches())));
            }
            let present = MoistureInputs {
                beauty: BeautyInputs {
                    face_mask: Some(&mask),
                    source_fields: Some(&fields),
                    coverage: MaskCoverage::Present,
                    mask_revision: 1,
                    geometry_revision: 0,
                    canvas: [w, h],
                    tile_origin: [0, 0],
                },
                source_precision,
            };
            let empty_inputs = MoistureInputs {
                beauty: BeautyInputs {
                    coverage: MaskCoverage::Empty,
                    face_mask: None,
                    source_fields: None,
                    ..present.beauty
                },
                ..present
            };
            let empty = MoistureNode::new(&pass, active, empty_inputs, None).unwrap();
            assert!(empty.is_identity());
            assert_eq!(empty.output_format(), source_precision.format());
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            empty
                .encode(&ctx.device, &mut encoder, &input, &output)
                .unwrap();
            ctx.queue.submit(Some(encoder.finish()));
            assert!(MoistureNode::new(&pass, active, present, None).is_err());
            let aliased = MoistureResources {
                buffers: vec![&buffers[0]; allocation.slots.len()],
                tables:&tables,table_revision:1,
            };
            assert!(MoistureNode::new(&pass, active, present, Some(aliased)).is_err());
            let missing = MoistureInputs {
                beauty: BeautyInputs {
                    source_fields: None,
                    ..present.beauty
                },
                ..present
            };
            assert!(MoistureNode::new(
                &pass,
                active,
                missing,
                Some(MoistureResources {
                    buffers: buffers.iter().collect(),tables:&tables,table_revision:1,                })
            )
            .is_err());
            assert_eq!(pool.allocated_bytes(), allocation.temporary_bytes()+528);
            let mut too_small = TexturePool::new(allocation.temporary_bytes() - 1);
            assert!(too_small
                .reserve_sidecars(allocation.temporary_bytes())
                .is_err());
            assert_eq!(too_small.allocated_bytes(), 0);
        }
        let cases = results
            .iter()
            .map(|r| r.1.as_str())
            .collect::<Vec<_>>()
            .join(",");
        fs::write(report,format!("{{\"scope\":\"actual production fixed-point Portraiture runtime, clarity disabled, field-flipped masks and typed linear16/32 inputs\",\"gpu\":\"{}\",\"max_delta_lsb\":1,\"minimum_psnr_db\":52,\"reference\":{provenance},\"cases\":[{cases}]}}",ctx.identity.name)).unwrap();
        ctx.check().unwrap();
        assert!(
            results.iter().all(|r| r.0),
            "fixed-point moisture mismatches in {directory}"
        );
    }
}
