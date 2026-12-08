#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::{
    passes::{
        portrait_beauty::{
            moisture::SourcePrecision, resource_plan::MaskCoverage, statistics::*, unification::*, BeautyDispatch,
            BeautyInputs,
        },
        skin_tone::{SkinMeanPixels, SkinMeanSource},
    },
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    uniforms::{beauty::BeautyParams, skin::ActiveFace},
    GpuContext,
};
use std::{fs, path::Path};
use wgpu::util::DeviceExt;
#[path = "unification/contracts.rs"]
mod contracts;
#[path = "unification/support.rs"]
mod support;
use support::*;
#[test]
fn production_controls_and_full_wgsl_validate() {
    let mut root = BeautyParams::default();
    root.unify = [73., 100., 0., 0.];
    root.repair[2] = 50.;
    let p = UnificationParams::try_from(&root).unwrap();
    assert_eq!((p.face, p.body, p.deoil), (73., 100., 50.));
    root.smooth[3] = 1.;
    assert!(UnificationParams::try_from(&root).is_err());
    let p = UnificationParams::default();
    assert!(p.is_identity());
    assert!(UnificationPlan::new(64, 32, &p, MaskCoverage::Present)
        .unwrap()
        .is_identity());
    let active = UnificationParams {
        body: 100.,
        ..Default::default()
    };
    let plan = UnificationPlan::new(64, 32, &active, MaskCoverage::Present).unwrap();
    assert_eq!(plan.allocation_keys.len(), 9);
    assert_eq!(plan.temporary_bytes(), 64 * 32 * 28 + 416);
    assert!(plan.requires_global_reduction());
    assert!(UnificationPlan::new(64, 32, &active, MaskCoverage::Empty)
        .unwrap()
        .is_identity());
    for bad in [f32::NAN, f32::INFINITY, -101., 101.] {
        assert!(UnificationParams {
            face: bad,
            ..Default::default()
        }
        .validate()
        .is_err());
    }
    for format in [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float] {
        let source = shader_source(format).unwrap();
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap();
        assert_eq!(module.entry_points.len(), 5);
    }
    assert!(shader_source(wgpu::TextureFormat::Rgba8Unorm).is_err());
}
#[test]
#[ignore = "GPU and externally configured native fixtures"]
fn native_jit_public_unification_byte_and_f32_diagnostics() {
    let ctx = GpuContext::new().unwrap();
    eprintln!(
        "unification GPU: {} {} {} index={}",
        ctx.identity.name, ctx.identity.backend, ctx.identity.device_type, ctx.identity.device_index
    );
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/wgpu-phase2/portrait/unification");
    let report = dir.join("report.json");
    if report.exists() {
        fs::remove_file(&report).unwrap();
    }
    let provenance = fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();
    let index = fs::read_to_string(dir.join("cases.tsv")).unwrap();
    assert!(provenance.contains(&sha(&dir.join("cases.tsv"))));
    for file in [
        "rust/pm-halide-worker/halide/generator/graph/portrait.h",
        "rust/pm-halide-worker/halide/generator/tone_color.cpp",
        "rust/pm-halide-worker/halide/runtime/portrait_host_stats.h",
        &reference_fixture::name("local-provider/portrait_unification_reference"),
        &reference_fixture::name("local-provider/generate_portrait_unification_reference"),
    ] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(file);
        assert!(
            provenance.contains(&format!("\"{file}\": \"{}\"", sha(&path))),
            "stale reference provider {file}"
        );
    }
    let passes = [
        UnificationPass::with_output_format(&ctx.device, wgpu::TextureFormat::Rgba16Float).unwrap(),
        UnificationPass::new(&ctx.device).unwrap(),
    ];
    let mut results = Vec::new();
    let mut rejected = false;
    for (ordinal, line) in index.lines().enumerate() {
        let c: Vec<_> = line.split_whitespace().collect();
        let name = c[0];
        let out = dir.join(name);
        let n = |i: usize| c[i].parse::<u32>().unwrap();
        let size = [n(2), n(3)];
        let mask_size = [n(4), n(5)];
        let [w, h] = size;
        for file in [
            "source.f16",
            "source16.f32",
            "source32.f32",
            "analysis.f32",
            "face.u8",
            "semantic.u8",
            "fields.f32",
            "provider.txt",
            &reference_fixture::name("stats.reference.f32"),
            &reference_fixture::name("reference16.rgb8"),
            &reference_fixture::name("reference32.rgb8"),
            "native-mask.rgba8",
        ] {
            assert!(
                provenance.contains(&format!("\"{name}/{file}\": \"{}\"", sha(&out.join(file)))),
                "stale native fixture {name}/{file}"
            );
        }
        // Column 8 drives only the native oracle: S3 has no FaceBright control.
        let p = UnificationParams {
            face: c[6].parse().unwrap(),
            body: c[7].parse().unwrap(),
            deoil: c[9].parse().unwrap(),
        };
        let geometry = u64::from(n(10));
        let hdr = n(11) != 0;
        let provider = fs::read_to_string(out.join("provider.txt")).unwrap();
        let provider: Vec<_> = provider.split_whitespace().collect();
        let has_semantic = provider[0] == "1";
        let amount: f32 = provider[1].parse().unwrap();
        let origin = if amount == 0. {
            StatisticsOrigin::Original
        } else {
            StatisticsOrigin::DenoiseBlended { amount }
        };
        let key = StatisticsKey::new(
            [ordinal as u64 + 1, 1],
            1,
            1,
            u64::from(has_semantic),
            ActiveFace::All,
            origin,
        )
        .unwrap();
        let face_data = fs::read(out.join("face.u8")).unwrap();
        let semantic_data = fs::read(out.join("semantic.u8")).unwrap();
        let analysis = rgba(
            &fs::read(out.join("analysis.f32")).unwrap(),
            wgpu::TextureFormat::Rgba32Float,
        );
        let stats = measure_portrait_statistics(
            StatisticsSource {
                pixels: SkinMeanSource {
                    extent: size,
                    pixels: SkinMeanPixels::LinearF32(&analysis),
                },
                origin,
            },
            Some(StatisticsMask {
                extent: mask_size,
                channels: 4,
                bytes: &face_data,
            }),
            has_semantic.then_some(StatisticsMask {
                extent: mask_size,
                channels: 68,
                bytes: &semantic_data,
            }),
            key,
        )
        .unwrap()
        .unwrap();
        let host = fs::read(out.join(&reference_fixture::name("stats.reference.f32"))).unwrap();
        let actual_stats: Vec<f32> = std::iter::once(stats.mean().mean_luma())
            .chain(stats.body_deltas().iter().flatten().copied())
            .collect();
        assert_eq!(
            host,
            actual_stats.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            "real native host statistics {name}"
        );
        let mask = texture(&ctx.device, mask_size[0], mask_size[1], wgpu::TextureFormat::Rgba8Unorm);
        upload(&ctx, &mask, &face_data);
        let fields = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        upload(&ctx, &fields, &fs::read(out.join("fields.f32")).unwrap());
        let bank = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("real native source semantic bank"),
            contents: &semantic_data,
            usage: wgpu::BufferUsages::STORAGE,
        });
        for precision in [SourcePrecision::LinearRgba16, SourcePrecision::LinearRgba32] {
            let input_format = precision.format();
            let suffix = if precision == SourcePrecision::LinearRgba16 {
                "16"
            } else {
                "32"
            };
            let source = fs::read(out.join(if suffix == "16" { "source.f16" } else { "source32.f32" })).unwrap();
            let original = rgba(&source, input_format);
            let input = texture(&ctx.device, w, h, input_format);
            upload(&ctx, &input, &source);
            let inputs = UnificationInputs {
                beauty: BeautyInputs {
                    face_mask: Some(&mask),
                    source_fields: Some(&fields),
                    coverage: MaskCoverage::Present,
                    mask_revision: 1,
                    geometry_revision: geometry,
                    canvas: size,
                    tile_origin: [0, 0],
                },
                statistics: Some(&stats),
                expected_key: key,
                semantic_packed_mask: has_semantic.then_some(SemanticPackedMask {
                    buffer: &bank,
                    extent: mask_size,
                    key,
                }),
                source_precision: precision,
            };
            let expected_native = fs::read(out.join(reference_fixture::name(&format!("reference{suffix}.rgb8")))).unwrap();
            let plan = UnificationPlan::new(w, h, &p, MaskCoverage::Present).unwrap();
            for pass in &passes {
                let output_format = pass.output_format();
                let output = texture(&ctx.device, w, h, output_format);
                let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
                let sidecars = u64::from(w) * u64::from(h) * u64::from(bpp(input_format) + bpp(output_format) + 16)
                    + u64::from(mask_size[0]) * u64::from(mask_size[1]) * 72;
                pool.reserve_sidecars(sidecars).unwrap();
                let owned = plan.allocate(&ctx.device, &mut pool).unwrap();
                let resources = UnificationResources {
                    images: owned.iter().map(|t| &t.texture).collect(),
                };
                let allocated = pool.allocation_count();
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                let dispatch = pass
                    .encode(
                        &ctx.device,
                        &mut encoder,
                        &input,
                        &output,
                        &p,
                        &inputs,
                        (!plan.is_identity()).then_some(&resources),
                    )
                    .unwrap();
                assert_eq!(pool.allocation_count(), allocated);
                let bypass = dispatch == BeautyDispatch::Bypassed;
                let actual_format = if bypass { input_format } else { output_format };
                let bytes = read(&ctx, encoder, if bypass { &input } else { &output });
                let actual = rgba(&bytes, actual_format);
                if bypass {
                    assert_eq!(bytes, source);
                    assert_eq!(pool.allocation_count(), 0);
                }
                for (a, o) in actual.iter().zip(&original) {
                    let alpha = if actual_format == wgpu::TextureFormat::Rgba16Float {
                        half::f16::from_f32(o[3]).to_f32()
                    } else {
                        o[3]
                    };
                    assert_eq!(
                        a[3].to_bits(),
                        alpha.to_bits(),
                        "F32 alpha may not round through F16: {name}"
                    );
                }
                let encoded_actual = encoded(&actual);
                let mut expected = expected_native.clone();
                let mut byte_max = 0;
                let mut byte_psnr = f64::INFINITY;
                if !bypass {
                    let byte_image = resources.images[8];
                    let byte_values = read(&ctx, ctx.device.create_command_encoder(&Default::default()), byte_image);
                    let byte_rgb: Vec<_> = byte_values
                        .chunks_exact(4)
                        .flat_map(|v| v[..3].iter().copied())
                        .collect();
                    (byte_max, byte_psnr) = metric(&byte_rgb, &expected_native);
                    // Verify the standalone wrapper's byte stage through the public ordered API too.
                    let second = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Uint);
                    let state = resources.byte_state(&plan, &inputs);
                    let mut e = ctx.device.create_command_encoder(&Default::default());
                    pass.encode_byte(&ctx.device, &mut e, &state, &second, &p, &inputs)
                        .unwrap();
                    assert_eq!(
                        read(&ctx, e, &second),
                        byte_values,
                        "native byte composition round-trip changed state"
                    );
                    let native_mask = fs::read(out.join("native-mask.rgba8")).unwrap();
                    let gpu_mask = read(
                        &ctx,
                        ctx.device.create_command_encoder(&Default::default()),
                        state.masks,
                    );
                    for (a, b) in gpu_mask.chunks_exact(4).zip(native_mask.chunks_exact(4)) {
                        assert_eq!(&a[..2], &b[..2], "native source-coordinate protected masks {name}");
                    }
                    if hdr {
                        // Reuse the actual production exit with zero HDR residual to obtain
                        // its GPU transfer result, then require exactly ONE F32 addition.
                        let baseline_source = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
                        let clamped: Vec<u8> = original
                            .iter()
                            .flat_map(|v| [v[0].min(1.), v[1].min(1.), v[2].min(1.), v[3]])
                            .flat_map(|v| v.to_le_bytes())
                            .collect();
                        upload(&ctx, &baseline_source, &clamped);
                        let baseline_output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
                        let mut e = ctx.device.create_command_encoder(&Default::default());
                        let baseline_inputs = UnificationInputs {
                            source_precision: SourcePrecision::LinearRgba32,
                            ..inputs
                        };
                        passes[1]
                            .encode_exit(
                                &ctx.device,
                                &mut e,
                                &baseline_source,
                                &baseline_output,
                                byte_image,
                                state.masks,
                                &p,
                                &baseline_inputs,
                            )
                            .unwrap();
                        let baseline = rgba(&read(&ctx, e, &baseline_output), wgpu::TextureFormat::Rgba32Float);
                        let mut restored = Vec::new();
                        for (i, o) in original.iter().enumerate() {
                            let active = native_mask[i * 4] > 0 || native_mask[i * 4 + 1] > 0;
                            let pixel = std::array::from_fn(|channel| {
                                if channel == 3 || !active {
                                    o[channel]
                                } else {
                                    decode(expected_native[i * 3 + channel]) + (o[channel] - 1.).max(0.)
                                }
                            });
                            restored.push(if actual_format == wgpu::TextureFormat::Rgba16Float {
                                pixel.map(|v| half::f16::from_f32(v).to_f32())
                            } else {
                                pixel
                            });
                            if active {
                                for channel in 0..3 {
                                    let expected = baseline[i][channel] + (o[channel] - 1.).max(0.);
                                    let expected = if actual_format == wgpu::TextureFormat::Rgba16Float {
                                        half::f16::from_f32(expected).to_f32()
                                    } else {
                                        expected
                                    };
                                    assert_eq!(
                                        actual[i][channel].to_bits(),
                                        expected.to_bits(),
                                        "exactly one HDR residual, without epsilon: {name}/{i}/{channel}"
                                    );
                                }
                            }
                        }
                        expected = encoded(&restored);
                    }
                    if !rejected && p.body > 0. {
                        contracts::rejections(&ctx, pass, &input, &output, &p, &inputs, &plan, &resources);
                        rejected = true;
                    }
                }
                let (max, psnr) = metric(&encoded_actual, &expected);
                let gate = if bypass { 65. } else { 52. };
                let ok = max <= 1 && psnr >= gate && byte_max <= 1 && byte_psnr >= gate;
                let label = format!(
                    "in{suffix}-out{}",
                    if output_format == wgpu::TextureFormat::Rgba32Float {
                        32
                    } else {
                        16
                    }
                );
                eprintln!("native unification {name} {label}: max={max} psnr={psnr:.5}; bytes max={byte_max} psnr={byte_psnr:.5}");
                let difference: Vec<_> = encoded_actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| a.abs_diff(*b).saturating_mul(16))
                    .collect();
                ppm(&out.join(format!("{label}-gpu.ppm")), &encoded_actual, w, h);
                ppm(&out.join(reference_fixture::name(&format!("{label}-reference.ppm"))), &expected, w, h);
                ppm(&out.join(format!("{label}-diff-x16.ppm")), &difference, w, h);
                fs::write(out.join(format!("{label}.gpu.rgba")), bytes).unwrap();
                let finite = |p: f64| if p.is_finite() { p.to_string() } else { "null".into() };
                results.push((ok,format!("{{\"case\":\"{name}\",\"input\":\"{precision:?}\",\"output\":\"{output_format:?}\",\"max_delta\":{max},\"psnr_db\":{},\"byte_max_delta\":{byte_max},\"byte_psnr_db\":{},\"temporary_bytes\":{},\"bypassed\":{bypass},\"passed\":{ok}}}",finite(psnr),finite(byte_psnr),plan.temporary_bytes())));
                for t in owned {
                    pool.recycle(t);
                }
                if !plan.is_identity() {
                    let again = plan.allocate(&ctx.device, &mut pool).unwrap();
                    assert_eq!(pool.reuse_count(), 9);
                    for t in again {
                        pool.discard(t);
                    }
                }
                pool.trim(true);
                assert_eq!(pool.allocated_bytes(), sidecars);
            }
        }
    }
    ctx.check().unwrap();
    assert!(rejected);
    assert!(results.len() >= 24 * 4);
    fs::write(report,format!("{{\"scope\":\"Native unification leaf only; not full S3 or Product acceptance\",\"reference\":{provenance},\"cases\":[{}]}}",results.iter().map(|r|r.1.as_str()).collect::<Vec<_>>().join(","))).unwrap();
    assert!(results.iter().all(|r| r.0), "native unification pixel gate failed");
}
