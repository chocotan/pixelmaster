//! Public production API regression; native CPU output is comparison-only.
#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
#[path = "moisture_runtime/exit.rs"]
mod exit;
#[path = "composition/contracts.rs"]
mod contracts;
#[path = "unification/support.rs"]
mod support;
use exit::exit_baseline;
use pm_gpu_engine::{
    passes::{
        portrait_beauty::{
            composition::*, correction::*, moisture::SourcePrecision, resource_plan::MaskCoverage,
            statistics::*, unification::SemanticPackedMask, BeautyDispatch, BeautyInputs,
        },
        skin_tone::{SkinMeanPixels, SkinMeanSource},
    },
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    uniforms::{beauty::BeautyParams, skin::ActiveFace},
    GpuContext,
};
use std::{fs, path::Path};
use support::*;
use wgpu::util::DeviceExt;
fn rgb(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(4)
        .flat_map(|p| p[..3].iter().copied())
        .collect()
}
fn summary(stage: &str, actual: &[u8], expected: &[u8]) -> String {
    let (max, psnr) = metric(actual, expected);
    let first = actual.iter().zip(expected).position(|(a, b)| a != b);
    format!(
        "\"{stage}\":{{\"max\":{max},\"psnr\":{},\"first\":{}}}",
        if psnr.is_finite() {
            psnr.to_string()
        } else {
            "null".into()
        },
        first.map_or("null".into(), |v| v.to_string())
    )
}
#[test]
fn runtime_sources_validate_without_changing_ordinary_clarity() {
    for source in [
        include_str!("../src/shaders/s3_runtime_clarity.wgsl").to_owned(),
        pm_gpu_engine::passes::portrait_beauty::moisture::byte_shader_sources()[1].clone(),
    ] {
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}
#[test]
#[ignore = "GPU + python ml/tools/prepare_moisture_runtime_exact.py"]
fn native_source_bridge_moisture_runtime_boundaries() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("ml/qa/wgpu-phase2/portrait/moisture-runtime-exact");
    let manifest = fs::read_to_string(dir.join("native-manifest.json")).unwrap();
    assert!(manifest.contains(&sha(&dir.join("cases.tsv"))));
    for file in [
        "rust/pm-halide-worker/halide/runtime/source_bridge.cpp",
        "rust/pm-halide-worker/halide/runtime/portraiture_water.h",
        "ml/tools/moisture_runtime_native.cpp",
        "ml/tools/prepare_moisture_runtime_exact.py",
    ] {
        assert!(
            manifest.contains(&sha(&root.join(file))),
            "stale provider {file}"
        );
    }
    let ctx = GpuContext::new().unwrap();
    let mut reports = Vec::new();
    let mut failures = Vec::new();
    let mut guards_checked = false;
    let passes = [
        CompositionPass::new(&ctx.device).unwrap(),
        CompositionPass::with_output_format(&ctx.device, wgpu::TextureFormat::Rgba16Float).unwrap(),
    ];
    for (ordinal, line) in fs::read_to_string(dir.join("cases.tsv"))
        .unwrap()
        .lines()
        .enumerate()
    {
        let v: Vec<_> = line.split_whitespace().collect();
        let name = v[0];
        let out = dir.join(name);
        let n = |i: usize| v[i].parse::<u32>().unwrap();
        let size = [n(1), n(2)];
        let ms = [n(3), n(4)];
        let epoch = u64::from(n(5));
        let p: Vec<f32> = v[6..].iter().map(|v| v.parse().unwrap()).collect();
        let params = BeautyParams {
            face_hl: p[..4].try_into().unwrap(),
            body_hl: p[4..8].try_into().unwrap(),
            smooth: p[8..12].try_into().unwrap(),
            repair: p[12..16].try_into().unwrap(),
            unify: p[16..20].try_into().unwrap(),
            moisturize: p[20..24].try_into().unwrap(),
        };
        for file in [
            "source32.f32",
            "source16.f32",
            "source.f16",
            "face.u8",
            "semantic.u8",
            "fields.f32",
            "lookup.u8",
            "water16.rgb8",
            "water32.rgb8",
            &reference_fixture::name("reference16.rgb8"),
            &reference_fixture::name("reference32.rgb8"),
        ] {
            assert!(
                manifest.contains(&sha(&out.join(file))),
                "stale fixture {name}/{file}"
            );
        }
        let face = fs::read(out.join("face.u8")).unwrap();
        let sem = fs::read(out.join("semantic.u8")).unwrap();
        let original32 = rgba(
            &fs::read(out.join("source32.f32")).unwrap(),
            wgpu::TextureFormat::Rgba32Float,
        );
        let sk = StatisticsKey::new(
            [ordinal as u64 + 1, 1],
            1,
            1,
            1,
            ActiveFace::All,
            StatisticsOrigin::Original,
        )
        .unwrap();
        let stats = measure_portrait_statistics(
            StatisticsSource {
                pixels: SkinMeanSource {
                    extent: size,
                    pixels: SkinMeanPixels::LinearF32(&original32),
                },
                origin: StatisticsOrigin::Original,
            },
            Some(StatisticsMask {
                extent: ms,
                channels: 4,
                bytes: &face,
            }),
            Some(StatisticsMask {
                extent: ms,
                channels: 68,
                bytes: &sem,
            }),
            sk,
        )
        .unwrap()
        .unwrap();
        let mask = texture(&ctx.device, ms[0], ms[1], wgpu::TextureFormat::Rgba8Unorm);
        upload(&ctx, &mask, &face);
        let fields = texture(
            &ctx.device,
            size[0],
            size[1],
            wgpu::TextureFormat::Rgba32Float,
        );
        upload(&ctx, &fields, &fs::read(out.join("fields.f32")).unwrap());
        let lookup = texture(
            &ctx.device,
            if epoch == 0 { 1 } else { ms[0] },
            if epoch == 0 { 1 } else { ms[1] },
            wgpu::TextureFormat::Rgba8Uint,
        );
        upload(&ctx, &lookup, &fs::read(out.join("lookup.u8")).unwrap());
        let semantics = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("actual semantic producer bytes"),
                contents: &sem,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let key = CorrectionKey {
            source_id: sk.source_id,
            source_revision: 1,
            mask_revision: 1,
            geometry_revision: 1,
            repair_revision: epoch,
            canvas: size,
        };
        let coverage = if name.ends_with("empty-mask") { MaskCoverage::Empty } else { MaskCoverage::Present };
        let plan = CompositionPlan::new(size[0], size[1], &params, coverage).unwrap();
        for (suffix, precision) in [
            ("16", SourcePrecision::LinearRgba16),
            ("32", SourcePrecision::LinearRgba32),
        ] {
            let source = fs::read(out.join(if suffix == "16" {
                "source.f16"
            } else {
                "source32.f32"
            }))
            .unwrap();
            let original = rgba(&source, precision.format());
            let input = texture(&ctx.device, size[0], size[1], precision.format());
            upload(&ctx, &input, &source);
            let inputs = CompositionInputs {
                beauty: BeautyInputs {
                    face_mask: Some(&mask),
                    source_fields: Some(&fields),
                    coverage,
                    mask_revision: 1,
                    geometry_revision: 1,
                    canvas: size,
                    tile_origin: [0, 0],
                },
                source_precision: precision,
                key,
                inpaint: Some(InpaintProtection {
                    occupancy: &lookup,
                    key,
                }),
                statistics: Some(&stats),
                statistics_key: sk,
                semantics: Some(SemanticPackedMask {
                    buffer: &semantics,
                    extent: ms,
                    key: sk,
                }),
                hlf_mask: None,
            };
            let native = fs::read(out.join(reference_fixture::name(&format!("reference{suffix}.rgb8")))).unwrap();
            for pass in &passes {
                let output = texture(&ctx.device, size[0], size[1], pass.output_format());
                let caller = CallerReservation::for_inputs(
                    &input,
                    &output,
                    &inputs,
                    u64::from((size[0] * 16).div_ceil(256) * 256) * u64::from(size[1]),
                )
                .unwrap();
                let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
                let a = plan.allocate(&ctx.device, &mut pool, key, caller).unwrap();
                assert_eq!(pool.allocated_bytes(), a.reserved_bytes());
                if !guards_checked && params.unify[1] > 0. {
                    contracts::rejections(&ctx, pass, &input, &output, &plan, &inputs, &a);
                    guards_checked = true;
                }
                let mut e = ctx.device.create_command_encoder(&Default::default());
                let state = pass
                    .encode(
                        &ctx.device,
                        &mut e,
                        &input,
                        &output,
                        &plan,
                        &inputs,
                        Some(&a),
                    )
                    .unwrap();
                let bypass = state == BeautyDispatch::Bypassed;
                let format = if bypass {
                    precision.format()
                } else {
                    pass.output_format()
                };
                let raw = read(&ctx, e, if bypass { &input } else { &output });
                let actual = rgba(&raw, format);
                for (a, o) in actual.iter().zip(&original) {
                    let alpha = if format == wgpu::TextureFormat::Rgba16Float {
                        half::f16::from_f32(o[3]).to_f32()
                    } else {
                        o[3]
                    };
                    assert_eq!(a[3].to_bits(), alpha.to_bits());
                }
                let label = format!("{name}-in{suffix}-out{:?}", pass.output_format());
                if bypass {
                    assert_eq!(raw, source);
                    assert_eq!(pool.allocated_bytes(), 0);
                } else {
                    let bytes = read(
                        &ctx,
                        ctx.device.create_command_encoder(&Default::default()),
                        a.image(&plan, plan.final_byte_image().unwrap()),
                    );
                    let actual_bytes = rgb(&bytes);
                    let (max, psnr) = metric(&actual_bytes, &native);
                    let outer = fs::read(out.join("outer-mask.u8")).unwrap();
                    let baseline = exit_baseline(
                        &ctx,
                        &input,
                        a.image(&plan, plan.final_byte_image().unwrap()),
                        &mask,
                        &fields,
                        params.repair[1],
                    );
                    let expected: Vec<[f32; 4]> = original
                        .iter()
                        .enumerate()
                        .map(|(i, o)| {
                            std::array::from_fn(|c| {
                                if c == 3 || outer[i] == 0 {
                                    o[c]
                                } else {
                                    decode(native[i * 3 + c]) + (o[c] - 1.).max(0.)
                                }
                            })
                        })
                        .collect();
                    let (display_max, display_psnr) =
                        metric(&encoded(&actual), &encoded(&expected));
                    let ok = max <= 1 && psnr >= 52. && display_max <= 1 && display_psnr >= 52.;
                    if !ok {
                        failures.push(label.clone());
                    }
                    for (i, (a, o)) in actual.iter().zip(&original).enumerate() {
                        for c in 0..3 {
                            let expected = if outer[i] == 0 {
                                o[c]
                            } else {
                                baseline[i][c] + (o[c] - 1.).max(0.)
                            };
                            let expected = if format == wgpu::TextureFormat::Rgba16Float {
                                half::f16::from_f32(expected).to_f32()
                            } else {
                                expected
                            };
                            assert_eq!(
                                a[c].to_bits(),
                                expected.to_bits(),
                                "single original HDR exit {label}/{i}/{c}"
                            );
                        }
                    }
                    eprintln!("moisture runtime {label}: max={max} PSNR={psnr:.4}");
                    fs::write(out.join(format!("{label}.gpu.rgba8")), &bytes).unwrap();
                    reports.push(format!("{{\"case\":\"{label}\",\"passed\":{ok},\"reserved_bytes\":{},\"uniform_bytes\":{},\"dispatches\":{},\"display_max\":{display_max},\"display_psnr\":{},{}}}",a.reserved_bytes(),plan.uniform_bytes(),plan.dispatch_count(),if display_psnr.is_finite(){display_psnr.to_string()}else{"null".into()},summary("final",&actual_bytes,&native)));
                }
                a.release(&mut pool).unwrap();
                assert_eq!(pool.allocated_bytes(), 0);
            }
            if !plan.moisture.is_identity() {
                // DIAGNOSTIC only: the same public plan, with aliases disabled for checkpoint capture.
                let mut diagnostic = plan.clone();
                diagnostic.allocation_keys.clear();
                for image in &mut diagnostic.images {
                    image.physical_slot = diagnostic.allocation_keys.len();
                    diagnostic.allocation_keys.push(image.key);
                }
                let pass = &passes[0];
                let output = texture(&ctx.device, size[0], size[1], pass.output_format());
                let caller = CallerReservation::for_inputs(&input, &output, &inputs, 0).unwrap();
                let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
                let a = diagnostic
                    .allocate(&ctx.device, &mut pool, key, caller)
                    .unwrap();
                let mut e = ctx.device.create_command_encoder(&Default::default());
                pass.encode(
                    &ctx.device,
                    &mut e,
                    &input,
                    &output,
                    &diagnostic,
                    &inputs,
                    Some(&a),
                )
                .unwrap();
                ctx.queue.submit(Some(e.finish()));
                let prefix = diagnostic
                    .stages
                    .iter()
                    .find(|s| s.name == "moisture build")
                    .unwrap()
                    .reads[0];
                let water = diagnostic
                    .images
                    .iter()
                    .position(|i| i.name == "runtime moisturized u8")
                    .unwrap();
                let mut stages = Vec::new();
                for (stage, id) in [("prefix", prefix), ("water", water)] {
                    let bytes = read(
                        &ctx,
                        ctx.device.create_command_encoder(&Default::default()),
                        a.image(&diagnostic, id),
                    );
                    let expected = fs::read(out.join(format!("{stage}{suffix}.rgb8"))).unwrap();
                    stages.push(summary(stage, &rgb(&bytes), &expected));
                    fs::write(out.join(format!("{stage}{suffix}.gpu.rgba8")), bytes).unwrap();
                }
                reports.push(format!(
                    "{{\"case\":\"{name}-in{suffix}\",\"diagnostic\":true,{}}}",
                    stages.join(",")
                ));
                a.release(&mut pool).unwrap();
            }
        }
    }
    assert!(guards_checked);
    ctx.check().unwrap();
    fs::write(
        dir.join("report.json"),
        format!(
            "{{\"gpu\":\"{}\",\"failures\":{},\"results\":[{}]}}\n",
            ctx.identity.name,
            failures.len(),
            reports.join(",\n")
        ),
    )
    .unwrap();
    assert!(
        failures.is_empty(),
        "native runtime boundary mismatches: {}",
        failures.join(", ")
    );
}
