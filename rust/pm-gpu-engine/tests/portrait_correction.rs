#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::{
    passes::portrait_beauty::{
        correction::*, moisture::SourcePrecision, resource_plan::MaskCoverage, BeautyDispatch,
        BeautyInputs,
    },
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    uniforms::beauty::BeautyParams,
    GpuContext,
};
use std::{fs, path::Path};
#[path = "portrait_correction/support.rs"]
mod support;
use support::*;
#[path = "portrait_correction/validation.rs"]
mod validation;

fn key(w: u32, h: u32, case: u64) -> CorrectionKey {
    CorrectionKey {
        source_id: 1,
        source_revision: 1,
        mask_revision: case + 1,
        geometry_revision: case,
        repair_revision: case + 1,
        canvas: [w, h],
    }
}
fn controls(b: f32, d: f32) -> CorrectionParams {
    CorrectionParams {
        degrees: [b, d, 0., 0.],
    }
}
fn row(name: &str, mode: &str, max: u8, psnr: f64, plan: &CorrectionPlan) -> String {
    let gate = if plan.is_identity() { 65. } else { 52. };
    let ok = max <= 1 && psnr >= gate;
    format!("{{\"case\":\"{name}\",\"mode\":\"{mode}\",\"max_delta_lsb\":{max},\"psnr_db\":{},\"gate_db\":{gate},\"temporary_bytes\":{},\"uniform_bytes\":{},\"passed\":{ok}}}",if psnr.is_finite(){psnr.to_string()}else{"null".into()},plan.temporary_bytes(),plan.uniform_bytes())
}
#[test]
fn typed_and_epoch_contracts() {
    let mut root = BeautyParams::default();
    root.repair[0] = 73.;
    root.repair[1] = 50.;
    assert_eq!(
        CorrectionParams::try_from(&root).unwrap().degrees,
        [73., 50., 0., 0.]
    );
    root.unify[0] = 1.;
    assert!(CorrectionParams::try_from(&root).is_err());
    for v in [f32::NAN, f32::INFINITY, 101., -101.] {
        assert!(controls(v, 0.).validate().is_err());
    }
    let k = key(127, 67, 0);
    for next in [
        CorrectionKey {
            source_revision: 2,
            ..k
        },
        CorrectionKey {
            mask_revision: 2,
            ..k
        },
        CorrectionKey {
            geometry_revision: 1,
            ..k
        },
        CorrectionKey {
            repair_revision: 2,
            ..k
        },
        CorrectionKey {
            canvas: [67, 127],
            ..k
        },
    ] {
        assert!(k.require_key(next).is_err());
    }
    assert!(CorrectionPlan::linear(0, 67, &controls(100., 0.), MaskCoverage::Present).is_err());
    assert!(CorrectionPlan::linear(20000, 67, &controls(100., 0.), MaskCoverage::Present).is_err());
    let empty = CorrectionPlan::byte(127, 67, &controls(100., 100.), MaskCoverage::Empty).unwrap();
    assert!(empty.allocation_keys().is_empty());
    assert_eq!(empty.temporary_bytes() + empty.uniform_bytes(), 0);
}

#[test]
#[ignore = "actual GPU and externally configured native fixtures"]
fn real_native_byte_and_linear_correction() {
    let ctx = GpuContext::new().unwrap();
    let pass = CorrectionPass::new(&ctx.device).unwrap();
    assert_ne!(
        ctx.identity.device_type, "Cpu",
        "native gate requires a physical GPU adapter"
    );
    eprintln!("correction adapter {:?}", ctx.identity);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for (directory, w, h) in [("photo", 127u32, 67u32), ("raw-photo", 83u32, 113u32)] {
        let dir = root
            .join("ml/qa/wgpu-phase2/portrait/correction")
            .join(directory);
        let manifest = fs::read_to_string(dir.join(&reference_fixture::name("reference.json"))).unwrap();
        for source in [
            &reference_fixture::name("local-provider/portrait_correction_reference"),
            &reference_fixture::name("local-provider/generate_portrait_correction_reference"),
            "rust/pm-halide-worker/halide/generator/graph/portrait.h",
            "rust/pm-halide-worker/halide/generator/graph/skin_smooth.h",
            "rust/pm-halide-worker/halide/generator/graph/skin_postprocess.h",
            "rust/pm-halide-worker/halide/generator/graph/hlfreq.h",
            "rust/pm-halide-worker/halide/generator/tone_color.cpp",
            &reference_fixture::name("ml/qa/wgpu-phase2/portrait/correction/portrait_correction_reference"),
        ] {
            assert!(
                manifest.contains(&sha(&root.join(source))),
                "native source/provider changed: {source}"
            );
        }
        let cases = String::from_utf8(checked(&dir, "cases.tsv", &manifest)).unwrap();
        let source8 = checked(&dir, "source.rgb8", &manifest);
        let mut rows = Vec::new();
        let mut all = true;
        let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
        let pixel_count = u64::from(w) * u64::from(h);
        pool.reserve_staging(u64::from((w * 16).div_ceil(256) * 256) * u64::from(h))
            .unwrap();
        let mut peak = pool.allocated_bytes();
        for precision in [SourcePrecision::LinearRgba16, SourcePrecision::LinearRgba32] {
            let format = precision.format();
            let bpp = if format == wgpu::TextureFormat::Rgba16Float {
                8
            } else {
                16
            };
            let input = texture(&ctx.device, w, h, format);
            let source = checked(
                &dir,
                if bpp == 8 { "source.f16" } else { "source.f32" },
                &manifest,
            );
            upload(&ctx, &input, &source, bpp);
            let original = floats(&source, format);
            let face = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Unorm);
            let coords = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
            let lookup = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Uint);
            for output_format in [
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Rgba32Float,
            ] {
                let output = texture(&ctx.device, w, h, output_format);
                let out_bpp = if output_format == wgpu::TextureFormat::Rgba16Float {
                    8
                } else {
                    16
                };
                pool.reserve_sidecars(pixel_count * (u64::from(bpp + out_bpp) + 24))
                    .unwrap();
                for (case, line) in cases.lines().enumerate() {
                    let values: Vec<_> = line.split_whitespace().collect();
                    let name = values[0];
                    let p = controls(values[1].parse().unwrap(), values[2].parse().unwrap());
                    let epoch = key(w, h, case as u64);
                    let raw = checked(&dir, &format!("{name}.face.rgba8"), &manifest);
                    let occupancy = checked(&dir, &format!("{name}.lookup.rgba8"), &manifest);
                    let field = checked(&dir, &format!("{name}.coords.f32"), &manifest);
                    upload(&ctx, &face, &raw, 4);
                    upload(&ctx, &lookup, &occupancy, 4);
                    upload(&ctx, &coords, &field, 16);
                    let coverage = if name == "empty" {
                        MaskCoverage::Empty
                    } else {
                        MaskCoverage::Present
                    };
                    let plan = CorrectionPlan::linear(w, h, &p, coverage).unwrap();
                    pool.reserve_pipeline_assets(plan.uniform_bytes()).unwrap();
                    let owned: Vec<_> = plan
                        .allocation_keys()
                        .iter()
                        .map(|k| pool.acquire(&ctx.device, *k).unwrap())
                        .collect();
                    peak = peak.max(pool.allocated_bytes());
                    let resources = CorrectionResources {
                        images: owned.iter().map(|t| &t.texture).collect(),
                        key: epoch,
                    };
                    let inputs = CorrectionInputs {
                        beauty: BeautyInputs {
                            face_mask: Some(&face),
                            source_fields: Some(&coords),
                            coverage,
                            mask_revision: epoch.mask_revision,
                            geometry_revision: epoch.geometry_revision,
                            canvas: [w, h],
                            tile_origin: [0, 0],
                        },
                        source_precision: precision,
                        key: epoch,
                        inpaint: Some(InpaintProtection {
                            occupancy: &lookup,
                            key: epoch,
                        }),
                    };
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
                    let (data, actual_format) = if dispatch == BeautyDispatch::Bypassed {
                        assert!(plan.is_identity());
                        ctx.queue.submit(Some(encoder.finish()));
                        (source.clone(), format)
                    } else {
                        assert_eq!(
                            dispatch,
                            BeautyDispatch::Encoded {
                                dispatches: plan.dispatch_count()
                            }
                        );
                        (read(&ctx, encoder, &output), output_format)
                    };
                    let result = floats(&data, actual_format);
                    for (observed, source_pixel) in
                        result.chunks_exact(4).zip(original.chunks_exact(4))
                    {
                        let alpha = if actual_format == wgpu::TextureFormat::Rgba16Float {
                            half::f16::from_f32(source_pixel[3]).to_f32()
                        } else {
                            source_pixel[3]
                        };
                        assert_eq!(
                            observed[3].to_bits(),
                            alpha.to_bits(),
                            "alpha precision {directory} {name}"
                        );
                    }
                    let mut expected = checked(&dir, &reference_fixture::name(&format!("{name}.reference.rgb8")), &manifest);
                    for (pixel, source_pixel) in original.chunks_exact(4).enumerate() {
                        for c in 0..3 {
                            if source_pixel[c] > 1. {
                                let v = decode(expected[pixel * 3 + c]) + (source_pixel[c] - 1.);
                                expected[pixel * 3 + c] =
                                    encode(if actual_format == wgpu::TextureFormat::Rgba16Float {
                                        half::f16::from_f32(v).to_f32()
                                    } else {
                                        v
                                    });
                            }
                        }
                    }
                    let actual = encoded(&data, actual_format);
                    let (max, psnr) = metrics(&actual, &expected);
                    let mode = format!("{precision:?}-to-{output_format:?}");
                    let gate = if plan.is_identity() { 65. } else { 52. };
                    all &= max <= 1 && psnr >= gate;
                    rows.push(row(name, &mode, max, psnr, &plan));
                    eprintln!("correction {directory} {mode} {name}: max={max} psnr={psnr:.4}");
                    ppm(&dir.join(format!("{name}.{mode}.gpu.ppm")), &actual, w, h);
                    fs::write(dir.join(format!("{name}.{mode}.gpu.linear")), &data).unwrap();
                    if !plan.is_identity() {
                        let byte_output = read(
                            &ctx,
                            ctx.device.create_command_encoder(&Default::default()),
                            resources.get(
                                &plan,
                                if p.is_identity() {
                                    CorrectionImage::Source
                                } else {
                                    CorrectionImage::Corrected
                                },
                            ),
                        );
                        for (id, label) in [
                            (CorrectionImage::Fine, "u6_pb_fine_sv.u8"),
                            (CorrectionImage::Coarse, "u6_pb_coarse_sv.u8"),
                            (CorrectionImage::Masks, "native-mask.rgba8"),
                        ] {
                            if p.is_identity() && id != CorrectionImage::Masks {
                                continue;
                            }
                            let bytes = read(
                                &ctx,
                                ctx.device.create_command_encoder(&Default::default()),
                                resources.get(&plan, id),
                            );
                            let native = checked(&dir, &format!("{name}.{label}"), &manifest);
                            let ours = if id == CorrectionImage::Masks {
                                bytes
                            } else {
                                rgb(&bytes)
                            };
                            assert_eq!(
                                ours, native,
                                "native preparation {directory} {name} {id:?}"
                            );
                        }
                        // Validate the single HDR restore against the GPU's byte result,
                        // independently of the reference's allowed one-byte math delta.
                        let native_mask =
                            checked(&dir, &format!("{name}.native-mask.rgba8"), &manifest);
                        for (pixel, source_pixel) in original.chunks_exact(4).enumerate() {
                            let m = &native_mask[pixel * 4..pixel * 4 + 4];
                            let covered = m[0] > 0
                                || m[1] > 0
                                || (p.degrees[1] > 0. && m[2] > 0)
                                || name == "mask-one";
                            if !covered {
                                continue;
                            }
                            for c in 0..3 {
                                if source_pixel[c] < 0. && p.is_identity() {
                                    assert_eq!(
                                        result[pixel * 4 + c],
                                        0.,
                                        "native covered negative channel {directory}/{name}"
                                    );
                                }
                                if source_pixel[c] > 1. {
                                    let v =
                                        decode(byte_output[pixel * 4 + c]) + (source_pixel[c] - 1.);
                                    let observed = result[pixel * 4 + c];
                                    if actual_format == wgpu::TextureFormat::Rgba16Float {
                                        assert_eq!(
                                            half::f16::from_f32(v).to_bits(),
                                            half::f16::from_f32(observed).to_bits(),
                                            "F16 HDR once {directory}/{name}"
                                        );
                                    } else {
                                        assert!(
                                            observed.to_bits().abs_diff(v.to_bits()) <= 2,
                                            "F32 HDR once {directory}/{name}: {observed} {v}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    drop(resources);
                    for image in owned {
                        pool.recycle(image);
                    }
                    assert!(pool.allocated_bytes() <= DEFAULT_TEXTURE_BUDGET);
                }
            }
        }
        // Direct factory byte-state API uses the actual native original references.
        let source = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Uint);
        upload(&ctx, &source, &rgba(&source8), 4);
        let fine = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Uint);
        let coarse = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Uint);
        let masks = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Uint);
        let output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba8Uint);
        pool.reserve_sidecars(pixel_count * 20).unwrap();
        for (case, line) in cases.lines().enumerate() {
            let values: Vec<_> = line.split_whitespace().collect();
            let name = values[0];
            let p = controls(values[1].parse().unwrap(), values[2].parse().unwrap());
            let epoch = key(w, h, case as u64);
            for (t, label) in [(&fine, "u6_pb_fine_sv.u8"), (&coarse, "u6_pb_coarse_sv.u8")] {
                upload(
                    &ctx,
                    t,
                    &rgba(&checked(&dir, &format!("{name}.{label}"), &manifest)),
                    4,
                );
            }
            upload(
                &ctx,
                &masks,
                &checked(&dir, &format!("{name}.native-mask.rgba8"), &manifest),
                4,
            );
            let coverage = if name == "empty" {
                MaskCoverage::Empty
            } else {
                MaskCoverage::Present
            };
            let plan = CorrectionPlan::byte(w, h, &p, coverage).unwrap();
            pool.reserve_pipeline_assets(plan.uniform_bytes()).unwrap();
            let owned: Vec<_> = plan
                .allocation_keys()
                .iter()
                .map(|k| pool.acquire(&ctx.device, *k).unwrap())
                .collect();
            peak = peak.max(pool.allocated_bytes());
            let r = CorrectionResources {
                images: owned.iter().map(|t| &t.texture).collect(),
                key: epoch,
            };
            let state = CorrectionByteState {
                source: &source,
                fine: &fine,
                coarse: &coarse,
                masks: &masks,
                key: epoch,
            };
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            let dispatch = pass
                .encode_byte(
                    &ctx.device,
                    &mut encoder,
                    &state,
                    epoch,
                    &output,
                    &p,
                    coverage,
                    (!plan.is_identity()).then_some(&r),
                )
                .unwrap();
            let actual = if dispatch == BeautyDispatch::Bypassed {
                ctx.queue.submit(Some(encoder.finish()));
                source8.clone()
            } else {
                rgb(&read(&ctx, encoder, &output))
            };
            let expected = checked(&dir, &format!("{name}.u6_pb_pouch.u8"), &manifest);
            assert_eq!(
                expected,
                checked(&dir, &reference_fixture::name(&format!("{name}.reference.rgb8")), &manifest),
                "leaf must match full native graph with other controls inactive"
            );
            let (max, psnr) = metrics(&actual, &expected);
            let gate = if plan.is_identity() { 65. } else { 52. };
            all &= max <= 1 && psnr >= gate;
            rows.push(row(name, "byte", max, psnr, &plan));
            eprintln!("correction {directory} byte {name}: max={max} psnr={psnr:.4}");
            ppm(&dir.join(format!("{name}.byte.gpu.ppm")), &actual, w, h);
            drop(r);
            for image in owned {
                pool.recycle(image);
            }
        }
        assert!(pool.reuse_count() > 0);
        ctx.check().unwrap();
        fs::write(dir.join("report.json"),format!("{{\"scope\":\"correction leaf only; real production JIT, public formal imports\",\"reference\":{manifest},\"gpu_name\":{:?},\"gpu_backend\":{:?},\"gpu_type\":{:?},\"pool_peak_bytes\":{},\"cases\":[{}]}}",ctx.identity.name,ctx.identity.backend,ctx.identity.device_type,peak,rows.join(","))).unwrap();
        assert!(all, "correction Max1/52/neutral65 gate failed: {directory}");
    }
}
