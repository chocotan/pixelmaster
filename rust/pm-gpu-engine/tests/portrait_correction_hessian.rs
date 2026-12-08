//! Strict native intermediate regression for the original correction prefix.
#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
#[allow(dead_code)]
#[path = "portrait_correction/support.rs"]
mod support;
use pm_gpu_engine::{
    passes::portrait_beauty::{
        correction::*, moisture::SourcePrecision, resource_plan::MaskCoverage, BeautyInputs,
    },
    GpuContext,
};
use std::{fs, path::Path};
use support::*;
#[test]
#[ignore = "physical GPU + saved ml/tools/generate_hessian_exact_native.py actual production JIT"]
fn actual_native_hessian_and_correction_checkpoints_are_exact() {
    let ctx = GpuContext::new().unwrap();
    assert_ne!(ctx.identity.device_type, "Cpu");
    let pass = CorrectionPass::new(&ctx.device).unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("ml/qa/wgpu-phase2/portrait/hessian-exact");
    let manifest = fs::read_to_string(dir.join("native-manifest.json")).unwrap();
    for path in [
        "ml/tools/hessian_exact_native.cpp",
        "ml/tools/generate_hessian_exact_native.py",
        &reference_fixture::name("local-provider/portrait_correction_reference"),
        "rust/pm-halide-worker/halide/generator/graph/portrait.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_smooth.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_postprocess.h",
        "rust/pm-halide-worker/halide/generator/graph/hlfreq.h",
        "ml/qa/wgpu-phase2/portrait/hessian-exact/hessian_exact_native",
    ] {
        assert!(
            manifest.contains(&sha(&root.join(path))),
            "stale native source/provider {path}"
        );
    }
    let mut failures = Vec::new();
    let mut report = Vec::new();
    for (label, w, h) in [("photo", 127, 67), ("raw-photo", 83, 113)] {
        let out = dir.join(label);
        let input = |file: &str, format, bpp| {
            let t = texture(&ctx.device, w, h, format);
            upload(&ctx, &t, &checked(&out, file, &manifest), bpp);
            t
        };
        let source = input("source32.f32", wgpu::TextureFormat::Rgba32Float, 16);
        let mask = input("face.u8", wgpu::TextureFormat::Rgba8Unorm, 4);
        let fields = input("fields.f32", wgpu::TextureFormat::Rgba32Float, 16);
        let lookup = input("lookup.u8", wgpu::TextureFormat::Rgba8Uint, 4);
        let output = texture(&ctx.device, w, h, wgpu::TextureFormat::Rgba32Float);
        let key = CorrectionKey {
            source_id: 1,
            source_revision: 1,
            mask_revision: 1,
            geometry_revision: 0,
            repair_revision: 1,
            canvas: [w, h],
        };
        let p = CorrectionParams {
            degrees: [83., 57., 0., 0.],
        };
        let plan = CorrectionPlan::linear(w, h, &p, MaskCoverage::Present).unwrap();
        let images: Vec<_> = plan
            .allocation_keys()
            .iter()
            .map(|k| texture(&ctx.device, w, h, k.format))
            .collect();
        let resources = CorrectionResources {
            images: images.iter().collect(),
            key,
        };
        let inputs = CorrectionInputs {
            beauty: BeautyInputs {
                face_mask: Some(&mask),
                source_fields: Some(&fields),
                coverage: MaskCoverage::Present,
                mask_revision: 1,
                geometry_revision: 0,
                canvas: [w, h],
                tile_origin: [0, 0],
            },
            source_precision: SourcePrecision::LinearRgba32,
            key,
            inpaint: Some(InpaintProtection {
                occupancy: &lookup,
                key,
            }),
        };
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode(
            &ctx.device,
            &mut encoder,
            &source,
            &output,
            &p,
            &inputs,
            Some(&resources),
        )
        .unwrap();
        ctx.queue.submit(Some(encoder.finish()));
        for (image, file, channels) in [
            (CorrectionImage::Source, "source32.rgb8", 3),
            (CorrectionImage::Masks, "native-mask.rgba8", 4),
            (CorrectionImage::Fine, "u6_pb_fine_sv.native.rgb8", 3),
            (CorrectionImage::Coarse, "u6_pb_coarse_sv.native.rgb8", 3),
            (CorrectionImage::Hessian, "u6_pb_hessian.native.rgb8", 2),
            (CorrectionImage::Blemish, "u6_pb_blemish.native.rgb8", 3),
            (CorrectionImage::PouchBox, "u6_pb_pouch_box.native.rgb8", 3),
            (CorrectionImage::Corrected, "u6_pb_pouch.native.rgb8", 3),
        ] {
            let raw = read(
                &ctx,
                ctx.device.create_command_encoder(&Default::default()),
                resources.get(&plan, image),
            );
            fs::write(out.join(format!("{image:?}.gpu.rgba8")), &raw).unwrap();
            let actual: Vec<_> = raw
                .chunks_exact(4)
                .flat_map(|v| v[..channels].iter().copied())
                .collect();
            let native = checked(&out, file, &manifest);
            let (max, psnr) = metrics(&actual, &native);
            let changed = actual.iter().zip(&native).filter(|(a, b)| a != b).count();
            eprintln!("exact {label} {image:?}: Max={max} changed={changed} PSNR={psnr}");
            report.push(format!("{{\"source\":\"{label}\",\"checkpoint\":\"{image:?}\",\"max_delta\":{max},\"changed\":{changed},\"byte_exact\":{}}}",changed==0));
            if changed != 0 {
                failures.push(format!("{label}/{image:?}: Max{max}, changed {changed}"));
            }
        }
    }
    ctx.check().unwrap();
    fs::write(
        dir.join("checkpoint-report.json"),
        format!(
            "{{\"gpu\":{:?},\"shader_sha256\":{:?},\"cases\":[{}]}}\n",
            ctx.identity.name,
            sha(&root.join("rust/pm-gpu-engine/src/shaders/s3_correction.wgsl")),
            report.join(",\n")
        ),
    )
    .unwrap();
    assert!(
        failures.is_empty(),
        "Native intermediate byte-exact gate: {}",
        failures.join(", ")
    );
}
