//! Differential oracle is the unchanged production image/BodyParser caller.
use super::super::*;
use crate::owned_executor::{
    large_support as s, testing, OwnedPreparedAiInput, OwnedTensorBundle, TensorValues,
};
use anyhow::ensure;
use pm_gpu_engine::{aux::ai_region::*, GpuContext};
use pm_render_contract::{
    ElementType, MappingDescriptor, MappingRole, TensorDirection, TensorModel,
};
use serde_json::json;
use wgpu::util::DeviceExt;

fn descriptor(w: u32, h: u32) -> MappingDescriptor {
    MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, w, h, 4, 7, 3).unwrap()
}
fn upload(ctx: &GpuContext, data: &[u8]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("native Body caller crop"),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
}
fn rgb_input(image: &RgbImage) -> Vec<f32> {
    let resized = image::imageops::resize(
        image,
        INPUT_W,
        INPUT_H,
        image::imageops::FilterType::Triangle,
    );
    let mut values = vec![0.0; 3 * (INPUT_W * INPUT_H) as usize];
    for (x, y, p) in resized.enumerate_pixels() {
        for c in 0..3 {
            values[c * (INPUT_W * INPUT_H) as usize + (y * INPUT_W + x) as usize] =
                (p[c] as f32 / 255.0 - MEAN[c]) / STD[c];
        }
    }
    values
}
fn rgba(image: &RgbImage) -> Vec<u8> {
    image
        .pixels()
        .enumerate()
        .flat_map(|(i, p)| [p[0], p[1], p[2], (i % 256) as u8])
        .collect()
}
fn source() -> Result<RgbImage> {
    let path = std::env::var_os("PM_BODY_NATIVE_SOURCE").context("local source photo required")?;
    Ok(image::open(path)?.into_rgb8())
}
fn prepare(
    ctx: &GpuContext,
    pass: &AiRegionPass,
    image: &RgbImage,
) -> Result<OwnedPreparedAiInput> {
    let t = testing::transaction(TensorModel::BodyParser);
    let plan = PreparePlan::new(
        t.clone(),
        descriptor(image.width(), image.height()),
        Sampling::Letterbox,
    )?;
    let buffer = upload(ctx, &rgba(image));
    ensure!(
        pass.prepare(
            &ctx.device,
            &ctx.queue,
            &plan,
            &buffer,
            None,
            plan.resource_plan().total_bytes - 1
        )
        .is_err(),
        "budget check lost"
    );
    let gpu = pass.prepare(
        &ctx.device,
        &ctx.queue,
        &plan,
        &buffer,
        None,
        plan.resource_plan().total_bytes,
    )?;
    ensure!(
        gpu.readback_aot_prototype(&ctx.device, &ctx.queue, plan.resource_plan().host_bytes)
            .is_err(),
        "production became prototype"
    );
    let bundle = gpu.readback(&ctx.device, &ctx.queue, plan.resource_plan().host_bytes)?;
    ensure!(
        bundle.nchw(0)?.0 == [1, 3, 1024, 768],
        "height/width swapped"
    );
    Ok(OwnedPreparedAiInput {
        transaction: t,
        bundle,
    })
}
fn postprocess(
    ctx: &GpuContext,
    pass: &AiRegionPass,
    image: &RgbImage,
    crop: &PersonCrop,
    label: &str,
) -> Result<()> {
    let (w, h) = image.dimensions();
    let mut t = testing::transaction(TensorModel::BodyParser);
    t.transform.output_width = w;
    t.transform.output_height = h;
    let output = OwnedTensorBundle::pack(
        &t,
        TensorDirection::Output,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 29, crop.out_height, crop.out_width],
            values: crop.logits.clone(),
        }],
    )?;
    let plan = PostprocessPlan::new(t.clone(), &output)?;
    let original = upload(ctx, &rgba(image));
    let bridge = HostTensorBridge::new(SourceEpoch {
        source_id: 7,
        source_revision: 3,
        source_analysis_revision: 5,
    })?;
    let ticket = bridge.begin(t.clone())?;
    for bad in [
        descriptor(w + 1, h),
        {
            let mut d = descriptor(w, h);
            d.revision += 1;
            d
        },
        {
            let mut d = descriptor(w, h);
            d.source_id += 1;
            d
        },
    ] {
        ensure!(
            pass.postprocess(
                &ctx.device,
                &ctx.queue,
                &plan,
                &output,
                Some((&original, bad)),
                None,
                plan.resource_plan().total_bytes
            )
            .is_err(),
            "bad colour domain accepted"
        );
    }
    ensure!(
        pass.postprocess(
            &ctx.device,
            &ctx.queue,
            &plan,
            &output,
            None,
            None,
            plan.resource_plan().total_bytes
        )
        .is_err(),
        "missing source accepted"
    );
    ensure!(
        pass.postprocess(
            &ctx.device,
            &ctx.queue,
            &plan,
            &output,
            Some((&original, descriptor(w, h))),
            None,
            plan.resource_plan().total_bytes - 1
        )
        .is_err(),
        "post budget lost"
    );
    let artifact = bridge.postprocess(
        pass,
        &ctx.device,
        &ctx.queue,
        &ticket,
        &plan,
        &output,
        Some((&original, descriptor(w, h))),
        None,
        plan.resource_plan().total_bytes,
    )?;
    let OwnedArtifactPayload::Pixels {
        descriptor: d,
        bytes,
    } = &artifact.payload
    else {
        anyhow::bail!("Body mask missing")
    };
    ensure!(
        [d.width, d.height, d.channels as u32] == [w, h, 1],
        "post mask extent/domain changed"
    );
    let mut bank = vec![0; (w * h) as usize * LOCAL_TONE_CHANNELS];
    let mut compat = vec![0; (w * h) as usize * 4];
    compose_crop(&mut bank, &mut compat, 0, w, h, crop, Some(image));
    let expected: Vec<u8> = compat.chunks_exact(4).map(|p| p[0]).collect();
    let maximum = bytes
        .iter()
        .zip(&expected)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    ensure!(
        maximum == 0,
        "{label} production mask mismatch max={maximum}"
    );
    std::fs::write(testing::qa().join(format!("{label}.mask.gpu.u8")), bytes)?;
    std::fs::write(
        testing::qa().join(format!("{label}.mask.reference.u8")),
        &expected,
    )?;
    std::fs::write(
        testing::qa().join(format!("{label}.crop.rgba")),
        rgba(image),
    )?;
    s::write_json(
        &format!("{label}-mask"),
        &json!({"width":w,"height":h,"max_abs":maximum,"shape":[1,29,256,192],"reference":"unchanged BodyParser compose_crop: bilinear +1.5, real skin labels, feather, source gamma RGB chroma gate","descriptor":d,"transaction":t}),
    )?;
    bridge.replace_source(SourceEpoch {
        source_id: 9,
        source_revision: 1,
        source_analysis_revision: 1,
    })?;
    ensure!(
        bridge.commit(&ticket, artifact).is_err(),
        "stale commit accepted"
    );
    ctx.check()?;
    Ok(())
}
#[test]
#[ignore = "physical GPU + source photo; run ml/tools/verify_body_native_contract.py"]
fn body_native_gpu_triangle_and_masks() -> Result<()> {
    let ctx = GpuContext::new()?;
    let pass = AiRegionPass::new(&ctx.device);
    let photo = source()?;
    let mut records = Vec::new();
    for (i, (w, h)) in [(31, 19), (7, 37), (1, 1), (768, 1024), (1153, 1537)]
        .into_iter()
        .enumerate()
    {
        let image = RgbImage::from_fn(w, h, |x, y| {
            image::Rgb([
                (x * 17 + y * 13) as u8,
                (x * 53 + y * 7) as u8,
                (x * 3 + y * 71) as u8,
            ])
        });
        let prepared = prepare(&ctx, &pass, &image)?;
        let expected = rgb_input(&image);
        let max = prepared
            .bundle
            .values()
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if max > 0.000001 {
            let mismatches: Vec<_> = prepared
                .bundle
                .values()
                .iter()
                .zip(&expected)
                .enumerate()
                .filter(|(_, (a, b))| (*a - *b).abs() > 0.000001)
                .take(20)
                .map(|(i, (a, b))| json!({"i":i,"gpu":a,"reference":b}))
                .collect();
            s::write_json(
                &format!("triangle-{i}-failure"),
                &json!({"width":w,"height":h,"samples":mismatches}),
            )?;
        }
        ensure!(max <= 0.000001, "Triangle case {i} {w}x{h}: max={max}");
        records.push(json!({"width":w,"height":h,"max_abs":max,"gate":0.000001}));
    }
    // A real crop selected by the existing production aspect/margin function.
    let rect = person_rect(
        [0.0, 0.0, photo.width() as f32, photo.height() as f32],
        photo.width(),
        photo.height(),
    );
    let image = image::imageops::crop_imm(
        &photo,
        rect[0],
        rect[1],
        rect[2] - rect[0],
        rect[3] - rect[1],
    )
    .to_image();
    let prepared = prepare(&ctx, &pass, &image)?;
    let expected = rgb_input(&image);
    let max = prepared
        .bundle
        .values()
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    ensure!(max <= 0.000001, "real Triangle max={max}");
    std::fs::write(
        testing::qa().join("photo.prepare.gpu.f32"),
        s::bytes(prepared.bundle.values()),
    )?;
    std::fs::write(
        testing::qa().join("photo.prepare.reference.f32"),
        s::bytes(&expected),
    )?;
    std::fs::write(testing::qa().join("photo.source.rgba"), rgba(&image))?;
    s::write_json(
        "gpu-native-prepare-v2",
        &json!({"adapter":ctx.identity,"cases":records,"photo":{"rect":rect,"width":image.width(),"height":image.height(),"max_abs":max},"gate":0.000001,"reference":"unchanged parse_crop image::Triangle RGB ImageNet; no CPU production fallback"}),
    )?;
    // Synthetic logits force different real skin labels, interpolation ties and every border.
    for (i, (w, h)) in [(37, 29), (192, 256), (683, 421)].into_iter().enumerate() {
        let plane = 192 * 256;
        let classes: Vec<u8> = (0..plane)
            .map(|i| ((i % 192 / 11 + i / 192 / 13) % 29) as u8)
            .collect();
        let mut logits = vec![-2.0; 29 * plane];
        for (p, c) in classes.iter().enumerate() {
            logits[*c as usize * plane + p] = 3.0 + (p % 7) as f32 * 0.125;
        }
        let crop = PersonCrop {
            rect: [0, 0, w, h],
            classes,
            logits,
            out_width: 192,
            out_height: 256,
        };
        let image = image::imageops::resize(&photo, w, h, image::imageops::FilterType::Triangle);
        postprocess(&ctx, &pass, &image, &crop, &format!("synthetic-native-{i}"))?;
    }
    Ok(())
}
#[test]
#[ignore = "actual ConvNeXt29 physical GPU/CPU ORT; run ml/tools/verify_body_native_contract.py"]
fn body_native_gpu_actual_owned_prepared_direct_and_parse_crop() -> Result<()> {
    let ctx = GpuContext::new()?;
    let pass = AiRegionPass::new(&ctx.device);
    let photo = source()?;
    let rect = person_rect(
        [0.0, 0.0, photo.width() as f32, photo.height() as f32],
        photo.width(),
        photo.height(),
    );
    let image = image::imageops::crop_imm(
        &photo,
        rect[0],
        rect[1],
        rect[2] - rect[0],
        rect[3] - rect[1],
    )
    .to_image();
    let prepared = prepare(&ctx, &pass, &image)?;
    let output = s::compare(
        "actual-BodyParser-gpu-v2",
        "body_parsing_convnext29.onnx",
        prepared,
        BodyParser::new,
    )?;
    let mut parser = BodyParser::new(&s::path("body_parsing_convnext29.onnx")?)?;
    let crop = parser.parse_crop(
        &photo,
        [0.0, 0.0, photo.width() as f32, photo.height() as f32],
    )?;
    ensure!(crop.rect == rect, "person crop changed");
    let native_values = rgb_input(&image);
    // ORT all-output exactness above uses the same GPU tensor; compare product separately.
    let max = output
        .values()
        .iter()
        .zip(&crop.logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    s::write_json(
        "actual-gpu-vs-parse-crop-v2",
        &json!({"rect":rect,"max_abs":max,"product_reference_input_sha256":s::hash(&native_values),"gpu_three_way_all_tensor_bit_exact":true,"product_output_sha256":s::hash(&crop.logits)}),
    )?;
    let plane = (crop.out_width * crop.out_height) as usize;
    let owned_classes = (0..plane)
        .map(|p| {
            (0..29).fold(0usize, |best, c| {
                if output.values()[c * plane + p] > output.values()[best * plane + p] {
                    c
                } else {
                    best
                }
            }) as u8
        })
        .collect();
    let actual_crop = PersonCrop {
        rect: [0, 0, image.width(), image.height()],
        classes: owned_classes,
        logits: output.values().to_vec(),
        out_width: crop.out_width,
        out_height: crop.out_height,
    };
    postprocess(&ctx, &pass, &image, &actual_crop, "actual-native-photo")?;
    Ok(())
}
