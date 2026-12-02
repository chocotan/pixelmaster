//! Opt-in real worker/model smoke. No photo or weights are checked into the repo.
use pm_ai::{
    denoise::RawNindDenoise,
    tensor_boundary::{seal_f32_outputs, F32TensorOutput, PreparedModelExecutor},
};
use pm_engine::{
    raw::BayerRaw, AdjustParams, DecodedImage, ExifInfo, HalideAiArtifactPayload, HalideClient,
    ProductHalideEngine, SourceEncoding,
};
use pm_render_contract::{
    AiDiscardReason, AiTransform, BayerMetadata, ElementType, MappingDescriptor, MappingRole,
    ReadOnlyTensorBundle, RenderExtent, RenderParameterBlock, RenderRegion, RevisionSnapshot,
    SealedMemfd, SidecarRevisions, SourceMetadata, TensorModel, AOT_PIPELINE_REVISION,
    RENDER_SCHEMA_REVISION,
};
use std::{path::PathBuf, sync::atomic::AtomicBool};

fn fixture(width: u32, height: u32) -> (BayerRaw, DecodedImage) {
    // Construct two test inputs; application Bayer packing/development stays in Halide.
    let mut seed = 17u32;
    let mut samples = Vec::new();
    let mut pixels = Vec::new();
    for _ in 0..width * height {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let value = 0.2 + ((seed >> 16) as f32 / 65535.0 - 0.5) * 0.16;
        samples.push(64 + (value * 4031.0) as u16);
        for v in [value, value, value, 1.0] {
            pixels.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
    }
    (
        BayerRaw {
            samples,
            width,
            height,
            raw_width: width,
            raw_height: height,
            left_margin: 0,
            top_margin: 0,
            raw_pitch: width * 2,
            filters: 0xb4b4b4b4,
            colors: 3,
            cdesc: *b"RGBG",
            cfa_channels: [[0, 1], [3, 2]],
            rggb_offsets: [[0, 0], [1, 0], [0, 1], [1, 1]],
            black: 64,
            channel_black: [0; 4],
            black_pattern_width: 0,
            black_pattern_height: 0,
            black_pattern: vec![],
            white_level: 4095,
            daylight_wb: [1.0; 4],
            camera_wb: [1.0; 4],
            rgb_cam: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            orientation: 0,
            make: "synthetic".into(),
            model: "bounded integer Bayer".into(),
        },
        DecodedImage {
            width,
            height,
            pixels_f16: pixels,
            encoding: SourceEncoding::LinearSrgb,
            as_shot_wb: None,
            format: "synthetic-original".into(),
            exif: ExifInfo::default(),
        },
    )
}

fn metadata(raw: &BayerRaw) -> BayerMetadata {
    BayerMetadata {
        cfa_channels: raw.cfa_channels,
        red_offset: raw.rggb_offsets[0],
        black: raw.black,
        channel_black: raw.channel_black,
        black_pattern_width: 0,
        black_pattern_height: 0,
        black_pattern: vec![],
        white_level: raw.white_level,
        daylight_wb: raw.daylight_wb,
        rgb_cam: raw.rgb_cam,
        orientation: raw.orientation as u8,
        crop: [0, 0, raw.width, raw.height],
    }
}

fn snapshot(id: u64) -> RevisionSnapshot {
    RevisionSnapshot {
        source_id: id,
        source_revision: 1,
        source_analysis_revision: 1,
        ai_revision: 0,
        geometry_revision: 0,
        curve_revision: 0,
        sidecars: SidecarRevisions::default(),
        schema_revision: RENDER_SCHEMA_REVISION,
        aot_revision: AOT_PIPELINE_REVISION,
        params_revision: 1,
        generation: 1,
    }
}

fn load(client: &mut HalideClient, image: &DecodedImage, id: u64) -> RevisionSnapshot {
    let s = snapshot(id);
    let d = MappingDescriptor::tight(
        MappingRole::Source,
        ElementType::F16,
        image.width,
        image.height,
        4,
        id,
        1,
    )
    .unwrap();
    client
        .load_source(
            SealedMemfd::create("rawnind-original", d, &image.pixels_f16).unwrap(),
            s,
            image.encoding,
            SourceMetadata::default(),
        )
        .unwrap();
    s
}

fn load_raw(client: &mut HalideClient, raw: &BayerRaw, id: u64) {
    let bytes: Vec<u8> = raw.samples.iter().flat_map(|v| v.to_ne_bytes()).collect();
    client
        .load_bayer(id, 1, raw.width, raw.height, &bytes, metadata(raw))
        .unwrap();
}

fn transform(raw: &BayerRaw, i: usize) -> AiTransform {
    let [x, y] = metadata(raw).tiles(raw.width, raw.height)[i];
    AiTransform {
        identity: i as u64 + 1,
        output_width: raw.width,
        output_height: raw.height,
        source_from_output: [1.0, 0.0, (x * 2) as f32, 0.0, 1.0, (y * 2) as f32],
    }
}

fn render(
    client: &mut HalideClient,
    s: &mut RevisionSnapshot,
    width: u32,
    height: u32,
    amount: f32,
    export: bool,
) -> Vec<u8> {
    s.generation += 1;
    s.params_revision += 1;
    let extent = RenderExtent::preview(width, height).unwrap();
    let mut params = RenderParameterBlock::default();
    params.set(1732, amount);
    let frame = if export {
        client.request_adjusted_export_region(
            *s,
            RenderRegion::export_tile(extent, 0, 0, width, height, 0).unwrap(),
            params,
        )
    } else {
        client.request_adjusted_frame(*s, extent, params)
    }
    .unwrap();
    frame.as_slice().to_vec()
}

fn noise_energy(bytes: &[u8], width: usize, height: usize) -> f64 {
    let mut sum = 0.0;
    for y in 8..height - 8 {
        for x in 8..width - 9 {
            for c in 0..3 {
                let a = bytes[(y * width + x) * 4 + c] as f64;
                let b = bytes[(y * width + x + 1) * 4 + c] as f64;
                sum += (a - b).powi(2);
            }
        }
    }
    sum / ((height - 16) * (width - 17) * 3) as f64
}

#[test]
#[ignore = "requires PM_HALIDE_WORKER, PM_RAWNIND_MODEL and ORT_DYLIB_PATH"]
fn real_onnx_bayer_pipeline_and_product_orchestration() {
    let worker =
        PathBuf::from(std::env::var_os("PM_HALIDE_WORKER").expect("PM_HALIDE_WORKER required"));
    let model = std::env::var("PM_RAWNIND_MODEL").expect("PM_RAWNIND_MODEL required");
    let mut executor = RawNindDenoise::new(&model).expect("manifest-verified actual RawNIND model");
    let (raw, original) = fixture(64, 64);
    let mut client = HalideClient::spawn(&worker).unwrap();
    let mut s = load(&mut client, &original, 1);
    let plain = render(&mut client, &mut s, 64, 64, 0.0, false);
    load_raw(&mut client, &raw, 1);

    let prepared = client
        .prepare_ai_input(TensorModel::RawNindBayer, 1, 1, 1, 1, transform(&raw, 0))
        .unwrap();
    assert_eq!(
        prepared.bundle.descriptor().slots[0].shape,
        [1, 4, 512, 512]
    );
    let first = f32::from_le_bytes(prepared.bundle.as_slice()[..4].try_into().unwrap());
    assert!(
        (first - (raw.samples[0] - 64) as f32 / 4031.0).abs() < 1e-6,
        "Halide black subtraction and packing"
    );
    let transaction = prepared.transaction.clone();
    let prediction = executor
        .execute_prepared(prepared)
        .expect("actual ONNX tile inference");
    let mapped = ReadOnlyTensorBundle::from_received(
        prediction.as_fd().try_clone_to_owned().unwrap(),
        prediction.descriptor().clone(),
    )
    .unwrap();
    let peak = mapped
        .as_slice()
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .fold(0.0f32, |a, v| {
            assert!(v.is_finite());
            a.max(v.abs())
        });
    assert!(peak > 65504.0, "the real model uses million-scale output; do not apply a half-float clamp before normalization");
    let artifact = client
        .postprocess_ai_output(transaction.clone(), prediction)
        .expect("Halide normalization, development and atomic install");
    let HalideAiArtifactPayload::Tensor(normalized) = artifact.payload else {
        panic!("expected normalized camera RGB");
    };
    assert!(normalized.as_slice().chunks_exact(4).all(|v| {
        let v = f32::from_le_bytes(v.try_into().unwrap());
        v.is_finite() && v.abs() < 10.0
    }));
    let zero = render(&mut client, &mut s, 64, 64, 0.0, false);
    assert_eq!(
        plain, zero,
        "amount zero must preserve the exact old pipeline"
    );
    let cleaned = render(&mut client, &mut s, 64, 64, 1.0, false);
    let exported = render(&mut client, &mut s, 64, 64, 1.0, true);
    assert!(
        cleaned
            .iter()
            .zip(&exported)
            .all(|(a, b)| a.abs_diff(*b) <= 2),
        "accepted cleaned base must feed preview and export"
    );
    let before = noise_energy(&plain, 64, 64);
    let after = noise_energy(&cleaned, 64, 64);
    eprintln!(
        "actual RawNIND peak={peak}, preview noise energy {before:.4} -> {after:.4}, ratio={:.4}",
        after / before
    );
    assert!(
        after < before * 0.6,
        "actual ONNX output must reduce synthetic noise"
    );

    // Cancellation must reject a late output and retain the already accepted base.
    let prepared = client
        .prepare_ai_input(TensorModel::RawNindBayer, 1, 2, 2, 2, transform(&raw, 0))
        .unwrap();
    let cancelled = prepared.transaction;
    client
        .cancel_ai_transaction(cancelled.clone(), AiDiscardReason::Cancelled)
        .unwrap();
    let fake = vec![200000.0f32; 3 * 1024 * 1024];
    let output = |t: &pm_render_contract::AiTransaction| {
        seal_f32_outputs(
            "late-rawnind",
            t.source_id,
            t.source_revision,
            t.tensor_revision,
            &[F32TensorOutput {
                model: TensorModel::RawNindBayer,
                request_id: t.request_id,
                slot: 0,
                shape: &[1, 3, 1024, 1024],
                values: &fake,
            }],
        )
        .unwrap()
    };
    assert!(client
        .postprocess_ai_output(cancelled.clone(), output(&cancelled))
        .is_err());
    assert_eq!(cleaned, render(&mut client, &mut s, 64, 64, 1.0, false));
    assert!(
        client
            .postprocess_ai_output(transaction.clone(), output(&transaction))
            .is_err(),
        "completed output cannot be replayed"
    );
    let stale = client
        .prepare_ai_input(TensorModel::RawNindBayer, 1, 3, 3, 3, transform(&raw, 0))
        .unwrap()
        .transaction;
    s = load(&mut client, &original, 2);
    assert!(
        client
            .postprocess_ai_output(stale.clone(), output(&stale))
            .is_err(),
        "source replacement rejects late output"
    );
    assert!(client
        .load_bayer(1, 1, 64, 64, &vec![0; 64 * 64 * 2], metadata(&raw))
        .is_err());
    assert_eq!(plain, render(&mut client, &mut s, 64, 64, 0.0, false));
    drop(client);

    // Exercise the product entry point and complete-job orchestrator against the same ONNX session.
    let product = ProductHalideEngine::spawn(&worker).unwrap();
    product.load_source(&original).unwrap();
    let product_plain = product
        .render_rgba(64, 64, &AdjustParams::default())
        .unwrap()
        .rgba;
    let (id, revision) = product.source_identity().unwrap();
    executor
        .run_bayer_job(
            &product,
            id,
            revision,
            &raw,
            [0, 0, 64, 64],
            &AtomicBool::new(false),
        )
        .unwrap();
    let frame = product
        .render_rgba(64, 64, &AdjustParams::default())
        .unwrap();
    assert_eq!(frame.rgba, product_plain);
    assert_eq!(
        product.export_rgba(&AdjustParams::default()).unwrap().rgba,
        product_plain
    );
    assert!(executor
        .run_bayer_job(
            &product,
            id,
            revision,
            &raw,
            [0, 0, 64, 64],
            &AtomicBool::new(true)
        )
        .is_err());
    product.load_source(&original).unwrap();
    assert!(product
        .load_bayer(id, revision, &raw, [0, 0, 64, 64])
        .is_err());
}

#[test]
#[ignore = "requires PM_HALIDE_WORKER"]
fn grid_order_atomic_publication_and_oriented_crop() {
    let worker =
        PathBuf::from(std::env::var_os("PM_HALIDE_WORKER").expect("PM_HALIDE_WORKER required"));
    let (raw, original) = fixture(1088, 64);
    assert_eq!(
        metadata(&raw).tiles(raw.width, raw.height),
        [[0, 0], [32, 0]]
    );
    let mut client = HalideClient::spawn(&worker).unwrap();
    let mut s = load(&mut client, &original, 1);
    load_raw(&mut client, &raw, 1);
    assert!(
        client
            .prepare_ai_input(TensorModel::RawNindBayer, 1, 1, 1, 1, transform(&raw, 1))
            .is_err(),
        "a job cannot start in the middle of the grid"
    );
    let finish = |client: &mut HalideClient, tile: usize, revision: u64, value: f32| {
        let prepared = client
            .prepare_ai_input(
                TensorModel::RawNindBayer,
                1,
                revision,
                revision,
                revision,
                transform(&raw, tile),
            )
            .unwrap();
        let t = prepared.transaction;
        let values = vec![value; 3 * 1024 * 1024];
        let output = seal_f32_outputs(
            "grid-rawnind",
            t.source_id,
            t.source_revision,
            t.tensor_revision,
            &[F32TensorOutput {
                model: TensorModel::RawNindBayer,
                request_id: t.request_id,
                slot: 0,
                shape: &[1, 3, 1024, 1024],
                values: &values,
            }],
        )
        .unwrap();
        client.postprocess_ai_output(t, output).unwrap();
    };
    finish(&mut client, 0, 2, 120000.0);
    finish(&mut client, 1, 2, 120000.0);
    let accepted = render(&mut client, &mut s, 1088, 64, 1.0, false);
    finish(&mut client, 0, 3, 220000.0);
    assert_eq!(
        accepted,
        render(&mut client, &mut s, 1088, 64, 1.0, false),
        "partial job must preserve the previously accepted base"
    );
    let in_flight = client
        .prepare_ai_input(TensorModel::RawNindBayer, 1, 3, 3, 3, transform(&raw, 1))
        .unwrap()
        .transaction;
    client
        .cancel_ai_transaction(in_flight, AiDiscardReason::Cancelled)
        .unwrap();
    assert_eq!(
        accepted,
        render(&mut client, &mut s, 1088, 64, 1.0, false),
        "cancel discards the entire partial accumulation"
    );
    finish(&mut client, 0, 4, 220000.0);
    finish(&mut client, 1, 4, 220000.0);
    let replacement = render(&mut client, &mut s, 1088, 64, 1.0, false);
    assert_ne!(accepted, replacement);
    let export = render(&mut client, &mut s, 1088, 64, 1.0, true);
    assert!(replacement
        .iter()
        .zip(&export)
        .all(|(a, b)| a.abs_diff(*b) <= 2));
    for y in 8..56 {
        for x in 8..1080 {
            assert!(
                replacement[(y * 1088 + x) * 4].abs_diff(replacement[(y * 1088 + 8) * 4]) <= 1,
                "overlap accumulation must not leave seams or stale pixels"
            );
        }
    }

    // A rectangular active sensor is transposed/flipped, then cropped in oriented coordinates.
    let (mut raw, _) = fixture(64, 48);
    raw.orientation = 6;
    let (_, mut original) = fixture(32, 40);
    original.pixels_f16 = [
        half::f16::from_f32(0.2),
        half::f16::from_f32(0.2),
        half::f16::from_f32(0.2),
        half::f16::ONE,
    ]
    .into_iter()
    .flat_map(|v| v.to_le_bytes())
    .collect::<Vec<_>>()
    .repeat(32 * 40);
    s = load(&mut client, &original, 2);
    let mut m = metadata(&raw);
    m.crop = [8, 12, 32, 40];
    let bytes: Vec<u8> = raw.samples.iter().flat_map(|v| v.to_ne_bytes()).collect();
    client.load_bayer(2, 1, 64, 48, &bytes, m).unwrap();
    let t = client
        .prepare_ai_input(TensorModel::RawNindBayer, 1, 5, 5, 5, transform(&raw, 0))
        .unwrap()
        .transaction;
    let values = vec![200000.0f32; 3 * 1024 * 1024];
    let output = seal_f32_outputs(
        "oriented-rawnind",
        2,
        1,
        5,
        &[F32TensorOutput {
            model: TensorModel::RawNindBayer,
            request_id: t.request_id,
            slot: 0,
            shape: &[1, 3, 1024, 1024],
            values: &values,
        }],
    )
    .unwrap();
    client.postprocess_ai_output(t, output).unwrap();
    assert_eq!(
        render(&mut client, &mut s, 32, 40, 1.0, false).len(),
        32 * 40 * 4
    );
    let mut bad = metadata(&raw);
    bad.crop = [40, 0, 32, 40];
    assert!(
        client.load_bayer(2, 1, 64, 48, &bytes, bad).is_err(),
        "invalid oriented crop is rejected"
    );
    let mut bad = metadata(&raw);
    bad.cfa_channels = [[0, 0], [1, 2]];
    assert!(
        client.load_bayer(2, 1, 64, 48, &bytes, bad).is_err(),
        "non-Bayer sensors are rejected"
    );
}
