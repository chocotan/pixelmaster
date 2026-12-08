use super::*;
#[test]
#[ignore = "requires actual GPU for resource/bind validation"]
fn actual_resource_validation_and_budget() {
    let ctx = GpuContext::new().unwrap();
    let device = &ctx.device;
    let pass = CorrectionPass::new(device).unwrap();
    let (w, h) = (17u32, 9u32);
    let epoch = key(w, h, 0);
    let p = controls(100., 100.);
    let input = texture(device, w, h, wgpu::TextureFormat::Rgba32Float);
    let output = texture(device, w, h, wgpu::TextureFormat::Rgba32Float);
    let face = texture(device, w, h, wgpu::TextureFormat::Rgba8Unorm);
    let coords = texture(device, w, h, wgpu::TextureFormat::Rg32Float);
    let lookup = texture(device, w, h, wgpu::TextureFormat::Rgba8Uint);
    let mut rgba32 = Vec::new();
    let mut field = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for v in [0.3f32, 0.2, 0.1, 0.12345679] {
                rgba32.extend(v.to_le_bytes());
            }
            for v in [(x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32] {
                field.extend(v.to_le_bytes());
            }
        }
    }
    upload(&ctx, &input, &rgba32, 16);
    upload(&ctx, &coords, &field, 8);
    upload(&ctx, &face, &[255, 0, 0, 255].repeat((w * h) as usize), 4);
    upload(&ctx, &lookup, &vec![0; (w * h * 4) as usize], 4);
    let beauty = BeautyInputs {
        face_mask: Some(&face),
        source_fields: Some(&coords),
        coverage: MaskCoverage::Present,
        mask_revision: epoch.mask_revision,
        geometry_revision: epoch.geometry_revision,
        canvas: [w, h],
        tile_origin: [0, 0],
    };
    let inputs = CorrectionInputs {
        beauty,
        source_precision: SourcePrecision::LinearRgba32,
        key: epoch,
        inpaint: Some(InpaintProtection {
            occupancy: &lookup,
            key: epoch,
        }),
    };
    let plan = CorrectionPlan::linear(w, h, &p, MaskCoverage::Present).unwrap();
    let external_bytes = u64::from(w) * u64::from(h) * (16 + 16 + 4 + 8 + 4);
    let staging_bytes = u64::from((w * 16).div_ceil(256) * 256) * u64::from(h);
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    pool.reserve_sidecars(external_bytes).unwrap();
    pool.reserve_staging(staging_bytes).unwrap();
    pool.reserve_pipeline_assets(plan.uniform_bytes()).unwrap();
    let owned: Vec<_> = plan
        .allocation_keys()
        .iter()
        .map(|k| pool.acquire(device, *k).unwrap())
        .collect();
    let resources = CorrectionResources {
        images: owned.iter().map(|t| &t.texture).collect(),
        key: epoch,
    };
    assert_eq!(
        pool.allocated_bytes(),
        external_bytes + staging_bytes + plan.uniform_bytes() + plan.temporary_bytes()
    );
    let encode =
        |data: &CorrectionInputs<'_>, r: Option<&CorrectionResources<'_>>, out: &wgpu::Texture| {
            let mut encoder = device.create_command_encoder(&Default::default());
            pass.encode(device, &mut encoder, &input, out, &p, data, r)
        };
    assert!(encode(&inputs, None, &output).is_err());
    assert!(encode(
        &CorrectionInputs {
            inpaint: None,
            ..inputs
        },
        Some(&resources),
        &output
    )
    .is_err());
    assert!(encode(
        &CorrectionInputs {
            beauty: BeautyInputs {
                face_mask: None,
                ..beauty
            },
            ..inputs
        },
        Some(&resources),
        &output
    )
    .is_err());
    assert!(encode(
        &CorrectionInputs {
            beauty: BeautyInputs {
                source_fields: None,
                ..beauty
            },
            ..inputs
        },
        Some(&resources),
        &output
    )
    .is_err());
    assert!(encode(
        &CorrectionInputs {
            beauty: BeautyInputs {
                tile_origin: [1, 0],
                ..beauty
            },
            ..inputs
        },
        Some(&resources),
        &output
    )
    .is_err());
    assert!(encode(
        &CorrectionInputs {
            beauty: BeautyInputs {
                mask_revision: 2,
                ..beauty
            },
            ..inputs
        },
        Some(&resources),
        &output
    )
    .is_err());
    assert!(encode(&inputs, Some(&resources), &input).is_err());
    assert!(encode(&inputs, Some(&resources), &face).is_err());
    let stale = CorrectionKey {
        repair_revision: 2,
        ..epoch
    };
    assert!(encode(
        &CorrectionInputs {
            inpaint: Some(InpaintProtection {
                occupancy: &lookup,
                key: stale
            }),
            ..inputs
        },
        Some(&resources),
        &output
    )
    .is_err());
    let bad_resources = CorrectionResources {
        images: resources.images.clone(),
        key: stale,
    };
    assert!(encode(&inputs, Some(&bad_resources), &output).is_err());
    let mut alias = resources.images.clone();
    alias[1] = alias[0];
    assert!(encode(
        &inputs,
        Some(&CorrectionResources {
            images: alias,
            key: epoch
        }),
        &output
    )
    .is_err());
    let mut external_alias = resources.images.clone();
    external_alias[0] = &lookup;
    assert!(encode(
        &inputs,
        Some(&CorrectionResources {
            images: external_alias,
            key: epoch
        }),
        &output
    )
    .is_err());
    let short = texture(device, w - 1, h, wgpu::TextureFormat::Rgba32Float);
    assert!(encode(&inputs, Some(&resources), &short).is_err());
    let state = resources.byte_state(&plan).unwrap();
    let byte_plan = CorrectionPlan::byte(w, h, &p, MaskCoverage::Present).unwrap();
    let byte_output = texture(device, w, h, wgpu::TextureFormat::Rgba8Uint);
    let mut encoder = device.create_command_encoder(&Default::default());
    assert!(pass
        .encode_byte(
            device,
            &mut encoder,
            &state,
            stale,
            &byte_output,
            &p,
            MaskCoverage::Present,
            None
        )
        .is_err());
    assert!(pass
        .encode_byte(
            device,
            &mut encoder,
            &state,
            epoch,
            state.source,
            &p,
            MaskCoverage::Present,
            None
        )
        .is_err());
    let before = pool.allocation_count();
    let empty = CorrectionInputs {
        beauty: BeautyInputs {
            coverage: MaskCoverage::Empty,
            face_mask: None,
            source_fields: None,
            ..beauty
        },
        inpaint: None,
        ..inputs
    };
    assert_eq!(
        pass.encode(device, &mut encoder, &input, &output, &p, &empty, None)
            .unwrap(),
        BeautyDispatch::Bypassed
    );
    assert_eq!(pool.allocation_count(), before);
    assert_eq!(
        pass.encode_byte(
            device,
            &mut encoder,
            &state,
            epoch,
            &byte_output,
            &p,
            MaskCoverage::Empty,
            None
        )
        .unwrap(),
        BeautyDispatch::Bypassed
    );
    // Real RG32 fields and non-f16 alpha survive a valid F32 dispatch.
    assert!(pass
        .encode(
            device,
            &mut encoder,
            &input,
            &output,
            &p,
            &inputs,
            Some(&resources)
        )
        .is_ok());
    let output_data = read(&ctx, encoder, &output);
    for p in floats(&output_data, wgpu::TextureFormat::Rgba32Float).chunks_exact(4) {
        assert_eq!(p[3].to_bits(), 0.12345679f32.to_bits());
    }
    // Reserve actual external + staging + control bytes before leasing images.
    let mut tiny = TexturePool::new(
        external_bytes + staging_bytes + plan.uniform_bytes() + plan.temporary_bytes() - 1,
    );
    tiny.reserve_sidecars(external_bytes).unwrap();
    tiny.reserve_staging(staging_bytes).unwrap();
    tiny.reserve_pipeline_assets(plan.uniform_bytes()).unwrap();
    let mut leases = Vec::new();
    let mut refused = false;
    for k in plan.allocation_keys() {
        match tiny.acquire(device, k) {
            Ok(t) => leases.push(t),
            Err(_) => {
                refused = true;
                break;
            }
        }
    }
    assert!(refused);
    for t in leases {
        tiny.discard(t);
    }
    tiny.reserve_sidecars(0).unwrap();
    tiny.reserve_staging(0).unwrap();
    tiny.reserve_pipeline_assets(0).unwrap();
    assert_eq!(tiny.allocated_bytes(), 0);
    assert_eq!(
        byte_plan.temporary_bytes(),
        u64::from(w) * u64::from(h) * 12
    );
    drop(resources);
    for t in owned {
        pool.recycle(t);
    }
    pool.trim(true);
    assert_eq!(
        pool.allocated_bytes(),
        external_bytes + staging_bytes + plan.uniform_bytes()
    );
    ctx.check().unwrap();
}
